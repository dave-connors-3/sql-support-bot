"""
LangGraph music-store flows: recommendations, artist catalog (albums/tracks), and a purchase stub.
"""

import ast
from dotenv import load_dotenv
import sqlite3
import requests
from typing import Annotated, Literal, NotRequired, Sequence, TypedDict

from langchain_community.utilities.sql_database import SQLDatabase
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool
import os

load_dotenv()


def get_engine_for_chinook_db():
    """Pull sql file, populate in-memory database, and create engine."""
    url = "https://raw.githubusercontent.com/lerocha/chinook-database/master/ChinookDatabase/DataSources/Chinook_Sqlite.sql"
    response = requests.get(url)
    sql_script = response.text

    connection = sqlite3.connect(":memory:", check_same_thread=False)
    connection.executescript(sql_script)
    return create_engine(
        "sqlite://",
        creator=lambda: connection,
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )


engine = get_engine_for_chinook_db()
db = SQLDatabase(engine)


@tool
def get_albums_by_artist(artist: str):
    """Get albums by an artist."""
    return db.run(
        f"""
        SELECT Album.Title, Artist.Name
        FROM Album
        JOIN Artist ON Album.ArtistId = Artist.ArtistId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_tracks_by_artist(artist: str):
    """Get songs by an artist (or similar artists)."""
    return db.run(
        f"""
        SELECT Track.Name as SongName, Artist.Name as ArtistName
        FROM Album
        LEFT JOIN Artist ON Album.ArtistId = Artist.ArtistId
        LEFT JOIN Track ON Track.AlbumId = Album.AlbumId
        WHERE Artist.Name LIKE '%{artist}%';
        """,
        include_columns=True,
    )


@tool
def get_current_customer_info():
    """Look up customer info given their ID. ALWAYS make sure you have the customer ID before invoking this."""
    return db.run(
        f"SELECT * FROM Customer WHERE CustomerID = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')};"
    )


@tool
def get_top_genres():
    """Get the top genres from the current customers playlists using the PlaylistTrack table."""
    genres = db.run(
        f"""
        select 
            genre.name,
            count(*) as total_tracks 
        from invoice
        join invoiceline on invoice.invoiceid = invoiceline.invoiceid
        join track on invoiceline.trackid = track.trackid
        join genre on track.genreid = genre.genreid
        where invoice.customerid = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')}
        group by genre.name
        order by 2 desc
        limit 3;
        """,
        include_columns=True,
    )
    if not genres:
        return []
    rows = ast.literal_eval(genres)
    return [row["Name"] for row in rows]


@tool
def get_similar_artists(genres: list[str]):
    """Get similar artists based on the current customers genres. The genres parameter is a list of strings."""
    return db.run(
        f"""
    with 

    purchased_artists as (
        select 
            artist.artistid,
            count(*) as total_tracks
        from invoice
        join invoiceline on invoice.invoiceid = invoiceline.invoiceid
        join track on invoiceline.trackid = track.trackid
        join album on track.albumid = album.albumid
        join artist on album.artistid = artist.artistid
        where invoice.customerid = {os.getenv('MUSIC_SHOP_CUSTOMER_ID')}
        group by artist.artistid

    ),

    similar_artists as (
        
        select 
        
            artist.name,
            count(*) as total_tracks
        
        from track
        join album 
            on track.albumid = album.albumid
        join artist 
            on album.artistid = artist.artistid
        join genre 
            on track.genreid = genre.genreid
        left join purchased_artists 
            on artist.artistid = purchased_artists.artistid
        
        where 
            purchased_artists.artistid is null
            and genre.name in ({", ".join(f"'{g}'" for g in genres)})
        group by artist.artistid
        order by 2 desc
        limit 3
    )

    select 
        name
    from similar_artists;
    """,
        include_columns=True,
        parameters={},
    )


class _IntentClassification(BaseModel):
    """Structured output for the classify_intent node."""

    intent: Literal["recommend", "purchase", "artist_catalog"] = Field(
        description=(
            '"recommend": what to listen to next, similar artists, personalized suggestions. '
            '"artist_catalog": list albums or songs/tracks by a named artist. '
            '"purchase": buying, checkout, orders, payment.'
        )
    )


class RecommendFlowState(TypedDict):
    """Graph state: conversation plus optional recommend-branch scratch fields."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    intent: NotRequired[str]
    top_genres: NotRequired[list[str]]
    similar_artists: NotRequired[str]


def create_agent():
    """
    Three branches after classify_intent:

    - recommend → get_top_genres → get_similar_artists → present_recommendations → END
    - artist_catalog → one node: LLM chooses get_albums_by_artist and/or get_tracks_by_artist → END
    - purchase → stub → END
    """
    llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)
    _artist_catalog_tools = [get_albums_by_artist, get_tracks_by_artist]
    _artist_tool_by_name = {t.name: t for t in _artist_catalog_tools}

    def classify_intent(state: RecommendFlowState) -> dict:
        last_human = next(
            (
                m.content
                for m in reversed(state["messages"])
                if isinstance(m, HumanMessage)
            ),
            "",
        )
        classifier = llm.with_structured_output(_IntentClassification)
        decision = classifier.invoke(
            [
                SystemMessage(
                    content=(
                        "Classify the user's latest message. "
                        "Output one of: recommend, purchase, artist_catalog."
                    )
                ),
                HumanMessage(content=str(last_human)),
            ]
        )
        return {"intent": decision.intent}

    def route_after_classify(
        state: RecommendFlowState,
    ) -> Literal["recommend", "purchase", "artist_catalog"]:
        intent = state.get("intent")
        if intent == "recommend":
            return "recommend"
        if intent == "artist_catalog":
            return "artist_catalog"
        return "purchase"

    def artist_catalog_lookup(state: RecommendFlowState) -> dict:
        """Single step: model may call album/track tools zero or more times, then replies."""
        model = llm.bind_tools(_artist_catalog_tools)
        system = SystemMessage(
            content=(
                "You help customers find music in our store catalog. "
                "Use get_albums_by_artist when they ask about albums or releases by an artist. "
                "Use get_tracks_by_artist when they ask about songs or tracks. "
                "Call one tool, both, or neither if the artist name is missing—then ask briefly. "
                "After tools return, summarize results clearly for the customer."
            )
        )
        thread: list[BaseMessage] = [system, *state["messages"]]
        max_tool_rounds = 8
        for _ in range(max_tool_rounds):
            ai = model.invoke(thread)
            thread.append(ai)
            tool_calls = getattr(ai, "tool_calls", None) or []
            if not tool_calls:
                return {"messages": [ai]}
            for tc in tool_calls:
                name = tc["name"]
                args = tc.get("args") or {}
                tool_call_id = tc["id"]
                chosen = _artist_tool_by_name.get(name)
                if chosen is None:
                    obs = f"Unknown tool: {name}"
                else:
                    obs = chosen.invoke(args)
                thread.append(ToolMessage(content=str(obs), tool_call_id=tool_call_id))
        return {
            "messages": [
                AIMessage(
                    content=(
                        "I could not finish the catalog lookup in one pass. "
                        "Please say the artist name again or ask for either albums or tracks only."
                    )
                )
            ]
        }

    def node_get_top_genres(state: RecommendFlowState) -> dict:
        genres = get_top_genres.invoke({})
        return {"top_genres": genres}

    def node_get_similar_artists(state: RecommendFlowState) -> dict:
        genres = state.get("top_genres") or []
        raw = get_similar_artists.invoke({"genres": genres})
        return {"similar_artists": str(raw)}

    def present_recommendations(state: RecommendFlowState) -> dict:
        genres = state.get("top_genres", [])
        artists_blob = state.get("similar_artists", "")
        reply = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "You are a helpful music store assistant. "
                        "Using the data below, give a short, friendly set of recommendations "
                        "that answers the customer's last question."
                    )
                ),
                *state["messages"],
                HumanMessage(
                    content=(
                        f"Recommendation data — top genres from their history: {genres}\n"
                        f"Similar artists (query result): {artists_blob}"
                    )
                ),
            ]
        )
        return {"messages": [reply]}

    def purchase_stub(_: RecommendFlowState) -> dict:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "Purchase and checkout are not wired in this graph yet. "
                        "I can help with recommendations or looking up albums and tracks by artist."
                    )
                )
            ]
        }

    graph = StateGraph(RecommendFlowState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("get_top_genres", node_get_top_genres)
    graph.add_node("get_similar_artists", node_get_similar_artists)
    graph.add_node("present_recommendations", present_recommendations)
    graph.add_node("purchase_stub", purchase_stub)
    graph.add_node("artist_catalog_lookup", artist_catalog_lookup)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "recommend": "get_top_genres",
            "purchase": "purchase_stub",
            "artist_catalog": "artist_catalog_lookup",
        },
    )
    graph.add_edge("get_top_genres", "get_similar_artists")
    graph.add_edge("get_similar_artists", "present_recommendations")
    graph.add_edge("present_recommendations", END)
    graph.add_edge("purchase_stub", END)
    graph.add_edge("artist_catalog_lookup", END)
    return graph.compile()


def _dict_messages_to_lc(turns: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in turns:
        role, content = m.get("role"), m.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=str(content)))
        elif role == "assistant":
            out.append(AIMessage(content=str(content)))
    return out


if __name__ == "__main__":
    print("=== SQL Support Bot (LangGraph: recommend + artist catalog) ===\n")
    print("Initializing graph...\n")

    agent = create_agent()

    print("Agent ready! Type 'quit' to exit.\n")

    conversation_history = []

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        conversation_history.append({"role": "user", "content": user_input})

        result = agent.invoke({"messages": _dict_messages_to_lc(conversation_history)})

        if result and "messages" in result:
            ai_message = result["messages"][-1]
            ai_content = (
                ai_message.content
                if hasattr(ai_message, "content")
                else str(ai_message)
            )

            print(f"\nAssistant: {ai_content}\n")

            conversation_history.append({"role": "assistant", "content": ai_content})
