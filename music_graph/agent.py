"""LangGraph StateGraph construction: intent routing, recommend, catalog, purchase."""

import json
from typing import Any, Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from sqlalchemy import text

from .database import engine
from .schemas import (
    ApprovalParse,
    CartSelection,
    IntentClassification,
    MusicShopChatState,
)
from .tools import (
    create_invoice_with_lines,
    get_albums_by_artist,
    get_similar_artists,
    get_top_genres,
    get_tracks_by_artist,
    propose_purchase_cart,
    search_tracks_for_purchase,
)


def create_agent():
    """
    START always classifies, then:

    - recommend → genres → similar artists → present → END
    - artist_catalog → album/track tools (LLM-chosen) → END
    - purchase → gather → (remind END | draft invoice → purchase_approval)
      purchase_approval uses ``interrupt()`` to collect YES/NO; resume with
      ``Command(resume=...)``. Approve → commit; reject → END; unclear → approval again.
    """
    llm = ChatAnthropic(model="claude-haiku-4-5", temperature=0)
    _artist_catalog_tools = [get_albums_by_artist, get_tracks_by_artist]
    _artist_tool_by_name = {t.name: t for t in _artist_catalog_tools}
    _purchase_tools = [search_tracks_for_purchase, propose_purchase_cart]
    _purchase_tool_by_name = {t.name: t for t in _purchase_tools}

    def _clear_purchase_state() -> dict[str, Any]:
        return {
            "purchase_cart_track_ids": [],
            "purchase_invoice_draft": {},
            "approval_decision": "",
        }

    def classify_intent(state: MusicShopChatState) -> dict:
        last_human = next(
            (
                m.content
                for m in reversed(state["messages"])
                if isinstance(m, HumanMessage)
            ),
            "",
        )
        classifier = llm.with_structured_output(IntentClassification)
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
        out: dict[str, Any] = {"intent": decision.intent, "approval_decision": ""}
        if decision.intent != "purchase":
            out.update(_clear_purchase_state())
        return out

    def route_after_classify(
        state: MusicShopChatState,
    ) -> Literal["recommend", "purchase", "artist_catalog"]:
        intent = state.get("intent")
        if intent == "recommend":
            return "recommend"
        if intent == "artist_catalog":
            return "artist_catalog"
        return "purchase"

    def _last_search_track_rows_from_thread(
        thread: list[BaseMessage],
    ) -> list[dict[str, Any]]:
        for m in reversed(thread):
            if not isinstance(m, ToolMessage):
                continue
            try:
                data = json.loads(m.content)
            except (json.JSONDecodeError, TypeError):
                continue
            if (
                isinstance(data, list)
                and data
                and all(isinstance(x, dict) and "TrackId" in x for x in data)
            ):
                return data
        return []

    def purchase_gather_items(state: MusicShopChatState) -> dict:
        system = SystemMessage(
            content=(
                "You help customers buy digital tracks. "
                "Use search_tracks_for_purchase with album_contains for album titles, "
                "artist_contains for artists, title_contains for song titles (combine when helpful). "
                "When the customer asks to buy an album by name, search with album (and artist if given), "
                "then call propose_purchase_cart with every TrackId returned for that album unless they "
                "only want specific songs. "
                "For single-track purchases, call propose_purchase_cart with those TrackIds after search. "
                "At least one track is required before checkout—only ask them to pick if search is empty or ambiguous. "
                "After tool calls, always end with a short natural-language message to the customer."
            )
        )
        thread: list[BaseMessage] = [system, *state["messages"]]
        start_len = len(thread)
        model = llm.bind_tools(_purchase_tools)
        for _ in range(10):
            ai = model.invoke(thread)
            thread.append(ai)
            tool_calls = getattr(ai, "tool_calls", None) or []
            if not tool_calls:
                break
            for tc in tool_calls:
                name = tc["name"]
                args = tc.get("args") or {}
                tool_call_id = tc["id"]
                chosen = _purchase_tool_by_name.get(name)
                if chosen is None:
                    obs = f"Unknown tool: {name}"
                else:
                    obs = chosen.invoke(args)
                thread.append(ToolMessage(content=str(obs), tool_call_id=tool_call_id))
        if isinstance(thread[-1], ToolMessage):
            thread.append(llm.invoke(thread))
        new_messages = thread[start_len:]

        cart: list[int] = []
        for m in reversed(thread):
            if not isinstance(m, ToolMessage):
                continue
            try:
                data = json.loads(m.content)
                if isinstance(data, dict) and data.get("ok") and data.get("track_ids"):
                    cart = [int(x) for x in data["track_ids"]]
                    break
            except (json.JSONDecodeError, TypeError, ValueError):
                continue
        if not cart:
            tail = thread[start_len:]
            last_human = next(
                (
                    str(m.content)
                    for m in reversed(state["messages"])
                    if isinstance(m, HumanMessage)
                ),
                "",
            )
            cart = (
                llm.with_structured_output(CartSelection)
                .invoke(
                    [
                        SystemMessage(
                            content=(
                                "From this turn's conversation and any tool search JSON, list TrackId "
                                "integers the customer is buying. If they asked to buy a whole album "
                                "by name and the search results are tracks from that album, include "
                                "**all** TrackId values from those results. If they named one song, "
                                "return only that track's id. Return an empty list only if there is no "
                                "reasonable match or they did not commit to anything."
                            )
                        ),
                        *state["messages"],
                        *tail,
                    ]
                )
                .track_ids
            )
            if not cart:
                search_rows = _last_search_track_rows_from_thread(thread)
                if search_rows:
                    cart = (
                        llm.with_structured_output(CartSelection)
                        .invoke(
                            [
                                SystemMessage(
                                    content=(
                                        "The assistant already searched the catalog. The JSON is the "
                                        "full result set (each object has TrackId). "
                                        "If the customer's message is asking to buy this album or all "
                                        "of these tracks together, return **every** TrackId in the JSON. "
                                        "If they clearly want only one track, return just that id. "
                                        "Otherwise return []."
                                    )
                                ),
                                HumanMessage(
                                    content=(
                                        f"Customer message:\n{last_human}\n\n"
                                        f"Search results:\n{json.dumps(search_rows, default=str)}"
                                    )
                                ),
                            ]
                        )
                        .track_ids
                    )

        return {"messages": new_messages, "purchase_cart_track_ids": cart}

    def route_after_purchase_gather(
        state: MusicShopChatState,
    ) -> Literal["purchase_draft_invoice", "purchase_remind_select_track"]:
        ids = state.get("purchase_cart_track_ids") or []
        if len(ids) >= 1:
            return "purchase_draft_invoice"
        return "purchase_remind_select_track"

    def purchase_remind_select_track(state: MusicShopChatState) -> dict:
        return {
            "messages": [
                AIMessage(
                    content=(
                        "To place an order I need at least one track from our catalog. "
                        "Tell me an artist, album title, and/or song to look up—I will show TrackIds "
                        "from search results so you can confirm what to buy."
                    )
                )
            ]
        }

    def purchase_draft_invoice(state: MusicShopChatState) -> dict:
        ids = [int(x) for x in (state.get("purchase_cart_track_ids") or [])]
        lines: list[dict[str, Any]] = []
        with engine.connect() as conn:
            if ids:
                placeholders = ", ".join(f":tid{i}" for i in range(len(ids)))
                query = text(
                    f"""
                    SELECT Track.TrackId, Track.Name AS TrackName, Track.UnitPrice,
                           Album.Title AS AlbumTitle, Artist.Name AS ArtistName
                    FROM Track
                    JOIN Album ON Track.AlbumId = Album.AlbumId
                    JOIN Artist ON Album.ArtistId = Artist.ArtistId
                    WHERE Track.TrackId IN ({placeholders})
                    """
                )
                params = {f"tid{i}": tid for i, tid in enumerate(ids)}
                rows = conn.execute(query, params).mappings().all()
                by_id = {int(r["TrackId"]): r for r in rows}
                for tid in ids:
                    row = by_id.get(tid)
                    if not row:
                        continue
                    lines.append(
                        {
                            "track_id": tid,
                            "track_name": row["TrackName"],
                            "album": row["AlbumTitle"],
                            "artist": row["ArtistName"],
                            "unit_price": float(row["UnitPrice"]),
                            "quantity": 1,
                        }
                    )
        total = sum(float(x["unit_price"]) * int(x["quantity"]) for x in lines)
        draft = {"lines": lines, "total": total}
        lines_text = "\n".join(
            f"  - [{x['track_id']}] {x['track_name']} — {x['artist']} / {x['album']} @ ${x['unit_price']:.2f} × {x['quantity']}"
            for x in lines
        )
        reply = llm.invoke(
            [
                SystemMessage(
                    content=(
                        "Present a clear invoice draft: line items, quantity, unit price, and total. "
                        "Explain that nothing is charged yet. "
                        "Ask them to reply **YES** to create the invoice and place the order, "
                        "or **NO** to cancel. This confirmation step is mandatory."
                    )
                ),
                *state["messages"],
                HumanMessage(
                    content=(
                        f"Draft order (not yet billed):\n{lines_text or '(no lines)'}\n"
                        f"Total: ${total:.2f}"
                    )
                ),
            ]
        )
        return {
            "purchase_invoice_draft": draft,
            "messages": [reply],
        }

    def purchase_approval(state: MusicShopChatState) -> dict:
        draft = state.get("purchase_invoice_draft") or {}
        payload = {
            "type": "confirm_purchase",
            "invoice_total": draft.get("total"),
            "line_count": len(draft.get("lines") or []),
            "prompt": (
                "Reply YES to create this invoice and place the order, "
                "or NO to cancel without charging."
            ),
        }
        raw_reply = str(interrupt(payload)).strip()
        human_response = raw_reply.lower()
        yes_set = {
            "yes",
            "y",
            "approve",
            "ok",
            "okay",
            "confirm",
            "place it",
            "place the order",
            "go ahead",
            "do it",
            "fire away",
        }
        no_set = {"no", "n", "cancel", "stop", "abort", "don't", "do not", "never mind"}

        if human_response in yes_set:
            return {"approval_decision": "approve"}
        if human_response in no_set:
            return {
                "approval_decision": "reject",
                **_clear_purchase_state(),
                "messages": [
                    AIMessage(
                        content=(
                            "Understood — no invoice was created. "
                            "Say if you want to try a different purchase or need something else."
                        )
                    )
                ],
            }
        approval = llm.with_structured_output(ApprovalParse).invoke(
            [
                SystemMessage(
                    content=(
                        "The customer was shown an invoice draft and asked for explicit approval "
                        "before creating the invoice. decision=approve only if they clearly confirm "
                        "placing the order and being charged as drafted."
                    )
                ),
                HumanMessage(content=f"Their latest reply: {raw_reply!r}"),
            ]
        )
        if approval.decision == "approve":
            return {"approval_decision": "approve"}
        if approval.decision == "reject":
            return {
                "approval_decision": "reject",
                **_clear_purchase_state(),
                "messages": [
                    AIMessage(
                        content="Got it — I will not create an invoice. How else can I help?"
                    )
                ],
            }
        return {
            "approval_decision": "unclear",
            "messages": [
                AIMessage(
                    content=(
                        "I need an explicit **YES** to create the invoice and order, or **NO** to cancel. "
                        "Which do you choose?"
                    )
                )
            ],
        }

    def route_after_purchase_approval(
        state: MusicShopChatState,
    ) -> Literal["purchase_commit", "purchase_approval", "done"]:
        d = state.get("approval_decision")
        if d == "approve":
            return "purchase_commit"
        if d == "unclear":
            return "purchase_approval"
        return "done"

    def purchase_commit(state: MusicShopChatState) -> dict:
        draft = state.get("purchase_invoice_draft") or {}
        lines = draft.get("lines") or []
        track_ids = (
            [int(x["track_id"]) for x in lines]
            if lines
            else list(state.get("purchase_cart_track_ids") or [])
        )
        if not track_ids:
            return {
                **_clear_purchase_state(),
                "messages": [
                    AIMessage(
                        content="There is no pending invoice to create. Start a new purchase if you like."
                    )
                ],
            }
        result = create_invoice_with_lines.invoke({"track_ids": track_ids})
        return {
            **_clear_purchase_state(),
            "messages": [AIMessage(content=str(result))],
        }

    def artist_catalog_lookup(state: MusicShopChatState) -> dict:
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
        max_tool_rounds = 2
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

    def node_get_top_genres(state: MusicShopChatState) -> dict:
        genres = get_top_genres.invoke({})
        return {"top_genres": genres}

    def node_get_similar_artists(state: MusicShopChatState) -> dict:
        genres = state.get("top_genres") or []
        raw = get_similar_artists.invoke({"genres": genres})
        return {"similar_artists": str(raw)}

    def present_recommendations(state: MusicShopChatState) -> dict:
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

    graph = StateGraph(MusicShopChatState)
    graph.add_node("classify_intent", classify_intent)
    graph.add_node("get_top_genres", node_get_top_genres)
    graph.add_node("get_similar_artists", node_get_similar_artists)
    graph.add_node("present_recommendations", present_recommendations)
    graph.add_node("purchase_gather_items", purchase_gather_items)
    graph.add_node("purchase_remind_select_track", purchase_remind_select_track)
    graph.add_node("purchase_draft_invoice", purchase_draft_invoice)
    graph.add_node("purchase_approval", purchase_approval)
    graph.add_node("purchase_commit", purchase_commit)
    graph.add_node("artist_catalog_lookup", artist_catalog_lookup)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classify,
        {
            "recommend": "get_top_genres",
            "purchase": "purchase_gather_items",
            "artist_catalog": "artist_catalog_lookup",
        },
    )
    graph.add_conditional_edges(
        "purchase_gather_items",
        route_after_purchase_gather,
        {
            "purchase_draft_invoice": "purchase_draft_invoice",
            "purchase_remind_select_track": "purchase_remind_select_track",
        },
    )
    graph.add_edge("get_top_genres", "get_similar_artists")
    graph.add_edge("get_similar_artists", "present_recommendations")
    graph.add_edge("present_recommendations", END)
    graph.add_edge("purchase_remind_select_track", END)
    graph.add_edge("purchase_draft_invoice", "purchase_approval")
    graph.add_conditional_edges(
        "purchase_approval",
        route_after_purchase_approval,
        {
            "purchase_commit": "purchase_commit",
            "purchase_approval": "purchase_approval",
            "done": END,
        },
    )
    graph.add_edge("purchase_commit", END)
    graph.add_edge("artist_catalog_lookup", END)
    return graph.compile(checkpointer=MemorySaver())
