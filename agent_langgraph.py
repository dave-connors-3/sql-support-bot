"""
Backward-compatible entry point. Implementation is in the `music_graph` package:

- `music_graph.database` — Chinook engine / SQLDatabase
- `music_graph.tools` — LangChain tools
- `music_graph.schemas` — graph state and Pydantic schemas
- `music_graph.agent` — `create_agent()`
"""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from music_graph import create_agent, dict_messages_to_lc


def _print_latest_assistant(msgs: list) -> None:
    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            text = m.content if isinstance(m.content, str) else str(m.content)
            if text:
                print(f"\nAssistant: {text}\n")
            return


# Legacy name used in notebooks / older snippets
_dict_messages_to_lc = dict_messages_to_lc

if __name__ == "__main__":
    print("=== SQL Support Bot (LangGraph: recommend + catalog + purchase) ===\n")
    print("Initializing graph (checkpointed thread)...\n")

    agent = create_agent()
    _cli_config = {"configurable": {"thread_id": "cli-session"}}

    print("Agent ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=_cli_config,
        )

        stop_session = False
        while result.get("__interrupt__"):
            _print_latest_assistant(list(result.get("messages") or []))
            resume = input("You: ")
            if resume.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                stop_session = True
                break
            result = agent.invoke(Command(resume=resume), config=_cli_config)

        if stop_session:
            break

        if result and result.get("messages"):
            _print_latest_assistant(list(result["messages"]))
