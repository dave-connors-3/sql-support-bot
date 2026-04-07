"""Run the interactive CLI: python -m music_graph"""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from .agent import create_agent


def _print_latest_assistant(msgs: list) -> None:
    for m in reversed(msgs):
        if isinstance(m, AIMessage):
            text = m.content if isinstance(m.content, str) else str(m.content)
            if text:
                print(f"\nAssistant: {text}\n")
            return


def main() -> None:
    print("=== Music Shop Support Bot (recommend + catalog + purchase) ===\n")

    agent = create_agent()
    cli_config = {"configurable": {"thread_id": "cli-session"}}

    print("Agent ready! Type 'quit' to exit.\n")

    while True:
        user_input = input("You: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        result = agent.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=cli_config,
        )

        while result.get("__interrupt__"):
            _print_latest_assistant(list(result.get("messages") or []))
            resume = input("You: ")
            if resume.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                return
            result = agent.invoke(Command(resume=resume), config=cli_config)

        if result and result.get("messages"):
            _print_latest_assistant(list(result["messages"]))


if __name__ == "__main__":
    main()
