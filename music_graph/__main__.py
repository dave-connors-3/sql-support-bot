"""Run the interactive CLI: python -m music_graph"""

from langchain_core.messages import HumanMessage

from .graph import create_agent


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

        if result and "messages" in result:
            ai_message = result["messages"][-1]
            ai_content = (
                ai_message.content
                if hasattr(ai_message, "content")
                else str(ai_message)
            )

            print(f"\nAssistant: {ai_content}\n")


if __name__ == "__main__":
    main()
