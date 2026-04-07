"""Helpers for converting simple chat dicts to LangChain messages."""

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage


def dict_messages_to_lc(turns: list[dict]) -> list[BaseMessage]:
    out: list[BaseMessage] = []
    for m in turns:
        role, content = m.get("role"), m.get("content", "")
        if role == "user":
            out.append(HumanMessage(content=str(content)))
        elif role == "assistant":
            out.append(AIMessage(content=str(content)))
    return out
