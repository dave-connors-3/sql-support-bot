"""Graph state TypedDict and Pydantic models for structured LLM outputs."""

from typing import Annotated, Any, Literal, NotRequired, Sequence, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class IntentClassification(BaseModel):
    """Structured output for the classify_intent node."""

    intent: Literal["recommend", "purchase", "artist_catalog"] = Field(
        description=(
            '"recommend": what to listen to next, similar artists, personalized suggestions. '
            '"artist_catalog": list albums or songs/tracks by a named artist. '
            '"purchase": buying, checkout, orders, payment.'
        )
    )


class RecommendFlowState(TypedDict):
    """Graph state: messages plus branch-specific fields."""

    messages: Annotated[Sequence[BaseMessage], add_messages]
    intent: NotRequired[str]
    top_genres: NotRequired[list[str]]
    similar_artists: NotRequired[str]
    purchase_cart_track_ids: NotRequired[list[int]]
    purchase_invoice_draft: NotRequired[dict[str, Any]]
    purchase_awaiting_confirmation: NotRequired[bool]
    approval_decision: NotRequired[str]


class CartSelection(BaseModel):
    track_ids: list[int] = Field(
        default_factory=list,
        description="TrackId values the customer chose to buy; empty if none chosen yet.",
    )


class ApprovalParse(BaseModel):
    decision: Literal["approve", "reject", "unclear"] = Field(
        description="approve only if the user clearly confirms placing the order."
    )
