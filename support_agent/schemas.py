"""Pydantic models for data that moves between modules."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


class Usage(BaseModel):
    """Tokens, time and money for one LLM call. One line in the usage log."""

    timestamp: datetime
    # Which part of the app made the call: "router", "agent", "rewrite", ...
    feature: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: int
    cost_usd: float
    # True when the provider sent no usage block and tokens are len(text) / 4.
    estimated: bool = False

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ToolCall(BaseModel):
    """A function the model asked for. It is a request: our code decides whether to run it."""

    id: str
    name: str
    # JSON text exactly as the model wrote it. May be invalid or cut off.
    arguments: str


class AssistantTurn(BaseModel):
    """One complete model reply: text, tool calls, or both."""

    text: str
    tool_calls: list[ToolCall]
    # "stop", "tool_calls", or "length" when max_tokens cut the reply short.
    finish_reason: str | None
    usage: Usage

    def to_message(self) -> dict[str, Any]:
        """This turn as a chat message, to append to the history."""
        message: dict[str, Any] = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in self.tool_calls
            ]
        return message


class Section(BaseModel):
    """One headed part of a help page."""

    doc: str
    doc_title: str
    title: str
    category: str
    url: str
    text: str

    @property
    def key(self) -> str:
        """The name the eval files use for this section."""
        return f"{self.doc}#{self.title}"


class Chunk(BaseModel):
    """A piece of one section, small enough for the embedding model to read whole."""

    doc: str
    section_title: str
    category: str
    url: str
    # Order within the document.
    position: int
    # Starts with "page title > section title", which helps both kinds of search.
    text: str


class RetrievedChunk(BaseModel):
    """A chunk found by a search. `score` is only comparable within one search step."""

    id: int
    doc: str
    section_title: str
    category: str
    url: str
    text: str
    score: float

    @property
    def key(self) -> str:
        return f"{self.doc}#{self.section_title}"


class CatalogItem(BaseModel):
    """One product the store sells."""

    id: int
    name: str
    brand: str | None
    department: str
    # Decides the refund window, as for the items of an order.
    category: str
    price: Decimal
    description: str
    final_sale: bool = False
    score: float = 0.0

    @property
    def text(self) -> str:
        """What the embedding model and the reranker read."""
        return ". ".join(filter(None, (self.name, self.department, self.description)))


class OrderLine(BaseModel):
    """One product in an order."""

    name: str
    category: str
    quantity: int
    unit_price: Decimal
    final_sale: bool

    @property
    def total(self) -> Decimal:
        return self.unit_price * self.quantity


class OrderDetails(BaseModel):
    """One order with everything the refund rules need."""

    id: int
    status: str
    placed_on: date
    shipping_fee: Decimal
    total_paid: Decimal
    # Typed by the customer. Shown to the model as untrusted text, ignored by the rules.
    note: str | None
    items: list[OrderLine]
    shipped_on: date | None
    expected_on: date | None
    delivered_on: date | None
    last_update_on: date | None
    refund_amount: Decimal | None = None
    refunded_on: date | None = None


class PolicyDecision(BaseModel):
    """What the store's rules say about one refund request."""

    outcome: Literal["allow", "deny", "needs_human"]
    # Short name of the rule that decided, for tests and logs.
    code: str
    # A full sentence the customer may read.
    reason: str
    amount: Decimal | None = None
    # True when nothing has shipped yet, so the refund also cancels the order.
    cancels_order: bool = False


class OrderSummary(BaseModel):
    """One line in a list of orders."""

    id: int
    status: str
    placed_on: date
    delivered_on: date | None = None
    total_paid: Decimal
    items: list[str]


class TrackingUpdate(BaseModel):
    happened_at: datetime
    location: str
    description: str


class Tracking(BaseModel):
    """Where a package is. Without a carrier, the order hasn't shipped yet."""

    order_id: int
    status: str
    carrier: str | None
    tracking_number: str | None
    shipped_on: date | None
    expected_on: date | None
    delivered_on: date | None
    events: list[TrackingUpdate]


class RefundPayload(BaseModel):
    kind: Literal["refund"] = "refund"
    order_id: int
    amount: Decimal
    # Empty for the whole order.
    items: list[str] = []
    reason: str
    cancels_order: bool = False


class TicketPayload(BaseModel):
    kind: Literal["ticket"] = "ticket"
    order_id: int | None = None
    reason: str
    summary: str


Payload = Annotated[RefundPayload | TicketPayload, Field(discriminator="kind")]


class PendingAction(BaseModel):
    """A change that is waiting for the customer's click."""

    id: UUID
    kind: Literal["refund", "ticket"]
    # What the Confirm button is about, in one line.
    summary: str


class ActionResult(BaseModel):
    """What happened after a click on Confirm or Cancel."""

    status: Literal["done", "cancelled", "not_found", "not_pending", "expired", "refused"]
    message: str


class Citation(BaseModel):
    """A help section that an answer refers to as [number]."""

    number: int
    title: str
    url: str
    text: str


class AgentEvent(BaseModel):
    """One thing the chat page should show."""

    type: Literal["status", "token", "citation", "pending_action", "done", "error"]
    data: dict[str, Any] = Field(default_factory=dict)
