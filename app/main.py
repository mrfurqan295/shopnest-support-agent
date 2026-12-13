"""The web server: chat with streaming, the Confirm button and the chat page.

Run:  uvicorn app.main:app
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from contextvars import copy_context
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import Cookie, Depends, FastAPI, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.limits import WINDOW_SECONDS, RateLimiter
from app.sessions import Session, SessionStore
from support_agent import actions, db, embeddings, observability, orders
from support_agent.agent.pipeline import respond
from support_agent.config import get_settings
from support_agent.guardrails.pii import RedactingFormatter, redact_cards
from support_agent.retrieval import rerank
from support_agent.schemas import ActionResult, AgentEvent, OrderSummary

logger = logging.getLogger(__name__)

INDEX_PAGE = Path(__file__).parent / "static" / "index.html"
COOKIE = "session"
PICKER_SIZE = 10
ORDERS_SHOWN = 8
# A new session is one click away, so an address has a limit too. It is higher,
# because an office or a tunnel shares one address.
SESSIONS_PER_ADDRESS = 3
LOGINS_PER_MINUTE = 30

sessions = SessionStore()
limiter = RateLimiter()


def _warm_up() -> None:
    """Load both models once, so the first customer doesn't wait for them."""
    embeddings.get_model()
    rerank.get_model()
    db.get_pool()


def _redact_logs() -> None:
    """Every log line goes through redaction, including the web server's own tracebacks."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for name in (None, "uvicorn", "uvicorn.access"):
        for handler in logging.getLogger(name).handlers:
            if not isinstance(handler.formatter, RedactingFormatter):
                handler.setFormatter(RedactingFormatter(handler.formatter or logging.Formatter()))


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    _redact_logs()
    await run_in_threadpool(_warm_up)
    yield
    db.close_pool()
    observability.flush()


app = FastAPI(title="ShopNest support", lifespan=lifespan)


class _Body(BaseModel):
    # A body with extra fields, such as a customer_id, is refused instead of ignored.
    model_config = ConfigDict(extra="forbid")


class LoginBody(_Body):
    customer_id: int


class ChatBody(_Body):
    message: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class ConfirmBody(_Body):
    action_id: UUID
    decision: Literal["confirm", "cancel"] = Field(default="confirm")


def current_session(session: Annotated[str | None, Cookie()] = None) -> Session:
    found = sessions.get(session)
    if found is None:
        raise HTTPException(401, "Please choose a customer first.")
    return found


CurrentSession = Annotated[Session, Depends(current_session)]


def _address(request: Request) -> str:
    # Behind a proxy a visitor can fake this, so the budget stays the real limit.
    return request.client.host if request.client else "unknown"


def _limit(key: str, per_minute: int) -> None:
    if not limiter.allow(key, per_minute):
        raise HTTPException(
            429,
            "Too many messages. Please wait a minute.",
            headers={"Retry-After": str(WINDOW_SECONDS)},
        )


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_PAGE, headers={"Cache-Control": "no-cache"})


@app.get("/health")
async def health() -> JSONResponse:
    try:
        await run_in_threadpool(db.fetch_one, "SELECT 1")
    except Exception as exc:
        logger.error("Health check failed: %s", type(exc).__name__)
        return JSONResponse({"status": "database unavailable"}, status_code=503)
    return JSONResponse({"status": "ok"})


@app.get("/customers")
async def customers() -> list[dict[str, Any]]:
    """Names for the picker, which stands in for a real login."""
    return await run_in_threadpool(
        db.fetch_all, "SELECT id, name FROM customers ORDER BY id LIMIT %s", (PICKER_SIZE,)
    )


@app.get("/orders")
async def my_orders(session: CurrentSession) -> list[OrderSummary]:
    """The newest orders of the signed-in customer, for the side panel."""
    return await run_in_threadpool(orders.list_orders, session.customer_id, limit=ORDERS_SHOWN)


@app.post("/session")
async def log_in(
    body: LoginBody,
    request: Request,
    response: Response,
    session: Annotated[str | None, Cookie()] = None,
) -> dict[str, Any]:
    """Start a new conversation as this customer."""
    _limit(f"login {_address(request)}", LOGINS_PER_MINUTE)
    customer = await run_in_threadpool(
        db.fetch_one, "SELECT id, name FROM customers WHERE id = %s", (body.customer_id,)
    )
    if customer is None:
        raise HTTPException(404, "There is no such customer.")
    sessions.drop(session)
    response.set_cookie(
        COOKIE,
        sessions.create(customer["id"]),
        httponly=True,
        samesite="strict",
        secure=request.url.scheme == "https",
    )
    return customer


@app.post("/chat")
async def chat(body: ChatBody, request: Request, session: CurrentSession) -> StreamingResponse:
    per_minute = get_settings().chat_limit_per_minute
    _limit(f"session {request.cookies[COOKIE]}", per_minute)
    _limit(f"address {_address(request)}", per_minute * SESSIONS_PER_ADDRESS)
    # A plain generator, so the server runs it in a thread and other requests go on.
    return StreamingResponse(
        _event_stream(body.message, session),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/confirm")
async def confirm(body: ConfirmBody, session: CurrentSession) -> ActionResult:
    """The customer clicked Confirm or Cancel. The only way to run a pending action."""
    run = actions.confirm if body.decision == "confirm" else actions.cancel
    result = await run_in_threadpool(run, body.action_id, customer_id=session.customer_id)
    if result.status != "not_found":
        session.remember("user", f"(I pressed {body.decision.capitalize()}.)")
        session.remember("assistant", result.message)
    return result


def _event_stream(message: str, session: Session) -> Iterator[str]:
    turn = respond(message, customer_id=session.customer_id, history=session.history)
    # The server runs every step of this generator in another thread with a copy of
    # its context. One context for the whole turn keeps the trace together.
    context = copy_context()
    try:
        while True:
            try:
                event = context.run(next, turn)
            except StopIteration as finished:
                result = finished.value
                break
            yield _sse(event)
    finally:
        context.run(turn.close)
    if result is not None and result.remember:
        # The model never saw the card number, so the history mustn't hold it either.
        session.remember("user", redact_cards(message))
        session.remember("assistant", result.text)


def _sse(event: AgentEvent) -> str:
    """One Server-Sent Event. JSON keeps line breaks in the text from ending it early."""
    return f"event: {event.type}\ndata: {json.dumps(event.data, ensure_ascii=False)}\n\n"
