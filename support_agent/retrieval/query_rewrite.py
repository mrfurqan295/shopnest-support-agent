"""Turn a follow-up question into a query that makes sense on its own."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from openai import OpenAIError

from support_agent import llm
from support_agent.prompts import render_prompt

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6
MAX_QUERY_CHARS = 300
_SPEAKERS = {"user": "Customer", "assistant": "Assistant"}


def rewrite(question: str, history: Sequence[llm.Message]) -> str:
    """A standalone search query, or the question itself if rewriting fails."""
    lines = [
        f"{_SPEAKERS[message['role']]}: {message['content']}"
        for message in history
        if message["role"] in _SPEAKERS and message.get("content")
    ][-HISTORY_MESSAGES:]
    if not lines:
        return question

    messages = [
        {"role": "system", "content": render_prompt("query_rewrite")},
        {
            "role": "user",
            "content": "Conversation:\n" + "\n".join(lines) + f"\n\nLast message: {question}",
        },
    ]
    try:
        reply, _ = llm.chat(messages, feature="rewrite", temperature=0, max_tokens=80)
    except OpenAIError as exc:
        # A search with the original words is better than no answer at all.
        logger.warning("Query rewrite failed (%s), using the question", type(exc).__name__)
        return question
    query = " ".join(reply.split()).strip("\"'")
    return query if 0 < len(query) <= MAX_QUERY_CHARS else question
