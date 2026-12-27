"""Groq LangChain factory with call-count tracking for fast-path cost observability."""

from __future__ import annotations

from typing import TypeVar

from langchain_groq import ChatGroq
from pydantic import BaseModel

from app.config import get_settings

T = TypeVar("T", bound=BaseModel)


def build_chat_groq() -> ChatGroq:
    settings = get_settings()
    if not settings.has_groq_key:
        raise RuntimeError(
            "GROQ_API_KEY is not configured. Copy .env.example to .env and add your Groq key."
        )
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=settings.llm_temperature,
        timeout=settings.llm_timeout_seconds,
        max_retries=2,
    )


def invoke_structured(prompt_messages: list, schema: type[T]) -> T:
    """Invoke ChatGroq bound to a Pydantic schema (LangChain native structured output)."""
    llm = build_chat_groq()
    runnable = llm.with_structured_output(schema)
    return runnable.invoke(prompt_messages)  # type: ignore[return-value]
