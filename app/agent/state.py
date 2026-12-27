"""Shared LangGraph state carried across Calling, Detail, RAG, Decision, and Handoff nodes."""

from __future__ import annotations

from typing import Any, TypedDict


class CallState(TypedDict, total=False):
    # Identifiers & context (loaded from PostgreSQL)
    call_id: str
    thread_id: str
    visit_id: str
    visit_date: str
    customer_id: str
    customer_name: str
    appliance_type: str
    booked_slot: str
    assigned_technician_id: str | None
    assigned_technician_name: str | None
    existing_landmark: str | None
    preferred_language: str
    do_not_call: bool

    # Simulated inputs consumed turn-by-turn
    dtmf_inputs: list[str]
    user_inputs: list[str]

    # Conversation & counters
    dtmf_history: list[str]
    dtmf_choice: str | None
    call_attempts: int
    invalid_key_attempts: int
    clarification_attempts: int
    latest_user_text: str | None
    language: str
    messages: list[dict[str, str]]
    events: list[dict[str, Any]]
    assistant_reply: str

    # Guard & intent flags
    safety_emergency: bool
    safety_hazards: list[str]
    opted_out: bool
    intent_reversed: bool
    intent_update: str

    # Structured outputs
    extracted_details: dict[str, Any] | None
    rag_result: dict[str, Any] | None
    rag_found: bool | None
    decision_result: dict[str, Any] | None

    # Handoff & routing
    route: str
    needs_human: bool
    handoff_priority: str | None
    handoff_category: str | None
    handoff_reason: str | None
    handoff_ticket_id: int | None
    human_resolution: dict[str, Any] | None

    # Fast-path observability (cost & latency proof!)
    llm_calls_made: int
    started_at_perf: float
    latency_ms: float
