"""LangGraph StateGraph assembly with conditional routing and interrupt()/resume support."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.agent.nodes import build_nodes
from app.agent.state import CallState
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.rag import MultilingualFaqRag


def _route(state: CallState) -> str:
    return state.get("route", "close")


def build_voice_graph(
    *,
    pg: PostgresRepository,
    mongo: MongoRepository | None = None,
    rag: MultilingualFaqRag | None = None,
    use_llm: bool = True,
    checkpointer: Any = None,
):
    """Compile the stateful 3-agent + guard + RAG + human-handoff LangGraph."""
    rag_engine = rag or MultilingualFaqRag(use_dense_embeddings=use_llm)
    nodes = build_nodes(pg=pg, mongo=mongo, rag=rag_engine, use_llm=use_llm)

    builder = StateGraph(CallState)
    for name, fn in nodes.items():
        builder.add_node(name, fn)

    builder.add_edge(START, "pre_call_guard")
    builder.add_conditional_edges(
        "pre_call_guard",
        _route,
        {"calling": "calling_agent", "close": "persist_and_close"},
    )
    builder.add_conditional_edges(
        "calling_agent",
        _route,
        {
            "retry_call": "calling_agent",
            "safety_guard": "safety_and_intent_guard",
            "decision": "decision_agent",
            "handoff": "human_handoff",
        },
    )
    builder.add_conditional_edges(
        "safety_and_intent_guard",
        _route,
        {
            "handoff": "human_handoff",
            "rag": "faq_rag_agent",
            "detail": "detail_agent",
            "decision": "decision_agent",
        },
    )
    builder.add_conditional_edges(
        "faq_rag_agent",
        _route,
        {"handoff": "human_handoff", "decision": "decision_agent"},
    )
    builder.add_conditional_edges(
        "detail_agent",
        _route,
        {
            "clarify_again": "detail_agent",
            "handoff": "human_handoff",
            "decision": "decision_agent",
        },
    )
    builder.add_conditional_edges(
        "decision_agent",
        _route,
        {"handoff": "human_handoff", "close": "persist_and_close"},
    )
    builder.add_edge("human_handoff", "persist_and_close")
    builder.add_edge("persist_and_close", END)

    cp = checkpointer if checkpointer is not None else MemorySaver()
    return builder.compile(checkpointer=cp)


def make_initial_state(
    visit_ctx: dict[str, Any],
    *,
    dtmf_inputs: list[str],
    user_inputs: list[str],
    run_tag: str = "run",
) -> CallState:
    call_id = f"call_{run_tag}_{visit_ctx['visit_id']}_{uuid4().hex[:6]}"
    return CallState(
        call_id=call_id,
        thread_id=call_id,
        visit_id=visit_ctx["visit_id"],
        visit_date=visit_ctx["visit_date"].isoformat(),
        customer_id=visit_ctx["customer_id"],
        customer_name=visit_ctx["customer_name"],
        appliance_type=visit_ctx["appliance_type"],
        booked_slot=visit_ctx["current_slot_id"] or visit_ctx["original_slot_id"],
        assigned_technician_id=visit_ctx.get("technician_id"),
        assigned_technician_name=visit_ctx.get("technician_name"),
        existing_landmark=visit_ctx.get("landmark"),
        preferred_language=visit_ctx.get("preferred_language", "en"),
        do_not_call=bool(visit_ctx.get("do_not_call", False)),
        dtmf_inputs=list(dtmf_inputs),
        user_inputs=list(user_inputs),
        dtmf_history=[],
        call_attempts=0,
        invalid_key_attempts=0,
        clarification_attempts=0,
        messages=[],
        events=[],
        safety_emergency=False,
        safety_hazards=[],
        opted_out=False,
        intent_reversed=False,
        needs_human=False,
        llm_calls_made=0,
        started_at_perf=0.0,
    )


def get_interrupt_payload(graph: Any, thread_id: str) -> dict[str, Any] | None:
    """Return interrupt payload dict if paused inside human_handoff, else None."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    for task in snapshot.tasks or ():
        interrupts = getattr(task, "interrupts", None)
        if interrupts:
            val = interrupts[0].value
            return val if isinstance(val, dict) else {"value": val}
    return None


def is_interrupted(graph: Any, thread_id: str) -> bool:
    """Return True if a LangGraph thread is currently paused at interrupt()."""
    return get_interrupt_payload(graph, thread_id) is not None


def resume_handoff(graph: Any, thread_id: str, note: str, action: str = "resolved") -> dict[str, Any]:
    """Resume a LangGraph thread paused inside human_handoff via interrupt()."""
    config = {"configurable": {"thread_id": thread_id}}
    return graph.invoke(Command(resume={"action": action, "note": note}), config=config)
