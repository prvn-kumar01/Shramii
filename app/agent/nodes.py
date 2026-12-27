"""LangGraph nodes separating fast deterministic rails from Groq LLM reasoning."""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Any

from langgraph.types import interrupt

from app.agent.state import CallState
from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.guards import (
    detect_cancel_override,
    detect_dnd,
    detect_faq_question,
    detect_language,
    detect_safety_hazards,
    extract_explicit_slot,
    is_vague_time,
    safety_message,
)
from app.llm import invoke_structured
from app.prompts import DETAIL_EXTRACTION_PROMPT
from app.rag import MultilingualFaqRag
from app.schemas import DecisionCandidate, ExtractedVisitDetails, ScheduleDecision
from app.telephony import SimulatedTextAdapter

logger = logging.getLogger(__name__)


def _append_msg(state: CallState, role: str, content: str) -> list[dict[str, str]]:
    msgs = list(state.get("messages") or [])
    msgs.append({"role": role, "content": content})
    return msgs


def _append_event(state: CallState, kind: str, **detail: Any) -> list[dict[str, Any]]:
    evts = list(state.get("events") or [])
    evts.append({"event": kind, **detail})
    return evts


def _persist_mongo_snapshot(mongo: MongoRepository | None, state: CallState) -> float:
    started = state.get("started_at_perf") or time.perf_counter()
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    if mongo is None:
        return latency_ms

    decision = state.get("decision_result") or {}
    action = decision.get("action") or ("escalate_human" if state.get("needs_human") else "closed")
    reason = (
        decision.get("one_line_reason")
        or state.get("handoff_reason")
        or state.get("assistant_reply")
        or "Call processed."
    )
    try:
        mongo.upsert_transcript(
            call_id=state["call_id"],
            visit_id=state["visit_id"],
            customer_id=state["customer_id"],
            customer_name=state["customer_name"],
            language=state.get("language"),
            dtmf_history=list(state.get("dtmf_history") or []),
            messages=list(state.get("messages") or []),
            events=list(state.get("events") or []),
        )
        if state.get("extracted_details") or state.get("rag_result"):
            mongo.upsert_extracted_payload(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                payload=state.get("extracted_details") or {},
                rag_result=state.get("rag_result"),
            )
        mongo.upsert_decision_log(
            call_id=state["call_id"],
            visit_id=state["visit_id"],
            customer_id=state["customer_id"],
            customer_name=state["customer_name"],
            action=action,
            needs_human=bool(state.get("needs_human", False)),
            handoff_priority=state.get("handoff_priority"),
            one_line_reason=reason,
            decision_trace=decision.get("decision_trace") or [],
            rag_found=state.get("rag_found"),
            llm_calls_made=int(state.get("llm_calls_made", 0)),
            latency_ms=latency_ms,
            metadata={
                "dtmf_choice": state.get("dtmf_choice"),
                "intent_reversed": bool(state.get("intent_reversed", False)),
                "safety_emergency": bool(state.get("safety_emergency", False)),
                "opted_out": bool(state.get("opted_out", False)),
                "handoff_ticket_id": state.get("handoff_ticket_id"),
                "offered_alternatives": decision.get("offered_alternatives") or [],
                "backfilled_waitlist_id": decision.get("backfilled_waitlist_id"),
            },
        )
    except Exception as exc:  # noqa: BLE001 — non-fatal audit boundary
        # Cross-DB safety: Mongo audit hiccup must never corrupt Postgres scheduling state
        logger.warning("Mongo audit upsert failed for call_id=%s: %s", state["call_id"], exc)
    return latency_ms


def _offline_extract_details(text: str, state: CallState) -> ExtractedVisitDetails:
    """Deterministic parser used ONLY when use_llm=False (offline unit tests)."""
    lang = detect_language(text)
    hazards = detect_safety_hazards(text)
    slot = extract_explicit_slot(text)
    vague = is_vague_time(text)

    if hazards:
        return ExtractedVisitDetails(
            language=lang,
            appliance_type=state["appliance_type"],  # type: ignore[arg-type]
            problem_description=f"Safety hazard detected: {', '.join(hazards)}",
            problem_raw=text,
            intent_update="safety_emergency",
            urgency="critical",
            safety_hazards=hazards,
            extraction_confidence=0.95,
            needs_human_review=True,
        )
    if detect_dnd(text):
        return ExtractedVisitDetails(
            language=lang,
            appliance_type=state["appliance_type"],  # type: ignore[arg-type]
            intent_update="opt_out",
            extraction_confidence=0.98,
            needs_human_review=True,
        )
    if detect_cancel_override(text):
        return ExtractedVisitDetails(
            language=lang,
            appliance_type=state["appliance_type"],  # type: ignore[arg-type]
            problem_raw=text,
            intent_update="cancel",
            extraction_confidence=0.92,
            needs_human_review=False,
        )

    missing: list[str] = []
    if slot is None:
        missing.append("preferred_slot_id")
    landmark = state.get("existing_landmark")
    if "mandir" in text.lower() or "metro" in text.lower() or "near " in text.lower():
        landmark = text
    elif not landmark:
        missing.append("address_landmark")

    followup = None
    if vague:
        followup = (
            "Could you please confirm a specific time slot: "
            "09:00-11:00, 11:00-13:00, 14:00-16:00, or 16:00-18:00?"
        )

    intent = "reschedule" if state.get("dtmf_choice") == "3" else "confirm"
    return ExtractedVisitDetails(
        language=lang,
        appliance_type=state["appliance_type"],  # type: ignore[arg-type]
        problem_description=text if len(text) > 10 else None,
        problem_raw=text,
        address_landmark=landmark,
        preferred_time_raw=text if (vague or slot) else None,
        preferred_slot_id=slot,
        slot_is_ambiguous=vague,
        intent_update=intent,  # type: ignore[arg-type]
        urgency="normal",
        safety_hazards=[],
        faq_question=text if detect_faq_question(text) else None,
        extraction_confidence=0.45 if vague else 0.88,
        missing_fields=missing,
        needs_human_review=vague,
        followup_question=followup,
    )


def _evaluate_slot_candidates(
    matrix: dict[str, Any],
    *,
    requested_slot: str,
    appliance_type: str,
) -> tuple[list[dict[str, Any]], list[DecisionCandidate], list[str]]:
    """Return (available_techs_for_requested_slot, decision_trace, open_alternatives)."""
    occupied = matrix["occupied"]
    techs = matrix["technicians"]
    slots = matrix["slots"]
    trace: list[DecisionCandidate] = []
    available: list[dict[str, Any]] = []

    for tech in techs:
        skills = set(tech["skills"] or [])
        key = (tech["technician_id"], requested_slot)
        if key in occupied:
            occ = occupied[key]
            trace.append(
                DecisionCandidate(
                    technician_id=tech["technician_id"],
                    technician_name=tech["name"],
                    slot_id=requested_slot,
                    outcome="rejected",
                    reason=f"slot_full (booked for {occ['visit_id']})",
                )
            )
            continue
        if appliance_type not in skills:
            trace.append(
                DecisionCandidate(
                    technician_id=tech["technician_id"],
                    technician_name=tech["name"],
                    slot_id=requested_slot,
                    outcome="rejected",
                    reason=f"skill_mismatch (skills={sorted(skills)}, needs={appliance_type})",
                )
            )
            continue
        available.append(tech)

    alternatives: list[str] = []
    if not available:
        for slot in slots:
            sid = slot["slot_id"]
            if sid == requested_slot:
                continue
            for tech in techs:
                skills = set(tech["skills"] or [])
                if (tech["technician_id"], sid) in occupied:
                    continue
                if appliance_type not in skills:
                    trace.append(
                        DecisionCandidate(
                            technician_id=tech["technician_id"],
                            technician_name=tech["name"],
                            slot_id=sid,
                            outcome="rejected",
                            reason=f"alt_skill_mismatch (skills={sorted(skills)}, needs={appliance_type})",
                        )
                    )
                    continue
                alternatives.append(f"{sid} ({tech['technician_id']} - {tech['name']})")
    return available, trace, alternatives


def build_nodes(
    *,
    pg: PostgresRepository,
    mongo: MongoRepository | None,
    rag: MultilingualFaqRag,
    use_llm: bool = True,
    telephony: SimulatedTextAdapter | None = None,
) -> dict[str, Any]:
    adapter = telephony or SimulatedTextAdapter()
    settings = get_settings()

    def pre_call_guard(state: CallState) -> dict[str, Any]:
        started = state.get("started_at_perf") or time.perf_counter()
        if state.get("do_not_call"):
            msg = f"Call skipped: {state['customer_name']} is marked Do-Not-Call (TRAI DND)."
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=0,
                event_type="dnd_blocked",
                raw_text="Blocked by pre_call_guard before dialing",
                language=state.get("preferred_language", "en"),
            )
            decision = ScheduleDecision(
                action="dnd_suppress",
                visit_id=state["visit_id"],
                needs_human=False,
                one_line_reason=(
                    f"Skipped outbound call for {state['visit_id']} ({state['customer_name']}): "
                    "TRAI DND opt-out flag active."
                ),
            )
            return {
                "started_at_perf": started,
                "opted_out": True,
                "assistant_reply": msg,
                "messages": _append_msg(state, "system", msg),
                "events": _append_event(state, "dnd_blocked"),
                "decision_result": decision.model_dump(),
                "route": "close",
            }

        prompt = adapter.ivr_prompt(
            state["customer_name"],
            state["appliance_type"],
            state["booked_slot"],
        )
        return {
            "started_at_perf": started,
            "messages": _append_msg(state, "assistant", prompt),
            "events": _append_event(state, "call_initiated"),
            "route": "calling",
        }

    def calling_agent(state: CallState) -> dict[str, Any]:
        dtmf_queue = list(state.get("dtmf_inputs") or [])
        raw = dtmf_queue.pop(0) if dtmf_queue else "no_answer"
        history = list(state.get("dtmf_history") or [])
        history.append(raw)
        call_attempts = int(state.get("call_attempts", 0))
        invalid_attempts = int(state.get("invalid_key_attempts", 0))

        if raw == "no_answer":
            call_attempts += 1
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=call_attempts,
                event_type="no_answer",
                raw_text="Customer did not answer",
            )
            ack = adapter.format_dtmf_ack("no_answer", state["booked_slot"])
            if call_attempts < settings.max_call_attempts and dtmf_queue:
                return {
                    "dtmf_inputs": dtmf_queue,
                    "dtmf_history": history,
                    "call_attempts": call_attempts,
                    "assistant_reply": f"{ack} Retrying (policy backoff: +2h in production).",
                    "messages": _append_msg(state, "system", f"Attempt {call_attempts}: no_answer"),
                    "events": _append_event(state, "no_answer", attempt=call_attempts),
                    "route": "retry_call",
                }
            pg.update_visit_status(state["visit_id"], "unconfirmed_no_answer")
            reason = (
                f"No answer after {call_attempts} attempt(s) for {state['visit_id']}; "
                "held provisionally and escalated to human before releasing slot to waitlist."
            )
            return {
                "dtmf_inputs": dtmf_queue,
                "dtmf_history": history,
                "call_attempts": call_attempts,
                "dtmf_choice": "no_answer",
                "assistant_reply": reason,
                "messages": _append_msg(state, "system", reason),
                "events": _append_event(state, "no_answer_exhausted", attempts=call_attempts),
                "needs_human": True,
                "handoff_priority": "P2_STANDARD",
                "handoff_category": "no_answer",
                "handoff_reason": reason,
                "route": "handoff",
            }

        if raw == "1":
            call_attempts += 1
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=call_attempts,
                event_type="dtmf_confirm",
                dtmf_digit="1",
            )
            ack = adapter.format_dtmf_ack("1", state["booked_slot"])
            return {
                "dtmf_inputs": dtmf_queue,
                "dtmf_history": history,
                "call_attempts": call_attempts,
                "dtmf_choice": "1",
                "assistant_reply": ack,
                "messages": _append_msg(
                    _state_with_msg(state, "user", "[DTMF 1]"), "assistant", ack
                ),
                "events": _append_event(state, "dtmf_confirm", digit="1"),
                "route": "safety_guard",
            }

        if raw == "2":
            call_attempts += 1
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=call_attempts,
                event_type="dtmf_cancel",
                dtmf_digit="2",
            )
            ack = adapter.format_dtmf_ack("2", state["booked_slot"])
            return {
                "dtmf_inputs": dtmf_queue,
                "dtmf_history": history,
                "call_attempts": call_attempts,
                "dtmf_choice": "2",
                "intent_update": "cancel",
                "assistant_reply": ack,
                "messages": _append_msg(
                    _state_with_msg(state, "user", "[DTMF 2]"), "assistant", ack
                ),
                "events": _append_event(state, "dtmf_cancel", digit="2"),
                "route": "decision",
            }

        if raw == "3":
            call_attempts += 1
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=call_attempts,
                event_type="dtmf_reschedule",
                dtmf_digit="3",
            )
            ack = adapter.format_dtmf_ack("3", state["booked_slot"])
            return {
                "dtmf_inputs": dtmf_queue,
                "dtmf_history": history,
                "call_attempts": call_attempts,
                "dtmf_choice": "3",
                "assistant_reply": ack,
                "messages": _append_msg(
                    _state_with_msg(state, "user", "[DTMF 3]"), "assistant", ack
                ),
                "events": _append_event(state, "dtmf_reschedule", digit="3"),
                "route": "safety_guard",
            }

        # Invalid DTMF key (e.g., Case 1: presses 7)
        invalid_attempts += 1
        call_attempts += 1
        pg.log_call_response(
            call_id=state["call_id"],
            visit_id=state["visit_id"],
            customer_id=state["customer_id"],
            attempt_no=call_attempts,
            event_type="invalid_key",
            dtmf_digit=raw,
            raw_text=f"Invalid DTMF key pressed: {raw}",
        )
        ack = adapter.format_dtmf_ack("invalid", state["booked_slot"])
        if invalid_attempts < settings.max_invalid_key_attempts and dtmf_queue:
            return {
                "dtmf_inputs": dtmf_queue,
                "dtmf_history": history,
                "call_attempts": call_attempts,
                "invalid_key_attempts": invalid_attempts,
                "assistant_reply": ack,
                "messages": _append_msg(
                    _state_with_msg(state, "user", f"[DTMF {raw}]"), "assistant", ack
                ),
                "events": _append_event(state, "invalid_key", digit=raw, retry=invalid_attempts),
                "route": "retry_call",
            }
        pg.update_visit_status(state["visit_id"], "needs_human")
        reason = (
            f"Exceeded invalid DTMF retry limit ({invalid_attempts} attempt(s), last key='{raw}') "
            f"for {state['visit_id']}; queued for human callback."
        )
        return {
            "dtmf_inputs": dtmf_queue,
            "dtmf_history": history,
            "call_attempts": call_attempts,
            "invalid_key_attempts": invalid_attempts,
            "dtmf_choice": f"invalid:{raw}",
            "assistant_reply": f"{ack} Passing you to a human agent shortly.",
            "messages": _append_msg(
                _state_with_msg(state, "user", f"[DTMF {raw}]"), "assistant", reason
            ),
            "events": _append_event(state, "invalid_key_exhausted", digit=raw),
            "needs_human": True,
            "handoff_priority": "P2_STANDARD",
            "handoff_category": "invalid_dtmf",
            "handoff_reason": reason,
            "route": "handoff",
        }

    def safety_and_intent_guard(state: CallState) -> dict[str, Any]:
        user_queue = list(state.get("user_inputs") or [])
        user_text = user_queue.pop(0) if user_queue else ""
        lang = detect_language(user_text) if user_text else state.get("preferred_language", "en")
        msgs = _append_msg(state, "user", user_text) if user_text else list(state.get("messages") or [])

        if not user_text:
            # No follow-up text supplied; proceed with current DTMF choice
            return {
                "user_inputs": user_queue,
                "latest_user_text": "",
                "language": lang,
                "intent_update": "confirm" if state.get("dtmf_choice") == "1" else "reschedule",
                "route": "decision",
            }

        # 1) DND / opt-out fast path (0 LLM calls, TRAI compliance)
        if detect_dnd(user_text):
            reason = (
                f"DND opt-out recorded for {state['customer_name']} ({state['visit_id']}); "
                "all future calls suppressed — ops to verify via SMS/WhatsApp before dispatch."
            )
            pg.mark_do_not_call(state["customer_id"], user_text)
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=int(state.get("call_attempts", 1)),
                event_type="dnd_opt_out",
                raw_text=user_text,
                language=lang,
            )
            pg.update_visit_status(state["visit_id"], "dnd_flagged")
            reply = (
                "Understood. We have added your number to our Do-Not-Call list and will not "
                "call you again. Our team will only reach out via non-call channels if needed "
                "regarding tomorrow's booked visit."
            )
            return {
                "user_inputs": user_queue,
                "latest_user_text": user_text,
                "language": lang,
                "opted_out": True,
                "intent_update": "opt_out",
                "assistant_reply": reply,
                "messages": _append_msg({"messages": msgs}, "assistant", reply),  # type: ignore[arg-type]
                "events": _append_event(state, "dnd_opt_out_fast_path"),
                "needs_human": True,
                "handoff_priority": "P2_STANDARD",
                "handoff_category": "dnd_opt_out",
                "handoff_reason": reason,
                "route": "handoff",
            }

        # 2) Life-safety hazard fast path (0 LLM calls, Case 6)
        hazards = detect_safety_hazards(user_text)
        if hazards:
            reply = safety_message(lang)
            reason = (
                f"P0 SAFETY EMERGENCY on {state['visit_id']} ({state['appliance_type']}): "
                f"detected {hazards}; routine scheduling aborted, immediate human callback required."
            )
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=int(state.get("call_attempts", 1)),
                event_type="safety_emergency",
                raw_text=user_text,
                language=lang,
            )
            pg.update_visit_status(state["visit_id"], "needs_human")
            extracted = ExtractedVisitDetails(
                language=lang,
                appliance_type=state["appliance_type"],  # type: ignore[arg-type]
                problem_description=f"Urgent safety hazard: {', '.join(hazards)}",
                problem_raw=user_text,
                intent_update="safety_emergency",
                urgency="critical",
                safety_hazards=hazards,
                extraction_confidence=0.99,
                needs_human_review=True,
            ).model_dump()
            return {
                "user_inputs": user_queue,
                "latest_user_text": user_text,
                "language": lang,
                "safety_emergency": True,
                "safety_hazards": hazards,
                "intent_update": "safety_emergency",
                "extracted_details": extracted,
                "assistant_reply": reply,
                "messages": _append_msg({"messages": msgs}, "assistant", reply),  # type: ignore[arg-type]
                "events": _append_event(state, "safety_emergency_fast_path", hazards=hazards),
                "needs_human": True,
                "handoff_priority": "P0_SAFETY",
                "handoff_category": "safety_emergency",
                "handoff_reason": reason,
                "route": "handoff",
            }

        # 3) Explicit cancel override after DTMF 1 (Case 3 — preserve immutable DTMF 1 event!)
        if detect_cancel_override(user_text):
            reversed_flag = state.get("dtmf_choice") == "1"
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=int(state.get("call_attempts", 1)),
                event_type="followup_cancel_override",
                raw_text=user_text,
                language=lang,
            )
            extracted = ExtractedVisitDetails(
                language=lang,
                appliance_type=state["appliance_type"],  # type: ignore[arg-type]
                problem_raw=user_text,
                intent_update="cancel",
                extraction_confidence=0.97,
                needs_human_review=False,
            ).model_dump()
            return {
                "user_inputs": user_queue,
                "latest_user_text": user_text,
                "language": lang,
                "intent_reversed": reversed_flag,
                "intent_update": "cancel",
                "extracted_details": extracted,
                "messages": msgs,
                "events": _append_event(
                    state, "followup_cancel_override", reversed_from_dtmf1=reversed_flag
                ),
                "route": "decision",
            }

        # 4) Explicit FAQ / price question detected (Case 7 or positive RAG hit)
        if detect_faq_question(user_text):
            return {
                "user_inputs": user_queue,
                "latest_user_text": user_text,
                "language": lang,
                "messages": msgs,
                "events": _append_event(state, "faq_question_detected"),
                "route": "rag",
            }

        # 5) Normal Hindi/English/Hinglish follow-up -> Detail Agent (Groq structured output)
        return {
            "user_inputs": user_queue,
            "latest_user_text": user_text,
            "language": lang,
            "messages": msgs,
            "events": _append_event(state, "routed_to_detail_agent"),
            "route": "detail",
        }

    def faq_rag_agent(state: CallState) -> dict[str, Any]:
        question = state.get("latest_user_text") or ""
        lang = state.get("language") or "en"
        rag_ans, chunks, llm_used = rag.answer(
            question,
            language=lang,  # type: ignore[arg-type]
            use_llm=use_llm,
        )
        total_llm = int(state.get("llm_calls_made", 0)) + llm_used
        event_type = "rag_question" if rag_ans.supported else "rag_miss"
        pg.log_call_response(
            call_id=state["call_id"],
            visit_id=state["visit_id"],
            customer_id=state["customer_id"],
            attempt_no=int(state.get("call_attempts", 1)),
            event_type=event_type,
            raw_text=question,
            language=lang,
        )
        rag_payload = {
            **rag_ans.model_dump(),
            "embedding_backend": rag.embedding_backend,
            "retrieved_chunks": [
                {"source": c["source"], "section": c["section"], "score": c["score"]}
                for c in chunks
            ],
        }
        if not rag_ans.supported:
            pg.update_visit_status(state["visit_id"], "needs_human")
            reason = rag_ans.escalate_reason or (
                f"FAQ/price-list miss for {state['visit_id']}; escalated to human."
            )
            return {
                "rag_result": rag_payload,
                "rag_found": False,
                "llm_calls_made": total_llm,
                "assistant_reply": rag_ans.answer,
                "messages": _append_msg(state, "assistant", rag_ans.answer),
                "events": _append_event(state, "rag_miss_escalated", backend=rag.embedding_backend),
                "needs_human": True,
                "handoff_priority": "P2_STANDARD",
                "handoff_category": "rag_unknown",
                "handoff_reason": reason,
                "route": "handoff",
            }

        # Supported FAQ answer — confirm visit cleanly if DTMF 1
        return {
            "rag_result": rag_payload,
            "rag_found": True,
            "llm_calls_made": total_llm,
            "assistant_reply": rag_ans.answer,
            "messages": _append_msg(state, "assistant", rag_ans.answer),
            "events": _append_event(
                state,
                "rag_answered",
                cited=rag_ans.cited_sections,
                backend=rag.embedding_backend,
            ),
            "intent_update": "confirm" if state.get("dtmf_choice") == "1" else "reschedule",
            "route": "decision",
        }

    def detail_agent(state: CallState) -> dict[str, Any]:
        text = state.get("latest_user_text") or ""
        llm_calls = int(state.get("llm_calls_made", 0))
        if use_llm:
            msgs = DETAIL_EXTRACTION_PROMPT.format_messages(
                appliance_type=state["appliance_type"],
                booked_slot=state["booked_slot"],
                dtmf_choice=state.get("dtmf_choice") or "unknown",
                existing_landmark=state.get("existing_landmark") or "none",
                user_text=text,
            )
            extracted = invoke_structured(msgs, ExtractedVisitDetails)
            llm_calls += 1
        else:
            extracted = _offline_extract_details(text, state)

        pg.log_call_response(
            call_id=state["call_id"],
            visit_id=state["visit_id"],
            customer_id=state["customer_id"],
            attempt_no=int(state.get("call_attempts", 1)),
            event_type="followup_reply",
            raw_text=text,
            language=extracted.language,
        )

        # LLM-caught paraphrased safety emergency
        if extracted.intent_update == "safety_emergency" or extracted.safety_hazards:
            reply = safety_message(extracted.language)
            pg.update_visit_status(state["visit_id"], "needs_human")
            reason = (
                f"P0 SAFETY EMERGENCY (LLM-detected) on {state['visit_id']}: "
                f"{extracted.safety_hazards or extracted.problem_description}"
            )
            return {
                "extracted_details": extracted.model_dump(),
                "language": extracted.language,
                "llm_calls_made": llm_calls,
                "safety_emergency": True,
                "safety_hazards": extracted.safety_hazards,
                "assistant_reply": reply,
                "messages": _append_msg(state, "assistant", reply),
                "events": _append_event(state, "llm_safety_emergency"),
                "needs_human": True,
                "handoff_priority": "P0_SAFETY",
                "handoff_category": "safety_emergency",
                "handoff_reason": reason,
                "route": "handoff",
            }

        # LLM-caught paraphrased DND
        if extracted.intent_update == "opt_out":
            pg.mark_do_not_call(state["customer_id"], text)
            pg.update_visit_status(state["visit_id"], "dnd_flagged")
            reason = f"DND opt-out (LLM-detected) for {state['customer_name']} ({state['visit_id']})."
            return {
                "extracted_details": extracted.model_dump(),
                "language": extracted.language,
                "llm_calls_made": llm_calls,
                "opted_out": True,
                "events": _append_event(state, "llm_dnd_opt_out"),
                "needs_human": True,
                "handoff_priority": "P2_STANDARD",
                "handoff_category": "dnd_opt_out",
                "handoff_reason": reason,
                "route": "handoff",
            }

        # LLM-caught subtle intent reversal (Case 3 paraphrase)
        if extracted.intent_update == "cancel":
            reversed_flag = state.get("dtmf_choice") == "1"
            pg.log_call_response(
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                attempt_no=int(state.get("call_attempts", 1)),
                event_type="followup_cancel_override",
                raw_text=text,
                language=extracted.language,
            )
            return {
                "extracted_details": extracted.model_dump(),
                "language": extracted.language,
                "llm_calls_made": llm_calls,
                "intent_reversed": reversed_flag,
                "intent_update": "cancel",
                "events": _append_event(state, "llm_cancel_override", reversed=reversed_flag),
                "route": "decision",
            }

        # Vague / ambiguous time slot handling (Case 4)
        clarifications = int(state.get("clarification_attempts", 0))
        if extracted.slot_is_ambiguous or (
            state.get("dtmf_choice") == "3" and extracted.preferred_slot_id is None
        ):
            clarifications += 1
            user_queue = list(state.get("user_inputs") or [])
            ask = extracted.followup_question or (
                "Could you confirm an exact 2-hour slot: "
                "09:00-11:00, 11:00-13:00, 14:00-16:00, or 16:00-18:00?"
            )
            if clarifications < settings.max_clarification_attempts and user_queue:
                next_reply = user_queue.pop(0)
                return {
                    "extracted_details": extracted.model_dump(),
                    "language": extracted.language,
                    "llm_calls_made": llm_calls,
                    "clarification_attempts": clarifications,
                    "latest_user_text": next_reply,
                    "user_inputs": user_queue,
                    "assistant_reply": ask,
                    "messages": _append_msg(
                        _state_with_msg(state, "assistant", ask), "user", next_reply
                    ),
                    "events": _append_event(state, "clarification_requested", attempt=clarifications),
                    "route": "clarify_again",
                }
            pg.update_visit_status(state["visit_id"], "needs_human")
            reason = (
                f"Ambiguous preferred time slot ('{extracted.preferred_time_raw or text}') "
                f"after {clarifications} clarification turn(s) for {state['visit_id']}; "
                "escalated to human to confirm window."
            )
            return {
                "extracted_details": extracted.model_dump(),
                "language": extracted.language,
                "llm_calls_made": llm_calls,
                "clarification_attempts": clarifications,
                "assistant_reply": f"{ask} I'm passing this to our coordinator to confirm with you.",
                "messages": _append_msg(state, "assistant", reason),
                "events": _append_event(state, "ambiguous_slot_escalated", attempts=clarifications),
                "needs_human": True,
                "handoff_priority": "P2_STANDARD",
                "handoff_category": "ambiguous_slot",
                "handoff_reason": reason,
                "route": "handoff",
            }

        return {
            "extracted_details": extracted.model_dump(),
            "language": extracted.language,
            "llm_calls_made": llm_calls,
            "intent_update": extracted.intent_update,
            "events": _append_event(
                state,
                "details_extracted",
                slot=extracted.preferred_slot_id,
                confidence=extracted.extraction_confidence,
            ),
            "route": "decision",
        }

    def decision_agent(state: CallState) -> dict[str, Any]:
        visit_id = state["visit_id"]
        visit_date = date.fromisoformat(state["visit_date"])
        appliance = state["appliance_type"]
        intent = state.get("intent_update") or "confirm"
        extracted = state.get("extracted_details") or {}

        # A) Cancel & waitlist backfill (DTMF 2 or Case 3 override)
        if intent == "cancel":
            cancel_reason = (
                f"Cancelled after customer reversed DTMF 1 confirm ('{state.get('latest_user_text')}')."
                if state.get("intent_reversed")
                else f"Cancelled by customer via DTMF 2 for {visit_id}."
            )
            freed = pg.release_visit_slot(visit_id, "cancelled", cancel_reason)
            backfilled = None
            trace: list[DecisionCandidate] = []
            if freed:
                backfilled = pg.backfill_freed_slot_from_waitlist(
                    technician_id=freed["technician_id"],
                    visit_date=visit_date,
                    slot_id=freed["slot_id"],
                    freed_from_visit_id=visit_id,
                )
                if backfilled:
                    trace.append(
                        DecisionCandidate(
                            technician_id=backfilled["technician_id"],
                            technician_name=backfilled["technician_id"],
                            slot_id=backfilled["slot_id"],
                            outcome="selected",
                            reason=f"waitlist_backfill {backfilled['waitlist_id']} ({backfilled['appliance_type']})",
                        )
                    )
            if backfilled:
                reason = (
                    f"{visit_id} cancelled"
                    f"{' (DTMF 1 overridden)' if state.get('intent_reversed') else ''}; "
                    f"freed {freed['technician_id']} {freed['slot_id']} backfilled with "
                    f"{backfilled['waitlist_id']} ({backfilled['customer_name']}, priority {backfilled['priority_score']})."
                )
                reply = (
                    f"Understood — we have cancelled your visit ({visit_id}) and released the "
                    f"{freed['slot_id']} slot so another customer can be served."
                )
                action = "fill_from_waitlist"
            else:
                reason = (
                    f"{visit_id} cancelled"
                    f"{' (DTMF 1 overridden)' if state.get('intent_reversed') else ''}; "
                    "no skill-compatible waitlisted customer available to backfill."
                )
                reply = f"Understood — tomorrow's visit ({visit_id}) has been cancelled."
                action = "cancel_and_free_slot"

            decision = ScheduleDecision(
                action=action,  # type: ignore[arg-type]
                visit_id=visit_id,
                assigned_technician_id=backfilled["technician_id"] if backfilled else None,
                assigned_slot_id=backfilled["slot_id"] if backfilled else None,
                backfilled_waitlist_id=backfilled["waitlist_id"] if backfilled else None,
                backfilled_customer_name=backfilled["customer_name"] if backfilled else None,
                needs_human=False,
                one_line_reason=reason,
                decision_trace=trace,
            )
            return {
                "decision_result": decision.model_dump(),
                "assistant_reply": reply,
                "messages": _append_msg(state, "assistant", reply),
                "events": _append_event(state, "slot_cancelled_and_evaluated", backfilled=bool(backfilled)),
                "route": "close",
            }

        # B) Reschedule request — live Postgres slot matrix + skill check (Case 5!)
        requested_slot = extracted.get("preferred_slot_id")
        if intent == "reschedule" or (requested_slot and requested_slot != state["booked_slot"]):
            target_slot = requested_slot or state["booked_slot"]
            matrix = pg.get_slot_matrix(visit_date)
            available, trace, alternatives = _evaluate_slot_candidates(
                matrix,
                requested_slot=target_slot,
                appliance_type=appliance,
            )
            if not available:
                alt_text = ", ".join(alternatives) if alternatives else "no open slots tomorrow"
                reason = (
                    f"Requested slot {target_slot} is FULL for {appliance} ({visit_id}); "
                    f"offered alternatives: {alt_text}. Escalated to human — no double-booking."
                )
                reply = (
                    f"Sorry, the {target_slot} slot is already full for {appliance.replace('_', ' ')} "
                    f"technicians. Available alternatives tomorrow: {alt_text}. "
                    "I am escalating to our coordinator to lock your preferred alternative."
                )
                pg.update_visit_status(visit_id, "needs_human")
                decision = ScheduleDecision(
                    action="offer_alternatives",
                    visit_id=visit_id,
                    offered_alternatives=alternatives,
                    needs_human=True,
                    handoff_priority="P1_URGENT",
                    one_line_reason=reason,
                    decision_trace=trace,
                )
                return {
                    "decision_result": decision.model_dump(),
                    "assistant_reply": reply,
                    "messages": _append_msg(state, "assistant", reply),
                    "events": _append_event(state, "slot_full_alternatives_offered", slot=target_slot),
                    "needs_human": True,
                    "handoff_priority": "P1_URGENT",
                    "handoff_category": "slot_full",
                    "handoff_reason": reason,
                    "route": "handoff",
                }

            chosen = available[0]
            trace.append(
                DecisionCandidate(
                    technician_id=chosen["technician_id"],
                    technician_name=chosen["name"],
                    slot_id=target_slot,
                    outcome="selected",
                    reason=f"skill_match ({appliance}) + open slot",
                )
            )
            reason = (
                f"Rescheduled {visit_id} to {chosen['technician_id']} ({chosen['name']}) "
                f"at {target_slot} — skill-matched and free."
            )
            pg.assign_slot_atomic(
                visit_id=visit_id,
                technician_id=chosen["technician_id"],
                visit_date=visit_date,
                slot_id=target_slot,
                status="confirmed",
                assignment_source="rescheduled",
                decision_reason=reason,
            )
            reply = (
                f"Done! Your visit is rescheduled to {target_slot} with technician {chosen['name']}."
            )
            decision = ScheduleDecision(
                action="assign_new_slot",
                visit_id=visit_id,
                assigned_technician_id=chosen["technician_id"],
                assigned_slot_id=target_slot,
                needs_human=False,
                one_line_reason=reason,
                decision_trace=trace,
            )
            return {
                "decision_result": decision.model_dump(),
                "assistant_reply": reply,
                "messages": _append_msg(state, "assistant", reply),
                "events": _append_event(state, "slot_rescheduled", tech=chosen["technician_id"], slot=target_slot),
                "route": "close",
            }

        # C) Confirm existing pre-booked slot
        tech_id = state.get("assigned_technician_id") or "T1"
        tech_name = state.get("assigned_technician_name") or tech_id
        reason = (
            f"Confirmed {visit_id} with {tech_id} ({tech_name}) at {state['booked_slot']}"
            + (" (with grounded FAQ reply)." if state.get("rag_found") else ".")
        )
        pg.confirm_existing_slot(visit_id, reason)
        reply = (
            f"Confirmed! {tech_name} will visit tomorrow during {state['booked_slot']}."
            if not state.get("rag_found")
            else f"{state.get('assistant_reply', '')} Your {state['booked_slot']} slot with {tech_name} is confirmed."
        )
        decision = ScheduleDecision(
            action="keep_confirmed",
            visit_id=visit_id,
            assigned_technician_id=tech_id,
            assigned_slot_id=state["booked_slot"],
            needs_human=False,
            one_line_reason=reason,
            decision_trace=[
                DecisionCandidate(
                    technician_id=tech_id,
                    technician_name=tech_name,
                    slot_id=state["booked_slot"],
                    outcome="selected",
                    reason="existing pre-booked slot confirmed by customer",
                )
            ],
        )
        return {
            "decision_result": decision.model_dump(),
            "assistant_reply": reply,
            "messages": _append_msg(state, "assistant", reply),
            "events": _append_event(state, "slot_confirmed"),
            "route": "close",
        }

    def human_handoff(state: CallState) -> dict[str, Any]:
        # Persist ticket & Mongo log BEFORE interrupt() so live ops queue sees it immediately!
        ticket_id = state.get("handoff_ticket_id")
        if ticket_id is None:
            ticket_id = pg.create_handoff_ticket(
                thread_id=state["thread_id"],
                call_id=state["call_id"],
                visit_id=state["visit_id"],
                customer_id=state["customer_id"],
                priority=state.get("handoff_priority") or "P2_STANDARD",
                category=state.get("handoff_category") or "general",
                reason=state.get("handoff_reason") or "Escalated for human review.",
            )
        state_copy = dict(state)
        state_copy["handoff_ticket_id"] = ticket_id
        state_copy["needs_human"] = True
        latency_ms = _persist_mongo_snapshot(mongo, state_copy)  # type: ignore[arg-type]

        # Real LangGraph human-in-the-loop pause — resumes cleanly via Command(resume=...)
        resolution = interrupt(
            {
                "handoff_ticket_id": ticket_id,
                "visit_id": state["visit_id"],
                "customer_name": state["customer_name"],
                "priority": state.get("handoff_priority") or "P2_STANDARD",
                "category": state.get("handoff_category") or "general",
                "reason": state.get("handoff_reason"),
                "latency_ms": latency_ms,
            }
        )
        note = resolution.get("note", "Resolved by operator") if isinstance(resolution, dict) else str(resolution)
        pg.resolve_handoff_ticket(state["thread_id"], note)
        return {
            "handoff_ticket_id": ticket_id,
            "human_resolution": resolution if isinstance(resolution, dict) else {"note": note},
            "events": _append_event(state, "human_handoff_resolved", note=note),
            "route": "close",
        }

    def persist_and_close(state: CallState) -> dict[str, Any]:
        latency_ms = _persist_mongo_snapshot(mongo, state)
        return {"latency_ms": latency_ms, "route": "done"}

    return {
        "pre_call_guard": pre_call_guard,
        "calling_agent": calling_agent,
        "safety_and_intent_guard": safety_and_intent_guard,
        "faq_rag_agent": faq_rag_agent,
        "detail_agent": detail_agent,
        "decision_agent": decision_agent,
        "human_handoff": human_handoff,
        "persist_and_close": persist_and_close,
    }


def _state_with_msg(state: CallState, role: str, content: str) -> CallState:
    return {"messages": _append_msg(state, role, content)}  # type: ignore[return-value]
