"""Unit tests for all 8 required cases + DND block + Hindi extraction using an in-memory fake PG."""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from app.agent.graph import build_voice_graph, is_interrupted, make_initial_state, resume_handoff
from app.rag import MultilingualFaqRag

SEED_PATH = Path(__file__).resolve().parent.parent / "data" / "seed_data.json"


class FakePostgresRepo:
    """Lightweight in-memory mirror of PostgresRepository for fast DB-free CI tests."""

    def __init__(self) -> None:
        seed = json.loads(SEED_PATH.read_text(encoding="utf-8"))
        self.visit_date = date.today() + timedelta(days=1)
        self.slots = seed["slots"]
        self.technicians = {t["technician_id"]: t for t in seed["technicians"]}
        self.customers = {
            c["customer_id"]: {**c, "do_not_call": False} for c in seed["customers"]
        }
        self.visits = {
            v["visit_id"]: {
                **v,
                "visit_date": self.visit_date,
                "original_slot_id": v["slot_id"],
                "status": "booked",
            }
            for v in seed["booked_visits"]
        }
        self.assignments: list[dict[str, Any]] = [
            {
                "visit_id": v["visit_id"],
                "technician_id": v["technician_id"],
                "slot_id": v["slot_id"],
                "status": "pending",
                "decision_reason": "pre_booked",
            }
            for v in seed["booked_visits"]
        ]
        self.waiting_list = [
            {**w, "status": "waiting"} for w in seed["waiting_list"]
        ]
        self.call_responses: list[dict[str, Any]] = []
        self.handoffs: list[dict[str, Any]] = []

    def get_visit_context(self, visit_id: str) -> dict[str, Any] | None:
        v = self.visits.get(visit_id)
        if not v:
            return None
        c = self.customers[v["customer_id"]]
        active = next(
            (a for a in self.assignments if a["visit_id"] == visit_id and a["status"] in ("pending", "confirmed", "assigned")),
            None,
        )
        tech_id = active["technician_id"] if active else None
        return {
            "visit_id": visit_id,
            "visit_date": v["visit_date"],
            "appliance_type": v["appliance_type"],
            "original_slot_id": v["original_slot_id"],
            "visit_status": v["status"],
            "customer_id": c["customer_id"],
            "customer_name": c["name"],
            "preferred_language": c["preferred_language"],
            "landmark": c.get("landmark"),
            "do_not_call": c["do_not_call"],
            "technician_id": tech_id,
            "technician_name": self.technicians[tech_id]["name"] if tech_id else None,
            "current_slot_id": active["slot_id"] if active else None,
        }

    def log_call_response(self, **kwargs: Any) -> None:
        self.call_responses.append(kwargs)

    def mark_do_not_call(self, customer_id: str, reason: str) -> None:
        self.customers[customer_id]["do_not_call"] = True
        self.customers[customer_id]["dnc_reason"] = reason

    def update_visit_status(self, visit_id: str, status: str) -> None:
        self.visits[visit_id]["status"] = status

    def confirm_existing_slot(self, visit_id: str, reason: str) -> None:
        for a in self.assignments:
            if a["visit_id"] == visit_id and a["status"] in ("pending", "confirmed", "assigned"):
                a["status"] = "confirmed"
                a["decision_reason"] = reason
        self.visits[visit_id]["status"] = "confirmed"

    def get_slot_matrix(self, visit_date: date) -> dict[str, Any]:
        occupied = {
            (a["technician_id"], a["slot_id"]): a
            for a in self.assignments
            if a["status"] in ("pending", "confirmed", "assigned")
        }
        return {
            "slots": self.slots,
            "technicians": [
                {"technician_id": t["technician_id"], "name": t["name"], "zone": t["zone"], "skills": t["skills"]}
                for t in self.technicians.values()
            ],
            "occupied": occupied,
        }

    def release_visit_slot(self, visit_id: str, visit_status: str, reason: str) -> dict[str, Any] | None:
        freed = None
        for a in self.assignments:
            if a["visit_id"] == visit_id and a["status"] in ("pending", "confirmed", "assigned"):
                a["status"] = "cancelled"
                a["decision_reason"] = reason
                freed = dict(a)
        self.visits[visit_id]["status"] = visit_status
        return freed

    def backfill_freed_slot_from_waitlist(self, *, technician_id: str, visit_date: date, slot_id: str, freed_from_visit_id: str) -> dict[str, Any] | None:
        skills = set(self.technicians[technician_id]["skills"])
        cands = [
            w for w in self.waiting_list
            if w["status"] == "waiting"
            and not self.customers[w["customer_id"]]["do_not_call"]
            and w["appliance_type"] in skills
        ]
        cands.sort(key=lambda w: (w["preferred_slot_id"] == slot_id, w["priority_score"]), reverse=True)
        if not cands:
            return None
        wl = cands[0]
        wl["status"] = "promoted"
        cust = self.customers[wl["customer_id"]]
        self.assignments.append(
            {"visit_id": f"V_{wl['waitlist_id']}", "technician_id": technician_id, "slot_id": slot_id, "status": "assigned"}
        )
        return {
            "waitlist_id": wl["waitlist_id"],
            "customer_name": cust["name"],
            "appliance_type": wl["appliance_type"],
            "technician_id": technician_id,
            "slot_id": slot_id,
            "priority_score": wl["priority_score"],
        }

    def create_handoff_ticket(self, **kwargs: Any) -> int:
        tid = len(self.handoffs) + 1
        self.handoffs.append({"id": tid, **kwargs, "status": "open"})
        return tid

    def resolve_handoff_ticket(self, thread_id: str, note: str) -> None:
        for h in self.handoffs:
            if h["thread_id"] == thread_id:
                h["status"] = "resolved"
                h["note"] = note


def _run(visit_id: str, dtmf: list[str], texts: list[str]):
    pg = FakePostgresRepo()
    rag = MultilingualFaqRag(use_dense_embeddings=False)
    graph = build_voice_graph(pg=pg, mongo=None, rag=rag, use_llm=False)  # type: ignore[arg-type]
    ctx = pg.get_visit_context(visit_id)
    state = make_initial_state(ctx, dtmf_inputs=dtmf, user_inputs=texts, run_tag="unit")  # type: ignore[arg-type]
    res = graph.invoke(state, config={"configurable": {"thread_id": state["thread_id"]}})
    return res, pg, graph, state["thread_id"]


def test_case1_invalid_key_7() -> None:
    res, pg, graph, tid = _run("V02", ["7", "7"], [])
    assert res["needs_human"] is True
    assert res["handoff_category"] == "invalid_dtmf"
    assert is_interrupted(graph, tid) is True
    assert res["llm_calls_made"] == 0
    assert [r["event_type"] for r in pg.call_responses] == ["invalid_key", "invalid_key"]


def test_case2_no_answer() -> None:
    res, pg, _, _ = _run("V05", ["no_answer", "no_answer"], [])
    assert res["needs_human"] is True
    assert res["handoff_category"] == "no_answer"
    assert pg.visits["V05"]["status"] == "unconfirmed_no_answer"
    assert res["llm_calls_made"] == 0


def test_case3_press1_then_not_home_backfills_w01() -> None:
    res, pg, _, _ = _run("V04", ["1"], ["Actually, I will not be home tomorrow"])
    events = [r["event_type"] for r in pg.call_responses]
    assert "dtmf_confirm" in events
    assert "followup_cancel_override" in events
    assert res["intent_reversed"] is True
    assert res["decision_result"]["backfilled_waitlist_id"] == "W01"
    assert pg.visits["V04"]["status"] == "cancelled"


def test_case4_vague_after_lunch_clarifies_then_escalates() -> None:
    res, _, _, _ = _run("V06", ["3"], ["Come sometime after lunch, maybe", "Maybe late afternoon, not sure"])
    assert res["needs_human"] is True
    assert res["handoff_category"] == "ambiguous_slot"
    assert res["clarification_attempts"] == 2


def test_case5_full_slot_offers_alternatives_and_reject_trace() -> None:
    res, _, _, _ = _run("V07", ["3"], ["AC issue, please come 09:00-11:00"])
    assert res["needs_human"] is True
    assert res["handoff_category"] == "slot_full"
    alts = res["decision_result"]["offered_alternatives"]
    assert any("16:00-18:00" in a and "T1" in a for a in alts)
    trace = res["decision_result"]["decision_trace"]
    assert any("skill_mismatch" in c["reason"] for c in trace)
    assert any("slot_full" in c["reason"] for c in trace)


def test_case6_burning_smell_p0_interrupt_and_resume() -> None:
    res, pg, graph, tid = _run("V09", ["1"], ["There is a burning smell from the washing machine"])
    assert res["safety_emergency"] is True
    assert res["handoff_priority"] == "P0_SAFETY"
    assert res["llm_calls_made"] == 0
    assert is_interrupted(graph, tid) is True
    resume_handoff(graph, tid, "Safety specialist called customer")
    assert is_interrupted(graph, tid) is False
    assert pg.handoffs[0]["status"] == "resolved"


def test_case7_unknown_repair_cost_rag_miss() -> None:
    res, _, _, _ = _run("V08", ["1"], ["How much will the drum PCB repair cost?"])
    assert res["rag_found"] is False
    assert res["needs_human"] is True
    assert res["handoff_category"] == "rag_unknown"
    assert "299" in res["assistant_reply"]


def test_case8_dnd_persists_and_blocks_redial() -> None:
    res, pg, graph, _ = _run("V10", ["1"], ["Do not call me again"])
    assert res["opted_out"] is True
    assert pg.customers["C10"]["do_not_call"] is True
    assert res["llm_calls_made"] == 0

    ctx_after = pg.get_visit_context("V10")
    redial_state = make_initial_state(ctx_after, dtmf_inputs=["1"], user_inputs=[], run_tag="redial")  # type: ignore[arg-type]
    rd = graph.invoke(redial_state, config={"configurable": {"thread_id": redial_state["thread_id"]}})
    assert rd["decision_result"]["action"] == "dnd_suppress"
    assert rd["llm_calls_made"] == 0


def test_bonus_positive_rag_and_hindi_extraction() -> None:
    res_rag, _, _, _ = _run("V01", ["1"], ["What is the visiting charge?"])
    assert res_rag["rag_found"] is True
    assert "299" in res_rag["assistant_reply"]

    res_hi, _, _, _ = _run("V03", ["1"], ["फ्रिज ठीक से ठंडा नहीं हो रहा, राजेंद्र नगर मेट्रो गेट 2 के पास, सुबह 9 से 11 बजे"])
    assert res_hi["extracted_details"]["language"] == "hi"
    assert res_hi["extracted_details"]["preferred_slot_id"] == "09:00-11:00"
