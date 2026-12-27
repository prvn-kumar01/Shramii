"""Run all 10 tomorrow visits + waitlist backfill end-to-end through LangGraph."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.graph import build_voice_graph, get_interrupt_payload, make_initial_state
from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.db.seed import reset_all_databases
from app.rag import MultilingualFaqRag

console = Console()

# Deterministic scripts for all 10 booked visits covering the entire assignment rubric
BATCH_SCENARIOS: dict[str, tuple[list[str], list[str], str]] = {
    "V01": (["1"], ["What is the visiting charge?"], "Happy path EN + positive RAG"),
    "V02": (["7", "7"], [], "Case 1: Presses 7 (twice)"),
    "V03": (["1"], ["फ्रिज ठीक से ठंडा नहीं हो रहा, राजेंद्र नगर मेट्रो गेट 2 के पास, सुबह 9 से 11 बजे"], "Hindi Devanagari confirm"),
    "V04": (["1"], ["Actually, I will not be home tomorrow"], "Case 3: DTMF 1 -> cancel -> backfill W01"),
    "V05": (["no_answer", "no_answer"], [], "Case 2: No answer (2 attempts)"),
    "V06": (["3"], ["Come sometime after lunch, maybe", "Maybe late afternoon, not sure"], "Case 4: Vague slot"),
    "V07": (["3"], ["AC cooling issue, Forum Mall ke paas, please come 09:00-11:00"], "Case 5: Slot full (09:00-11:00)"),
    "V08": (["1"], ["How much will the drum PCB repair cost?"], "Case 7: Unknown repair cost (RAG miss)"),
    "V09": (["1"], ["There is a burning smell coming from the washing machine"], "Case 6: Burning smell (P0 safety)"),
    "V10": (["1"], ["Do not call me again"], "Case 8: DND opt-out"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all 10 booked visits through LangGraph.")
    parser.add_argument("--offline", action="store_true", help="Use deterministic offline mode (no Groq API).")
    args = parser.parse_args()

    settings = get_settings()
    use_llm = (not args.offline) and settings.has_groq_key
    if not use_llm:
        console.print("[yellow]Running in offline deterministic mode (set GROQ_API_KEY for live Groq LLM).[/yellow]")

    pg = PostgresRepository()
    mongo = MongoRepository()
    try:
        target = reset_all_databases(pg=pg, mongo=mongo, reset_mongo=True)
        rag = MultilingualFaqRag(use_dense_embeddings=use_llm)
        graph = build_voice_graph(pg=pg, mongo=mongo, rag=rag, use_llm=use_llm)

        console.rule(f"[bold cyan]Running 10-Visit Confirmation Batch ({target.isoformat()})")
        summary = Table(title="Batch Call Outcomes & Fast-Path Metrics")
        for col in ["Visit", "Scenario", "DTMF", "Outcome", "Needs Human", "LLM Calls", "Latency(ms)", "Paused?"]:
            summary.add_column(col, overflow="fold")

        for visit_id in pg.list_booked_visit_ids(target):
            ctx = pg.get_visit_context(visit_id)
            dtmf, texts, label = BATCH_SCENARIOS[visit_id]
            state = make_initial_state(ctx, dtmf_inputs=dtmf, user_inputs=texts, run_tag="batch")  # type: ignore[arg-type]
            res = graph.invoke(state, config={"configurable": {"thread_id": state["thread_id"]}})
            payload = get_interrupt_payload(graph, state["thread_id"])
            paused = payload is not None
            latency_ms = float((payload or {}).get("latency_ms") or res.get("latency_ms") or 0.0)
            decision = res.get("decision_result") or {}
            outcome = decision.get("action") or ("escalate_human" if res.get("needs_human") else "done")
            summary.add_row(
                visit_id,
                label,
                ",".join(res.get("dtmf_history") or []),
                outcome,
                "YES" if res.get("needs_human") else "no",
                str(res.get("llm_calls_made", 0)),
                f"{latency_ms:.1f}",
                "interrupt()" if paused else "no",
            )
        console.print(summary)

        # Show DND re-dial proof for V10 immediately
        v10_ctx = pg.get_visit_context("V10")
        redial_state = make_initial_state(v10_ctx, dtmf_inputs=["1"], user_inputs=["Hello"], run_tag="redial_dnd")  # type: ignore[arg-type]
        redial_res = graph.invoke(redial_state, config={"configurable": {"thread_id": redial_state["thread_id"]}})
        console.print(
            f"\n[bold green]DND Re-dial Guard Proof (V10):[/bold green] "
            f"{redial_res['assistant_reply']} (llm_calls={redial_res.get('llm_calls_made', 0)})"
        )

        # Print resulting schedule & waiting list
        sched = pg.get_schedule_by_technician(target)
        stbl = Table(title=f"Final Active Schedule ({len(sched)} assignments)")
        for col in ["Tech", "Slot", "Visit", "Customer", "Appliance", "Source", "Status", "Reason"]:
            stbl.add_column(col, overflow="fold")
        for r in sched:
            stbl.add_row(
                r["technician_id"],
                r["slot_id"],
                r["visit_id"],
                r["customer_name"],
                r["appliance_type"],
                r["assignment_source"],
                r["slot_status"],
                r["decision_reason"],
            )
        console.print(stbl)

        wtbl = Table(title="Waiting List After Backfill")
        for col in ["ID", "Customer", "Appliance", "Pref Slot", "Priority", "Status"]:
            wtbl.add_column(col)
        for w in pg.get_waiting_list(target):
            wtbl.add_row(
                w["waitlist_id"],
                w["customer_name"],
                w["appliance_type"],
                w["preferred_slot_id"] or "—",
                str(w["priority_score"]),
                w["status"],
            )
        console.print(wtbl)
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
