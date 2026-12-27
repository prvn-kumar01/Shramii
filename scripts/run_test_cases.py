"""Run all 12 scenarios (8 required + 4 bonus proofs) & generate results/test_cases_output.md."""

from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path
from typing import Any

import psycopg
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.graph import (
    build_voice_graph,
    get_interrupt_payload,
    make_initial_state,
    resume_handoff,
)
from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.db.seed import reset_all_databases
from app.rag import MultilingualFaqRag

console = Console()


def _run_case(
    *,
    pg: PostgresRepository,
    mongo: MongoRepository,
    rag: MultilingualFaqRag,
    use_llm: bool,
    visit_id: str,
    dtmf: list[str],
    texts: list[str],
    tag: str,
) -> tuple[dict[str, Any], Any, str]:
    reset_all_databases(pg=pg, mongo=mongo, reset_mongo=False)
    graph = build_voice_graph(pg=pg, mongo=mongo, rag=rag, use_llm=use_llm)
    ctx = pg.get_visit_context(visit_id)
    state = make_initial_state(ctx, dtmf_inputs=dtmf, user_inputs=texts, run_tag=tag)  # type: ignore[arg-type]
    result = graph.invoke(state, config={"configurable": {"thread_id": state["thread_id"]}})
    return result, graph, state["thread_id"]


def _test_concurrent_double_booking(pg: PostgresRepository, mongo: MongoRepository) -> tuple[bool, str]:
    target = reset_all_databases(pg=pg, mongo=mongo, reset_mongo=False)
    # Free T1/16:00-18:00 (already empty in seed data!) and race two visits into it simultaneously
    barrier = threading.Barrier(2)
    errors: list[str] = []
    successes: list[str] = []

    def worker(visit_id: str) -> None:
        barrier.wait()
        try:
            pg.try_book_raw_slot(
                visit_id=visit_id,
                technician_id="T1",
                visit_date=target,
                slot_id="16:00-18:00",
                reason=f"Concurrent race test by {visit_id}",
            )
            successes.append(visit_id)
        except psycopg.IntegrityError as exc:
            errors.append(f"{visit_id}: {type(exc).__name__} (uq_active_technician_slot)")

    # First release V07 and V08 so they have no active visit_id clash
    pg.release_visit_slot("V07", "cancelled", "Race prep")
    pg.release_visit_slot("V08", "cancelled", "Race prep")

    t1 = threading.Thread(target=worker, args=("V07",))
    t2 = threading.Thread(target=worker, args=("V08",))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    passed = len(successes) == 1 and len(errors) == 1
    note = f"1 booked ({successes}), 1 blocked ({errors[0] if errors else 'none'})"
    return passed, note


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    settings = get_settings()
    use_llm = (not args.offline) and settings.has_groq_key
    pg = PostgresRepository()
    mongo = MongoRepository()
    mongo.init_collections()
    rag = MultilingualFaqRag(use_dense_embeddings=use_llm)

    results_rows: list[dict[str, Any]] = []

    try:
        specs = [
            ("Case 1", "Presses 7 (invalid key)", "V02", ["7", "7"], []),
            ("Case 2", "Does not answer (2 attempts)", "V05", ["no_answer", "no_answer"], []),
            ("Case 3", "Presses 1, then 'not home' (backfill W01)", "V04", ["1"], ["Actually, I will not be home tomorrow"]),
            ("Case 4", "Says 'after lunch, maybe' (clarify -> escalate)", "V06", ["3"], ["Come sometime after lunch, maybe", "Maybe late afternoon, not sure"]),
            ("Case 5", "Requests full slot 09:00-11:00", "V07", ["3"], ["AC cooling issue, Forum Mall ke paas, please come 09:00-11:00"]),
            ("Case 6", "Burning smell (P0 safety)", "V09", ["1"], ["There is a burning smell from the washing machine"]),
            ("Case 7", "Unknown repair cost (RAG miss)", "V08", ["1"], ["How much will the drum PCB repair cost?"]),
            ("Case 8", "Do not call me again (DND)", "V10", ["1"], ["Do not call me again"]),
            ("Bonus 9", "Positive RAG (EN visiting fee)", "V01", ["1"], ["What is the visiting charge?"]),
            ("Bonus 10", "Hindi/Devanagari extraction", "V03", ["1"], ["फ्रिज ठीक से ठंडा नहीं हो रहा, राजेंद्र नगर मेट्रो गेट 2 के पास, सुबह 9 से 11 बजे"]),
        ]

        for cid, desc, vid, dtmf, texts in specs:
            res, graph, tid = _run_case(
                pg=pg, mongo=mongo, rag=rag, use_llm=use_llm,
                visit_id=vid, dtmf=dtmf, texts=texts, tag=cid.lower().replace(" ", "_"),
            )
            payload = get_interrupt_payload(graph, tid)
            paused = payload is not None
            latency_ms = float(
                (payload or {}).get("latency_ms") or res.get("latency_ms") or 0.0
            )
            decision = res.get("decision_result") or {}
            reason = decision.get("one_line_reason") or res.get("handoff_reason") or res.get("assistant_reply", "")
            passed = False

            if cid == "Case 1":
                passed = res.get("needs_human") and res.get("handoff_category") == "invalid_dtmf" and paused
            elif cid == "Case 2":
                passed = res.get("needs_human") and res.get("handoff_category") == "no_answer"
            elif cid == "Case 3":
                evts = [r["event_type"] for r in pg.get_call_responses_for_visit("V04")]
                passed = (
                    "dtmf_confirm" in evts
                    and "followup_cancel_override" in evts
                    and decision.get("backfilled_waitlist_id") == "W01"
                )
            elif cid == "Case 4":
                passed = res.get("needs_human") and res.get("handoff_category") == "ambiguous_slot"
            elif cid == "Case 5":
                passed = res.get("needs_human") and res.get("handoff_category") == "slot_full" and bool(decision.get("offered_alternatives"))
            elif cid == "Case 6":
                passed = res.get("safety_emergency") and res.get("handoff_priority") == "P0_SAFETY" and paused
                # Prove LangGraph interrupt() genuinely resumes after human operator resolves!
                resume_handoff(graph, tid, "Called customer, advised unplugging & dispatched safety team")
                if get_interrupt_payload(graph, tid) is not None:
                    passed = False
            elif cid == "Case 7":
                passed = res.get("rag_found") is False and res.get("needs_human")
            elif cid == "Case 8":
                ctx_after = pg.get_visit_context("V10")
                passed = bool(ctx_after and ctx_after["do_not_call"]) and res.get("opted_out")
            elif cid == "Bonus 9":
                passed = res.get("rag_found") is True and "299" in (res.get("assistant_reply") or "")
            elif cid == "Bonus 10":
                ext = res.get("extracted_details") or {}
                passed = ext.get("language") == "hi" and ext.get("preferred_slot_id") == "09:00-11:00"

            results_rows.append(
                {
                    "id": cid,
                    "scenario": desc,
                    "visit": vid,
                    "status": "PASS" if passed else "FAIL",
                    "needs_human": bool(res.get("needs_human")),
                    "llm_calls": int(res.get("llm_calls_made", 0)),
                    "latency_ms": latency_ms,
                    "reason": reason,
                }
            )

        # Bonus 11: DND re-dial guard proof (re-run immediately after Case 8 without resetting)
        reset_all_databases(pg=pg, mongo=mongo, reset_mongo=False)
        pg.mark_do_not_call("C10", "Prior opt-out")
        graph = build_voice_graph(pg=pg, mongo=mongo, rag=rag, use_llm=use_llm)
        v10_ctx = pg.get_visit_context("V10")
        st = make_initial_state(v10_ctx, dtmf_inputs=["1"], user_inputs=[], run_tag="dnd_redial")  # type: ignore[arg-type]
        rd = graph.invoke(st, config={"configurable": {"thread_id": st["thread_id"]}})
        results_rows.append(
            {
                "id": "Bonus 11",
                "scenario": "Pre-call DND blocks re-dial",
                "visit": "V10",
                "status": "PASS" if (rd.get("opted_out") and rd.get("llm_calls_made", 0) == 0) else "FAIL",
                "needs_human": False,
                "llm_calls": int(rd.get("llm_calls_made", 0)),
                "latency_ms": float(rd.get("latency_ms", 0.0)),
                "reason": (rd.get("decision_result") or {}).get("one_line_reason", rd.get("assistant_reply", "")),
            }
        )

        # Bonus 12: 2-thread concurrent double-booking race proof
        race_ok, race_note = _test_concurrent_double_booking(pg, mongo)
        results_rows.append(
            {
                "id": "Bonus 12",
                "scenario": "Concurrent double-booking race test",
                "visit": "V07/V08",
                "status": "PASS" if race_ok else "FAIL",
                "needs_human": False,
                "llm_calls": 0,
                "latency_ms": 0.0,
                "reason": race_note,
            }
        )

        # Display table
        tbl = Table(title=f"12-Scenario Evaluation Scorecard (mode={'LIVE GROQ' if use_llm else 'OFFLINE'})")
        for col in ["ID", "Scenario", "Status", "Human?", "LLM Calls", "Latency(ms)", "One-Line Outcome"]:
            tbl.add_column(col, overflow="fold")
        for r in results_rows:
            color = "green" if r["status"] == "PASS" else "red"
            tbl.add_row(
                r["id"],
                r["scenario"],
                f"[{color}]{r['status']}[/{color}]",
                "YES" if r["needs_human"] else "no",
                str(r["llm_calls"]),
                str(r["latency_ms"]),
                r["reason"],
            )
        console.print(tbl)

        # Write Markdown report
        out_path = PROJECT_ROOT / "results" / "test_cases_output.md"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode_str = "Live Groq + LangSmith" if use_llm else "Offline Deterministic"
        lines = [
            f"# Test Cases & 12-Scenario Scorecard ({mode_str})",
            "",
            "| ID | Scenario | Visit | Status | Needs Human | LLM Calls | Latency (ms) | One-Line Outcome |",
            "| --- | --- | --- | :---: | :---: | ---: | ---: | --- |",
        ]
        for r in results_rows:
            lines.append(
                f"| {r['id']} | {r['scenario']} | `{r['visit']}` | **{r['status']}** | "
                f"{'YES' if r['needs_human'] else 'no'} | {r['llm_calls']} | {r['latency_ms']:.1f} | "
                f"{r['reason'].replace('|', '/')} |"
            )
        passed_count = sum(1 for r in results_rows if r["status"] == "PASS")
        lines.extend(["", f"**Total Passed:** {passed_count}/{len(results_rows)}"])
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.print(f"\nSaved scorecard to [cyan]{out_path}[/cyan]")

        if passed_count != len(results_rows):
            sys.exit(1)
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
