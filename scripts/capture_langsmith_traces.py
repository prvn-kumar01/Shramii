"""Generate 1 successful + 1 instructive FAILED LangSmith trace (with local JSON backups)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import psycopg
from langsmith import traceable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.graph import build_voice_graph, make_initial_state
from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.db.seed import reset_all_databases
from app.rag import MultilingualFaqRag

# Ensure LangSmith tracing flag is visible to the SDK even if invoked after imports
get_settings()


@traceable(name="shramii_success_happy_path", tags=["assignment", "success", "rag_hit"])
def run_success_trace(pg: PostgresRepository, mongo: MongoRepository, rag: MultilingualFaqRag) -> dict:
    reset_all_databases(pg=pg, mongo=mongo, reset_mongo=False)
    graph = build_voice_graph(pg=pg, mongo=mongo, rag=rag, use_llm=get_settings().has_groq_key)
    ctx = pg.get_visit_context("V01")
    state = make_initial_state(
        ctx,  # type: ignore[arg-type]
        dtmf_inputs=["1"],
        user_inputs=["What is the visiting charge?"],
        run_tag="trace_success",
    )
    return graph.invoke(state, config={"configurable": {"thread_id": state["thread_id"]}})


@traceable(name="shramii_failed_double_booking_guard", tags=["assignment", "failure_demo", "postgres_guard"])
def run_failure_trace(pg: PostgresRepository) -> None:
    """Intentionally attempt to double-book T1/09:00-11:00 to show a real red LangSmith trace.

    Root cause: V01 already holds an active assignment on (T1, tomorrow, 09:00-11:00).
    Protection: PostgreSQL partial unique index uq_active_technician_slot raises UniqueViolation.
    """
    target = get_settings().target_date
    pg.release_visit_slot("V07", "cancelled", "Trace prep")
    # Raises psycopg.errors.UniqueViolation -> recorded as ERROR (red) in LangSmith!
    pg.try_book_raw_slot(
        visit_id="V07",
        technician_id="T1",
        visit_date=target,
        slot_id="09:00-11:00",
        reason="Intentional double-booking attempt for LangSmith failure trace",
    )


def main() -> None:
    settings = get_settings()
    if not settings.langsmith_api_key or settings.langsmith_api_key.startswith("your_"):
        print("WARN: LANGSMITH_API_KEY missing in .env — traces will run locally only.")

    pg = PostgresRepository()
    mongo = MongoRepository()
    mongo.init_collections()
    rag = MultilingualFaqRag(use_dense_embeddings=settings.has_groq_key)
    traces_dir = PROJECT_ROOT / "docs" / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    try:
        success_res = run_success_trace(pg, mongo, rag)
        (traces_dir / "success_trace_snapshot.json").write_text(
            json.dumps(
                {
                    "run_name": "shramii_success_happy_path",
                    "visit_id": success_res.get("visit_id"),
                    "rag_found": success_res.get("rag_found"),
                    "decision": success_res.get("decision_result"),
                    "llm_calls_made": success_res.get("llm_calls_made"),
                    "latency_ms": success_res.get("latency_ms"),
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        print("OK: Captured SUCCESS trace (shramii_success_happy_path).")

        try:
            run_failure_trace(pg)
        except psycopg.IntegrityError as exc:
            (traces_dir / "failed_trace_snapshot.json").write_text(
                json.dumps(
                    {
                        "run_name": "shramii_failed_double_booking_guard",
                        "exception": type(exc).__name__,
                        "error_message": str(exc).splitlines()[0],
                        "root_cause": "Attempted to assign V07 to (T1, tomorrow, 09:00-11:00) while V01 holds active slot.",
                        "fix": "Decision Agent checks live Postgres slot matrix before booking; partial unique index enforces atomicity at DB layer.",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"OK: Captured FAILED trace ({type(exc).__name__}) — check LangSmith UI for red run.")
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
