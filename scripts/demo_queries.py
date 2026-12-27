"""Run the exact demo queries required by the assignment (PostgreSQL + MongoDB)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import TOMORROW_SCHEDULE_SQL, PostgresRepository

console = Console()


def main() -> None:
    settings = get_settings()
    target = settings.target_date
    pg = PostgresRepository()
    mongo = MongoRepository()
    try:
        console.rule("[bold cyan]PostgreSQL Query — Tomorrow's Schedule by Technician")
        console.print(f"[dim]{TOMORROW_SCHEDULE_SQL.strip()}[/dim]")
        rows = pg.get_schedule_by_technician(target)
        tbl = Table(title=f"Schedule for {target.isoformat()} ({len(rows)} active assignments)")
        for col in ["Tech", "Slot", "Visit", "Customer", "Appliance", "Status", "Source", "Reason"]:
            tbl.add_column(col, overflow="fold")
        for r in rows:
            tbl.add_row(
                f"{r['technician_id']} ({r['technician_name']})",
                r["slot_id"],
                r["visit_id"],
                r["customer_name"],
                r["appliance_type"],
                r["slot_status"],
                r["assignment_source"],
                r["decision_reason"],
            )
        console.print(tbl)

        console.rule("[bold magenta]MongoDB Sample Document (agent_decision_logs)")
        sample = mongo.find_sample_document()
        console.print_json(json.dumps(sample, default=str) if sample else "{}")

        console.rule("[bold red]MongoDB Query — db.agent_decision_logs.find({ needs_human: true })")
        escalations = mongo.find_human_escalations()
        etbl = Table(title=f"Human Escalations ({len(escalations)})")
        for col in ["Priority", "Visit", "Customer", "Action", "LLM Calls", "Latency(ms)", "One-Line Reason"]:
            etbl.add_column(col, overflow="fold")
        for doc in escalations:
            etbl.add_row(
                str(doc.get("handoff_priority") or "—"),
                doc["visit_id"],
                doc.get("customer_name", ""),
                doc.get("action", ""),
                str(doc.get("llm_calls_made", 0)),
                str(doc.get("latency_ms", 0)),
                doc["one_line_reason"],
            )
        console.print(etbl)
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
