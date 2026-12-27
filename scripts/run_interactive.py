"""Interactive Rich CLI simulator for live 3-minute demos (EN / Hindi / Hinglish)."""

from __future__ import annotations

import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.agent.graph import build_voice_graph, is_interrupted, make_initial_state, resume_handoff
from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.rag import MultilingualFaqRag
from app.telephony import SimulatedTextAdapter

console = Console()


def main() -> None:
    settings = get_settings()
    use_llm = settings.has_groq_key
    pg = PostgresRepository()
    mongo = MongoRepository()
    mongo.init_collections()
    rag = MultilingualFaqRag(use_dense_embeddings=use_llm)
    graph = build_voice_graph(pg=pg, mongo=mongo, rag=rag, use_llm=use_llm)
    adapter = SimulatedTextAdapter()

    try:
        visit_id = Prompt.ask("Enter Visit ID to simulate", default="V01")
        ctx = pg.get_visit_context(visit_id)
        if not ctx:
            console.print(f"[red]Visit {visit_id} not found. Run scripts/seed_db.py first.[/red]")
            return

        console.print(
            Panel(
                adapter.ivr_prompt(
                    ctx["customer_name"],
                    ctx["appliance_type"],
                    ctx["current_slot_id"] or ctx["original_slot_id"],
                ),
                title=f"Outbound Call -> {ctx['customer_name']} ({visit_id})",
                border_style="cyan",
            )
        )

        dtmf = Prompt.ask("DTMF input (1/2/3/7/no_answer)", default="1")
        user_texts: list[str] = []
        if dtmf in {"1", "3"}:
            reply = Prompt.ask("Customer follow-up reply (English / Hindi / Hinglish)")
            if reply.strip():
                user_texts.append(reply.strip())

        state = make_initial_state(ctx, dtmf_inputs=[dtmf], user_inputs=user_texts, run_tag="interactive")
        res = graph.invoke(state, config={"configurable": {"thread_id": state["thread_id"]}})

        console.print(
            Panel(
                f"[bold]{res.get('assistant_reply', '')}[/bold]\n\n"
                f"Needs Human: {res.get('needs_human')} | Priority: {res.get('handoff_priority')}\n"
                f"LLM Calls: {res.get('llm_calls_made', 0)} | Latency: {res.get('latency_ms', 0)} ms",
                title="Agent Result",
                border_style="green" if not res.get("needs_human") else "red",
            )
        )
        if is_interrupted(graph, state["thread_id"]):
            note = Prompt.ask("Thread paused at human_handoff interrupt(). Enter operator note to resume")
            resumed = resume_handoff(graph, state["thread_id"], note)
            console.print(f"[green]Resumed & resolved ticket #{resumed.get('handoff_ticket_id')}.[/green]")
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
