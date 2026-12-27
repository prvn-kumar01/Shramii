# LangGraph Multi-Agent Flow Diagram

The system uses a single stateful **LangGraph `StateGraph`** (`app/agent/graph.py`) that separates **fast deterministic engineering rails** (0 LLM calls, < 20 ms) from **Groq LLM semantic reasoning** (Hindi/English/Hinglish extraction and RAG grounding).

```mermaid
flowchart TD
    START(["Start Call — load visit from PostgreSQL"]) --> GUARD["pre_call_guard\nCheck TRAI DND flag"]
    GUARD -->|"do_not_call = true\n(0 LLM calls)"| CLOSE["persist_and_close\nIdempotent Mongo upsert"]
    GUARD -->|"eligible"| CALL["calling_agent\nIVR: Press 1 / 2 / 3\nAppend to Postgres call_responses"]

    CALL -->|"no_answer or invalid key\n(attempts < 2)"| CALL
    CALL -->|"retries exhausted\n(Cases 1 & 2)"| HANDOFF["human_handoff\nWrite Postgres handoff_queue +\nMongo needs_human: true\nLangGraph interrupt()"]
    CALL -->|"2 = Cancel"| DECIDE["decision_agent\nAtomic PG slot ops +\nskill-matched waitlist backfill +\ndecision_trace"]
    CALL -->|"1 = Confirm or\n3 = Reschedule"| SAFETY["safety_and_intent_guard\nDeterministic EN/HI/Hinglish rails"]

    SAFETY -->|"DND opt-out (Case 8)\nor P0 hazard (Case 6)\n0 LLM calls"| HANDOFF
    SAFETY -->|"Explicit cancel override\n(Case 3: keep DTMF 1 row!)"| DECIDE
    SAFETY -->|"FAQ / price question"| RAG["faq_rag_agent\nMultilingual embeddings +\nstrict grounding gate"]
    SAFETY -->|"Free-text details"| DETAIL["detail_agent\nGroq structured output\n(ExtractedVisitDetails)"]

    RAG -->|"supported = false\n(Case 7 unknown cost)"| HANDOFF
    RAG -->|"supported = true\n(e.g., Rs 299 visiting fee)"| DECIDE

    DETAIL -->|"LLM safety / DND"| HANDOFF
    DETAIL -->|"LLM cancel override"| DECIDE
    DETAIL -->|"vague slot & retries < 2\n(Case 4)"| DETAIL
    DETAIL -->|"still vague >= 2"| HANDOFF
    DETAIL -->|"valid details"| DECIDE

    DECIDE -->|"slot full / alternatives\n(Case 5, no double-book)"| HANDOFF
    DECIDE -->|"confirmed / rescheduled /\ncancelled + backfilled"| CLOSE

    HANDOFF -->|"Command(resume=...)"| CLOSE
    CLOSE --> END(["End Call"])
```

## Key Design Highlights
- **Immutable Audit Trail:** Every DTMF press, invalid key, no-answer, DND block, and follow-up override appends a new row to PostgreSQL `call_responses` — Case 3 preserves *both* `dtmf_confirm` and `followup_cancel_override`.
- **Real Human-in-the-Loop:** `human_handoff` persists durable records in PostgreSQL + MongoDB *before* invoking LangGraph `interrupt()`, so live escalations are visible immediately and resume cleanly via `resume_handoff(graph, thread_id, note)`.
- **Neuro-Symbolic Scheduling:** Slot availability, skill compatibility, waitlist ranking, and zero double-booking are enforced deterministically in Python + PostgreSQL — never trusted to an LLM.
