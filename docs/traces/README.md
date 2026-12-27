# LangSmith Traces (1 Success + 1 Failed)

After adding your `GROQ_API_KEY` and `LANGSMITH_API_KEY` to `.env` and starting Docker Compose, run:

```bash
uv run python scripts/capture_langsmith_traces.py
```

This creates two real runs in your LangSmith project (`shramii-voice-ai-agent`) **and** writes local JSON backup snapshots (`success_trace_snapshot.json` and `failed_trace_snapshot.json`) in this folder so reviewers can inspect them even without login.

### Paste Your Public LangSmith Share Links Here
1. **Success Trace (`shramii_success_happy_path`):** `<paste public LangSmith URL>`
   - Happy path `V01`: DTMF `1` → multilingual RAG hit (`₹299` visiting fee) → Postgres confirmation → MongoDB decision log.
2. **Failed Trace (`shramii_failed_double_booking_guard`):** `<paste public LangSmith URL>`
   - **Intentional real runtime error (red run in LangSmith):** attempts to assign `V07` directly onto `(T1, tomorrow, 09:00-11:00)` while `V01` already holds that active slot.
   - **Root cause:** PostgreSQL partial unique index `uq_active_technician_slot` raises `UniqueViolation` (`IntegrityError`).
   - **Mitigation / Fix:** In normal graph execution, `decision_agent` inspects the live slot matrix first and offers alternatives (`16:00-18:00`) instead of writing a conflicting slot; the DB index acts as the final unbreakable race-condition safety net.
