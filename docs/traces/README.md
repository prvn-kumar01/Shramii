# LangSmith Traces (1 Success + 1 Failed)

After adding your `GROQ_API_KEY` and `LANGSMITH_API_KEY` to `.env` and starting Docker Compose, run:

```bash
uv run python scripts/capture_langsmith_traces.py
```

This creates two real runs in your LangSmith project (`shramii-voice-ai-agent`) **and** writes local JSON backup snapshots (`success_trace_snapshot.json` and `failed_trace_snapshot.json`) in this folder so reviewers can inspect them even without login.

### Public LangSmith Traces
1. **Success Trace (`shramii_success_happy_path`):** [View Public Trace](https://smith.langchain.com/public/6c011681-2e9b-4546-b889-fb82a5f647f5/r/221fd5f0-5cf4-49f2-b4e0-5098f29f8e6d?start_time=2026-12-27T08%3A47%3A50.994577Z)
   - Happy path `V01`: DTMF `1` → multilingual RAG hit (`₹299` visiting fee) → Postgres confirmation → MongoDB decision log.
2. **Failed Trace (`shramii_failed_double_booking_guard`):** [View Public Trace](https://smith.langchain.com/public/b8c94492-8454-4341-8c3a-abb23c0d1af0/r/001c1440-f892-4fcc-8a37-e0cfd8c39014?start_time=2026-12-27T08%3A47%3A52.125257Z)
   - **Intentional real runtime error (red run in LangSmith):** attempts to assign `V07` directly onto `(T1, tomorrow, 09:00-11:00)` while `V01` already holds that active slot.
   - **Root cause:** PostgreSQL partial unique index `uq_active_technician_slot` raises `UniqueViolation` (`IntegrityError`).
   - **Mitigation / Fix:** In normal graph execution, `decision_agent` inspects the live slot matrix first and offers alternatives (`16:00-18:00`) instead of writing a conflicting slot; the DB index acts as the final unbreakable race-condition safety net.
