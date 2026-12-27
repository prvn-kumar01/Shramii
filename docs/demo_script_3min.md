# 3-Minute Demo Video Script (Storyboard)

Keep your terminal font large (16–18 pt) and record screen + mic cleanly in one continuous take (or two crisp cuts).

| Time | Segment | Exact Action / Command | What to Highlight |
| --- | --- | --- | --- |
| **0:00–0:25** | Hook & Architecture | Open `docs/flow_diagram.md` briefly | *"10 visits, 3 skill-tagged technicians, 4 waitlisted customers. Fast deterministic rails protect safety, DND, and zero double-booking; Groq LLM handles Hindi/English/Hinglish and RAG grounding."* |
| **0:25–1:15** | Live Batch + Key Cases | Run `uv run python scripts/run_batch.py` | Point at: `V01` positive RAG (₹299), `V03` Hindi Devanagari extraction, `V04` Case 3 (DTMF 1 → cancel → **`W01` backfilled!**), `V09` Case 6 (`P0_SAFETY` `interrupt()` in **0 LLM calls**), `V08` Case 7 (RAG miss → no hallucinated quote), `V10` Case 8 (DND flag + **re-dial blocked immediately!**). |
| **1:15–1:55** | PostgreSQL + MongoDB Proof | Run `uv run python scripts/demo_queries.py` | Show: (1) SQL query listing tomorrow's schedule by technician, (2) mention partial unique index (`uq_active_technician_slot`) + show `results/test_cases_output.md` concurrent race test PASS, (3) MongoDB sample document with `decision_trace` (rejected candidates!) + query `{ needs_human: true }`. |
| **1:55–2:30** | LangSmith + JSONL | Open LangSmith UI (1 green + 1 red run) + `data/finetune_samples.jsonl` | Walk through green `shramii_success_happy_path` and red `shramii_failed_double_booking_guard` (`UniqueViolation` root cause + fix). Mention 10 schema-validated EN/HI/Hinglish JSONL samples. |
| **2:30–3:00** | Integration Design & Close | Open `docs/integration_design.md` | Highlight Exotel/Twilio webhooks, HMAC + idempotency keys, transactional outbox, DLQ, LLM circuit breaker, and TRAI DND calling window. Wrap up! |
