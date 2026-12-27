# 20-Minute Technical Review Prep Cheat Sheet

Use this to answer deep follow-up questions confidently without memorizing boilerplate.

### 1. Why a **partial unique index** instead of a plain `UNIQUE (technician_id, visit_date, slot_id)`?
- Plain `UNIQUE` breaks the moment a customer cancels (Case 3 or DTMF `2`) and you try to insert a waitlisted customer into that same slot *while keeping the cancelled row for audit*.
- `WHERE status IN ('pending', 'confirmed', 'assigned')` lets cancelled/released rows stay forever **and** guarantees two active visits can never share the same technician slot — even under two concurrent threads (`test_concurrent_double_booking_rejected_by_postgres`).

### 2. Why separate **deterministic guards** from **Groq LLM**?
- Life-safety (`burning smell`, `dhua`, `chingari`) and legal compliance (`TRAI DND`) must never depend on LLM latency, rate limits, or hallucinations.
- Fast-path calls (DND, wrong key `7`, no answer, burning smell keyword, explicit cancel override, diagnosis repair-cost refusal) execute in **0 LLM calls** and milliseconds. Groq is invoked only where semantic multilingual understanding genuinely adds value.

### 3. Why **PostgreSQL + MongoDB** instead of only one DB?
- **PostgreSQL** owns transactional truth (`customers.do_not_call`, `final_schedule`, `handoff_queue`): foreign keys, `FOR UPDATE` locks, partial unique index, exact SQL schedule joins.
- **MongoDB** owns variable-length, evolving documents (`call_transcripts`, `extracted_payloads`, `agent_decision_logs` with `decision_trace` and RAG chunk scores) without `ALTER TABLE` migrations on every prompt tweak.
- **Split-brain risk?** Postgres commits first; MongoDB writes are idempotent upserts keyed by `call_id` so an audit hiccup never corrupts a booked slot. In production, add an outbox/reconciliation job.

### 4. How does your LangGraph **human handoff** actually work?
- Unlike setting a boolean flag and ending, `human_handoff` writes durable tickets to PostgreSQL `handoff_queue` and MongoDB `agent_decision_logs` (`needs_human: true`) **first**, then calls LangGraph **`interrupt()`** with a checkpointer (`MemorySaver` locally; swap to `PostgresSaver` in production).
- An operator resolves the ticket and resumes the exact graph thread via `Command(resume=...)` (`resume_handoff()`).

### 5. Why `fastembed` + `paraphrase-multilingual-MiniLM-L12-v2` for RAG?
- Indian appliance customers ask in Hindi (*"विजिटिंग चार्ज कितना है?"*) or Hinglish (*"visiting charge kitna hai?"*) while policies are often maintained in English Markdown. Multilingual embeddings map both into the same 384-dim cosine space.
- Using **FastEmbed (ONNX)** instead of PyTorch `sentence-transformers` gives the exact same model with ~10× smaller install size and faster cold start on CPU.
- For **Case 7** (*"How much will the drum PCB repair cost?"*), `price_list.md` deliberately covers only inspection (₹299) and flat preventive services — both the deterministic diagnosis-quote guard and the strict Groq grounding prompt forbid inventing a repair quote and escalate cleanly.

### 6. What would you change first to take this to production?
1. Swap `MemorySaver` → `PostgresSaver` checkpointer for crash-safe `interrupt()` resume across pods.
2. Plug real **Exotel / Twilio** webhooks behind `TelephonyAdapter` with HMAC-SHA256 verification and `provider_event_id` idempotency.
3. Add **transactional outbox** table + Celery/SQS worker + DLQ to push confirmed changes reliably to the booking platform.
4. Add **STT/TTS streaming** (Whisper/Deepgram + Indic TTS) while enforcing a 2.5s LLM circuit breaker.
5. Fine-tune a small model on curated production logs formatted like `data/finetune_samples.jsonl` to cut Groq latency & cost further for Hindi/Hinglish extraction!
6. Enforce **TRAI DND scrub** + **09:00–20:00 IST** calling window + PII redaction before LangSmith traces.

### 7. Walk me through **Case 3** vs **Case 8** carefully.
- **Case 3 (Pressed `1`, then *"Actually, I will not be home"*):** We **never overwrite** the `dtmf_confirm` row in `call_responses`. We append `followup_cancel_override`, cancel `V04`, keep history, and backfill `W01` (Deepak Rao, `ac`, priority `100`, matching preferred slot `11:00-13:00`).
- **Case 8 (*"Do not call me again"*):** Sets `customers.do_not_call = TRUE` immediately (proven blocked on re-dial with 0 LLM calls!). Crucially, it does **not** blindly dispatch a tech to an unconfirmed visit or silently cancel — it flags ops to confirm via non-call channel (SMS/WhatsApp) first.
