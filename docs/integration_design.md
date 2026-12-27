# Integration Design — Plugging Into an Existing Booking Platform (1 Page)

> **Scope:** Production architecture blueprint (no code) showing how the Shramii Voice AI Agent integrates with an existing home-appliance booking platform via APIs, webhooks, databases, compliance rails, and failure handling.

```mermaid
flowchart LR
    BP["Booking Platform\n(Core API + Ops UI + Master DB)"]
    GW["API Gateway\n(Auth + Rate Limit + HMAC)"]
    ORCH["Voice Orchestrator\n(FastAPI + LangGraph Workers)"]
    Q["Job Queue\n(Redis / SQS + DLQ)"]
    TEL["Telephony Provider\n(Exotel / Twilio — PSTN)"]
    LLM["Groq LLM + Multilingual RAG\n(Circuit Breaker + Timeout)"]
    PG[("PostgreSQL\nOLTP + Outbox + DND\nPartial Unique Index")]
    MG[("MongoDB\nTranscripts + JSON +\nDecision Trace Logs")]
    OPS["Human Ops Queue\n(Safety P0 / Urgent P1 / Review P2)"]
    OBS["Observability\n(LangSmith + Metrics + Alerts)"]

    BP -->|"POST /campaigns/confirmations\n(Idempotency-Key)"| GW
    GW --> ORCH
    ORCH --> Q
    Q --> ORCH
    ORCH -->|"Outbound Dial + Pre-Dial DND Scrub"| TEL
    TEL -->|"Webhooks: status / dtmf / media\n(HMAC-SHA256)"| GW
    ORCH <--> LLM
    ORCH <--> PG
    ORCH -->|"Async idempotent upsert"| MG
    ORCH -->|"interrupt() ticket"| OPS
    OPS -->|"POST /escalations/{id}/resolve"| GW
    PG -->|"Transactional Outbox relay"| BP
    ORCH -.->|"Traces, latency, LLM call count"| OBS
```

---

### 1. APIs & Webhooks

| Direction | Endpoint | Purpose | Protection |
| --- | --- | --- | --- |
| Booking → Agent | `POST /api/v1/campaigns/confirmations` | Trigger confirmation batch for tomorrow's visits | `Idempotency-Key`, JWT/mTLS |
| Telephony → Agent | `POST /webhooks/telephony/status` | Call lifecycle (`initiated`, `ringing`, `no_answer`, `completed`, `failed`) | HMAC-SHA256 + timestamp replay check |
| Telephony → Agent | `POST /webhooks/telephony/dtmf` | Menu keypress capture (`1`/`2`/`3`/`invalid`) | HMAC-SHA256 + event dedupe ID |
| Telephony ↔ Agent | `WSS /webhooks/telephony/media` | Live voice stream (STT Hindi/EN → LangGraph → TTS) | Short-lived session token |
| Ops UI → Agent | `POST /api/v1/escalations/{id}/resolve` | Resume paused LangGraph thread (`Command(resume=...)`) | RBAC + audit user ID |
| Agent → Booking | `POST /booking/visits/{id}/sync` | Push confirmed / rescheduled / cancelled / backfilled status | Transactional outbox + retry |

### 2. Database Ownership & Sync Boundaries

| Store | Owns | Key Tables / Collections | Consistency Rule |
| --- | --- | --- | --- |
| **Booking Master DB** | Customer profile, billing, invoices, job creation | `orders`, `users`, `payments` | Source of truth for commercial order |
| **Voice PostgreSQL** | Call state, DND suppression, tech schedule, handoffs, outbox | `customers`, `technicians`, `technician_skills`, `visits`, `waiting_list`, `call_responses`, `final_schedule`, `handoff_queue`, `outbox_events` | ACID + **partial unique index** prevents active double-booking; `outbox_events` guarantees reliable sync back |
| **Voice MongoDB** | Variable-length transcripts, extracted JSON, RAG chunks, audit trace | `call_transcripts`, `extracted_payloads`, `agent_decision_logs` | Keyed by `visit_id`/`call_id`; async idempotent upsert so audit outage never blocks booking |

### 3. Failure Handling, Compliance & Reliability

- **Webhook Retries & Idempotency:** Telephony providers retry callbacks on timeout. Store `provider_event_id` + `Idempotency-Key` in PostgreSQL so duplicate webhooks never dial twice or double-book a slot.
- **Retry + Dead-Letter Queue (DLQ):** Transient API/webhook/sync failures retry with exponential backoff (e.g., 10s → 1m → 5m). After max attempts, move to DLQ and page Ops.
- **LLM / RAG Circuit Breaker:** If Groq or vector retrieval exceeds timeout (e.g., > 2.5s on live voice), fail open to deterministic IVR + human handoff queue rather than leaving silence on a live call.
- **Telephony Outage Fallback:** Automatically switch failed confirmation jobs to approved WhatsApp / SMS interactive templates before marking `unconfirmed_no_answer`.
- **PostgreSQL ↔ MongoDB Split-Brain Prevention:** PostgreSQL commits first (system of record). Failed MongoDB writes queue for retry; a nightly reconciliation job flags any `call_id` missing from `agent_decision_logs`.
- **Indian Compliance (TRAI DND & Privacy):** Mandatory pre-dial scrub against internal `do_not_call` table + TRAI registry, calling-window enforcement (**09:00–20:00 IST**), recording-consent prompt, and PII masking before sending transcripts to LangSmith/LLM.
- **Target SLIs:** p95 turn latency `< 1.5s` (text) / `< 2.5s` (voice), `0` double-bookings, `100%` P0 safety-hazard escalation recall, `< 1%` DLQ rate.
