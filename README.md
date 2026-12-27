# Shramii — AI/ML Intern Voice AI Agent

A stateful **3-agent repair-visit confirmation system** (Calling → Detail + RAG → Decision + Human Handoff) built with **LangGraph**, **LangChain + Groq**, **multilingual RAG**, **PostgreSQL**, **MongoDB**, and **LangSmith** tracing.

- **Scenario:** 10 booked visits for tomorrow, 3 skill-tagged technicians, 4 time slots/day (12 total capacity), and 4 waitlisted customers (mock data only).
- **Design Philosophy:** *Neuro-symbolic separation* — deterministic Python + PostgreSQL enforce safety, TRAI DND, slot capacity, skill matching, and zero double-booking (in **0 LLM calls**!), while **Groq** (`openai/gpt-oss-120b`) handles Hindi/English/Hinglish extraction and strict RAG grounding.

---

## Unique Standout Features
1. **Audit-Safe Double-Booking Guarantee:** Uses a PostgreSQL **partial unique index** (`WHERE status IN ('pending','confirmed','assigned')`) instead of a naive `UNIQUE`, so cancelled slots can be backfilled while keeping full history **and** concurrent race conditions are mathematically impossible.
2. **Real LangGraph Human-in-the-Loop (`interrupt()`):** `human_handoff` persists tickets to PostgreSQL + MongoDB *before* pausing the graph thread, and `resume_handoff()` cleanly resumes it after operator resolution.
3. **Rejected-Candidate Explainability (`decision_trace`):** Every scheduling decision logs not only what was picked, but **why every other technician/slot was rejected** (`slot_full` or `skill_mismatch`).
4. **Fast-Path Cost & Latency Proof:** Tracks `llm_calls_made` and `latency_ms` per call — DND, wrong key (`7`), no answer, burning-smell safety keywords, and explicit cancel overrides run with **0 LLM calls**.

---

## Repository Structure

```text
├── app/
│   ├── config.py              # Pydantic Settings + auto dotenv export for LangSmith
│   ├── schemas.py             # Single source of truth: ExtractedVisitDetails, RagAnswer, ScheduleDecision
│   ├── guards.py              # Zero-latency EN / Hindi / Hinglish safety, DND & intent guards
│   ├── rag.py                 # Multilingual ONNX embeddings (fastembed MiniLM-L12-v2) + grounding gate
│   ├── telephony.py           # TelephonyAdapter protocol + SimulatedTextAdapter (Exotel/Twilio seam)
│   ├── llm.py                 # ChatGroq structured-output factory
│   ├── prompts.py             # Versioned LangChain prompts
│   ├── db/
│   │   ├── schema.sql         # Standalone PostgreSQL DDL + partial unique indexes + demo view
│   │   ├── postgres.py        # ACID repo, slot matrix, atomic assign, waitlist backfill, handoff queue
│   │   ├── mongo.py           # $jsonSchema validator, indexes, idempotent upserts, needs_human query
│   │   └── seed.py            # Deterministic DB reset & seed helper
│   └── agent/
│       ├── state.py           # CallState TypedDict
│       ├── nodes.py           # 7-node LangGraph workflow + offline test mode
│       └── graph.py           # StateGraph assembly + MemorySaver + interrupt()/resume_handoff()
├── data/
│   ├── seed_data.json         # 3 techs (skills), 4 slots, 10 visits, 4 waitlist customers
│   ├── faq.md                 # Policies, ₹299 visiting fee, warranty, safety, DND
│   ├── price_list.md          # Standard servicing only (deliberately omits diagnostic repair quotes!)
│   └── finetune_samples.jsonl # 10 EN / Hindi / Hinglish -> JSON SFT examples
├── scripts/                   # seed_db, run_batch, run_test_cases, demo_queries, run_interactive, validate_jsonl, capture_langsmith_traces
├── tests/                     # Fast unit tests + real concurrent Postgres double-booking test
├── results/                   # Generated 12-scenario scorecard (test_cases_output.md)
└── docs/                      # flow_diagram.md, integration_design.md, demo_script_3min.md, interview_prep.md, traces/
```

---

## Why PostgreSQL vs MongoDB?

| Data | Database | Why It Belongs Here |
| --- | --- | --- |
| Customers (`do_not_call`), technicians + skills, visits, waiting list, immutable `call_responses`, `final_schedule`, `handoff_queue` | **PostgreSQL** | Requires **ACID transactions**, foreign keys, strongly consistent DND checks before dialing, exact relational SQL joins, and **partial unique index** enforcement preventing double-booking under concurrency. |
| Call transcripts, versioned extracted JSON, RAG retrieved chunks + scores, `agent_decision_logs` (`decision_trace`) | **MongoDB** | Variable-length multilingual conversations and evolving agent/prompt schemas fit naturally in flexible documents with `$jsonSchema` validation and fast `{ needs_human: true }` indexing — without `ALTER TABLE` churn. |

**Cross-DB consistency:** Both databases share UUID/string keys (`call_id`, `visit_id`, `customer_id`). PostgreSQL is the **source of truth**; MongoDB writes are idempotent upserts (`update_one(..., upsert=True)`) so an audit-log hiccup can never corrupt a confirmed booking.

### Required Demo Queries

- **PostgreSQL — Tomorrow's schedule by technician** (also defined as view `v_schedule_by_technician`):
  ```sql
  SELECT t.technician_id, t.name AS technician_name, ts.slot_id,
         v.visit_id, c.name AS customer_name, v.appliance_type,
         fs.status AS slot_status, fs.assignment_source, fs.decision_reason
  FROM final_schedule fs
  JOIN technicians t ON t.technician_id = fs.technician_id
  JOIN time_slots ts ON ts.slot_id = fs.slot_id
  JOIN visits v ON v.visit_id = fs.visit_id
  JOIN customers c ON c.customer_id = v.customer_id
  WHERE fs.visit_date = CURRENT_DATE + 1
    AND fs.status IN ('pending', 'confirmed', 'assigned')
  ORDER BY t.technician_id, ts.start_time;
  ```
- **MongoDB — Cases sent to a human:**
  ```js
  db.agent_decision_logs.find({ needs_human: true }).sort({ priority_rank: 1, created_at: 1 })
  ```

---

## Quick Setup (Windows / macOS / Linux)

```bash
# 1. Configure environment (add your GROQ_API_KEY and LANGSMITH_API_KEY)
cp .env.example .env

# 2. Install Python 3.11 dependencies via uv
uv sync --extra dev

# 3. Start PostgreSQL 16 + MongoDB 7 (auto-applies app/db/schema.sql)
docker compose up -d

# 4. Seed mock data & verify JSONL samples
uv run python scripts/seed_db.py
uv run python scripts/validate_jsonl.py

# 5. Run full 10-visit simulation + waitlist backfill
uv run python scripts/run_batch.py

# 6. Run all 12 test scenarios & generate results/test_cases_output.md
uv run python scripts/run_test_cases.py

# 7. Print exact PostgreSQL + MongoDB demo queries
uv run python scripts/demo_queries.py

# 8. Capture 1 success + 1 failed LangSmith trace
uv run python scripts/capture_langsmith_traces.py

# 9. Interactive live call simulator (EN / Hindi / Hinglish)
uv run python scripts/run_interactive.py
```

*(Cloud DB alternative: swap `POSTGRES_URL` and `MONGO_URL` in `.env` with Supabase/Neon + MongoDB Atlas URIs and skip step 3. Note: Docker PostgreSQL maps to host port `5433` by default to avoid conflicting with a local PostgreSQL service on `5432`.)*

### Run Automated Tests
```bash
# Fast DB-free / offline unit tests (cases 1-8, RAG, guards, JSONL)
uv run pytest -m "not integration"

# Real PostgreSQL concurrency double-booking race test (requires Docker Compose)
uv run pytest -m integration
```

---

## Key Deliverables Index
- **Flow diagram:** [docs/flow_diagram.md](docs/flow_diagram.md)
- **1-page Integration Design (APIs, webhooks, sync, failure handling):** [docs/integration_design.md](docs/integration_design.md)
- **12-scenario test results:** [results/test_cases_output.md](results/test_cases_output.md) *(generated by `scripts/run_test_cases.py`)*
- **10 Hindi/English/Hinglish JSONL samples:** [data/finetune_samples.jsonl](data/finetune_samples.jsonl)
- **LangSmith traces (1 success + 1 failed):** [docs/traces/README.md](docs/traces/README.md)
- **3-minute demo script:** [docs/demo_script_3min.md](docs/demo_script_3min.md)
- **20-minute review cheat sheet:** [docs/interview_prep.md](docs/interview_prep.md)
