# AI/ML Intern Assignment: Voice AI Agent — Execution Plan

Build a **3-agent repair-visit confirmation system** (plus a 1-page integration blueprint) using **text simulation**—no live phone calls or model training required—over a **2-day** window.

* **Scenario:** 10 visits booked for tomorrow, 3 technicians, 4 customers on the waiting list (mock data only).
* **Core Goal:** Confirm visits, handle Hindi/English details, prevent double-booking, escalate risky/unclear cases safely, and explain every part clearly in a 20-minute review.

---

## 1. Grading Breakdown (What to Prioritize)

| Area | Marks | Focus |
| --- | ---: | --- |
| Logic and handling of the 8 test cases | 30 | Deterministic, safe handling of every edge case |
| Working agent flow | 25 | End-to-end Calling → Detail → Decision execution |
| Use of LangGraph, RAG and databases | 20 | StateGraph routing, grounded FAQ/price RAG, Postgres + Mongo |
| Integration design | 15 | 1-page diagram + notes (APIs, webhooks, tables, failure handling) |
| Code clarity and documentation | 10 | Clean repo, README (why Postgres vs. Mongo), JSONL samples |
| **Total** | **100** | |

---

## 2. Recommended Architecture

Separate **probabilistic LLM work** (Hindi/English intent extraction, RAG answers, contradiction/urgency detection) from **deterministic engineering** (slot availability, double-booking locks, DNC flags, DTMF branching).

### LangGraph Flow & Shared State
Single `StateGraph` carrying shared state:
`visit_id`, `customer_id`, `dtmf_input`, `retry_count`, `transcript`, `language`, `extracted_details`, `rag_answer`, `rag_found`, `intent_flags` (`dnc`, `urgent`, `contradiction`, `ambiguous`), `route_decision`, `assigned_technician`, `slot`, `human_handoff`, `decision_reason`.

```text
Start (Load visit from Postgres)
  │
  ▼
[1. Calling Agent] ── "Press 1 confirm, 2 cancel, 3 reschedule"
  ├── No Answer / Wrong Key (retry once or twice, then log & finalize)
  ├── DNC detected ──► Mark opt-out in DB ──► End / Compliance Log
  ├── Press 2 (Cancel) ──► Free slot ──► [3. Decision Agent (backfill waitlist)]
  └── Press 1 or 3 ──► [2. Detail Agent + Guardrails + RAG]
                          ├── FAQ/Price question ──► RAG Lookup
                          │     ├── Found ──► Answer & continue
                          │     └── Not found ──► Say unknown ──► [Human Handoff]
                          ├── Urgent safety (smoke/burning/gas) ──► Safety warning ──► [Human Handoff]
                          ├── Contradiction / DNC / Unclear slot ──► Update/Escalate ──► [Decision / Human Handoff]
                          └── Structured JSON extracted (Hindi/English) ──► [3. Decision Agent]
                                                                              ├── Free/Valid slot ──► Lock in Postgres
                                                                              ├── Full slot ──► Offer alt / Waitlist / Human
                                                                              └── Waitlist backfill ──► Schedule + 1-line reason
```

### Dual Database Design

| Database | Stored Data | Why This Database? | Demo Requirement |
| --- | --- | --- | --- |
| **PostgreSQL** | `customers` (`do_not_call BOOLEAN`), `technicians`, `visits`, `waiting_list`, `call_responses`, `final_schedule` | Relational integrity, ACID transactions, strict `UNIQUE (technician_id, visit_date, time_slot)` constraint prevents double-booking. | Table schema SQL + 1 query listing tomorrow's schedule by technician. |
| **MongoDB** | `call_transcripts`, `extracted_payloads` (JSON + flags), `agent_decision_logs` | Variable-length multilingual transcripts and evolving agent/RAG metadata fit naturally in flexible documents. | 1 saved document + 1 query finding cases sent to a human (`db.agent_decision_logs.find({ needs_human: true })`). |

---

## 3. Handling the 8 Required Test Cases

| # | Customer Behaviour | Agent Logic & Route | DB Side Effects |
| --- | --- | --- | --- |
| 1 | Presses `7` | Invalid DTMF prompt ("Invalid choice, press 1, 2, or 3"); retry up to max retries, then mark unresolved. | Log `invalid_key` (`7`) in Postgres `call_responses` & transcript in Mongo. |
| 2 | Does not answer | Log missed attempt; flag callback retry / human follow-up; do not auto-cancel blindly. | Log `no_answer` in `call_responses` & status `pending_retry`. |
| 3 | Presses `1`, then says *"Actually, I will not be home"* | Detail Agent contradiction check overrides DTMF `1`. Confirm cancellation and route to Decision Agent to backfill slot. | Update visit to `cancelled`, free slot in Postgres, log contradiction & backfill reason in Mongo. |
| 4 | Says *"Come sometime after lunch, maybe"* | Mark `preferred_slot` as ambiguous. Ask one clarifying question; if still vague, route to **human handoff**. | Save raw text & `ambiguous_slot` flag in Mongo; flag `needs_human`. |
| 5 | Asks for a slot that is already full | Deterministic DB check finds `0` free technicians. Offer alternatives; if unavailable/declined, waitlist or escalate. | Log slot conflict; no double-booking written to `final_schedule`. |
| 6 | Reports a burning smell from the appliance | **Safety override:** advise turning off/unplugging safely if possible, skip normal booking, escalate as **urgent human handoff**. | Mark `priority = urgent`, `needs_human = true`, 1-line reason in Mongo & Postgres. |
| 7 | Asks *"How much will the repair cost?"* (unknown) | RAG lookup over FAQ + price list. When absent, explicitly say unknown and trigger **human handoff** (no hallucinated quotes). | Log `rag_found: false`, retrieved chunks, and `needs_human = true` in Mongo. |
| 8 | Says *"Do not call me again"* | **Compliance override:** acknowledge, end call immediately, suppress future retries/waitlist calls. | Set `customers.do_not_call = TRUE` in Postgres; log opt-out event in Mongo. |

*Tip:* Include 1–2 Hindi/Hinglish examples (e.g., `"Kal dopahar ke baad aana, AC thanda nahi kar raha, Shiv Mandir ke paas"`) to demonstrate multilingual extraction.

---

## 4. Two-Day Execution Plan

### Day 1 — Core System, Databases & RAG (~7–8 hrs)
* **Hour 1 — Setup & Mock Data:** Initialize repo (`app/`, `data/`, `docs/`, `scripts/`), Docker Compose (Postgres + Mongo), `.env` with LangSmith tracing enabled. Seed 10 visits, 3 technicians, 4 waitlist customers, and `faq_and_prices.md` (deliberately omitting specific repair cost tested in Case 7).
* **Hours 2–3 — DB Schemas & Helpers:** Write `schema.sql` with `UNIQUE (technician_id, visit_date, time_slot)` constraint. Add thin repositories for Postgres and Mongo.
* **Hours 4–5 — RAG & Structured Extraction:** Build FAISS/Chroma vector store over `faq_and_prices.md` with strict `answer_found: false` fallback rule. Define Pydantic schema for Hindi/English extraction (`problem`, `landmark`, `preferred_slot`, `language`, `is_urgent`, `contradicts_confirm`, `is_dnc`, `is_ambiguous`, `confidence`).
* **Hours 6–8 — LangGraph Pipeline:** Connect Calling → Detail → Decision → Human Handoff in a `StateGraph`. Keep Decision Agent deterministic for slot checks, double-booking safety, and waitlist backfill with 1-line reasons. Test happy path end-to-end via CLI.

### Day 2 — Edge Cases, Artifacts & Polish (~6–7 hrs)
* **Hours 1–2 — 8 Test Cases & LangSmith Traces:** Build `run_test_cases.py`, run all 8 cases + Hindi/Hinglish runs, save results to `results/test_cases_output.md`. Capture **2 LangSmith traces** (1 successful, 1 failed + short note on cause/fix).
* **Hour 3 — Fine-Tuning JSONL Samples:** Write `data/finetune_samples.jsonl` with 10 Hindi/English examples mapped to your Detail Agent JSON schema.
* **Hours 4–5 — Diagrams & 1-Page Integration Design (no code):**
  * LangGraph flow diagram (Mermaid/Excalidraw PNG).
  * 1-page Integration Design covering:
    * **APIs:** `POST /campaigns/tomorrow/trigger`, `GET /schedule/{date}`, `POST /escalations/{id}/resolve`.
    * **Webhooks:** `call.initiated`, `dtmf.received`, `call.no_answer`, `call.recording_ready`, `visit.cancelled`, `visit.rescheduled`.
    * **Tables/Sync:** Booking DB ↔ Queue (Celery/SQS) ↔ Agent service ↔ Postgres/Mongo.
    * **Failure Handling:** Idempotency keys, exponential backoff retries, Dead-Letter Queue (DLQ), pre-dial DNC check, SMS/human fallback if LLM/API is down.
* **Hour 6 — README, Demo Video & Review Prep:**
  * README with setup commands, Postgres vs. Mongo rationale, SQL & Mongo queries, and links.
  * Record 3-minute demo video: (0:00–0:30) problem + diagram, (0:30–1:30) CLI run (Hindi + Cases 6, 7, 8), (1:30–2:15) Postgres & Mongo queries, (2:15–2:45) LangSmith traces + integration design + JSONL, (2:45–3:00) wrap-up.

---

## 5. Final Submission Checklist

- [ ] Code repository with clean structure, README, and setup steps
- [ ] PostgreSQL schema + double-booking constraint + schedule-by-technician SQL query
- [ ] MongoDB saved document + query returning human-escalated cases
- [ ] Results for all 8 required test cases
- [ ] 10 JSONL Hindi/English-to-JSON sample examples
- [ ] LangGraph flow diagram
- [ ] 1-page Integration Design (APIs, webhooks, DB tables, failure handling)
- [ ] 2 LangSmith traces (1 successful, 1 failed)
- [ ] 3-minute demo video