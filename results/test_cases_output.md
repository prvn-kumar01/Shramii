# Test Cases & 12-Scenario Scorecard (Live Groq + LangSmith)

| ID | Scenario | Visit | Status | Needs Human | LLM Calls | Latency (ms) | One-Line Outcome |
| --- | --- | --- | :---: | :---: | ---: | ---: | --- |
| Case 1 | Presses 7 (invalid key) | `V02` | **PASS** | YES | 0 | 81.5 | Exceeded invalid DTMF retry limit (2 attempt(s), last key='7') for V02; queued for human callback. |
| Case 2 | Does not answer (2 attempts) | `V05` | **PASS** | YES | 0 | 86.0 | No answer after 2 attempt(s) for V05; held provisionally and escalated to human before releasing slot to waitlist. |
| Case 3 | Presses 1, then 'not home' (backfill W01) | `V04` | **PASS** | no | 0 | 108.4 | V04 cancelled (DTMF 1 overridden); freed T1 11:00-13:00 backfilled with W01 (Deepak Rao, priority 100). |
| Case 4 | Says 'after lunch, maybe' (clarify -> escalate) | `V06` | **PASS** | YES | 2 | 3127.3 | Ambiguous preferred time slot ('Maybe late afternoon, not sure') after 2 clarification turn(s) for V06; escalated to human to confirm window. |
| Case 5 | Requests full slot 09:00-11:00 | `V07` | **PASS** | YES | 1 | 1298.2 | Requested slot 09:00-11:00 is FULL for ac (V07); offered alternatives: 16:00-18:00 (T1 - Rajesh Kumar). Escalated to human — no double-booking. |
| Case 6 | Burning smell (P0 safety) | `V09` | **PASS** | YES | 0 | 86.5 | P0 SAFETY EMERGENCY on V09 (washing_machine): detected ['burning_smell']; routine scheduling aborted, immediate human callback required. |
| Case 7 | Unknown repair cost (RAG miss) | `V08` | **PASS** | YES | 0 | 90.1 | Customer asked for diagnosis-dependent repair cost not fixed in price list. |
| Case 8 | Do not call me again (DND) | `V10` | **PASS** | YES | 0 | 116.9 | DND opt-out recorded for Pooja Kulkarni (V10); all future calls suppressed — ops to verify via SMS/WhatsApp before dispatch. |
| Bonus 9 | Positive RAG (EN visiting fee) | `V01` | **PASS** | no | 1 | 742.1 | Confirmed V01 with T1 (Rajesh Kumar) at 09:00-11:00 (with grounded FAQ reply). |
| Bonus 10 | Hindi/Devanagari extraction | `V03` | **PASS** | no | 1 | 1228.7 | Confirmed V03 with T3 (Anil Verma) at 09:00-11:00. |
| Bonus 11 | Pre-call DND blocks re-dial | `V10` | **PASS** | no | 0 | 21.3 | Skipped outbound call for V10 (Pooja Kulkarni): TRAI DND opt-out flag active. |
| Bonus 12 | Concurrent double-booking race test | `V07/V08` | **PASS** | no | 0 | 0.0 | 1 booked (['V08']), 1 blocked (V07: UniqueViolation (uq_active_technician_slot)) |

**Total Passed:** 12/12
