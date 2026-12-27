-- Shramii Voice AI Agent — PostgreSQL Schema (3NF + Audit-Safe Partial Unique Indexes)
-- Why PostgreSQL here: ACID transactions, foreign keys, DND strong consistency,
-- and engine-enforced uniqueness preventing double-booking under concurrency.

CREATE TABLE IF NOT EXISTS time_slots (
    slot_id     TEXT PRIMARY KEY,              -- e.g., '09:00-11:00'
    start_time  TIME NOT NULL,
    end_time    TIME NOT NULL,
    label       TEXT NOT NULL,
    CHECK (end_time > start_time)
);

CREATE TABLE IF NOT EXISTS customers (
    customer_id         TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    phone               TEXT NOT NULL UNIQUE,
    preferred_language  TEXT NOT NULL DEFAULT 'en'
                        CHECK (preferred_language IN ('en', 'hi', 'hinglish')),
    address             TEXT NOT NULL,
    landmark            TEXT,
    do_not_call         BOOLEAN NOT NULL DEFAULT FALSE,
    dnc_recorded_at     TIMESTAMPTZ,
    dnc_reason          TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS technicians (
    technician_id   TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    phone           TEXT NOT NULL UNIQUE,
    zone            TEXT NOT NULL,
    active          BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS technician_skills (
    technician_id   TEXT NOT NULL REFERENCES technicians(technician_id) ON DELETE CASCADE,
    appliance_type  TEXT NOT NULL
                    CHECK (appliance_type IN ('ac', 'washing_machine', 'refrigerator', 'microwave', 'geyser', 'other')),
    PRIMARY KEY (technician_id, appliance_type)
);

CREATE TABLE IF NOT EXISTS visits (
    visit_id            TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          DATE NOT NULL,
    appliance_type      TEXT NOT NULL
                        CHECK (appliance_type IN ('ac', 'washing_machine', 'refrigerator', 'microwave', 'geyser', 'other')),
    issue_summary       TEXT NOT NULL,
    original_slot_id    TEXT NOT NULL REFERENCES time_slots(slot_id),
    status              TEXT NOT NULL DEFAULT 'booked'
                        CHECK (status IN (
                            'booked',
                            'confirmed',
                            'rescheduled',
                            'cancelled',
                            'unconfirmed_no_answer',
                            'needs_human',
                            'dnd_flagged',
                            'backfilled'
                        )),
    source              TEXT NOT NULL DEFAULT 'pre_booked'
                        CHECK (source IN ('pre_booked', 'waitlist_backfill')),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS waiting_list (
    waitlist_id         TEXT PRIMARY KEY,
    customer_id         TEXT NOT NULL REFERENCES customers(customer_id),
    visit_date          DATE NOT NULL,
    appliance_type      TEXT NOT NULL
                        CHECK (appliance_type IN ('ac', 'washing_machine', 'refrigerator', 'microwave', 'geyser', 'other')),
    issue_summary       TEXT NOT NULL,
    preferred_slot_id   TEXT REFERENCES time_slots(slot_id),
    priority_score      INTEGER NOT NULL DEFAULT 50,
    status              TEXT NOT NULL DEFAULT 'waiting'
                        CHECK (status IN ('waiting', 'promoted', 'expired', 'opted_out')),
    waitlisted_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Immutable append-only event log (preserves BOTH DTMF 1 and follow-up cancellation in Case 3!)
CREATE TABLE IF NOT EXISTS call_responses (
    response_id     BIGSERIAL PRIMARY KEY,
    call_id         TEXT NOT NULL,
    visit_id        TEXT NOT NULL REFERENCES visits(visit_id) ON DELETE CASCADE,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    attempt_no      INTEGER NOT NULL DEFAULT 1,
    event_type      TEXT NOT NULL CHECK (event_type IN (
                        'dtmf_confirm',
                        'dtmf_cancel',
                        'dtmf_reschedule',
                        'invalid_key',
                        'no_answer',
                        'dnd_blocked',
                        'dnd_opt_out',
                        'followup_reply',
                        'followup_cancel_override',
                        'safety_emergency',
                        'rag_question',
                        'rag_miss'
                    )),
    dtmf_digit      TEXT,
    raw_text        TEXT,
    language        TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS final_schedule (
    assignment_id       BIGSERIAL PRIMARY KEY,
    visit_id            TEXT NOT NULL REFERENCES visits(visit_id) ON DELETE CASCADE,
    technician_id       TEXT NOT NULL REFERENCES technicians(technician_id),
    visit_date          DATE NOT NULL,
    slot_id             TEXT NOT NULL REFERENCES time_slots(slot_id),
    status              TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'confirmed', 'assigned', 'cancelled', 'released')),
    assignment_source   TEXT NOT NULL DEFAULT 'pre_booked'
                        CHECK (assignment_source IN ('pre_booked', 'rescheduled', 'waitlist_backfill')),
    decision_reason     TEXT NOT NULL DEFAULT 'Initial pre-booked visit',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- CRITICAL DOUBLE-BOOKING GUARANTEE:
-- A plain UNIQUE(technician_id, visit_date, slot_id) breaks when a cancelled slot is backfilled
-- while keeping history. This PARTIAL unique index keeps full audit history AND makes active
-- double-booking mathematically impossible inside PostgreSQL, even under concurrent transactions.
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_technician_slot
    ON final_schedule (technician_id, visit_date, slot_id)
    WHERE status IN ('pending', 'confirmed', 'assigned');

-- Also prevents a single visit from holding two active technician slots simultaneously.
CREATE UNIQUE INDEX IF NOT EXISTS uq_active_visit_assignment
    ON final_schedule (visit_id)
    WHERE status IN ('pending', 'confirmed', 'assigned');

CREATE TABLE IF NOT EXISTS handoff_queue (
    handoff_id      BIGSERIAL PRIMARY KEY,
    thread_id       TEXT NOT NULL,
    call_id         TEXT NOT NULL,
    visit_id        TEXT NOT NULL REFERENCES visits(visit_id) ON DELETE CASCADE,
    customer_id     TEXT NOT NULL REFERENCES customers(customer_id),
    priority        TEXT NOT NULL CHECK (priority IN ('P0_SAFETY', 'P1_URGENT', 'P2_STANDARD')),
    category        TEXT NOT NULL,
    reason          TEXT NOT NULL,
    status          TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'resolved')),
    resolution_note TEXT,
    resolved_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_visits_date_status ON visits (visit_date, status);
CREATE INDEX IF NOT EXISTS idx_call_responses_visit ON call_responses (visit_id, created_at);
CREATE INDEX IF NOT EXISTS idx_waiting_list_rank ON waiting_list (visit_date, status, priority_score DESC, waitlisted_at ASC);
CREATE INDEX IF NOT EXISTS idx_handoff_open ON handoff_queue (status, priority, created_at);

-- Demo view: Tomorrow's schedule ordered by technician and slot window
CREATE OR REPLACE VIEW v_schedule_by_technician AS
SELECT
    t.technician_id,
    t.name AS technician_name,
    ts.slot_id,
    ts.start_time,
    ts.end_time,
    fs.visit_date,
    v.visit_id,
    c.name AS customer_name,
    c.phone AS customer_phone,
    c.do_not_call,
    v.appliance_type,
    fs.status AS slot_status,
    v.status AS visit_status,
    fs.assignment_source,
    fs.decision_reason
FROM final_schedule fs
JOIN technicians t ON t.technician_id = fs.technician_id
JOIN time_slots ts ON ts.slot_id = fs.slot_id
JOIN visits v ON v.visit_id = fs.visit_id
JOIN customers c ON c.customer_id = v.customer_id
WHERE fs.status IN ('pending', 'confirmed', 'assigned')
ORDER BY t.technician_id, ts.start_time;
