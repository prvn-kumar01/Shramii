"""PostgreSQL repository — ACID source of truth for schedule, DND, and handoff tickets."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.config import get_settings

ACTIVE_SLOT_STATUSES = ("pending", "confirmed", "assigned")

TOMORROW_SCHEDULE_SQL = """
SELECT
    t.technician_id,
    t.name AS technician_name,
    ts.slot_id,
    fs.visit_date,
    v.visit_id,
    c.name AS customer_name,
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
WHERE fs.visit_date = %s
  AND fs.status IN ('pending', 'confirmed', 'assigned')
ORDER BY t.technician_id, ts.start_time;
"""


class PostgresRepository:
    def __init__(self, dsn: str | None = None) -> None:
        self.dsn = dsn or get_settings().postgres_url

    def connect(self) -> psycopg.Connection[dict[str, Any]]:
        return psycopg.connect(self.dsn, row_factory=dict_row)

    def init_schema(self, schema_path: Path | None = None) -> None:
        sql_path = schema_path or get_settings().schema_sql_path
        ddl = sql_path.read_text(encoding="utf-8")
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)
            conn.commit()

    def reset_and_seed(self, seed_data: dict[str, Any], visit_date: date) -> None:
        """Truncate all domain tables and insert deterministic mock data."""
        with self.connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    TRUNCATE TABLE
                        handoff_queue,
                        call_responses,
                        final_schedule,
                        waiting_list,
                        visits,
                        technician_skills,
                        technicians,
                        customers,
                        time_slots
                    RESTART IDENTITY CASCADE;
                    """
                )

                for slot in seed_data["slots"]:
                    cur.execute(
                        """
                        INSERT INTO time_slots (slot_id, start_time, end_time, label)
                        VALUES (%s, %s, %s, %s)
                        """,
                        (slot["slot_id"], slot["start_time"], slot["end_time"], slot["label"]),
                    )

                for tech in seed_data["technicians"]:
                    cur.execute(
                        """
                        INSERT INTO technicians (technician_id, name, phone, zone, active)
                        VALUES (%s, %s, %s, %s, TRUE)
                        """,
                        (tech["technician_id"], tech["name"], tech["phone"], tech["zone"]),
                    )
                    for skill in tech["skills"]:
                        cur.execute(
                            """
                            INSERT INTO technician_skills (technician_id, appliance_type)
                            VALUES (%s, %s)
                            """,
                            (tech["technician_id"], skill),
                        )

                for cust in seed_data["customers"]:
                    cur.execute(
                        """
                        INSERT INTO customers (
                            customer_id, name, phone, preferred_language, address, landmark
                        )
                        VALUES (%s, %s, %s, %s, %s, %s)
                        """,
                        (
                            cust["customer_id"],
                            cust["name"],
                            cust["phone"],
                            cust["preferred_language"],
                            cust["address"],
                            cust.get("landmark"),
                        ),
                    )

                for visit in seed_data["booked_visits"]:
                    cur.execute(
                        """
                        INSERT INTO visits (
                            visit_id, customer_id, visit_date, appliance_type,
                            issue_summary, original_slot_id, status, source
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, 'booked', 'pre_booked')
                        """,
                        (
                            visit["visit_id"],
                            visit["customer_id"],
                            visit_date,
                            visit["appliance_type"],
                            visit["issue_summary"],
                            visit["slot_id"],
                        ),
                    )
                    cur.execute(
                        """
                        INSERT INTO final_schedule (
                            visit_id, technician_id, visit_date, slot_id,
                            status, assignment_source, decision_reason
                        )
                        VALUES (%s, %s, %s, %s, 'pending', 'pre_booked', 'Pre-booked awaiting confirmation call')
                        """,
                        (visit["visit_id"], visit["technician_id"], visit_date, visit["slot_id"]),
                    )

                now = datetime.now(UTC)
                for wl in seed_data["waiting_list"]:
                    wl_time = now - timedelta(hours=wl.get("waitlisted_hours_ago", 12))
                    cur.execute(
                        """
                        INSERT INTO waiting_list (
                            waitlist_id, customer_id, visit_date, appliance_type,
                            issue_summary, preferred_slot_id, priority_score, status, waitlisted_at
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, 'waiting', %s)
                        """,
                        (
                            wl["waitlist_id"],
                            wl["customer_id"],
                            visit_date,
                            wl["appliance_type"],
                            wl["issue_summary"],
                            wl.get("preferred_slot_id"),
                            wl["priority_score"],
                            wl_time,
                        ),
                    )
            conn.commit()

    def get_visit_context(self, visit_id: str) -> dict[str, Any] | None:
        sql = """
        SELECT
            v.visit_id,
            v.visit_date,
            v.appliance_type,
            v.issue_summary,
            v.original_slot_id,
            v.status AS visit_status,
            c.customer_id,
            c.name AS customer_name,
            c.phone AS customer_phone,
            c.preferred_language,
            c.address,
            c.landmark,
            c.do_not_call,
            fs.technician_id,
            t.name AS technician_name,
            fs.slot_id AS current_slot_id,
            fs.status AS slot_status
        FROM visits v
        JOIN customers c ON c.customer_id = v.customer_id
        LEFT JOIN final_schedule fs
            ON fs.visit_id = v.visit_id AND fs.status IN ('pending', 'confirmed', 'assigned')
        LEFT JOIN technicians t ON t.technician_id = fs.technician_id
        WHERE v.visit_id = %s;
        """
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(sql, (visit_id,))
            return cur.fetchone()

    def list_booked_visit_ids(self, visit_date: date) -> list[str]:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT visit_id FROM visits
                WHERE visit_date = %s AND source = 'pre_booked'
                ORDER BY visit_id
                """,
                (visit_date,),
            )
            return [row["visit_id"] for row in cur.fetchall()]

    def log_call_response(
        self,
        *,
        call_id: str,
        visit_id: str,
        customer_id: str,
        attempt_no: int,
        event_type: str,
        dtmf_digit: str | None = None,
        raw_text: str | None = None,
        language: str | None = None,
    ) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO call_responses (
                    call_id, visit_id, customer_id, attempt_no,
                    event_type, dtmf_digit, raw_text, language
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (call_id, visit_id, customer_id, attempt_no, event_type, dtmf_digit, raw_text, language),
            )
            conn.commit()

    def mark_do_not_call(self, customer_id: str, reason: str) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE customers
                SET do_not_call = TRUE,
                    dnc_recorded_at = NOW(),
                    dnc_reason = %s
                WHERE customer_id = %s
                """,
                (reason, customer_id),
            )
            cur.execute(
                """
                UPDATE waiting_list
                SET status = 'opted_out'
                WHERE customer_id = %s AND status = 'waiting'
                """,
                (customer_id,),
            )
            conn.commit()

    def update_visit_status(self, visit_id: str, status: str) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE visits SET status = %s, updated_at = NOW() WHERE visit_id = %s",
                (status, visit_id),
            )
            conn.commit()

    def confirm_existing_slot(self, visit_id: str, reason: str) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE final_schedule
                SET status = 'confirmed', decision_reason = %s, updated_at = NOW()
                WHERE visit_id = %s AND status IN ('pending', 'confirmed', 'assigned')
                """,
                (reason, visit_id),
            )
            cur.execute(
                "UPDATE visits SET status = 'confirmed', updated_at = NOW() WHERE visit_id = %s",
                (visit_id,),
            )
            conn.commit()

    def get_slot_matrix(self, visit_date: date) -> dict[str, Any]:
        """Return technicians (with skills), ordered slots, and active assignments."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT slot_id, start_time, end_time, label FROM time_slots ORDER BY start_time")
            slots = cur.fetchall()

            cur.execute(
                """
                SELECT t.technician_id, t.name, t.zone,
                       ARRAY_AGG(ts.appliance_type ORDER BY ts.appliance_type) AS skills
                FROM technicians t
                LEFT JOIN technician_skills ts ON ts.technician_id = t.technician_id
                WHERE t.active = TRUE
                GROUP BY t.technician_id, t.name, t.zone
                ORDER BY t.technician_id
                """
            )
            technicians = cur.fetchall()

            cur.execute(
                """
                SELECT technician_id, slot_id, visit_id, status
                FROM final_schedule
                WHERE visit_date = %s AND status IN ('pending', 'confirmed', 'assigned')
                """,
                (visit_date,),
            )
            occupied = {(r["technician_id"], r["slot_id"]): r for r in cur.fetchall()}

        return {"slots": slots, "technicians": technicians, "occupied": occupied}

    def release_visit_slot(self, visit_id: str, visit_status: str, reason: str) -> dict[str, Any] | None:
        """Atomically mark active assignment as cancelled/released while preserving history."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT assignment_id, technician_id, visit_date, slot_id
                FROM final_schedule
                WHERE visit_id = %s AND status IN ('pending', 'confirmed', 'assigned')
                FOR UPDATE
                """,
                (visit_id,),
            )
            freed = cur.fetchone()
            if freed:
                cur.execute(
                    """
                    UPDATE final_schedule
                    SET status = 'cancelled', decision_reason = %s, updated_at = NOW()
                    WHERE assignment_id = %s
                    """,
                    (reason, freed["assignment_id"]),
                )
            cur.execute(
                "UPDATE visits SET status = %s, updated_at = NOW() WHERE visit_id = %s",
                (visit_status, visit_id),
            )
            conn.commit()
            return freed

    def assign_slot_atomic(
        self,
        *,
        visit_id: str,
        technician_id: str,
        visit_date: date,
        slot_id: str,
        status: str,
        assignment_source: str,
        decision_reason: str,
    ) -> dict[str, Any]:
        """Insert a new active assignment; PostgreSQL partial unique index blocks races."""
        with self.connect() as conn, conn.cursor() as cur:
            # Release any previous active slot for this visit first (reschedule case)
            cur.execute(
                """
                UPDATE final_schedule
                SET status = 'released', decision_reason = %s, updated_at = NOW()
                WHERE visit_id = %s AND status IN ('pending', 'confirmed', 'assigned')
                """,
                (f"Released for reschedule to {technician_id} {slot_id}", visit_id),
            )
            cur.execute(
                """
                INSERT INTO final_schedule (
                    visit_id, technician_id, visit_date, slot_id,
                    status, assignment_source, decision_reason
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING assignment_id, visit_id, technician_id, visit_date, slot_id, status
                """,
                (visit_id, technician_id, visit_date, slot_id, status, assignment_source, decision_reason),
            )
            row = cur.fetchone()
            visit_status = "rescheduled" if assignment_source == "rescheduled" else "backfilled"
            cur.execute(
                "UPDATE visits SET status = %s, updated_at = NOW() WHERE visit_id = %s",
                (visit_status, visit_id),
            )
            conn.commit()
            return row  # type: ignore[return-value]

    def try_book_raw_slot(
        self,
        *,
        visit_id: str,
        technician_id: str,
        visit_date: date,
        slot_id: str,
        reason: str,
    ) -> None:
        """Direct insert used for concurrency test & intentional LangSmith failure trace."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO final_schedule (
                    visit_id, technician_id, visit_date, slot_id,
                    status, assignment_source, decision_reason
                )
                VALUES (%s, %s, %s, %s, 'confirmed', 'rescheduled', %s)
                """,
                (visit_id, technician_id, visit_date, slot_id, reason),
            )
            conn.commit()

    def backfill_freed_slot_from_waitlist(
        self,
        *,
        technician_id: str,
        visit_date: date,
        slot_id: str,
        freed_from_visit_id: str,
    ) -> dict[str, Any] | None:
        """Promote highest-priority, skill-compatible waitlisted customer into a freed slot."""
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT appliance_type FROM technician_skills WHERE technician_id = %s",
                (technician_id,),
            )
            tech_skills = {r["appliance_type"] for r in cur.fetchall()}
            if not tech_skills:
                return None

            cur.execute(
                """
                SELECT w.*, c.name AS customer_name, c.do_not_call
                FROM waiting_list w
                JOIN customers c ON c.customer_id = w.customer_id
                WHERE w.visit_date = %s
                  AND w.status = 'waiting'
                  AND c.do_not_call = FALSE
                  AND w.appliance_type = ANY(%s)
                ORDER BY
                    (CASE WHEN w.preferred_slot_id = %s THEN 1 ELSE 0 END) DESC,
                    w.priority_score DESC,
                    w.waitlisted_at ASC
                LIMIT 1
                FOR UPDATE OF w SKIP LOCKED
                """,
                (visit_date, list(tech_skills), slot_id),
            )
            wl = cur.fetchone()
            if not wl:
                return None

            new_visit_id = f"V_{wl['waitlist_id']}"
            reason = (
                f"Backfilled {wl['waitlist_id']} ({wl['customer_name']}, {wl['appliance_type']}, "
                f"priority {wl['priority_score']}) into slot freed by {freed_from_visit_id}."
            )

            cur.execute(
                """
                INSERT INTO visits (
                    visit_id, customer_id, visit_date, appliance_type,
                    issue_summary, original_slot_id, status, source
                )
                VALUES (%s, %s, %s, %s, %s, %s, 'backfilled', 'waitlist_backfill')
                ON CONFLICT (visit_id) DO NOTHING
                """,
                (
                    new_visit_id,
                    wl["customer_id"],
                    visit_date,
                    wl["appliance_type"],
                    wl["issue_summary"],
                    slot_id,
                ),
            )
            cur.execute(
                """
                INSERT INTO final_schedule (
                    visit_id, technician_id, visit_date, slot_id,
                    status, assignment_source, decision_reason
                )
                VALUES (%s, %s, %s, %s, 'assigned', 'waitlist_backfill', %s)
                """,
                (new_visit_id, technician_id, visit_date, slot_id, reason),
            )
            cur.execute(
                "UPDATE waiting_list SET status = 'promoted' WHERE waitlist_id = %s",
                (wl["waitlist_id"],),
            )
            conn.commit()
            return {
                "waitlist_id": wl["waitlist_id"],
                "visit_id": new_visit_id,
                "customer_id": wl["customer_id"],
                "customer_name": wl["customer_name"],
                "appliance_type": wl["appliance_type"],
                "technician_id": technician_id,
                "slot_id": slot_id,
                "priority_score": wl["priority_score"],
                "reason": reason,
            }

    def create_handoff_ticket(
        self,
        *,
        thread_id: str,
        call_id: str,
        visit_id: str,
        customer_id: str,
        priority: str,
        category: str,
        reason: str,
    ) -> int:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO handoff_queue (
                    thread_id, call_id, visit_id, customer_id, priority, category, reason
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                RETURNING handoff_id
                """,
                (thread_id, call_id, visit_id, customer_id, priority, category, reason),
            )
            row = cur.fetchone()
            conn.commit()
            return int(row["handoff_id"])  # type: ignore[index]

    def resolve_handoff_ticket(self, thread_id: str, resolution_note: str) -> None:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                UPDATE handoff_queue
                SET status = 'resolved', resolution_note = %s, resolved_at = NOW()
                WHERE thread_id = %s AND status = 'open'
                """,
                (resolution_note, thread_id),
            )
            conn.commit()

    def get_schedule_by_technician(self, visit_date: date) -> list[dict[str, Any]]:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(TOMORROW_SCHEDULE_SQL, (visit_date,))
            return cur.fetchall()

    def get_call_responses_for_visit(self, visit_id: str) -> list[dict[str, Any]]:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT * FROM call_responses WHERE visit_id = %s ORDER BY response_id",
                (visit_id,),
            )
            return cur.fetchall()

    def get_waiting_list(self, visit_date: date) -> list[dict[str, Any]]:
        with self.connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT w.waitlist_id, c.name AS customer_name, w.appliance_type,
                       w.preferred_slot_id, w.priority_score, w.status
                FROM waiting_list w
                JOIN customers c ON c.customer_id = w.customer_id
                WHERE w.visit_date = %s
                ORDER BY w.priority_score DESC, w.waitlisted_at ASC
                """,
                (visit_date,),
            )
            return cur.fetchall()
