"""Integration tests against real PostgreSQL + MongoDB (run when docker compose is up)."""

from __future__ import annotations

import threading

import psycopg
import pytest

from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.db.seed import reset_all_databases


@pytest.mark.integration
def test_concurrent_double_booking_rejected_by_postgres() -> None:
    pg = PostgresRepository()
    mongo = MongoRepository()
    try:
        target = reset_all_databases(pg=pg, mongo=mongo, reset_mongo=True)
        pg.release_visit_slot("V07", "cancelled", "Concurrency test prep")
        pg.release_visit_slot("V08", "cancelled", "Concurrency test prep")

        barrier = threading.Barrier(2)
        successes: list[str] = []
        errors: list[Exception] = []

        def book(vid: str) -> None:
            barrier.wait()
            try:
                pg.try_book_raw_slot(
                    visit_id=vid,
                    technician_id="T1",
                    visit_date=target,
                    slot_id="16:00-18:00",
                    reason=f"Race by {vid}",
                )
                successes.append(vid)
            except psycopg.IntegrityError as exc:
                errors.append(exc)

        t1 = threading.Thread(target=book, args=("V07",))
        t2 = threading.Thread(target=book, args=("V08",))
        t1.start()
        t2.start()
        t1.join()
        t2.join()

        assert len(successes) == 1
        assert len(errors) == 1
    finally:
        mongo.close()


@pytest.mark.integration
def test_cancelled_slot_can_be_backfilled_preserving_history() -> None:
    pg = PostgresRepository()
    mongo = MongoRepository()
    try:
        target = reset_all_databases(pg=pg, mongo=mongo, reset_mongo=True)
        freed = pg.release_visit_slot("V04", "cancelled", "Customer not home")
        assert freed is not None
        backfilled = pg.backfill_freed_slot_from_waitlist(
            technician_id=freed["technician_id"],
            visit_date=target,
            slot_id=freed["slot_id"],
            freed_from_visit_id="V04",
        )
        assert backfilled is not None
        assert backfilled["waitlist_id"] == "W01"
    finally:
        mongo.close()
