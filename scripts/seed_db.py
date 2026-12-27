"""Reset & seed PostgreSQL (3 techs, 10 visits, 4 waitlist) and initialize MongoDB."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository
from app.db.seed import reset_all_databases


def main() -> None:
    pg = PostgresRepository()
    mongo = MongoRepository()
    try:
        target_date = reset_all_databases(pg=pg, mongo=mongo, reset_mongo=True)
        print(f"Seeded PostgreSQL & MongoDB cleanly for visit_date={target_date.isoformat()}.")
        print("Loaded: 3 technicians, 4 time slots, 10 booked visits, 4 waitlist customers.")
    finally:
        mongo.close()


if __name__ == "__main__":
    main()
