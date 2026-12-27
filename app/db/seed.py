"""Seed loader helper for both PostgreSQL and MongoDB."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

from app.config import get_settings
from app.db.mongo import MongoRepository
from app.db.postgres import PostgresRepository


def load_seed_data(path: Path | None = None) -> dict[str, Any]:
    seed_file = path or get_settings().seed_path
    return json.loads(seed_file.read_text(encoding="utf-8"))


def reset_all_databases(
    pg: PostgresRepository | None = None,
    mongo: MongoRepository | None = None,
    visit_date: date | None = None,
    reset_mongo: bool = True,
) -> date:
    settings = get_settings()
    target = visit_date or settings.target_date
    seed_data = load_seed_data()

    pg_repo = pg or PostgresRepository()
    pg_repo.init_schema()
    pg_repo.reset_and_seed(seed_data, target)

    if mongo is not None:
        if reset_mongo:
            mongo.reset_collections()
        else:
            mongo.init_collections()
    return target
