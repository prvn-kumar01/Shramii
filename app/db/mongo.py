"""MongoDB repository — flexible transcripts, extracted JSON, RAG trace, and decision logs."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pymongo import ASCENDING, MongoClient
from pymongo.database import Database
from pymongo.errors import CollectionInvalid

from app.config import get_settings

DECISION_LOG_VALIDATOR: dict[str, Any] = {
    "$jsonSchema": {
        "bsonType": "object",
        "required": [
            "call_id",
            "visit_id",
            "customer_id",
            "needs_human",
            "one_line_reason",
            "created_at",
        ],
        "properties": {
            "call_id": {"bsonType": "string"},
            "visit_id": {"bsonType": "string"},
            "customer_id": {"bsonType": "string"},
            "needs_human": {"bsonType": "bool"},
            "handoff_priority": {"bsonType": ["string", "null"]},
            "one_line_reason": {"bsonType": "string"},
            "llm_calls_made": {"bsonType": "int"},
            "latency_ms": {"bsonType": ["double", "int"]},
        },
    }
}

PRIORITY_RANK = {"P0_SAFETY": 0, "P1_URGENT": 1, "P2_STANDARD": 2}


class MongoRepository:
    def __init__(self, uri: str | None = None, db_name: str | None = None) -> None:
        settings = get_settings()
        self.uri = uri or settings.mongo_url
        self.db_name = db_name or settings.mongo_db_name
        self._client: MongoClient[dict[str, Any]] | None = None

    @property
    def db(self) -> Database[dict[str, Any]]:
        if self._client is None:
            self._client = MongoClient(self.uri, serverSelectionTimeoutMS=5000)
        return self._client[self.db_name]

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def init_collections(self) -> None:
        """Create collections with JSON Schema validator and indexes (idempotent)."""
        existing = set(self.db.list_collection_names())
        if "agent_decision_logs" not in existing:
            try:
                self.db.create_collection(
                    "agent_decision_logs",
                    validator=DECISION_LOG_VALIDATOR,
                    validationLevel="moderate",
                )
            except CollectionInvalid:
                pass
        else:
            self.db.command(
                "collMod",
                "agent_decision_logs",
                validator=DECISION_LOG_VALIDATOR,
                validationLevel="moderate",
            )

        self.db.call_transcripts.create_index([("call_id", ASCENDING)], unique=True)
        self.db.call_transcripts.create_index([("visit_id", ASCENDING)])
        self.db.extracted_payloads.create_index([("call_id", ASCENDING)], unique=True)
        self.db.agent_decision_logs.create_index([("call_id", ASCENDING)], unique=True)
        self.db.agent_decision_logs.create_index(
            [("needs_human", ASCENDING), ("priority_rank", ASCENDING)]
        )
        self.db.agent_decision_logs.create_index([("visit_id", ASCENDING)])

    def reset_collections(self) -> None:
        self.init_collections()
        self.db.call_transcripts.delete_many({})
        self.db.extracted_payloads.delete_many({})
        self.db.agent_decision_logs.delete_many({})

    def upsert_transcript(
        self,
        *,
        call_id: str,
        visit_id: str,
        customer_id: str,
        customer_name: str,
        language: str | None,
        dtmf_history: list[str],
        messages: list[dict[str, str]],
        events: list[dict[str, Any]],
    ) -> None:
        self.db.call_transcripts.update_one(
            {"call_id": call_id},
            {
                "$set": {
                    "call_id": call_id,
                    "visit_id": visit_id,
                    "customer_id": customer_id,
                    "customer_name": customer_name,
                    "language": language,
                    "dtmf_history": dtmf_history,
                    "messages": messages,
                    "events": events,
                    "updated_at": datetime.now(UTC),
                }
            },
            upsert=True,
        )

    def upsert_extracted_payload(
        self,
        *,
        call_id: str,
        visit_id: str,
        customer_id: str,
        payload: dict[str, Any],
        rag_result: dict[str, Any] | None = None,
    ) -> None:
        self.db.extracted_payloads.update_one(
            {"call_id": call_id},
            {
                "$set": {
                    "call_id": call_id,
                    "visit_id": visit_id,
                    "customer_id": customer_id,
                    "extracted_details": payload,
                    "rag_result": rag_result,
                    "schema_version": "1.0",
                    "updated_at": datetime.now(UTC),
                }
            },
            upsert=True,
        )

    def upsert_decision_log(
        self,
        *,
        call_id: str,
        visit_id: str,
        customer_id: str,
        customer_name: str,
        action: str,
        needs_human: bool,
        handoff_priority: str | None,
        one_line_reason: str,
        decision_trace: list[dict[str, Any]],
        rag_found: bool | None,
        llm_calls_made: int,
        latency_ms: float,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        rank = PRIORITY_RANK.get(handoff_priority or "", 99)
        self.db.agent_decision_logs.update_one(
            {"call_id": call_id},
            {
                "$set": {
                    "call_id": call_id,
                    "visit_id": visit_id,
                    "customer_id": customer_id,
                    "customer_name": customer_name,
                    "action": action,
                    "needs_human": bool(needs_human),
                    "handoff_priority": handoff_priority,
                    "priority_rank": rank,
                    "one_line_reason": one_line_reason,
                    "decision_trace": decision_trace,
                    "rag_found": rag_found,
                    "llm_calls_made": int(llm_calls_made),
                    "latency_ms": round(float(latency_ms), 2),
                    "metadata": metadata or {},
                    "created_at": datetime.now(UTC),
                }
            },
            upsert=True,
        )

    def find_human_escalations(self) -> list[dict[str, Any]]:
        """Required demo query: find all cases routed to a human."""
        cursor = self.db.agent_decision_logs.find(
            {"needs_human": True},
            {"_id": 0},
        ).sort([("priority_rank", ASCENDING), ("created_at", ASCENDING)])
        return list(cursor)

    def find_sample_document(self) -> dict[str, Any] | None:
        return self.db.agent_decision_logs.find_one({}, {"_id": 0})
