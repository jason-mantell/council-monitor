"""Persistence layer: SQLite (local/tests) and MongoDB Atlas (cloud/shared)."""

from __future__ import annotations

import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Protocol

from .digest_writer import render_digest_markdown
from .models import AgendaItem, DigestResult, Meeting

log = logging.getLogger(__name__)

DDL = """
CREATE TABLE IF NOT EXISTS meetings (
    id                   INTEGER PRIMARY KEY,
    date                 TEXT NOT NULL,
    type                 TEXT NOT NULL,
    processed_at         TEXT,
    digest_path          TEXT,
    minutes_processed_at TEXT,
    minutes_digest_path  TEXT
);

CREATE TABLE IF NOT EXISTS items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id  INTEGER NOT NULL,
    doc_type    TEXT NOT NULL DEFAULT 'agenda',
    item_no     TEXT NOT NULL,
    title       TEXT NOT NULL,
    score       REAL DEFAULT 0.0,
    rating      TEXT DEFAULT '',
    summary     TEXT,
    FOREIGN KEY(meeting_id) REFERENCES meetings(id)
);
"""


class Store(Protocol):
    def is_seen(self, meeting_id: int) -> bool: ...
    def is_agenda_seen(self, meeting_id: int) -> bool: ...
    def is_minutes_seen(self, meeting_id: int) -> bool: ...
    def mark_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None: ...
    def mark_minutes_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None: ...
    def save_items(self, items: list[AgendaItem], doc_type: str = "agenda") -> None: ...
    def get_items(self, meeting_id: int, doc_type: str = "agenda") -> list[dict[str, Any]]: ...
    def get_meeting_metadata(self, meeting_id: int) -> Optional[dict[str, Any]]: ...
    def all_meetings(self) -> list[dict[str, Any]]: ...
    def get_interests(self) -> Optional[dict[str, Any]]: ...
    def save_interests(self, interests: dict[str, Any]) -> None: ...
    def close(self) -> None: ...
    def __enter__(self) -> Store: ...
    def __exit__(self, *_) -> None: ...


class StateDB:
    """SQLite store for local offline runs and tests."""

    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(DDL)
        self._migrate()
        self._conn.commit()

    def _migrate(self) -> None:
        """Add new columns transparently to pre-existing SQLite databases."""
        meeting_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(meetings)").fetchall()
        }
        if "minutes_processed_at" not in meeting_cols:
            self._conn.execute("ALTER TABLE meetings ADD COLUMN minutes_processed_at TEXT")
        if "minutes_digest_path" not in meeting_cols:
            self._conn.execute("ALTER TABLE meetings ADD COLUMN minutes_digest_path TEXT")

        item_cols = {
            r["name"] for r in self._conn.execute("PRAGMA table_info(items)").fetchall()
        }
        if "doc_type" not in item_cols:
            self._conn.execute("ALTER TABLE items ADD COLUMN doc_type TEXT NOT NULL DEFAULT 'agenda'")
        if "rating" not in item_cols:
            self._conn.execute("ALTER TABLE items ADD COLUMN rating TEXT DEFAULT ''")

    def is_agenda_seen(self, meeting_id: int) -> bool:
        row = self._conn.execute(
            "SELECT processed_at FROM meetings WHERE id = ?", (meeting_id,)
        ).fetchone()
        return row is not None and row["processed_at"] is not None

    def is_seen(self, meeting_id: int) -> bool:
        return self.is_agenda_seen(meeting_id)

    def is_minutes_seen(self, meeting_id: int) -> bool:
        row = self._conn.execute(
            "SELECT minutes_processed_at FROM meetings WHERE id = ?", (meeting_id,)
        ).fetchone()
        return row is not None and row["minutes_processed_at"] is not None

    def mark_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT INTO meetings (id, date, type, processed_at, digest_path)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                date         = excluded.date,
                type         = excluded.type,
                processed_at = excluded.processed_at,
                digest_path  = excluded.digest_path
            """,
            (meeting.id, meeting.date_str, meeting.meeting_type, now, digest_path),
        )
        self._conn.commit()

    def mark_minutes_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._conn.execute(
            """
            INSERT INTO meetings (id, date, type, minutes_processed_at, minutes_digest_path)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                date                 = excluded.date,
                type                 = excluded.type,
                minutes_processed_at = excluded.minutes_processed_at,
                minutes_digest_path  = excluded.minutes_digest_path
            """,
            (meeting.id, meeting.date_str, meeting.meeting_type, now, digest_path),
        )
        self._conn.commit()

    def save_items(self, items: list[AgendaItem], doc_type: str = "agenda") -> None:
        if not items:
            return
        meeting_ids = {item.meeting_id for item in items}
        with self._conn:
            for mid in meeting_ids:
                self._conn.execute(
                    "DELETE FROM items WHERE meeting_id = ? AND doc_type = ?",
                    (mid, doc_type),
                )
            rows = [
                (
                    item.meeting_id,
                    doc_type,
                    item.item_no,
                    item.title,
                    item.score,
                    item.rating,
                    item.summary,
                )
                for item in items
            ]
            self._conn.executemany(
                """
                INSERT INTO items (meeting_id, doc_type, item_no, title, score, rating, summary)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_items(self, meeting_id: int, doc_type: str = "agenda") -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM items WHERE meeting_id = ? AND doc_type = ? ORDER BY score DESC",
            (meeting_id, doc_type),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_meeting_metadata(self, meeting_id: int) -> Optional[dict[str, Any]]:
        row = self._conn.execute(
            "SELECT * FROM meetings WHERE id = ?", (meeting_id,)
        ).fetchone()
        return dict(row) if row else None

    def all_meetings(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM meetings ORDER BY date DESC"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_interests(self) -> Optional[dict[str, Any]]:
        return None

    def save_interests(self, interests: dict[str, Any]) -> None:
        pass

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateDB:
        return self

    def __exit__(self, *_) -> None:
        self.close()


class MongoStore:
    """MongoDB Atlas store for cloud-scheduled runs and shared cross-device state."""

    def __init__(self, uri: str, db_name: str = "council_monitor"):
        from pymongo import ASCENDING, DESCENDING, MongoClient

        # Single-process CLI / scheduled job: small pool + explicit timeouts
        # to keep Atlas M0 connection count minimal and fail fast on network errors.
        client_kwargs: dict[str, Any] = {
            "maxPoolSize": 5,
            "minPoolSize": 0,
            "serverSelectionTimeoutMS": 10_000,
            "connectTimeoutMS": 10_000,
            "socketTimeoutMS": 30_000,
            "appname": "council-monitor",
        }
        try:
            import certifi
            client_kwargs["tlsCAFile"] = certifi.where()
        except ImportError:
            pass

        self._client: MongoClient = MongoClient(uri, **client_kwargs)
        self._db = self._client[db_name]
        self._meetings = self._db["meetings"]
        self._items = self._db["items"]
        self._settings = self._db["settings"]
        self._ensure_indexes(ASCENDING, DESCENDING)

    def _ensure_indexes(self, asc: int, desc: int) -> None:
        self._meetings.create_index([("date", desc)], name="idx_meetings_date")
        self._items.create_index(
            [("meeting_id", asc), ("doc_type", asc), ("item_no", asc)],
            unique=True,
            name="uniq_meeting_doctype_itemno",
        )
        self._items.create_index(
            [("rating", asc), ("score", desc)],
            name="idx_items_rating_score",
        )

    def is_agenda_seen(self, meeting_id: int) -> bool:
        doc = self._meetings.find_one({"_id": meeting_id}, {"processed_at": 1})
        return bool(doc and doc.get("processed_at"))

    def is_seen(self, meeting_id: int) -> bool:
        return self.is_agenda_seen(meeting_id)

    def is_minutes_seen(self, meeting_id: int) -> bool:
        doc = self._meetings.find_one({"_id": meeting_id}, {"minutes_processed_at": 1})
        return bool(doc and doc.get("minutes_processed_at"))

    def _base_meeting_fields(self, meeting: Meeting, now: str) -> dict[str, Any]:
        return {
            "council": "maroondah",
            "date": meeting.date_str,
            "type": meeting.meeting_type,
            "type_label": meeting.type_label,
            "urls": {
                "agenda": meeting.agenda_url,
                "attachments": meeting.attachments_url,
                "minutes": meeting.minutes_url,
            },
            "updated_at": now,
        }

    def mark_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        update_fields = self._base_meeting_fields(meeting, now)
        update_fields["processed_at"] = now
        if digest_path is not None:
            # Store portable filename only — full markdown lives in agenda_digest.markdown
            update_fields["digest_path"] = Path(digest_path).name
        if digest_result is not None:
            update_fields["items_reviewed"] = digest_result.items_reviewed
            update_fields["high_interest_count"] = len(digest_result.high_interest)
            update_fields["agenda_digest"] = {
                "executive_summary": digest_result.executive_summary,
                "markdown": render_digest_markdown(digest_result),
                "generated_at": digest_result.generated_at.astimezone().isoformat(timespec="seconds"),
            }

        self._meetings.update_one(
            {"_id": meeting.id},
            {"$set": update_fields},
            upsert=True,
        )

    def mark_minutes_seen(
        self,
        meeting: Meeting,
        digest_path: Optional[str] = None,
        digest_result: Optional[DigestResult] = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        update_fields = self._base_meeting_fields(meeting, now)
        update_fields["minutes_processed_at"] = now
        if digest_path is not None:
            # Store portable filename only — full markdown lives in minutes_digest.markdown
            update_fields["minutes_digest_path"] = Path(digest_path).name
        if digest_result is not None:
            update_fields["minutes_digest"] = {
                "executive_summary": digest_result.executive_summary,
                "markdown": render_digest_markdown(digest_result),
                "outcomes_count": digest_result.items_reviewed,
                "generated_at": digest_result.generated_at.astimezone().isoformat(timespec="seconds"),
            }

        self._meetings.update_one(
            {"_id": meeting.id},
            {"$set": update_fields},
            upsert=True,
        )

    def save_items(self, items: list[AgendaItem], doc_type: str = "agenda") -> None:
        if not items:
            return
        from pymongo import ReplaceOne

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        by_meeting: dict[int, list[str]] = {}
        ops = []
        for item in items:
            by_meeting.setdefault(item.meeting_id, []).append(item.item_no)
            doc = {
                "meeting_id": item.meeting_id,
                "doc_type": doc_type,
                "item_no": item.item_no,
                "title": item.title,
                "page_start": item.page_start,
                "page_end": item.page_end,
                "score": item.score,
                "score_reason": item.score_reason,
                "rating": item.rating,
                "summary": item.summary,
                "decisions": item.decisions,
                "locations": item.locations,
                # Keep extracted text bounded so docs stay well under MongoDB limits
                "extracted_text": (item.extracted_text or "")[:16_000] if item.extracted_text else None,
                "updated_at": now,
            }
            ops.append(
                ReplaceOne(
                    {"meeting_id": item.meeting_id, "doc_type": doc_type, "item_no": item.item_no},
                    doc,
                    upsert=True,
                )
            )

        if ops:
            self._items.bulk_write(ops, ordered=False)

        # Prune stale item_nos from earlier parses of the same meeting/doc_type
        for mid, kept_nos in by_meeting.items():
            self._items.delete_many(
                {"meeting_id": mid, "doc_type": doc_type, "item_no": {"$nin": kept_nos}}
            )

    def get_items(self, meeting_id: int, doc_type: str = "agenda") -> list[dict[str, Any]]:
        cursor = self._items.find(
            {"meeting_id": meeting_id, "doc_type": doc_type},
            {"_id": 0},
        ).sort("score", -1)
        return list(cursor)

    def get_meeting_metadata(self, meeting_id: int) -> Optional[dict[str, Any]]:
        doc = self._meetings.find_one({"_id": meeting_id})
        if not doc:
            return None
        return self._normalize_meeting(doc)

    def all_meetings(self) -> list[dict[str, Any]]:
        docs = self._meetings.find(
            {},
            {"agenda_digest.markdown": 0, "minutes_digest.markdown": 0},
        ).sort("date", -1)
        return [self._normalize_meeting(d) for d in docs]

    def get_interests(self) -> Optional[dict[str, Any]]:
        doc = self._settings.find_one({"_id": "interests"})
        if not doc:
            return None
        out: dict[str, Any] = {}
        if doc.get("focus_area"):
            out["focus_area"] = str(doc["focus_area"])
        if doc.get("keywords"):
            out["keywords"] = [str(k) for k in doc["keywords"]]
        if doc.get("topics"):
            out["topics"] = [str(t) for t in doc["topics"]]
        return out or None

    def save_interests(self, interests: dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        doc = {
            "_id": "interests",
            "focus_area": str(interests.get("focus_area", "local residents")),
            "keywords": [str(k) for k in interests.get("keywords", [])],
            "topics": [str(t) for t in interests.get("topics", [])],
            "updated_at": now,
        }
        self._settings.replace_one({"_id": "interests"}, doc, upsert=True)

    @staticmethod
    def _normalize_meeting(doc: dict[str, Any]) -> dict[str, Any]:
        out = dict(doc)
        out["id"] = out.pop("_id")
        out.setdefault("processed_at", None)
        out.setdefault("digest_path", None)
        out.setdefault("minutes_processed_at", None)
        out.setdefault("minutes_digest_path", None)
        return out

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> MongoStore:
        return self

    def __exit__(self, *_) -> None:
        self.close()


def resolve_storage_backend(cfg: dict[str, Any]) -> str:
    """Resolve effective storage backend ('mongodb' or 'sqlite')."""
    backend = cfg.get("storage", {}).get("backend", "auto").lower()
    if backend == "auto":
        return "mongodb" if os.environ.get("MONGODB_URI") else "sqlite"
    if backend in ("mongodb", "sqlite"):
        return backend
    raise ValueError(f"Unknown storage backend: {backend!r} (expected 'auto', 'mongodb', or 'sqlite')")


def open_store(cfg: dict[str, Any]) -> Store:
    """Instantiate the configured Store (MongoStore or StateDB)."""
    backend = resolve_storage_backend(cfg)
    if backend == "mongodb":
        uri = os.environ.get("MONGODB_URI", "").strip()
        if not uri:
            raise RuntimeError("Storage backend is 'mongodb' but MONGODB_URI is not set.")
        db_name = cfg.get("storage", {}).get("mongodb_db", "council_monitor")
        log.debug("Opening MongoStore (db=%s)", db_name)
        return MongoStore(uri=uri, db_name=db_name)

    db_path = Path(cfg["source"]["db_path"])
    log.debug("Opening SQLite StateDB (%s)", db_path)
    return StateDB(db_path)
