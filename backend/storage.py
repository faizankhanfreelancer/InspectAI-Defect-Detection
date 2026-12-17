"""Persist each inspection and its artifacts in a single SQLite transaction."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .schemas import Condition, History, Inspection, ModelName, Statistics, Summary


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self.connect()) as conn:
            conn.executescript("""
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS inspections (
                    id TEXT PRIMARY KEY, filename TEXT NOT NULL, model TEXT NOT NULL,
                    condition TEXT NOT NULL, created_at TEXT NOT NULL,
                    summary TEXT NOT NULL, components TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS inspections_created ON inspections(created_at DESC, id DESC);
                CREATE TABLE IF NOT EXISTS artifacts (
                    inspection_id TEXT NOT NULL REFERENCES inspections(id), kind TEXT NOT NULL,
                    data BLOB NOT NULL, PRIMARY KEY (inspection_id, kind)
                );
            """)

    def connect(self):
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save(self, results):
        saved = []
        with closing(self.connect()) as conn, conn:
            for result in results:
                item = result.inspection
                values = (
                    item.id, item.filename, item.model, item.condition, item.created_at.isoformat(),
                    item.model_dump_json(exclude={"components"}),
                    json.dumps([component.model_dump() for component in item.components], separators=(",", ":")),
                )
                conn.execute("INSERT INTO inspections VALUES (?, ?, ?, ?, ?, ?, ?)", values)
                conn.executemany(
                    "INSERT INTO artifacts VALUES (?, ?, ?)",
                    ((item.id, kind, data) for kind, data in result.artifacts.items()),
                )
                saved.append(item)
                del result
        return saved

    def history(
        self, search: str = "", model: ModelName | None = None, condition: Condition | None = None,
        class_id: int | None = None, limit: int = 20, offset: int = 0,
    ) -> History:
        where = """
            WHERE (? = '' OR instr(lower(filename), lower(?)) OR instr(id, lower(?)))
            AND (? IS NULL OR model = ?)
            AND (? IS NULL OR condition = ?)
            AND (? IS NULL OR EXISTS (
                SELECT 1 FROM json_each(summary, '$.classes')
                WHERE json_extract(value, '$.class_id') = ? AND json_extract(value, '$.pixels') > 0
            ))
        """
        filters = (search, search, search, model, model, condition, condition, class_id, class_id)
        with closing(self.connect()) as conn:
            total = conn.execute("SELECT COUNT(*) FROM inspections " + where, filters).fetchone()[0]
            rows = conn.execute(
                "SELECT summary FROM inspections " + where + " ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                (*filters, limit, offset),
            ).fetchall()
        return History(total=total, items=[Summary.model_validate_json(row[0]) for row in rows])

    def detail(self, inspection_id: str) -> Inspection | None:
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT summary, components FROM inspections WHERE id = ?", (inspection_id,)).fetchone()
        if row is None:
            return None
        return Inspection.model_validate({**json.loads(row[0]), "components": json.loads(row[1])})

    def artifact(self, inspection_id: str, kind: str) -> bytes | None:
        with closing(self.connect()) as conn:
            row = conn.execute("SELECT data FROM artifacts WHERE inspection_id = ? AND kind = ?", (inspection_id, kind)).fetchone()
        return row[0] if row is not None else None

    def statistics(self) -> Statistics:
        with closing(self.connect()) as conn:
            count, detected, latency = conn.execute("""
                SELECT COUNT(*), COALESCE(SUM(json_extract(summary, '$.defect_pixels') > 0), 0),
                    AVG(json_extract(summary, '$.inference_ms')) FROM inspections
            """).fetchone()
            counts = dict(conn.execute("""
                SELECT json_extract(value, '$.class_id'), SUM(json_extract(value, '$.pixels'))
                FROM inspections, json_each(summary, '$.classes') GROUP BY 1
            """).fetchall())
        return Statistics(
            inspections=count, with_defects=detected, average_ms=latency,
            distribution=[counts.get(class_id, 0) for class_id in range(1, 5)],
            recent=self.history(limit=5).items,
        )
