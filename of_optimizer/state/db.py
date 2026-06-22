import sqlite3
import json
from of_optimizer.state.models import IterationRecord, MetricSnapshot, ConfigSnapshot


class StateDB:
    def __init__(self, db_path: str):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")

    def init_db(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS iteration (
                id TEXT PRIMARY KEY,
                run_id TEXT,
                seq INTEGER NOT NULL,
                phase TEXT NOT NULL,
                metrics_json TEXT DEFAULT '{}',
                llm_analysis TEXT,
                actions_json TEXT DEFAULT '[]',
                success BOOLEAN DEFAULT 1,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS metric_snapshot (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration_id TEXT REFERENCES iteration(id),
                type TEXT NOT NULL,
                region TEXT,
                name TEXT NOT NULL,
                value REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS config_snapshot (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                iteration_id TEXT REFERENCES iteration(id),
                file_path TEXT NOT NULL,
                original TEXT,
                modified TEXT
            );
        """)
        self.conn.commit()

    def record_iteration(self, record: IterationRecord):
        self.conn.execute(
            "INSERT OR REPLACE INTO iteration (id, run_id, seq, phase, metrics_json, llm_analysis, actions_json, success) VALUES (?,?,?,?,?,?,?,?)",
            (record.id, record.run_id, record.seq, record.phase,
             record.metrics_json, record.llm_analysis, record.actions_json, record.success)
        )
        self.conn.commit()

    def record_metric_snapshot(self, iteration_id: str, type: str, region: str | None,
                               name: str, value: float):
        self.conn.execute(
            "INSERT INTO metric_snapshot (iteration_id, type, region, name, value) VALUES (?,?,?,?,?)",
            (iteration_id, type, region, name, value)
        )
        self.conn.commit()

    def record_config_snapshot(self, iteration_id: str, file_path: str,
                               original: str | None, modified: str | None):
        self.conn.execute(
            "INSERT INTO config_snapshot (iteration_id, file_path, original, modified) VALUES (?,?,?,?)",
            (iteration_id, file_path, original, modified)
        )
        self.conn.commit()

    def get_iterations_by_phase(self, phase: str) -> list[dict]:
        cur = self.conn.execute(
            "SELECT * FROM iteration WHERE phase=? ORDER BY seq", (phase,)
        )
        return [dict(row) for row in cur.fetchall()]

    def close(self):
        self.conn.close()

    def get_metric_trend(self, name: str, region: str | None = None) -> list[float]:
        if region:
            cur = self.conn.execute(
                "SELECT value FROM metric_snapshot WHERE name=? AND region=? ORDER BY id",
                (name, region)
            )
        else:
            cur = self.conn.execute(
                "SELECT value FROM metric_snapshot WHERE name=? ORDER BY id", (name,)
            )
        return [row["value"] for row in cur.fetchall()]
