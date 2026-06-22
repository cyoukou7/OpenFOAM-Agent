### Task 2: State models and database

**Files:**
- Create: `of_optimizer/state/models.py`
- Create: `of_optimizer/state/db.py`
- Create: `tests/test_state_models.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `class MeshMetrics(BaseModel)` â€?fields: overall, regions, boundaries, issues, has_p0_issue() -> bool, has_p1_issue() -> bool
  - `class IterationRecord(BaseModel)` â€?fields: id, run_id, seq, phase, metrics_json, llm_analysis, actions_json, success
  - `class OptimizeState(TypedDict)` â€?fields: case_path, solver, phase, seq, max_iter, confirm, metrics, pending_confirmations, analysis_results, completed (used in Task 8)
  - `class StateDB` â€?methods: init_db(), record_iteration(record), record_metric_snapshot(iter_id, type, region, name, value), record_config_snapshot(iter_id, file_path, original, modified), get_iterations_by_phase(phase) -> list, get_metric_trend(name, region) -> list

- [ ] **Step 1: Write failing tests**

`tests/test_state_models.py`:
```python
import pytest
from of_optimizer.state.models import MeshMetrics, IterationRecord

class TestMeshMetrics:
    def test_parses_valid_checkmesh_output(self):
        """MeshMetrics should parse standard checkMesh output into structured fields."""
        # Will be implemented with actual checkMesh output parsing
        pass

    def test_detects_p0_fatal_skewness(self):
        """has_p0_issue() returns True when maxSkewness > 4."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 50, "maxSkewness": 5.2, "maxAspectRatio": 50},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p0_issue() is True

    def test_detects_p1_severe_nonortho(self):
        """has_p1_issue() returns True when maxNonOrtho > 70."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 78.5, "maxSkewness": 2.0, "maxAspectRatio": 50},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p1_issue() is True

    def test_no_issues_when_clean(self):
        """has_p0_issue() and has_p1_issue() both False for clean mesh."""
        metrics = MeshMetrics(
            overall={"maxNonOrthogonality": 55, "maxSkewness": 1.5, "maxAspectRatio": 40},
            regions={}, boundaries={}, issues=[]
        )
        assert metrics.has_p0_issue() is False
        assert metrics.has_p1_issue() is False
```

- [ ] **Step 2: Run tests â€?expect FAIL**

```bash
pytest tests/test_state_models.py -v
```
Expected: ImportError for `of_optimizer.state.models`.

- [ ] **Step 3: Implement state models**

`of_optimizer/state/models.py`:
```python
from pydantic import BaseModel, Field
from typing import Optional
from datetime import datetime


class MeshMetrics(BaseModel):
    overall: dict = Field(default_factory=dict)
    regions: dict = Field(default_factory=dict)
    boundaries: dict = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)

    def has_p0_issue(self) -> bool:
        return self.overall.get("maxSkewness", 0) > 4

    def has_p1_issue(self) -> bool:
        return self.overall.get("maxNonOrthogonality", 0) > 70

    def has_p2_issue(self) -> bool:
        return 60 < self.overall.get("maxNonOrthogonality", 0) <= 70


class IterationRecord(BaseModel):
    id: str
    run_id: str
    seq: int
    phase: str
    metrics_json: str = "{}"
    llm_analysis: Optional[str] = None
    actions_json: str = "[]"
    success: bool = True
    created_at: Optional[str] = None


class MetricSnapshot(BaseModel):
    iteration_id: str
    type: str
    region: Optional[str] = None
    name: str
    value: float


class ConfigSnapshot(BaseModel):
    iteration_id: str
    file_path: str
    original: Optional[str] = None
    modified: Optional[str] = None
```

- [ ] **Step 4: Run tests â€?expect PASS**

```bash
pytest tests/test_state_models.py -v
```

- [ ] **Step 5: Write failing test for StateDB**

Add to `tests/test_state_models.py`:
```python
import tempfile
import os
from of_optimizer.state.db import StateDB

class TestStateDB:
    @pytest.fixture
    def db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            db = StateDB(db_path)
            db.init_db()
            yield db

    def test_records_and_retrieves_iteration(self, db):
        record = IterationRecord(id="iter-001", run_id="run-001", seq=1, phase="mesh")
        db.record_iteration(record)
        iterations = db.get_iterations_by_phase("mesh")
        assert len(iterations) == 1
        assert iterations[0].id == "iter-001"

    def test_records_metric_history(self, db):
        db.record_metric_snapshot(iteration_id="iter-001", type="mesh",
                                  region="fluid", name="maxNonOrtho", value=58.2)
        db.record_metric_snapshot(iteration_id="iter-002", type="mesh",
                                  region="fluid", name="maxNonOrtho", value=52.1)
        trend = db.get_metric_trend("maxNonOrtho", "fluid")
        assert trend == [58.2, 52.1]

    def test_records_config_snapshot(self, db):
        db.record_config_snapshot(iteration_id="iter-001",
                                  file_path="system/fvSolution",
                                  original="p 0.3;", modified="p 0.24;")
        # Query via raw SQL since we don't expose getter yet
        cur = db.conn.execute(
            "SELECT file_path, original, modified FROM config_snapshot WHERE iteration_id=?",
            ("iter-001",)
        )
        row = cur.fetchone()
        assert row["file_path"] == "system/fvSolution"
        assert row["modified"] == "p 0.24;"
```

- [ ] **Step 6: Implement StateDB**

`of_optimizer/state/db.py`:
```python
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
            "INSERT INTO iteration (id, run_id, seq, phase, metrics_json, llm_analysis, actions_json, success) VALUES (?,?,?,?,?,?,?,?)",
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
```

- [ ] **Step 7: Run tests â€?expect PASS**

```bash
pytest tests/test_state_models.py::TestStateDB -v
```

- [ ] **Step 8: Commit**

```bash
git add of_optimizer/state/models.py of_optimizer/state/db.py tests/test_state_models.py
git commit -m "feat: add state models and SQLite database layer"
```

---


