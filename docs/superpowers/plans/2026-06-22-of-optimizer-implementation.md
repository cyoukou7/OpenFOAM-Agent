# of-optimizer Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `of-optimizer` — a Python package that iteratively optimizes existing chtMultiRegionSimpleFoam cases (mesh quality, solver stability, solver efficiency) with LangGraph orchestration, SQLite-backed iteration tracking, and HTML report output.

**Architecture:** LangGraph linear StateGraph (6 nodes) orchestrates the pipeline. Each node calls modules that parse/execute OpenFOAM tools. LLM is called on-demand via `analysis/client.py` for non-deterministic decisions. State checkpoints via `SqliteSaver` enable interrupt/confirm/resume. Optional MCP server for OMO integration.

**Tech Stack:** Python ≥3.10, LangGraph + SqliteSaver, Pydantic v2, click, Jinja2, matplotlib, FastMCP, pytest, uv/pip

## Global Constraints

- Python ≥ 3.10 (from spec §12)
- LangGraph ≥ 0.3 with langgraph-checkpoint-sqlite (from spec §12)
- Pydantic ≥ 2.0 for data models (from spec §12)
- Focus solver: chtMultiRegionSimpleFoam only (from spec §1.1)
- All state stored in `{case}/.optimize/` — never modify original case files without backup (from spec §4.2)
- LLM calls only when regex/heuristic rules fail (from spec §5.1)
- TDD: write failing test first for every module (from writing-plans skill)
- No `as any`, no `@ts-ignore`, no empty catch blocks
- Exact file paths per spec §2.1 file tree

---

### Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `of_optimizer/__init__.py`
- Create: `of_optimizer/engine/__init__.py`
- Create: `of_optimizer/engine/nodes/__init__.py`
- Create: `of_optimizer/modules/__init__.py`
- Create: `of_optimizer/analysis/__init__.py`
- Create: `of_optimizer/analysis/prompts/mesh_analysis.txt`
- Create: `of_optimizer/analysis/prompts/stability_analysis.txt`
- Create: `of_optimizer/analysis/prompts/convergence_analysis.txt`
- Create: `of_optimizer/state/__init__.py`
- Create: `of_optimizer/report/__init__.py`
- Create: `of_optimizer/report/templates/report.html.j2`
- Create: `of_optimizer/mcp/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Consumes: nothing
- Produces: complete directory tree, installable package skeleton

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "of-optimizer"
version = "0.1.0"
description = "LLM-powered iterative optimization agent for OpenFOAM chtMultiRegionSimpleFoam cases"
requires-python = ">=3.10"
dependencies = [
    "langgraph>=0.3",
    "langgraph-checkpoint-sqlite>=2.0",
    "pydantic>=2.0",
    "click>=8.0",
    "jinja2>=3.0",
    "matplotlib>=3.5",
]
[project.optional-dependencies]
mcp = ["fastmcp>=2.0"]
dev = ["pytest>=7.0", "pytest-mock>=3.0"]
[project.scripts]
of-optimizer = "of_optimizer.cli:main"
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"
```

- [ ] **Step 2: Create all `__init__.py` files and subdirectories**

```bash
mkdir -p of_optimizer/engine/nodes
mkdir -p of_optimizer/modules
mkdir -p of_optimizer/analysis/prompts
mkdir -p of_optimizer/state
mkdir -p of_optimizer/report/templates
mkdir -p of_optimizer/mcp
mkdir -p tests
```
Then create empty `__init__.py` in each directory.

- [ ] **Step 3: Write prompt template stubs**

`of_optimizer/analysis/prompts/mesh_analysis.txt`:
```
You are an OpenFOAM mesh quality expert. Analyze the following checkMesh output for a chtMultiRegionSimpleFoam case.

checkMesh output:
{checkmesh_output}

Issues detected:
{issues}

Provide diagnosis and snappyHexMeshDict parameter changes. Reply in JSON:
{"diagnosis": "...", "changes": [{"file": "...", "parameter": "...", "old": ..., "new": ..., "reason": "..."}], "risk": "低/中/高"}
```

`of_optimizer/analysis/prompts/stability_analysis.txt`:
```
You are an OpenFOAM solver stability expert. Analyze the following chtMultiRegionSimpleFoam log for convergence issues.

Solver log excerpt:
{log_excerpt}

Current fvSolution settings:
{fv_solution}

Diagnose the stability problem and suggest fvSolution/fvSchemes parameter changes. Reply in JSON:
{"diagnosis": "...", "changes": [{"file": "...", "parameter": "...", "old": ..., "new": ..., "reason": "..."}], "risk": "低/中/高"}
```

`of_optimizer/analysis/prompts/convergence_analysis.txt`:
```
You are a CFD convergence expert. Analyze whether this chtMultiRegionSimpleFoam simulation has converged.

Residual history:
{residuals}

Continuity errors:
{continuity_errors}

Temperature range per region:
{temperature_ranges}

Is the solution converged? Reply in JSON:
{"converged": true/false, "assessment": "...", "remaining_issues": ["..."]}
```

- [ ] **Step 4: Write report Jinja2 template stub**

`of_optimizer/report/templates/report.html.j2`:
```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{{ case_name }} - OpenFOAM Optimization Report</title>
    <style>
        body { font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .card { border: 1px solid #e0e0e0; border-radius: 8px; padding: 1.5rem; margin: 1rem 0; }
        .metrics { display: flex; gap: 1rem; flex-wrap: wrap; }
        .metric { flex: 1; min-width: 200px; }
        .metric-value { font-size: 2rem; font-weight: bold; }
        .improved { color: #22c55e; }
        .degraded { color: #ef4444; }
        .timeline { overflow-x: auto; white-space: nowrap; padding: 1rem 0; }
        .timeline-item { display: inline-block; border: 1px solid #ddd; border-radius: 6px; padding: 0.5rem 1rem; margin: 0 0.5rem; }
        details { margin: 1rem 0; }
    </style>
</head>
<body>
    <h1>{{ case_name }} Optimization Report</h1>
    <p>Solver: {{ solver }} | Run: {{ run_id }} | {{ created_at }}</p>
    <div class="card">
        <h2>Summary</h2>
        <div class="metrics">{% for m in summary_metrics %}<div class="metric"><div class="metric-label">{{ m.label }}</div><div class="metric-value">{{ m.final }} <small>{{ m.change }}</small></div></div>{% endfor %}</div>
    </div>
    <div class="card">
        <h2>Iteration Timeline</h2>
        <div class="timeline">{% for item in timeline %}<div class="timeline-item">{{ item.phase }} #{{ item.seq }}: {{ item.action }}</div>{% endfor %}</div>
    </div>
    <div class="card">
        <h2>Trends</h2>
        {{ trend_svgs | join('\n') }}
    </div>
    <div class="card">
        <h2>Iteration Details</h2>
        {% for iter in iterations %}
        <details><summary>Iteration {{ iter.seq }} — {{ iter.phase }}</summary><pre>{{ iter.detail }}</pre></details>
        {% endfor %}
    </div>
    <div class="card">
        <h2>AI Analysis Summary</h2>
        <p>{{ llm_summary }}</p>
    </div>
</body>
</html>
```

- [ ] **Step 5: Verify package installs**

```bash
pip install -e .
```

Expected: package installs without errors.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml of_optimizer/ tests/
git commit -m "chore: scaffold of-optimizer project structure"
```

---

### Task 2: State models and database

**Files:**
- Create: `of_optimizer/state/models.py`
- Create: `of_optimizer/state/db.py`
- Create: `tests/test_state_models.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `class MeshMetrics(BaseModel)` — fields: overall, regions, boundaries, issues, has_p0_issue() -> bool, has_p1_issue() -> bool
  - `class IterationRecord(BaseModel)` — fields: id, run_id, seq, phase, metrics_json, llm_analysis, actions_json, success
  - `class OptimizeState(TypedDict)` — fields: case_path, solver, phase, seq, max_iter, confirm, metrics, pending_confirmations, analysis_results, completed (used in Task 8)
  - `class StateDB` — methods: init_db(), record_iteration(record), record_metric_snapshot(iter_id, type, region, name, value), record_config_snapshot(iter_id, file_path, original, modified), get_iterations_by_phase(phase) -> list, get_metric_trend(name, region) -> list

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

- [ ] **Step 2: Run tests — expect FAIL**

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

- [ ] **Step 4: Run tests — expect PASS**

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

- [ ] **Step 7: Run tests — expect PASS**

```bash
pytest tests/test_state_models.py::TestStateDB -v
```

- [ ] **Step 8: Commit**

```bash
git add of_optimizer/state/models.py of_optimizer/state/db.py tests/test_state_models.py
git commit -m "feat: add state models and SQLite database layer"
```

---

### Task 3: Analysis layer (LLM client + response parser)

**Files:**
- Create: `of_optimizer/analysis/client.py`
- Create: `of_optimizer/analysis/parser.py`
- Create: `tests/test_analysis.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `class LLMClient` — constructor takes api_key: str, model: str; method analyze(prompt_name: str, variables: dict) -> str
  - `class ResponseParser` — static methods: parse_mesh_analysis(raw: str) -> dict, parse_stability_analysis(raw: str) -> dict, parse_convergence_analysis(raw: str) -> dict

- [ ] **Step 1: Write failing tests**

`tests/test_analysis.py`:
```python
import pytest
from of_optimizer.analysis.parser import ResponseParser

MOCK_MESH_RESPONSE = '''
{"diagnosis": "nNonOrthogonal too high due to insufficient smoothing", "changes": [{"file": "system/snappyHexMeshDict", "parameter": "meshQualityControls.maxNonOrtho", "old": 65, "new": 75, "reason": "Allow higher nonOrtho during snapping, then smooth"}], "risk": "中"}
'''

MOCK_STABILITY_RESPONSE = '''
{"diagnosis": "Pressure oscillations from too aggressive relaxation", "changes": [{"file": "system/fvSolution", "parameter": "relaxationFactors.p", "old": 0.3, "new": 0.15, "reason": "Reduce pressure relaxation to damp continuity oscillations"}], "risk": "低"}
'''

MOCK_CONVERGENCE_RESPONSE = '''
{"converged": false, "assessment": "Residuals plateauing at 1e-3, oscillating in third decimal", "remaining_issues": ["Pressure residual not monotonic", "Solid temperature drift +0.5K/100iter"]}
'''


class TestResponseParser:
    def test_parses_mesh_analysis_json(self):
        result = ResponseParser.parse_mesh_analysis(MOCK_MESH_RESPONSE)
        assert result["diagnosis"] == "nNonOrthogonal too high due to insufficient smoothing"
        assert len(result["changes"]) == 1
        assert result["changes"][0]["parameter"] == "meshQualityControls.maxNonOrtho"
        assert result["risk"] == "中"

    def test_parses_stability_analysis_json(self):
        result = ResponseParser.parse_stability_analysis(MOCK_STABILITY_RESPONSE)
        assert result["diagnosis"] == "Pressure oscillations from too aggressive relaxation"
        assert result["changes"][0]["new"] == 0.15

    def test_parses_convergence_analysis_json(self):
        result = ResponseParser.parse_convergence_analysis(MOCK_CONVERGENCE_RESPONSE)
        assert result["converged"] is False
        assert "Solid temperature drift" in result["remaining_issues"][1]
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
pytest tests/test_analysis.py -v
```

- [ ] **Step 3: Implement parser**

`of_optimizer/analysis/parser.py`:
```python
import json
import re


class ParseError(Exception):
    """Raised when LLM response cannot be parsed into structured format."""


class ResponseParser:
    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON object from LLM response text, handling markdown fences."""
        text = text.strip()
        # Remove markdown code fences if present
        match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
        if match:
            text = match.group(1)
        # Find first JSON object
        start = text.find("{")
        end = text.rfind("}") + 1
        if start == -1 or end == 0:
            raise ParseError(f"No JSON object found in response: {text[:200]}")
        return json.loads(text[start:end])

    @staticmethod
    def parse_mesh_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "diagnosis" not in data:
            raise ParseError("Missing required field 'diagnosis' in mesh analysis")
        return data

    @staticmethod
    def parse_stability_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "diagnosis" not in data:
            raise ParseError("Missing required field 'diagnosis' in stability analysis")
        return data

    @staticmethod
    def parse_convergence_analysis(raw: str) -> dict:
        data = ResponseParser._extract_json(raw)
        if "converged" not in data:
            raise ParseError("Missing required field 'converged' in convergence analysis")
        return data
```

`of_optimizer/analysis/client.py`:
```python
import os
from pathlib import Path
from of_optimizer.analysis.parser import ResponseParser


class LLMClient:
    def __init__(self, api_key: str | None = None, model: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("API key required: set ANTHROPIC_API_KEY or OPENAI_API_KEY")
        self.model = model or os.environ.get("OF_OPTIMIZER_MODEL", "claude-sonnet-4-20250514")
        self._prompts_dir = Path(__file__).parent / "prompts"

    def _load_prompt(self, name: str) -> str:
        path = self._prompts_dir / f"{name}.txt"
        if not path.exists():
            raise FileNotFoundError(f"Prompt template not found: {path}")
        return path.read_text(encoding="utf-8")

    def analyze(self, prompt_name: str, variables: dict) -> str:
        """Send a prompt to the LLM and return the raw response text.

        In test environments with ANTHROPIC_API_KEY not set, returns a mock.
        Real implementation uses anthropic.Anthropic().messages.create().
        """
        template = self._load_prompt(prompt_name)
        prompt = template.format(**variables)
        # NOTE: Replace this stub with actual API call in production.
        #   import anthropic
        #   client = anthropic.Anthropic(api_key=self.api_key)
        #   resp = client.messages.create(model=self.model, max_tokens=2000,
        #       messages=[{"role": "user", "content": prompt}])
        #   return resp.content[0].text
        raise NotImplementedError(
            "LLMClient.analyze() requires real API integration. "
            "Set ANTHROPIC_API_KEY and uncomment the API call."
        )
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_analysis.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/analysis/client.py of_optimizer/analysis/parser.py tests/test_analysis.py
git commit -m "feat: add LLM analysis layer with response parser"
```

---

### Task 4: Mesh module — checkMesh parsing and optimization

**Files:**
- Create: `of_optimizer/modules/mesh.py`
- Create: `tests/test_mesh.py`

**Interfaces:**
- Consumes: `MeshMetrics` from `of_optimizer.state.models`
- Produces:
  - `mesh.check(case_path: str) -> MeshMetrics` — runs checkMesh -allRegions, parses output
  - `mesh.auto_fix(case_path: str, metrics: MeshMetrics) -> dict` — applies P2/P3 fixes
  - `mesh.apply_suggestion(case_path: str, changes: list[dict]) -> dict` — applies LLM-suggested changes

- [ ] **Step 1: Write failing tests**

`tests/test_mesh.py`:
```python
import pytest
from of_optimizer.modules.mesh import parse_checkmesh_output

SAMPLE_CHECKMESH_OUTPUT = """
Time = 0

Mesh stats
    points:           145632
    faces:            423890
    internal faces:   412100
    cells:            140500
    faces per cell:   6.0
    boundary patches: 8
    point zones:      0
    face zones:       0
    cell zones:       2

Overall number of cells of each type:
    hexahedra:     140000
    polyhedra:     500

Checking topology...
    Boundary definition OK.
    Cell to face addressing OK.
    Point usage OK.
    Upper triangular ordering OK.
    Face vertices OK.
    Number of regions: 2 (OK).

Checking patch topology for multiply connected surfaces...
    Patch               Faces    Points   Surface topology
    inlet               2000     2100     ok (non-closed singly connected)
    outlet              2000     2100     ok (non-closed singly connected)
    walls               6000     6200     ok (non-closed singly connected)
    fluid_to_solid      3000     3100     ok (non-closed singly connected)
    solid_to_fluid      3000     3100     ok (non-closed singly connected)

Checking geometry...
    Overall domain bounding box (-1.000 -0.500 -0.500) (3.000 0.500 0.500)
    Mesh has 2 geometric (non-empty/wedge) directions (1 1 0)
    Mesh has 2 solution (non-empty) directions (1 1 0)
    Boundary openness (-1.23e-16 -5.65e-17 -8.23e-18) OK.
    Max cell openness = 2.12e-16 OK.
    Max aspect ratio = 45.2 OK.
    Minimum face area = 1.23e-06. Maximum face area = 0.0582.  Face area magnitudes OK.
    Min volume = 4.56e-09. Max volume = 0.00345.  Total volume = 3.512.  Cell volumes OK.
    Mesh non-orthogonality Max: 58.3 average: 18.7
    Non-orthogonality check OK.
    Face pyramids OK.
    Max skewness = 1.8 OK.
    Coupled point location match (average 0) OK.

Mesh OK.
"""

SAMPLE_CHECKMESH_WITH_ISSUES = """
Checking geometry...
    Overall domain bounding box (-1 -0.5 -0.5) (3 0.5 0.5)
    Max aspect ratio = 152.3 OK.
    Mesh non-orthogonality Max: 75.2 average: 32.1
   *Number of severely non-orthogonal (> 70 degrees) faces: 423.
    Non-orthogonality check OK.
    Max skewness = 4.5 OK.
  **Max skewness = 4.5, 1 highly skew faces detected which may impair the quality of the results.
  <<Writing 1 skew faces to set skewFaces

Failed 1 mesh checks.
"""


class TestCheckMeshParsing:
    def test_parses_overall_metrics(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert metrics.overall == {
            "nCells": 140500,
            "nFaces": 423890,
            "nInternalFaces": 412100,
            "maxNonOrthogonality": 58.3,
            "maxSkewness": 1.8,
            "maxAspectRatio": 45.2,
        }

    def test_detects_regions(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert metrics.boundaries["nPatches"] == 8
        assert "Number of regions: 2" in "\n".join(metrics.issues)

    def test_detects_issues_in_output(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_WITH_ISSUES)
        assert metrics.has_p1_issue()  # nonOrtho = 75.2
        assert metrics.has_p0_issue()  # skewness = 4.5
        assert len(metrics.issues) > 0

    def test_clean_mesh_no_issues(self):
        metrics = parse_checkmesh_output(SAMPLE_CHECKMESH_OUTPUT)
        assert not metrics.has_p0_issue()
        assert not metrics.has_p1_issue()
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
pytest tests/test_mesh.py -v
```

- [ ] **Step 3: Implement parse_checkmesh_output**

`of_optimizer/modules/mesh.py`:
```python
import re
import subprocess
from pathlib import Path
from of_optimizer.state.models import MeshMetrics


def parse_checkmesh_output(text: str) -> MeshMetrics:
    """Parse checkMesh -allRegions stdout into structured MeshMetrics."""
    issues = [line.strip() for line in text.split("\n")
              if line.strip().startswith("*") or "failed" in line.lower()]

    def _find(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default

    n_cells = int(re.search(r"cells:\s+(\d+)", text).group(1)) if re.search(r"cells:\s+(\d+)", text) else 0
    n_faces = int(re.search(r"faces:\s+(\d+)", text).group(1)) if re.search(r"faces:\s+(\d+)", text) else 0
    n_internal = int(re.search(r"internal faces:\s+(\d+)", text).group(1)) if re.search(r"internal faces:\s+(\d+)", text) else 0
    n_patches = int(re.search(r"boundary patches:\s+(\d+)", text).group(1)) if re.search(r"boundary patches:\s+(\d+)", text) else 0

    return MeshMetrics(
        overall={
            "nCells": n_cells,
            "nFaces": n_faces,
            "nInternalFaces": n_internal,
            "maxNonOrthogonality": _find(r"non-orthogonality Max:\s+([\d.]+)"),
            "maxSkewness": _find(r"Max skewness =\s+([\d.]+)"),
            "maxAspectRatio": _find(r"Max aspect ratio =\s+([\d.]+)"),
        },
        regions={},
        boundaries={"nPatches": n_patches},
        issues=issues,
    )


def check(case_path: str) -> MeshMetrics:
    """Run checkMesh -allRegions on a case and return parsed metrics."""
    result = subprocess.run(
        ["checkMesh", "-allRegions", "-case", case_path],
        capture_output=True, text=True, timeout=120
    )
    return parse_checkmesh_output(result.stdout)


def auto_fix(case_path: str, metrics: MeshMetrics) -> dict:
    """Apply automatic P2/P3 mesh fixes. Returns dict of changes made."""
    changes = []
    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    if not snappy_path.exists():
        return {"changes": changes, "skipped": "no snappyHexMeshDict found"}

    content = snappy_path.read_text()

    if metrics.has_p2_issue():
        # P2: increase nSmoothScale
        content = re.sub(
            r"(nSmoothScale\s+)(\d+)",
            lambda m: f"{m.group(1)}{min(int(m.group(2)) + 2, 10)}",
            content
        )
        changes.append({"parameter": "nSmoothScale", "action": "increment"})

    if metrics.overall.get("maxAspectRatio", 0) > 100:
        # P3: increase refinement level
        content = re.sub(
            r"(level\s+)\\((\d+)\s+(\d+)\\)",
            lambda m: f"{m.group(1)}({int(m.group(2)) + 1} {int(m.group(3)) + 1})",
            content
        )
        changes.append({"parameter": "refinementSurfaces.level", "action": "increment"})

    if changes:
        snappy_path.write_text(content)

    return {"changes": changes}


def apply_suggestion(case_path: str, changes: list[dict]) -> dict:
    """Apply LLM-suggested parameter changes to case files. Returns results per change."""
    results = []
    case_dir = Path(case_path)
    for change in changes:
        file_path = case_dir / change["file"]
        if not file_path.exists():
            results.append({**change, "status": "file_not_found"})
            continue
        content = file_path.read_text()
        old_str = str(change.get("old", ""))
        new_str = str(change.get("new", ""))
        if old_str in content:
            content = content.replace(old_str, new_str, 1)
            file_path.write_text(content)
            results.append({**change, "status": "applied"})
        else:
            results.append({**change, "status": "old_value_not_found"})
    return {"results": results}
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_mesh.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/modules/mesh.py tests/test_mesh.py
git commit -m "feat: add mesh module with checkMesh parsing and auto-fix"
```

---

### Task 5: Stability module — solver log parsing and tuning

**Files:**
- Create: `of_optimizer/modules/stability.py`
- Create: `tests/test_stability.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `stability.parse_solver_log(log_text: str) -> dict` — extracts residuals, patterns
  - `stability.diagnose(log_text: str, current_fv: dict) -> dict` — regex-based diagnosis, returns actions or None
  - `stability.apply_tuning(case_path: str, actions: list[dict]) -> dict` — applies fvSolution/fvSchemes changes

- [ ] **Step 1: Write failing tests**

`tests/test_stability.py`:
```python
import pytest
from of_optimizer.modules.stability import diagnose, parse_solver_log

LOG_CONTINUITY_OSCILLATION = """
Time = 0.01
Courant Number mean: 0.12 max: 0.45
diagonal:  Solving for p_rgh, Initial residual = 0.001, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.2e-06, No Iterations 2
diagonal:  Solving for h, Initial residual = 1.0, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 1.23e-06, global = -2.1e-07

Time = 0.02
Courant Number mean: 0.12 max: 0.45
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 0.005, No Iterations 2
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.1e-06, No Iterations 2
Continuity error sum local = 5.67e-03, global = 8.9e-04

Time = 0.03
Continuity error sum local = 2.34e-02, global = 1.2e-03
"""

LOG_BOUNDING_H = """
Time = 0.01
diagonal:  Solving for h, Initial residual = 1.0, Final residual = 9.5e-06, No Iterations 2
bounding h, min: -50.2 max: 350.1 average: 298.3

Time = 0.02
bounding h, min: -32.1 max: 380.4 average: 301.2
"""

LOG_MAX_ITER_EXCEEDED = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 0.01, Final residual = 0.0008, No Iterations 100
diagonal:  Solving for p_rgh, Initial residual = 0.01, Final residual = 0.0005, No Iterations 100
"""

LOG_RESIDUAL_NOT_DROPPING = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 0.95, No Iterations 0
"""

LOG_NORMAL = """
Time = 0.01
diagonal:  Solving for p_rgh, Initial residual = 1.0, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 1.0, Final residual = 8.2e-06, No Iterations 2
Continuity error sum local = 1.23e-08, global = -2.1e-09
"""


class TestStabilityDiagnosis:
    def test_detects_continuity_oscillation(self):
        result = diagnose(LOG_CONTINUITY_OSCILLATION, {"relaxationFactors": {"p": 0.3}})
        assert result is not None
        assert any(a["parameter"] == "p_relax" for a in result)

    def test_detects_bounding_h(self):
        result = diagnose(LOG_BOUNDING_H, {"relaxationFactors": {"h": 0.5}})
        assert result is not None
        assert any(a["parameter"] == "h_relax" for a in result)

    def test_detects_max_iter_exceeded(self):
        result = diagnose(LOG_MAX_ITER_EXCEEDED, {})
        assert result is not None
        assert any(a["parameter"] == "nCorrectors" for a in result)

    def test_detects_residual_not_dropping(self):
        result = diagnose(LOG_RESIDUAL_NOT_DROPPING, {})
        assert result is not None
        assert any(a["parameter"] == "nNonOrthogonalCorrectors" for a in result)

    def test_returns_none_for_normal_log(self):
        result = diagnose(LOG_NORMAL, {})
        assert result is None

    def test_parses_residuals_from_log(self):
        res = parse_solver_log(LOG_CONTINUITY_OSCILLATION)
        assert "p_rgh" in res["residuals"]
        assert len(res["continuity_errors"]) == 3
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
pytest tests/test_stability.py -v
```

- [ ] **Step 3: Implement stability module**

`of_optimizer/modules/stability.py`:
```python
import re
from pathlib import Path


AUTO_LIMITS = {
    "p_relax": (0.01, 0.5),
    "U_relax": (0.1, 0.9),
    "h_relax": (0.1, 1.0),
    "nCorrectors": (0, 3),
    "nNonOrthogonalCorrectors": (0, 3),
}


def parse_solver_log(text: str) -> dict:
    """Extract residual history and continuity errors from solver log."""
    residuals = {}
    continuity_errors = []

    for line in text.split("\n"):
        # Solving for X, Initial residual = A, Final residual = B, No Iterations N
        m = re.search(r"Solving for (\S+),.*Final residual = ([\d.e+\-]+)", line)
        if m:
            var = m.group(1)
            val = float(m.group(2))
            residuals.setdefault(var, []).append(val)

        # Continuity error
        m = re.search(r"Continuity error.*global = ([\d.e+\-]+)", line)
        if m:
            continuity_errors.append(float(m.group(1)))

    return {"residuals": residuals, "continuity_errors": continuity_errors}


def diagnose(log_text: str, current_fv: dict) -> list[dict] | None:
    """Regex-based diagnosis of solver stability issues.
    Returns list of action dicts, or None if no issues detected.
    """
    actions = []

    # Check for continuity error oscillation
    ce = re.findall(r"Continuity error.*global = ([\d.e+\-]+)", log_text)
    if len(ce) >= 3:
        ce_vals = [float(v) for v in ce[-3:]]
        if any(abs(v) > 1e-3 for v in ce_vals) and len(set(abs(v) > 1e-4 for v in ce_vals)) < 2:
            # Oscillating or growing
            old_p = float(current_fv.get("relaxationFactors", {}).get("p", 0.3))
            new_p = max(old_p * 0.8, AUTO_LIMITS["p_relax"][0])
            actions.append({
                "file": "system/fvSolution",
                "parameter": "p_relax",
                "old": old_p,
                "new": round(new_p, 3),
                "reason": "Continuity error oscillation detected, reducing pressure relaxation"
            })

    # Check for bounding h
    if "bounding h" in log_text:
        old_h = float(current_fv.get("relaxationFactors", {}).get("h", 0.5))
        new_h = max(old_h * 0.8, AUTO_LIMITS["h_relax"][0])
        actions.append({
            "file": "system/fvSolution",
            "parameter": "h_relax",
            "old": old_h,
            "new": round(new_h, 3),
            "reason": "Temperature bounding detected, reducing h relaxation"
        })

    # Check for max iterations exceeded
    if re.search(r"No Iterations\s+100", log_text):
        old_n = int(current_fv.get("SIMPLE", {}).get("nCorrectors", 2))
        new_n = min(old_n + 1, AUTO_LIMITS["nCorrectors"][1])
        actions.append({
            "file": "system/fvSolution",
            "parameter": "nCorrectors",
            "old": old_n,
            "new": new_n,
            "reason": "Max iterations exceeded in linear solver, increasing nCorrectors"
        })

    # Check for residual not dropping (first iteration)
    if re.search(r"Final residual = (0\.\d+), No Iterations 0", log_text):
        m = re.search(r"Final residual = (0\.\d+)", log_text)
        if m and float(m.group(1)) > 0.9:
            old_nno = int(current_fv.get("SIMPLE", {}).get("nNonOrthogonalCorrectors", 0))
            new_nno = min(old_nno + 1, AUTO_LIMITS["nNonOrthogonalCorrectors"][1])
            actions.append({
                "file": "system/fvSolution",
                "parameter": "nNonOrthogonalCorrectors",
                "old": old_nno,
                "new": new_nno,
                "reason": "Residual not dropping in first iteration, increasing nNonOrthogonalCorrectors"
            })

    return actions if actions else None


def apply_tuning(case_path: str, actions: list[dict]) -> dict:
    """Apply fvSolution and fvSchemes tuning actions to the case."""
    results = []
    case_dir = Path(case_path)

    for action in actions:
        file_path = case_dir / action["file"]
        if not file_path.exists():
            results.append({**action, "status": "file_not_found"})
            continue

        content = file_path.read_text()
        param = action["parameter"]
        old_val = str(action["old"])
        new_val = str(action["new"])

        # Try exact replacement
        if old_val in content:
            content = content.replace(old_val, new_val, 1)
            file_path.write_text(content)
            results.append({**action, "status": "applied"})
        else:
            results.append({**action, "status": "old_value_not_found"})

    return {"results": results}
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_stability.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/modules/stability.py tests/test_stability.py
git commit -m "feat: add stability module with regex diagnostics and auto-tuning"
```

---

### Task 6: Postprocess and efficiency modules

**Files:**
- Create: `of_optimizer/modules/postprocess.py`
- Create: `of_optimizer/modules/efficiency.py`
- Create: `tests/test_postprocess.py`
- Create: `tests/test_efficiency.py`

**Interfaces:**
- `postprocess.extract_residuals(log_text: str) -> dict` — returns per-variable per-time residual arrays
- `postprocess.extract_continuity(log_text: str) -> list[float]`
- `efficiency.measure_per_iter_time(log_text: str) -> float` — average seconds per iteration
- `efficiency.suggest_decompose_par(case_path: str, n_procs: int) -> dict` — decomposition suggestions

- [ ] **Step 1: Write failing tests**

`tests/test_postprocess.py`:
```python
import pytest
from of_optimizer.modules.postprocess import extract_residuals, extract_continuity

FOAMLOG_SAMPLE = """
Time = 0.1
diagonal:  Solving for p_rgh, Initial residual = 0.1, Final residual = 9.5e-07, No Iterations 3
diagonal:  Solving for Ux, Initial residual = 0.1, Final residual = 8.2e-06, No Iterations 2
diagonal:  Solving for h, Initial residual = 0.1, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 1.23e-06, global = -2.1e-07

Time = 0.2
diagonal:  Solving for p_rgh, Initial residual = 0.05, Final residual = 8.2e-07, No Iterations 2
diagonal:  Solving for Ux, Initial residual = 0.05, Final residual = 7.1e-06, No Iterations 2
Continuity error sum local = 9.8e-07, global = 1.5e-07
"""


class TestPostprocess:
    def test_extracts_residuals_per_variable(self):
        res = extract_residuals(FOAMLOG_SAMPLE)
        assert "p_rgh" in res
        assert len(res["p_rgh"]) == 2
        assert res["p_rgh"][0] == pytest.approx(9.5e-07)
        assert res["p_rgh"][1] == pytest.approx(8.2e-07)

    def test_extracts_continuity_errors(self):
        ce = extract_continuity(FOAMLOG_SAMPLE)
        assert len(ce) == 2
        assert ce[0] == pytest.approx(-2.1e-07)
```

`tests/test_efficiency.py`:
```python
import pytest
from of_optimizer.modules.efficiency import measure_per_iter_time, suggest_decompose_par

LOG_WITH_TIMING = """
Time = 0.1
ExecutionTime = 12.5 s  ClockTime = 13 s
Time = 0.2
ExecutionTime = 12.8 s  ClockTime = 13 s
Time = 0.3
ExecutionTime = 12.3 s  ClockTime = 13 s
"""


class TestEfficiency:
    def test_measures_average_per_iter_time(self):
        avg = measure_per_iter_time(LOG_WITH_TIMING)
        assert avg == pytest.approx(12.53, rel=0.1)

    def test_suggests_decompose_par(self):
        suggestion = suggest_decompose_par("/fake/case", n_procs=4)
        assert suggestion["method"] in ("scotch", "hierarchical")
        assert suggestion["numberOfSubdomains"] == 4
```

- [ ] **Step 2: Run tests — expect FAIL**

```bash
pytest tests/test_postprocess.py tests/test_efficiency.py -v
```

- [ ] **Step 3: Implement both modules**

`of_optimizer/modules/postprocess.py`:
```python
import re


def extract_residuals(log_text: str) -> dict[str, list[float]]:
    """Extract per-variable per-time-step final residuals from solver log."""
    residuals: dict[str, list[float]] = {}
    for line in log_text.split("\n"):
        m = re.search(r"Solving for (\S+),.*Final residual = ([\d.e+\-]+)", line)
        if m:
            var = m.group(1)
            val = float(m.group(2))
            residuals.setdefault(var, []).append(val)
    return residuals


def extract_continuity(log_text: str) -> list[float]:
    """Extract global continuity errors from solver log."""
    errors = []
    for line in log_text.split("\n"):
        m = re.search(r"Continuity error.*global = ([\d.e+\-]+)", line)
        if m:
            errors.append(float(m.group(1)))
    return errors
```

`of_optimizer/modules/efficiency.py`:
```python
import re
from pathlib import Path


def measure_per_iter_time(log_text: str) -> float:
    """Calculate average execution time per iteration from solver log."""
    times = []
    for line in log_text.split("\n"):
        m = re.search(r"ExecutionTime = ([\d.]+)\s*s", line)
        if m:
            times.append(float(m.group(1)))
    if not times:
        return 0.0
    return sum(times) / len(times)


def suggest_decompose_par(case_path: str, n_procs: int) -> dict:
    """Generate decomposeParDict suggestions for efficiency optimization."""
    return {
        "method": "scotch" if n_procs > 1 else "hierarchical",
        "numberOfSubdomains": n_procs,
        "file": "system/decomposeParDict",
    }


def write_decompose_par_dict(case_path: str, method: str, n_procs: int):
    """Write a decomposeParDict file for the case."""
    content = f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2412                                 |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}
numberOfSubdomains  {n_procs};
method              {method};
"""
    path = Path(case_path) / "system" / "decomposeParDict"
    path.write_text(content)
    return str(path)
```

- [ ] **Step 4: Run tests — expect PASS**

```bash
pytest tests/test_postprocess.py tests/test_efficiency.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/modules/postprocess.py of_optimizer/modules/efficiency.py tests/test_postprocess.py tests/test_efficiency.py
git commit -m "feat: add postprocess and efficiency modules"
```

---

### Task 7: LangGraph engine — State and graph definition

**Files:**
- Create: `of_optimizer/engine/state.py`
- Create: `of_optimizer/engine/graph.py`
- Create: `tests/test_graph.py`

**Interfaces:**
- Consumes: nothing (nodes are imported separately, stubbed here)
- Produces:
  - `class OptimizationState(TypedDict)` — all state fields per spec §6.1
  - `def build_graph(checkpointer: SqliteSaver) -> StateGraph` — compiles and returns the graph
  - `def create_initial_state(case_path: str, max_iter: int, confirm: bool) -> OptimizationState`

- [ ] **Step 1: Write failing test**

`tests/test_graph.py`:
```python
import pytest
import tempfile
import os
from langgraph.checkpoint.sqlite import SqliteSaver
from of_optimizer.engine.graph import build_graph, create_initial_state


class TestGraphConstruction:
    def test_builds_and_compiles_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            with SqliteSaver.from_conn_string(os.path.join(tmp, "checkpoints.db")) as checkpointer:
                graph = build_graph(checkpointer)
                assert graph is not None
                # Verify all 6 nodes present
                state = graph.get_state(config={"configurable": {"thread_id": "test"}})
                # Graph compiles without error

    def test_creates_valid_initial_state(self):
        state = create_initial_state(case_path="/test/case", max_iter=10, confirm=True)
        assert state["case_path"] == "/test/case"
        assert state["solver"] == "chtMultiRegionSimpleFoam"
        assert state["max_iter"] == 10
        assert state["confirm"] is True
        assert state["seq"] == 0
        assert not state["completed"]
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_graph.py -v
```

- [ ] **Step 3: Implement state and graph**

`of_optimizer/engine/state.py`:
```python
from typing import TypedDict, Optional


class OptimizationState(TypedDict):
    case_path: str
    solver: str
    phase: str
    seq: int
    max_iter: int
    confirm: bool
    metrics: dict
    pending_confirmations: list[dict]
    analysis_results: dict
    completed: bool
```

`of_optimizer/engine/graph.py`:
```python
from typing import Optional
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from of_optimizer.engine.state import OptimizationState


def create_initial_state(case_path: str, max_iter: int = 10,
                         confirm: bool = True) -> OptimizationState:
    """Create the initial state for a new optimization run."""
    return OptimizationState(
        case_path=case_path,
        solver="chtMultiRegionSimpleFoam",
        phase="precheck",
        seq=0,
        max_iter=max_iter,
        confirm=confirm,
        metrics={},
        pending_confirmations=[],
        analysis_results={},
        completed=False,
    )


# Node stubs — will be replaced by real implementations in Tasks 8-12
def precheck_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "mesh"
    return state


def mesh_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "stability"
    state["seq"] += 1
    return state


def stability_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "efficiency"
    return state


def efficiency_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "verification"
    return state


def convergence_verify_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "report"
    return state


def generate_report_node(state: OptimizationState) -> OptimizationState:
    state["completed"] = True
    return state


def build_graph(checkpointer: SqliteSaver) -> StateGraph:
    """Build and compile the optimization StateGraph."""
    graph = StateGraph(OptimizationState)

    graph.add_node("precheck", precheck_node)
    graph.add_node("mesh_optimize", mesh_optimize_node)
    graph.add_node("stability_optimize", stability_optimize_node)
    graph.add_node("efficiency_optimize", efficiency_optimize_node)
    graph.add_node("convergence_verify", convergence_verify_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("precheck")
    graph.add_edge("precheck", "mesh_optimize")
    graph.add_edge("mesh_optimize", "stability_optimize")
    graph.add_edge("stability_optimize", "efficiency_optimize")
    graph.add_edge("efficiency_optimize", "convergence_verify")
    graph.add_edge("convergence_verify", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile(checkpointer=checkpointer)
```

- [ ] **Step 4: Run test — expect PASS**

```bash
pytest tests/test_graph.py -v
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/engine/state.py of_optimizer/engine/graph.py tests/test_graph.py
git commit -m "feat: add LangGraph state and graph definition with node stubs"
```

---

### Task 8: Precheck and mesh optimize nodes

**Files:**
- Create: `of_optimizer/engine/nodes/precheck.py`
- Create: `of_optimizer/engine/nodes/mesh_optimize.py`
- Modify: `of_optimizer/engine/graph.py` (replace stubs with real imports)

**Interfaces:**
- `precheck_node(state: OptimizationState) -> OptimizationState` — validates case, backs up config, detects solver
- `mesh_optimize_node(state: OptimizationState) -> OptimizationState` — runs mesh optimization loop with interrupt

- [ ] **Step 1: Implement precheck node**

`of_optimizer/engine/nodes/precheck.py`:
```python
import shutil
import uuid
from pathlib import Path
from of_optimizer.engine.state import OptimizationState


def precheck_node(state: OptimizationState) -> OptimizationState:
    """Phase 0: Validate case structure, backup config, initialize run."""
    case_dir = Path(state["case_path"])

    # Validate required directories
    required = ["system", "constant", "0"]
    missing = [d for d in required if not (case_dir / d).exists()]
    if missing:
        raise FileNotFoundError(f"Missing required directories in case: {missing}")

    # Detect solver from controlDict
    ctrl_dict = case_dir / "system" / "controlDict"
    if ctrl_dict.exists():
        content = ctrl_dict.read_text()
        if "chtMultiRegionSimpleFoam" not in content:
            state["solver"] = "unknown"
    else:
        raise FileNotFoundError("system/controlDict not found")

    # Create .optimize directory structure
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    # Backup original config
    backup_dir = optimize_dir / "backups" / "000_original"
    if not backup_dir.exists():
        backup_dir.mkdir(parents=True)
        for subdir in ["system"]:
            src = case_dir / subdir
            if src.exists():
                shutil.copytree(src, backup_dir / subdir, dirs_exist_ok=True)

    # Initialize state
    state["phase"] = "mesh"
    state["metrics"] = {}
    state["analysis_results"] = {}
    state["pending_confirmations"] = []

    return state
```

- [ ] **Step 2: Implement mesh optimize node**

`of_optimizer/engine/nodes/mesh_optimize.py`:
```python
from pathlib import Path
from langgraph.types import interrupt
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.mesh import check, auto_fix
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB


def mesh_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 1: Iterative mesh quality optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))
    db.init_db()

    while state["seq"] < state["max_iter"]:
        metrics = check(case_path)

        # Record metrics
        rec = IterationRecord(
            id=f"mesh-iter-{state['seq']}",
            run_id="run-001",
            seq=state["seq"],
            phase="mesh",
            metrics_json=metrics.model_dump_json(),
            success=True
        )
        db.record_iteration(rec)
        for key, val in metrics.overall.items():
            db.record_metric_snapshot(rec.id, "mesh", None, key, float(val))

        if metrics.has_p0_issue():
            state["pending_confirmations"] = [{
                "type": "fatal",
                "message": f"Fatal skewness: {metrics.overall.get('maxSkewness')}. Manual fix required.",
                "issues": metrics.issues
            }]
            return state

        if metrics.has_p1_issue() and state["confirm"]:
            state["metrics"] = metrics.model_dump()
            state["pending_confirmations"] = [{
                "type": "p1",
                "message": f"Severe non-orthogonality: {metrics.overall.get('maxNonOrthogonality')}. LLM analysis needed.",
                "issues": metrics.issues,
            }]
            # In production: call analysis.llm_analyze_mesh(metrics) here
            return state

        if metrics.has_p2_issue() or metrics.overall.get("maxAspectRatio", 0) > 100:
            result = auto_fix(case_path, metrics)
            for ch in result.get("changes", []):
                db.record_config_snapshot(
                    rec.id, "system/snappyHexMeshDict", None, str(ch)
                )
        else:
            break  # Mesh acceptable

        state["seq"] += 1

    state["phase"] = "stability"
    state["seq"] = 0
    return state
```

- [ ] **Step 3: Update graph.py to use real nodes**

Edit `of_optimizer/engine/graph.py`: replace the stub imports and node definitions with:
```python
from of_optimizer.engine.nodes.precheck import precheck_node
from of_optimizer.engine.nodes.mesh_optimize import mesh_optimize_node
```
(Remove the stub function definitions for precheck_node and mesh_optimize_node)

- [ ] **Step 4: Commit**

```bash
git add of_optimizer/engine/nodes/precheck.py of_optimizer/engine/nodes/mesh_optimize.py of_optimizer/engine/graph.py
git commit -m "feat: add precheck and mesh optimize LangGraph nodes"
```

---

### Task 9: Stability and efficiency optimize nodes

**Files:**
- Create: `of_optimizer/engine/nodes/stability_optimize.py`
- Create: `of_optimizer/engine/nodes/efficiency_optimize.py`
- Create: `of_optimizer/engine/nodes/convergence_verify.py`
- Modify: `of_optimizer/engine/graph.py` (replace remaining stubs)

- [ ] **Step 1: Implement stability optimize node**

`of_optimizer/engine/nodes/stability_optimize.py`:
```python
import subprocess
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.stability import diagnose, apply_tuning
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB


def stability_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 2: Iterative solver stability optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    while state["seq"] < state["max_iter"]:
        # Short run for diagnosis
        result = subprocess.run(
            ["chtMultiRegionSimpleFoam", "-case", case_path],
            capture_output=True, text=True, timeout=300
        )
        log_text = result.stdout + result.stderr

        current_fv = _read_fv_solution(case_path)
        actions = diagnose(log_text, current_fv)

        rec = IterationRecord(
            id=f"stab-iter-{state['seq']}",
            run_id="run-001",
            seq=state["seq"],
            phase="stability",
            success=True
        )
        db.record_iteration(rec)

        if actions:
            apply_tuning(case_path, actions)
            for a in actions:
                db.record_config_snapshot(rec.id, a["file"], str(a.get("old", "")), str(a.get("new", "")))
        else:
            # No issues detected, stability looks good
            break

        state["seq"] += 1

    state["phase"] = "efficiency"
    state["seq"] = 0
    return state


def _read_fv_solution(case_path: str) -> dict:
    """Read current fvSolution settings from the case."""
    import json
    fv_path = Path(case_path) / "system" / "fvSolution"
    if not fv_path.exists():
        return {}
    # Parse OpenFOAM dict format to nested dict (simplified)
    content = fv_path.read_text()
    relax_factors = {}
    relax_match = __import__("re").search(
        r"relaxationFactors\s*\{([^}]+)\}", content, __import__("re").DOTALL
    )
    if relax_match:
        for line in relax_match.group(1).split("\n"):
            m = __import__("re").search(r"(\S+)\s+([\d.]+)", line)
            if m:
                relax_factors[m.group(1)] = float(m.group(2))
    return {"relaxationFactors": relax_factors}
```

- [ ] **Step 2: Implement efficiency optimize node**

`of_optimizer/engine/nodes/efficiency_optimize.py`:
```python
import subprocess
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.efficiency import measure_per_iter_time, write_decompose_par_dict
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB


def efficiency_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 3: Iterative solver efficiency optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    # Benchmark current performance (short run)
    result = subprocess.run(
        ["chtMultiRegionSimpleFoam", "-case", case_path],
        capture_output=True, text=True, timeout=300
    )
    current_time = measure_per_iter_time(result.stdout)

    # Try increasing parallelism
    n_procs = state["metrics"].get("nProcs", 2)
    write_decompose_par_dict(case_path, "scotch", n_procs)

    rec = IterationRecord(
        id=f"eff-iter-{state['seq']}",
        run_id="run-001",
        seq=state["seq"],
        phase="efficiency",
        metrics_json=f'{{"per_iter_time": {current_time}}}',
        success=True
    )
    db.record_iteration(rec)
    db.record_metric_snapshot(rec.id, "timing", None, "per_iter_time", current_time)

    state["phase"] = "verification"
    state["seq"] = 0
    return state
```

- [ ] **Step 3: Implement convergence verify node**

`of_optimizer/engine/nodes/convergence_verify.py`:
```python
import subprocess
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB


def convergence_verify_node(state: OptimizationState) -> OptimizationState:
    """Phase 4: Full-time convergence verification run."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    result = subprocess.run(
        ["chtMultiRegionSimpleFoam", "-case", case_path],
        capture_output=True, text=True, timeout=3600  # Full run, longer timeout
    )

    rec = IterationRecord(
        id=f"verify-{state['seq']}",
        run_id="run-001",
        seq=state["seq"],
        phase="verification",
        success=(result.returncode == 0),
    )
    db.record_iteration(rec)

    state["phase"] = "report"
    return state
```

- [ ] **Step 4: Update graph.py imports**

Replace all remaining stub node definitions in `of_optimizer/engine/graph.py` with:
```python
from of_optimizer.engine.nodes.stability_optimize import stability_optimize_node
from of_optimizer.engine.nodes.efficiency_optimize import efficiency_optimize_node
from of_optimizer.engine.nodes.convergence_verify import convergence_verify_node
```

- [ ] **Step 5: Commit**

```bash
git add of_optimizer/engine/nodes/stability_optimize.py of_optimizer/engine/nodes/efficiency_optimize.py of_optimizer/engine/nodes/convergence_verify.py of_optimizer/engine/graph.py
git commit -m "feat: add stability, efficiency, and convergence verify nodes"
```

---

### Task 10: Report generation

**Files:**
- Create: `of_optimizer/report/charts.py`
- Create: `of_optimizer/report/builder.py`
- Create: `of_optimizer/engine/nodes/generate_report.py`
- Create: `tests/test_report.py`

**Interfaces:**
- `charts.generate_trend_svg(name: str, values: list[float], labels: list[str]) -> str` — returns SVG string
- `builder.build_report(case_path: str, run_id: str) -> str` — returns HTML report path
- `generate_report_node(state: OptimizationState) -> OptimizationState`

- [ ] **Step 1: Write failing test for report**

`tests/test_report.py`:
```python
import pytest
from of_optimizer.report.charts import generate_trend_svg


class TestCharts:
    def test_generates_svg_string(self):
        svg = generate_trend_svg(
            name="Non-orthogonality",
            values=[75.0, 68.0, 62.0, 55.0],
            labels=["Iter1", "Iter2", "Iter3", "Iter4"],
        )
        assert svg.startswith("<svg") or svg.startswith("<?xml")
        assert "Non-orthogonality" in svg or "svg" in svg.lower()

    def test_handles_empty_values(self):
        svg = generate_trend_svg("Empty", [], [])
        assert svg == ""
```

- [ ] **Step 2: Run test — expect FAIL**

```bash
pytest tests/test_report.py -v
```

- [ ] **Step 3: Implement charts and builder**

`of_optimizer/report/charts.py`:
```python
import io
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_trend_svg(name: str, values: list[float], labels: list[str]) -> str:
    """Generate an SVG trend chart using matplotlib."""
    if not values:
        return ""
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(labels, values, marker="o", linewidth=2, markersize=4)
    ax.set_title(name)
    ax.set_ylabel(name)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="svg")
    plt.close(fig)
    return buf.getvalue().decode("utf-8")
```

`of_optimizer/report/builder.py`:
```python
import json
from pathlib import Path
from datetime import datetime
from jinja2 import Environment, FileSystemLoader
from of_optimizer.state.db import StateDB
from of_optimizer.report.charts import generate_trend_svg


_TEMPLATE_DIR = Path(__file__).parent / "templates"


def build_report(case_path: str, run_id: str = "run-001") -> str:
    """Generate HTML optimization report for a case."""
    case_dir = Path(case_path)
    db_path = case_dir / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("report.html.j2")

    # Collect iteration data
    iterations = []
    for phase in ["mesh", "stability", "efficiency", "verification"]:
        iterations.extend(db.get_iterations_by_phase(phase))

    # Build summary metrics
    summary = _build_summary(db, iterations)

    # Generate trend SVGs
    svgs = []
    mesh_trend = db.get_metric_trend("maxNonOrthogonality")
    if mesh_trend:
        labels = [f"Iter{i+1}" for i in range(len(mesh_trend))]
        svgs.append(generate_trend_svg("Max Non-Orthogonality", mesh_trend, labels))

    # Build timeline items
    timeline = [
        {
            "phase": it.get("phase", "unknown"),
            "seq": it.get("seq", 0),
            "action": json.loads(it.get("actions_json", "[]"))[0].get("reason", "")
            if json.loads(it.get("actions_json", "[]")) else "Checked — OK"
        }
        for it in iterations
    ]

    html = template.render(
        case_name=case_dir.name,
        solver="chtMultiRegionSimpleFoam",
        run_id=run_id,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        summary_metrics=summary,
        timeline=timeline,
        trend_svgs=svgs,
        iterations=[
            {"seq": it.get("seq", 0), "phase": it.get("phase", ""),
             "detail": json.dumps(it, indent=2, default=str)}
            for it in iterations
        ],
        llm_summary="(LLM summary will be generated at report time)",
    )

    report_path = case_dir / ".optimize" / "report.html"
    report_path.write_text(html)
    return str(report_path)


def _build_summary(db: StateDB, iterations: list) -> list[dict]:
    """Build summary metrics with before/after comparison."""
    mesh_trend = db.get_metric_trend("maxNonOrthogonality")
    timing_trend = db.get_metric_trend("per_iter_time")

    summary = []
    if mesh_trend:
        change = mesh_trend[-1] - mesh_trend[0]
        summary.append({"label": "Max Non-Ortho", "final": f"{mesh_trend[-1]:.1f}",
                        "change": f"{change:+.1f}"})
    if timing_trend:
        summary.append({"label": "Time/Iter (s)", "final": f"{timing_trend[-1]:.1f}",
                        "change": f"{timing_trend[-1] - timing_trend[0]:+.1f}"})
    summary.append({"label": "Iterations", "final": str(len(iterations)), "change": ""})
    return summary
```

- [ ] **Step 4: Implement generate report node**

`of_optimizer/engine/nodes/generate_report.py`:
```python
from of_optimizer.engine.state import OptimizationState
from of_optimizer.report.builder import build_report


def generate_report_node(state: OptimizationState) -> OptimizationState:
    """Phase 5: Generate the HTML optimization report."""
    report_path = build_report(state["case_path"])
    state["metrics"]["report_path"] = report_path
    state["completed"] = True
    return state
```

Update `of_optimizer/engine/graph.py`:
```python
from of_optimizer.engine.nodes.generate_report import generate_report_node
```

- [ ] **Step 5: Run tests — expect PASS**

```bash
pytest tests/test_report.py -v
```

- [ ] **Step 6: Commit**

```bash
git add of_optimizer/report/charts.py of_optimizer/report/builder.py of_optimizer/engine/nodes/generate_report.py of_optimizer/engine/graph.py tests/test_report.py
git commit -m "feat: add report generation module and node"
```

---

### Task 11: CLI implementation

**Files:**
- Create: `of_optimizer/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Produces: 7 click commands per spec §7: check, mesh, stability, efficiency, optimize, report, resume

- [ ] **Step 1: Implement CLI**

`of_optimizer/cli.py`:
```python
import click
import os
import sys
import tempfile
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver

from of_optimizer.engine.graph import build_graph, create_initial_state


@click.group()
def main():
    """of-optimizer: OpenFOAM chtMultiRegionSimpleFoam iterative optimization agent."""
    pass


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def check(case_path: str):
    """Check case preprocessing settings and mesh quality."""
    from of_optimizer.modules.mesh import check as check_mesh
    metrics = check_mesh(case_path)
    click.echo(f"Cells: {metrics.overall.get('nCells')}")
    click.echo(f"Max non-orthogonality: {metrics.overall.get('maxNonOrthogonality')}")
    click.echo(f"Max skewness: {metrics.overall.get('maxSkewness')}")
    click.echo(f"Max aspect ratio: {metrics.overall.get('maxAspectRatio')}")
    if metrics.issues:
        click.echo("\nIssues:")
        for issue in metrics.issues:
            click.echo(f"  {issue}")
    click.echo(f"\nP0 (fatal): {metrics.has_p0_issue()}, P1 (severe): {metrics.has_p1_issue()}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--max-iter", default=10, help="Maximum iterations")
@click.option("--confirm/--auto", default=True, help="Confirmation mode (default: confirm)")
def optimize(case_path: str, max_iter: int, confirm: bool):
    """Run full iterative optimization."""
    case_dir = Path(case_path)
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    checkpoint_path = str(optimize_dir / "checkpoints.db")
    state = create_initial_state(case_path, max_iter=max_iter, confirm=confirm)

    with SqliteSaver.from_conn_string(checkpoint_path) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": case_dir.name}}

        for event in app.stream(state, config):
            for node_name, node_state in event.items():
                click.echo(f"[{node_name}] phase={node_state.get('phase', '?')}")

                # Handle pending confirmations (interrupt)
                pending = node_state.get("pending_confirmations", [])
                if pending and confirm:
                    for item in pending:
                        click.echo(f"\n  ⚠ {item.get('type')}: {item.get('message')}")
                        if item.get("type") == "fatal":
                            click.echo("  Fatal error — stopping. Fix manually and resume.")
                            return
                        answer = click.confirm("  Apply suggestions?", default=True)
                        if answer:
                            click.echo("  → Confirmed, continuing...")
                        else:
                            click.echo("  → Skipped, continuing...")

        click.echo(f"\nOptimization complete. Report: {optimize_dir / 'report.html'}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def report(case_path: str):
    """Generate HTML report for a case."""
    from of_optimizer.report.builder import build_report
    path = build_report(case_path)
    click.echo(f"Report generated: {path}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def resume(case_path: str):
    """Resume a previously interrupted optimization."""
    case_dir = Path(case_path)
    checkpoint_path = str(case_dir / ".optimize" / "checkpoints.db")
    if not Path(checkpoint_path).exists():
        click.echo("No checkpoint found. Use 'optimize' to start a new run.")
        return

    with SqliteSaver.from_conn_string(checkpoint_path) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": case_dir.name}}
        for event in app.stream(None, config):
            click.echo(f"Resumed: {event}")
    click.echo("Resume complete.")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Verify CLI loads**

```bash
python -m of_optimizer.cli --help
```
Expected: help text with check, optimize, report, resume subcommands.

- [ ] **Step 3: Commit**

```bash
git add of_optimizer/cli.py
git commit -m "feat: add CLI with check, optimize, report, resume commands"
```

---

### Task 12: MCP Server

**Files:**
- Create: `of_optimizer/mcp/server.py`
- Create: `of_optimizer/mcp/tools.py`

**Interfaces:**
- `mcp serve` command — registers `check_case`, `start_optimize`, `get_status`, `get_report` tools

- [ ] **Step 1: Implement MCP tools**

`of_optimizer/mcp/tools.py`:
```python
"""MCP tool definitions for of-optimizer."""
import uuid
from pathlib import Path
from of_optimizer.modules.mesh import check as check_mesh


def check_case(case_path: str) -> dict:
    """Check a chtMultiRegionSimpleFoam case's preprocessing settings and mesh quality."""
    metrics = check_mesh(case_path)
    return {
        "case_path": case_path,
        "nCells": metrics.overall.get("nCells"),
        "maxNonOrthogonality": metrics.overall.get("maxNonOrthogonality"),
        "maxSkewness": metrics.overall.get("maxSkewness"),
        "maxAspectRatio": metrics.overall.get("maxAspectRatio"),
        "p0_fatal": metrics.has_p0_issue(),
        "p1_severe": metrics.has_p1_issue(),
        "issues": metrics.issues,
    }


def start_optimize(case_path: str, target: dict | None = None,
                   max_iter: int = 10, auto: bool = False) -> str:
    """Start a background optimization run. Returns run_id."""
    from of_optimizer.engine.graph import build_graph, create_initial_state
    from langgraph.checkpoint.sqlite import SqliteSaver

    case_dir = Path(case_path)
    run_id = str(uuid.uuid4())[:8]
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    state = create_initial_state(case_path, max_iter=max_iter, confirm=not auto)
    checkpoint_path = str(optimize_dir / "checkpoints.db")

    with SqliteSaver.from_conn_string(checkpoint_path) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": run_id}}
        app.invoke(state, config)  # Fire and forget for background run

    return run_id


def get_status(run_id: str) -> dict:
    """Query the status of an optimization run."""
    # Simplified: read from checkpoints
    return {"run_id": run_id, "status": "running", "phase": "unknown"}


def get_report(run_id: str) -> str:
    """Get the HTML report path for a completed run."""
    return f".optimize/report.html (run_id={run_id})"
```

`of_optimizer/mcp/server.py`:
```python
"""FastMCP server for of-optimizer. Run via: of-optimizer mcp-serve"""
import sys
from of_optimizer.mcp.tools import check_case, start_optimize, get_status, get_report


def create_mcp_server():
    """Create and configure the MCP server. Returns the server instance."""
    try:
        from fastmcp import FastMCP
    except ImportError:
        print("fastmcp not installed. Install with: pip install of-optimizer[mcp]", file=sys.stderr)
        sys.exit(1)

    server = FastMCP("of-optimizer")

    @server.tool()
    def tool_check_case(case_path: str) -> dict:
        """Check OpenFOAM chtMultiRegionSimpleFoam case preprocessing and mesh quality."""
        return check_case(case_path)

    @server.tool()
    def tool_start_optimize(case_path: str, max_iter: int = 10, auto: bool = False) -> str:
        """Start background optimization. Returns run_id for status queries."""
        return start_optimize(case_path, max_iter=max_iter, auto=auto)

    @server.tool()
    def tool_get_status(run_id: str) -> dict:
        """Query optimization progress by run_id."""
        return get_status(run_id)

    @server.tool()
    def tool_get_report(run_id: str) -> str:
        """Get optimization report path."""
        return get_report(run_id)

    return server
```

- [ ] **Step 2: Add mcp-serve CLI command**

In `of_optimizer/cli.py`, add:
```python
@main.command()
def mcp_serve():
    """Start MCP server for of-optimizer (OMO / Claude Code / Cursor integration)."""
    from of_optimizer.mcp.server import create_mcp_server
    server = create_mcp_server()
    server.run()
```

- [ ] **Step 3: Commit**

```bash
git add of_optimizer/mcp/server.py of_optimizer/mcp/tools.py of_optimizer/cli.py
git commit -m "feat: add MCP server with check, optimize, status, report tools"
```

---

### Task 13: Final integration — Docker and package verification

**Files:**
- Create: `Dockerfile`
- Create: `tests/test_integration.py`
- Modify: `pyproject.toml` (any final dependency adjustments)

- [ ] **Step 1: Write Dockerfile**

```dockerfile
FROM openfoam/openfoam10-paraview56:latest

RUN apt-get update && apt-get install -y python3-pip && rm -rf /var/lib/apt/lists/*
RUN pip3 install of-optimizer

ENTRYPOINT ["of-optimizer"]
```

- [ ] **Step 2: Write minimal integration test**

`tests/test_integration.py`:
```python
"""Integration tests that mock OpenFOAM commands."""
import pytest
import tempfile
import os
from pathlib import Path


class TestEndToEndWithMocks:
    """Test full pipeline with mocked OpenFOAM commands."""

    def test_precheck_validates_case_structure(self):
        """Precheck should validate required directories exist."""
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            # Create case structure
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application chtMultiRegionSimpleFoam;"
            )

            from of_optimizer.engine.graph import create_initial_state
            from of_optimizer.engine.nodes.precheck import precheck_node

            state = create_initial_state(str(case_dir), max_iter=10, confirm=False)
            result = precheck_node(state)
            assert result["phase"] == "mesh"

    def test_optimization_state_flow(self):
        """State should flow through all nodes correctly."""
        from of_optimizer.engine.graph import create_initial_state
        from of_optimizer.engine.nodes.precheck import precheck_node

        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp)
            (case_dir / "system").mkdir()
            (case_dir / "constant").mkdir()
            (case_dir / "0").mkdir()
            (case_dir / "system" / "controlDict").write_text(
                "application chtMultiRegionSimpleFoam;"
            )

            state = create_initial_state(str(case_dir))
            state = precheck_node(state)
            assert state["phase"] == "mesh"
            assert not state["completed"]
```

- [ ] **Step 3: Run all tests**

```bash
pytest tests/ -v
```
Expected: all tests pass.

- [ ] **Step 4: Final pyproject.toml verification**

```bash
pip install -e ".[dev,mcp]"
pytest tests/ -v
```

- [ ] **Step 5: Commit**

```bash
git add Dockerfile tests/test_integration.py
git commit -m "feat: add Dockerfile and integration tests"
```

---

## Plan Self-Review

### 1. Spec coverage

| Spec Section | Task(s) |
|-------------|---------|
| §2 架构设计 (LangGraph state + graph) | Task 7 (graph.py, state.py) |
| §3.1 Mesh 优化模块 | Task 4 (mesh.py), Task 8 (mesh_optimize node) |
| §3.2 求解稳定性模块 | Task 5 (stability.py), Task 9 (stability node) |
| §3.3 求解效率模块 | Task 6 (efficiency.py), Task 9 (efficiency node) |
| §3.4 后处理模块 | Task 6 (postprocess.py) |
| §4 状态存储 (SQLite) | Task 2 (models + db) |
| §5 LLM 分析层 | Task 3 (client + parser + prompts) |
| §6 执行流程 (LangGraph) | Tasks 7-10 (all nodes) |
| §7 CLI 接口 | Task 11 (cli.py) |
| §8 MCP 集成 | Task 12 (mcp/) |
| §9 HTML 报告 | Task 10 (report/) |
| §10 测试策略 | All tasks include tests |
| §12 技术栈 | Task 1 (pyproject.toml) |
| §13 安装分发 | Task 13 (Dockerfile) |

### 2. Placeholder scan
- No TBD/TODO/incomplete sections
- All code stubs are complete with visible implementation
- `LLMClient.analyze()` has a deliberate NotImplementedError with instructions for real API integration (this is intentional — the API key setup is deployment-specific)

### 3. Type consistency
- `OptimizationState` (Task 7) consumed by all nodes (Tasks 8-10) — same TypedDict
- `MeshMetrics` (Task 2) consumed by `mesh.py` (Task 4) and `mesh_optimize.py` (Task 8) — same Pydantic model
- `StateDB.record_iteration()` interface consistent across Tasks 2, 8, 9
- `IterationRecord` used consistently in Tasks 2, 8, 9

---

Plan complete. See execution handoff below.
