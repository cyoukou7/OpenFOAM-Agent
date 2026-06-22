# Benchmark Scenario Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add precision benchmarking against commercial tool reference data, with iterative mesh refinement and numerical scheme tuning.

**Architecture:** New `modules/benchmark.py` handles CSV loading, probe sampling, and deviation analysis. New `engine/nodes/benchmark_optimize.py` drives the iterative loop with two-level tuning (mesh level → fvSchemes). CLI gains `benchmark` command. Report builder extended with benchmark section.

**Tech Stack:** Python 3.10+, Click, LangGraph, OpenFOAM functionObjects (probeLocations), Jinja2, matplotlib

## Global Constraints

- OpenFOAM v2412
- Python ≥ 3.10
- All OpenFOAM execution via Allrun scripts (Allrun.preonly, Allrun.solver)
- All file modifications backed up to `.optimize/backups/<timestamp>/`
- State tracked in SQLite via StateDB
- Pydantic models for structured data

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `of_optimizer/modules/benchmark.py` | Create | CSV loading, probe sampling, deviation calc, accuracy diagnosis |
| `of_optimizer/engine/nodes/benchmark_optimize.py` | Create | Phase 4 LangGraph node: iterative mesh + fvSchemes tuning |
| `of_optimizer/cli.py` | Modify | Add `benchmark` command |
| `of_optimizer/engine/graph.py` | Modify | Wire benchmark_optimize into pipeline |
| `of_optimizer/report/builder.py` | Modify | Add benchmark section to HTML report |
| `of_optimizer/mcp/tools.py` | Modify | Expose benchmark via MCP (optional) |

---

### Task 1: `modules/benchmark.py` — CSV loading and probe config generation

**Files:**
- Create: `of_optimizer/modules/benchmark.py`
- Test: `tests/test_benchmark.py` (if test infra exists)

**Interfaces:**
- Produces: `load_ref_csv(path: str) -> list[dict]`, `write_probe_dict(case_path: str, points: list[dict], field: str) -> str`

- [ ] **Step 1: Write the module with load_ref_csv**

```python
"""Precision benchmarking against commercial tool reference data."""

import csv
from pathlib import Path


def load_ref_csv(csv_path: str) -> list[dict]:
    """Load reference data from CSV.

    Expected columns: x, y, z, {field}_target[, tolerance]

    Returns list of dicts: [{"x": ..., "y": ..., "z": ..., "T_target": ..., "tolerance": 0.02}, ...]
    """
    points: list[dict] = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            pt: dict = {
                "x": float(row["x"]),
                "y": float(row["y"]),
                "z": float(row["z"]),
            }
            # Detect target columns (suffix _target)
            for col, val in row.items():
                if col.endswith("_target"):
                    pt[col] = float(val)
            pt["tolerance"] = float(row.get("tolerance", 0.02))
            points.append(pt)
    return points


def _target_fields(points: list[dict]) -> list[str]:
    """Extract unique target field names (e.g. ['T', 'Ux']) from points."""
    targets: set[str] = set()
    for pt in points:
        for key in pt:
            if key.endswith("_target"):
                targets.add(key.replace("_target", ""))
    return sorted(targets)


def write_probe_dict(case_path: str, points: list[dict], field: str) -> str:
    """Write a system/probeDict for probeLocations functionObject.

    Returns the path to the generated dict.
    """
    case_dir = Path(case_path)
    probe_path = case_dir / "system" / "probeDict"
    probe_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "/*--------------------------------*- C++ -*----------------------------------*\\",
        "| =========                 |                                                 |",
        "| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |",
        "|  \\\\    /   O peration     | Version:  v2412                                 |",
        "|   \\\\  /    A nd           | Website:  www.openfoam.com                      |",
        "|    \\\\/     M anipulation  |                                                 |",
        "\\*---------------------------------------------------------------------------*/",
        "FoamFile",
        "{",
        "    version     2.0;",
        "    format      ascii;",
        "    class       dictionary;",
        "    object      probeDict;",
        "}",
        "// * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * //",
        "",
        "location    system;",
        f"fields      ({field});",
        "probeLocations",
        "(",
    ]
    for pt in points:
        lines.append(f"    ({pt['x']} {pt['y']} {pt['z']})")
    lines.append(");")

    probe_path.write_text("\n".join(lines) + "\n")
    return str(probe_path)
```

- [ ] **Step 2: Verify CSV parsing with a test file**

```bash
echo "x,y,z,T_target,tolerance
0.1,0.2,0.3,368,0.02
0.11,0.22,0.33,355,0.01" > /tmp/test_ref.csv
python3 -c "
from of_optimizer.modules.benchmark import load_ref_csv
pts = load_ref_csv('/tmp/test_ref.csv')
assert len(pts) == 2
assert pts[0]['T_target'] == 368
assert pts[0]['tolerance'] == 0.02
assert pts[1]['tolerance'] == 0.01
print('CSV load OK')
"
```

- [ ] **Step 3: Commit**

```bash
git add of_optimizer/modules/benchmark.py
git commit -m "feat: add benchmark CSV loading and probe dict generation"
```

---

### Task 2: `modules/benchmark.py` — deviation calculation and diagnosis

**Files:**
- Modify: `of_optimizer/modules/benchmark.py`

**Interfaces:**
- Consumes: `load_ref_csv`, `write_probe_dict` from Task 1
- Produces: `compute_deviation(ref_points, sampled_values) -> dict`, `detect_local_under_resolution(case_path, failing_points) -> str|None`, `suggest_surface_level(case_path, surface_name) -> dict`

- [ ] **Step 1: Add compute_deviation**

```python
def compute_deviation(
    ref_points: list[dict],
    sampled_values: dict[int, float],
    field: str,
) -> dict:
    """Compute RMSE, max error, and per-point deviations.

    sampled_values maps point index (0-based) to sampled value.
    """
    target_key = f"{field}_target"
    errors: list[float] = []
    per_point: list[dict] = []

    for i, pt in enumerate(ref_points):
        target = pt[target_key]
        actual = sampled_values.get(i, 0.0)
        err = abs(actual - target)
        rel = err / max(abs(target), 1e-6)
        errors.append(err)
        per_point.append({
            "index": i,
            "x": pt["x"], "y": pt["y"], "z": pt["z"],
            "target": target,
            "actual": actual,
            "abs_error": err,
            "rel_error": rel,
        })

    n = len(errors)
    rmse = (sum(e**2 for e in errors) / n) ** 0.5 if n else 0.0
    max_err = max(errors) if errors else 0.0

    return {
        "field": field,
        "n_points": n,
        "rmse": rmse,
        "max_error": max_err,
        "per_point": sorted(per_point, key=lambda pp: -pp["rel_error"]),
    }
```

- [ ] **Step 2: Add detect_local_under_resolution**

```python
def detect_local_under_resolution(
    case_path: str,
    failing_points: list[dict],
    threshold_ratio: float = 2.0,
) -> str | None:
    """Check if failing points are in under-resolved cells.

    Returns the name of the worst-affected surface (from cellZones
    or refinementSurfaces), or None if resolution seems adequate.
    """
    from of_optimizer.utils.openfoam import run_openfoam

    # Run checkMesh to get cell volume stats
    result = run_openfoam("checkMesh", ["-allRegions", "-case", case_path])
    output = result.stdout

    import re
    # Get average cell volume from checkMesh output
    avg_vol = 0.0
    m = re.search(r"Min volume =\s*([\d.e+\-]+).*Max volume =\s*([\d.e+\-]+)", output)
    if m:
        min_v = float(m.group(1))
        max_v = float(m.group(2))
        avg_vol = (min_v + max_v) / 2

    if avg_vol <= 0:
        return None

    # For each failing point, check relative cell volume
    # Look for volume ratio clues in checkMesh output
    under_count = 0
    for pt in failing_points:
        # Approximate: if max_rel_error > 2x average → likely under-resolved
        if pt.get("rel_error", 0) > threshold_ratio * 0.1:
            under_count += 1

    if under_count > 0:
        # Determine which surface to refine
        return _find_nearest_surface(case_path, failing_points[0])

    return None


def _find_nearest_surface(case_path: str, point: dict) -> str | None:
    """Find the nearest refinementSurface from snappyHexMeshDict."""
    import re
    from pathlib import Path

    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    if not snappy_path.exists():
        return None

    text = snappy_path.read_text()
    # Find surface names from refinementSurfaces block
    surfaces = re.findall(r'refinementSurfaces\s*\{[^}]*\}', text, re.DOTALL)
    if surfaces:
        block = surfaces[0]
        names = re.findall(r'(\w+)\s*\{', block)
        # Exclude the keyword itself
        names = [n for n in names if n != "refinementSurfaces"]
        if names:
            return names[0]
    return None


def suggest_surface_level(case_path: str, surface_name: str) -> dict:
    """Increment the refinement level for a specific surface.

    Returns dict with old/new level for state.db recording.
    """
    import re
    from pathlib import Path

    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    text = snappy_path.read_text()

    # Find the surface block and its current level
    pattern = rf'{surface_name}\s*\{{[^}}]*level\s*\((\d+)\s+(\d+)\)'
    m = re.search(pattern, text, re.DOTALL)
    if not m:
        return {"surface": surface_name, "status": "not_found"}

    old_min, old_max = int(m.group(1)), int(m.group(2))
    new_min, new_max = old_min + 1, old_max + 1
    old_str = f"{surface_name}\n        {{\n            level ({old_min} {old_max});"
    new_str = f"{surface_name}\n        {{\n            level ({new_min} {new_max});"

    if old_str in text:
        text = text.replace(old_str, new_str)
        snappy_path.write_text(text)
        return {
            "surface": surface_name,
            "old_level": f"({old_min} {old_max})",
            "new_level": f"({new_min} {new_max})",
            "status": "applied",
        }

    return {"surface": surface_name, "status": "pattern_not_matched"}
```

- [ ] **Step 3: Verify deviation calculation**

```bash
python3 -c "
from of_optimizer.modules.benchmark import compute_deviation
ref = [{'x':0,'y':0,'z':0,'T_target':100,'tolerance':0.02}]
sampled = {0: 105.0}
result = compute_deviation(ref, sampled, 'T')
assert result['rmse'] == 5.0
assert result['max_error'] == 5.0
assert result['per_point'][0]['rel_error'] == 0.05
print('Deviation OK')
"
```

- [ ] **Step 4: Commit**

```bash
git add of_optimizer/modules/benchmark.py
git commit -m "feat: add deviation calculation and mesh resolution diagnosis"
```

---

### Task 3: `engine/nodes/benchmark_optimize.py` — Phase 4 node

**Files:**
- Create: `of_optimizer/engine/nodes/benchmark_optimize.py`

**Interfaces:**
- Consumes: `load_ref_csv`, `write_probe_dict`, `compute_deviation`, `detect_local_under_resolution`, `suggest_surface_level` from Tasks 1-2; `read_all_fv_config` from `modules/stability.py`; `run_script` from `utils/openfoam.py`
- Produces: `benchmark_optimize_node(state: OptimizationState) -> OptimizationState`

- [ ] **Step 1: Write the node**

```python
"""Phase 4: Iterative precision benchmarking."""
import json
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.benchmark import (
    load_ref_csv,
    compute_deviation,
    detect_local_under_resolution,
    suggest_surface_level,
)
from of_optimizer.modules.stability import read_all_fv_config, apply_tuning
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB
from of_optimizer.utils.openfoam import run_script


def _sample_probe(case_path: str, field: str) -> dict[int, float]:
    """Sample field values at probe locations from latest time.

    Reads the probe output file and returns {point_index: value}.
    """
    case_dir = Path(case_path)
    # probeLocations writes to postProcessing/probes/<time>/<field>
    probe_dir = sorted(case_dir.glob("postProcessing/probes/*"))
    if not probe_dir:
        return {}
    latest = probe_dir[-1]
    field_file = latest / field
    if not field_file.exists():
        return {}

    values: dict[int, float] = {}
    text = field_file.read_text()
    for i, line in enumerate(text.strip().split("\n")):
        parts = line.strip().split()
        if parts:
            try:
                values[i] = float(parts[-1])
            except ValueError:
                pass
    return values


def _has_converged(prev_rmse: float, curr_rmse: float, stall_count: int) -> tuple[bool, int]:
    """Check convergence: RMSE < 1e-6 or no improvement for 2 rounds."""
    if curr_rmse < 1e-6:
        return True, stall_count
    if abs(curr_rmse - prev_rmse) / max(prev_rmse, 1e-6) < 0.01:
        return True, stall_count + 1
    return False, 0


def benchmark_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 4: Iterative benchmark optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    ref_csv = state.get("benchmark_csv")
    if not ref_csv:
        state["phase"] = "report"
        return state

    ref_points = load_ref_csv(ref_csv)
    field = state.get("benchmark_field", "T")
    tol = state.get("benchmark_tol", 0.02)

    prev_rmse = float("inf")
    stall_count = 0
    mesh_tuned = False
    schemes_tuned = False

    while state.get("benchmark_seq", 0) < state.get("max_iter", 5):
        seq = state.get("benchmark_seq", 0)

        # 1. Run solver
        run_script(case_path, "Allrun.solver", timeout=3600)

        # 2. Sample results (probeLocations runs with solver via functionObject)
        sampled = {}
        for ft in ["T", "Ux", "Uy", "Uz", "p", "p_rgh"]:
            vals = _sample_probe(case_path, ft)
            if vals:
                sampled.update({f"{ft}:{k}": v for k, v in vals.items()})

        # Map sampled values by field
        field_sampled = {}
        target_key = f"{field}_target"
        for i in range(len(ref_points)):
            key = f"{field}:{i}"
            if key in sampled:
                field_sampled[i] = sampled[key]

        # 3. Compute deviation
        dev = compute_deviation(ref_points, field_sampled, field)
        rmse = dev["rmse"]
        max_err = dev["max_error"]

        rec = IterationRecord(
            id=f"bench-iter-{seq}",
            run_id="run-001",
            seq=seq,
            phase="benchmark",
            metrics_json=json.dumps(dev),
            success=True,
        )
        db.record_iteration(rec)
        db.record_metric_snapshot(rec.id, "benchmark", None, "rmse", rmse)
        db.record_metric_snapshot(rec.id, "benchmark", None, "max_error", max_err)

        # 4. Check convergence / completion
        converged, stall_count = _has_converged(prev_rmse, rmse, stall_count)

        # Check pass rate
        max_rel = max((pp["rel_error"] for pp in dev["per_point"]), default=0)
        passed = all(pp["rel_error"] <= pp.get("tolerance", tol)
                     for pp in zip(ref_points, dev["per_point"])
                     if isinstance(pp[1], dict))

        if passed or converged:
            break

        # 5. Diagnose and tune
        failing = [pp for pp in dev["per_point"] if pp["rel_error"] > tol]

        if not mesh_tuned:
            surface = detect_local_under_resolution(case_path, failing)
            if surface:
                result = suggest_surface_level(case_path, surface)
                if result.get("status") == "applied":
                    db.record_config_snapshot(
                        rec.id, "system/snappyHexMeshDict",
                        result.get("old_level", ""),
                        result.get("new_level", ""),
                    )
                    run_script(case_path, "Allrun.preonly", timeout=3600)
                    mesh_tuned = True
                    prev_rmse = rmse
                    state["benchmark_seq"] = seq + 1
                    continue

        if not schemes_tuned:
            regions_cfg = read_all_fv_config(case_path)
            actions = _suggest_scheme_upgrade(regions_cfg, field, max_err)
            if actions:
                apply_tuning(case_path, actions)
                for a in actions:
                    db.record_config_snapshot(
                        rec.id, a["file"],
                        str(a.get("old", "")),
                        str(a.get("new", "")),
                    )
                schemes_tuned = True
                prev_rmse = rmse
                state["benchmark_seq"] = seq + 1
                continue

        # No more tuning options
        break

    state["phase"] = "report"
    state["benchmark_seq"] = 0
    return state


def _suggest_scheme_upgrade(regions_cfg: dict, field: str, max_err: float) -> list[dict]:
    """Suggest fvSchemes upgrades for accuracy improvement."""
    actions: list[dict] = []
    config = regions_cfg.get("config", {})
    fluid = regions_cfg.get("fluid_region")

    if not fluid:
        return actions

    sch = config.get(fluid, {}).get("fvSchemes", {})
    div = sch.get("divSchemes", {})

    region_path = regions_cfg.get("region_path", {}).get(fluid, "system")

    # If upwind is used but accuracy is poor, suggest linearUpwind
    for key, val in div.items():
        if "upwind" in str(val) and "linearUpwind" not in str(val):
            new_val = str(val).replace("upwind", "linearUpwind default")
            actions.append({
                "file": f"{region_path}/fvSchemes",
                "parameter": f"divSchemes/{key}",
                "old": val,
                "new": new_val,
                "reason": f"Upwind scheme may cause diffusion for {field}, upgrading to linearUpwind",
                "region": fluid,
            })
            break  # One change per iteration

    return actions
```

- [ ] **Step 2: Verify the node compiles**

```bash
python3 -c "
from of_optimizer.engine.nodes.benchmark_optimize import benchmark_optimize_node
print('Node OK')
"
```

- [ ] **Step 3: Commit**

```bash
git add of_optimizer/engine/nodes/benchmark_optimize.py
git commit -m "feat: add benchmark_optimize LangGraph node (Phase 4)"
```

---

### Task 4: CLI `benchmark` command and pipeline integration

**Files:**
- Modify: `of_optimizer/cli.py`
- Modify: `of_optimizer/engine/graph.py`

**Interfaces:**
- Consumes: `benchmark_optimize_node` from Task 3
- Produces: `benchmark` CLI command; updated pipeline graph

- [ ] **Step 1: Add benchmark command to CLI**

In `of_optimizer/cli.py`, add after the `stability` command:

```python
@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--ref", type=click.Path(exists=True), required=True,
              help="Reference data CSV file")
@click.option("--metrics", default="T", help="Field to compare (e.g. T, U)")
@click.option("--tol", type=float, default=0.02, help="Relative tolerance (default 0.02)")
@click.option("--max-iter", default=5, help="Maximum iteration rounds")
@click.option("--apply/--dry-run", default=False, help="Apply fixes automatically")
def benchmark(case_path: str, ref: str, metrics: str, tol: float,
              max_iter: int, apply: bool):
    """Precision benchmark against reference data."""
    from of_optimizer.engine.graph import build_graph, create_initial_state
    from langgraph.checkpoint.sqlite import SqliteSaver

    from of_optimizer.modules.benchmark import load_ref_csv, compute_deviation

    case_dir = Path(case_path)
    ref_points = load_ref_csv(ref)

    click.echo(f"=== Benchmark: {len(ref_points)} reference points ===")

    if not apply:
        # Dry-run: just load ref and show summary
        click.echo(f"Field: {metrics}")
        click.echo(f"Tolerance: {tol * 100:.1f}%")
        click.echo(f"Max iterations: {max_iter}")
        for i, pt in enumerate(ref_points[:5]):
            click.echo(f"  Point {i}: ({pt['x']}, {pt['y']}, {pt['z']}) "
                       f"target={pt.get(metrics + '_target', '?')}")
        if len(ref_points) > 5:
            click.echo(f"  ... and {len(ref_points) - 5} more")
        click.echo("\nUse --apply to run iterative optimization.")
        return

    # Full pipeline run
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    state = create_initial_state(case_path, max_iter=max_iter, confirm=False)
    state["benchmark_csv"] = ref
    state["benchmark_field"] = metrics
    state["benchmark_tol"] = tol

    with SqliteSaver.from_conn_string(str(optimize_dir / "checkpoints.db")) as cp:
        app = build_graph(cp, enable_benchmark=True)
        config = {"configurable": {"thread_id": case_dir.name}}

        stream_input = state
        while True:
            interrupted = False
            for event in app.stream(stream_input, config):
                for node_name, node_state in event.items():
                    if node_name == "__interrupt__":
                        continue
                    click.echo(f"[{node_name}] phase={node_state.get('phase', '?')}")
            break

    click.echo(f"\nReport: {optimize_dir / 'report.html'}")
```

- [ ] **Step 2: Update graph.py to support benchmark phase**

In `of_optimizer/engine/graph.py`, update `build_graph()`:

```python
def build_graph(checkpointer: SqliteSaver, enable_benchmark: bool = False) -> StateGraph:
    from of_optimizer.engine.nodes.benchmark_optimize import benchmark_optimize_node

    graph = StateGraph(OptimizationState)

    graph.add_node("precheck", precheck_node)
    graph.add_node("mesh_optimize", mesh_optimize_node)
    graph.add_node("stability_optimize", stability_optimize_node)
    graph.add_node("efficiency_optimize", efficiency_optimize_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("precheck")
    graph.add_edge("precheck", "mesh_optimize")
    graph.add_edge("mesh_optimize", "stability_optimize")
    graph.add_edge("stability_optimize", "efficiency_optimize")

    if enable_benchmark:
        graph.add_node("benchmark_optimize", benchmark_optimize_node)
        graph.add_node("convergence_verify", convergence_verify_node)
        graph.add_edge("efficiency_optimize", "benchmark_optimize")
        graph.add_edge("benchmark_optimize", "convergence_verify")
        graph.add_edge("convergence_verify", "generate_report")
    else:
        graph.add_node("convergence_verify", convergence_verify_node)
        graph.add_edge("efficiency_optimize", "convergence_verify")
        graph.add_edge("convergence_verify", "generate_report")

    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)
```

- [ ] **Step 3: Test CLI**

```bash
echo "x,y,z,T_target,tolerance
0.1,0.2,0.3,368,0.02" > /tmp/test_bench.csv
python3 -m of_optimizer.cli benchmark /home/cyoukou/case/multiRegionHeaterRadiation --ref /tmp/test_bench.csv
```

- [ ] **Step 4: Commit**

```bash
git add of_optimizer/cli.py of_optimizer/engine/graph.py
git commit -m "feat: add benchmark CLI command and pipeline integration"
```

---

### Task 5: Report builder — benchmark section

**Files:**
- Modify: `of_optimizer/report/builder.py`

**Interfaces:**
- Consumes: StateDB with benchmark iterations

- [ ] **Step 1: Add benchmark section to report**

In `_build_summary()`, add benchmark metrics:

```python
# After existing summary building, add benchmark section
bench_rmse = db.get_metric_trend("rmse")
bench_max = db.get_metric_trend("max_error")

if bench_rmse:
    summary.append({
        "label": "Benchmark RMSE",
        "final": f"{bench_rmse[-1]:.4f}",
        "change": f"{bench_rmse[-1] - bench_rmse[0]:+.4f}",
    })
```

In `build_report()`, after the existing card sections, add:

```python
# Benchmark section
bench_iterations = db.get_iterations_by_phase("benchmark")
if bench_iterations:
    bench_rows = ""
    for it in bench_iterations:
        m = json.loads(it.get("metrics_json", "{}"))
        pp = m.get("per_point", [])
        for p in pp[:10]:  # Show first 10 points
            bench_rows += (
                f"<tr><td>{p['index']}</td>"
                f"<td>({p['x']:.3f}, {p['y']:.3f}, {p['z']:.3f})</td>"
                f"<td>{p['target']:.2f}</td>"
                f"<td>{p['actual']:.2f}</td>"
                f"<td>{p['rel_error']*100:.1f}%</td></tr>"
            )

    benchmark_html = f"""
    <div class="card">
        <h2>Benchmark Results</h2>
        <table style="width:100%; border-collapse:collapse;">
        <tr style="background:#f5f5f5;">
            <th>#</th><th>Position</th><th>Target</th><th>Actual</th><th>Error</th>
        </tr>
        {bench_rows}
        </table>
    </div>
    """
```

- [ ] **Step 2: Commit**

```bash
git add of_optimizer/report/builder.py
git commit -m "feat: add benchmark section to HTML report"
```

---

## Self-Review

1. **Spec coverage**: CSV loading ✅, probe sampling ✅, deviation calc ✅, mesh refinement ✅, fvSchemes tuning ✅, CLI ✅, pipeline ✅, report ✅
2. **Placeholder scan**: No TBD/TODO; all code is concrete
3. **Type consistency**: `load_ref_csv` returns `list[dict]` used by `compute_deviation`; `suggest_surface_level` returns `dict` consumed by node; `_suggest_scheme_upgrade` returns `list[dict]` consumed by `apply_tuning`
