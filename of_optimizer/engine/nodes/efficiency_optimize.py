import subprocess
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.efficiency import measure_per_iter_time, write_decompose_par_dict, suggest_decompose_par
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB


def efficiency_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 3: Iterative solver efficiency optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    result = subprocess.run(
        ["chtMultiRegionSimpleFoam", "-case", case_path],
        capture_output=True, text=True, timeout=300
    )
    baseline_time = measure_per_iter_time(result.stdout)

    while state["seq"] < state["max_iter"]:
        n_procs = state["metrics"].get("nProcs", 2)
        suggestion = suggest_decompose_par(case_path, n_procs)
        write_decompose_par_dict(case_path, suggestion["method"], n_procs)

        result = subprocess.run(
            ["chtMultiRegionSimpleFoam", "-case", case_path],
            capture_output=True, text=True, timeout=300
        )
        current_time = measure_per_iter_time(result.stdout)

        rec = IterationRecord(
            id=f"eff-iter-{state['seq']}",
            run_id="run-001",
            seq=state["seq"],
            phase="efficiency",
            metrics_json=f'{{"per_iter_time": {current_time}, "baseline_time": {baseline_time}, "nProcs": {n_procs}}}',
            success=True
        )
        db.record_iteration(rec)
        db.record_metric_snapshot(rec.id, "timing", None, "per_iter_time", current_time)

        improvement = (baseline_time - current_time) / max(baseline_time, 0.001)
        if improvement < 0.05 or n_procs >= 16:
            break

        state["metrics"]["nProcs"] = n_procs + 2
        state["seq"] += 1

    state["phase"] = "verification"
    state["seq"] = 0
    return state
