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

    result = subprocess.run(
        ["chtMultiRegionSimpleFoam", "-case", case_path],
        capture_output=True, text=True, timeout=300
    )
    current_time = measure_per_iter_time(result.stdout)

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
