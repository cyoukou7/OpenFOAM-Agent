from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.efficiency import measure_per_iter_time
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB
from of_optimizer.utils.openfoam import run_script


def efficiency_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 3: Solver efficiency optimization."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    run_script(case_path, "Allrun.solver", timeout=3600)

    # Read solver log produced by Allrun.solver
    log_path = Path(case_path) / "log.chtMultiRegionSimpleFoam"
    log_text = log_path.read_text() if log_path.exists() else ""
    baseline_time = measure_per_iter_time(log_text) if log_text else 0.0

    rec = IterationRecord(
        id="eff-iter-0",
        run_id="run-001",
        seq=0,
        phase="efficiency",
        metrics_json=f'{{"per_iter_time": {baseline_time}}}',
        success=bool(log_text),
    )
    db.record_iteration(rec)
    db.record_metric_snapshot(rec.id, "timing", None, "per_iter_time", baseline_time)

    state["phase"] = "verification"
    state["seq"] = 0
    state["metrics"]["per_iter_time"] = baseline_time
    return state
