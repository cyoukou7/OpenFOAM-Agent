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
        capture_output=True, text=True, timeout=3600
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
