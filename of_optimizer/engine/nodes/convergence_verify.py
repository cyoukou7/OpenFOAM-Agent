from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB
from of_optimizer.utils.openfoam import run_script


def convergence_verify_node(state: OptimizationState) -> OptimizationState:
    """Phase 4: Full convergence verification run."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    result = run_script(case_path, "Allrun.solver", timeout=7200)
    success = (result.returncode == 0)

    rec = IterationRecord(
        id=f"verify-{state['seq']}",
        run_id="run-001",
        seq=state["seq"],
        phase="verification",
        success=success,
    )
    db.record_iteration(rec)

    state["phase"] = "report"
    return state
