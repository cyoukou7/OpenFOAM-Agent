import json
from pathlib import Path
from of_optimizer.engine.state import OptimizationState
from of_optimizer.modules.stability import diagnose, apply_tuning, read_all_fv_config
from of_optimizer.state.models import IterationRecord
from of_optimizer.state.db import StateDB
from of_optimizer.utils.openfoam import run_script


def stability_optimize_node(state: OptimizationState) -> OptimizationState:
    """Phase 2: Iterative solver stability optimization (multi-region aware)."""
    case_path = state["case_path"]
    db_path = Path(case_path) / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    # Run solver via Allrun.solver
    result = run_script(case_path, "Allrun.solver", timeout=3600)

    # Read solver log produced by Allrun.solver
    log_path = Path(case_path) / f"log.{state['solver']}"
    log_text = log_path.read_text() if log_path.exists() else ""

    # ── Read per-region fvSolution + fvSchemes ──
    regions_cfg = read_all_fv_config(case_path)
    actions = diagnose(log_text, regions_cfg)

    rec = IterationRecord(
        id=f"stab-iter-{state['seq']}",
        run_id="run-001",
        seq=state["seq"],
        phase="stability",
        actions_json=json.dumps(actions) if actions else "[]",
        success=(result.returncode == 0),
    )
    db.record_iteration(rec)

    if actions:
        apply_result = apply_tuning(case_path, actions)
        for a in apply_result.get("results", []):
            db.record_config_snapshot(
                rec.id,
                a.get("file", "unknown"),
                str(a.get("old", "")),
                str(a.get("new", "")),
            )
        applied = sum(1 for r in apply_result.get("results", [])
                      if r.get("status", "").startswith("applied"))
        db.record_metric_snapshot(rec.id, "stability", None,
                                  "actions_applied", float(applied))

    state["seq"] = 0
    state["phase"] = "efficiency"
    state["analysis_results"]["stability_actions"] = actions
    return state
