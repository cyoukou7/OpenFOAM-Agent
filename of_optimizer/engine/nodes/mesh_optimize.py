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
            state["metrics"] = metrics.model_dump()
            state["pending_confirmations"] = [{
                "type": "fatal",
                "message": f"Fatal skewness: {metrics.overall.get('maxSkewness')}. Only {''.join([s for s in metrics.issues if 'skew' in s.lower()])[:80]}",
                "issues": metrics.issues
            }]
            if state["confirm"]:
                # Confirm mode: interrupt and let user decide
                state["phase"] = "mesh"
                interrupt({
                    "type": "fatal",
                    "message": f"Fatal mesh issue: maxSkewness={metrics.overall.get('maxSkewness')}. Manual fix required.",
                })
                return state
            else:
                # Auto mode: log warning, try auto-fix, continue
                fix_result = auto_fix(case_path, metrics)
                for ch in fix_result.get("changes", []):
                    db.record_config_snapshot(rec.id, "system/snappyHexMeshDict", None, str(ch))
                state["analysis_results"]["mesh_p0_skipped"] = True
        elif metrics.has_p1_issue() and state["confirm"]:
            state["metrics"] = metrics.model_dump()
            diff = {k: metrics.overall.get(k) for k in ["maxNonOrthogonality", "maxSkewness", "maxAspectRatio"] if metrics.overall.get(k, 0) > 0}
            state["pending_confirmations"] = [{
                "type": "p1",
                "message": f"Severe non-orthogonality: {metrics.overall.get('maxNonOrthogonality')}. LLM analysis needed.",
                "issues": metrics.issues,
                "diff": diff,
            }]
            state["phase"] = "mesh"
            interrupt({"type": "p1", "message": f"P1 mesh issue: nonOrtho={metrics.overall.get('maxNonOrthogonality')}. Confirm to proceed with auto-fix?", "diff": diff})
            return state

        if metrics.has_p2_issue() or metrics.overall.get("maxAspectRatio", 0) > 100:
            result = auto_fix(case_path, metrics)
            for ch in result.get("changes", []):
                db.record_config_snapshot(
                    rec.id, "system/snappyHexMeshDict", None, str(ch)
                )
        else:
            break

        state["seq"] += 1

    state["phase"] = "stability"
    state["seq"] = 0
    return state
