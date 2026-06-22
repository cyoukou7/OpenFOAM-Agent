import json
import re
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
                db.record_config_snapshot(
                    rec.id, a["file"],
                    str(a.get("old", "")),
                    str(a.get("new", ""))
                )
        else:
            break

        state["seq"] += 1

    state["phase"] = "efficiency"
    state["seq"] = 0
    return state


def _read_fv_solution(case_path: str) -> dict:
    """Read current fvSolution settings from the case."""
    fv_path = Path(case_path) / "system" / "fvSolution"
    if not fv_path.exists():
        return {}

    content = fv_path.read_text()

    relax_factors = {}
    relax_match = re.search(
        r"relaxationFactors\s*\{([^}]+)\}", content, re.DOTALL
    )
    if relax_match:
        for line in relax_match.group(1).split("\n"):
            m = re.search(r"(\S+)\s+([\d.]+)", line)
            if m:
                relax_factors[m.group(1)] = float(m.group(2))

    simple = {}
    simple_match = re.search(r"SIMPLE\s*\{([^}]+)\}", content, re.DOTALL)
    if simple_match:
        for line in simple_match.group(1).split("\n"):
            m = re.search(r"(\S+)\s+(\d+)", line)
            if m:
                simple[m.group(1)] = int(m.group(2))

    return {"relaxationFactors": relax_factors, "SIMPLE": simple}
