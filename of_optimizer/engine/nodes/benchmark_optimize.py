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

        run_script(case_path, "Allrun.solver", timeout=3600)

        # Read solver log for diagnostics
        log_path = Path(case_path) / f"log.{state['solver']}"
        log_text = log_path.read_text() if log_path.exists() else ""

        # Sample results
        sampled = {}
        for ft in ["T", "Ux", "Uy", "Uz", "p", "p_rgh"]:
            vals = _sample_probe(case_path, ft)
            if vals:
                sampled.update({f"{ft}:{k}": v for k, v in vals.items()})

        # Map sampled values by field
        field_sampled: dict[int, float] = {}
        for i in range(len(ref_points)):
            key = f"{field}:{i}"
            if key in sampled:
                field_sampled[i] = sampled[key]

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

        converged, stall_count = _has_converged(prev_rmse, rmse, stall_count)

        passed = all(
            pp["rel_error"] <= pp.get("tolerance", tol)
            for pp in dev["per_point"]
        )

        if passed or converged:
            break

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
            break

    return actions
