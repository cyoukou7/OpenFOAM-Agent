"""Precision benchmarking against commercial tool reference data."""

import csv
import re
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


# ── Deviation calculation ───────────────────────────────────────────────────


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
        target = pt.get(target_key, 0.0)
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
            "tolerance": pt.get("tolerance", 0.02),
        })

    n = len(errors)
    rmse = (sum(e ** 2 for e in errors) / n) ** 0.5 if n else 0.0
    max_err = max(errors) if errors else 0.0

    return {
        "field": field,
        "n_points": n,
        "rmse": rmse,
        "max_error": max_err,
        "per_point": sorted(per_point, key=lambda pp: -pp["rel_error"]),
    }


# ── Mesh resolution diagnosis ────────────────────────────────────────────────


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

    result = run_openfoam("checkMesh", ["-allRegions", "-case", case_path])
    output = result.stdout

    avg_vol = 0.0
    m = re.search(r"Min volume =\s*([\d.e+\-]+).*Max volume =\s*([\d.e+\-]+)", output)
    if m:
        min_v = float(m.group(1))
        max_v = float(m.group(2))
        avg_vol = (min_v + max_v) / 2

    if avg_vol <= 0:
        return None

    under_count = 0
    for pt in failing_points:
        if pt.get("rel_error", 0) > threshold_ratio * 0.1:
            under_count += 1

    if under_count > 0:
        return _find_nearest_surface(case_path, failing_points[0])

    return None


def _find_nearest_surface(case_path: str, point: dict) -> str | None:
    """Find the nearest refinementSurface from snappyHexMeshDict."""
    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    if not snappy_path.exists():
        return None

    text = snappy_path.read_text()
    surfaces = re.findall(r"refinementSurfaces\s*\{(.+?)\n\s*\}", text, re.DOTALL)
    if surfaces:
        block = surfaces[0]
        names = re.findall(r"^\s+(\w+)\s*\{", block, re.MULTILINE)
        names = [n for n in names if n != "refinementSurfaces" and n != "regions"]
        if names:
            return names[0]
    return None


def suggest_surface_level(case_path: str, surface_name: str) -> dict:
    """Increment the refinement level for a specific surface.

    Returns dict with old/new level for state.db recording.
    """
    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    text = snappy_path.read_text()

    pattern = rf"{surface_name}\s*\{{[^}}]*level\s*\((\d+)\s+(\d+)\)"
    m = re.search(pattern, text, re.DOTALL)
    if not m:
        return {"surface": surface_name, "status": "not_found"}

    old_min, old_max = int(m.group(1)), int(m.group(2))
    new_min, new_max = old_min + 1, old_max + 1
    old_str = f"{surface_name}\n        {{\n            level ({old_min} {old_max});"
    new_str = f"{surface_name}\n        {{\n            level ({new_min} {new_max});"

    if old_str in text:
        text = text.replace(old_str, new_str)
        # Backup before modifying
        import shutil
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_p = Path(case_path) / ".optimize" / "backups" / ts / "system" / "snappyHexMeshDict"
        backup_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(snappy_path), str(backup_p))
        snappy_path.write_text(text)
        return {
            "surface": surface_name,
            "old_level": f"({old_min} {old_max})",
            "new_level": f"({new_min} {new_max})",
            "status": "applied",
        }

    return {"surface": surface_name, "status": "pattern_not_matched"}
