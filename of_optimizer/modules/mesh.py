import re
from pathlib import Path
from of_optimizer.state.models import MeshMetrics
from of_optimizer.utils.openfoam import run_openfoam


def _is_decomposed(case_path: str) -> bool:
    """Check if the case was decomposed (has processor directories)."""
    case_dir = Path(case_path)
    return any(case_dir.glob("processor*")) or any(case_dir.glob("processor_*"))


def _reconstruct_mesh(case_path: str) -> None:
    """Reconstruct mesh from decomposed case using reconstructParMesh."""
    run_openfoam("reconstructParMesh", args=["-case", case_path, "-allRegions", "-newTimes"], timeout=300)
    run_openfoam("reconstructPar", args=["-case", case_path, "-allRegions", "-newTimes", "-fields", "(none)"], timeout=120)


def parse_checkmesh_output(text: str) -> MeshMetrics:
    issues: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("*") or "failed" in stripped.lower():
            issues.append(stripped)
        elif stripped.startswith("<<") and "Writing" in stripped:
            issues.append(stripped)
        elif "Number of regions:" in stripped:
            issues.append(stripped)

    def _find(pattern: str, default: float = 0.0) -> float:
        m = re.search(pattern, text)
        return float(m.group(1)) if m else default

    n_cells = int(re.search(r"cells:\s+(\d+)", text).group(1)) if re.search(r"cells:\s+(\d+)", text) else 0
    n_faces = int(re.search(r"faces:\s+(\d+)", text).group(1)) if re.search(r"faces:\s+(\d+)", text) else 0
    n_internal = int(re.search(r"internal faces:\s+(\d+)", text).group(1)) if re.search(r"internal faces:\s+(\d+)", text) else 0
    n_patches = int(re.search(r"boundary patches:\s+(\d+)", text).group(1)) if re.search(r"boundary patches:\s+(\d+)", text) else 0

    return MeshMetrics(
        overall={
            "nCells": n_cells,
            "nFaces": n_faces,
            "nInternalFaces": n_internal,
            "maxNonOrthogonality": _find(r"non-orthogonality Max:\s+([\d.]+)"),
            "maxSkewness": _find(r"Max skewness =\s+([\d.]+)"),
            "maxAspectRatio": _find(r"Max aspect ratio =\s+([\d.]+)"),
        },
        regions={},
        boundaries={"nPatches": n_patches},
        issues=issues,
    )


def check(case_path: str) -> MeshMetrics:
    if _is_decomposed(case_path):
        # Check if base mesh exists; if not, reconstruct first
        case_dir = Path(case_path)
        region_dirs = list((case_dir / "constant").glob("*/polyMesh"))
        if not region_dirs:
            print("Case is decomposed — reconstructing mesh first...")
            _reconstruct_mesh(case_path)

    result = run_openfoam(
        "checkMesh",
        args=["-allRegions", "-case", case_path],
        timeout=120,
    )
    return parse_checkmesh_output(result.stdout)


def auto_fix(case_path: str, metrics: MeshMetrics) -> dict:
    """Auto-fix snappyHexMeshDict — backs up original before modifying."""
    import shutil
    from datetime import datetime

    changes: list[dict] = []
    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    if not snappy_path.exists():
        return {"changes": changes, "skipped": "no snappyHexMeshDict found"}

    # Backup original before modifying
    backup_root = Path(case_path) / ".optimize" / "backups"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = backup_root / ts / "system" / "snappyHexMeshDict"
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    if not backup_path.exists():
        shutil.copy2(str(snappy_path), str(backup_path))

    content = snappy_path.read_text()

    # P0: skewness > 4 — increase smoothing, decrease nCellsBetweenLevels
    if metrics.has_p0_issue():
        old_nsp = re.search(r"nSmoothPatch\s+(\d+)", content)
        if old_nsp:
            new_nsp = min(int(old_nsp.group(1)) + 3, 12)
            content = re.sub(r"(nSmoothPatch\s+)(\d+)", rf"\g<1>{new_nsp}", content)
            changes.append({"parameter": "nSmoothPatch", "old": old_nsp.group(1),
                            "new": new_nsp, "action": "increment"})

        old_nsi = re.search(r"nSmoothInternal\s+(\d+)", content)
        if old_nsi:
            new_nsi = min(int(old_nsi.group(1)) + 3, 10)
            content = re.sub(r"(nSmoothInternal\s+)(\d+)", rf"\g<1>{new_nsi}", content)
            changes.append({"parameter": "nSmoothInternal", "old": old_nsi.group(1),
                            "new": new_nsi, "action": "increment"})

        old_nc = re.search(r"nCellsBetweenLevels\s+(\d+)", content)
        if old_nc and int(old_nc.group(1)) >= 4:
            new_nc = max(int(old_nc.group(1)) - 2, 2)
            content = re.sub(r"(nCellsBetweenLevels\s+)(\d+)", rf"\g<1>{new_nc}", content)
            changes.append({"parameter": "nCellsBetweenLevels", "old": old_nc.group(1),
                            "new": new_nc, "action": "decrement"})

    if metrics.has_p2_issue():
        content = re.sub(
            r"(nSmoothScale\s+)(\d+)",
            lambda m: f"{m.group(1)}{min(int(m.group(2)) + 2, 10)}",
            content,
        )
        changes.append({"parameter": "nSmoothScale", "action": "increment"})

    if metrics.overall.get("maxAspectRatio", 0) > 100:
        content = re.sub(
            r"(level\s+)\((\d+)\s+(\d+)\)",
            lambda m: f"{m.group(1)}({int(m.group(2)) + 1} {int(m.group(3)) + 1})",
            content,
        )
        changes.append({"parameter": "refinementSurfaces.level", "action": "increment"})

    if changes:
        snappy_path.write_text(content)

    return {"changes": changes}


def apply_suggestion(case_path: str, changes: list[dict]) -> dict:
    results: list[dict] = []
    case_dir = Path(case_path)
    for change in changes:
        file_path = case_dir / change["file"]
        if not file_path.exists():
            results.append({**change, "status": "file_not_found"})
            continue
        content = file_path.read_text()
        old_str = str(change.get("old", ""))
        new_str = str(change.get("new", ""))
        if old_str in content:
            content = content.replace(old_str, new_str, 1)
            file_path.write_text(content)
            results.append({**change, "status": "applied"})
        else:
            results.append({**change, "status": "old_value_not_found"})
    return {"results": results}
