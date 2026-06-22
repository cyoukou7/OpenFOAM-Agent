import re
import subprocess
from pathlib import Path
from of_optimizer.state.models import MeshMetrics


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
    result = subprocess.run(
        ["checkMesh", "-allRegions", "-case", case_path],
        capture_output=True, text=True, timeout=120,
    )
    return parse_checkmesh_output(result.stdout)


def auto_fix(case_path: str, metrics: MeshMetrics) -> dict:
    changes: list[dict] = []
    snappy_path = Path(case_path) / "system" / "snappyHexMeshDict"
    if not snappy_path.exists():
        return {"changes": changes, "skipped": "no snappyHexMeshDict found"}

    content = snappy_path.read_text()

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
