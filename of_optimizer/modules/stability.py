import re
from pathlib import Path


AUTO_LIMITS = {
    "p_relax": (0.01, 0.5),
    "U_relax": (0.1, 0.9),
    "h_relax": (0.1, 1.0),
    "nCorrectors": (0, 3),
    "nNonOrthogonalCorrectors": (0, 3),
}


def parse_solver_log(text: str) -> dict:
    residuals = {}
    continuity_errors = []

    for line in text.split("\n"):
        m = re.search(r"Solving for (\S+),.*Final residual = ([\d.e+\-]+)", line)
        if m:
            var = m.group(1)
            val = float(m.group(2))
            residuals.setdefault(var, []).append(val)

        m = re.search(r"Continuity error.*global = ([\d.e+\-]+)", line)
        if m:
            continuity_errors.append(float(m.group(1)))

    return {"residuals": residuals, "continuity_errors": continuity_errors}


def diagnose(log_text: str, current_fv: dict) -> list[dict] | None:
    actions: list[dict] = []

    # Check for continuity error oscillation/growth
    ce = re.findall(r"Continuity error.*global = ([\d.e+\-]+)", log_text)
    if ce:
        ce_vals = [float(v) for v in ce]
        ce_last = ce_vals[-3:] if len(ce_vals) >= 3 else ce_vals
        growing = len(ce_last) >= 2 and all(
            abs(ce_last[i]) > abs(ce_last[i - 1]) * 5 for i in range(1, len(ce_last))
        )
        has_large = any(abs(v) > 1e-3 for v in ce_last)
        if growing or has_large:
            old_p = float(current_fv.get("relaxationFactors", {}).get("p", 0.3))
            new_p = max(old_p * 0.8, AUTO_LIMITS["p_relax"][0])
            actions.append({
                "file": "system/fvSolution",
                "parameter": "p_relax",
                "old": old_p,
                "new": round(new_p, 3),
                "reason": "Continuity error oscillation detected, reducing pressure relaxation"
            })

    # Check for bounding h
    if "bounding h" in log_text:
        old_h = float(current_fv.get("relaxationFactors", {}).get("h", 0.5))
        new_h = max(old_h * 0.8, AUTO_LIMITS["h_relax"][0])
        actions.append({
            "file": "system/fvSolution",
            "parameter": "h_relax",
            "old": old_h,
            "new": round(new_h, 3),
            "reason": "Temperature bounding detected, reducing h relaxation"
        })

    # Check for max iterations exceeded
    if re.search(r"No Iterations\s+100", log_text):
        old_n = int(current_fv.get("SIMPLE", {}).get("nCorrectors", 2))
        new_n = min(old_n + 1, AUTO_LIMITS["nCorrectors"][1])
        actions.append({
            "file": "system/fvSolution",
            "parameter": "nCorrectors",
            "old": old_n,
            "new": new_n,
            "reason": "Max iterations exceeded in linear solver, increasing nCorrectors"
        })

    # Check for residual not dropping (first iteration)
    if re.search(r"Final residual = (0\.\d+), No Iterations 0", log_text):
        m = re.search(r"Final residual = (0\.\d+)", log_text)
        if m and float(m.group(1)) > 0.9:
            old_nno = int(current_fv.get("SIMPLE", {}).get("nNonOrthogonalCorrectors", 0))
            new_nno = min(old_nno + 1, AUTO_LIMITS["nNonOrthogonalCorrectors"][1])
            actions.append({
                "file": "system/fvSolution",
                "parameter": "nNonOrthogonalCorrectors",
                "old": old_nno,
                "new": new_nno,
                "reason": "Residual not dropping in first iteration, increasing nNonOrthogonalCorrectors"
            })

    return actions if actions else None


def apply_tuning(case_path: str, actions: list[dict]) -> dict:
    results = []
    case_dir = Path(case_path)

    for action in actions:
        file_path = case_dir / action["file"]
        if not file_path.exists():
            results.append({**action, "status": "file_not_found"})
            continue

        content = file_path.read_text()
        param = action["parameter"]
        old_val = str(action["old"])
        new_val = str(action["new"])

        if old_val in content:
            content = content.replace(old_val, new_val, 1)
            file_path.write_text(content)
            results.append({**action, "status": "applied"})
        else:
            results.append({**action, "status": "old_value_not_found"})

    return {"results": results}
