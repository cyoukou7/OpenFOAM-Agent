"""Multi-region aware solver stability analysis and tuning."""

import re
from pathlib import Path

AUTO_LIMITS = {
    "p_relax": (0.01, 0.5),
    "U_relax": (0.1, 0.9),
    "h_relax": (0.1, 1.0),
    "k_relax": (0.1, 0.9),
    "epsilon_relax": (0.1, 0.9),
    "nCorrectors": (0, 3),
    "nNonOrthogonalCorrectors": (0, 3),
}

# ── fvSolution / fvSchemes readers ──────────────────────────────────────────


def _find_regions(case_path: str) -> list[str]:
    """Read region names from constant/regionProperties."""
    rp = Path(case_path) / "constant" / "regionProperties"
    if not rp.exists():
        # Fallback: scan system/ for subdirectories with fvSolution
        regions = []
        for d in Path(case_path).glob("system/*/fvSolution"):
            regions.append(d.parent.name)
        return sorted(regions)
    text = rp.read_text()
    # Parse: regions ( solid ( v_CPU v_fins ) fluid ( domain0 ) )
    m = re.search(r"regions\s*\((.*?)\)", text, re.DOTALL)
    if not m:
        return []
    regions: list[str] = []
    for part in re.findall(r"(solid|fluid)\s*\((.*?)\)", text, re.DOTALL):
        for name in part[1].strip().split():
            regions.append(name)
    return regions


def _read_foam_dict(text: str, block_name: str) -> dict:
    """Crude parser for a named top-level block inside an OpenFOAM dictionary."""
    pattern = re.escape(block_name) + r"\s*\{"
    start = re.search(pattern, text)
    if not start:
        return {}
    depth, i = 0, start.end()
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            if depth == 0:
                break
            depth -= 1
        i += 1
    block_text = text[start.end():i]
    result: dict = {}
    for line in block_text.split("\n"):
        line = line.strip()
        if not line or line.startswith("//") or line.startswith("/*") or line.startswith("*"):
            continue
        m = re.match(r"(\w+)\s+([\w.]+);", line)
        if m:
            result[m.group(1)] = m.group(2)
        # Handle nested blocks (e.g., fields { p_rgh 0.7; }, equations { U 0.4; })
        nm = re.match(r"(\w+)\s*\{", line)
        if nm:
            sub_name = nm.group(1)
            sub: dict = {}
            depth2, j = 1, line.index("{") + 1
            while j < len(block_text):
                c = block_text[j]
                if c == "{":
                    depth2 += 1
                elif c == "}":
                    depth2 -= 1
                    if depth2 == 0:
                        break
                j += 1
            for sl in block_text[line.index("{") + 1:j].split("\n"):
                sl = sl.strip()
                if not sl or sl.startswith("//") or sl.startswith("/*") or sl.startswith("*"):
                    continue
                sm = re.match(r"(\w+)\s+([\w.]+);", sl)
                if sm:
                    sub[sm.group(1)] = sm.group(2)
            if sub:
                result[sub_name] = sub
    return result


def _read_region_fv_solution(file_path: Path) -> dict:
    """Parse a per-region fvSolution file."""
    if not file_path.exists():
        return {}
    text = file_path.read_text()

    relax = _read_foam_dict(text, "relaxationFactors")
    simple = _read_foam_dict(text, "SIMPLE")

    data: dict = {}
    if relax:
        data["relaxationFactors"] = relax
    if simple:
        data["SIMPLE"] = simple
    return data


def _read_region_fv_schemes(file_path: Path) -> dict:
    """Parse a per-region fvSchemes file."""
    if not file_path.exists():
        return {}
    text = file_path.read_text()

    schemes = {}
    for name in ["ddtSchemes", "divSchemes", "laplacianSchemes",
                  "interpolationSchemes", "snGradSchemes", "gradSchemes"]:
        block = _read_foam_dict(text, name)
        if block:
            schemes[name] = block
    return schemes


def read_all_fv_config(case_path: str) -> dict:
    """Read fvSolution and fvSchemes for every region in the case.

    Returns
    -------
    dict with keys:
      - ``regions``: list of region names
      - ``fluid_region``: the first fluid region (or None)
      - ``solid_regions``: list of solid regions
      - ``config``: dict[region_name, {"fvSolution": ..., "fvSchemes": ...}]
      - ``region_path``: dict[region_name, relative_path_from_case]
    """
    regions = _find_regions(case_path)

    # Classify regions — fluid has p_rgh in fvSolution
    config: dict[str, dict] = {}
    region_path: dict[str, str] = {}
    fluid_region: str | None = None
    solid_regions: list[str] = []

    for name in regions:
        sol_path = Path(case_path) / "system" / name / "fvSolution"
        sch_path = Path(case_path) / "system" / name / "fvSchemes"

        # Also try top-level system/fvSolution as fallback
        if not sol_path.exists():
            sol_path = Path(case_path) / "system" / "fvSolution"

        fv_sol = _read_region_fv_solution(sol_path)
        fv_sch = _read_region_fv_schemes(sch_path)

        rel_path = f"system/{name}" if (Path(case_path) / "system" / name / "fvSolution").exists() else "system"

        config[name] = {"fvSolution": fv_sol, "fvSchemes": fv_sch}
        region_path[name] = rel_path

        # Detect fluid vs solid: fluid regions have p_rgh in relaxationFactors
        relax = fv_sol.get("relaxationFactors", {})
        fields = relax.get("fields", {}) if isinstance(relax, dict) else {}
        if "p_rgh" in fields or "p_rgh" in str(relax):
            fluid_region = name
        else:
            solid_regions.append(name)

    return {
        "regions": regions,
        "fluid_region": fluid_region,
        "solid_regions": solid_regions,
        "config": config,
        "region_path": region_path,
    }


# ── Solver log parser ───────────────────────────────────────────────────────


def parse_solver_log(text: str) -> dict:
    """Extract residuals and continuity errors from solver log."""
    residuals: dict[str, list[float]] = {}
    continuity_errors: list[float] = []

    for line in text.split("\n"):
        m = re.search(r"Solving for (\S+),.*Final residual = ([\d.e+\-]+)", line)
        if m:
            var = m.group(1)
            val = float(m.group(2))
            residuals.setdefault(var, []).append(val)

        m = re.search(r"time step continuity errors.*global = ([\d.e+\-]+)", line)
        if m:
            continuity_errors.append(float(m.group(1)))

    return {"residuals": residuals, "continuity_errors": continuity_errors}


# ── Diagnosis ────────────────────────────────────────────────────────────────


def _resolve_region_path(regions_cfg: dict, region: str | None) -> str:
    """Return the relative file path prefix for a region."""
    if region and region in regions_cfg.get("region_path", {}):
        return regions_cfg["region_path"][region]
    return "system"


def diagnose(log_text: str, regions_cfg: dict) -> list[dict] | None:
    """Analyze solver log for stability issues using per-region configuration.

    Parameters
    ----------
    log_text : str
        Full solver log text.
    regions_cfg : dict
        Output of ``read_all_fv_config()``.

    Returns
    -------
    list[dict] | None
        List of actions (each with ``file``, ``parameter``, ``old``,
        ``new``, ``reason``) or ``None`` if no issues found.
    """
    actions: list[dict] = []
    config = regions_cfg.get("config", {})
    fluid = regions_cfg.get("fluid_region")
    solids = regions_cfg.get("solid_regions", [])

    # Helper to get a relaxation value from a region's config
    def _get_relax(region: str, field: str, default: float) -> float:
        cfg = config.get(region, {}).get("fvSolution", {})
        relax = cfg.get("relaxationFactors", {})
        # Try fields.{field} first, then equations.{field}, then top-level
        for scope in ["fields", "equations"]:
            if isinstance(relax, dict) and scope in relax:
                if isinstance(relax[scope], dict) and field in relax[scope]:
                    try:
                        return float(relax[scope][field])
                    except (ValueError, TypeError):
                        pass
        if isinstance(relax, dict) and field in relax:
            try:
                return float(relax[field])
            except (ValueError, TypeError):
                pass
        return default

    # Helper to get a SIMPLE value from a region's config
    def _get_simple(region: str, field: str, default):
        cfg = config.get(region, {}).get("fvSolution", {})
        simple = cfg.get("SIMPLE", {})
        if isinstance(simple, dict) and field in simple:
            try:
                return int(simple[field])
            except (ValueError, TypeError):
                return default
        return default

    # ── 1. Continuity error oscillation / growth ──
    ce = re.findall(r"time step continuity errors.*global = ([\d.e+\-]+)", log_text)
    if ce:
        ce_vals = [float(v) for v in ce]
        ce_last = ce_vals[-3:] if len(ce_vals) >= 3 else ce_vals
        growing = len(ce_last) >= 2 and all(
            abs(ce_last[i]) > abs(ce_last[i - 1]) * 5 for i in range(1, len(ce_last))
        )
        has_large = any(abs(v) > 1e-3 for v in ce_last)
        if growing or has_large:
            # p_rgh relaxation belongs to the fluid region
            target = fluid or "domain0"
            old_p = _get_relax(target, "p_rgh", 0.3)
            new_p = max(old_p * 0.8, AUTO_LIMITS["p_relax"][0])
            fv_path = f"{_resolve_region_path(regions_cfg, target)}/fvSolution"
            actions.append({
                "file": fv_path,
                "parameter": "p_rgh_relax",
                "old": old_p,
                "new": round(new_p, 3),
                "reason": f"Continuity error oscillation detected in {target}, reducing p_rgh relaxation",
                "region": target,
            })

    # ── 2. Temperature bounding (h) ──
    # "bounding h" in the log means enthalpy is hitting limits
    if "bounding h" in log_text:
        regions_to_fix = [fluid] + solids if fluid else solids
        for reg in regions_to_fix:
            if not reg:
                continue
            old_h = _get_relax(reg, "h", 0.5)
            new_h = max(old_h * 0.8, AUTO_LIMITS["h_relax"][0])
            fv_path = f"{_resolve_region_path(regions_cfg, reg)}/fvSolution"
            actions.append({
                "file": fv_path,
                "parameter": "h_relax",
                "old": old_h,
                "new": round(new_h, 3),
                "reason": f"Temperature bounding detected, reducing h relaxation in {reg}",
                "region": reg,
            })

    # ── 3. Max iterations exceeded in linear solver ──
    if re.search(r"No Iterations\s+100", log_text):
        target = fluid or "domain0"
        old_n = _get_simple(target, "nCorrectors", 2)
        new_n = min(old_n + 1, AUTO_LIMITS["nCorrectors"][1])
        fv_path = f"{_resolve_region_path(regions_cfg, target)}/fvSolution"
        actions.append({
            "file": fv_path,
            "parameter": "nCorrectors",
            "old": old_n,
            "new": new_n,
            "reason": f"Max iterations exceeded in linear solver in {target}, increasing nCorrectors",
            "region": target,
        })

    # ── 4. Residual not dropping (first iteration) ──
    no_iter_zero = re.findall(r"Final residual = ([\d.e+\-]+), No Iterations 0", log_text)
    if no_iter_zero and any(float(v) > 0.9 for v in no_iter_zero):
        target = fluid or "domain0"
        old_nno = _get_simple(target, "nNonOrthogonalCorrectors", 0)
        new_nno = min(old_nno + 1, AUTO_LIMITS["nNonOrthogonalCorrectors"][1])
        fv_path = f"{_resolve_region_path(regions_cfg, target)}/fvSolution"
        actions.append({
            "file": fv_path,
            "parameter": "nNonOrthogonalCorrectors",
            "old": old_nno,
            "new": new_nno,
            "reason": f"Residual not dropping in first iteration in {target}, increasing nNonOrthogonalCorrectors",
            "region": target,
        })

    # ── 5. p_rgh iteration count high (fluid region indicator) ──
    p_iterations = re.findall(
        r"Solving for p_rgh,.*No Iterations (\d+)", log_text
    )
    if p_iterations:
        recent_p = [int(x) for x in p_iterations[-5:]]
        avg_p_iter = sum(recent_p) / len(recent_p)
        if avg_p_iter > 15:
            target = fluid or "domain0"
            old_p = _get_relax(target, "p_rgh", 0.7)
            new_p = min(old_p * 1.15, 0.95)
            fv_path = f"{_resolve_region_path(regions_cfg, target)}/fvSolution"
            # Only add if we haven't already suggested a p_rgh change
            if not any(a["parameter"] == "p_rgh_relax" for a in actions):
                actions.append({
                    "file": fv_path,
                    "parameter": "p_rgh_relax",
                    "old": old_p,
                    "new": round(new_p, 3),
                    "reason": f"p_rgh averaging {avg_p_iter:.0f} iterations/step in {target}, increasing relaxation",
                    "region": target,
                })

    # ── 6. fvSchemes: detect upwind-only divSchemes that may cause diffusion ──
    target_schemes = fluid or (solids[0] if solids else None)
    if target_schemes:
        sch = config.get(target_schemes, {}).get("fvSchemes", {})
        div = sch.get("divSchemes", {})
        upwind_only = any("upwind" in str(v) for v in div.values()) and \
                      not any("linearUpwind" in str(v) or "limitedLinear" in str(v)
                              for v in div.values())
        if upwind_only:
            sch_path = f"{_resolve_region_path(regions_cfg, target_schemes)}/fvSchemes"
            # Suggest upgrading one key scheme
            for div_key, div_val in div.items():
                if "upwind" in str(div_val) and "linearUpwind" not in str(div_val):
                    old_val = div_val
                    new_val = re.sub(r"upwind", "linearUpwind default", str(div_val))
                    if new_val != old_val:
                        actions.append({
                            "file": sch_path,
                            "parameter": f"divSchemes/{div_key}",
                            "old": old_val,
                            "new": new_val,
                            "reason": f"Upwind scheme in {target_schemes}/{div_key} may be too diffusive, upgrading to linearUpwind",
                            "region": target_schemes,
                        })
                        break  # one scheme change per diagnosis cycle

    return actions if actions else None


# ── Apply tuning ─────────────────────────────────────────────────────────────


def apply_tuning(case_path: str, actions: list[dict]) -> dict:
    """Apply tuning actions — backs up original before modifying.

    Backup location: ``.optimize/backups/<timestamp>/<relpath>``
    """
    import shutil
    from datetime import datetime

    results: list[dict] = []
    case_dir = Path(case_path)
    backup_root = case_dir / ".optimize" / "backups"
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    for action in actions:
        file_path = case_dir / action["file"]
        if not file_path.exists():
            results.append({**action, "status": "file_not_found"})
            continue

        # Backup original before modifying
        backup_path = backup_root / ts / action["file"]
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        if not backup_path.exists():
            shutil.copy2(str(file_path), str(backup_path))

        content = file_path.read_text()
        old_val = str(action["old"])
        new_val = str(action["new"])

        if old_val in content:
            content = content.replace(old_val, new_val, 1)
            file_path.write_text(content)
            results.append({**action, "status": "applied"})
        else:
            # Try matching as a floating-point value with regex
            param = action["parameter"]
            # Handle nested params like "divSchemes/div(phi,U)"
            param_key = param.split("/")[-1] if "/" in param else param
            action_name = param_key.split("_")[0] if "_" in param_key else param_key
            # Try replacing: find `param_key old_val` and replace old_val
            pattern = re.escape(param_key) + r"\s+" + re.escape(old_val)
            if re.search(pattern, content):
                content = re.sub(pattern, f"{param_key} {new_val}", content)
                file_path.write_text(content)
                results.append({**action, "status": "applied (regex)"})
            else:
                results.append({**action, "status": "old_value_not_found"})

    return {"results": results}
