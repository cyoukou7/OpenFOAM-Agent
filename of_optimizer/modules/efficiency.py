import re
from pathlib import Path


def measure_per_iter_time(log_text: str) -> float:
    """Calculate average execution time per iteration from solver log."""
    times = []
    for line in log_text.split("\n"):
        m = re.search(r"ExecutionTime = ([\d.]+)\s*s", line)
        if m:
            times.append(float(m.group(1)))
    if not times:
        return 0.0
    return sum(times) / len(times)


def suggest_decompose_par(case_path: str, n_procs: int) -> dict:
    """Generate decomposeParDict suggestions for efficiency optimization."""
    return {
        "method": "scotch" if n_procs > 1 else "hierarchical",
        "numberOfSubdomains": n_procs,
        "file": "system/decomposeParDict",
    }


def write_decompose_par_dict(case_path: str, method: str, n_procs: int):
    """Write a decomposeParDict file for the case."""
    content = f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Version:  v2412                                 |
|   \\\\  /    A nd           | Website:  www.openfoam.com                      |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      decomposeParDict;
}}
numberOfSubdomains  {n_procs};
method              {method};
"""
    path = Path(case_path) / "system" / "decomposeParDict"
    path.write_text(content)
    return str(path)
