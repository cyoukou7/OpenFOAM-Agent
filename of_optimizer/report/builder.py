import json
from pathlib import Path
from datetime import datetime
from jinja2 import Environment, FileSystemLoader
from of_optimizer.state.db import StateDB
from of_optimizer.report.charts import generate_trend_svg

_TEMPLATE_DIR = Path(__file__).parent / "templates"


def build_report(case_path: str, run_id: str = "run-001") -> str:
    """Generate HTML optimization report for a case."""
    case_dir = Path(case_path)
    db_path = case_dir / ".optimize" / "state.db"
    db = StateDB(str(db_path))

    env = Environment(loader=FileSystemLoader(str(_TEMPLATE_DIR)))
    template = env.get_template("report.html.j2")

    iterations = []
    for phase in ["mesh", "stability", "efficiency", "verification"]:
        iterations.extend(db.get_iterations_by_phase(phase))

    summary = _build_summary(db, iterations)

    svgs = []
    mesh_trend = db.get_metric_trend("maxNonOrthogonality")
    if mesh_trend:
        labels = [f"Iter{i+1}" for i in range(len(mesh_trend))]
        svgs.append(generate_trend_svg("Max Non-Orthogonality", mesh_trend, labels))

    timeline = [
        {
            "phase": it.get("phase", "unknown"),
            "seq": it.get("seq", 0),
            "action": json.loads(it.get("actions_json", "[]"))[0].get("reason", "")
            if json.loads(it.get("actions_json", "[]")) else "Checked - OK"
        }
        for it in iterations
    ]

    html = template.render(
        case_name=case_dir.name,
        solver="chtMultiRegionSimpleFoam",
        run_id=run_id,
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        summary_metrics=summary,
        timeline=timeline,
        trend_svgs=svgs,
        iterations=[
            {"seq": it.get("seq", 0), "phase": it.get("phase", ""),
             "detail": json.dumps(it, indent=2, default=str)}
            for it in iterations
        ],
        llm_summary="(LLM summary will be generated at report time)",
    )

    report_path = case_dir / ".optimize" / "report.html"
    report_path.write_text(html)
    return str(report_path)


def _build_summary(db: StateDB, iterations: list) -> list[dict]:
    """Build summary metrics with before/after comparison."""
    mesh_trend = db.get_metric_trend("maxNonOrthogonality")
    timing_trend = db.get_metric_trend("per_iter_time")

    summary = []
    if mesh_trend:
        change = mesh_trend[-1] - mesh_trend[0]
        summary.append({"label": "Max Non-Ortho", "final": f"{mesh_trend[-1]:.1f}",
                        "change": f"{change:+.1f}"})
    if timing_trend:
        summary.append({"label": "Time/Iter (s)", "final": f"{timing_trend[-1]:.1f}",
                        "change": f"{timing_trend[-1] - timing_trend[0]:+.1f}"})
    summary.append({"label": "Iterations", "final": str(len(iterations)), "change": ""})
    return summary
