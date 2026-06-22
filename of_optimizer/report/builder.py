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

    # ── Benchmark section ──
    bench_iters = db.get_iterations_by_phase("benchmark")
    if bench_iters:
        bench_data = _build_benchmark_section(bench_iters)
        html = html.replace(
            '<div class="card">\n        <h2>AI Analysis Summary</h2>',
            bench_data + '\n    <div class="card">\n        <h2>AI Analysis Summary</h2>'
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
    bench_rmse = db.get_metric_trend("rmse")
    if bench_rmse:
        summary.append({"label": "Benchmark RMSE", "final": f"{bench_rmse[-1]:.4f}",
                        "change": f"{bench_rmse[-1] - bench_rmse[0]:+.4f}"})
    summary.append({"label": "Iterations", "final": str(len(iterations)), "change": ""})
    return summary


def _build_benchmark_section(bench_iters: list) -> str:
    """Generate HTML for benchmark results."""
    rows = ""
    for it in bench_iters:
        try:
            m = json.loads(it.get("metrics_json", "{}"))
        except (json.JSONDecodeError, TypeError):
            m = {}
        pp = m.get("per_point", [])
        for p in pp[:20]:
            rows += (
                f'<tr style="background:#fafafa;">'
                f'<td style="padding:4px 8px;">{p["index"]}</td>'
                f'<td style="padding:4px 8px;">({p["x"]:.3f}, {p["y"]:.3f}, {p["z"]:.3f})</td>'
                f'<td style="padding:4px 8px;text-align:right;">{p["target"]:.2f}</td>'
                f'<td style="padding:4px 8px;text-align:right;">{p["actual"]:.2f}</td>'
                f'<td style="padding:4px 8px;text-align:right;color:{"#22c55e" if p["rel_error"] <= 0.02 else "#ef4444"};">'
                f'{p["rel_error"]*100:.1f}%</td></tr>'
            )
        rows += (
            f'<tr style="font-weight:bold;border-top:2px solid #333;">'
            f'<td colspan="3" style="padding:8px;">Summary</td>'
            f'<td style="padding:8px;text-align:right;">RMSE: {m.get("rmse", 0):.4f}</td>'
            f'<td style="padding:8px;text-align:right;">Max: {m.get("max_error", 0):.4f}</td></tr>'
        )
    return (
        '<div class="card">\n'
        '    <h2>Benchmark Results</h2>\n'
        '    <table style="width:100%; border-collapse:collapse; margin:1rem 0;">\n'
        '        <tr style="background:#f5f5f5;">'
        '<th style="padding:8px;text-align:left;">#</th>'
        '<th style="padding:8px;text-align:left;">Position</th>'
        '<th style="padding:8px;text-align:right;">Target</th>'
        '<th style="padding:8px;text-align:right;">Actual</th>'
        '<th style="padding:8px;text-align:right;">Error</th></tr>\n'
        f'{rows}\n'
        '    </table>\n</div>\n'
    )
