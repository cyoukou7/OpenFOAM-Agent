"""MCP tool definitions for of-optimizer."""
import uuid
from pathlib import Path
from of_optimizer.modules.mesh import check as check_mesh


def check_case(case_path: str) -> dict:
    """Check a chtMultiRegionSimpleFoam case's preprocessing settings and mesh quality."""
    metrics = check_mesh(case_path)
    return {
        "case_path": case_path,
        "nCells": metrics.overall.get("nCells"),
        "maxNonOrthogonality": metrics.overall.get("maxNonOrthogonality"),
        "maxSkewness": metrics.overall.get("maxSkewness"),
        "maxAspectRatio": metrics.overall.get("maxAspectRatio"),
        "p0_fatal": metrics.has_p0_issue(),
        "p1_severe": metrics.has_p1_issue(),
        "issues": metrics.issues,
    }


def start_optimize(case_path: str, target: dict | None = None,
                   max_iter: int = 10, auto: bool = False) -> str:
    """Start a background optimization run. Returns run_id."""
    from of_optimizer.engine.graph import build_graph, create_initial_state
    from langgraph.checkpoint.sqlite import SqliteSaver

    case_dir = Path(case_path)
    run_id = str(uuid.uuid4())[:8]
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    state = create_initial_state(case_path, max_iter=max_iter, confirm=not auto)
    checkpoint_path = str(optimize_dir / "checkpoints.db")

    with SqliteSaver.from_conn_string(checkpoint_path) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": run_id}}
        app.invoke(state, config)

    return run_id


def _find_state_db(case_path: str | None = None) -> str | None:
    """Locate state.db from a case path or by searching current directory."""
    if case_path:
        db_path = Path(case_path) / ".optimize" / "state.db"
        if db_path.exists():
            return str(db_path)
    for optimize_dir in Path(".").glob("**/.optimize/state.db"):
        return str(optimize_dir)
    return None


def get_status(run_id: str, case_path: str | None = None) -> dict:
    """Query the status of an optimization run."""
    db_path = _find_state_db(case_path)
    if not db_path:
        return {"run_id": run_id, "status": "unknown", "phase": "unknown", "error": "No state.db found"}

    from of_optimizer.state.db import StateDB
    db = StateDB(db_path)
    try:
        rows = db.conn.execute(
            "SELECT phase, seq, success FROM iteration WHERE run_id=? ORDER BY seq DESC LIMIT 1",
            (run_id,)
        ).fetchall()
        if rows:
            row = rows[0]
            return {
                "run_id": run_id,
                "status": "completed" if row["seq"] >= 0 and row["success"] else "failed",
                "phase": row["phase"],
                "seq": row["seq"],
            }
        return {"run_id": run_id, "status": "running", "phase": "precheck"}
    finally:
        db.close()


def get_report(run_id: str, case_path: str | None = None) -> str:
    """Get the HTML report path for a completed run."""
    if case_path:
        report_path = Path(case_path) / ".optimize" / "report.html"
        if report_path.exists():
            return str(report_path)
    for report_path in Path(".").glob("**/.optimize/report.html"):
        return str(report_path)
    return f".optimize/report.html (not found for run_id={run_id})"
