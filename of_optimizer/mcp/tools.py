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


def get_status(run_id: str) -> dict:
    """Query the status of an optimization run."""
    return {"run_id": run_id, "status": "running", "phase": "unknown"}


def get_report(run_id: str) -> str:
    """Get the HTML report path for a completed run."""
    return f".optimize/report.html (run_id={run_id})"
