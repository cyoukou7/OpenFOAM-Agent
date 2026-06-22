from of_optimizer.engine.state import OptimizationState
from of_optimizer.report.builder import build_report


def generate_report_node(state: OptimizationState) -> OptimizationState:
    """Phase 5: Generate the HTML optimization report."""
    report_path = build_report(state["case_path"])
    state["metrics"]["report_path"] = report_path
    state["completed"] = True
    return state
