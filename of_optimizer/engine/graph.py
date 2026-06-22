from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from of_optimizer.engine.state import OptimizationState


def create_initial_state(case_path: str, max_iter: int = 10,
                         confirm: bool = True) -> OptimizationState:
    return OptimizationState(
        case_path=case_path,
        solver="chtMultiRegionSimpleFoam",
        phase="precheck",
        seq=0,
        max_iter=max_iter,
        confirm=confirm,
        metrics={},
        pending_confirmations=[],
        analysis_results={},
        completed=False,
    )


def precheck_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "mesh"
    return state


def mesh_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "stability"
    state["seq"] += 1
    return state


def stability_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "efficiency"
    return state


def efficiency_optimize_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "verification"
    return state


def convergence_verify_node(state: OptimizationState) -> OptimizationState:
    state["phase"] = "report"
    return state


def generate_report_node(state: OptimizationState) -> OptimizationState:
    state["completed"] = True
    return state


def build_graph(checkpointer: SqliteSaver) -> StateGraph:
    graph = StateGraph(OptimizationState)

    graph.add_node("precheck", precheck_node)
    graph.add_node("mesh_optimize", mesh_optimize_node)
    graph.add_node("stability_optimize", stability_optimize_node)
    graph.add_node("efficiency_optimize", efficiency_optimize_node)
    graph.add_node("convergence_verify", convergence_verify_node)
    graph.add_node("generate_report", generate_report_node)

    graph.set_entry_point("precheck")
    graph.add_edge("precheck", "mesh_optimize")
    graph.add_edge("mesh_optimize", "stability_optimize")
    graph.add_edge("stability_optimize", "efficiency_optimize")
    graph.add_edge("efficiency_optimize", "convergence_verify")
    graph.add_edge("convergence_verify", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile(checkpointer=checkpointer)
