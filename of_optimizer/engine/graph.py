from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from of_optimizer.engine.state import OptimizationState
from of_optimizer.engine.nodes.precheck import precheck_node
from of_optimizer.engine.nodes.mesh_optimize import mesh_optimize_node
from of_optimizer.engine.nodes.stability_optimize import stability_optimize_node
from of_optimizer.engine.nodes.efficiency_optimize import efficiency_optimize_node
from of_optimizer.engine.nodes.convergence_verify import convergence_verify_node
from of_optimizer.engine.nodes.generate_report import generate_report_node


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


def build_graph(checkpointer: SqliteSaver, enable_benchmark: bool = False) -> StateGraph:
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

    if enable_benchmark:
        from of_optimizer.engine.nodes.benchmark_optimize import benchmark_optimize_node
        graph.add_node("benchmark_optimize", benchmark_optimize_node)
        graph.add_edge("efficiency_optimize", "benchmark_optimize")
        graph.add_edge("benchmark_optimize", "convergence_verify")
        graph.add_edge("convergence_verify", "generate_report")
    else:
        graph.add_edge("efficiency_optimize", "convergence_verify")
        graph.add_edge("convergence_verify", "generate_report")

    graph.add_edge("generate_report", END)
    return graph.compile(checkpointer=checkpointer)
