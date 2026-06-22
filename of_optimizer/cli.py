import click
import json
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver

from of_optimizer.engine.graph import build_graph, create_initial_state


@click.group()
def main():
    """of-optimizer: OpenFOAM chtMultiRegionSimpleFoam iterative optimization agent."""
    pass


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def check(case_path: str):
    """Check case preprocessing settings and mesh quality (checkMesh)."""
    from of_optimizer.modules.mesh import check as check_mesh

    metrics = check_mesh(case_path)
    click.echo(f"Cells: {metrics.overall.get('nCells')}")
    click.echo(f"Faces: {metrics.overall.get('nFaces')}")
    click.echo(f"Internal faces: {metrics.overall.get('nInternalFaces')}")
    click.echo(f"Max non-orthogonality: {metrics.overall.get('maxNonOrthogonality')}")
    click.echo(f"Max skewness: {metrics.overall.get('maxSkewness')}")
    click.echo(f"Max aspect ratio: {metrics.overall.get('maxAspectRatio')}")
    if metrics.issues:
        click.echo("\nIssues:")
        for issue in metrics.issues:
            click.echo(f"  {issue}")
    click.echo(
        f"\nP0 (fatal, skew>4): {metrics.has_p0_issue()}, "
        f"P1 (severe, non-ortho>70): {metrics.has_p1_issue()}, "
        f"P2 (moderate, non-ortho 60-70): {metrics.has_p2_issue()}"
    )


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--apply/--dry-run", default=False, help="Apply auto-fix suggestions (default: dry-run)")
def mesh(case_path: str, apply: bool):
    """Run mesh check and suggest/apply auto-fix improvements."""
    from of_optimizer.modules.mesh import check as check_mesh, auto_fix

    metrics = check_mesh(case_path)
    click.echo("=== Mesh Check ===")
    click.echo(f"Cells: {metrics.overall.get('nCells')}")
    click.echo(f"Max non-orthogonality: {metrics.overall.get('maxNonOrthogonality')}")
    click.echo(f"Max skewness: {metrics.overall.get('maxSkewness')}")
    click.echo(f"Max aspect ratio: {metrics.overall.get('maxAspectRatio')}")

    fix_result = auto_fix(case_path, metrics)
    if fix_result.get("skipped"):
        click.echo(f"\nSkipped: {fix_result['skipped']}")
        return

    changes = fix_result.get("changes", [])
    if not changes:
        click.echo("\nNo mesh improvements suggested.")
        return

    click.echo(f"\n=== Suggested Changes ({len(changes)}) ===")
    for c in changes:
        click.echo(f"  - {c.get('parameter')}: {c.get('action')}")

    if apply:
        from of_optimizer.modules.mesh import apply_suggestion
        result = apply_suggestion(case_path, changes)
        for r in result.get("results", []):
            status = r.get("status", "unknown")
            click.echo(f"  {r.get('parameter', '?')}: {status}")
        click.echo("\nChanges applied. Re-run checkMesh to verify.")
    else:
        click.echo("\nUse --apply to apply these changes.")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--log-file", type=click.Path(exists=True), required=True,
              help="Path to solver log file for analysis")
def stability(case_path: str, log_file: str):
    """Analyze solver log for stability issues and suggest tuning (multi-region aware)."""
    from of_optimizer.modules.stability import parse_solver_log, diagnose, read_all_fv_config

    log_text = Path(log_file).read_text()
    parsed = parse_solver_log(log_text)

    click.echo("=== Solver Log Analysis ===")
    residuals = parsed.get("residuals", {})
    for var, vals in residuals.items():
        final_vals = vals[-3:] if len(vals) >= 3 else vals
        click.echo(f"  {var}: {[f'{v:.2e}' for v in final_vals]}")

    ce = parsed.get("continuity_errors", [])
    if ce:
        ce_display = ce[-3:] if len(ce) >= 3 else ce
        click.echo(f"  Continuity errors: {[f'{v:.2e}' for v in ce_display]}")

    # ── Read per-region config ──
    regions_cfg = read_all_fv_config(case_path)
    fluid = regions_cfg.get("fluid_region")
    solids = regions_cfg.get("solid_regions", [])
    click.echo(f"\n  Regions: fluid={fluid}, solids={solids}")

    # Show current relaxation factors per region
    for name in regions_cfg.get("regions", []):
        cfg = regions_cfg["config"].get(name, {})
        sol = cfg.get("fvSolution", {})
        relax = sol.get("relaxationFactors", {})
        if relax:
            click.echo(f"  {name} relaxationFactors: {json.dumps(relax)}")

    actions = diagnose(log_text, regions_cfg)
    if not actions:
        click.echo("\nNo stability issues detected.")
        return

    click.echo(f"\n=== Issues & Suggestions ({len(actions)}) ===")
    for a in actions:
        click.echo(f"  [{a.get('region', '?')}] {a.get('reason')}")
        click.echo(f"    {a.get('parameter')}: {a.get('old')} -> {a.get('new')}")
        click.echo(f"    File: {a.get('file')}")

    click.echo("\nRun 'of-optimizer optimize' to apply these automatically, or edit files manually.")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--log-file", type=click.Path(exists=True), required=True,
              help="Path to solver log file for timing analysis")
@click.option("--n-procs", type=int, default=4, help="Target number of processors (default: 4)")
def efficiency(case_path: str, log_file: str, n_procs: int):
    """Analyze solver performance and suggest efficiency improvements."""
    from of_optimizer.modules.efficiency import measure_per_iter_time, suggest_decompose_par

    log_text = Path(log_file).read_text()
    avg_time = measure_per_iter_time(log_text)

    click.echo("=== Efficiency Analysis ===")
    click.echo(f"Average time per iteration: {avg_time:.2f}s")

    suggestion = suggest_decompose_par(case_path, n_procs)
    click.echo(f"\nSuggested decomposition: {suggestion['method']} with {n_procs} subdomains")
    click.echo(f"  File: {suggestion['file']}")

    if avg_time > 60:
        click.echo(f"\nPer-iteration time is high ({avg_time:.1f}s). Consider:")
        click.echo("  1. Increasing processor count (--n-procs)")
        click.echo("  2. Checking mesh quality with 'of-optimizer check'")
        click.echo("  3. Reviewing fvSolution convergence settings")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--ref", type=click.Path(exists=True), required=True,
              help="Reference data CSV file (x,y,z,{field}_target,tolerance)")
@click.option("--metrics", default="T", help="Field to compare (e.g. T, U)")
@click.option("--tol", type=float, default=0.02, help="Relative tolerance (default 0.02)")
@click.option("--max-iter", default=5, help="Maximum iteration rounds")
@click.option("--apply/--dry-run", default=False, help="Apply fixes automatically")
def benchmark(case_path: str, ref: str, metrics: str, tol: float,
              max_iter: int, apply: bool):
    """Precision benchmark against commercial tool reference data."""
    from of_optimizer.modules.benchmark import load_ref_csv
    from of_optimizer.engine.graph import build_graph, create_initial_state
    from langgraph.checkpoint.sqlite import SqliteSaver

    case_dir = Path(case_path)
    ref_points = load_ref_csv(ref)

    click.echo(f"=== Benchmark: {len(ref_points)} reference points ===")

    if not apply:
        click.echo(f"Field: {metrics}")
        click.echo(f"Tolerance: {tol * 100:.1f}%")
        click.echo(f"Max iterations: {max_iter}")
        for i, pt in enumerate(ref_points[:5]):
            click.echo(f"  Point {i}: ({pt['x']}, {pt['y']}, {pt['z']}) "
                       f"target={pt.get(metrics + '_target', '?')}")
        if len(ref_points) > 5:
            click.echo(f"  ... and {len(ref_points) - 5} more")
        click.echo("\nUse --apply to run iterative optimization.")
        return

    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    from of_optimizer.engine.graph import build_graph, create_initial_state
    state = create_initial_state(case_path, max_iter=max_iter, confirm=False)
    state["benchmark_csv"] = ref
    state["benchmark_field"] = metrics
    state["benchmark_tol"] = tol

    with SqliteSaver.from_conn_string(str(optimize_dir / "checkpoints.db")) as cp:
        app = build_graph(cp, enable_benchmark=True)
        config = {"configurable": {"thread_id": case_dir.name}}

        for event in app.stream(state, config):
            for node_name, node_state in event.items():
                if node_name == "__interrupt__":
                    continue
                click.echo(f"[{node_name}] phase={node_state.get('phase', '?')}")

    click.echo(f"\nReport: {optimize_dir / 'report.html'}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
@click.option("--max-iter", default=10, help="Maximum iterations")
@click.option("--confirm/--auto", default=True, help="Confirmation mode (default: confirm)")
def optimize(case_path: str, max_iter: int, confirm: bool):
    """Run full iterative optimization."""
    case_dir = Path(case_path)
    optimize_dir = case_dir / ".optimize"
    optimize_dir.mkdir(exist_ok=True)

    state = create_initial_state(case_path, max_iter=max_iter, confirm=confirm)

    with SqliteSaver.from_conn_string(str(optimize_dir / "checkpoints.db")) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": case_dir.name}}

        # Process stream with interrupt/resume handling
        stream_input = state
        while True:
            interrupted = False
            for event in app.stream(stream_input, config):
                for node_name, node_state in event.items():
                    if node_name == "__interrupt__":
                        interrupted = True
                        interrupt_data = node_state
                        # interrupt_data can be: tuple(Interrupt_obj,), tuple(), or Interrupt
                        msg = ""
                        interrupt_items: list[dict] = []
                        if isinstance(interrupt_data, tuple) and interrupt_data:
                            first = interrupt_data[0]
                            if hasattr(first, "value"):
                                if isinstance(first.value, dict):
                                    interrupt_items = [first.value]
                                    msg = first.value.get("message", "")
                                elif isinstance(first.value, (list, tuple)):
                                    interrupt_items = list(first.value)
                            elif isinstance(first, dict):
                                interrupt_items = [first]
                                msg = first.get("message", "")
                        elif hasattr(interrupt_data, "value"):
                            interrupt_items = [interrupt_data.value] if isinstance(interrupt_data.value, dict) else []
                            msg = interrupt_items[0].get("message", "") if interrupt_items else ""

                        click.echo(f"[interrupt] {msg}")
                        for item in interrupt_items:
                            if item.get("type") == "fatal":
                                click.echo(f"  P0/Fatal: {item.get('message', '')}")
                                if item.get("issues"):
                                    for iss in item["issues"]:
                                        click.echo(f"    - {iss}")
                                click.echo("  Manual fix required before resuming. Stopping.")
                                return
                            if confirm:
                                answer = click.confirm("  Continue?", default=True)
                                if not answer:
                                    click.echo("  Cancelled by user.")
                                    return
                        break

                    click.echo(f"[{node_name}] phase={node_state.get('phase', '?')}")

                    pending = node_state.get("pending_confirmations", [])
                    if pending and confirm:
                        for item in pending:
                            click.echo(f"\n  [{item.get('type', '?').upper()}] {item.get('message', '')}")
                            if item.get("type") == "fatal":
                                click.echo("  Fatal error - stopping. Fix manually and resume.")
                                return
                            answer = click.confirm("  Apply suggestions?", default=True)
                            if answer:
                                click.echo("  Confirmed, continuing...")
                            else:
                                click.echo("  Skipped, continuing...")

                    if node_state.get("completed"):
                        interrupted = False  # Done
                if interrupted:
                    break
            # Resume from interrupt with None input
            if interrupted:
                stream_input = None  # LangGraph resumes with None input
                continue
            break  # Normal completion

        click.echo(f"\nOptimization complete. Report: {optimize_dir / 'report.html'}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def report(case_path: str):
    """Generate HTML report for a case."""
    from of_optimizer.report.builder import build_report

    path = build_report(case_path)
    click.echo(f"Report generated: {path}")


@main.command()
@click.argument("case_path", type=click.Path(exists=True))
def resume(case_path: str):
    """Resume a previously interrupted optimization."""
    case_dir = Path(case_path)
    checkpoint_path = case_dir / ".optimize" / "checkpoints.db"
    if not checkpoint_path.exists():
        click.echo("No checkpoint found. Use 'optimize' to start a new run.")
        return

    with SqliteSaver.from_conn_string(str(checkpoint_path)) as checkpointer:
        app = build_graph(checkpointer)
        config = {"configurable": {"thread_id": case_dir.name}}
        for event in app.stream(None, config):
            click.echo(f"Resumed: {event}")
    click.echo("Resume complete.")


@main.command()
def mcp_serve():
    """Start MCP server for of-optimizer (OMO / Claude Code / Cursor integration)."""
    from of_optimizer.mcp.server import create_mcp_server
    server = create_mcp_server()
    server.run()


if __name__ == "__main__":
    main()
