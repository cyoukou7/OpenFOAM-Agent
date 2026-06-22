"""FastMCP server for of-optimizer. Run via: of-optimizer mcp-serve"""
import sys
from of_optimizer.mcp.tools import check_case, start_optimize, get_status, get_report


def create_mcp_server():
    """Create and configure the MCP server. Returns the server instance."""
    try:
        from fastmcp import FastMCP
    except ImportError:
        print("fastmcp not installed. Install with: pip install of-optimizer[mcp]", file=sys.stderr)
        sys.exit(1)

    server = FastMCP("of-optimizer")

    @server.tool()
    def tool_check_case(case_path: str) -> dict:
        """Check OpenFOAM chtMultiRegionSimpleFoam case preprocessing and mesh quality."""
        return check_case(case_path)

    @server.tool()
    def tool_start_optimize(case_path: str, max_iter: int = 10, auto: bool = False) -> str:
        """Start background optimization. Returns run_id for status queries."""
        return start_optimize(case_path, max_iter=max_iter, auto=auto)

    @server.tool()
    def tool_get_status(run_id: str) -> dict:
        """Query optimization progress by run_id."""
        return get_status(run_id)

    @server.tool()
    def tool_get_report(run_id: str) -> str:
        """Get optimization report path."""
        return get_report(run_id)

    return server
