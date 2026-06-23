# of-optimizer

LLM-powered iterative optimization agent for OpenFOAM `chtMultiRegionSimpleFoam` cases. Automatically diagnoses mesh quality, solver stability, computational efficiency, and precision alignment — then applies targeted fixes through a LangGraph-based pipeline.

## Background

OpenFOAM multi-region conjugate heat transfer cases require tedious manual tuning of:

- **Mesh quality** — skewness, non-orthogonality, aspect ratio
- **Solver stability** — relaxation factors, corrector loops, discretization schemes
- **Computational efficiency** — decomposition strategy, per-iteration cost
- **Precision alignment** — matching commercial tool benchmarks

`of-optimizer` automates this workflow: analyze → diagnose → fix → verify → report. Every modification is backed up before application, and all iterations are tracked in a SQLite database for full reproducibility.

## Features

| Phase | What it does |
|---|---|
| **Precheck** | Validates case structure, creates timestamped backups |
| **Mesh Optimize** | Runs `checkMesh`, detects P0/P1/P2 issues, auto-fixes `snappyHexMeshDict` |
| **Stability Optimize** | Parses solver logs, diagnoses convergence problems, adjusts `fvSolution`/`fvSchemes` |
| **Efficiency Optimize** | Measures per-iteration timing, suggests decomposition improvements |
| **Benchmark** (v0.3) | Compares OpenFOAM results against commercial tool reference data, tunes mesh resolution and discretization schemes |
| **Report** | Generates HTML reports with trend charts, iteration timeline, and configuration change history |

## Installation

### Prerequisites

| Dependency | Version |
|---|---|
| Python | ≥ 3.10 |
| OpenFOAM | v2412 (recommended) or v2312/v2212 |
| OS | Linux / WSL2 (Ubuntu) |

### Setup

```bash
git clone https://github.com/cyoukou7/OpenFOAM-Agent.git
cd OpenFOAM-Agent
pip install -e .
```

> If your Python environment is externally-managed (Ubuntu 24.04+):
> ```bash
> pip install --break-system-packages -e .
> ```

### Verify

```bash
python -m of_optimizer.cli --help
```

Expected output:
```
Commands:
  check       Check case preprocessing settings and mesh quality
  mesh        Run mesh check and suggest/apply auto-fix improvements
  stability   Analyze solver log for stability issues and suggest tuning
  efficiency  Analyze solver performance and suggest efficiency improvements
  benchmark   Precision benchmark against commercial tool reference data
  optimize    Run full iterative optimization
  report      Generate HTML report for a case
  resume      Resume a previously interrupted optimization
  mcp-serve   Start MCP server for agent integration
```

## Quick Start

```bash
# 1. Enter your case directory
cd /path/to/your/case

# 2. Check mesh quality (read-only)
python -m of_optimizer.cli check .

# 3. Analyze solver stability (requires log file)
python -m of_optimizer.cli stability . --log-file log.chtMultiRegionSimpleFoam

# 4. Run full iterative optimization (auto mode)
python -m of_optimizer.cli optimize . --max-iter 3 --auto

# 5. View the report
python -m of_optimizer.cli report .
# → Report generated at .optimize/report.html

# 6. Precision benchmark (v0.3)
python -m of_optimizer.cli benchmark . --ref points.csv --apply
```

## Case Requirements

Your OpenFOAM case must include the following scripts:

| Script | Purpose | Required |
|---|---|---|
| `Allrun.preonly` | Mesh generation only (blockMesh → snappyHexMesh → splitMeshRegions) | ✅ |
| `Allrun.solver` | Solver run + post-processing | ✅ |
| `Allclean` | Clean solver results | Recommended |

For multi-region cases, ensure:
- `constant/regionProperties` defines fluid and solid regions
- Each region's `fvSolution` / `fvSchemes` is in `system/<regionName>/`
- `Allrun.preonly` includes `splitMeshRegions -cellZones -overwrite`

## How It Works

```
┌──────────┐   ┌───────────────┐   ┌──────────────────┐   ┌──────────┐
│ Precheck │ → │ Mesh Optimize │ → │ Stability Optimize│ → │ Efficiency│
│  backup  │   │  checkMesh    │   │  diagnose + tune  │   │  timing   │
└──────────┘   └───────────────┘   └──────────────────┘   └──────────┘
                                                                    │
                                                    ┌───────────────┘
                                                    ▼
┌──────────┐   ┌───────────────┐   ┌──────────────────┐
│  Report  │ ← │  Convergence  │ ← │   Benchmark      │
│  HTML    │   │   Verify      │   │  (v0.3 optional) │
└──────────┘   └───────────────┘   └──────────────────┘
```

Each phase is a LangGraph node with SQLite checkpointing — interrupted runs can be resumed with `resume`.

### File Protection

Every modification is automatically backed up:

```
case/.optimize/
├── backups/
│   ├── 000_original/          # Pristine system/ at pipeline start
│   └── 20250622_160356/       # Timestamped snapshot before each change
├── state.db                   # Iteration records + metric snapshots
├── checkpoints.db             # LangGraph graph state for resume
└── report.html                # Generated optimization report
```

Restore to original state:
```bash
cp .optimize/backups/000_original/system/domain0/fvSolution system/domain0/fvSolution
```

## Architecture

```
of_optimizer/
├── cli.py                  # Click CLI (8 commands)
├── modules/
│   ├── mesh.py             # checkMesh parsing, P0/P1/P2, auto-fix
│   ├── stability.py        # Solver log diagnosis, multi-region fvSolution tuning
│   ├── efficiency.py       # Per-iteration timing, decomposition
│   ├── benchmark.py        # CSV reference loading, probe sampling, deviation calc
│   └── postprocess.py      # Residual/continuity extraction
├── engine/
│   ├── graph.py            # LangGraph StateGraph builder
│   ├── state.py            # OptimizationState TypedDict
│   └── nodes/              # Phase implementations
│       ├── precheck.py
│       ├── mesh_optimize.py
│       ├── stability_optimize.py
│       ├── efficiency_optimize.py
│       ├── benchmark_optimize.py
│       ├── convergence_verify.py
│       └── generate_report.py
├── report/
│   ├── builder.py          # Jinja2 + matplotlib HTML generation
│   ├── charts.py           # SVG trend charts
│   └── templates/          # HTML templates
├── state/
│   ├── db.py               # SQLite StateDB (iterations, metrics, configs)
│   └── models.py           # Pydantic data models
├── analysis/               # LLM integration (prompt templates, parser)
├── mcp/                    # FastMCP server for agent integration
└── utils/
    └── openfoam.py         # OpenFOAM command execution + script runner
```

## Reference Data Format (Benchmark v0.3)

```csv
x,y,z,T_target,tolerance
0.106,0.004,-0.125,672.0,0.005
0.110,0.008,-0.130,660.0,0.01
```

- `x,y,z` — coordinates in case units
- `<field>_target` — commercial tool value (supports `T_target`, `Ux_target`, `p_target`, etc.)
- `tolerance` — per-point relative tolerance (optional, defaults to `--tol`)

## FAQ

**Q: `pip install -e .` fails with `externally-managed-environment`**

```bash
pip install --break-system-packages -e .
# or use a virtual environment:
python3 -m venv venv && source venv/bin/activate && pip install -e .
```

**Q: OpenFOAM commands not found**

`of-optimizer` auto-detects OpenFOAM under `/usr/lib/openfoam/` and `/opt/`. If your installation is elsewhere, set:
```bash
export WM_PROJECT_DIR=/path/to/openfoam
```

**Q: `decomposePar` fails with scotch**

Replace `method scotch;` with `method simple;` in `system/decomposeParDict`.

**Q: How do I run the optimization non-destructively?**

All modifications are backed up to `.optimize/backups/`. To preview changes without applying, use commands without `--apply` or `--auto` flags.

## License

MIT
