### Task 1: Project scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `of_optimizer/__init__.py`
- Create: `of_optimizer/engine/__init__.py`
- Create: `of_optimizer/engine/nodes/__init__.py`
- Create: `of_optimizer/modules/__init__.py`
- Create: `of_optimizer/analysis/__init__.py`
- Create: `of_optimizer/analysis/prompts/mesh_analysis.txt`
- Create: `of_optimizer/analysis/prompts/stability_analysis.txt`
- Create: `of_optimizer/analysis/prompts/convergence_analysis.txt`
- Create: `of_optimizer/state/__init__.py`
- Create: `of_optimizer/report/__init__.py`
- Create: `of_optimizer/report/templates/report.html.j2`
- Create: `of_optimizer/mcp/__init__.py`
- Create: `tests/__init__.py`

**Interfaces:**
- Consumes: nothing
- Produces: complete directory tree, installable package skeleton

- [ ] **Step 1: Write pyproject.toml**

```toml
[project]
name = "of-optimizer"
version = "0.1.0"
description = "LLM-powered iterative optimization agent for OpenFOAM chtMultiRegionSimpleFoam cases"
requires-python = ">=3.10"
dependencies = [
    "langgraph>=0.3",
    "langgraph-checkpoint-sqlite>=2.0",
    "pydantic>=2.0",
    "click>=8.0",
    "jinja2>=3.0",
    "matplotlib>=3.5",
]
[project.optional-dependencies]
mcp = ["fastmcp>=2.0"]
dev = ["pytest>=7.0", "pytest-mock>=3.0"]
[project.scripts]
of-optimizer = "of_optimizer.cli:main"
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"
```

- [ ] **Step 2: Create all `__init__.py` files and subdirectories**

```bash
mkdir -p of_optimizer/engine/nodes
mkdir -p of_optimizer/modules
mkdir -p of_optimizer/analysis/prompts
mkdir -p of_optimizer/state
mkdir -p of_optimizer/report/templates
mkdir -p of_optimizer/mcp
mkdir -p tests
```
Then create empty `__init__.py` in each directory.

- [ ] **Step 3: Write prompt template stubs**

`of_optimizer/analysis/prompts/mesh_analysis.txt`:
```
You are an OpenFOAM mesh quality expert. Analyze the following checkMesh output for a chtMultiRegionSimpleFoam case.

checkMesh output:
{checkmesh_output}

Issues detected:
{issues}

Provide diagnosis and snappyHexMeshDict parameter changes. Reply in JSON:
{"diagnosis": "...", "changes": [{"file": "...", "parameter": "...", "old": ..., "new": ..., "reason": "..."}], "risk": "ä½?ä¸?é«?}
```

`of_optimizer/analysis/prompts/stability_analysis.txt`:
```
You are an OpenFOAM solver stability expert. Analyze the following chtMultiRegionSimpleFoam log for convergence issues.

Solver log excerpt:
{log_excerpt}

Current fvSolution settings:
{fv_solution}

Diagnose the stability problem and suggest fvSolution/fvSchemes parameter changes. Reply in JSON:
{"diagnosis": "...", "changes": [{"file": "...", "parameter": "...", "old": ..., "new": ..., "reason": "..."}], "risk": "ä½?ä¸?é«?}
```

`of_optimizer/analysis/prompts/convergence_analysis.txt`:
```
You are a CFD convergence expert. Analyze whether this chtMultiRegionSimpleFoam simulation has converged.

Residual history:
{residuals}

Continuity errors:
{continuity_errors}

Temperature range per region:
{temperature_ranges}

Is the solution converged? Reply in JSON:
{"converged": true/false, "assessment": "...", "remaining_issues": ["..."]}
```

- [ ] **Step 4: Write report Jinja2 template stub**

`of_optimizer/report/templates/report.html.j2`:
```html
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <title>{{ case_name }} - OpenFOAM Optimization Report</title>
    <style>
        body { font-family: system-ui, sans-serif; max-width: 1200px; margin: 0 auto; padding: 2rem; }
        .card { border: 1px solid #e0e0e0; border-radius: 8px; padding: 1.5rem; margin: 1rem 0; }
        .metrics { display: flex; gap: 1rem; flex-wrap: wrap; }
        .metric { flex: 1; min-width: 200px; }
        .metric-value { font-size: 2rem; font-weight: bold; }
        .improved { color: #22c55e; }
        .degraded { color: #ef4444; }
        .timeline { overflow-x: auto; white-space: nowrap; padding: 1rem 0; }
        .timeline-item { display: inline-block; border: 1px solid #ddd; border-radius: 6px; padding: 0.5rem 1rem; margin: 0 0.5rem; }
        details { margin: 1rem 0; }
    </style>
</head>
<body>
    <h1>{{ case_name }} Optimization Report</h1>
    <p>Solver: {{ solver }} | Run: {{ run_id }} | {{ created_at }}</p>
    <div class="card">
        <h2>Summary</h2>
        <div class="metrics">{% for m in summary_metrics %}<div class="metric"><div class="metric-label">{{ m.label }}</div><div class="metric-value">{{ m.final }} <small>{{ m.change }}</small></div></div>{% endfor %}</div>
    </div>
    <div class="card">
        <h2>Iteration Timeline</h2>
        <div class="timeline">{% for item in timeline %}<div class="timeline-item">{{ item.phase }} #{{ item.seq }}: {{ item.action }}</div>{% endfor %}</div>
    </div>
    <div class="card">
        <h2>Trends</h2>
        {{ trend_svgs | join('\n') }}
    </div>
    <div class="card">
        <h2>Iteration Details</h2>
        {% for iter in iterations %}
        <details><summary>Iteration {{ iter.seq }} â€?{{ iter.phase }}</summary><pre>{{ iter.detail }}</pre></details>
        {% endfor %}
    </div>
    <div class="card">
        <h2>AI Analysis Summary</h2>
        <p>{{ llm_summary }}</p>
    </div>
</body>
</html>
```

- [ ] **Step 5: Verify package installs**

```bash
pip install -e .
```

Expected: package installs without errors.

- [ ] **Step 6: Commit**

```bash
git add pyproject.toml of_optimizer/ tests/
git commit -m "chore: scaffold of-optimizer project structure"
```

---


