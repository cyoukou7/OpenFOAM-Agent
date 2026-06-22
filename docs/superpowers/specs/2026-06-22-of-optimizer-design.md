# of-optimizer: OpenFOAM 迭代优化 Agent 设计文档

> **状态**: 设计阶段 | **日期**: 2026-06-22 | **求解器**: chtMultiRegionSimpleFoam

## 1. 概述

### 1.1 目标

创建一个基于 LLM 的 OpenFOAM Agent（`of-optimizer`），对**已有的** OpenFOAM 前处理项目进行迭代优化。与 Foam-Agent / MetaOpenFOAM 从零创建案例不同，本 Agent 工作在已有案例基础上，专注于：

1. 前处理设置检查
2. 网格质量迭代优化
3. 求解稳定性迭代优化
4. 求解效率迭代优化
5. 自动化后处理
6. 每轮迭代记录过程，最终输出 HTML 迭代报告

### 1.2 核心设计决策

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 架构 | Python + LangGraph 线性图 | 原生 interrupt() 确认、checkpoint 持久化、tracing |
| 求解器范围 | chtMultiRegionSimpleFoam | 专注复杂多区域共轭传热场景 |
| 迭代模式 | 混合（auto + confirm） | 网格重构等关键决策需用户确认 |
| OMO 角色 | 可选 MCP 前端 | 不依赖 OMO 运行核心优化 |
| 状态持久化 | LangGraph SqliteSaver + 自有 SQLite | 图级 checkpoint 自动管理 + 迭代指标查询 |
| LLM 调用策略 | 按需调用（正则优先） | 减少 token 消耗，正则处理确定性诊断 |
| 报告引擎 | Jinja2 + matplotlib | 单文件 HTML，可离线查看 |

### 1.3 参考工作

| 项目 | 架构 | 与我们的差异 |
|------|------|-------------|
| Foam-Agent (NeurIPS 2025) | LangGraph 4-Agent + MCP | 从零创建案例；我们是优化已有案例 |
| MetaOpenFOAM (已迁移 sim-cli) | MetaGPT 多角色 + RAG | 同样创建案例；我们不创建 |
| AutoFOAM-Lite | 轻量脚本 Agent | 自然语言→收敛案例；我们是迭代优化 |

---

## 2. 架构设计

### 2.1 整体架构

```
of-optimizer/
├── of_optimizer/                    # Python package
│   ├── __init__.py
│   ├── cli.py                       # CLI 入口 (click 框架)
│   │
│   ├── engine/                      # LangGraph 编排层
│   │   ├── __init__.py
│   │   ├── graph.py                 # StateGraph 定义: 6 节点 + 线性边
│   │   ├── state.py                 # OptimizationState (TypedDict)
│   │   └── nodes/                   # 每个 Phase 是一个节点函数
│   │       ├── __init__.py
│   │       ├── precheck.py          # Phase 0: 案例验证 + 备份
│   │       ├── mesh_optimize.py     # Phase 1: 网格迭代 (含 interrupt)
│   │       ├── stability_optimize.py# Phase 2: 稳定性迭代 (含 interrupt)
│   │       ├── efficiency_optimize.py# Phase 3: 效率迭代
│   │       ├── convergence_verify.py# Phase 4: 收敛验证
│   │       └── generate_report.py   # Phase 5: 报告生成
│   │
│   ├── modules/                     # 四大优化模块 (节点调用)
│   │   ├── __init__.py
│   │   ├── mesh.py                  # checkMesh 解析 + snappyHexMesh 调参
│   │   ├── stability.py             # fvSolution (relaxationFactors, nCorrectors)
│   │   ├── efficiency.py            # decomposePar 配比, writeInterval 调整
│   │   └── postprocess.py           # foamLog 解析, 残差/温度曲线提取
│   │
│   ├── analysis/                    # LLM 智能分析层
│   │   ├── __init__.py
│   │   ├── client.py                # LLM SDK 封装, 按需调用
│   │   ├── prompts/                 # Prompt 模板
│   │   │   ├── mesh_analysis.txt
│   │   │   ├── stability_analysis.txt
│   │   │   └── convergence_analysis.txt
│   │   └── parser.py                # LLM 响应解析 → 结构化 Actions
│   │
│   ├── state/                       # 迭代指标存储 (报告数据源)
│   │   ├── __init__.py
│   │   ├── db.py                    # SQLite: iteration + metric_snapshot + config_snapshot
│   │   └── models.py                # Pydantic 数据模型
│   │
│   ├── report/                      # HTML 报告生成
│   │   ├── __init__.py
│   │   ├── builder.py               # 从 DB 读取迭代数据 → 组装报告数据
│   │   ├── templates/
│   │   │   └── report.html.j2       # Jinja2 模板
│   │   └── charts.py                # matplotlib 图表生成
│   │
│   └── mcp/                         # MCP Server (可选入口)
│       ├── __init__.py
│       ├── server.py                # FastMCP server
│       └── tools.py                 # check_case, start_optimize, get_status, get_report
│
├── tests/                           # pytest 测试套件
│   ├── test_mesh.py
│   ├── test_stability.py
│   ├── test_graph.py                # LangGraph 节点 + checkpoint 测试
│   └── ...
│
├── pyproject.toml
└── README.md
```

### 2.2 LangGraph 图结构

```
                    ┌──────────┐
                    │  START   │
                    └────┬─────┘
                         ▼
                 ┌──────────────┐
                 │  precheck    │  Phase 0: 验证 case + 备份
                 └──────┬───────┘
                        ▼
                 ┌──────────────┐
                 │mesh_optimize │  Phase 1: 网格迭代 (interrupt P0/P1)
                 └──────┬───────┘
                        ▼
                 ┌──────────────────┐
                 │stability_optimize│  Phase 2: 稳定性迭代 (interrupt 连续失败)
                 └──────┬───────────┘
                        ▼
                 ┌───────────────────┐
                 │efficiency_optimize│  Phase 3: 效率迭代
                 └──────┬────────────┘
                        ▼
                 ┌────────────────┐
                 │convergence_verify│ Phase 4: 收敛验证
                 └──────┬──────────┘
                        ▼
                 ┌──────────────┐
                 │generate_report│ Phase 5: 报告生成
                 └──────┬───────┘
                        ▼
                    ┌──────┐
                    │ END  │
                    └──────┘

Checkpointer: SqliteSaver (每次节点输出自动 checkpoint)
Interrupt:    interrupt_before=["mesh_optimize"] 或节点内按需 interrupt()
```

### 2.3 数据流（物理层）

```
CLI / MCP
  │
  ▼
engine/graph.py (StateGraph[OptimizationState])
  │  State: {case_path, phase, metrics, pending_confirmations, analysis_results}
  │  SqliteSaver ◄── .optimize/checkpoints.db (LangGraph 自动)
  │
  ├──► nodes/mesh_optimize.py
  │      ├── modules/mesh.py ──► bash(checkMesh)
  │      ├── analysis/client.py ──► LLM API (P1 时)
  │      └── state/db.py ──► .optimize/state.db (指标快照, 供报告查询)
  │
  ├──► nodes/stability_optimize.py
  │      ├── modules/stability.py ──► bash(chtMultiRegionSimpleFoam)
  │      ├── analysis/client.py ──► LLM API (正则未命中时)
  │      └── state/db.py ──► .optimize/state.db
  │
  └──► nodes/generate_report.py
         └── report/builder.py ──► .optimize/report.html
```

### 2.4 分层职责

| 层 | 职责 | 依赖 |
|----|------|------|
| CLI | 参数解析、用户交互、确认响应 | engine.graph |
| Engine (LangGraph) | 图执行、checkpoint 管理、interrupt 暂停/恢复 | LangGraph, SqliteSaver |
| Nodes | 各 Phase 业务逻辑，调用 modules + analysis | modules.*, analysis.* |
| Modules | OpenFOAM 命令执行、输出解析、参数修改 | bash(OF tools) |
| Analysis | LLM 调用、Prompt 管理、响应解析 | LLM SDK |
| State (自有) | 迭代指标、配置快照存储（供报告查询） | SQLite |
| Report | 数据组装、图表生成、HTML 渲染 | Jinja2, matplotlib |
| MCP | 工具暴露、OMO/外部客户端接入 | engine, state, report |

---

## 3. 核心模块设计

### 3.1 Mesh 优化模块 (`modules/mesh.py`)

**chtMultiRegionSimpleFoam 特殊处理**：多区域网格（fluid + solid），耦合边界需一致。

**数据结构**：

```python
class MeshMetrics(BaseModel):
    overall: dict       # {nCells, maxNonOrthogonality, maxSkewness, maxAspectRatio}
    regions: dict       # {"fluid/": {...}, "solid/": {...}}
    boundaries: dict    # {nFaces, patchType, coupledPatches}
    issues: list[str]   # checkMesh 输出的 "***" 行
```

**优化优先级策略**：

| 优先级 | 条件 | 动作 | 确认模式 |
|--------|------|------|---------|
| P0 致命 | maxSkewness > 4 | 停止优化，输出报告，要求手动修复 | **强制确认** |
| P1 严重 | maxNonOrtho > 70 | LLM 分析 → snappyHexMesh 参数建议 → 展示 diff | **需确认** |
| P2 警告 | maxNonOrtho 60-70 | 自动调 snappyHexMeshDict 平滑参数 | 自动 |
| P3 优化 | maxAspectRatio > 100 | 自动调 refinementSurfaces level | 自动 |

**混合模式确认流程**：P1 及以上 → LLM 生成建议 → CLI 展示 diff → 用户确认 → 执行/跳过。

### 3.2 求解稳定性模块 (`modules/stability.py`)

**chtMultiRegionSimpleFoam 关键参数**：

```
fvSolution 调优目标:
  relaxationFactors:
    fluid: {p: 0.3, U: 0.7, h: 0.5, k: 0.7, epsilon: 0.7}
    solid: {h: 0.7}                    # 固体域仅温度方程
  SIMPLE:
    nNonOrthogonalCorrectors: 0→1→2   (随非正交性递增)
    pRefCell / pRefValue

fvSchemes 调整:
  divSchemes: upwind → linearUpwind   (精度提升)
  laplacianSchemes: corrected → limited 0.333 (非正交处理)
```

**稳定性诊断规则（正则优先，无需 LLM）**：

| 日志模式 | 诊断 | 自动动作 |
|----------|------|---------|
| `"Continuity error"` 震荡 | 压力松弛过大 | p_relax × 0.8 |
| `"Maximum number of iterations exceeded"` | 线性求解器不收敛 | nCorrectors + 1 |
| `"bounding h"` 频繁 | 温度松弛不足 | h_relax × 0.8 或限制源项 |
| 残差首步即不降 | 非正交修正不足 | nNonOrthogonalCorrectors + 1 |
| 以上均不匹配 | 未知原因 | 调 LLM 分析 log 全文 |

**自动调参安全上限**：

```python
AUTO_LIMITS = {
    "p_relax":      (0.01, 0.5),
    "U_relax":      (0.1,  0.9),
    "h_relax":      (0.1,  1.0),
    "nCorrectors":  (0,    3),
    "nNonOrthogonalCorrectors": (0, 3),
}
```

所有自动修改不超过原始值的 50%，防止调飞。

### 3.3 求解效率模块 (`modules/efficiency.py`)

**优化维度**：

- `decomposePar`：method (scotch/hierarchical)，nProcs 调整
- `writeInterval` / `writeFormat`：I/O 开销优化
- `fvSolution` 中求解器 tolerance 微调

### 3.4 后处理模块 (`modules/postprocess.py`)

- `foamLog` 解析：残差 history、Courant number、continuity errors
- `chtMultiRegion` 特有：各区域温度范围、壁面热通量
- 生成 matplolib 趋势图数据

---

## 4. 状态存储

### 4.1 两层存储设计

LangGraph SqliteSaver 负责**图级 checkpoint**（状态恢复），自有 SQLite 负责**业务指标**（报告数据源）。

```
.optimize/
├── checkpoints.db      # LangGraph SqliteSaver: 每个节点的 state snapshot
│                       #   → resume 时自动恢复到中断点
│
├── state.db            # 自有 SQLite: 结构化迭代指标 + 配置快照
│                       #   → 报告生成时的 SQL 查询数据源
│
├── backups/            # 原始配置备份
│   ├── 001_original/
│   └── 002_post_mesh/
│
└── report.html         # 最终报告
```

### 4.2 自有 SQLite Schema（报告数据源）

提供时间序列查询，供 `report/builder.py` 生成趋势图：

```sql
CREATE TABLE iteration (
    id           TEXT PRIMARY KEY,
    run_id       TEXT,
    seq          INTEGER NOT NULL,
    phase        TEXT NOT NULL,    -- mesh | stability | efficiency | verification
    metrics_json TEXT,             -- 本轮指标概要
    llm_analysis TEXT,
    actions_json TEXT,
    success      BOOLEAN,
    created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE metric_snapshot (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    iteration_id TEXT REFERENCES iteration(id),
    type         TEXT NOT NULL,    -- mesh | residual | timing
    region       TEXT,             -- fluid | solid
    name         TEXT NOT NULL,    -- maxNonOrtho | p_residual | per_iter_time
    value        REAL NOT NULL
);

CREATE TABLE config_snapshot (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    iteration_id TEXT REFERENCES iteration(id),
    file_path    TEXT NOT NULL,
    original     TEXT,
    modified     TEXT
);
```

### 4.3 恢复机制

```bash
of-optimizer resume /case
  → LangGraph 从 checkpoints.db 自动恢复到最后一个 checkpoint
  → 图从中断节点的下一步继续执行
  → 用户确认状态也保存在 checkpoint 中
```

**LangGraph 的优势**：`resume` 从之前的 "半天实现" 变为**一行 `checkpointer.get_tuple(config)` + `graph.invoke(None, config)`**，状态无缝恢复，用户确认也在 checkpoint 中。

---

## 5. LLM 分析层

### 5.1 调用策略

LLM 仅在正则/启发式规则无法处理的非确定性问题时调用：

| 触发条件 | 预估调用次数/完整优化 |
|----------|---------------------|
| checkMesh 有 P1 告警（需要参数建议） | 2-3 次 |
| log 诊断正则未命中任何规则 | 1-2 次 |
| 连续 3 轮迭代无改善（策略决策） | 1 次 |
| 最终报告文字总结 | 1 次 |

**总计预估：5-7 次 LLM 调用 / 完整优化**（大部分迭代由正则规则驱动）。

### 5.2 上下文管理

每次 LLM 调用仅传最小必要上下文：
- 当前迭代的目标指标值
- 上一轮决策和结果
- 相关的 OpenFOAM 输出片段（截断至关键部分）
- 不传历史所有迭代的完整数据

### 5.3 Prompt 结构

```python
# mesh_analysis.txt 示例
"""
你是一个 OpenFOAM 网格质量专家。以下是 chtMultiRegionSimpleFoam 案例的 checkMesh 输出：

{checkmesh_output}

当前问题：
{issues}

请分析问题原因，并给出 snappyHexMeshDict 的参数修改建议。
回复格式：JSON
{
  "diagnosis": "问题诊断",
  "changes": [
    {"file": "system/snappyHexMeshDict", "parameter": "castellatedMeshControls.maxGlobalCells", "old": 2000000, "new": 4000000, "reason": "..."}
  ],
  "risk": "低/中/高"
}
"""
```

---

## 6. 执行流程

### 6.1 LangGraph 节点定义

```python
# engine/graph.py

class OptimizationState(TypedDict):
    case_path: str
    solver: str
    phase: str
    seq: int
    max_iter: int
    confirm: bool                     # True = 混合模式
    metrics: dict                     # 当前阶段指标
    pending_confirmations: list[dict] # 等待用户确认的操作
    analysis_results: dict            # LLM 分析结果
    completed: bool

graph = StateGraph(OptimizationState)

graph.add_node("precheck", precheck_node)
graph.add_node("mesh_optimize", mesh_optimize_node)       # 内部含 while 循环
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

checkpointer = SqliteSaver.from_conn_string(".optimize/checkpoints.db")

app = graph.compile(
    checkpointer=checkpointer,
    interrupt_before=["mesh_optimize"]  # 网格阶段前自动暂停, 等待确认
)
```

### 6.2 节点内部逻辑（以 mesh_optimize 为例）

```python
# engine/nodes/mesh_optimize.py

def mesh_optimize_node(state: OptimizationState) -> OptimizationState:
    while state["seq"] < state["max_iter"]:
        metrics = mesh.check(state["case_path"])

        if metrics.has_p0_issue():          # P0: 致命
            state["pending_confirmations"] = [{
                "type": "fatal",
                "message": f"maxSkewness={metrics.max_skewness}, 需手动修复"
            }]
            raise NodeInterrupt("Fatal mesh issue")  # 暂停, 保存 checkpoint

        if metrics.has_p1_issue() and state["confirm"]:  # P1 + 混合模式
            suggestion = analysis.llm_analyze_mesh(metrics)
            state["pending_confirmations"] = [{
                "type": "confirm",
                "diff": suggestion.diff,
                "risk": suggestion.risk
            }]
            raise NodeInterrupt("P1 mesh issue, confirm needed")  # 等待用户

        elif metrics.has_p2_issue():        # P2/P3: 自动
            mesh.auto_fix(metrics)

        else:
            break  # 网格达标

        state["seq"] += 1
        state_own.db.record_iteration(state, metrics)  # 写入自有 SQLite

    return state
```

### 6.3 混合模式确认流程（LangGraph interrupt）

```
用户运行: of-optimizer optimize /case --confirm

1. graph.invoke(initial_state) → 执行 precheck → 到达 mesh_optimize
2. interrupt_before 触发 → 图暂停, checkpoint 保存
3. 节点内检测到 P1 → LLM 分析 → NodeInterrupt("确认以下修改?")
4. CLI 展示 diff → 用户输入 y/n
5. CLI 更新 state["confirmed_actions"] → graph.invoke(None, config)
6. 图从 checkpoint 恢复 → 继续执行剩余节点
```

**关键优势**：`interrupt()` 将 "混合模式确认" 从复杂的手动状态管理变为 LangGraph 原生能力。确认状态持久化在 checkpoint 中，resume 时无需重新确认。

### 6.4 循环终止条件

- 节点内部 `seq >= max_iter`
- Phase 2/4 连续 3 轮收敛（残差 < 1e-4 且单调下降）
- Phase 1 连续 3 轮无改善
- 用户手动停止（Ctrl+C → LangGraph checkpoint 自动保存）
- 图执行完所有节点 → END

---

## 7. CLI 接口

| 命令 | 功能 |
|------|------|
| `of-optimizer check /case` | 前处理检查 + checkMesh |
| `of-optimizer mesh /case` | 仅网格优化 |
| `of-optimizer stability /case` | 仅稳定性优化 |
| `of-optimizer efficiency /case` | 仅效率优化 |
| `of-optimizer optimize /case` | 完整优化流程 |
| `of-optimizer report /case` | 生成 HTML 报告 |
| `of-optimizer resume /case` | 恢复中断的优化 |

**optimize 参数**：

```
--target "nonOrtho<65, eff+20%"   # 多目标
--max-iter 10                     # 最大迭代轮次
--confirm                         # 混合模式（关键决策需确认）
--auto                            # 全自动模式
```

---

## 8. MCP 集成（可选 OMO 入口）

### 8.1 MCP Tools

```python
@server.tool()
def check_case(case_path: str) -> dict:
    """检查案例前处理和网格质量"""
    ...

@server.tool()
def start_optimize(case_path: str, target: dict = None,
                   max_iter: int = 10, auto: bool = False) -> str:
    """启动后台优化，返回 run_id"""
    ...

@server.tool()
def get_status(run_id: str) -> dict:
    """查询优化进度"""
    ...

@server.tool()
def get_report(run_id: str) -> str:
    """获取 HTML 报告路径"""
    ...
```

### 8.2 OMO 交互方式

```
# 触发路由（沿用现有 openfoam-agent skill 的关键词）
用户: "检查 /cases/cht001"      → OMO → check_case("/cases/cht001")
用户: "优化 /cases/cht001"      → OMO → start_optimize → 返回 run_id
用户: "进度?"                  → OMO → get_status(run_id)
用户: "报告"                   → OMO → get_report(run_id) → 展示 HTML
```

OMO 作为薄 MCP 客户端，不承载优化循环逻辑。优化循环在 Python 引擎中独立运行。

---

## 9. HTML 报告设计

### 9.1 报告结构

```
report.html (单文件, 内嵌 CSS + SVG)
├── 顶部摘要卡片
│   ├── 案例名称 + 求解器 + 运行时间
│   ├── 最终指标 vs 初始指标 + 变化趋势 (↑/↓)
│   └── 迭代概览: 几轮 mesh + 几轮 stability + 几轮 efficiency
│
├── 迭代时间线 (横向滚动)
│   └── 每轮: 阶段图标 + 主要操作 + 关键指标变化
│
├── 指标趋势图 (matplotlib SVG)
│   ├── 非正交性变化曲线
│   ├── 残差收敛曲线
│   └── 每步时间变化曲线
│
├── 每轮迭代详情 (折叠展开)
│   ├── checkMesh 输出摘要
│   ├── 修改的配置 diff
│   └── LLM 分析 (如有)
│
└── LLM 总结文字 (~300字中文)
```

### 9.2 技术实现

- **模板引擎**: Jinja2
- **图表**: matplotlib 生产 SVG，内嵌 HTML
- **样式**: 内联 CSS（单文件可离线查看）
- **输出位置**: `{case_path}/.optimize/report.html`

---

## 10. 测试策略

| 层级 | 覆盖范围 | 工具 |
|------|---------|------|
| 单元测试 | checkMesh 解析、log 正则、Pydantic 模型、SQLite CRUD | pytest |
| 集成测试 | mesh.check→analysis→apply 完整链路（mock LLM 响应） | pytest + unittest.mock |
| 端到端测试 | 真实 OpenFOAM tutorial（chtMultiRegionSimpleFoam/shellAndTubeHeatExchanger） | 手动 / CI |
| MCP 测试 | MCP tool 调用往返 | pytest + MCP 测试客户端 |

---

## 11. 与 Foam-Agent / MetaOpenFOAM 的差异化定位

| 维度 | Foam-Agent | MetaOpenFOAM | **of-optimizer（本项目）** |
|------|-----------|-------------|-------------------------|
| 输入 | 自然语言需求 → 创建案例 | 自然语言需求 → 创建案例 | **已有案例路径** |
| 核心流程 | 4-Agent 生成配置文件 | MetaGPT 角色协作生成配置 | **迭代优化已有配置** |
| 创新点 | RAG + 层次检索 | Role-based 协作 | **智能诊断 + 混合模式 + 过程可追溯** |
| 部署 | MCP Server | 独立 Python 包 | Pip 包 + 可选 MCP |
| HPC 适配 | 支持 job 提交 | 未明确 | CLI 直接可用 |
| OMO | 直接集成 | 不涉及 | **可选 MCP 前端** |

---

## 12. 技术栈

| 组件 | 技术 | 版本要求 |
|------|------|---------|
| 语言 | Python | ≥ 3.10 |
| CLI | click | ≥ 8.0 |
| 图编排 | LangGraph + langgraph-checkpoint-sqlite | ≥ 0.3 |
| 数据模型 | Pydantic | ≥ 2.0 |
| LLM SDK | anthropic (OpenAI compatible) | - |
| 状态 (指标) | SQLite (stdlib) | - |
| 模板 | Jinja2 | ≥ 3.0 |
| 图表 | matplotlib | ≥ 3.5 |
| MCP Server | FastMCP | ≥ 2.0 |
| 测试 | pytest + langgraph-testing | ≥ 7.0 |
| 包管理 | uv / pip | - |

---

## 13. 安装与分发

### 13.1 pip 安装（推荐）

```bash
# PyPI 发布后
pip install of-optimizer

# 或从源代码
pip install git+https://github.com/xxx/of-optimizer.git
```

前提：机器上已安装 OpenFOAM 并 source 了 bashrc。

```bash
export ANTHROPIC_API_KEY="sk-..."
of-optimizer check /path/to/my-cht-case
of-optimizer optimize /path/to/my-cht-case --max-iter 10 --confirm
open /path/to/my-cht-case/.optimize/report.html
```

### 13.2 Docker（一键环境，无需宿主机装 OpenFOAM）

```dockerfile
FROM openfoam/openfoam10-paraview56
RUN pip install of-optimizer
ENTRYPOINT ["of-optimizer"]
```

```bash
docker run -v /path/to/case:/case of-optimizer optimize /case
```

### 13.3 pyproject.toml 入口点

```toml
[project.scripts]
of-optimizer = "of_optimizer.cli:main"

[project.optional-dependencies]
mcp = ["fastmcp>=2.0"]
```

### 13.4 用户接入 OMO（可选）

无需额外安装。任何 MCP 客户端（OMO、Claude Code、Cursor、Windsurf）均可通过 MCP 配置接入：

```json
{
  "mcpServers": {
    "of-optimizer": {
      "command": "of-optimizer",
      "args": ["mcp-serve"]
    }
  }
}
```
