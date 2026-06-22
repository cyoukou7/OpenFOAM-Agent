# of-optimizer: 精度对标（Benchmark）场景设计

> 2026-06-22 | 版本 v0.3.0 规划

## 1. 概述

新增"精度对标"场景，将 OpenFOAM 仿真结果与商用工具参考数据进行偏差分析，并通过迭代方式自动调节网格解析度和数值格式，实现精度对齐。

## 2. CLI 接口

### 2.1 独立命令

```bash
of-optimizer benchmark CASE_PATH \
    --ref points.csv \          # 参考数据 CSV
    --metrics T \               # 对比物理量（支持逗号分隔多个）
    --tol 0.02 \                # 相对容差（默认 2%）
    --max-iter 5 \              # 最大迭代轮次
    --auto                      # 自动模式（不询问确认）
```

### 2.2 集成到 optimize pipeline

```bash
of-optimizer optimize CASE_PATH --benchmark --ref points.csv
```

在现有 pipeline 末尾新增 Phase 4，串联执行：
```
precheck → mesh_optimize → stability_optimize → efficiency_optimize → benchmark_optimize → generate_report
```

## 3. 参考数据格式

CSV 文件，每行一个对比点位：

```csv
x, y, z, T_target, tolerance
0.105, 0.004, -0.125, 368.0, 0.02
0.106, 0.008, -0.117, 355.0, 0.01
```

- 前三列为 Cartesian 坐标（单位与 OpenFOAM case 一致）
- `T_target` 为商用工具在该点的标量值
- `tolerance` 为逐点容差（可选，不指定则使用 `--tol` 全局值）
- 支持多列目标值（`T_target`, `Ux_target`, `p_target` 等），列名格式为 `<field>_target`

## 4. 模块架构

```
of_optimizer/
├── modules/
│   └── benchmark.py              # 新增
│       ├── load_ref_csv()        # 读取 CSV → [{x,y,z,T_target,tol}]
│       ├── probe_results()       # 调用 probeLocations functionObject 采样
│       ├── compute_deviation()   # 计算 RMSE / max_err / 达标率
│       └── diagnose_accuracy()   # 分析偏差 → 建议调优动作
├── engine/
│   └── nodes/
│       └── benchmark_optimize.py # 新增：Phase 4 节点（LangGraph）
└── cli.py                        # 新增 benchmark 命令
```

## 5. benchmark_optimize_node 迭代逻辑

```
┌──────────────────────────────────────┐
│  1. 读取 ref.csv → 解析点位和目标值   │
└──────┬───────────────────────────────┘
       ▼
┌──────────────────────────────────────┐
│  2. 运行 Allrun.solver → 生成结果    │
└──────┬───────────────────────────────┘
       ▼
┌──────────────────────────────────────┐
│  3. 通过 probeLocations functionObject│
│     在每个 ref 点位插值采样            │
└──────┬───────────────────────────────┘
       ▼
┌──────────────────────────────────────┐
│  4. 计算偏差：RMSE / max_err / 达标率   │
└──────┬───────────────────────────────┘
       ▼
       ├── 达标？ ─────────────────► 退出（成功）
       ├── 连续 2 轮无改善？ ──────► 退出（最佳努力）
       ▼
┌──────────────────────────────────────┐
│  5. 诊断：偏差最大的点位               │
│     ├ 局部 cell 体积 > 2×区域均值？    │
│     │   → 修改 snappyHexMeshDict      │
│     │   → Allrun.preonly → checkMesh  │
│     │   → 回到步骤 2                  │
│     ├ 全场系统性偏差？                 │
│     │   → 修改 fvSchemes              │
│     │   → 回到步骤 2                  │
│     └ 均不匹配 → 标记"需人工介入" → 退出 │
└──────────────────────────────────────┘
```

## 6. 调优策略

### 6.1 网格解析度（Level 1 优先级）

| 条件 | 动作 | 影响文件 | 重跑 |
|---|---|---|---|
| 偏离点所在 cell 体积 > 该区域均值 × 2 | 对应 surface 的 `level` +1 | `system/snappyHexMeshDict` | Allrun.preonly + Allrun.solver |

区域判定：通过 `cellZones` 或距离最近的 `refinementSurface` 名称确定目标 surface。

### 6.2 数值格式（Level 2 优先级）

| 偏差特征 | 疑似原因 | 调节方案 |
|---|---|---|
| 全场温度偏高 | 扩散过度（upwind） | `divSchemes` upwind → `linearUpwind` |
| 梯度不准确 | 梯度格式精度不足 | `gradSchemes` Gauss linear → `leastSquares` |
| 壁面/界面偏差大 | 非正交修正不足 | `snGradSchemes` limited → `corrected` |

### 6.3 人工介入（Level 3）

| 标记条件 | 输出 |
|---|---|
| Level 1+2 均无法缩小偏差 | 偏差报告 + 建议 |

## 7. 与现有系统的集成

### 7.1 报告增强

`report.html` 新增 Benchmark 段：
- 对比结果表格（每点实际值 vs 目标值 vs 偏差百分比）
- RMSE 趋势图（迭代过程收敛曲线）
- 达标率仪表盘
- 网格修改记录（snappyHexMeshDict 变更）

### 7.2 State.db 扩展

`IterationRecord.phase` 新增 `"benchmark"` 值。
`metric_snapshot` 新增类型：
- `type: "benchmark"`, `name: "rmse"`
- `type: "benchmark"`, `name: "max_error"`
- `type: "benchmark"`, `name: "pass_rate"`

### 7.3 benchmark 命令在 CLI 中

与现有 `stability` / `efficiency` / `mesh` 命令并列，作为只读诊断命令（不修改文件时仅输出报告），带 `--apply` 时自动迭代调优。

## 8. 边界与限制

- **不修改边界条件**：BC 和物性参数的调整属于人工决策范围，不在自动调优内
- **不调整物理模型**：不切换湍流模型、辐射模型等
- **仅支持稳态求解器**：对标假设为 `chtMultiRegionSimpleFoam` 稳态结果
- **依赖 probe 采样**：需要 OpenFOAM 生成的结果场完整可用

## 9. 测试场景

| 案例 | 对标量 | 预期调优 |
|---|---|---|
| cpuCabinet | CPU 表面温度 5 个点位 | 网格润色 + upwind→linearUpwind |
| multiRegionHeaterRadiation | 芯片温度单点 | 辐射相关格式调优 |
