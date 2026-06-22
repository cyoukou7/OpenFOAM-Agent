# of-optimizer 安装与使用说明

## 环境要求

| 依赖 | 版本 |
|---|---|
| Python | ≥ 3.10 |
| OpenFOAM | v2412 (推荐) 或 v2312/v2212 |
| 操作系统 | Linux / WSL2 (Ubuntu) |

## 快速安装

```bash
# 1. 克隆仓库
git clone https://github.com/your-org/of-optimizer.git
cd of-optimizer

# 2. 安装（开发模式，代码改动即时生效）
pip install -e .

# 如果 Python 环境是 externally-managed（Ubuntu 24.04+），加 --break-system-packages：
pip install --break-system-packages -e .

# 3. （可选）安装 MCP 服务器支持
pip install -e ".[mcp]"
```

## 验证安装

```bash
# 查看帮助
python -m of_optimizer.cli --help

# 输出应为：
#   check       检查网格质量
#   mesh        网格自动修复
#   stability   求解器稳定性分析
#   efficiency  效率分析
#   optimize    全流程迭代优化
#   report      生成 HTML 报告
#   resume      恢复中断的优化
#   mcp-serve   启动 MCP 服务器
```

## 案例准备

`of-optimizer` 通过以下脚本与案例交互，**不会直接调用 OpenFOAM 命令**：

| 脚本 | 用途 | 必须提供 |
|---|---|---|
| `Allrun.preonly` | 网格生成（blockMesh → snappyHexMesh → splitMeshRegions） | ✅ |
| `Allrun.solver` | 求解 + 后处理（求解器运行 + 结果重建） | ✅ |
| `Allclean` | 清理求解结果 | 推荐 |
| `Allrun` | 完整流程（Allrun.preonly + Allrun.solver） | 可选 |

脚本模板参考项目中的 `cpuCabinet` 案例。

## 使用示例

```bash
# 进入案例目录
cd /path/to/your/case

# 1. 网格质量检查（只读，不修改文件）
python -m of_optimizer.cli check .

# 2. 稳定性分析（基于已有求解日志）
python -m of_optimizer.cli stability . --log-file log.chtMultiRegionSimpleFoam

# 3. 全流程迭代优化（自动备份 → 诊断 → 调优 → 报告）
python -m of_optimizer.cli optimize . --max-iter 3 --auto

# 4. 查看报告
python -m of_optimizer.cli report .
# → 报告生成在 .optimize/report.html

# 5. 如果优化中断，恢复继续
python -m of_optimizer.cli resume .
```

## 多区域案例注意事项

- 每个区域的 `fvSolution` / `fvSchemes` 必须放在 `system/<regionName>/` 下
- `constant/regionProperties` 必须正确定义 fluid/solid 区域
- `Allrun.preonly` 中需包含 `splitMeshRegions -cellZones -overwrite`

## 文件保护

所有修改前自动备份至 `.optimize/backups/<timestamp>/`：

```
case/
├── .optimize/
│   ├── backups/
│   │   ├── 000_original/        # 首次运行时的原始 system/ 文件
│   │   └── 20250622_160356/     # 每次修改前的快照
│   ├── state.db                 # 迭代记录（SQLite）
│   ├── checkpoints.db           # LangGraph 断点
│   └── report.html              # 优化报告
```

恢复原始配置：
```bash
cp .optimize/backups/000_original/system/domain0/fvSolution system/domain0/fvSolution
```

## 常见问题

**Q: `pip install -e .` 报 `externally-managed-environment`**
```bash
pip install --break-system-packages -e .
# 或使用虚拟环境
python3 -m venv venv && source venv/bin/activate && pip install -e .
```

**Q: OpenFOAM 命令找不到**
`of-optimizer` 自动检测 `/usr/lib/openfoam/*/etc/bashrc` 并 source。如果 OpenFOAM 安装在其他路径，设置环境变量：
```bash
export WM_PROJECT_DIR=/opt/openfoam2412
```

**Q: 报 `decomposePar` 失败（scotch 方法不可用）**
将 `system/decomposeParDict` 中的 `method scotch;` 改为 `method simple;`
