---
name: ascend-triton-optimize
description: Orchestrates a profiling-driven Ascend Triton kernel optimization loop (write → validate → benchmark → profile → analyze → optimize) until performance converges or no further gains are possible. Targets Triton-Ascend (@triton.jit) kernels executed via torch_npu/CANN, using reference implementations, correctness and timing benchmarks, and Ascend-side profiling (e.g. msprof / framework profiler) instead of NCU. Use when the user wants to optimize a Triton kernel on Huawei Ascend, improve NPU kernel performance, or run an Ascend Triton optimization workflow.
---

# Ascend Triton Kernel Optimize

驱动 **生成 → 验证压测 → 评估 → 昇腾 Profiling + 瓶颈分析 → 再优化** 的完整循环，直到 kernel 无优化空间或性能收敛。

> ⚠️ **核心约束（必读）**
>
> 本技能是**编排者（Orchestrator）**，负责驱动整个循环直至满足退出条件。
> **每次子技能（kernel-benchmark / msprof-rep-analyze / triton-ascend-code-gen）调用返回后，
> 必须立刻回到主流程继续执行下一步，绝对不能在子技能返回后停止。**
> 子技能的输出是下一步的输入，不是终点。

---

## 与 CUDA 技能的主要差异

| 维度 | CUDA 技能 | 本技能（Ascend Triton） |
|------|-----------|-------------------------|
| Kernel 形态 | `solution.cu` + `extern "C" void solve(...)` | `solution.py`（或模块内）中 `@triton.jit` 的 Triton kernel + Python launch 封装 |
| 执行栈 | CUDA + PyTorch CUDA | **CANN + torch_npu**（或项目约定的 Ascend 运行时） |
| 硬件抽象 | SM、Shared Mem、L1/L2、Warp | **Cube / Vector、MTE、UB / L1 / L2**、片上内存与搬运流水 |
| 系统级 Profiling | NCU（Nsight Compute） | **`msprof`（MindStudio Profiler CLI）** + **MindStudio Insight** / **`msprof-analyze`**；训练/推理场景可辅以 **`torch_npu.profiler`** |
| 代码生成子技能 | `cuda-code-gen` | **`triton-ascend-code-gen`**（或项目内等价的 Triton 生成/改写技能） |

---

## 执行流程

### 进度追踪

每次循环开始前**在对话中输出**并实时更新如下 checklist：

```
Optimization Loop #N:
- [ ] Step 1: 正确性验证 + 性能压测 (kernel-benchmark)
- [ ] Step 2: 评估退出条件
- [ ] Step 3: 昇腾 Profiling + 瓶颈分析 (msprof-rep-analyze)  ← 仅在 Step 2 判定"继续"时执行
- [ ] Step 4: 实施优化 (triton-ascend-code-gen)  ← 仅在 Step 2 判定"继续"时执行
```

---

### 准备阶段：生成 Reference

**如果用户已提供 reference 文件**：直接使用，跳到"第一版 Kernel"。

**如果用户没有提供 reference**：
1. 根据算法类型在 `kernel/<AlgoName>/` 目录下创建 `<algo_name>_ref.py`
2. Reference 格式（以向量加法为例，**优先使用 `torch_npu`** 与目标运行环境一致）：

```python
"""Reference for: launch_vec_add(A, B, C, N) — tensors on Ascend NPU."""
import torch
import torch_npu  # noqa: F401


def reference(*, A, B, C, N, **kwargs):
    C[:N] = A[:N] + B[:N]
```

规则：
- 文件顶部 docstring 必须写出 launch 函数 / `solve(...)` 的完整签名（含 device 约定）
- 函数名固定为 `reference`，所有参数均为 keyword-only（`*` 后）
- 用 PyTorch tensor 操作实现算法逻辑，结果写入输出 tensor；**dtype / device 与正式 benchmark 一致**
- 接受 `**kwargs` 以忽略额外参数

---

### 第一版 Kernel

**如果用户已提供 Triton kernel 文件**（如 `solution.py` 或项目约定的 `kernels/*.py`）：直接使用，立即进入优化循环 Loop #1。

**如果用户没有提供 kernel 文件**：
1. 读取 reference 文件，提取算法语义（输入/输出 tensor、维度参数、`tl` 可用的块化方式）
2. 调用 **triton-ascend-code-gen 技能**生成第一版 kernel（朴素 `tl.load` / `tl.store` + 单程序块划分，避免过早微优化），保存为：
   - `kernel/<AlgoName>/solution.py`（或与仓库 layout 一致的路径）
3. **对外入口**（如 `solve(...)` 或 `launch_*`）签名必须与 reference docstring 一致；内部 `@triton.jit` kernel 命名清晰、参数可推断
4. **triton-ascend-code-gen 返回后**，立即进入优化循环 Loop #1。

---

### 优化循环（重复执行，直到退出条件满足）

> **编排说明**：Step 1 ~ Step 4 是一个完整的循环体。每个步骤完成后
> **必须立即执行下一步**，不得因为子技能输出了报告就停在当前步骤。
> 整个循环由本技能（ascend-triton-optimize）全程驱动，子技能仅提供信息输入。

---

#### Step 1：正确性验证 + 性能压测

调用 **kernel-benchmark 技能**（或项目内 Ascend 专用 benchmark 脚本），对当前 kernel 执行：
- 正确性验证（与 reference 对比，**注意 fp16/bf16 的 atol/rtol**）
- 性能压测（记录 Average / Median / Min / Max；**含与 reference 或基线的 Speedup**）
- 若仓库已有对比脚本（例如 `benchmark_compare_vs_tutorial.py`），优先复用其计时与 shape 列表，保证与团队基线可比

**kernel-benchmark 返回后**，立即处理结果并决定下一步：

| 结果 | 处理方式 |
|------|---------|
| 正确性验证失败 | 调用 **triton-ascend-code-gen** 修复数值 / 边界 / mask 逻辑 → 修复完成后**重新从 Step 1 开始** |
| 验证通过 | **立即进入 Step 2** |

---

#### Step 2：评估退出条件

基于 Step 1 的 benchmark 结果，评估以下退出条件：

| 条件 | 说明 |
|------|------|
| ① 性能收敛 | 已连续 **2 轮**优化后性能提升 < 2% |

**如果满足退出条件**：退出循环，输出[最终报告](#最终报告)。

**如果不满足退出条件**：在对话中明确说明"未达到退出条件，继续 Step 3"，**立即进入 Step 3**。

---

#### Step 3：昇腾 Profiling + 瓶颈分析

调用 **msprof-rep-analyze 技能**（名称可与仓库一致；职责等价于 CUDA 侧的 `ncu-rep-analyze`），对当前程序 / 算子执行：
- **采集**：使用 **`msprof`** 按 CANN / MindStudio 文档采集（算子 summary、timeline、可选硬件计数器）；或先用 **`torch_npu.profiler`** 快速定位 Python 层与 NPU 事件对应关系
- **分析**：解读报告，输出与 Triton-Ascend 相关的瓶颈归类，例如：
  - **MTE / 搬运_bound**：片上 vs 片外搬运占比高、等待 DMA
  - **Cube / Vector 算力_bound**：计算单元利用率低或指令序列不佳
  - **流水 / 同步_bound**：kernel 内 barrier、不当的 `tl.store` 模式、块划分与 Ascend backend 限制不匹配
  - **编译 / 调度_bound**：过多小 launch、grid 配置与硬件不友好
- 输出 **优化优先级列表（P0 ~ Pn）**，每条建议应能映射到 Triton 源码中的具体改写点（块大小、`num_warps`、`num_stages`、double buffer、`tl.dot` 布局、`BLOCK` 常量等）

**msprof-rep-analyze 返回后**，立即处理结果：

| 结果 | 处理方式 |
|------|---------|
| Profiling 失败 | **立即停止循环**，输出失败原因（驱动 / CANN 版本 / 权限 / 采样开关），等待用户修复环境后重新触发 |
| 成功但无 P0/P1 建议 | 退出循环，输出[最终报告](#最终报告)（无优化空间） |
| 成功且有优化建议 | 提取建议，**立即进入 Step 4** |

> ⚠️ Profiling 失败时：不得静默跳过，不得复用其他算法或轮次的历史报告。
> ⚠️ **严格约束**：必须使用**当前 kernel / 当前二进制对应**的 profiling 产物，禁止复用其他轮次或其他 shape 的报告代替本轮结论。

---

#### Step 4：实施优化

调用 **triton-ascend-code-gen 技能**，基于 Step 3 的优化建议（P0 优先），生成新版 Triton kernel：
- 新文件命名带时间戳，**不覆盖原文件**（与 `cuda-code-gen` 同一时间戳命名约定保持一致）
- 在文件头或模块 docstring 中说明本轮实施的优化项（例如：调整 `BLOCK_M/N/K`、减少 bank 类冲突的访存模式、融合、流水阶段数等）

**triton-ascend-code-gen 返回后**，将新生成的 `.py` 文件路径作为下一轮的当前 kernel，
**立即回到 Step 1**，开始新一轮循环（Loop #N+1）。

---

### 最终报告

满足退出条件后，输出完整优化报告：

```markdown
## Ascend Triton Kernel 优化报告

### 算法
<算法名称>

### Reference 文件
`kernel/<AlgoName>/<algo_name>_ref.py`

### 运行环境
<CANN 版本 / torch_npu 版本 / 芯片型号 SocVersion>

### 优化历程

| 轮次 | Kernel 文件 | Average (ms) | Speedup vs Ref | 主要优化项 |
|------|------------|-------------|----------------|-----------|
| 初版 | solution.py | X.XX | 0.XXx | 朴素实现 |
| #1   | solution_opt_<ts1>.py | X.XX | X.XXx | P0: 块划分与 MTE 友好访存 |
| #2   | solution_opt_<ts2>.py | X.XX | X.XXx | P1: 流水与 double buffer |
| ...  | ... | ... | ... | ... |

### 结论
<退出原因：无优化空间 / 性能收敛>

### 最优 Kernel
`kernel/<AlgoName>/solution_opt_<timestamp>.py`
- Average: X.XX ms
- Speedup: X.XXx vs reference
```

---

## 参数推断规则

| 参数 | 推断方式 |
|------|---------|
| 算法名称 | 从用户描述或 reference 文件名推断 |
| 维度参数默认值 | 与 CUDA 技能一致时可沿用；**Attention 等**以用户给定或仓库 `benchmark` 默认 shape 为准 |
| reference 路径 | 用户提供；否则创建 `kernel/<AlgoName>/<algo_name>_ref.py` |
| kernel 输出路径 | `kernel/<AlgoName>/solution.py`（初版）；后续版本自动带时间戳 |

---

## Triton-Ascend 常见优化方向（供 Step 3/4 对齐）

- **块与 grid**：`BLOCK_*` 与 Ascend 上 Vector/Cube tile 约束对齐；避免过小 tile 导致 launch 与尾块开销过大。
- **访存与 MTE**：合并连续 `tl.load` / `tl.store`；减少非合并或冗余读；合理使用 mask 与边界块。
- **流水**：`num_stages`、`num_warps`（若 backend 支持）与 double-buffer 模式；避免不必要的同步点。
- **算子融合**：在语义允许下融合 elementwise，降低中间 tensor 写回。
- **精度**：fp16/bf16 下注意累加器与 `tl.dot` 的精度选项；与 reference 对齐验证阈值。

---

## 技能依赖与调用规范

本技能编排以下三个子技能。**每次调用子技能后，必须立即处理其返回结果并继续主流程，不得停止。**

| 子技能 | 用途 | 调用完成后的动作 |
|--------|------|----------------|
| `triton-ascend-code-gen` | 生成 / 修复 / 优化 Triton-Ascend kernel | 记录新文件路径，进入下一步 |
| `kernel-benchmark` | 正确性验证 + NPU 性能压测 | 记录 benchmark 数据，进入 Step 2 |
| `msprof-rep-analyze` | msprof（及关联工具）采集 + 解读 + 输出优化建议 | 提取优化建议，**立即进入 Step 4** |

> **常见中断陷阱**：`msprof-rep-analyze` 会输出格式化的分析报告。
> 这个报告是给 Step 4 (`triton-ascend-code-gen`) 使用的输入，**不是优化循环的终点**。
> 收到分析报告后必须立即执行 Step 4 实施优化，不得等待用户指令。
