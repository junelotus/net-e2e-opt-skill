---
name: cuda-ascend-triton-tuning
description: >-
  Guides Triton (or similar DSL) kernel porting from NVIDIA CUDA-style layouts to
  Huawei Ascend: AICore-aligned grid, block pointers, dtype chains, decoupled
  tiles, cheap vs expensive regions, and device-specific launch keys. Use when
  comparing SM-oriented 2D grids to NPU core-oriented 1D grids, tuning
  make_block_ptr / tile sizes, CANN extras, or numerical parity (mask sentinel,
  scale) across devices.
---

# CUDA 风格 Triton 与昇腾（Ascend）内核调优技能

本技能给出**与具体仓库、文件名无关**的调优原则：在 **NVIDIA CUDA** 上常见、面向 **SM / warp** 的 **二维 grid + 指针掩码 + 全宽累加** 写法，迁到 **华为昇腾** 时，应在 **Launch 拓扑、访存抽象、精度链、分块与循环深度、设备专属 launch 选项** 上重新对齐硬件，而不是仅平移源码结构。后文 **「泛化优化手段」** 适用于一切 **沿某一维累加 / 掩码 / 规则分块** 的高带宽内核（如大块 GEMM、带 mask 的乘加、局部归约、分段 scan 等）。

---

## 何时启用本技能

- 用户在 **昇腾 NPU** 上用 **Triton**（或同类 DSL）实现或优化 **从 CUDA 迁出的计算密集内核**。
- 用户需要 **对比两套实现**：**CUDA 式并行**（二维 `program_id`、warp/SM 友好）与 **昇腾式并行**（AICore 数、块指针、Cube/Vector）。
- 用户提到 **AICore 数量、`tl.make_block_ptr`、`tl.multiple_of`、Cube/Vector** 与 **warp、`BLOCK_S` / `BLOCK_M`×`BLOCK_N`**、或 **CANN / triton-ascend** 等差异。

---

## 背景与工程实践（泛化摘要）

1. **生成与落地**  
   可用 KernelGen 等工具从描述生成初版 **Torch + Triton**；落地后需在 **目标设备** 上单独验证 **精度与性能**，并处理 **CI 是否默认拉起 NPU**（`torch_npu` 初始化慢、首算子阻塞等问题）。建议对重型 NPU 测试使用 **环境变量门控**（例如 `*_TEST_NPU=1`），默认 skip。

2. **精度对拍**  
   - **掩码哨兵**：有的内核在「禁止参与归约」的位置使用 **有限大负数（如 -1e6）** 而非 **`-inf`**，参考实现必须与内核一致，否则出现假失败。  
   - **缩放与归一化**：显式 **标量因子**（如 `1/sqrt(d)` 或与融合算子约定的 scale）须在参考与内核间 **同一约定**。

3. **仓库中的文件（可选）**  
   某工作区可能包含若干 **`*_triton.py` / `*_opt.py` / eager 参考 / pytest·benchmark`**；技能正文**不绑定**具体文件名，以 **模式** 为准。

---

## 泛化优化手段（适用于更广内核）

以下模式适用于具备 **「沿某一维累加 / 掩码 / 分块」** 的 Triton、CUDA、昇腾或其它加速器内核（例如带 mask 的 GEMM、局部归约、单调或半平面可分 stencil、分段 scan）。

### A. 计算域拆分：廉价段（cheap）与昂贵段（expensive）

- **思想**：先识别 **整段上条件已处处为真**（或处处为假）的子区间，再单独处理 **必须用逐块/逐元逻辑才能正确** 的窄子区间。两段可用 **不同循环边界、`tl.constexpr` 阶段变量、或两个特化 kernel** 表达，避免在全长循环里每一步都走同一套分支。
- **典型实例（下三角类单调掩码）**：第一段只扫 **列下标严格小于当前输出块左边界** 的累加维，数学上 **无需** 对每块得分施加「行 vs 列」稠密掩码；第二段只扫 **对角窄带**，才施加哨兵掩码。等价于把 **`where`/比较** 从「全程」缩到「必要区间」。
- **迁移到其它问题**：  
  - **稀疏 / 分段**：先处理「完全在有效索引范围内」的大块，再处理边界 tile。  
  - **融合 layernorm + GEMM**：先处理「统计量已稳定」的中间块与「需边界修正」的尾块。  
  - **任意 mask**：若存在 **单调性** 或 **半平面可分** 结构，优先用 **区间拆分** 代替 **每步全量 mask**。
- **Agent 行动**：写内核前画出 **(条件, 区间)** 真值表；能拆成 **无分支大循环 + 短掩码循环** 的，不要合并成一条长循环。

### B. 累加维与输出维解耦：独立 tile 尺寸控制循环深度

- **思想**：沿 **输出 / 并行轴** 的 tile 大小（记为 `M`）与沿 **累加 / 归约轴** 的 tile 大小（记为 `N`）**不必相等**。内层迭代次数约为 **`cdiv(累加轴总长, N)`**；累加轴变长时，**增大 `N`** 可直接降低循环深度，而不必同比例增大输出 tile。
- **适用**：batched GEMM 的 K 维、沿长轴分块的向量点积、多通道卷积的累加维、以及一切 **「外并行 + 内累加」** 结构。
- **Agent 行动**：性能曲线除 **ms** 外，同时记录 **`cdiv(轴长, tile)`** 与 **每核/每 SM 分摊的 tile 数**；若 ms 随轴长近似线性爬升且 **块数同步增长**，优先怀疑 **累加维 tile 过小** 而非单纯「算力不够」。

### C. Launch 拓扑与硬件调度模型对齐（跨厂商）

- **思想**：**grid 维度与 `program_id` 语义** 应匹配目标设备的 **物理并行度**（SM、AICore、subgroup 等），而不是沿用「在另一厂商上曾有效」的二维习惯。
- **适用**：任何 **多 program** 的 kernel；从 CUDA 迁到昇腾、或从 GPU 迁到 NPU 时 **必须重评** grid，而非只改 `BLOCK_*` 常数。
- **Agent 行动**：在目标设备文档中确认 **推荐的一维/二维 launch** 与 **核内 second-level 并行**；对比 **「设备核数一维 + 核内 for stride」** 与 **「沿用原 CUDA 二维 grid」** 两条路径。

### D. 访存抽象层级：块指针 / tiled load vs 指针 + 逐元 mask

- **思想**：**`make_block_ptr` 类 API**（或等价 **tiled shared / vector 宽 load**）向编译器声明 **对齐、形状与步进**，利于 **合并访存与流水**；**手工指针 + `mask`** 灵活但 **对 Cube/Vector 或合并宽度的提示弱**，长循环下指令与地址计算占比上升。
- **适用**：一切 **大块、规则步长** 的 HBM 主路径；仅在 **真不规则** 或 **极小尾块** 上保留 mask load。
- **Agent 行动**：profile 见访存瓶颈时，**主循环路径 block_ptr 化**；mask 推到 **块级边界** 或 **A 节的 cheap/expensive 分界**，避免在 **最内层 dot** 周围包厚 mask。

### E. 精度链：矩阵类算子窄、统计类算子宽

- **思想**：**乘加 / dot** 使用 **较低 dtype**（fp16/bf16）以省带宽与占矩阵单元宽度；**max/sum/exp 累加、归一化** 使用 **fp32**（或设备推荐累加类型）保数值稳定。
- **适用**：任意 **matmul + 归一化 / layernorm** 组合；**reduction dtype** 与 **compute dtype** 拆分是通用技巧。
- **Agent 行动**：对齐 **CANN / cuBLAS / 框架融合算子** 的 dtype 策略；对拍时 **参考实现必须与内核同一精度链**。

### F. 设备专属编译或 launch 扩展

- **思想**：部分栈提供 **multibuffer、tile_mix_*、waves_per_eu** 等 **非可移植** 选项；**仅在一侧开启** 会扭曲「公平对比」。
- **Agent 行动**：性能报告 **单列开关状态**；扫参矩阵包含 **extras on/off**。

### G. 「两段式内层」与 A/B 节的对应（命名锚点）

- **两段式内层**：**先 cheap 区、再 expensive 窄区** 即 **A 节** 在单调掩码下的常见实现；**B 节** 的 `BLOCK_M`×`BLOCK_N` 控制 **窄区宽度** 与 **沿累加轴迭代次数**。
- **不必固定叫 STAGE**：在其它算子里可用 **「phase 0 / phase 1」kernel** 或 **`constexpr Phase`** 达到同等 **编译期特化** 效果。

---

## 四条调优原则（CUDA 取向 → 昇腾取向）

### 1. 并行与分块：SM/warp vs AICore 与块指针

- **CUDA 取向**  
  - `grid ≈ (batch×头维组合, ceil(沿主并行轴 / tile)))` 等 **二维划分**，面向 **SM / warp** 占用与合并访存。  
  - `program_id(0)`、`program_id(1)` 直接对应上述两维。

- **昇腾取向**  
  - 按 **`num_aicore`（或等价核数）** 设 **一维 grid `(num_cores,)`**，在核内用 **`for block_idx in range(pid, NUM_BLOCKS, core_step)`** 等模式，把 **(batch×头维×沿主并行轴块)** 映射到 **AICore**，与 **`get_device_properties()`** 类 API 对齐。  
  - 对主数据张量使用 **`tl.make_block_ptr` + `tl.advance`**，配合 **`tl.multiple_of`**，便于 **Cube/Vector** 流水与对齐访存。

- **Agent 行动**：迁昇腾时勿只改常数；应评估 **一维核数 grid + 核内任务环 + block_ptr** 是否替代二维 CUDA grid。

### 2. 精度链：全 FP32 dot vs 混合精度

- **CUDA 取向（常见生成式移植核）**  
  - 操作数 load 后 **转 FP32**，**`tl.dot`** 在 FP32 上完成，最后再 cast 回原 dtype；尾段 cast 与带宽、矩阵单元宽度在昇腾上可能不划算。

- **昇腾取向（常见手写核）**  
  - **`tl.dot` 尽量用操作数原 dtype**（如 fp16/bf16），**归约统计链（max、sum、exp、累加归一）用 FP32**。

- **Agent 行动**：昇腾上优先 **数据通路半宽 + 统计链 FP32**；与 **CANN / 融合算子** 的 dtype 策略对齐。

### 3. 访存：指针 + mask load vs 整块 block_ptr

- **CUDA 取向**  
  - **手工指针 + `tl.load(..., mask=...)`**，一侧 **transpose** 后再 **`tl.dot`**；灵活但对 **大块 Cube 搬运** 的提示较弱。

- **昇腾取向**  
  - **`make_block_ptr` 整块** 读主路径数据，沿 **累加维** 条带 **`advance`**，与 **A/G 节两段式内层** 配套。

- **Agent 行动**：profile 若访存为主因，优先 **block_ptr 化主路径**，掩码尽量落在 **块边界 / 阶段分界** 而非逐元素 mask dot 内。

### 4. 分块与循环：单块边 `BLOCK_S` vs 解耦 `BLOCK_M`×`BLOCK_N`

- **CUDA 取向**  
  - **输出 tile 与累加 tile 共用一个较小 `BLOCK_S`** 时，**沿累加轴循环次数**多（如 `num_inner = cdiv(轴长, BLOCK_S)`），单步 tile 小，在 **大核 + Cube** 上可能吞吐不佳。

- **昇腾取向**  
  - 采用较大 **`BLOCK_M`、`BLOCK_N`**（如 64×128 量级），**单步算子更大、循环更少**，更贴合昇腾吞吐模型。

- **Agent 行动**：扫参 **`BLOCK_M/BLOCK_N`（或 BM/BN）与头维/主并行轴长**，同时观察 **累加向块数与核内任务粒度**；勿机械沿用为小 warp 选的小单块边长。

---

## 深化：一维 AICore 映射内核 vs 二维 CUDA 式分块内核

以下对比 **「昇腾友好的一维 grid + 块指针沿累加维推进」** 与 **「仍保留二维 grid + 沿累加维整块流式归约循环」** 的典型差异（后者常出现在「仅平移 CUDA 拓扑」的移植变体中，**不绑定具体文件名**）。

### 3.1 Launch 与硬件映射

- **昇腾友好模式**  
  - **一维 grid `(num_cores,)`**，核内 **`for block_idx in range(pid, NUM_BLOCKS, core_step)`**，将 **(batch×头维×沿主并行轴块)** 映射到 **AICore**，与设备核数对齐。

```python
# 模式示意（非特指某一文件）
for block_idx in range(pid, NUM_BLOCKS, core_step):
    task_hz_idx = block_idx // NUM_BLOCKS_M
    task_m_idx = block_idx % NUM_BLOCKS_M
    off_z = task_hz_idx // H
    off_h = task_hz_idx % H
    qvk_offset = off_z * stride_qz + off_h * stride_qh
```

- **二维 CUDA 式模式（移植基线类）**  
  - 典型形态：**`pid_bh = tl.program_id(0)`**，**`pid_sq = tl.program_id(1)`**，二维 grid 对应 **batch-头维组合 × 沿主并行轴条带**（与 warp/SM 友好的历史布局一致）。

- **在昇腾上**，二维并行往往 **难以** 与 **AICore 拓扑、块调度、流水深度** 对齐；**主并行轴很长** 时 **launch、尾块、同步** 摊销变差，**随轴长性能下滑更快**。

- **Agent 行动**：昇腾上评估性能时，对比 **一维核数 grid + 核内环** 与 **二维 grid** 两条路径，勿默认沿用 CUDA grid。

### 3.2 访存与块抽象

- **昇腾友好模式**：**`make_block_ptr` + `advance`**，沿 **主数据的长轴** 条带遍历，与 **A/G 节两段式内层** 配套。  
- **移植基线类**：仍以 **指针 + mask load、transpose + dot** 为主，**Cube/Vector** 与合并访存提示较弱；**长轴、多累加块** 时访存与指令开销占比更高。  
- **Agent 行动**：见 §「四条调优原则」第 3 条。

### 3.3 主并行轴长度敏感

- **移植基线类**：对每个 `(pid_bh, pid_sq)`，内层 **`k_block_idx in range(0, num_k_blocks)`**，**`num_k_blocks = cdiv(轴长, tile)`**，轴长增大时 **累加向循环线性增加**（如轴长 512→2048、`tile=64` 时块数 8→32），耗时易 **近似成倍**。  
- **昇腾友好模式**：**`BLOCK_M×BLOCK_N` + 两段式阶段** 与 **按核分摊整块**，长轴上更易维持 **算力利用率**。  
- **Agent 行动**：扩展曲线分析时同时报告 **`cdiv(轴长, 累加tile)`（或等价量）** 与 **每核有效 tile 体积**。

### 3.4 昇腾专属 launch / 编译器扩展

- 部分栈在 **环境变量开启** 后，可在 kernel launch 上附加 **`multibuffer`、`tile_mix_*`** 等 **CANN / 昇腾 Triton 扩展键**；**纯 CUDA 移植核通常无此路径**。  
- 若仅在一侧开启 extras，**两侧差距会拉大**；扫参报告须注明 **「extras 是否开启」**，避免误判上限。  
- **Agent 行动**：性能 sign-off 单列 **设备专属 launch 开/关** 与 **BM/BN（或 BLOCK 配置）**；对比时 **公平披露** 双方是否启用扩展。

---

## Agent 执行清单（简）

1. **判定目标**：CUDA / 昇腾；是否使用 **triton-ascend**、**CANN 融合算子** 等对拍路径。  
2. **数学与掩码**：掩码哨兵（**`-inf` 或有限大负数**）、**scale** 与内核严格一致。  
3. **测试**：CI 默认勿强拉 NPU；重型用例用 **环境变量门控**。  
4. **优化顺序**：**grid / block_ptr** → **dot dtype vs 统计链 FP32** → **`BLOCK_M/BLOCK_N` 与累加向循环深度** → **设备专属 launch extras（若存在）**。  
5. **泛化检查**：是否存在 **A 节 cheap/expensive 拆分** 机会；**累加轴 `cdiv(长, tile)`** 是否过大；性能表是否包含 **§「泛化优化手段」B** 中的结构性指标。

---

## 可选：在 Cursor 中注册为项目技能

将本目录复制或软链到项目 **`.cursor/skills/cuda-ascend-triton-tuning/`**（或保留原目录名由仓库约定），保留 `SKILL.md` 与 frontmatter 中 **`name: cuda-ascend-triton-tuning`** 一致即可。
