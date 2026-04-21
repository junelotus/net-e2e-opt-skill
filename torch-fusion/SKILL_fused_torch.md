---
name: torch-operator-fusion
description: |
  This skill takes a segment of PyTorch code containing **multiple small, consecutive operators**
  (e.g., mul, add, div, gelu, silu, layer_norm, rms_norm, linear, dropout, etc.) and automatically
  **merges them into one fused large operator** to reduce kernel launch overhead, eliminate
  intermediate memory I/O, improve GPU utilization, preserve forward/backward precision, and
  output a clean fused nn.Module or torch.autograd.Function.
---

# Optimization of the overall inference performance of OpenFold

- Parse "Class MSATransition" from file "ori.py" to collect all operators during forward pass
- Analyze and sort operators by execution time
- Extract frequently repeated small-op patterns (norm, linear, activation, etc.)
- Analyze and confirm fusible subgraphs and operator groups
- Propose operator fusion plans to merge small-op sequences into fused large torch operators
- Provide performance improvement strategies based on fused operator design and verification



> ⚠️ **Core Constraint (Must Read)**
>
> Input must be a single forward computation flow (no control flow like if/for unless simple).
> Must keep numerical consistency (error < 1e-6 between original and fused).
> Must output one single fused operator (not a list of ops).
> Must support training: backward pass must work (autograd safe).
> Prefer reflecting the fused procedural steps explicitly in one forward (optionally torch.compile / custom kernel later).
> Fused operator must be callable the same way as original.
> Do NOT change math logic; only fuse structure.

---

## Execution process
**Before executing each step, mark the corresponding item as [x] in the progress checklist.**

### Progress tracking

Copy the following checklist and update it in real time:

```
Task Progress:
- [x] Step 1: Parse input PyTorch code and extract all small operators in "Class MSATransition"
- [x] Step 2: Analyze data dependencies and confirm fusible operator groups
- [x] Step 3: Implement the fused operator (nn.Module / torch.compile / autograd.Function)
- [x] Step 4: Run precision verification with fixed test shapes and bias=True/False cases
- [x] Step 5: Final output: fused operator + original code + verification report
```
(Implementation: `msa_transition_fusion.py` — `Fusion` + `MSATransition` reference + `run_all_verification`.)

---

## 1. Preparation stage
Read the `/mnt/data01/xiaohanjun/ws/skills/ori.py` file
## 2. Do operation fusion
**All steps must be strictly followed. Do not skip steps. Do not add extra content.**
**All outputs are presented in Markdown blocks; users may save them as needed.**

### Step 1: Parse & Identify Fusible Pattern in "Class MSATransition"
Extract all small ops in order.
Classify: norm, linear, activation, etc.
### Step 2: Validate Fusion Legality
Check no broken dependencies.
Ensure no in-place ops that change semantics.
### Step 3: Generate Fused Operator
Wrap into a single nn.Module function，name this function "Class Fusion".
Preserve input/output shape/dtype/device.
### Step 4: Insert Precision Verification Logic
Auto-generate random input.
Run original vs fused.
Output max absolute error & pass/fail.
### Step 5: Output Final Code
Clean code + comment + test block.

---

## Precision Verification Test Case (Fixed Configs)
Automatically generate precision validation using the following fixed tensor shape + dtype combinations, and test Linear layers with **bias=True** and **bias=False** separately:

### Fixed LayerNorm Input Combinations
1. for __init__ Parameter :64,  for forward tensor:[1024, 73, 64, torch.float32]
2. for __init__ Parameter :256, for forward tensor: [512, 73, 256, torch.float32]
3. for __init__ Parameter :384, for forward tensor: [73, 384, torch.float32]
4. for __init__ Parameter :128, for forward tensor: [73, 36, 128, torch.float32]

### Linear Bias Test Cases
- Test 1: linear layer with bias = True
- Test 2: linear layer with bias = False

### Verification Logic
For each input shape:
1. Create torch.randn(shape, dtype=dtype) input tensor
2. Run original forward function → original_out
3. Run fused forward function → fused_out
4. Check torch.allclose(original_out, fused_out, atol=1e-6, rtol=1e-6)
5. Print: shape, dtype, max absolute error, pass/fail