---
name: OpenFold-inference-performance-optimize
description: Orchestrates a complete network performance analysis process and each step will provide a document output with conclusions. This function has the following capabilities: read and analyze `trace_openfold.json` files, analyze the network of OpenFold topology structure contained in the JSON files, analyze the execution pipeline and time consumption of operators in the network structure, analyze the time-consuming information such as bubbles-time during the inference process, provide optimization solutions based on the analysis of operator execution sequence and time consumption, the inference process's bubbles-time, etc., and also provide other optimization directions and solutions that are not listed above. This function is applicable to situations where users want to optimize the entire network's forward inference workflow of OpenFold.
---

# Optimization of the overall inference performance of OpenFold

- Read the `trace_openfold.json` for the entire network's forward inference of OpenFold
- Analyze and organize the entire network topology structure
- Analyze and organize a list of operator execution times from highest to lowest
- Parse performance indicators
- Analyze and organize subgraphs or operator sets that can be fused
- Analyze and organize the time and reasons for bubble times
- Propose potential other methods to potentially improve inference efficiency and make targeted arrangements
- Provide performance improvement strategies and solutions based on the above organization and analysis



> ⚠️ **Core Constraint (Must Read)**
>
> Task Boundary
- Only used for analyzing **JSON files containing performance profiling data**, and does not handle non-performance-related JSON.
- Does not handle unrelated tasks such as code generation, code modification, compilation, running, remote execution, etc.
> File access constraints
- Only read the **JSON file that the user is currently opening and activating**, without traversing directories or reading other files.
- Do not access, modify, or delete any other files within the project.
> Behavior Constraints
- Only perform **static analysis and report output**, without executing any system commands, shell commands, or CUDA commands.
- Do not start processes, do not invoke compilers, do not run benchmarks, do not execute NCU/Nsight.
- No internet connection, no requests to external APIs, no data uploads.
> Output Constraints
- Only output the **performance analysis report** (structured Markdown: time consumption ranking, bottleneck identification, optimization suggestions).
- Do not generate executable code, do not modify user code, and do not provide destructive instructions.
> Security Constraints
- Do not parse or disclose sensitive information such as paths, keys, tokens, or private data.
- Do not perform any operations that may affect the system or environment.
- If the file format is abnormal or not a performance profile JSON, directly indicate that it is not supported and terminate the analysis. 
> Iterative Constraints
- Only perform a single analysis, without conducting multiple rounds of automatic optimization, without iterative modification, and without self-iteration.

---

## Execution process
**Before executing each step, mark the corresponding item as [x] in the progress checklist.**

### Progress tracking

Copy the following checklist and update it in real time:

```
Task Progress:
- [ ] Step 1: analyze and organize the entire network topology structure
- [ ] Step 2: parsing performance indicators
- [ ] Step 3: analyze and organize a list of operator execution times from highest to lowest
- [ ] Step 4: analyze and organize subgraphs or operator sets that can be fused
- [ ] Step 5: analyze and organize the time and reasons for bubble time
- [ ] Step 6: propose potential other methods to potentially improve inference efficiency and make targeted arrangements
- [ ] Step 7: provide performance improvement strategies and solutions based on the above organization and analysis
```

---

## 1. Preparation stage
Read the `/mnt/data01/xiaohanjun/openfold/trace_openfold.json` file
## 2. Analyze performance bottlenecks
**All steps must be strictly followed. Do not skip steps. Do not add extra content.**
**All outputs are presented in Markdown blocks; users may save them as needed.**

### Step 1: Analyze network topology structure
Run:
- Perform static analysis on `trace_openfold.json`.
- Extract full operator names with their exact JSON identifiers.
Output:
- Mermaid flowchart of OpenFold inference pipeline with **full operator names (JSON name: nn.Module:XXX)**.

---

### Step 2: Parse performance indicators
Run:
- Extract all performance metrics from `trace_openfold.json`.
- Map each metric to its **full operator name in JSON**.
Output:
- Structured performance indicator table with **exact operator name identifiers**.

---

### Step 3: Operator time ranking (high → low)
Run:
- Analyze operators time consumption such as Attention, LayerNorm, Linear, Transpose/Reshape, etc.
- Calculate time proportion.
- Identify operators with optimization gain >3%.
- **Extract and retain the full name field from JSON: "name": "nn.Module:XXX"**.
Output:
- Sorted operator time list with **full JSON operator names and locatable identifiers**.

---

### Step 4: Fusable operator sets
Run:
- Identify all fusable groups such as LayerNorm+Linear, Transpose+Reshape, Attention, Evoformer, etc.
- Expected gain >3%.
- **Retain exact JSON names for each operator in the group**.
Output:
- Classified fusable operator list with **full locatable names from JSON**.

---

### Step 5: bubble time analysis
Run:
- Analyze gaps from CPU/GPU sync, data waiting, kernel launch intervals, etc.
- Locate which **specific operators / modules** are adjacent to bubble gaps.
Output:
- Bubble time distribution, root causes, optimization strategies
- **With adjacent operator names (JSON identifiers) for localization**.

---

### Step 6: Additional optimization methods
Run:
- Propose optimizations outside Step 3–5.
- Link each optimization to **specific operator names**.
Output:
- Prioritized optimization suggestions with **locatable operator identifiers**.

---

### Step 7: Final performance improvement strategy
Run:
- Synthesize all conclusions from Steps 1–6.
- Ensure all suggestions include **JSON operator names for localization**.
Output:
- Complete performance optimization roadmap with **full operator positioning information**.

---

## Final Optimization Report
**Synthesize all findings from Step1 ~ Step7**
**All operators must show their full JSON name: "name": "nn.Module:XXX"**

```markdown
# OpenFold Inference Performance Optimization Report

## 1. Fusable Operator Groups
- Group:
- JSON Full Names:
- Strategy:
- Expected gain:

## 2. High-Consumption Operators
- Top operators:
- JSON Full Names:
- Optimization:
- Expected gain:

## 3. Bubble & Pipeline Bottlenecks
- Bottlenecks:
- Related JSON Operators:
- Solutions:

## 4. Optimization Priority (P0 > P1 > P2)
- P0:
- P1:
- P2:

## 5. Overall Summary
- Main bottlenecks:
- Recommended roadmap:
- Expected speedup: