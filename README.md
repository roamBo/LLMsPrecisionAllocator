# ConvexPrecision（凸优化驱动自适应混合精度引擎 · POC 代码）

本项目对应更新版需求文档 **ConvexPrecision（凸精度™）** 的**可运行 POC**：在 **Transformer LLM** 上自动完成 **逐层**（及可选 **分形：子矩阵 Q/K/V/O 或 MLP 三支**）的 **FP16 / 8-bit / NF4** 混合精度分配；在给定 **权重显存预算**（粗近似）下，用敏感度驱动 **凸优化（默认 CVXPY/ECOS 连续松弛 + 离散投影；可选离散对偶次梯度）**，在降低静态权重占用的同时控制质量退化。交付物对齐文档中的 **Kaggle P100 / Colab GPU + HF Spaces CPU** 执行策略（求解器可在 CPU 上跑）。

> 说明：代码、注释、命令行输出与结果 JSON 的字段名均为**英文**；本 README 为**中文**说明文档。

---

## 1. 项目做什么？

- **问题**：统一精度（如全 4-bit）忽略「关键层 vs 冗余层」；分形阶段进一步挖掘 **高敏感层内部** Q/K/V/O（或 MLP 子矩阵）的差异。
- **方法**：
  1. 在固定 HellaSwag 子集上，测量 **FP16 基线**与「**仅量化一层（或一个子矩阵）**」的 **PPL 代理**；支持 **`--ppl-repeats` 取中位数** 降噪（对齐文档风险对策）。
  2. 将 **ΔPPL / 参数占比** 作为敏感度输入凸优化。
  3. **阶段三**：`solve` 默认 **`--solver-backend cvxpy`**（文档中的 ECOS 形式 + 边界层 0.45–0.55 记为 8-bit）；可选 **`dual`**（纯离散次梯度）。含 **可行性预检查**（目标低于全 NF4 理论下界时自动放宽预算，可用 `--no-auto-relax` 关闭）。
  4. **阶段四**：`fractal-sensitivity` / `fractal-solve` 对高敏感层做子矩阵扫描与块内再分配。
  5. **阶段五**：`aggregate` 合并多模型 `comparison_results.json` → `cross_model_report.json`。
  6. 可选：**lm-evaluation-harness** 做 FP16 / 统一 NF4 / 自适应对比；`baseline-4bit` 会额外写出 **`baseline_4bit.json`**（扁平字段，便于和文档示例对齐）。

**重要限制（诚实说明）**：

- 预算是**权重占用的粗近似**（按每参数字节数估算），**不包含**激活、KV Cache、框架开销；与 `torch.cuda.max_memory_allocated()` 的峰值可能不完全一致。
- 敏感度扫描需要对每层多次重载模型，**7B 级模型在单卡上可能耗时数小时**；提供 **`--max-layers`** 冒烟，以及 **`--start-layer` / `--end-layer`** 按索引分批（如每批 20 层）以适配 **Kaggle/Colab 会话时长**；断点续跑仍支持。
- 自适应模型若无法被 `save_pretrained` + lm-eval 稳定重载，会自动回退到 **JSONL 上的本地 PPL 代理**（见 `benchmarks.py`）。

---

## 2. 目录结构

```text
LLMsPrecisionAllocator/
  pyproject.toml
  requirements.txt
  llms_precision_allocator/
    __init__.py
    __main__.py
    cli.py              # 命令行入口（convexprecision / lpa）
    fractal.py          # 阶段四：高敏感块子矩阵敏感度 + fractal_allocation
    aggregate.py        # 阶段五：跨模型结果汇总
    precision_csv.py    # 敏感度 CSV 精度列归一化（4bit/nf4 等）
    config.py           # 运行配置
    data_prep.py        # 导出 HellaSwag 子集 JSONL
    ppl.py              # 本地 PPL 代理（敏感度与回退评测）
    bnb_replace.py      # 单层 bitsandbytes 替换与整模混合精度应用
    sensitivity.py      # 逐层敏感度扫描
    solver.py           # 约束分配求解器 + 可选 CVXPY 松弛
    benchmarks.py       # lm-eval 与显存对比
    hub.py              # HuggingFace / ModelScope 模型路径解析
```

---

## 3. Linux 服务器 + Conda 环境（推荐流程）

### 3.1 创建 Conda 环境

```bash
conda create -n lpa python=3.11 -y
conda activate lpa
```

### 3.2 安装匹配 CUDA 的 PyTorch（必须先做）

请按你的 CUDA 版本在官网选择命令：  
[https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/)

示例（CUDA 12.1 轮子）：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 3.3 一键安装其余依赖

在项目根目录：

```bash
cd /path/to/LLMsPrecisionAllocator
pip install -r requirements.txt
pip install -e .
```

安装完成后，应存在命令 **`convexprecision`** 与别名 **`lpa`**（或始终使用 `python -m llms_precision_allocator`）。对外文档推荐 **`convexprecision --model ... --target-vram 12`** 风格（`--target-vram` 与 `--target-gb` 等价，单位为十进制 GB、权重预算 1e9 字节口径）。

### 3.4 HuggingFace 访问

- 默认示例模型 `mistralai/Mistral-7B-v0.1` **无需** Llama 式额外授权。
- 若使用 gated 模型，请先登录：

```bash
huggingface-cli login
```

### 3.5 Google Colab 上怎么跑

Colab 自带 GPU（常见为 T4），网络通常可访问 HuggingFace；与国内直连不同。推荐流程：

1. **新建笔记本**，菜单「运行时 → 更改运行时类型」选择 **GPU**。
2. **安装依赖**（单元格示例；CUDA 版本以 Colab 预装 PyTorch 为准，一般可直接 `pip install torch` 已存在则跳过）：

```python
# Clone or upload this repo, then:
%cd /content/LLMsPrecisionAllocator
!pip install -q -r requirements.txt
!pip install -q -e .
# Colab 若需 ModelScope 模型，再执行:
# !pip install -q -r requirements-modelscope.txt
```

3. **跑流水线**（使用 `python -m`，避免 PATH 未刷新）：

```python
!python -m llms_precision_allocator prepare-data --output-dir /content/out --sensitivity-samples 100
# 分批示例：第 0–19 个 Linear 层（与文档「每批 20 层」一致）；PPL 跑 3 次取中位数降噪
!python -m llms_precision_allocator sensitivity --output-dir /content/out --start-layer 0 --end-layer 20 --ppl-repeats 3
# 求解：默认 CVXPY；显存目标可用 --target-vram 别名
!python -m llms_precision_allocator solve --output-dir /content/out --target-vram 10.0 --solver-backend cvxpy
!python -m llms_precision_allocator compare --output-dir /content/out --tasks hellaswag --limit 100 --proxy-jsonl /content/out/hellaswag_subset.jsonl
# 阶段四（可选，需先有 sensitivity_report.csv）
# !python -m llms_precision_allocator fractal-sensitivity --output-dir /content/out --ppl-repeats 1
# !python -m llms_precision_allocator fractal-solve --output-dir /content/out
# 阶段五：合并多目录产出的 comparison_results.json
# !python -m llms_precision_allocator aggregate --output-dir /content/out --inputs /content/out_a/comparison_results.json,/content/out_b/comparison_results.json
```

4. **显存**：7B FP16 在 T4 16GB 上偏紧，请保持 `compare` / `baseline` 的 `--batch-size 1`，并先用 `--limit` 做小规模验证。敏感度扫描仍会多次加载模型，耗时较长属正常现象。

5. **持久化**：将 `--output-dir` 指到 Google Drive 挂载目录（如 `/content/drive/MyDrive/lpa_out`），避免断开连接后丢失 `outputs`。

### 3.6 使用 ModelScope（国内仅能用魔搭时）

本仓库已支持用 **ModelScope** 把模型下载到本地目录，再交给 **Transformers** 加载（权重不经过 HuggingFace Hub）。

1. **额外安装**：

```bash
pip install -r requirements.txt -r requirements-modelscope.txt
```

2. **所有需要加载模型的子命令**加 `--hub modelscope`，并把 `--model` 换成你在 [modelscope.cn](https://www.modelscope.cn) 上选定的 **模型 ID**（形如 `组织名/模型名`，以网页为准，例如许多 Qwen 系列在魔搭有同名仓库）：

```bash
python -m llms_precision_allocator model-info --hub modelscope --model <你的ModelScope模型ID>
python -m llms_precision_allocator sensitivity --hub modelscope --model <你的ModelScope模型ID> --output-dir outputs --max-layers 5
```

3. **可选缓存目录**：

```bash
python -m llms_precision_allocator sensitivity --hub modelscope --model <ID> --model-cache-dir /data/ms_cache ...
```

4. **离线（仅使用已下载缓存）**：加 `--local-files-only`（需缓存已完整）。

5. **评测数据**：若 `datasets` 无法从 HuggingFace 拉取 HellaSwag，请自备一份 **HellaSwag 格式 JSONL**（每行一个 JSON，含 `ctx`、`endings`、`label`），然后：

```bash
python -m llms_precision_allocator prepare-data --output-dir outputs --source-jsonl /path/to/hellaswag_rows.jsonl --sensitivity-samples 100
```

6. **lm-eval 任务数据**：`baseline-*` / `compare` 仍可能从网络拉取任务数据集；若在国内失败，可只跑 **`prepare-data`（带 `--source-jsonl`）→ `sensitivity` → `solve`** 完成核心算法链路，或在能访问任务源的环境跑 `compare`。

---

## 4. 怎么跑：标准实验流水线

以下命令默认 `--output-dir outputs`，所有产物写入该目录。

### 步骤 A：准备固定评测子集（JSONL）

从 HuggingFace `datasets` 拉取（需网络可达）：

```bash
lpa prepare-data --output-dir outputs --sensitivity-samples 100
```

若无法使用 HuggingFace 数据集，改用本地 JSONL（见 **3.6**）：

```bash
lpa prepare-data --output-dir outputs --source-jsonl /path/to/hellaswag.jsonl --sensitivity-samples 100
```

输出：`outputs/hellaswag_subset.jsonl`

### 步骤 B：逐层敏感度扫描（最耗时）

冒烟（只测前 5 个线性层，用于验证环境）：

```bash
lpa sensitivity --model mistralai/Mistral-7B-v0.1 --output-dir outputs --max-layers 5
# ModelScope 权重示例（模型 ID 以魔搭页面为准）：
# lpa sensitivity --hub modelscope --model Qwen/Qwen2.5-7B-Instruct --output-dir outputs --max-layers 5
```

全量（可能数小时）：

```bash
lpa sensitivity --model mistralai/Mistral-7B-v0.1 --output-dir outputs
```

输出：`outputs/sensitivity_report.csv`  
列含义（英文表头）：`layer_name, precision, mean_nll, perplexity, ppl_delta, param_ratio, sensitivity_score, baseline_perplexity`

**分批（Kaggle/Colab）**：`--start-layer N --end-layer M` 表示对**全模型 Linear 列表**的半开区间 `[N, M)` 做评测（与文档「每批 20 层」一致，例如 `0` + `20`）。**顺序**：先在全集上切片 `[N,M)`，再若设置了 `--max-layers` 则只取该段内前 K 层（便于在某一 batch 内再做子集试跑）。

**降噪**：`--ppl-repeats 3` 对同一（层, 精度）配置重复 PPL 代理并写 **中位数**（CSV 中仍单列 `perplexity` / `mean_nll`）。

**断点续跑**：默认追加已存在 CSV；若要重写，加 `--no-resume`。

### 步骤 C：求解混合精度分配

`--target-gb` 或 **`--target-vram`**：十进制 GB（`solver.py` 中 **1e9 字节** 口径），表示**权重内存预算的粗近似**，不是 GPU 总显存上限。

```bash
convexprecision solve --model mistralai/Mistral-7B-v0.1 --output-dir outputs --target-vram 10.0 --solver-backend cvxpy
# 纯离散对偶（旧路径）： --solver-backend dual
# 禁止自动放宽不可行预算：加 --no-auto-relax
```

若未传 `--total-params`，脚本会 **CPU 加载一次模型**统计参数量（更准）。

输出：`outputs/allocation.json`（`meta` 中含 **`feasibility`**、**`monotonicity_check`**、**`backend`** 等，便于写 POC 报告）

### 步骤 E（可选）：分形子矩阵

```bash
convexprecision fractal-sensitivity --output-dir outputs --high-sensitivity-threshold 50
convexprecision fractal-solve --output-dir outputs
```

产出：`fractal_sensitivity.csv`、`fractal_allocation.json`。

### 步骤 F（可选）：跨模型汇总

```bash
convexprecision aggregate --output-dir outputs --inputs outputs_mistral/comparison_results.json,outputs_qwen/comparison_results.json
```

默认写出：`outputs/cross_model_report.json`。

### 步骤 D：基线与对比评测（lm-eval）

仅写 FP16 基线：

```bash
lpa baseline-fp16 --model mistralai/Mistral-7B-v0.1 --output-dir outputs --tasks hellaswag --batch-size 1 --limit 200
```

仅写统一 NF4 基线：

```bash
lpa baseline-4bit --model mistralai/Mistral-7B-v0.1 --output-dir outputs --tasks hellaswag --batch-size 1 --limit 200
```

三者对比（FP16 / uniform NF4 / adaptive）：

```bash
lpa compare --model mistralai/Mistral-7B-v0.1 --output-dir outputs --tasks hellaswag --batch-size 1 --limit 200 --proxy-jsonl outputs/hellaswag_subset.jsonl
```

输出：`outputs/comparison_results.json`

**快速试跑**：始终建议加 `--limit`（例如 200）先验证链路，再跑全量。

**更多任务**（依赖与耗时显著上升，需你环境已满足 lm-eval 任务要求）：

```bash
lpa compare --tasks hellaswag,mmlu --limit 100
```

---

## 5. 实验指标（建议记录哪些数）

### 5.1 敏感度阶段（`sensitivity_report.csv`）

| 指标 | 含义 |
|------|------|
| `perplexity` | 在固定 JSONL 子集上，对 **金标结尾 token** 的本地 PPL 代理（与 lm-eval 的 HellaSwag 聚合方式不完全相同，仅用于**相对比较**）。 |
| `ppl_delta` | 相对 FP16 基线 PPL 代理的差值（越大越敏感）。 |
| `param_ratio` | 该层参数量 / 全模型参数量。 |
| `sensitivity_score` | `ppl_delta / param_ratio`，用于跨层尺度归一。 |

### 5.2 分配阶段（`allocation.json` 的 `meta`）

| 字段 | 含义 |
|------|------|
| `target_vram_gb_decimal` | 输入的预算（十进制 GB）。 |
| `estimated_weight_bytes` | 按 `{fp16:2B, int8:1B, nf4:0.5B}/param` 估算的总权重字节。 |
| `method` / `backend` | `cvxpy_stage3`（默认）或 `dual_subgradient_discrete` |
| `feasibility` | 全 NF4 理论下界 vs 目标预算；不可行时默认自动放宽（见 `no_auto_relax`） |
| `monotonicity_check` | 高敏感度层是否倾向更高精度档位的启发式检查 |

### 5.3 基线与对比（`baseline_*.json`, `comparison_results.json`）

| 指标 | 含义 |
|------|------|
| `peak_vram_bytes` / `peak_vram_gb_decimal` | `torch.cuda.max_memory_allocated()` 峰值（**单卡视角**；多卡分布负载时需谨慎解读）。 |
| `pretrained_path` | 实际传给 Transformers 的路径（使用 ModelScope 时多为本机 snapshot 目录）。 |
| lm-eval 任务字段 | 例如 HellaSwag 常见为 `acc,none`；不同任务指标键名不同，以 JSON 为准。 |
| `adaptive_mixed.metrics.local_proxy` | 当自适应模型无法被 lm-eval 重载时，用 JSONL 计算的回退指标。 |

---

## 6. 与提案 POC 的对应关系（便于验收对齐）

- **阶段一（环境与基线）**：`baseline-fp16` / `baseline-4bit` + `comparison_results.json` 中的 FP16 与 uniform 分支。
- **阶段二（敏感度）**：`prepare-data` + `sensitivity` → `sensitivity_report.csv`。
- **阶段三（求解器）**：`solve` → `allocation.json`（对偶次梯度离散解；`solver.py` 另含可选 CVXPY 松弛实验函数）。
- **阶段四（跨模型）**：更换 `--model` 与 `--output-dir` 重复流水线即可（例如 Qwen / Llama 系列）。

---

## 7. 常见问题

1. **OOM**：降低 `--batch-size`，或在 `compare`/`baseline` 使用 `--limit`；敏感度阶段已固定小批 JSONL，但仍需足够显存加载 FP16 7B。
2. **bitsandbytes 仅支持 CUDA**：本原型在 CPU 上无法完成逐层 NF4/8-bit 替换流程。
3. **自适应分支 lm-eval 失败**：查看 `comparison_results.json` 是否进入 `local_proxy`；确保 `--proxy-jsonl` 指向 `hellaswag_subset.jsonl`。

---

## 8. 引用与致谢

- **bitsandbytes**、**HuggingFace Transformers**、**lm-evaluation-harness**、**datasets** 等开源工具为本原型提供基础设施；混合精度分配策略与实验脚本为本仓库作者实现的研究代码。
