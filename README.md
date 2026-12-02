# Does Titans-Style Test-Time Memory Help Neural Compiler Optimisation?

**MSc Data Science & AI dissertation, Queen Mary University of London (Distinction).** Max Monaghan, 2026.
Supervisor: Lev Mukhanov. Full write-up: [`paper/dissertation.pdf`](paper/dissertation.pdf).

Large neural compilers work, but only at scale (Meta's LLM Compiler used 546B tokens at 7–13B parameters).
This project asks whether a smaller, architectural change helps instead. It adds the
[Titans](https://arxiv.org/abs/2501.00663) neural long-term memory, a module that updates its own weights
by gradient descent *while the model is generating*, to a fine-tuned LLM that optimises LLVM IR.

## TL;DR

- **No improvement.** On 8,746 held-out functions, formally verified with Alive2, the memory scores
  **62.5%** verified correct against **62.6%** for a matched baseline. Paired McNemar *p* = 0.757; the 95%
  CI on the difference (−0.51 to +0.35 points) rules out any gain above 0.35 points.
- **Not for lack of trying.** The memory trained (28 of 28 layers moved) and fired at inference. A second
  variant with a 6.6× wider resting gate and 10× learning rate on the memory also failed to improve (*p* = 0.882).
- **Training procedure mattered far more than architecture.** An earlier run showed a 16.6-point *deficit*
  for the memory. It was a bug: under bf16, optimiser updates rounded to zero and the memory never trained,
  while the loss curve looked perfectly healthy. Fixing it with fp32 master weights moved the memory arm by
  **19.5 points**, the largest effect in the project.

![Alive2-verified correctness by run](assets/results.png)

## Results

8,746 held-out functions, identical rows for every run.

| run_id | Arm | Exact match | Alive2 verified (30 s) |
|---|---|---:|---:|
| `baseline_slurm` | baseline (first cluster run) | 78.6% | 59.6% |
| `titans_bf16_slurm` ⚠️ **retracted** | titans | 47.5% | 43.0% |
| `baseline_fp32` | baseline | **83.2%** | **62.6%** |
| `titans_fp32` | titans | **82.5%** | **62.5%** |
| `titans_v2` | titans (tuned gate + 10× memory LR) | **82.9%** | **62.4%** |

Paired exact McNemar on the same rows: baseline vs titans *p* = 0.757; baseline vs titans_v2 *p* = 0.613;
titans vs titans_v2 *p* = 0.882. The baseline's 0.7-point exact-match lead is statistically significant, but
exact match is the weaker metric here: correct code need not reproduce the reference byte for byte.

## Setup

| | |
|---|---|
| Base model | Qwen2.5-1.5B (28 layers), fully fine-tuned; 1.63B parameters with the memory |
| Task | Unoptimised (`-O0`) LLVM IR function → output of LLVM's `instcombine` pass |
| Data | 79,409 training / 8,746 held-out function pairs (aarch64), median ~1,400 tokens |
| Memory | Per-head MLP memory, Memory-as-Gate fusion across all 28 layers, updated once per 1,024-token chunk |
| Evaluation | Alive2 formal equivalence checking against the model's own input, plus exact match, no-op and echo breakdowns |
| Statistics | Paired exact McNemar tests; difference-in-differences on memory commit opportunity |
| Compute | SLURM cluster (24 h job limit), then rented A100/H200 instances; ~$150–160 in total |

## How the comparison is kept honest

- **One script trains both arms**, so they cannot silently get different hyperparameters.
- **Comparability fingerprint.** Inference hashes every setting that can change a decoded token (dtype,
  attention kernel, sampling parameters, corpus SHA-256) into a manifest. Both arms print
  `9617427e010e5177`; if they differed, the comparison would be invalid.
- **Digests, not filenames, are identity.** Every prediction file is bound by SHA-256 to the checkpoint
  that produced it, recorded on the training machine before anything was copied off.
- **Retracted results stay on the record.** See [`runs/titans_bf16_slurm/RETRACTED.md`](runs/titans_bf16_slurm/RETRACTED.md).
- **Alive2 figures are lower bounds.** About 32% of rows time out at 30 s in both arms, largely the same rows.
  The parity conclusion rests on the ~68% the solver decides, where the arms agree to within 0.3 points. A 10×
  budget resolved under 9% of undecided rows and did not change the conclusion.

## Repository layout

```
code/
  modeling_titans.py   Titans neural memory, MAG gate fusion and the test-time update rule (the contribution)
  train.py             Trains either arm
  inference.py         Batched, resumable inference with a cache subclass that carries the memory state through generate()
  alive2_harness.py    Runs the alive-tv solver over predictions
results/
  summary.csv          The results table above, one row per run
  predictions/         Decode manifests (settings, checkpoint SHA-256, library versions) and digests
  alive2/              Solver run logs and per-category breakdowns, plus digests
runs/<run_id>/         Training logs, loss curves (trainer_state.json, TensorBoard), configs and checkpoint digests
paper/                 The dissertation
```

## Running it

Requires a CUDA GPU (≥16 GB for inference, ≥40 GB for training) and PyTorch ≥ 2.4.

```bash
pip install -r requirements.txt
cd code

# Train (~5 h per arm on one A100/H200): 1 epoch, 19,853 optimiser steps, effective batch 4, lr 4e-5 cosine, fp32 master weights with bf16 autocast
MODEL_TYPE=titans   DATASET_PATH=../data TRAIN_CSV=train.csv OUTPUT_DIR=./titans_fp32   python train.py
MODEL_TYPE=baseline DATASET_PATH=../data TRAIN_CSV=train.csv OUTPUT_DIR=./baseline_fp32 python train.py

# Inference (~1 h 45 min per arm): greedy, batch 32, max_new_tokens 2048
ARM=titans   CHECKPOINT=./titans_fp32   DATASET_CSV=../data/test.csv OUTPUT_DIR=./eval BATCH_SIZE=32 python inference.py
ARM=baseline CHECKPOINT=./baseline_fp32 DATASET_CSV=../data/test.csv OUTPUT_DIR=./eval BATCH_SIZE=32 python inference.py

# Formal verification (Linux only; build Alive2 + Z3 from https://github.com/AliveToolkit/alive2)
python alive2_harness.py
```

Configuration is by environment variable over a dataclass in each script, so a run's full configuration lives
in one place and is written to its manifest. `transformers==4.57.6` is a hard pin. The `code/` directory is flat
on purpose: `inference.py` refuses to run unless `modeling_titans.py` sits beside it, because loading a
checkpoint against the wrong version of the architecture appears to work while being silently wrong.

**Data and weights.** The corpus was produced by the pipeline in Fang et al. (2026), *LLM-VeriOpt*, from the
LLVM and GCC test suites, and is not redistributed here. Fine-tuned checkpoints (~6 GB each) and per-row
prediction and verdict CSVs are not in the repo; their SHA-256 digests are in `runs/*/checkpoint/SHA256SUMS`
and `results/*/SHA256SUMS`.

## Acknowledgements

Supervised by Lev Mukhanov. The Titans architecture follows Behrouz, Zhong and Mirrokni (2025),
*Titans: Learning to Memorize at Test Time*; the implementation in `code/modeling_titans.py` is original to this
project. Built on Qwen2.5 (Apache 2.0), PyTorch, Hugging Face Transformers, Alive2 and Z3 (MIT), and LLVM.
