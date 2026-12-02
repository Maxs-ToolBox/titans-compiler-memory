# titans_bf16_slurm — RETRACTED

**This run's result is wrong. Do not cite it as a measurement of the architecture.**

It reported the Titans arm at **47.5% exact-match / 44.1% Alive2**, a 16.6-point deficit against
the baseline. That number measures a bug, not the memory.

**What went wrong.** The model was loaded in bf16, so the parameters *and* the Adam optimizer
states were stored in bf16 with no fp32 master copy. An Adam step at lr 2e-5 is below half an ulp
for any weight of magnitude >= 2^-7 (~0.0078), so round-to-nearest returned the original bits on
every step. The neural memory module therefore sat at its random initialisation for all 39,705
optimizer steps. It is measurable in the checkpoint: `memory.lr_gate.bias` and
`memory.decay_gate.bias` are bit-identical to their -2.0 init across all 28 layers.

Nothing looked wrong at the time, which is the point. `logs/trainer_state.json` in this directory
records a training loss falling normally from **15.4336** at step 10 to **0.0121** at step 39,700.
The loss curve is healthy; the memory simply never moved.

**Superseded by** `runs/titans_fp32/`, the same recipe with fp32 master weights, which reaches
82.5% exact / 62.5% Alive2. That fix (43.0% -> 62.5% Alive2) is the single largest effect in the
project, which is why this run is kept on the record rather than deleted.

**What is here:** the loss curve, TensorBoard events, model config, training args, and the
SHA256 digests of the checkpoint it produced.
**What is not:** the 8,746-row prediction and Alive2 CSVs, omitted for size. The headline numbers
remain in `results/summary.csv`, where this run's `status` column reads `RETRACTED`, and its
per-category Alive2 breakdown is in `results/alive2/_runs/slurm_runs__alive2_30s_plus_300s/`.

See §6 of the top-level README for the full account.
