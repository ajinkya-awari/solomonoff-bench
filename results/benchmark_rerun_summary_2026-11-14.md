# Benchmark Rerun Summary — Format-C + Corrected CTW

**Date:** 2026-11-15  **Status:** rerun complete (local models only)
**Validation date:** 2026-11-18  **Validation status:** critical checks PASS (see section below)

**What changed from published results:**
- Prompt format: instruction-style → bare comma-separated (`0,1,0,...,`)
- CTW baseline: node-conditional mixing → textbook block-probability (Willems 1995)
- Corrected mean h_ctw_D8: 0.040 bps (was 0.526 bps — old value was invalid)
- Scorer: single teacher-forced forward pass (1× per sequence instead of 100×)

## Solomonoff Gap per complexity level (bootstrap 95% CI)

Gap = h_model − h_ctw_D8 (bps). Positive = model worse than CTW.

| Model | L1 (24b) | L2 (40b) | L3 (50b) | L4 (60b) | Mean gap |
|-------|----------|----------|----------|----------|----------|
| gpt2 | 0.181 [0.139, 0.226] | 0.292 [0.235, 0.349] | 0.299 [0.245, 0.358] | 0.296 [0.236, 0.353] | 0.267 |
| qwen-05 | -0.021 [-0.027, -0.016] | -0.023 [-0.028, -0.019] | -0.032 [-0.041, -0.024] | -0.034 [-0.045, -0.025] | -0.027 |

## Fraction of sequences where model beats CTW (sg_D8 < 0)

| Model | n_total | n_beats_CTW | fraction |
|-------|---------|-------------|----------|
| gpt2 | 300 | 81 | 0.270 |
| qwen-05 | 300 | 299 | 0.997 |

## Mean invalid token mass per model

| Model | mean_inv_mass |
|-------|---------------|
| gpt2 | 0.0038 |
| qwen-05 | 0.0008 |

## Per-position h_model (mean across all sequences, by position bucket)

Positions 100–199 (100 symbols scored per sequence).

### gpt2

| Positions | mean h_model | mean inv_mass |
|-----------|-------------|---------------|
| 100–109 | 0.3050 | 0.0041 |
| 110–119 | 0.3000 | 0.0041 |
| 120–129 | 0.3072 | 0.0041 |
| 130–139 | 0.3106 | 0.0040 |
| 140–149 | 0.3011 | 0.0039 |
| 150–159 | 0.3085 | 0.0038 |
| 160–169 | 0.3143 | 0.0037 |
| 170–179 | 0.2938 | 0.0036 |
| 180–189 | 0.3105 | 0.0036 |
| 190–199 | 0.3162 | 0.0036 |

### qwen-05

| Positions | mean h_model | mean inv_mass |
|-----------|-------------|---------------|
| 100–109 | 0.0231 | 0.0010 |
| 110–119 | 0.0189 | 0.0009 |
| 120–129 | 0.0211 | 0.0009 |
| 130–139 | 0.0113 | 0.0009 |
| 140–149 | 0.0110 | 0.0008 |
| 150–159 | 0.0093 | 0.0008 |
| 160–169 | 0.0093 | 0.0008 |
| 170–179 | 0.0061 | 0.0007 |
| 180–189 | 0.0096 | 0.0008 |
| 190–199 | 0.0061 | 0.0008 |

## Sanity sequence results (from benchmark log)

These were run as the sanity gate before the full benchmark.
Thresholds: zeros < 0.10 bps, alternating < 0.20 bps.
Values from `results/benchmark_format_c.log`, lines [09:13:34]–[18:00:09].

| Model | zeros bps | alt bps | coin bps | gate |
|-------|-----------|---------|----------|------|
| gpt2 | 0.0012 | 0.0021 | 0.0015 | PASSED |
| qwen-05 | 0.0005 | 0.0004 | 0.0001 | PASSED |

## Validation results (Kaggle T4, 2026-11-18)

Six checks were run on a private Kaggle T4 GPU kernel (Qwen2.5-0.5B and GPT-2, float16 primary;
Qwen2.5-0.5B also loaded in float32 for Check 1 reference). The benchmark CSV was produced
locally on CPU, float32 (confirmed from `results/benchmark_format_c.log`).

| Check | Result | Notes |
|-------|--------|-------|
| 1 — single-pass vs per-position equivalence (fp32) | **PASS** | max diff = 0.000029 bps, tol = 0.001 |
| 1 — single-pass vs per-position equivalence (fp16) | FAIL on 2/5 seqs | max diff = 0.019566 bps on fair-coin seqs, tol = 0.01 |
| 2 — fair-coin sanity (20 seqs, seed 1234) | **PASS** | qwen-05 mean = 1.029 bps; gpt2 = 1.208 bps |
| 3 — causal-masking leak test | **PASS** | max change for i ≤ j = 0.00e+00 across all 15 (seq, flip_j) pairs |
| 4 — periodicity contamination | INFO | 117/300 periodic (periods 1–16); see below |
| 5 — per-position trace | INFO | see trace in Kaggle log |

**Critical checks (1-fp32, 2, 3): ALL PASS.**

### Caveats

**fp16 numerical noise.** Check 1 fails at the 0.01 bps tolerance on two fair-coin (high-entropy)
sequences in float16, with max diff 0.0196 bps on fair-coin sequences; structured sequences (L1, L4)
pass at both tolerances (max diff < 0.001 bps). The full benchmark ran in float32 on CPU; the fp16
failure is relevant to any future GPU run that uses float16. For any float16 GPU run, the fp32
equivalence reference must be computed on CPU (not by reloading float32 on GPU while the float16
model is resident). See Kaggle plan below.

**CTW baseline implementation.** The benchmark CSV column `h_ctw_D8_bps` was produced by
`src/run_format_c_benchmark.py` using `CTW(depth=8).score_sequence(seq[:100], seq[100:])` —
correct warm-up. Verification on 5 sequences confirms the CSV values match `score_sequence`
to within 5e-7 bps (floating-point rounding only). The function `ctw_per_position` in
`scripts/validate_qwen_result.py` did NOT warm up (old version); this affected only the
per-position trace in Check 5 of the Kaggle validation run, where h=1.0000 at pos=100 was
incorrect. That function has been fixed to warm up on symbols 0–99; the corrected CTW value
at pos=100 for L1_0000 is 0.0075 bps and for L4_0000 is 0.0569 bps.

**CTW depth scope.** An earlier analysis script (`analysis_checks_4_and_3.py`) used a no-warm-up
loop that produced invalid D16/D32 values: D8=D16=D32 for all sequences, 4× worse than the
benchmark's D8. The cause: without warm-up, all context paths at depth ≥16 are unique across only
100 prediction steps, so the tree never learns. This was a bug in the analysis script; `ctw.py`
does not cap depth. With correct warm-up (`score_sequence`), CTW at depth 16 and 32 is 15–25%
better than D8 (D8 mean 0.0399, D16 mean 0.0335, D32 mean 0.0331 bps). Qwen-0.5B beats D16 on
292/300 and D32 on 291/300 sequences.

**Comparison across baselines (Qwen-0.5B, 300 sequences).**
- Beats CTW D8: 299/300. Beats CTW D16: 292/300. Beats CTW D32: 291/300.
- Beats gzip: 87/300 (29%). Mean h_model (0.013 bps) < mean gzip (0.036 bps), but Qwen loses
  on 213/300 individual sequences where gzip compresses aggressively. Qwen does not beat all baselines.
- GPT-2 beats gzip on 8/300.

**Periodicity and non-periodic subset.** 117/300 sequences are periodic with period ≤ 20 (by
design — simple TM programs produce periodic outputs). Qwen-0.5B beats CTW D8 on all 183 non-
periodic sequences as well as on 116/117 periodic ones. Removing periodic sequences does not
change the direction of the result. The non-periodic mean SG ranges from −0.019 (L1) to −0.031 (L4).

**What this result does not show.** Qwen-0.5B scores lower h_model than CTW D8 on this specific
dataset of 200-symbol TM-generated sequences, with CTW warmed on 100 context symbols. CTW D8
is not the theoretical Solomonoff predictor; it is a finite-depth approximation. The result does
not support the claim that the model beats the best universal predictor.

## Original claims assessment

**gpt2 — "flat across complexity":** spread=0.118 bps → DOES NOT SURVIVE (threshold <0.1 bps)
**qwen-05 — "flat across complexity":** spread=0.013 bps → SURVIVES (threshold <0.1 bps)

**gpt2 — "no pair beat CTW":** 81/300 sequences have sg_D8 < 0 → DOES NOT SURVIVE
**qwen-05 — "no pair beat CTW":** 299/300 sequences have sg_D8 < 0 → DOES NOT SURVIVE

## Places that quote the old (now-invalid) numbers

These files reference the old results and must NOT be updated until Ajinkya reviews the new numbers:

- `README.md` — Week 2 results table (SG values: 0.487–0.598 bps)
- `results/sg_ctw_results.csv` — recomputed with corrected CTW (h_model values preserved; h_ctw and sg_D8 now corrected)
- `results/sg_ctw_results_OLD_invalid.csv` — backup of original invalid values
- `paper/Preprint.pdf` — cites old SG values throughout
- `career-and-outreach/OUTREACH_2026/AIXI_LABS_FORM_PASTE_READY.txt` — cites "0.487–0.598 bps Solomonoff Gap"
- `career-and-outreach/CVs/Ajinkya_Awari_CV_AIXI_Labs.pdf` — cites benchmark results

**Do not update any of the above until Ajinkya reviews this summary.**
---

## Qwen2.5-1.5B and 3B local rerun — 2026-12-07

**Run date:** 2026-12-07  **Status:** complete
**Device:** Apple M6 MPS, float32 (MPS/CPU equivalence verified: max delta 0.00000004 bps/symbol on 5 sequences)
**Script:** `src/run_format_c_benchmark.py --single-pass --positions 100 --out-suffix local --device mps`
**Dataset:** `data/sequences_mvp.json` (300 sequences, same as the Nov-14 rerun)
**CTW recomputed from:** `data/sequences_full.json` + repo's own `CTW` class at D8/D16/D32
**Results appended to:** `results/sg_format_c_local_results.csv` (now 1200 data rows: gpt2, qwen-05, qwen-15, qwen-3b × 300 each)

### Per-model summary (all 4 models)

| model    |   n | mean h_model (bps) | mean inv_mass | mean CTW-D8 (bps) | mean SG-D8 (bps) | beats CTW-D8 | beats CTW-D16 | beats CTW-D32 |
|----------|----:|-------------------:|--------------:|------------------:|-----------------:|-------------:|--------------:|--------------:|
| gpt2     | 300 |           0.306715 |      0.003848 |          0.039944 |         +0.26677 |      81/300  |       81/300  |       81/300  |
| qwen-05  | 300 |           0.012571 |      0.000831 |          0.039944 |         −0.02737 |     299/300  |      292/300  |      291/300  |
| qwen-15  | 300 |           0.008470 |      0.000576 |          0.039944 |         −0.03147 |     299/300  |      299/300  |      299/300  |
| qwen-3b  | 300 |           0.006575 |      0.000504 |          0.039944 |         −0.03337 |     296/300  |      296/300  |      296/300  |

Negative SG-D8 = model beats CTW (lower bits/symbol than CTW-D8).

### Mean h_model per complexity level

| model    |       L1 |       L2 |       L3 |       L4 |
|----------|----------:|----------:|----------:|----------:|
| gpt2     | 0.215222 | 0.331841 | 0.340206 | 0.339590 |
| qwen-05  | 0.013934 | 0.016800 | 0.009378 | 0.010170 |
| qwen-15  | 0.006650 | 0.015939 | 0.005351 | 0.005940 |
| qwen-3b  | 0.004628 | 0.014101 | 0.003363 | 0.004207 |

### Interpretation

Qwen-1.5B beats CTW-D8 on 299/300 sequences (mean SG −0.031 bps); Qwen-3B on 296/300 (mean SG −0.033 bps).
Both confirm the qwen-05 finding: Qwen models are substantially better predictors than CTW-D8/D16/D32 on these TM-generated binary sequences.
GPT-2 continues to underperform CTW on most sequences (beats D8 on 81/300), consistent with the Nov-14 rerun.
No monotonic improvement with size from 1.5B to 3B on L2 sequences; likely a tokenization and sequence-structure interaction.

### Honest limits

- These are single-pass scores at positions 100–199 only; earlier context positions are not evaluated.
- Sequences were generated by a simple 2–8 state Turing machine simulator, not from a principled Kolmogorov complexity oracle.
- CTW at depth 8–32 is a weak baseline; this result does not imply LLMs beat a theoretically-optimal predictor.
- Float32 on Apple MPS; results verified equivalent to CPU (delta < 1e-7 bps).
