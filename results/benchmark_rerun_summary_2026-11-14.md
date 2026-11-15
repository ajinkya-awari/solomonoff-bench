# Benchmark Rerun Summary — Format-C + Corrected CTW

**Date:** 2026-11-15  **Status:** rerun complete (local models only)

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

| Model | zeros bps | alt bps | coin bps | gate |
|-------|-----------|---------|----------|------|
| (read from results/benchmark_format_c.log — see log for values) | | | | |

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