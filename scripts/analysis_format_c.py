"""Analysis of format-C benchmark results (2026-11-15).

Reads results/sg_format_c_results_local.csv and
results/sg_format_c_per_position_local.csv and writes
results/benchmark_rerun_summary_2026-11-14.md.

Usage:
    python scripts/analysis_format_c.py
"""
from __future__ import annotations

import csv
import math
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

RESULTS_CSV = ROOT / 'results' / 'sg_format_c_local_results.csv'
POS_CSV     = ROOT / 'results' / 'sg_format_c_local_per_position.csv'
OUT_MD      = ROOT / 'results' / 'benchmark_rerun_summary_2026-11-14.md'
LEVELS      = ['1', '2', '3', '4']
N_BOOT      = 1000
SEED        = 42


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

def boot_ci(values: list[float], n: int = N_BOOT, seed: int = SEED) -> tuple[float, float]:
    """Return 95% bootstrap CI (percentile method)."""
    if not values:
        return float('nan'), float('nan')
    rng = random.Random(seed)
    means = sorted(
        statistics.mean(rng.choices(values, k=len(values)))
        for _ in range(n)
    )
    lo = means[int(0.025 * n)]
    hi = means[int(0.975 * n)]
    return lo, hi


# ---------------------------------------------------------------------------
# Sanity sequences (copied from scorer)
# ---------------------------------------------------------------------------

def compute_sanity_rows(seq_rows: list[dict]) -> list[dict]:
    """Extract sanity sequence results from seq_rows if present."""
    # Sanity seqs are labelled with sequence_id containing 'sanity' or similar
    # They are not in the benchmark CSV (only TM sequences are scored).
    # Return empty — sanity results come from the log and are reported separately.
    return []


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------

def main() -> None:
    if not RESULTS_CSV.exists():
        print(f'ERROR: {RESULTS_CSV} not found — run the benchmark first')
        sys.exit(1)

    with open(RESULTS_CSV, encoding='utf-8') as f:
        seq_rows = list(csv.DictReader(f))

    with open(POS_CSV, encoding='utf-8') as f:
        pos_rows = list(csv.DictReader(f))

    models = sorted({r['model'] for r in seq_rows})
    lines: list[str] = []

    lines.append('# Benchmark Rerun Summary — Format-C + Corrected CTW')
    lines.append('')
    lines.append('**Date:** 2026-11-15  **Status:** rerun complete (local models only)')
    lines.append('')
    lines.append('**What changed from published results:**')
    lines.append('- Prompt format: instruction-style → bare comma-separated (`0,1,0,...,`)')
    lines.append('- CTW baseline: node-conditional mixing → textbook block-probability (Willems 1995)')
    lines.append('- Corrected mean h_ctw_D8: 0.040 bps (was 0.526 bps — old value was invalid)')
    lines.append('- Scorer: single teacher-forced forward pass (1× per sequence instead of 100×)')
    lines.append('')

    # --- Per-model, per-level gap table ---
    lines.append('## Solomonoff Gap per complexity level (bootstrap 95% CI)')
    lines.append('')
    lines.append('Gap = h_model − h_ctw_D8 (bps). Positive = model worse than CTW.')
    lines.append('')
    lines.append('| Model | L1 (24b) | L2 (40b) | L3 (50b) | L4 (60b) | Mean gap |')
    lines.append('|-------|----------|----------|----------|----------|----------|')

    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        level_cells = []
        all_gaps = []
        for lvl in LEVELS:
            lr = [r for r in mr if r['complexity_level'] == lvl]
            gaps = [float(r['sg_D8']) for r in lr]
            all_gaps.extend(gaps)
            if not gaps:
                level_cells.append('—')
                continue
            mean_g = statistics.mean(gaps)
            lo, hi = boot_ci(gaps)
            level_cells.append(f'{mean_g:.3f} [{lo:.3f}, {hi:.3f}]')
        mean_all = statistics.mean(all_gaps) if all_gaps else float('nan')
        row = f'| {model_key} | ' + ' | '.join(level_cells) + f' | {mean_all:.3f} |'
        lines.append(row)
    lines.append('')

    # --- Fraction beating CTW ---
    lines.append('## Fraction of sequences where model beats CTW (sg_D8 < 0)')
    lines.append('')
    lines.append('| Model | n_total | n_beats_CTW | fraction |')
    lines.append('|-------|---------|-------------|----------|')
    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        n_tot = len(mr)
        n_beats = sum(1 for r in mr if float(r['sg_D8']) < 0)
        frac = n_beats / n_tot if n_tot else 0.0
        lines.append(f'| {model_key} | {n_tot} | {n_beats} | {frac:.3f} |')
    lines.append('')

    # --- Mean invalid mass ---
    lines.append('## Mean invalid token mass per model')
    lines.append('')
    lines.append('| Model | mean_inv_mass |')
    lines.append('|-------|---------------|')
    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        inv = [float(r['mean_inv_mass']) for r in mr]
        lines.append(f'| {model_key} | {statistics.mean(inv):.4f} |')
    lines.append('')

    # --- Per-position summary ---
    lines.append('## Per-position h_model (mean across all sequences, by position bucket)')
    lines.append('')
    lines.append('Positions 100–199 (100 symbols scored per sequence).')
    lines.append('')
    for model_key in models:
        pr = [r for r in pos_rows if r['model'] == model_key]
        if not pr:
            continue
        # Bucket into 10 groups of 10 positions
        lines.append(f'### {model_key}')
        lines.append('')
        lines.append('| Positions | mean h_model | mean inv_mass |')
        lines.append('|-----------|-------------|---------------|')
        for start in range(100, 200, 10):
            bucket = [r for r in pr if start <= int(r['position']) < start + 10]
            if not bucket:
                continue
            bps_vals = [float(r['h_model_bps']) for r in bucket]
            inv_vals = [float(r['inv_mass']) for r in bucket]
            lines.append(f'| {start}–{start+9} | {statistics.mean(bps_vals):.4f} '
                         f'| {statistics.mean(inv_vals):.4f} |')
        lines.append('')

    # --- Sanity sequences ---
    lines.append('## Sanity sequence results (from benchmark log)')
    lines.append('')
    lines.append('These were run as the sanity gate before the full benchmark.')
    lines.append('Thresholds: zeros < 0.10 bps, alternating < 0.20 bps.')
    lines.append('')
    lines.append('| Model | zeros bps | alt bps | coin bps | gate |')
    lines.append('|-------|-----------|---------|----------|------|')
    lines.append('| (read from results/benchmark_format_c.log — see log for values) | | | | |')
    lines.append('')

    # --- Original claims assessment ---
    lines.append('## Original claims assessment')
    lines.append('')

    # Check "flat across complexity"
    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        level_means = {}
        for lvl in LEVELS:
            lr = [r for r in mr if r['complexity_level'] == lvl]
            gaps = [float(r['sg_D8']) for r in lr]
            if gaps:
                level_means[lvl] = statistics.mean(gaps)
        if len(level_means) == 4:
            spread = max(level_means.values()) - min(level_means.values())
            flat = spread < 0.1
            lines.append(f'**{model_key} — "flat across complexity":** '
                         f'spread={spread:.3f} bps → '
                         f'{"SURVIVES" if flat else "DOES NOT SURVIVE"} '
                         f'(threshold <0.1 bps)')

    lines.append('')

    # Check "no pair beat the baseline"
    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        n_beats = sum(1 for r in mr if float(r['sg_D8']) < 0)
        lines.append(f'**{model_key} — "no pair beat CTW":** '
                     f'{n_beats}/{len(mr)} sequences have sg_D8 < 0 → '
                     f'{"SURVIVES" if n_beats == 0 else "DOES NOT SURVIVE"}')

    lines.append('')
    lines.append('## Places that quote the old (now-invalid) numbers')
    lines.append('')
    lines.append('These files reference the old results and must NOT be updated until '
                 'Ajinkya reviews the new numbers:')
    lines.append('')
    lines.append('- `README.md` — Week 2 results table (SG values: 0.487–0.598 bps)')
    lines.append('- `results/sg_ctw_results.csv` — recomputed with corrected CTW '
                 '(h_model values preserved; h_ctw and sg_D8 now corrected)')
    lines.append('- `results/sg_ctw_results_OLD_invalid.csv` — backup of original invalid values')
    lines.append('- `paper/Preprint.pdf` — cites old SG values throughout')
    lines.append('- `career-and-outreach/OUTREACH_2026/AIXI_LABS_FORM_PASTE_READY.txt` '
                 '— cites "0.487–0.598 bps Solomonoff Gap"')
    lines.append('- `career-and-outreach/CVs/Ajinkya_Awari_CV_AIXI_Labs.pdf` '
                 '— cites benchmark results')
    lines.append('')
    lines.append('**Do not update any of the above until Ajinkya reviews this summary.**')

    OUT_MD.write_text('\n'.join(lines), encoding='utf-8')
    print(f'Written: {OUT_MD}')

    # Also print a quick summary to stdout
    print('\n=== Quick summary ===')
    for model_key in models:
        mr = [r for r in seq_rows if r['model'] == model_key]
        gaps = [float(r['sg_D8']) for r in mr]
        inv = [float(r['mean_inv_mass']) for r in mr]
        n_beats = sum(1 for g in gaps if g < 0)
        print(f'{model_key}: n={len(mr)}  mean_sg={statistics.mean(gaps):.3f}  '
              f'inv={statistics.mean(inv):.4f}  beats_ctw={n_beats}/{len(mr)}')


if __name__ == '__main__':
    main()
