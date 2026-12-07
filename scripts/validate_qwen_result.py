"""Validate Qwen2.5-0.5B Format-C benchmark result (2026-11-16).

Six checks:
  1. Single-pass vs per-position equivalence on Qwen-05
     (5 seqs: 2 fair-coin, 2 L4, 1 L1; positions 100-199; tol 0.001 bps)
  2. Fair-coin sanity: 20 seqs, Qwen-05 + GPT-2, expected h_model ~1.0 bps
  3. Perturbation / causal-masking leak: flip symbol j in input;
     raw p0 at positions <= j must be unchanged; report separately for
     i < j, i == j, and i > j.
  4. Contamination: count sequences periodic with period <= 20;
     show h_model and h_ctw per group per complexity level.
  5. Per-position trace: 3 sequences, Qwen-05 vs CTW, positions 100-199.
  6. Rewrite benchmark_rerun_summary_2026-11-14.md with UNVERIFIED banner
     if any of checks 1-3 fail.

Run from project root (public-export/):
    python scripts/validate_qwen_result.py
"""
from __future__ import annotations

import csv
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))
sys.stdout.reconfigure(encoding='utf-8')

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from solomonoff_bench.baselines.ctw import CTW
from run_format_c_benchmark import (
    MODEL_IDS,
    binary_token_ids,
    format_c,
    score_position,
    single_pass_score,
    verify_token_alignment,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PREDICT_POSITIONS = list(range(100, 200))   # 100 positions scored per sequence
TOL_EQUIV      = 0.001    # bps, Check 1 tolerance
FAIR_THRESHOLD = 0.9      # Qwen fair-coin failure floor
N_FAIR_COIN    = 20
FAIR_SEED      = 1234     # seed for Check 2
EQUIV_SEED     = 42       # seed for Checks 1 & 3 fair-coin sequences
FLIP_POSITIONS = [120, 150, 180]  # positions to flip in Check 3
CONTEXT_LEN    = 100


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(model_key: str):
    model_id = MODEL_IDS[model_key]
    print(f'  Loading {model_key} ({model_id}) ...', flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True, dtype=dtype
    ).train(mode=False)
    bids = binary_token_ids(tok)
    ok, offset = verify_token_alignment(tok, bids)
    print(f'  Loaded in {time.time()-t0:.0f}s  dtype={dtype}  '
          f'align_ok={ok}  offset={offset}', flush=True)
    if not bids[0] or not bids[1]:
        print(f'  ERROR: no binary token IDs for {model_key}')
    return model, tok, bids, ok, offset


# ---------------------------------------------------------------------------
# Raw probability extractor (single-pass, returns p0_norm per position)
# ---------------------------------------------------------------------------

def raw_p0_single_pass(
    model, tok, bids: dict, seq: list[int],
    positions: list[int], offset: int,
) -> dict[int, float]:
    """Return {position: p0_norm} from one teacher-forced forward pass.

    p0_norm = P(bit=0) / (P(bit=0) + P(bit=1)), independent of true label.
    """
    max_pos = max(positions)
    prompt = format_c(seq[:max_pos])
    enc = tok(prompt, return_tensors='pt').to(next(model.parameters()).device)
    with torch.no_grad():
        logits = model(**enc).logits[0].float()
    result: dict[int, float] = {}
    for i in positions:
        logit_pos = offset + 2 * (i - 1) + 1
        probs = torch.softmax(logits[logit_pos], dim=-1)
        p0 = sum(probs[t].item() for t in bids[0])
        p1 = sum(probs[t].item() for t in bids[1])
        ptot = p0 + p1
        result[i] = (p0 / ptot) if ptot > 1e-9 else 0.5
    return result


# ---------------------------------------------------------------------------
# Per-position CTW helper
# ---------------------------------------------------------------------------

def ctw_per_position(seq: list[int], context_len: int = CONTEXT_LEN) -> dict[int, float]:
    """Return {position: h_ctw_bits} for positions context_len..199.

    Warms up the CTW tree on seq[0:context_len] before scoring, matching
    the approach in CTW.score_sequence() and in run_format_c_benchmark.py.
    The old version passed `context` to predict/update without warming up
    the tree, producing h=1.0 at the first prediction position.
    """
    ctw = CTW(depth=8)
    history: list[int] = []
    for bit in seq[:context_len]:
        ctw.update(history, bit)
        history.append(bit)
    out: dict[int, float] = {}
    for i in range(context_len, 200):
        p0, p1 = ctw.predict(history)
        h = -math.log2(max(p0 if seq[i] == 0 else p1, 1e-15))
        ctw.update(history, seq[i])
        history.append(seq[i])
        out[i] = h
    return out


# ---------------------------------------------------------------------------
# Periodicity helper
# ---------------------------------------------------------------------------

def find_period(seq: list[int], max_period: int = 20) -> int | None:
    """Return smallest period <= max_period if seq is exactly periodic, else None."""
    n = len(seq)
    for p in range(1, max_period + 1):
        if all(seq[i] == seq[i % p] for i in range(n)):
            return p
    return None


# ---------------------------------------------------------------------------
# CHECK 1: Single-pass vs per-position equivalence on Qwen-05
# ---------------------------------------------------------------------------

def check1_equivalence(
    model, tok, bids, offset,
    sequences_by_level: dict[str, list],
) -> tuple[bool, float]:
    print('\n' + '=' * 60)
    print('CHECK 1: Single-pass vs per-position equivalence (Qwen-05)')
    print(f'  5 sequences x {len(PREDICT_POSITIONS)} positions | tolerance={TOL_EQUIV} bps')
    print('=' * 60)

    rng = random.Random(EQUIV_SEED)
    fc_seqs = [[rng.randint(0, 1) for _ in range(200)] for _ in range(2)]
    l4_recs = sequences_by_level.get('4', [])[:2]
    l1_recs = sequences_by_level.get('1', [])[:1]

    test_cases: list[tuple[str, list[int]]] = (
        [('fair-coin-1', fc_seqs[0]), ('fair-coin-2', fc_seqs[1])]
        + [(r['sequence_id'], [int(c) for c in r['sequence']]) for r in l4_recs]
        + [(r['sequence_id'], [int(c) for c in r['sequence']]) for r in l1_recs]
    )

    all_pass = True
    all_max_diffs: list[float] = []

    for label, seq in test_cases:
        t0 = time.time()
        print(f'\n  Seq: {label}')

        # Single-pass
        sp_results = single_pass_score(model, tok, bids, seq, PREDICT_POSITIONS, offset)
        sp_dict = {pos: bps for pos, bps, _ in sp_results}

        # Per-position (reference) — always rerun, do not use benchmark CSV
        # (benchmark CSV also contains single-pass results)
        print(f'    Running per-position scorer ({len(PREDICT_POSITIONS)} forward passes) ...', flush=True)
        pp_dict: dict[int, float] = {}
        for pos in PREDICT_POSITIONS:
            bps, _ = score_position(model, tok, bids, seq[:pos], seq[pos])
            pp_dict[pos] = bps

        diffs = [abs(sp_dict[p] - pp_dict[p]) for p in PREDICT_POSITIONS]
        max_diff = max(diffs)
        mean_diff = statistics.mean(diffs)
        worst_pos = PREDICT_POSITIONS[diffs.index(max_diff)]
        all_max_diffs.append(max_diff)

        status = 'PASS' if max_diff < TOL_EQUIV else 'FAIL'
        if max_diff >= TOL_EQUIV:
            all_pass = False
        elapsed = time.time() - t0
        print(f'    max_diff={max_diff:.6f}  mean_diff={mean_diff:.6f}  '
              f'worst_pos={worst_pos}  [{status}]  ({elapsed:.0f}s)')

        # Print worst 3 positions if failing
        if max_diff >= TOL_EQUIV:
            top3 = sorted(zip(diffs, PREDICT_POSITIONS), reverse=True)[:3]
            for d, p in top3:
                print(f'      pos={p}: sp={sp_dict[p]:.6f}  pp={pp_dict[p]:.6f}  diff={d:.6f}')

    overall_max = max(all_max_diffs)
    result = 'PASS' if all_pass else 'FAIL'
    print(f'\nCHECK 1: {result}  overall_max_diff={overall_max:.6f}  tol={TOL_EQUIV}')
    return all_pass, overall_max


# ---------------------------------------------------------------------------
# CHECK 2: Fair-coin sanity
# ---------------------------------------------------------------------------

def check2_fair_coin(
    models: dict[str, tuple],
) -> tuple[bool, dict[str, float]]:
    print('\n' + '=' * 60)
    print('CHECK 2: Fair-coin sanity (Qwen-05 + GPT-2)')
    print(f'  {N_FAIR_COIN} sequences x {len(PREDICT_POSITIONS)} positions | seed={FAIR_SEED}')
    print('=' * 60)

    rng = random.Random(FAIR_SEED)
    fair_seqs = [[rng.randint(0, 1) for _ in range(200)] for _ in range(N_FAIR_COIN)]

    all_pass = True
    mean_h_per_model: dict[str, float] = {}

    for model_key, (model, tok, bids, ok, offset) in models.items():
        bps_list: list[float] = []
        for seq in fair_seqs:
            sp = single_pass_score(model, tok, bids, seq, PREDICT_POSITIONS, offset)
            bps_list.append(statistics.mean(b for _, b, _ in sp))

        mean_h = statistics.mean(bps_list)
        std_h = statistics.stdev(bps_list) if len(bps_list) > 1 else 0.0
        min_h, max_h = min(bps_list), max(bps_list)
        mean_h_per_model[model_key] = mean_h

        fail_cond = (model_key == 'qwen-05') and (mean_h < FAIR_THRESHOLD)
        if fail_cond:
            all_pass = False
        status = 'FAIL (leak suspected)' if fail_cond else 'PASS'
        print(f'  {model_key}: mean={mean_h:.4f}  std={std_h:.4f}  '
              f'min={min_h:.4f}  max={max_h:.4f}  [{status}]')

    result = 'PASS' if all_pass else 'FAIL'
    print(f'\nCHECK 2: {result}  (threshold for qwen-05: mean >= {FAIR_THRESHOLD})')
    return all_pass, mean_h_per_model


# ---------------------------------------------------------------------------
# CHECK 3: Perturbation / causal-masking leak
# ---------------------------------------------------------------------------

def check3_perturbation(
    model, tok, bids, offset,
    sequences_by_level: dict[str, list],
) -> tuple[bool, float]:
    print('\n' + '=' * 60)
    print('CHECK 3: Perturbation / causal-masking leak (single-pass, Qwen-05)')
    print(f'  5 sequences x flip_j in {FLIP_POSITIONS}')
    print('=' * 60)
    print('  Expectation: p0_norm at positions i <= j unchanged when seq[j] flipped.')
    print('  For i <  j: change must be ~0 (not in causal prefix)')
    print('  For i == j: change must be ~0 (token at j not in causal prefix for logit j-1)')
    print('  For i >  j: change expected (token at j IS in causal prefix)')

    rng = random.Random(EQUIV_SEED)
    fc_seqs = [[rng.randint(0, 1) for _ in range(200)] for _ in range(2)]
    l4_seqs = [[int(c) for c in r['sequence']]
               for r in sequences_by_level.get('4', [])[:2]]
    l1_seqs = [[int(c) for c in r['sequence']]
               for r in sequences_by_level.get('1', [])[:1]]
    test_seqs = fc_seqs + l4_seqs + l1_seqs  # 5 sequences

    all_pass = True
    global_max_leq_j: list[float] = []

    for seq_idx, seq in enumerate(test_seqs):
        seq_label = ['fc1', 'fc2', 'l4-0', 'l4-1', 'l1-0'][seq_idx]
        for j in FLIP_POSITIONS:
            if j not in PREDICT_POSITIONS:
                continue

            orig_p0 = raw_p0_single_pass(model, tok, bids, seq, PREDICT_POSITIONS, offset)

            flipped = list(seq)
            flipped[j] = 1 - flipped[j]
            flip_p0 = raw_p0_single_pass(model, tok, bids, flipped, PREDICT_POSITIONS, offset)

            changes_lt_j  = [abs(orig_p0[i] - flip_p0[i]) for i in PREDICT_POSITIONS if i < j]
            change_at_j   = abs(orig_p0[j] - flip_p0[j]) if j in orig_p0 else 0.0
            changes_gt_j  = [abs(orig_p0[i] - flip_p0[i]) for i in PREDICT_POSITIONS if i > j]

            max_lt_j  = max(changes_lt_j)  if changes_lt_j  else 0.0
            max_gt_j  = max(changes_gt_j)  if changes_gt_j  else float('nan')
            max_leq_j = max(max_lt_j, change_at_j)
            global_max_leq_j.append(max_leq_j)

            # Fail if anything at or before j changed by > 1e-5
            # (floating-point zero; exact bitwise equality expected for causal masking)
            if max_leq_j > 1e-5:
                all_pass = False
                note = 'LEAK'
            else:
                note = 'ok'

            print(f'  seq={seq_label} flip_j={j}: '
                  f'max_change_i<j={max_lt_j:.2e}  '
                  f'change_i=j={change_at_j:.2e}  '
                  f'max_change_i>j={max_gt_j:.4f}  [{note}]')

    overall_max = max(global_max_leq_j) if global_max_leq_j else 0.0
    result = 'PASS' if all_pass else 'FAIL'
    print(f'\nCHECK 3: {result}  overall_max_change_leq_j={overall_max:.2e}  threshold=1e-5')
    return all_pass, overall_max


# ---------------------------------------------------------------------------
# CHECK 4: Contamination (periodic sequences)
# ---------------------------------------------------------------------------

def check4_contamination(all_records: list[dict]) -> tuple[int, int]:
    print('\n' + '=' * 60)
    print('CHECK 4: Contamination (sequences periodic with period <= 20)')
    print('=' * 60)

    results_csv = ROOT / 'results' / 'sg_format_c_local_results.csv'
    sg_data: dict[str, dict] = {}
    if results_csv.exists():
        with open(results_csv, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                sid = row['sequence_id']
                if sid not in sg_data:
                    sg_data[sid] = {}
                sg_data[sid][row['model']] = {
                    'h_model': float(row['h_model_bps']),
                    'h_ctw':   float(row['h_ctw_D8_bps']),
                    'sg':      float(row['sg_D8']),
                }
    else:
        print('  WARNING: results CSV not found — no SG data for groups')

    periodic_recs: list[dict] = []
    nonperiodic_recs: list[dict] = []
    for rec in all_records:
        seq = [int(c) for c in rec['sequence']]
        period = find_period(seq)
        entry = {
            'seq_id': rec['sequence_id'],
            'level': str(rec['complexity_level']),
            'period': period,
            'data': sg_data.get(rec['sequence_id'], {}),
        }
        (periodic_recs if period is not None else nonperiodic_recs).append(entry)

    print(f'  Periodic (period <= 20): {len(periodic_recs)}')
    if periodic_recs:
        period_counts: dict[int, int] = {}
        for e in periodic_recs:
            p = e['period']
            period_counts[p] = period_counts.get(p, 0) + 1
        for p in sorted(period_counts):
            print(f'    period={p}: {period_counts[p]} sequences')
    print(f'  Non-periodic: {len(nonperiodic_recs)}')

    for group_label, group in [('PERIODIC', periodic_recs), ('NON-PERIODIC', nonperiodic_recs)]:
        if not group:
            continue
        print(f'\n  --- {group_label} ({len(group)} sequences) ---')
        print(f'  {"Model":<10} {"Level":<6} {"n":>4} {"h_model":>8} {"h_ctw":>8} {"sg":>8}')
        print(f'  {"-"*10} {"-"*6} {"-"*4} {"-"*8} {"-"*8} {"-"*8}')
        for model_key in ('gpt2', 'qwen-05'):
            for level in ['1', '2', '3', '4']:
                entries = [e for e in group if e['level'] == level and model_key in e['data']]
                if not entries:
                    continue
                h_ms = [e['data'][model_key]['h_model'] for e in entries]
                h_cs = [e['data'][model_key]['h_ctw']   for e in entries]
                sgs  = [e['data'][model_key]['sg']       for e in entries]
                print(f'  {model_key:<10} L{level:<5} {len(entries):>4} '
                      f'{statistics.mean(h_ms):>8.4f} '
                      f'{statistics.mean(h_cs):>8.4f} '
                      f'{statistics.mean(sgs):>+8.4f}')

    print('\nCHECK 4: INFO (no pass/fail threshold; inspect numbers above)')
    return len(periodic_recs), len(nonperiodic_recs)


# ---------------------------------------------------------------------------
# CHECK 5: Per-position trace
# ---------------------------------------------------------------------------

def check5_trace(
    model, tok, bids, offset,
    all_records: list[dict],
) -> None:
    print('\n' + '=' * 60)
    print('CHECK 5: Per-position trace (3 sequences, Qwen-05 vs CTW)')
    print('=' * 60)

    # Pick: first L1, first L4, sequence with most negative SG (Qwen-05)
    l1_rec = next((r for r in all_records if str(r['complexity_level']) == '1'), None)
    l4_rec = next((r for r in all_records if str(r['complexity_level']) == '4'), None)

    # Most-negative SG from results CSV
    results_csv = ROOT / 'results' / 'sg_format_c_local_results.csv'
    best_sg_id: str | None = None
    best_sg = float('inf')
    if results_csv.exists():
        with open(results_csv, encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['model'] == 'qwen-05':
                    sg = float(row['sg_D8'])
                    if sg < best_sg:
                        best_sg = sg
                        best_sg_id = row['sequence_id']
    best_rec = next((r for r in all_records if r['sequence_id'] == best_sg_id), l4_rec)

    seqs_to_trace: list[tuple[str, list[int]]] = []
    for label, rec in [
        ('L1', l1_rec), ('L4', l4_rec), (f'best-qwen(sg={best_sg:.3f})', best_rec)
    ]:
        if rec is not None:
            seqs_to_trace.append((label, [int(c) for c in rec['sequence']]))

    for label, seq in seqs_to_trace:
        print(f'\n  Sequence: {label}')
        sp = single_pass_score(model, tok, bids, seq, PREDICT_POSITIONS, offset)
        sp_dict = {pos: bps for pos, bps, _ in sp}
        ctw_dict = ctw_per_position(seq)

        print(f'  {"pos":>4}  {"qwen_h":>8}  {"ctw_h":>8}  {"sg":>8}')
        print(f'  {"----":>4}  {"------":>8}  {"-----":>8}  {"----":>8}')
        for pos in range(100, 200, 10):
            h_m = sp_dict.get(pos, float('nan'))
            h_c = ctw_dict.get(pos, float('nan'))
            sg = h_m - h_c
            print(f'  {pos:>4}  {h_m:>8.4f}  {h_c:>8.4f}  {sg:>+8.4f}')

        mean_h_m = statistics.mean(sp_dict[p] for p in PREDICT_POSITIONS if p in sp_dict)
        mean_h_c = statistics.mean(ctw_dict[p] for p in PREDICT_POSITIONS if p in ctw_dict)
        print(f'  MEAN  {mean_h_m:>8.4f}  {mean_h_c:>8.4f}  {mean_h_m - mean_h_c:>+8.4f}')

    print('\nCHECK 5: INFO (trace complete)')


# ---------------------------------------------------------------------------
# CHECK 6: Rewrite summary
# ---------------------------------------------------------------------------

def check6_rewrite_summary(checks_passed: dict[str, bool]) -> None:
    print('\n' + '=' * 60)
    print('CHECK 6: Rewrite benchmark_rerun_summary_2026-11-14.md')
    print('=' * 60)

    summary_path = ROOT / 'results' / 'benchmark_rerun_summary_2026-11-14.md'
    if not summary_path.exists():
        print(f'  SKIP: {summary_path} not found')
        return

    critical = all(checks_passed.get(k, False) for k in ('check1', 'check2', 'check3'))
    content = summary_path.read_text(encoding='utf-8')

    # Remove any existing status banner
    lines = content.split('\n')
    lines = [l for l in lines if not l.startswith('> **QWEN-05 RESULT STATUS:')]
    content = '\n'.join(lines)

    failed_checks = [k for k in ('check1', 'check2', 'check3') if not checks_passed.get(k, False)]
    if critical:
        banner = (
            '> **QWEN-05 RESULT STATUS: VERIFIED** — checks 1 (equivalence), '
            '2 (fair-coin), and 3 (causal masking) all passed. '
            'Result is provisionally valid; Kaggle 1.5B/3B runs are unblocked.\n'
        )
    else:
        fc_names = {'check1': '1 (equivalence)', 'check2': '2 (fair-coin)', 'check3': '3 (causal masking)'}
        failed_str = ', '.join(fc_names[k] for k in failed_checks)
        banner = (
            f'> **QWEN-05 RESULT STATUS: UNVERIFIED** — check(s) {failed_str} failed. '
            'Do not use Qwen-05 results for outreach or Kaggle until checks 1–3 all pass.\n'
        )

    # Insert after first heading
    lines = content.split('\n')
    insert_at = next((i for i, l in enumerate(lines) if l.startswith('# ')), 0)
    lines.insert(insert_at + 1, '')
    lines.insert(insert_at + 2, banner)
    content = '\n'.join(lines)

    # Remove unqualified "comprehensively beats CTW" claim if unverified
    if not critical:
        content = content.replace(
            'Qwen-05 comprehensively beats CTW',
            'Qwen-05 appears to beat CTW (UNVERIFIED — validation checks incomplete)'
        )

    summary_path.write_text(content, encoding='utf-8')
    action = 'VERIFIED banner' if critical else 'UNVERIFIED banner'
    print(f'  {action} written to {summary_path.name}')
    if not critical:
        print(f'  Failed checks: {failed_str}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print('=' * 60)
    print('Qwen-05 Format-C Benchmark Validation — 2026-11-16')
    print(f'Device: {"CUDA" if torch.cuda.is_available() else "CPU"}')
    print('=' * 60)

    # Load dataset
    data_path = ROOT / 'data' / 'sequences_mvp.json'
    with open(data_path, encoding='utf-8') as f:
        all_records = json.load(f)['records']
    print(f'Dataset: {len(all_records)} sequences')

    sequences_by_level: dict[str, list] = {str(k): [] for k in range(1, 5)}
    for r in all_records:
        sequences_by_level[str(r['complexity_level'])].append(r)

    # Load models
    print('\nLoading models ...')
    qwen_model, qwen_tok, qwen_bids, qwen_ok, qwen_offset = load_model('qwen-05')
    gpt2_model, gpt2_tok, gpt2_bids, gpt2_ok, gpt2_offset = load_model('gpt2')

    if not qwen_ok:
        print('FATAL: Qwen-05 token alignment failed — cannot proceed with checks 1-3-5')
        sys.exit(1)
    if not gpt2_ok:
        print('WARNING: GPT-2 token alignment failed — Check 2 GPT-2 result unreliable')

    checks_passed: dict[str, bool] = {}

    # Check 1
    c1_pass, c1_max = check1_equivalence(
        qwen_model, qwen_tok, qwen_bids, qwen_offset, sequences_by_level)
    checks_passed['check1'] = c1_pass

    # Check 2
    c2_pass, c2_means = check2_fair_coin({
        'qwen-05': (qwen_model, qwen_tok, qwen_bids, qwen_ok, qwen_offset),
        'gpt2':    (gpt2_model, gpt2_tok, gpt2_bids, gpt2_ok, gpt2_offset),
    })
    checks_passed['check2'] = c2_pass

    # Check 3
    c3_pass, c3_max = check3_perturbation(
        qwen_model, qwen_tok, qwen_bids, qwen_offset, sequences_by_level)
    checks_passed['check3'] = c3_pass

    # Check 4 (info only)
    n_periodic, n_nonperiodic = check4_contamination(all_records)

    # Check 5 (info only)
    check5_trace(qwen_model, qwen_tok, qwen_bids, qwen_offset, all_records)

    # Check 6 (write to file)
    check6_rewrite_summary(checks_passed)

    # Final summary
    print('\n' + '=' * 60)
    print('VALIDATION SUMMARY')
    print('=' * 60)
    print(f'Check 1 (equiv):        {"PASS" if c1_pass else "FAIL"}  '
          f'max_diff={c1_max:.6f} bps  tol={TOL_EQUIV}')
    print(f'Check 2 (fair-coin):    {"PASS" if c2_pass else "FAIL"}  '
          f'qwen={c2_means.get("qwen-05", float("nan")):.4f} bps  '
          f'gpt2={c2_means.get("gpt2", float("nan")):.4f} bps')
    print(f'Check 3 (causal mask):  {"PASS" if c3_pass else "FAIL"}  '
          f'max_change_leq_j={c3_max:.2e}')
    print(f'Check 4 (contamination): INFO  periodic={n_periodic}  non-periodic={n_nonperiodic}')
    print(f'Check 5 (trace):        INFO  (see trace above)')
    print()

    all_crit = all(checks_passed.get(k, False) for k in ('check1', 'check2', 'check3'))
    if all_crit:
        print('CRITICAL CHECKS 1-3: ALL PASS')
        print('  Qwen-05 result is provisionally valid.')
        print('  Kaggle runs with 1.5B/3B are unblocked (subject to Ajinkya review).')
    else:
        failed = [k for k in ('check1', 'check2', 'check3') if not checks_passed.get(k, False)]
        print(f'CRITICAL CHECKS 1-3: FAIL (failed: {", ".join(failed)})')
        print('  Fix the failing check(s) before any Kaggle run or outreach.')
        print('  Results/benchmark_rerun_summary_2026-11-14.md marked UNVERIFIED.')


if __name__ == '__main__':
    main()
