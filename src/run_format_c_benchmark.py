"""Format-C benchmark scorer — corrected rerun (2026-11-14).

Usage (sanity gate only):
    python src/run_format_c_benchmark.py --model gpt2 --sanity-only

Usage (full run, sampled positions for local CPU):
    python src/run_format_c_benchmark.py --model gpt2 --positions 10

Usage (full run, all positions — for Kaggle T4):
    python src/run_format_c_benchmark.py --model qwen-3b --positions 100

Outputs written to results/sg_format_c_results.csv and
results/sg_format_c_per_position.csv (appended per model).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from solomonoff_bench.baselines.ctw import CTW

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MODEL_IDS = {
    'gpt2':      'openai-community/gpt2',
    'qwen-05':   'Qwen/Qwen2.5-0.5B',
    'qwen-15':   'Qwen/Qwen2.5-1.5B',
    'qwen-3b':   'Qwen/Qwen2.5-3B',
}

SANITY_SEQS = {
    'zeros': [0] * 200,
    'alt':   [i % 2 for i in range(200)],
    'coin':  [random.Random(7).randint(0, 1) for _ in range(200)],
}

SANITY_GATES = {
    'zeros': 0.10,
    'alt':   0.20,
}

CONTEXT_LEN  = 100
PREDICT_LEN  = 100
MAX_TOK_LEN  = 512

LOG_PATH = ROOT / 'results' / 'benchmark_format_c.log'


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def log(msg: str) -> None:
    ts = time.strftime('%H:%M:%S')
    line = f'[{ts}] {msg}'
    print(line, flush=True)
    with open(LOG_PATH, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def format_c(prefix: list[int]) -> str:
    """Bare comma-separated digits with trailing comma."""
    return ','.join(str(b) for b in prefix) + ','


def binary_token_ids(tok) -> dict[int, list[int]]:
    """Return {0: [token_ids...], 1: [token_ids...]} for bare digit tokens."""
    out: dict[int, list[int]] = {0: [], 1: []}
    for text, tid in tok.get_vocab().items():
        s = text.replace('Ġ', '').replace('▁', '').strip()
        if s == '0':
            out[0].append(tid)
        elif s == '1':
            out[1].append(tid)
    return out


def score_position(
    model,
    tok,
    bids: dict[int, list[int]],
    prefix: list[int],
    true_bit: int,
) -> tuple[float, float]:
    """Return (neg_log2_prob, invalid_mass) for one prediction position."""
    prompt = format_c(prefix)
    enc = tok(prompt, return_tensors='pt', truncation=True, max_length=MAX_TOK_LEN)
    enc = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits[0, -1, :]
    probs = torch.softmax(logits, dim=-1)
    p0 = sum(probs[i].item() for i in bids[0])
    p1 = sum(probs[i].item() for i in bids[1])
    p_total = p0 + p1
    inv_mass = 1.0 - p_total
    if p_total < 1e-9:
        return 1.0, 1.0
    p_norm = (p0 / p_total) if true_bit == 0 else (p1 / p_total)
    return -math.log2(max(p_norm, 1e-9)), inv_mass


def score_sequence(
    model,
    tok,
    bids: dict[int, list[int]],
    seq: list[int],
    positions: list[int],
) -> tuple[float, float, list[tuple[int, float, float]]]:
    """Score a sequence at the given positions.

    Returns:
        mean_bps, mean_inv_mass, per_pos_records
        where per_pos_records = [(position, bps, inv_mass), ...]
    """
    per_pos: list[tuple[int, float, float]] = []
    for i in positions:
        nll, inv = score_position(model, tok, bids, seq[:i], seq[i])
        per_pos.append((i, nll, inv))
    bps = sum(r[1] for r in per_pos) / len(per_pos)
    inv = sum(r[2] for r in per_pos) / len(per_pos)
    return bps, inv, per_pos


# ---------------------------------------------------------------------------
# Single-pass scoring (teacher-forced; one forward pass per sequence)
# ---------------------------------------------------------------------------

def _get_comma_token_id(tok) -> int | None:
    """Return the single token id for a bare comma, or None if multi-token."""
    ids = tok(',', return_tensors='pt', add_special_tokens=False)['input_ids'][0].tolist()
    return ids[0] if len(ids) == 1 else None


def verify_token_alignment(tok, bids: dict[int, list[int]]) -> tuple[bool, int]:
    """Check that format_c tokenizes as (digit, comma) pairs uniformly.

    Returns (is_valid, offset) where offset = leading special tokens (0 or 1).
    """
    comma_id = _get_comma_token_id(tok)
    if comma_id is None:
        return False, 0
    test_seq = [0, 1, 0, 1, 0]
    ids = tok(format_c(test_seq), return_tensors='pt')['input_ids'][0].tolist()
    for offset in range(3):
        if offset + 2 * len(test_seq) > len(ids):
            break
        ok = all(
            ids[offset + 2 * k] in bids[bit] and ids[offset + 2 * k + 1] == comma_id
            for k, bit in enumerate(test_seq)
        )
        if ok:
            return True, offset
    return False, 0


def single_pass_score(
    model,
    tok,
    bids: dict[int, list[int]],
    seq: list[int],
    positions: list[int],
    offset: int,
) -> list[tuple[int, float, float]]:
    """Score positions via one teacher-forced forward pass.

    Assumes verify_token_alignment passed: each digit and comma is exactly 1 token.
    logit at position (offset + 2*(i-1) + 1) predicts seq[i].
    """
    max_pos = max(positions)
    prompt = format_c(seq[:max_pos])
    enc = tok(prompt, return_tensors='pt').to(next(model.parameters()).device)
    with torch.no_grad():
        logits = model(**enc).logits[0].float()  # [n_tokens, vocab]
    results: list[tuple[int, float, float]] = []
    for i in positions:
        logit_pos = offset + 2 * (i - 1) + 1
        probs = torch.softmax(logits[logit_pos], dim=-1)
        p0 = sum(probs[t].item() for t in bids[0])
        p1 = sum(probs[t].item() for t in bids[1])
        ptot = p0 + p1
        inv = 1.0 - ptot
        if ptot < 1e-9:
            results.append((i, 1.0, 1.0))
            continue
        pn = (p0 / ptot) if seq[i] == 0 else (p1 / ptot)
        results.append((i, -math.log2(max(pn, 1e-9)), inv))
    return results


def score_sequence_single_pass(
    model,
    tok,
    bids: dict[int, list[int]],
    seq: list[int],
    positions: list[int],
    offset: int,
) -> tuple[float, float, list[tuple[int, float, float]]]:
    per_pos = single_pass_score(model, tok, bids, seq, positions, offset)
    bps = sum(r[1] for r in per_pos) / len(per_pos)
    inv = sum(r[2] for r in per_pos) / len(per_pos)
    return bps, inv, per_pos


# ---------------------------------------------------------------------------
# Sanity gate
# ---------------------------------------------------------------------------

def run_sanity_gate(model, tok, bids, model_key: str) -> bool:
    log(f'--- Sanity gate for {model_key} ---')
    all_pass = True
    for sname, seq in SANITY_SEQS.items():
        bps, inv, _ = score_sequence(model, tok, bids, seq, [100, 150, 190])
        threshold = SANITY_GATES.get(sname)
        if threshold is not None:
            status = 'OK' if bps < threshold else 'FAIL'
            if bps >= threshold:
                all_pass = False
        else:
            status = f'(coin, no hard gate)'
        log(f'  {sname:6s}: bps={bps:.4f}  inv={inv:.4f}  {status}')
    if all_pass:
        log(f'  Gate PASSED for {model_key}')
    else:
        log(f'  Gate FAILED for {model_key} — do not proceed with full run')
    return all_pass


# ---------------------------------------------------------------------------
# Full benchmark run
# ---------------------------------------------------------------------------

def run_benchmark(
    model,
    tok,
    bids: dict[int, list[int]],
    sequences: list[dict],
    model_key: str,
    positions: list[int],
    use_single_pass: bool = False,
    sp_offset: int = 0,
    out_name: str = 'sg_format_c',
) -> None:
    out_seq = ROOT / 'results' / f'{out_name}_results.csv'
    out_pos = ROOT / 'results' / f'{out_name}_per_position.csv'

    seq_writer = None
    pos_writer = None
    seq_fh = None
    pos_fh = None

    # Append mode so multiple model runs can be collected
    seq_exists = out_seq.exists()
    pos_exists = out_pos.exists()

    seq_fh = open(out_seq, 'a', newline='', encoding='utf-8')
    pos_fh = open(out_pos, 'a', newline='', encoding='utf-8')

    seq_fields = ['model', 'sequence_id', 'complexity_level',
                  'h_model_bps', 'mean_inv_mass', 'h_ctw_D8_bps', 'sg_D8']
    pos_fields = ['model', 'sequence_id', 'complexity_level',
                  'position', 'h_model_bps', 'inv_mass']

    seq_writer = csv.DictWriter(seq_fh, fieldnames=seq_fields)
    pos_writer = csv.DictWriter(pos_fh, fieldnames=pos_fields)

    if not seq_exists:
        seq_writer.writeheader()
    if not pos_exists:
        pos_writer.writeheader()

    t0 = time.time()
    total = len(sequences)
    for idx, rec in enumerate(sequences):
        seq_id = rec['sequence_id']
        level = int(rec['complexity_level'])
        seq = [int(c) for c in rec['sequence']]

        if use_single_pass:
            h_model, mean_inv, per_pos = score_sequence_single_pass(
                model, tok, bids, seq, positions, sp_offset)
        else:
            h_model, mean_inv, per_pos = score_sequence(
                model, tok, bids, seq, positions)

        h_ctw = CTW(depth=8).score_sequence(
            seq[:CONTEXT_LEN], seq[CONTEXT_LEN:]
        )['h_ctw_bits_per_sym']

        sg = h_model - h_ctw

        seq_writer.writerow({
            'model': model_key,
            'sequence_id': seq_id,
            'complexity_level': level,
            'h_model_bps': round(h_model, 6),
            'mean_inv_mass': round(mean_inv, 6),
            'h_ctw_D8_bps': round(h_ctw, 6),
            'sg_D8': round(sg, 6),
        })
        seq_fh.flush()

        for pos, bps_p, inv_p in per_pos:
            pos_writer.writerow({
                'model': model_key,
                'sequence_id': seq_id,
                'complexity_level': level,
                'position': pos,
                'h_model_bps': round(bps_p, 6),
                'inv_mass': round(inv_p, 6),
            })
        pos_fh.flush()

        if (idx + 1) % 25 == 0 or idx == total - 1:
            elapsed = time.time() - t0
            rate = (idx + 1) / elapsed
            remaining = (total - idx - 1) / rate if rate > 0 else 0
            log(f'  {idx+1}/{total} seqs done  '
                f'elapsed={elapsed:.0f}s  eta={remaining:.0f}s  '
                f'last_bps={h_model:.3f}  last_inv={mean_inv:.4f}')

    seq_fh.close()
    pos_fh.close()
    log(f'Done. Total: {time.time()-t0:.0f}s')


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Format-C benchmark scorer')
    parser.add_argument('--model', required=True,
                        choices=list(MODEL_IDS), help='Model key')
    parser.add_argument('--sanity-only', action='store_true',
                        help='Run sanity gate only, then exit')
    parser.add_argument('--positions', type=int, default=10,
                        help='Number of prediction positions to sample '
                             '(10=every 10th, 100=all). Default: 10')
    parser.add_argument('--single-pass', action='store_true',
                        help='Score full sequence in one teacher-forced forward pass')
    parser.add_argument('--out-suffix', default='',
                        help='Suffix for output CSV names (e.g. "local" -> sg_format_c_local_*)')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'mps'],
                        help='Device to run inference on (default: cpu)')
    return parser


def main() -> None:
    sys.stdout.reconfigure(encoding='utf-8')
    parser = build_parser()
    args = parser.parse_args()

    model_id = MODEL_IDS[args.model]
    device = args.device
    out_name = ('sg_format_c_' + args.out_suffix.strip('_')) if args.out_suffix else 'sg_format_c'
    log(f'=== Format-C Benchmark  model={args.model}  id={model_id} ===')
    log(f'positions={args.positions}  sanity_only={args.sanity_only}  '
        f'single_pass={args.single_pass}  out={out_name}  device={device}')

    # Load model — always float32 (float16 failed equivalence check on 2026-11-18)
    log('Loading tokeniser and model...')
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        trust_remote_code=True,
        torch_dtype=torch.float32,
    ).to(device).train(mode=False)
    log(f'Loaded in {time.time()-t0:.0f}s  dtype=float32  device={device}')

    bids = binary_token_ids(tok)
    log(f'Binary token IDs: 0={bids[0]}  1={bids[1]}')
    if not bids[0] or not bids[1]:
        log('ERROR: no binary token IDs found — aborting')
        sys.exit(1)

    sp_offset = 0
    if args.single_pass:
        ok, sp_offset = verify_token_alignment(tok, bids)
        if not ok:
            log('ERROR: token alignment check failed — cannot use --single-pass')
            sys.exit(1)
        log(f'Single-pass alignment OK  offset={sp_offset}')

    # Sanity gate
    gate_pass = run_sanity_gate(model, tok, bids, args.model)
    if args.sanity_only:
        sys.exit(0 if gate_pass else 1)
    if not gate_pass:
        log('Sanity gate FAILED — aborting full run')
        sys.exit(1)

    # Build position list
    if args.positions == 100:
        positions = list(range(CONTEXT_LEN, CONTEXT_LEN + PREDICT_LEN))
    else:
        step = PREDICT_LEN // args.positions
        positions = list(range(CONTEXT_LEN, CONTEXT_LEN + PREDICT_LEN, step))
        positions = positions[:args.positions]
    log(f'Scoring at {len(positions)} positions: {positions[:5]}…{positions[-3:]}')

    # Load dataset
    data_path = ROOT / 'data' / 'sequences_mvp.json'
    with open(data_path, encoding='utf-8') as f:
        records = json.load(f)['records']
    log(f'Dataset: {len(records)} sequences')

    run_benchmark(model, tok, bids, records, args.model, positions,
                  use_single_pass=args.single_pass,
                  sp_offset=sp_offset,
                  out_name=out_name)


if __name__ == '__main__':
    main()
