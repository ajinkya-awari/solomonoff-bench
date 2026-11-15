"""Kaggle T4 — Format-C Full Benchmark Rerun (2026-11-14, updated 2026-11-15).

Run this as a Kaggle script (Python, GPU T4 x2 or T4 x1).
Expected runtime: ~30 min for all 3 models x 300 sequences x 100 positions
                  (single-pass mode: 1 forward pass per sequence instead of 100).

Kaggle setup:
    1. Add HF_TOKEN as a Kaggle secret.
    2. Upload data/sequences_mvp.json as a Kaggle dataset named solomonoff-sequences.
    3. In the Kaggle notebook's "Internet" toggle: ON.
    4. In the notebook cell before this script run:
           !pip install transformers accelerate -q

Single-pass mode:
    Uses dtype=torch.float16 (T4 has no native bfloat16 support).
    Scores all 100 positions in one teacher-forced forward pass per sequence.
    Verified against per-position scorer: max delta < 0.001 bps/position on GPT-2.
"""
# Cell 1: imports
import csv
import json
import math
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Inline CTW (textbook block-probability, corrected 2026-11-14)
# ---------------------------------------------------------------------------
_LOG_HALF = math.log(0.5)

def _logsumexp2(a, b):
    if a >= b: return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))

def _log_kt(a, b, bit):
    if bit == 0: return math.log((a + 0.5) / (a + b + 1.0))
    return math.log((b + 0.5) / (a + b + 1.0))

class _CTWNode:
    __slots__ = ('a', 'b', 'log_pe', 'log_pw', 'children')
    def __init__(self):
        self.a = 0.0; self.b = 0.0
        self.log_pe = 0.0; self.log_pw = 0.0; self.children = {}

def _update_ctw(node, path, depth, max_depth, bit):
    lp = _log_kt(node.a, node.b, bit)
    if depth >= len(path) or depth >= max_depth:
        node.log_pe += lp; node.log_pw = node.log_pe
        node.a += bit == 0; node.b += bit == 1; return
    cb = path[depth]
    if cb not in node.children: node.children[cb] = _CTWNode()
    _update_ctw(node.children[cb], path, depth + 1, max_depth, bit)
    node.log_pe += lp
    lc0 = node.children[0].log_pw if 0 in node.children else 0.0
    lc1 = node.children[1].log_pw if 1 in node.children else 0.0
    node.log_pw = _LOG_HALF + _logsumexp2(node.log_pe, lc0 + lc1)
    node.a += bit == 0; node.b += bit == 1

def ctw_score(context, prediction, depth=8):
    root = _CTWNode(); history = []
    for b in context:
        n = min(len(history), depth)
        path = list(reversed(history[-n:])) if n else []
        old = root.log_pw
        _update_ctw(root, path, 0, depth, b)
        history.append(b)
    neg_lps = []
    for b in prediction:
        n = min(len(history), depth)
        path = list(reversed(history[-n:])) if n else []
        old = root.log_pw
        _update_ctw(root, path, 0, depth, b)
        neg_lps.append(-math.log2(max(math.exp(root.log_pw - old), 1e-300)))
        history.append(b)
    return sum(neg_lps) / len(neg_lps)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
import os
HF_TOKEN   = os.environ.get('HF_TOKEN', '')
OUTPUT_DIR = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('results')
DATA_PATH  = Path('/kaggle/input/solomonoff-sequences/sequences_mvp.json')
if not DATA_PATH.exists():
    DATA_PATH = Path('data/sequences_mvp.json')

CONTEXT_LEN = 100
PREDICT_LEN = 100
MAX_TOK_LEN = 512

MODELS = {
    'gpt2':    'openai-community/gpt2',
    'qwen-15': 'Qwen/Qwen2.5-1.5B',
    'qwen-3b': 'Qwen/Qwen2.5-3B',
}

SANITY_SEQS = {
    'zeros': [0] * 200,
    'alt':   [i % 2 for i in range(200)],
    'coin':  [random.Random(7).randint(0, 1) for _ in range(200)],
}
SANITY_GATES = {'zeros': 0.10, 'alt': 0.20}

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def log(msg):
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)

def format_c(prefix):
    return ','.join(str(b) for b in prefix) + ','

def binary_token_ids(tok):
    out = {0: [], 1: []}
    for text, tid in tok.get_vocab().items():
        s = text.replace('Ġ', '').replace('▁', '').strip()
        if s == '0': out[0].append(tid)
        elif s == '1': out[1].append(tid)
    return out

def score_position(model, tok, bids, prefix, true_bit):
    prompt = format_c(prefix)
    enc = tok(prompt, return_tensors='pt', truncation=True,
               max_length=MAX_TOK_LEN).to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0, -1, :]
    probs = torch.softmax(logits.float(), dim=-1)
    p0 = sum(probs[i].item() for i in bids[0])
    p1 = sum(probs[i].item() for i in bids[1])
    ptot = p0 + p1; inv = 1.0 - ptot
    if ptot < 1e-9: return 1.0, 1.0
    pn = (p0 / ptot) if true_bit == 0 else (p1 / ptot)
    return -math.log2(max(pn, 1e-9)), inv

def _get_comma_id(tok):
    ids = tok(',', return_tensors='pt', add_special_tokens=False)['input_ids'][0].tolist()
    return ids[0] if len(ids) == 1 else None

def verify_alignment(tok, bids):
    """Return (ok, offset) for uniform format_c tokenization."""
    comma_id = _get_comma_id(tok)
    if comma_id is None: return False, 0
    test_seq = [0, 1, 0, 1, 0]
    ids = tok(format_c(test_seq), return_tensors='pt')['input_ids'][0].tolist()
    for offset in range(3):
        if offset + 2 * len(test_seq) > len(ids): break
        ok = all(
            ids[offset + 2*k] in bids[bit] and ids[offset + 2*k + 1] == comma_id
            for k, bit in enumerate(test_seq)
        )
        if ok: return True, offset
    return False, 0

def single_pass_score(model, tok, bids, seq, positions, offset):
    """Score positions in one teacher-forced forward pass."""
    max_pos = max(positions)
    enc = tok(format_c(seq[:max_pos]), return_tensors='pt').to(model.device)
    with torch.no_grad():
        logits = model(**enc).logits[0].float()
    results = []
    for i in positions:
        lp = offset + 2 * (i - 1) + 1
        probs = torch.softmax(logits[lp], dim=-1)
        p0 = sum(probs[t].item() for t in bids[0])
        p1 = sum(probs[t].item() for t in bids[1])
        ptot = p0 + p1; inv = 1.0 - ptot
        if ptot < 1e-9:
            results.append((i, 1.0, 1.0)); continue
        pn = (p0/ptot) if seq[i] == 0 else (p1/ptot)
        results.append((i, -math.log2(max(pn, 1e-9)), inv))
    return results

def sanity_gate(model, tok, bids, model_key):
    log(f'Sanity gate: {model_key}')
    all_pass = True
    for sname, seq in SANITY_SEQS.items():
        nlls, invs = [], []
        for i in [100, 150, 190]:
            nll, inv = score_position(model, tok, bids, seq[:i], seq[i])
            nlls.append(nll); invs.append(inv)
        bps = sum(nlls)/3; mean_inv = sum(invs)/3
        thresh = SANITY_GATES.get(sname)
        status = ('OK' if bps < thresh else 'FAIL') if thresh else 'n/a'
        if thresh and bps >= thresh: all_pass = False
        log(f'  {sname}: bps={bps:.4f}  inv={mean_inv:.4f}  {status}')
    log(f'  Gate {"PASSED" if all_pass else "FAILED"} for {model_key}')
    return all_pass

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
with open(DATA_PATH, encoding='utf-8') as f:
    records = json.load(f)['records']
log(f'Dataset: {len(records)} sequences')
positions = list(range(CONTEXT_LEN, CONTEXT_LEN + PREDICT_LEN))

out_seq = OUTPUT_DIR / 'sg_format_c_results.csv'
out_pos = OUTPUT_DIR / 'sg_format_c_per_position.csv'

SEQ_FIELDS = ['model','sequence_id','complexity_level',
              'h_model_bps','mean_inv_mass','h_ctw_D8_bps','sg_D8']
POS_FIELDS = ['model','sequence_id','complexity_level',
              'position','h_model_bps','inv_mass']

seq_fh = open(out_seq, 'w', newline='', encoding='utf-8')
pos_fh = open(out_pos, 'w', newline='', encoding='utf-8')
seq_w = csv.DictWriter(seq_fh, fieldnames=SEQ_FIELDS); seq_w.writeheader()
pos_w = csv.DictWriter(pos_fh, fieldnames=POS_FIELDS); pos_w.writeheader()

for model_key, model_id in MODELS.items():
    log(f'\n=== {model_key} ({model_id}) ===')
    if HF_TOKEN:
        from huggingface_hub import login
        login(token=HF_TOKEN)
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, trust_remote_code=True,
        dtype=torch.float16, device_map='auto',
    ).train(mode=False)
    bids = binary_token_ids(tok)
    log(f'  Binary IDs: 0->{bids[0]}  1->{bids[1]}')
    if not bids[0] or not bids[1]:
        log('  ERROR: no binary token IDs — skipping'); continue
    if not sanity_gate(mdl, tok, bids, model_key):
        log('  Gate FAILED — skipping'); continue

    sp_ok, sp_offset = verify_alignment(tok, bids)
    if sp_ok:
        log(f'  Single-pass alignment OK  offset={sp_offset}')
    else:
        log('  WARNING: alignment check failed — falling back to per-position scoring')

    t0 = time.time()
    for idx, rec in enumerate(records):
        seq_id = rec['sequence_id']; level = int(rec['complexity_level'])
        seq = [int(c) for c in rec['sequence']]
        if sp_ok:
            sp_results = single_pass_score(mdl, tok, bids, seq, positions, sp_offset)
            nlls = [r[1] for r in sp_results]
            invs = [r[2] for r in sp_results]
        else:
            nlls, invs, sp_results = [], [], []
            for i in positions:
                nll, inv = score_position(mdl, tok, bids, seq[:i], seq[i])
                nlls.append(nll); invs.append(inv)
                sp_results.append((i, nll, inv))
        for i, nll, inv in sp_results:
            pos_w.writerow({'model': model_key, 'sequence_id': seq_id,
                            'complexity_level': level, 'position': i,
                            'h_model_bps': round(nll, 6), 'inv_mass': round(inv, 6)})
        h_model = sum(nlls)/len(nlls); mean_inv = sum(invs)/len(invs)
        h_ctw   = ctw_score(seq[:CONTEXT_LEN], seq[CONTEXT_LEN:], depth=8)
        seq_w.writerow({'model': model_key, 'sequence_id': seq_id,
                        'complexity_level': level,
                        'h_model_bps': round(h_model, 6),
                        'mean_inv_mass': round(mean_inv, 6),
                        'h_ctw_D8_bps': round(h_ctw, 6),
                        'sg_D8': round(h_model - h_ctw, 6)})
        seq_fh.flush(); pos_fh.flush()
        if (idx + 1) % 50 == 0:
            el = time.time() - t0
            eta = el / (idx+1) * (len(records) - idx - 1)
            log(f'  {idx+1}/{len(records)}  elapsed={el:.0f}s  eta={eta:.0f}s')

    del mdl; torch.cuda.empty_cache()

seq_fh.close(); pos_fh.close()
log(f'\nResults saved to {out_seq} and {out_pos}')

# Cell: quick summary
import statistics
with open(out_seq, encoding='utf-8') as f:
    rows = list(csv.DictReader(f))
log('\n=== SG by model and level ===')
for mk in MODELS:
    mr = [r for r in rows if r['model'] == mk]
    if not mr: continue
    for lvl in '1234':
        lr = [r for r in mr if r['complexity_level'] == lvl]
        if not lr: continue
        sg   = [float(r['sg_D8']) for r in lr]
        inv  = [float(r['mean_inv_mass']) for r in lr]
        log(f'  {mk} L{lvl} n={len(sg)}: '
            f'sg={statistics.mean(sg):.3f} '
            f'inv={statistics.mean(inv):.4f}')
