"""Tests for single-pass scorer equivalence with per-position scorer.

Requires GPT-2 to be downloaded locally. Skip automatically if not available.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / 'src'))

try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from run_format_c_benchmark import (
        binary_token_ids,
        format_c,
        score_position,
        single_pass_score,
        verify_token_alignment,
    )
    HAS_SCORER = True
except ImportError:
    HAS_SCORER = False


pytestmark = pytest.mark.skipif(
    not HAS_TORCH or not HAS_SCORER,
    reason='torch or scorer not available',
)

MODEL_ID = 'openai-community/gpt2'
TOL = 0.001  # bits/symbol per position


@pytest.fixture(scope='module')
def gpt2():
    try:
        tok = AutoTokenizer.from_pretrained(MODEL_ID)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID, dtype=dtype
        ).train(mode=False)
        return model, tok
    except Exception:
        pytest.skip('GPT-2 not available locally')


def test_verify_alignment(gpt2):
    model, tok = gpt2
    bids = binary_token_ids(tok)
    ok, offset = verify_token_alignment(tok, bids)
    assert ok, 'Token alignment check failed for GPT-2'
    assert offset in (0, 1), f'Unexpected offset {offset}'


def test_single_pass_matches_per_position(gpt2):
    """Single-pass and per-position scores agree within TOL on 5 sequences."""
    model, tok = gpt2
    bids = binary_token_ids(tok)
    ok, offset = verify_token_alignment(tok, bids)
    assert ok

    import random
    rng = random.Random(42)
    seqs = [[rng.randint(0, 1) for _ in range(200)] for _ in range(5)]
    positions = list(range(100, 110))  # 10 positions, fast

    for seq_idx, seq in enumerate(seqs):
        sp_results = single_pass_score(model, tok, bids, seq, positions, offset)
        for pos, sp_bps, _ in sp_results:
            pp_bps, _ = score_position(model, tok, bids, seq[:pos], seq[pos])
            diff = abs(sp_bps - pp_bps)
            assert diff < TOL, (
                f'seq={seq_idx} pos={pos}: '
                f'single_pass={sp_bps:.6f} per_pos={pp_bps:.6f} diff={diff:.6f}'
            )


def test_single_pass_sanity_zeros(gpt2):
    """All-zeros sequence should score under 0.1 bps with single-pass."""
    model, tok = gpt2
    bids = binary_token_ids(tok)
    ok, offset = verify_token_alignment(tok, bids)
    assert ok
    seq = [0] * 200
    results = single_pass_score(model, tok, bids, seq, [100, 150, 190], offset)
    bps = sum(r[1] for r in results) / len(results)
    assert bps < 0.1, f'Zeros sanity FAIL: bps={bps:.4f}'


def test_single_pass_invalid_mass_logged(gpt2):
    """Single-pass returns inv_mass in [0, 1] for every position."""
    model, tok = gpt2
    bids = binary_token_ids(tok)
    _, offset = verify_token_alignment(tok, bids)
    seq = [i % 2 for i in range(200)]
    results = single_pass_score(model, tok, bids, seq, [100, 110, 120], offset)
    for pos, bps, inv in results:
        assert 0.0 <= inv <= 1.0, f'pos={pos}: inv={inv}'
        assert math.isfinite(bps), f'pos={pos}: bps={bps}'
