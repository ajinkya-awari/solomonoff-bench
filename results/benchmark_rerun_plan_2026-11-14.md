# Benchmark Rerun Plan — Format C, Corrected CTW (2026-11-14)

## Motivation

The original benchmark (sg_ctw_results.csv) has two confirmed defects:
1. **CTW bug** (fixed 2026-11-14): previous CTW mixed conditional probabilities instead of block probabilities. Corrected values are already in sg_ctw_results.csv; old values are in sg_ctw_results_OLD_invalid.csv.
2. **Prompt format bug** (found 2026-11-14 Task C): instruction-style format causes 99.9% invalid token mass for GPT-2 and 34% for Qwen2.5. All published h_model and SG values are invalid. Format c (bare comma-separated) gives <0.3% invalid mass and passes the sanity gate for both tested models.

This rerun corrects defect #2 by replacing the instruction prompt with format c.

---

## Format Definition

```python
def format_c(prefix: list[int]) -> str:
    """Bare comma-separated binary sequence, trailing comma."""
    return ','.join(str(b) for b in prefix) + ','
```

**Why this format:**
- Zero instruction overhead: the model only sees the sequence itself.
- Trailing comma cues the next token as a continuation digit.
- Both GPT-2 and Qwen2.5 tokenise individual digits + commas as single tokens.
- Never overflows 512 tokens: position 199 produces ~380 tokens for Qwen2.5.

---

## Models

| Model | HF ID | Size | Run location |
|-------|-------|------|--------------|
| GPT-2 small | `openai-community/gpt2` | 124M | Local CPU |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B` | 1.5B | Local CPU (bfloat16) |
| Qwen2.5-3B | `Qwen/Qwen2.5-3B` | 3B | Kaggle T4 (bfloat16) |

---

## Sanity Gate (must pass before full run)

For each model, before running the full 300 sequences, verify on three special sequences:

| Sequence | Expected h_model | Gate threshold |
|----------|-----------------|----------------|
| All-zeros (200×0) | Near 0 | **< 0.10 bps** |
| Alternating (010101…) | Near 0 | **< 0.20 bps** |
| Fair coin (Random seed 7) | ~1.0 | No hard threshold (expect 1.0–1.6) |

Also check: invalid mass < 1.0% for all sanity sequences.

**Status:**
- GPT-2 format c: zeros=0.001, alt=0.002, inv=0.3% → PASS ✓ (run 2026-11-14 Task C)
- Qwen2.5-0.5B format c: zeros=0.001, alt=0.000, inv=0.1% → PASS ✓ (run 2026-11-14 Task C)
- Qwen2.5-1.5B format c: **TO RUN**
- Qwen2.5-3B format c: **TO RUN (Kaggle)**

---

## Dataset

`data/sequences_mvp.json` — 300 sequences, 75 per complexity level (L1–L4), each 200 symbols long.

**Context/prediction split:** symbols 0–99 as context (100 symbols fed to CTW and as model prefix), symbols 100–199 as prediction window (100 positions scored).

---

## Scoring Protocol

### Model scoring (per sequence, per position)

For each prediction position `i` in `{100, 101, ..., 199}`:
1. Build prompt: `format_c(seq[:i])`
2. Run forward pass: `logits = model(**tokenise(prompt)).logits[0, -1, :]`
3. Extract binary probabilities:
   - `p0 = sum(softmax(logits)[t] for t in token_ids_for_0)`
   - `p1 = sum(softmax(logits)[t] for t in token_ids_for_1)`
   - `p_total = p0 + p1`
   - `inv_mass = 1 - p_total`
4. Renormalise: `P(0) = p0/p_total`, `P(1) = p1/p_total`
5. Record: `-log2(P(seq[i]))` as the cross-entropy contribution, plus `inv_mass`

**Per-sequence metrics:**
- `h_model_bps = mean(-log2(P(seq[i])) for i in 100..199)`
- `mean_inv_mass = mean(inv_mass for i in 100..199)`

**Token ID collection (at startup, per model):**
```python
def binary_token_ids(tok):
    out = {0: [], 1: []}
    for text, tid in tok.get_vocab().items():
        s = text.replace('Ġ', '').replace('▁', '').strip()
        if s == '0': out[0].append(tid)
        elif s == '1': out[1].append(tid)
    return out
```
Report how many token IDs are found for each digit. Expected: GPT-2 finds 2 IDs for 0 and 2 for 1; Qwen2.5 finds 1 each.

### CTW baseline (per sequence)

Using the corrected textbook CTW (D=8) from `src/solomonoff_bench/baselines/ctw.py`:
```python
h_ctw = CTW(depth=8).score_sequence(seq[:100], seq[100:])['h_ctw_bits_per_sym']
```

**Note:** CTW h values are already computed and stored in `sg_ctw_results.csv`. They do not need to be recomputed unless we want D=4 or D=12 as well.

### Solomonoff Gap

```
SG_D8 = h_model_bps - h_ctw_D8_bps
```

Negative SG means the model beats CTW on that sequence. Report both positive and negative.

---

## Output Files

| File | Contents |
|------|----------|
| `results/sg_format_c_results.csv` | Per-sequence: seq_id, level, h_model_{model}, inv_mass_{model}, h_ctw_D8, sg_{model} |
| `results/sg_format_c_per_position.csv` | Per-position: seq_id, position, h_model_{model}, inv_mass_{model} |
| `results/figures/fig_sg_format_c_by_level.png` | SG by complexity level, all 3 models, with bootstrap CIs |
| `results/figures/fig_per_position_loss.png` | Mean h_model per position (100–199), all 3 models vs h_ctw |
| `results/benchmark_rerun_summary_2026-11-14.md` | Written summary of findings |

**Preservation rule:** `sg_ctw_results.csv` (corrected CTW, old format-a h_model) and `sg_ctw_results_OLD_invalid.csv` (original buggy CTW) are kept unchanged.

---

## Analysis

### Primary table: Mean SG by complexity level

For each model and complexity level (L1–L4), compute:
- Mean `h_model_bps` over all 75 sequences
- Mean `h_ctw_D8_bps` (same for all models)
- Mean `SG_D8 = h_model - h_ctw`
- 95% bootstrap CI on SG (1000 resamples, sequences as units)

### Per-position analysis

For each of the 100 prediction positions (100–199):
- Mean `h_model_bps` over all 300 sequences for each model
- Mean `h_ctw_D8_bps` (baseline)
- Mean `inv_mass` per position

Expected: inv_mass should stay flat (< 1%) across all positions with format c (unlike format a which spiked after position 167).

### Invalid mass audit

For each model, report:
- Mean inv_mass over all 300 sequences × 100 positions
- Max inv_mass for any single (sequence, position)
- Fraction of (seq, pos) pairs with inv_mass > 1%

If any model shows mean inv_mass > 2%, the results for that model are suspect.

---

## Execution Order

1. **Write this plan** ← done
2. **Local sanity gate** — download Qwen2.5-1.5B, run 3 sequences × 3 positions
3. **Write scoring script** — `src/run_format_c_benchmark.py`
4. **Local GPT-2 run** — full 300 sequences, 10 sampled positions (quick preview)
5. **Kaggle full run** — all 3 models, 100 positions each — write notebook `notebooks/kaggle_format_c_benchmark.py`
6. **Analysis + figures** — bootstrap CIs, per-position plot
7. **Write summary** — `results/benchmark_rerun_summary_2026-11-14.md`
8. **README notice** — add "results under revision" only after step 2 sanity gate passes
9. **Update sg_format_c_results.csv** — Ajinkya reviews before any other published claims change

---

## What Does NOT Change Until Ajinkya Reviews

- README result numbers
- Preprint / paper
- CV entries
- Cole Wyeth draft reply
- Any Zenodo DOI artefact
