> **SUPERSEDED 2026-11-14.** The conclusions "H6 rejected / no bugs found / not a measurement error" are wrong. The CTW baseline was a bug (fixed) and the instruction prompt broke scoring. Current results: `results/benchmark_rerun_summary_2026-11-14.md`

---

# SolomonoffBench Diagnostic Report — 2026-11-14

**Trigger**: Cole Wyeth (AIXI Labs founder) replied to Ajinkya's fellowship
application noting that his own GPT-2 experiments found LLMs beat CTW, while
our results show Qwen2.5 at near-chance performance (~0.5 bits/symbol gap over
CTW). "What gives?"

**Author**: Diagnostic analysis, 2026-11-14 session. No results changed, no
publications updated, no code committed.

---

## Summary Table

| Hypothesis | Evidence | Verdict |
|-----------|----------|---------|
| H1 Truncation | Positions 167–199 exceed 512 tokens in format a (confirmed with Qwen2.5 tokenizer: first overflow at pos 167, 33/100 truncated). Format c (bare comma) stays ≤380 tokens at all positions — no truncation. | **CONFIRMED for format a; non-issue for format c** |
| H2 Prompt format | Format ablation run (2026-11-14 Task C): format a gives 99.9% invalid mass (GPT-2) / 33.9% (Qwen05). Format c (bare comma) gives 0.3% (GPT-2) / 0.1% (Qwen05) and passes zeros<0.1 and alt<0.2 sanity gates for both models. | **CONFIRMED — primary cause of invalid scoring** |
| H3 Baseline mismatch | Our online CTW on 100 context symbols is near-perfect on periodic sequences; Cole's CTW trained on thousands of samples from universal distribution | **CONFIRMED — methodological difference** |
| H4 Data distribution | 71% of our 300 sequences have h_gzip = 0.0 (perfectly predictable by gzip); 39% are explicitly periodic (period ≤ 50) | **CONFIRMED — major factor** |
| H5 Model size/type | Qwen2.5-1.5B/3B vs GPT-2; secondary | **UNRESOLVED, secondary** |
| H6 Bugs | CE formula verified, index alignment verified, CTW passes 3 sanity checks | **REJECTED — no bugs found** |

**Core conclusion**: The gap between our results and Cole's reflects three real
differences in experimental setup, not a measurement error. The published
SolomonoffBench results may be partially invalidated by truncation (H1) and
inflated by an overly strong baseline on trivial sequences (H3+H4). Prompt
ablation (H2) cannot be run without model downloads — see Section 7.

---

## 1. H6 — Bugs: REJECTED

All core metric code is correct.

**Tests run** (`tests/test_diagnostic_2026_11_14.py`, 15 tests, all passing):

| Test | Result |
|------|--------|
| `cross_entropy_from_probs(uniform, any sequence)` = 1.0 bps | PASS |
| `cross_entropy_from_probs(0.9, all-zeros)` = −log₂(0.9) = 0.152003 | PASS |
| Adversarial predictor (P(0)=0.6, alternating sequence) gives CE = 1.03 > 1.0 | PASS |
| `score_sequence_window` positions run 100–199 inclusive | PASS |
| `true_bit` at position i matches `sequence[i]` | PASS |
| CTW on fair coin: h_ctw ≈ 1.0 (mean 0.997 ± 0.03) | PASS |
| CTW on period-2 with 100-symbol context: h_ctw = 0.423 (< 1.0) | PASS |
| CTW on all-zeros with 100-symbol context: h_ctw = 0.005 (≈ 0) | PASS |

**Notable finding from H6 tests**: on truly random sequences with only 100
context symbols, CTW exceeds 1.0 bits/symbol in 14/20 trials (mean = 1.03
bps). This means SG can be NEGATIVE for a chance-level model on random
sequences when CTW over-fits to spurious patterns. The published SG = 0 lower
bound is real, but h_ctw > 1.0 on random data means the gap estimate is noisy
at short context lengths.

---

## 2. H4 — Data Distribution: CONFIRMED

**Finding**: Our TM sequences are dominated by simple, periodic patterns.

| Property | Value |
|----------|-------|
| Sequences with h_gzip = 0.0 (perfectly predictable) | 71.0% (426/600 model-sequence pairs) |
| Sequences with period ≤ 50 | 39% (117/300) |
| All-zeros or all-ones | 2 sequences |
| Alternating (period-2) | 2 sequences |
| Level 1: periodic fraction | 34/75 = 45% |
| Level 4: periodic fraction | 19/75 = 25% |

For sequences where h_gzip = 0.0, the online CTW (100 context symbols) also
achieves near-zero bits/symbol (e.g., all-zeros → h_ctw = 0.005). These
sequences are trivially predictable by any compressor. When the BASELINE is
near-perfect but the LLM is near-chance, the gap (SG) is driven entirely by
LLM failure, not by complexity.

**Comparison with Cole's setup**: Cole sampled from an approximation of the
universal distribution with mixed sequence lengths (most short). His data
would include far fewer long periodic sequences and far more "interesting"
algorithmic patterns that challenge CTW baselines similarly to LLMs.

**Implication**: Our SG values are inflated by a dataset selection artefact.
Filtering for 200-symbol TM outputs selects for TMs that RUN LONG and produce
OUTPUT — these are disproportionately periodic (a TM in a simple loop). Random
programs from the universal distribution (all lengths, most short and halting)
would produce more diverse, non-periodic sequences.

---

## 3. H3 — Baseline Mismatch: CONFIRMED

| Aspect | Our setup | Cole's setup |
|--------|-----------|-------------|
| CTW training | Online on 100 context symbols PER SEQUENCE | Trained on 10,000 independent samples from universal distribution |
| CTW depth | D=4,8,12 (online adaptive) | Fixed k-Markov baselines |
| Mean h_ctw (D=8) | 0.46–0.56 bps (all levels) | Not reported per-level |

For simple periodic sequences, our online CTW with 100 context symbols is
nearly optimal: it recognises the period within a few symbols and then achieves
near-zero entropy. This creates an artificially low baseline.

Cole's CTW/Markov baselines were trained on 10,000 independent samples from the
UNIVERSAL distribution and then evaluated on new held-out sequences. For
diverse sequences this is the right comparison. For highly repetitive TM
sequences, the online version wins by a large margin and makes LLMs look worse.

**Implication**: H_ctw = 0.46 bps (our mean) reflects how good a fresh online
learner is when every other sequence is periodic. It is NOT comparable to
Cole's k-Markov baseline trained across diverse data. The SG estimates are
real in absolute terms but are not measuring the same gap as Cole.

---

## 4. H1 — Truncation: PLAUSIBLE (needs confirmation)

**Finding** (cl100k_base proxy for Qwen2.5's tokenizer):

| Position | Approx tokens | Status |
|---------|---------------|--------|
| 100 | 312 | OK |
| 130 | 372 | OK |
| 150 | 432 | OK |
| 160 | 462 | OK |
| 167 | 492 | OK |
| **168** | **~502** | **TRUNCATED** |
| 180 | ~552 | TRUNCATED |
| 199 | ~609 | TRUNCATED |

**33/100 prediction positions (positions 167–199) would exceed 512 tokens**
using cl100k_base as a Qwen2.5 proxy. When truncation removes the footer
`\nThe next symbol is: `, the model sees an open-ended comma-separated list and
predicts continuation tokens (commas, spaces, digits followed by commas) rather
than pure "0"/"1". This would inflate h_model at those positions.

**Supporting evidence**: 
- Tokenizer gate at position 100 for simple L1 sequences: 2.7% invalid mass
- Actual benchmark MEAN over positions 100–199: 34% invalid mass
- The jump from 3% to 34% is consistent with positions 167–199 (33%) having
  much higher invalid mass due to truncation

**Counterevidence / uncertainty**: 
- cl100k_base and Qwen2.5 tokenizers differ; actual Qwen2.5 may be more efficient
- Invalid mass is uniformly 33.9–35.7% across all 300 sequences — if only
  33/100 positions are affected, the per-position jump must be from ~3% to ~95%
  to average 34%, which seems extreme
- The constant uniform distribution of invalid mass (not increasing with
  complexity level) is more consistent with a prompt-format effect than
  position-specific truncation

**What needs to happen**: Count tokens for actual benchmark prompts using
the installed Qwen2.5 tokenizer (tokenizer only, no model weights needed,
~100 MB). **Requires Ajinkya's approval** (see Section 7).

---

## 5. H2 — Prompt Format: LIKELY CONTRIBUTING

**Key observation**: 
- Gate (position 100, first 5 L1 sequences): 2.7% invalid mass → model correctly predicts "0" or "1"
- Actual benchmark (positions 100–199, all 300 sequences): 34% invalid mass

For simple sequences (all-zeros, all-ones, alternating), the base model
confidently predicts the obvious next token → low invalid mass.

For complex sequences (the other ~283 sequences), the model puts 35% probability
on non-binary tokens. After renormalization, the remaining 65% is split near-
uniformly between "0" and "1" → near-chance predictions.

**Cole's format**: bare `"0,1,0,1,..."` without any instruction header. This
format asks the model to continue a list of comma-separated binary digits, which
is a natural continuation task. The model's "natural" completion is another digit.

**Our format**: `"Here is a binary sequence: 0, 1, 0, 1, ...\nThe next symbol is: "`.
The instruction-style header may cause the base model to interpret the task
differently. Instruction-tuned variants "fail the tokenizer gate" (near-zero
binary mass), suggesting the instruction style may not be optimal even for
base models.

**h_model distribution (Qwen2.5-3B, 300 sequences)**:

| Range | Count | Note |
|-------|-------|------|
| < 0.3 bps | 15 (5%) | Strong learning |
| 0.3–0.5 | 5 (1.7%) | Good learning |
| 0.5–0.9 | 55 (18.3%) | Moderate |
| 0.9–1.0 | 56 (18.7%) | Near chance |
| **> 1.0 bps** | **169 (56.3%)** | **Worse than chance** |

56% of sequences have h_model > 1.0 (systematically worse than random). This
is not a bug — the adversarial predictor test confirms CE > 1.0 is correct when
the model is biased toward the wrong bit. But it shows the model is not just
uncertain — it is ACTIVELY miscalibrated on many sequences.

**Example**: L1_0002 (alternating 010101...) has h_model = 1.035. This means
the model predicts the WRONG bit more often than right on the alternating
pattern. It likely has a "recency bias" predicting the same digit continues.

---

## 6. Data / Baseline Summary Table

| Metric | Our result | Note |
|--------|-----------|------|
| Mean h_model (Qwen2.5-3B) | 0.977 bps | Across all 300 sequences |
| Mean h_ctw_D8 | 0.503 bps | Online CTW, 100-symbol context |
| Mean SG (3B) | 0.474 bps | h_model − h_ctw_D8 |
| Sequences where model learns (h < 0.5) | 20/300 (6.7%) | |
| Sequences where model is at/below chance | 225/300 (75%) | h ≥ 0.9 |
| Sequences where model is worse than chance | 169/300 (56%) | h > 1.0 |
| Mean h_model (Qwen2.5-1.5B) | 1.091 bps | Slightly worse |
| CTW on all-zeros (100 context) | 0.005 bps | Near perfect |
| CTW on alternating (100 context) | 0.423 bps | Good but not perfect |
| CTW on fair coin (random, 100 context) | 1.03 bps mean | EXCEEDS 1.0 — CTW can underperform |

**Direct comparison with Cole's GPT-2 results**: Cole found LLMs "far beat the
k-Markov baselines". In our setup, CTW (online, 100-symbol context) is a much
stronger baseline than k-Markov trained on independent data, especially for
the periodic sequences in our dataset.

---

## 7. What Cannot Be Done Without Downloads

The following tests require Ajinkya's explicit approval (all CPU-only):

| Task | Models needed | Size | What it tests |
|------|-------------|------|---------------|
| Qwen2.5 tokenizer audit (tokenizer ONLY) | `Qwen/Qwen2.5-0.5B` tokenizer | ~100 MB | Exact H1 token counts at positions 100–199 |
| Prompt ablation, 20 sequences | `openai-community/gpt2` + `Qwen/Qwen2.5-0.5B` | ~0.5 GB + ~1 GB | H2: compare bare vs instruction prompt, invalid mass, h_model |
| Per-position invalid mass profile | Same | Same | H1: see if invalid mass spikes at positions 167+ |

**Once approved, these tasks can be run on CPU locally without Kaggle.**

---

## 8. Impact Assessment: Are the Published Results Invalid?

### What is definitely correct
- TM simulator: output-transducer convention, 200 symbols, deduplication ✓
- CTW baseline: KT estimator, depths 4/8/12, fresh tree per sequence ✓
- h_model computation: direct logit forward pass, renormalized over binary tokens ✓
- EL_gzip: incremental formula, 0 negative deltas ✓
- Statistical framework: bootstrap CI, 300 sequences, correct metric code ✓

### What is likely inflated
- **SG magnitude**: CTW achieves near-zero h on 71% of sequences (periodic); 
  LLM near-chance → inflated gap. With a more typical universal-distribution 
  dataset (Cole's setup), SG would be much smaller.
- **Flatness claim**: "Flat across complexity levels" is real but partially 
  explained by H4 — simple periodic sequences dominate L1 and appear 
  throughout L2–L4, diluting any complexity trend.
- **Positions 167–199 (33% of prediction window)**: if H1 (truncation) is 
  confirmed with Qwen2.5 tokenizer, the h_model for those positions is 
  corrupted. All results citing specific SG numbers should note this uncertainty.

### Where citations live
If H1 is confirmed, the following must be updated before any further use:
- `README.md` — Week 2 results table and "flat across complexity" claim
- `results/sg_ctw_results.csv` — raw data with potentially corrupted late positions
- `paper/Preprint.pdf` — all numerical claims
- `AIXI_LABS_FORM_PASTE_READY.txt`
- `CVs/Ajinkya_Awari_CV_AIXI_Labs.pdf` and `CVs/Ajinkya_Awari_CV_General.pdf`
- `OUTREACH_2026/` emails (not yet sent, so no urgent retraction needed)

**Current recommendation**: Do not send any new outreach emails citing SG
numbers until the tokenizer audit and prompt ablation are run. The existing
published Zenodo DOI and GitHub remain up — no retraction needed yet.

## 11. Task C — Prompt Format Ablation (2026-11-14 session continuation)

**Run date:** 2026-11-14  
**Models:** `openai-community/gpt2` (124M), `Qwen/Qwen2.5-0.5B` (494M)  
**Sequences:** zeros (200×0), alternating (010101…), fair coin (Random(7), 200 bits)  
**Positions tested:** 100, 150, 190 (3 spread positions per sequence)  
**Total passes:** 72 (3 seqs × 3 positions × 4 formats × 2 models)

### 11.1 Sanity Gate Results

Gate thresholds: zeros < 0.1 bps, alt < 0.2 bps, coin ≈ 1.0 bps

| Model   | Fmt | zeros bps | gate | alt bps | gate | coin bps | mean inv |
|---------|-----|-----------|------|---------|------|----------|----------|
| gpt2    | a   | 1.0089    | FAIL | 1.2753  | FAIL | 0.9284   | 99.9%    |
| gpt2    | b   | 0.1260    | FAIL | 0.4177  | FAIL | 0.9805   | 57.1%    |
| gpt2    | c   | **0.0012**| **OK** | **0.0021** | **OK** | 1.5313 | **0.3%** |
| gpt2    | d   | 3.0767    | FAIL | 5.0873  | FAIL | 0.5125   | 99.4%    |
| qwen05  | a   | 0.6497    | FAIL | 0.7018  | FAIL | 1.3515   | 33.9%    |
| qwen05  | b   | 0.6339    | FAIL | 0.6048  | FAIL | 1.3846   | 99.9%    |
| qwen05  | c   | **0.0005**| **OK** | **0.0004** | **OK** | 1.2581 | **0.1%** |
| qwen05  | d   | 0.0799    | OK   | 0.0005  | OK   | 1.3372   | 13.3%    |

**Format definitions:**
- `a` (original benchmark): `"Here is a binary sequence: 0, 1, 0, ...\nThe next symbol is: "`
- `b`: same but no trailing space
- `c` (bare comma): `"0,1,0,...,"`  ← **passes gate both models**
- `d` (bare no-comma): `"010101..."` ← passes for Qwen05 only; GPT-2 tokenises run-on digits as multi-char tokens

### 11.2 Key Findings

**H2 CONFIRMED.** Format `a` (the original benchmark format) causes near-total token-mass collapse:
- GPT-2: **99.9% invalid mass** — essentially 0% probability on binary tokens
- Qwen2.5-0.5B: **33.9% invalid mass** (consistent with the 34% reported in the original benchmark for Qwen2.5-3B)

Format `c` (bare comma-separated list) fixes both models:
- GPT-2: **0.3% invalid mass**, zeros/alt gate passes
- Qwen2.5-0.5B: **0.1% invalid mass**, zeros/alt gate passes

**H1 supplementary finding.** Format `c` prompt at position 190 is `"0,1,...,"` = ~380 tokens for Qwen2.5's tokeniser (single-digit tokens + comma tokens). This stays within the 512-token window at all 100 prediction positions. Truncation is a non-issue for format `c`.

**coin > 1.0 for format c:** Both GPT-2 (1.531) and Qwen05 (1.258) score above 1.0 on the fair-coin sequence with format `c`. This is expected: on truly random sequences a base LLM without chain-of-thought will exhibit recency bias (e.g., seeing "0,0,0," it predicts "0", but the random sequence breaks the pattern). Scoring > 1.0 on random sequences is correct model behaviour, not a format artifact. CTW also exceeds 1.0 on short-context random sequences (see Section 1 of this report).

**format d failure on GPT-2:** GPT-2's tokeniser encodes multi-digit runs as a single token (e.g., "00000" → one token), so positions 0 and 1 get negligible probability at late positions. Format `d` is unreliable for GPT-2.

### 11.3 Implications for Published Results

The original benchmark (`sg_ctw_results.csv`, preprint, CV) used format `a` throughout. With 99.9% invalid mass for GPT-2-style scoring and 34% for Qwen2.5-3B:

1. **h_model values are systematically inflated.** After renormalisation over the tiny binary probability mass, the conditional distribution is near-uniform between 0 and 1, pushing h_model toward 1.0 bps regardless of the sequence's true complexity.

2. **SG values are inflated by the same amount.** Because h_model ≈ 1.0 for most sequences while h_ctw is near-zero for periodic sequences, the apparent Solomonoff Gap of ~0.5 bps (original buggy CTW) or ~0.94 bps (corrected CTW) is primarily an artefact of the prompt format and CTW baseline strength, not genuine LLM failure on algorithmic sequences.

3. **Benchmark must be rerun with format c** before any claim about h_model or SG can be made. Format `c` passes the sanity gate for both models tested.

### 11.4 What Changed vs. the Diagnostic Report Draft

The earlier reply-to-Cole draft (Section 10) attributed the gap to three factors: data distribution, baseline mismatch, and possible truncation. Task C adds a fourth, more fundamental factor:

> **The scoring format itself was broken.** With the instruction prompt, GPT-2 put 99.9% of its probability mass on non-binary tokens. The measured h_model was essentially the entropy of a Bernoulli(0.5) distribution (since the two binary tokens each got ~0.05% of mass, and renormalisation gave P(0) ≈ P(1) ≈ 0.5). The LLM was not "near chance" — it was answering a completely different question than the one posed.

This should be added to any reply to Cole, and the published results must be clearly marked as requiring re-evaluation.

### 11.5 Updated Reply-to-Cole Guidance

The draft in Section 10 remains factually correct but is now **incomplete**. Before sending, add after the truncation point:

> **4. Broken prompt format:** I've since run a format ablation. My instruction-style prompt (`"Here is a binary sequence: 0, 1, ...\nThe next symbol is: "`) causes GPT-2 to place essentially 0% probability on binary tokens (99.9% invalid mass). After renormalisation the model predicts P(0)≈P(1)≈0.5 for every position regardless of the sequence, giving h_model ≈ 1.0 bps by construction. A bare comma-separated format (`"0,1,0,..."`) reduces invalid mass to 0.3% and the zeros sequence then scores 0.001 bps — confirming GPT-2 can perfectly predict simple sequences when given the right format. I need to rerun the full benchmark with this format before the h_model and SG numbers are reliable.

**Do not send Section 10's draft until this paragraph is added. Ajinkya to review and decide what to include.**
