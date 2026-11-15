"""Context Tree Weighting (CTW) baseline for the Solomonoff Gap metric.

Implements the algorithm from Willems, Shtarkov & Tjalkens (1995) for
binary sequences with Krichevsky-Trofimov (KT) estimators at each node.

CORRECTED 2026-11-14 — the previous version mixed CONDITIONAL probabilities:
    P_w(bit) = 0.5 * P_kt(bit) + 0.5 * P_w_child(bit)   ← WRONG

Textbook CTW mixes BLOCK probabilities:
    P_w(s, x^n) = 0.5 * P_e(s, x^n) + 0.5 * P_w(s0, x^n) * P_w(s1, x^n)

where:
  P_e(s, x^n) = product of KT sequential probs for all bits through node s
  s0, s1       = children of s (context extended by 0 or 1)
  x^n          = the full sequence seen so far

Sequential conditional for prediction and scoring:
    P(x_{t+1} = b | x^{1..t}) = P_w(root, x^{1..t} ++ b) / P_w(root, x^{1..t})

This is the ratio of block probabilities, computed in log-domain for stability.

Practical effect: on a perfectly alternating sequence with D=8 and 100 context
symbols the corrected CTW gives ~0.011 bits/symbol (the previous incorrect version
gave 0.423 bits/symbol).

CTW is NOT the true Solomonoff bound — it is the best known practical
approximation for binary sequences with tree-structured sources.  SG = H(M, x) -
H_CTW(x) is therefore a lower bound on the true Solomonoff gap.

Tree convention
---------------
Context path for predicting x_{t+1} given history x_1..x_t:
    path = [x_t, x_{t-1}, ..., x_{t-D+1}]   (most-recent first, length min(t, D))
Root is depth 0; leaf is depth D.

KT estimator (Krichevsky-Trofimov)
------------------------------------
P_kt(next=0 | a zeros, b ones seen) = (a + 0.5) / (a + b + 1)
P_kt(next=1 | a zeros, b ones seen) = (b + 0.5) / (a + b + 1)

The KT BLOCK probability P_e(s, x^n) = product over all t where x_t passed
through node s of P_kt(x_t | a_s before t, b_s before t).
"""

from __future__ import annotations

import math
from typing import Optional

_LOG_HALF: float = math.log(0.5)  # log(0.5), used throughout


def _logsumexp2(a: float, b: float) -> float:
    """Numerically stable log(exp(a) + exp(b))."""
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _log_kt(a: float, b: float, bit: int) -> float:
    """Log KT sequential probability for `bit` given counts (a zeros, b ones)."""
    if bit == 0:
        return math.log((a + 0.5) / (a + b + 1.0))
    return math.log((b + 0.5) / (a + b + 1.0))


class _Node:
    """A single node in the context tree."""

    __slots__ = ("a", "b", "log_pe", "log_pw", "children")

    def __init__(self) -> None:
        self.a: float = 0.0        # count of 0s through this node
        self.b: float = 0.0        # count of 1s through this node
        self.log_pe: float = 0.0   # log KT block probability (cumulative product)
        self.log_pw: float = 0.0   # log weighted block probability
        self.children: dict[int, "_Node"] = {}


def _update_node(node: _Node, path: list[int], depth: int, max_depth: int, bit: int) -> None:
    """Update node in-place with a new observation.

    Processes the full context path recursively (deepest node first on the way
    back up), then updates this node's log_pe and log_pw using the block formula.
    """
    log_p_kt = _log_kt(node.a, node.b, bit)

    if depth >= len(path) or depth >= max_depth:
        # Leaf: P_w = P_e (no children contributing to block prob)
        node.log_pe += log_p_kt
        node.log_pw = node.log_pe
        node.a += bit == 0
        node.b += bit == 1
        return

    ctx_bit = path[depth]
    if ctx_bit not in node.children:
        node.children[ctx_bit] = _Node()

    # Recurse first so the child's log_pw is fresh when we compute ours.
    _update_node(node.children[ctx_bit], path, depth + 1, max_depth, bit)

    # Update this node's block probabilities.
    node.log_pe += log_p_kt

    # P_w(s, x^n) = 0.5 * P_e(s, x^n) + 0.5 * P_w(s0, x^n) * P_w(s1, x^n)
    # Absent child contributes P_w = 1.0 (empty-sequence block prob), i.e. log_pw = 0.
    log_pw_c0 = node.children[0].log_pw if 0 in node.children else 0.0
    log_pw_c1 = node.children[1].log_pw if 1 in node.children else 0.0
    log_pw_children = log_pw_c0 + log_pw_c1

    # log(0.5 * P_e + 0.5 * P_w_c0 * P_w_c1)
    # = log(0.5) + log(P_e + P_w_children)
    # = LOG_HALF  + logsumexp(log_pe, log_pw_children)
    node.log_pw = _LOG_HALF + _logsumexp2(node.log_pe, log_pw_children)

    node.a += bit == 0
    node.b += bit == 1


def _dry_update_log_pw(
    node: _Node, path: list[int], depth: int, max_depth: int, bit: int
) -> float:
    """Return the new log_pw at this node if we were to update with `bit`.

    Does NOT modify the tree.  Used for prediction without committing an update.

    For an empty subtree (node has never been visited), returns _LOG_HALF for
    any bit — by induction, every empty node at any depth contributes log(0.5).
    """
    log_p_kt = _log_kt(node.a, node.b, bit)
    new_log_pe = node.log_pe + log_p_kt

    if depth >= len(path) or depth >= max_depth:
        return new_log_pe  # leaf: P_w = P_e

    ctx_bit = path[depth]

    if ctx_bit not in node.children:
        # Empty child — an empty subtree at any depth contributes log(0.5)
        # for any single new bit (all KT probs are 0.5 on an empty node).
        new_child_log_pw = _LOG_HALF
    else:
        new_child_log_pw = _dry_update_log_pw(
            node.children[ctx_bit], path, depth + 1, max_depth, bit
        )

    # Other child is unchanged.
    other_child = 1 - ctx_bit
    other_log_pw = node.children[other_child].log_pw if other_child in node.children else 0.0

    new_log_pw_children = new_child_log_pw + other_log_pw
    return _LOG_HALF + _logsumexp2(new_log_pe, new_log_pw_children)


class CTW:
    """Context Tree Weighting for binary sequences (textbook block-probability version).

    Parameters
    ----------
    depth : int
        Maximum context depth D.  Recommended values: 4, 8, 12.
        Deeper trees capture longer-range patterns; CTW with depth D converges
        well after ~2^D context symbols.
    """

    def __init__(self, depth: int = 8) -> None:
        if depth < 1:
            raise ValueError(f"depth must be >= 1, got {depth}")
        self.depth = depth
        self._root = _Node()

    # ------------------------------------------------------------------
    # Public API (unchanged from previous version)
    # ------------------------------------------------------------------

    def predict(self, history: list[int]) -> tuple[float, float]:
        """Return (P(next=0), P(next=1)) from the current CTW distribution.

        Does NOT update internal counts.  Call update() after predicting.
        Uses log-domain ratio: P(b | x^t) = exp(log_pw_new - log_pw_old).
        """
        path = self._context_path(history)
        old_log_pw = self._root.log_pw
        log_p0 = _dry_update_log_pw(self._root, path, 0, self.depth, 0) - old_log_pw
        log_p1 = _dry_update_log_pw(self._root, path, 0, self.depth, 1) - old_log_pw
        # Normalise for floating-point safety (should already sum to ~1).
        log_total = _logsumexp2(log_p0, log_p1)
        return math.exp(log_p0 - log_total), math.exp(log_p1 - log_total)

    def update(self, history: list[int], bit: int) -> float:
        """Observe `bit` after `history`.  Returns P(bit | history).

        Updates internal counts along the full context path so subsequent
        calls benefit from this observation.
        """
        path = self._context_path(history)
        old_log_pw = self._root.log_pw
        _update_node(self._root, path, 0, self.depth, bit)
        # Sequential prob = new block prob / old block prob
        log_p = self._root.log_pw - old_log_pw
        return math.exp(log_p)

    def score_sequence(
        self,
        context: list[int],
        prediction: list[int],
        *,
        depth: Optional[int] = None,
    ) -> dict:
        """Score a prediction window given a context using a FRESH CTW tree.

        A new CTW instance is created per call so sequences are independent.

        Parameters
        ----------
        context : list[int]
            Past symbols (0/1) used to warm up the CTW tree.
        prediction : list[int]
            Symbols to score (0/1).
        depth : int, optional
            Override tree depth for this call; defaults to self.depth.

        Returns
        -------
        dict with:
            h_ctw_bits_per_sym : float  — mean cross-entropy (bits/symbol)
            depth               : int   — tree depth used
            n_context           : int
            n_predicted         : int
        """
        d = depth if depth is not None else self.depth
        ctw = CTW(depth=d)

        history: list[int] = []
        for bit in context:
            ctw.update(history, bit)
            history.append(bit)

        neg_log_probs: list[float] = []
        for bit in prediction:
            p = ctw.update(history, bit)
            neg_log_probs.append(-math.log2(max(p, 1e-300)))
            history.append(bit)

        return {
            "h_ctw_bits_per_sym": sum(neg_log_probs) / len(neg_log_probs),
            "depth": d,
            "n_context": len(context),
            "n_predicted": len(prediction),
        }

    def score_sequence_str(
        self,
        sequence: str,
        *,
        context_len: int = 100,
        predict_len: int = 100,
        depth: Optional[int] = None,
    ) -> dict:
        """Convenience wrapper accepting the ASCII '0'/'1' string format.

        sequence : 200-character ASCII string of '0' and '1'.
        Returns the same dict as score_sequence() plus context_len / predict_len.
        """
        assert len(sequence) == context_len + predict_len, (
            f"sequence length {len(sequence)} != "
            f"context_len {context_len} + predict_len {predict_len}"
        )
        assert all(c in "01" for c in sequence), "sequence must be ASCII '0'/'1' string"

        context = [int(c) for c in sequence[:context_len]]
        prediction = [int(c) for c in sequence[context_len:]]
        result = self.score_sequence(context, prediction, depth=depth)
        result["context_len"] = context_len
        result["predict_len"] = predict_len
        return result

    def reset(self) -> None:
        """Reset the tree to its initial (empty) state."""
        self._root = _Node()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _context_path(self, history: list[int]) -> list[int]:
        """Most-recent-first context of length min(len(history), depth)."""
        n = min(len(history), self.depth)
        return list(reversed(history[-n:])) if n > 0 else []
