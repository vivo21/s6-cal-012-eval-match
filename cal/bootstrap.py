"""Cluster bootstrap over requirement cards.

The resampling unit is the requirement card, never the row: candidates inside
one card share a query and a candidate set, so they are dependent. Treating each
candidate as an independent draw would understate the interval by roughly the
square root of the list length.

Everything here is driven by a single seed through ``numpy.random.Generator(
PCG64(seed))`` so the interval is reproducible on any machine that has the same
inputs, the same seed and the same resample count.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# single source of truth for the named thresholds; bootstrap must not restate them
from .metrics import HEAD_SHARE, NEW_MEMBER_DAYS

SEED = 20261204
RESAMPLES = 1000
CI_LOW_PCT = 2.5
CI_HIGH_PCT = 97.5

# metric names whose point estimate is a macro average over cards
MACRO_METRICS = (
    "precision_at_5",
    "precision_at_10",
    "ndcg_at_10",
    "mrr",
)
POOLED_METRICS = ("review_adoption_rate",)
EXPOSURE_METRICS = (
    "supply_coverage",
    "exposure_gini",
    "head_concentration",
    "new_member_exposure_share",
)


def make_rng(seed: int = SEED) -> np.random.Generator:
    """Explicit PCG64 so the stream does not depend on numpy's default-bitgen choices."""
    return np.random.default_rng(np.random.PCG64(seed))


def percentile_interval(values: Sequence[float]) -> Optional[Dict[str, float]]:
    """2.5 / 97.5 percentile interval of a bootstrap distribution.

    ``None`` when the distribution is empty or entirely undefined, matching how
    the point estimates report ``None`` rather than inventing a number.
    """
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    if arr.size == 0:
        return None
    lo = float(np.percentile(arr, CI_LOW_PCT))
    hi = float(np.percentile(arr, CI_HIGH_PCT))
    return {"lo": lo, "hi": hi}


def distribution_stats(values: Sequence[float]) -> Dict[str, object]:
    """Interval *and* mean of the resampling distribution, as one block.

    The mean is not decoration. For the set-level exposure statistics the
    cluster bootstrap is biased: resampling a card with replacement duplicates
    its whole candidate list, which concentrates exposure on that card's
    enterprises, so the resampling distribution sits above the value computed
    once over the replay. Publishing an interval without the mean would let a
    reader assume the interval is centred on the point estimate. With the mean
    next to it the bias is measurable rather than hidden — see the README
    section "why an exposure interval can miss its own point estimate".
    """
    arr = np.asarray([v for v in values if v is not None], dtype=float)
    return {
        "ci95": percentile_interval(arr),
        "bootstrap_mean": float(arr.mean()) if arr.size else None,
        "bootstrap_draws": int(arr.size),
    }


def macro_point(values: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return float(sum(vals) / len(vals))


def pooled_point(numer: int, denom: int) -> Optional[float]:
    if denom == 0:
        return None
    return numer / denom


def bootstrap_macro(
    per_card: Sequence[Optional[float]],
    rng: np.random.Generator,
    resamples: int = RESAMPLES,
) -> Dict[str, Optional[float]]:
    """CI for a macro average: resample card indices, average their stored value.

    Undefined cards (e.g. a card with no relevant label has no NDCG) are dropped
    from the average of the draw that contains them, which is the same rule the
    point estimate uses.
    """
    vals = np.asarray(
        [np.nan if v is None else float(v) for v in per_card], dtype=float
    )
    n = vals.size
    draws: List[float] = []
    for _ in range(resamples):
        pick = rng.integers(0, n, size=n)
        sel = vals[pick]
        ok = ~np.isnan(sel)
        if not ok.any():
            continue
        draws.append(float(sel[ok].mean()))
    stats = distribution_stats(draws)
    return {"point": None, "ci": stats["ci95"], "bootstrap_mean": stats["bootstrap_mean"]}


def bootstrap_pooled(
    accepted_per_card: Sequence[int],
    shown_per_card: Sequence[int],
    rng: np.random.Generator,
    resamples: int = RESAMPLES,
) -> Dict[str, Optional[float]]:
    """CI for a pooled proportion under card resampling.

    Resampling a card k times multiplies its contribution to numerator and
    denominator by k, which is exactly what the weighted ratio below does -- so
    this is a true cluster bootstrap of the pooled statistic, not a macro average
    dressed up as one.
    """
    acc = np.asarray(accepted_per_card, dtype=float)
    shown = np.asarray(shown_per_card, dtype=float)
    n = acc.size
    draws: List[float] = []
    for _ in range(resamples):
        pick = rng.integers(0, n, size=n)
        mult = np.bincount(pick, minlength=n).astype(float)
        denom = float((mult * shown).sum())
        if denom == 0.0:
            continue
        draws.append(float((mult * acc).sum() / denom))
    stats = distribution_stats(draws)
    return {"point": None, "ci": stats["ci95"], "bootstrap_mean": stats["bootstrap_mean"]}


class ExposureFrame:
    """Per-card exposure contributions as matrices, so resampling is two matmuls.

    ``counts_matrix[c, e]``  how often card c recommended enterprise e
    ``top_matrix[c, e]``     whether e appeared in card c's top-10

    Resampling cards with multiplicity ``mult`` then gives the whole replay's
    exposure vector as ``mult @ counts_matrix`` and the covered set as
    ``(mult @ top_matrix) > 0``. Without this the bootstrap would rebuild
    dictionaries 1,000 times.
    """

    def __init__(self, universe: Sequence[str], cards: Sequence[Dict]) -> None:
        self.universe = sorted(set(universe))
        self.idx = {eid: i for i, eid in enumerate(self.universe)}
        n, u = len(cards), len(self.universe)
        self.counts = np.zeros((n, u), dtype=float)
        self.top = np.zeros((n, u), dtype=float)
        for ci, card in enumerate(cards):
            for pos, entry in enumerate(card["ranked"]):
                ei = self.idx.get(entry["enterprise_id"])
                if ei is None:
                    continue
                self.counts[ci, ei] += 1.0
                if pos < 10:
                    self.top[ci, ei] += 1.0
        self._total_counts = self.counts.sum(axis=0)
        self._covered = (self.top.sum(axis=0) > 0).astype(float)

    # ---- point estimates over every card in the frame ----------------------

    def point(self, tenure: np.ndarray) -> Dict[str, Optional[float]]:
        return self._stats(self._total_counts, self._covered, tenure)

    # ---- cluster bootstrap over cards --------------------------------------

    def bootstrap(self, tenure: np.ndarray, rng: np.random.Generator,
                  resamples: int = RESAMPLES) -> Dict[str, Dict]:
        n = self.counts.shape[0]
        draws: Dict[str, List[float]] = {k: [] for k in EXPOSURE_METRICS}
        for _ in range(resamples):
            pick = rng.integers(0, n, size=n)
            mult = np.bincount(pick, minlength=n).astype(float)
            counts = mult @ self.counts
            covered = ((mult @ self.top) > 0).astype(float)
            stats = self._stats(counts, covered, tenure)
            for k in EXPOSURE_METRICS:
                if stats[k] is not None:
                    draws[k].append(stats[k])
        return {k: distribution_stats(v) for k, v in draws.items()}

    @staticmethod
    def _stats(counts: np.ndarray, covered: np.ndarray, tenure: np.ndarray) -> Dict[str, Optional[float]]:
        u = counts.size
        total = float(counts.sum())
        out: Dict[str, Optional[float]] = {
            "supply_coverage": float(covered.sum() / u) if u else 0.0,
            "exposure_gini": gini_sorted(counts),
            "head_concentration": None,
            "new_member_exposure_share": None,
        }
        if total == 0.0:
            out["head_concentration"] = None
            out["new_member_exposure_share"] = None
            return out
        head_n = max(1, int(np.ceil(HEAD_SHARE * u)))
        order = np.argsort(-counts, kind="stable")
        out["head_concentration"] = float(counts[order[:head_n]].sum() / total)
        fresh = (tenure >= 0) & (tenure <= NEW_MEMBER_DAYS)
        out["new_member_exposure_share"] = float(counts[fresh].sum() / total)
        return out


def gini_sorted(counts: np.ndarray) -> Optional[float]:
    """Same statistic as :func:`cal.metrics.gini`, computed in O(n log n).

    For counts sorted ascending:

        G = (2 * sum_i (i + 1) * x_i) / (n * sum(x)) - (n + 1) / n

    Kept next to the definition-based version so the tests can assert the two
    agree to 1e-12; the bootstrap needs the fast form because it evaluates Gini
    1,000 times and the double-sum form is O(n**2).

    The all-equal guard is **load-bearing here**, unlike in the double-sum
    version. This formula is a difference of two nearly equal terms, so on an
    exactly uniform vector with non-integer counts (``[1/3] * 7``) it returns
    +/-2.2e-16 — a *negative* Gini. The exposure pipeline happens to feed this
    function integer counts, where the cancellation is exact, but a bootstrap
    resample that ever weights counts fractionally would surface it, and a
    negative inequality coefficient in a report is indefensible.
    """
    n = counts.size
    if n == 0:
        return None
    total = float(counts.sum())
    if total == 0.0:
        return None
    if np.all(counts == counts[0]):
        return 0.0
    order = np.sort(counts)
    weighted = float(np.dot(np.arange(1, n + 1, dtype=float), order))
    return (2.0 * weighted) / (n * total) - (n + 1.0) / n
