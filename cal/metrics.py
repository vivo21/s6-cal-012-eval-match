"""Pure metric functions for cal eval-match.

Every function here is deterministic and free of I/O, so each metric can be
checked against a hand calculation rather than against another implementation.

Notation used throughout (also the notation of the README metric table):

    rel(i)   graded relevance of the candidate at rank i (0..3 integer)
    K        cut-off, either 5 or 10
    g(i)     gain = 2**rel(i) - 1
    d(i)     discount = log2(i + 1)   with ranks 1-based, so d(1) = 1

Aggregation policy (the ticket does not fix it, so it is fixed here and stated
in the README rather than left implicit):

    * Precision@K, NDCG@K, MRR          -> macro average over requirement cards
    * review adoption rate              -> pooled proportion over candidates
    * coverage / Gini / head / new-comer-> set-level statistic over the replay
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence

# ---- named constants (the ticket names these numbers, so the code does too) --

RELEVANT_AT = 2            # relevance >= 2 counts as relevant
K_SHORT = 5
K_LONG = 10
NEW_MEMBER_DAYS = 90       # "within 90 days of joining"
HEAD_SHARE = 0.10          # top 10% of enterprises by recommendation count
MIN_SUBGROUP_CARDS = 30    # below this a subgroup reports its size only
MAX_GRADED_REL = 9         # sanity bound: gain is exponential in rel


# --------------------------------------------------------------------------
# validation
# --------------------------------------------------------------------------

def _check_rel(rel: int) -> int:
    if not isinstance(rel, int) or isinstance(rel, bool):
        raise TypeError("relevance must be an integer, got %r" % (rel,))
    if rel < 0:
        raise ValueError("relevance must be non-negative, got %d" % rel)
    if rel > MAX_GRADED_REL:
        raise ValueError("relevance %d exceeds the graded scale (max %d)" % (rel, MAX_GRADED_REL))
    return rel


def gain(rel: int) -> float:
    """g = 2**rel - 1, so an irrelevant candidate contributes exactly 0."""
    return float(2 ** _check_rel(rel) - 1)


def discount(rank: int) -> float:
    """d = log2(rank + 1) for a 1-based rank; rank 1 is not discounted at all."""
    if rank < 1:
        raise ValueError("ranks are 1-based, got %d" % rank)
    return math.log2(rank + 1)


# --------------------------------------------------------------------------
# ranking quality
# --------------------------------------------------------------------------

def precision_at_k(ranked_rel: Sequence[int], k: int) -> float:
    """Fraction of the top-k that is relevant.

    A ranked list shorter than k is scored against the length it actually has:
    padding the denominator with candidates that were never shown would credit
    the system for slots it did not use. Callers count how often this happens
    (``truncated_cards`` in the report) so the reader can see it.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    rels = [_check_rel(r) for r in ranked_rel]
    denom = min(k, len(rels))
    if denom == 0:
        return 0.0
    hits = sum(1 for r in rels[:k] if r >= RELEVANT_AT)
    return hits / denom


def dcg_at_k(ranked_rel: Sequence[int], k: int = K_LONG) -> float:
    """DCG@K = sum over the first K ranks of g(i) / d(i)."""
    total = 0.0
    for i, rel in enumerate(ranked_rel[:k], start=1):
        total += gain(rel) / discount(i)
    return total


def idcg_at_k(all_rel: Sequence[int], k: int = K_LONG) -> float:
    """IDCG@K: the same gain/discount applied to the best ordering of the card.

    The ideal ordering is the card's own labels sorted descending -- the card is
    scored against the best it could have done with the candidates it had, not
    against a hypothetical perfect answer set. Reversed ties are harmless here:
    equal labels contribute equal gain, so any tie order gives one value.
    """
    ideal = sorted((_check_rel(r) for r in all_rel), reverse=True)[:k]
    return dcg_at_k(ideal, k)


def ndcg_at_k(ranked_rel: Sequence[int], k: int = K_LONG) -> Optional[float]:
    """NDCG@K = DCG@K / IDCG@K, or ``None`` when IDCG@K is 0.

    IDCG is 0 exactly when every label on the card has gain 0, i.e. every
    relevance is 0 (gain(1) = 1, so a single rel=1 label already makes the card
    scorable). Reporting ``None`` rather than ``0.0`` is the point: a card that
    had nothing relevant to show would otherwise enter the macro average as a
    "perfect zero" and pull the mean down for reasons unrelated to ranking
    quality. The report counts those cards separately
    (``counts.cards_with_no_relevant_label``).
    """
    ideal = idcg_at_k(ranked_rel, k)
    if ideal == 0.0:
        return None
    return dcg_at_k(ranked_rel, k) / ideal


def ndcg_parts(ranked_rel: Sequence[int], k: int = K_LONG) -> Dict[str, Optional[float]]:
    """DCG, IDCG and NDCG together, so a test can pin the intermediates.

    Without the intermediates a pair of compensating errors (wrong discount in
    both DCG and IDCG) would still land on the right ratio.
    """
    ideal = idcg_at_k(ranked_rel, k)
    actual = dcg_at_k(ranked_rel, k)
    return {
        "dcg": actual,
        "idcg": ideal,
        "ndcg": None if ideal == 0.0 else actual / ideal,
    }


def reciprocal_rank(ranked_rel: Sequence[int]) -> float:
    """1 / rank of the first relevant candidate, 0 when the card has none."""
    for i, rel in enumerate(ranked_rel, start=1):
        if _check_rel(rel) >= RELEVANT_AT:
            return 1.0 / i
    return 0.0


def review_adoption_rate(scored_rel: Sequence[Sequence], threshold: float) -> Optional[float]:
    """Share of shown candidates that a reviewer would accept.

    ``scored_rel`` is a sequence of ``(display_score, relevance)`` pairs for the
    candidates at or above the display threshold. The threshold is carried by
    the replay document and passed in here -- it is deliberately not a constant
    in this module, because it is a display policy, not a metric definition.

    ``None`` when nothing clears the threshold: an empty denominator must not
    read as "0% adopted".
    """
    above = [(_check_rel(rel), score) for score, rel in scored_rel if score >= threshold]
    if not above:
        return None
    accepted = sum(1 for rel, _ in above if rel >= RELEVANT_AT)
    return accepted / len(above)


# --------------------------------------------------------------------------
# exposure health
# --------------------------------------------------------------------------

def supply_coverage(top10_enterprise_ids: Iterable[str], candidate_ids: Iterable[str]) -> float:
    """Share of the candidate universe that ever reached a top-10."""
    universe = set(candidate_ids)
    if not universe:
        return 0.0
    seen = set(top10_enterprise_ids) & universe
    return len(seen) / len(universe)


def gini(counts: Sequence[float]) -> Optional[float]:
    """Discrete Gini over an exposure vector.

        G = sum_i sum_j |x_i - x_j| / (2 * n**2 * mean)

    Guards, and what they are *not*:

    * all-zero vector -> ``None``. There is no exposure to be unequal, so a
      number would be fabricated.
    * all-equal vector -> ``0.0`` by an early return. The double sum would
      already be exactly 0 here (every ``|x_i - x_j|`` is exactly 0), so this
      return is a documented statement of intent and an O(n) short-circuit, not
      a numerical fix. The numerical hazard is in the closed form the bootstrap
      uses -- see :func:`cal.bootstrap.gini_sorted`, which needs the same guard
      because its subtraction *does* cancel: on equal non-integer vectors
      (``[1/3] * 7``) it returns +/-2.2e-16, i.e. a negative Gini.
    * counts that are equal only up to float noise (0.3 vs 0.1+0.2) are not
      caught by any guard, and are not "uniform" in the sense the acceptance
      criterion means. Compare Gini against a tolerance, never ``== 0``, unless
      the vector really is exactly equal.
    """
    n = len(counts)
    if n == 0:
        return None
    total = float(sum(counts))
    if total == 0.0:
        return None
    first = counts[0]
    if all(c == first for c in counts):
        return 0.0
    mean = total / n
    num = 0.0
    for i in range(n):
        xi = counts[i]
        for j in range(n):
            num += abs(xi - counts[j])
    return num / (2.0 * n * n * mean)


def head_concentration(counts_by_id: Dict[str, float]) -> Optional[float]:
    """Exposure share of the busiest ``HEAD_SHARE`` of the candidate universe.

    The head is ``ceil(HEAD_SHARE * n)`` enterprises, at least one, ranked by
    recommendation count descending. Ties are broken by enterprise id so the
    head is a well-defined set rather than whichever order the input happened
    to arrive in.
    """
    n = len(counts_by_id)
    if n == 0:
        return None
    total = float(sum(counts_by_id.values()))
    if total == 0.0:
        return None
    head_n = max(1, math.ceil(HEAD_SHARE * n))
    order = sorted(counts_by_id.items(), key=lambda kv: (-kv[1], kv[0]))
    head = sum(c for _, c in order[:head_n])
    return head / total


def new_member_exposure_share(
    counts_by_id: Dict[str, float],
    tenure_days_by_id: Dict[str, int],
) -> Optional[float]:
    """Share of recommendations going to enterprises that joined recently.

    "Recently" means tenure ``<= NEW_MEMBER_DAYS``. A negative tenure (joined
    after the snapshot date) is inconsistent input: it is counted in
    ``inconsistent_tenure`` by the caller and never treated as new.
    """
    total = float(sum(counts_by_id.values()))
    if total == 0.0:
        return None
    fresh = 0.0
    for eid, c in counts_by_id.items():
        tenure = tenure_days_by_id.get(eid)
        if tenure is None:
            continue
        if 0 <= tenure <= NEW_MEMBER_DAYS:
            fresh += c
    return fresh / total


# --------------------------------------------------------------------------
# exposure aggregation over requirement cards
# --------------------------------------------------------------------------

def recommendation_counts(cards: Sequence[Dict], candidate_ids: Iterable[str]) -> Dict[str, float]:
    """Count recommendations per enterprise, over the whole candidate universe.

    A recommendation is one appearance of an enterprise in one card's ranked
    list. Enterprises that were never recommended stay in the vector at zero --
    dropping them would hide exactly the tail the concentration metrics exist to
    measure.
    """
    counts = {eid: 0.0 for eid in candidate_ids}
    for card in cards:
        for entry in card["ranked"]:
            eid = entry["enterprise_id"]
            if eid in counts:
                counts[eid] += 1.0
            else:
                counts.setdefault(eid, 1.0)
    return counts


def top10_ids(cards: Sequence[Dict]) -> List[str]:
    out = []
    for card in cards:
        for entry in card["ranked"][:K_LONG]:
            out.append(entry["enterprise_id"])
    return out


def exposure_metrics(
    cards: Sequence[Dict],
    candidate_ids: Sequence[str],
    tenure_days_by_id: Dict[str, int],
) -> Dict[str, Optional[float]]:
    counts = recommendation_counts(cards, candidate_ids)
    return {
        "supply_coverage": supply_coverage(top10_ids(cards), candidate_ids),
        "exposure_gini": gini([counts[e] for e in sorted(counts)]),
        "head_concentration": head_concentration(counts),
        "new_member_exposure_share": new_member_exposure_share(counts, tenure_days_by_id),
    }
