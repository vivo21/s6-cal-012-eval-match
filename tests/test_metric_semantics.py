"""Ranking-quality metric semantics that the hand samples do not pin down.

Handed to these tests because they are about *policy* decisions in the
implementation (denominator choice, undefined-vs-zero, threshold coming from the
document) rather than arithmetic.
"""
import pytest

from cal import metrics as m


# ---- Precision@K ---------------------------------------------------------

def test_precision_relevant_threshold_is_two():
    assert m.precision_at_k([2], 1) == 1.0
    assert m.precision_at_k([1], 1) == 0.0


def test_precision_short_list_uses_its_own_length():
    """3 shown candidates -> denominator 3, not 5.

    Padding the denominator with slots that were never shown would report the
    system as worse than it behaved, and would let a shorter list look like a
    different policy rather than a shorter list.
    """
    assert m.precision_at_k([2, 2, 2], 5) == 1.0
    assert m.precision_at_k([2, 2, 2], 10) == 1.0


def test_precision_empty_list_is_zero():
    assert m.precision_at_k([], 5) == 0.0


def test_precision_higher_ranked_relevance_still_counts_once():
    assert m.precision_at_k([3, 3, 3, 3, 3], 5) == 1.0
    assert m.precision_at_k([0, 0, 0, 0, 0], 5) == 0.0


def test_precision_rejects_bad_k():
    with pytest.raises(ValueError):
        m.precision_at_k([1], 0)


# ---- MRR -----------------------------------------------------------------

def test_mrr_first_relevant_only():
    assert m.reciprocal_rank([0, 1, 2, 3]) == pytest.approx(1 / 3, abs=1e-12)
    assert m.reciprocal_rank([3]) == 1.0
    assert m.reciprocal_rank([0, 0, 0]) == 0.0


def test_mrr_ignores_later_relevant_candidates():
    assert m.reciprocal_rank([2, 3, 3]) == 1.0


# ---- review adoption rate ------------------------------------------------

def test_adoption_threshold_comes_from_the_document():
    """The same candidates give different rates under different display policies."""
    scored = [(0.9, 3), (0.6, 0), (0.3, 3)]
    assert m.review_adoption_rate(scored, threshold=0.5) == pytest.approx(1 / 2, abs=1e-12)
    assert m.review_adoption_rate(scored, threshold=0.2) == pytest.approx(2 / 3, abs=1e-12)
    assert m.review_adoption_rate(scored, threshold=0.95) is None


def test_adoption_empty_denominator_is_none():
    assert m.review_adoption_rate([(0.1, 3)], threshold=0.5) is None
    assert m.review_adoption_rate([], threshold=0.5) is None


def test_adoption_threshold_is_inclusive():
    assert m.review_adoption_rate([(0.5, 2)], threshold=0.5) == 1.0


# ---- relevance validation ------------------------------------------------

@pytest.mark.parametrize("bad", [-1, 10, 1.5, "2", True, None])
def test_relevance_rejects_out_of_range_or_non_integer(bad):
    with pytest.raises((ValueError, TypeError)):
        m.gain(bad)


def test_validation_reaches_through_every_metric():
    """A bad label must not survive into a metric silently.

    The graded scale used by the fixtures is 0..3; ``MAX_GRADED_REL`` is a
    sanity bound that catches a label set that drifted into scores or ids
    (gain is exponential, so a stray 50 is not just wrong, it is unusable).
    """
    for call in (
        lambda: m.precision_at_k([12], 5),
        lambda: m.dcg_at_k([-1]),
        lambda: m.idcg_at_k([1, 99]),
        lambda: m.reciprocal_rank([-2]),
    ):
        with pytest.raises((ValueError, TypeError)):
            call()
    # the bound is a bound, not a rejection of the real scale
    assert m.precision_at_k([5], 5) == 1.0
