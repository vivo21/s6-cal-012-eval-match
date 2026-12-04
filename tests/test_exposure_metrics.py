"""Exposure-health metrics: coverage, head concentration, new-member share.

Hand-worked vectors throughout. The candidate universe is always explicit,
because coverage is a *share of the universe*: an implementation that counted
only enterprises that actually appeared would always report 1.0 and look healthy.
"""
import pytest

from cal import metrics as m

UNIVERSE = ["e1", "e2", "e3", "e4"]


# ---- supply coverage -----------------------------------------------------

def test_coverage_counts_only_enterprises_that_reached_a_top10():
    assert m.supply_coverage(["e1", "e3"], UNIVERSE) == pytest.approx(0.5, abs=1e-12)


def test_coverage_ignores_ids_outside_the_universe():
    """A recommended id that is not a candidate must not inflate either side."""
    assert m.supply_coverage(["e1", "ghost"], UNIVERSE) == pytest.approx(0.25, abs=1e-12)


def test_coverage_full_and_empty():
    assert m.supply_coverage(["e1", "e2", "e3", "e4"], UNIVERSE) == 1.0
    assert m.supply_coverage([], UNIVERSE) == 0.0
    assert m.supply_coverage([], []) == 0.0


def test_coverage_deduplicates_repeat_exposures():
    assert m.supply_coverage(["e1", "e1", "e1"], UNIVERSE) == pytest.approx(0.25, abs=1e-12)


# ---- head concentration --------------------------------------------------

def test_head_concentration_hand_value_head_of_one():
    """n=10 -> head = ceil(0.1*10) = 1 enterprise: "a" with 10 of 19."""
    counts = {"a": 10}
    counts.update({k: 1 for k in "bcdefghij"})
    assert m.head_concentration(counts) == pytest.approx(10 / 19, abs=1e-12)


def test_head_grows_to_two_at_eleven_enterprises():
    """n=11 -> ceil(1.1) = 2, so the head is the top 100 plus one 1 = 101/110."""
    counts = {"a": 100}
    counts.update({"e%02d" % i: 1 for i in range(10)})
    assert m.head_concentration(counts) == pytest.approx(101 / 110, abs=1e-12)


def test_head_concentration_all_equal():
    counts = {k: 5 for k in "abcdefghij"}
    assert m.head_concentration(counts) == pytest.approx(1 / 10, abs=1e-12)


def test_head_concentration_empty_and_zero():
    assert m.head_concentration({}) is None
    assert m.head_concentration({"a": 0, "b": 0}) is None


def test_head_concentration_is_independent_of_dict_order():
    base = {"a": 9, "b": 5, "c": 1, "d": 1, "e": 1, "f": 1, "g": 1, "h": 1, "i": 1, "j": 1}
    shuffled = dict(sorted(base.items(), key=lambda kv: kv[1]))
    assert m.head_concentration(base) == pytest.approx(m.head_concentration(shuffled), abs=1e-15)


# ---- new-member exposure share -------------------------------------------

def test_new_member_window_is_inclusive_at_ninety_days():
    tenure = {"a": 90, "b": 91}
    assert m.new_member_exposure_share({"a": 1, "b": 1}, tenure) == pytest.approx(0.5, abs=1e-12)


def test_negative_tenure_is_never_counted_as_new():
    """Joined *after* the snapshot is bad data, not a brand-new member."""
    assert m.new_member_exposure_share({"a": 1}, {"a": -5}) == pytest.approx(0.0, abs=1e-12)


def test_missing_join_date_contributes_nothing():
    assert m.new_member_exposure_share({"a": 1, "b": 1}, {"a": 10}) == pytest.approx(0.5, abs=1e-12)


def test_new_member_share_zero_total_is_none():
    assert m.new_member_exposure_share({"a": 0}, {"a": 1}) is None


# ---- aggregation over cards ----------------------------------------------

def test_recommendation_counts_keep_zero_exposure_enterprises():
    """Never-recommended enterprises stay at 0 — dropping them is what makes a
    concentration metric look flattering."""
    cards = [{"card_id": "c1", "ranked": [{"enterprise_id": "e1", "score": 0.9}]}]
    assert m.recommendation_counts(cards, UNIVERSE) == {"e1": 1.0, "e2": 0.0, "e3": 0.0, "e4": 0.0}


def test_recommendation_counts_one_per_appearance():
    cards = [
        {"card_id": "c1", "ranked": [{"enterprise_id": "e1", "score": 0.9},
                                    {"enterprise_id": "e1", "score": 0.8}]},
        {"card_id": "c2", "ranked": [{"enterprise_id": "e1", "score": 0.9}]},
    ]
    assert m.recommendation_counts(cards, UNIVERSE)["e1"] == 3.0


def test_top10_only_takes_the_first_ten_ranks():
    cards = [{"card_id": "c1",
              "ranked": [{"enterprise_id": "e%d" % i, "score": 1.0 - 0.01 * i} for i in range(13)]}]
    assert len(m.top10_ids(cards)) == 10
    assert "e12" not in m.top10_ids(cards)


def test_exposure_metrics_end_to_end_on_a_tiny_replay():
    """counts = [2,1,0,0] over the four-enterprise universe.

    mean = 3/4. Over the 16 ordered pairs the absolute differences are
    2*( |2-1| + |2-0| + |2-0| + |1-0| + |1-0| + |0-0| ) = 2*(1+2+2+1+1+0) = 14,
    so Gini = 14 / (2 * 4 * 4 * 3/4) = 14/24 = 7/12.
    head  = ceil(0.4) = 1 -> 2/3;  new members e1(10d) + e4(89d) -> 2/3
    (e3 is new too but has zero exposure, so it adds nothing to the numerator)
    """
    cards = [
        {"card_id": "c1", "ranked": [{"enterprise_id": "e1", "score": 0.9},
                                    {"enterprise_id": "e2", "score": 0.8}]},
        {"card_id": "c2", "ranked": [{"enterprise_id": "e1", "score": 0.9}]},
    ]
    got = m.exposure_metrics(cards, UNIVERSE, {"e1": 10, "e2": 500, "e3": 0, "e4": 89})
    assert got["supply_coverage"] == pytest.approx(0.5, abs=1e-12)
    assert got["exposure_gini"] == pytest.approx(7 / 12, abs=1e-12)
    assert got["head_concentration"] == pytest.approx(2 / 3, abs=1e-12)
    assert got["new_member_exposure_share"] == pytest.approx(2 / 3, abs=1e-12)
