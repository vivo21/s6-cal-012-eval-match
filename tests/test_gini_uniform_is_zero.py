"""AC2 — perfectly uniform exposure gives Gini exactly 0.

The identity assertion (``== 0.0``, not a tolerance) is the point: the report
prints whatever the function returns, and a client who asked "uniform exposure
must be 0" is not served by ``-2.220446049250313e-16``.

Where the hazard actually is, established by measuring rather than assuming:

* the O(n²) double sum in :func:`cal.metrics.gini` is already exactly 0 on a
  uniform vector — every ``|x_i - x_j|`` term is itself 0, nothing cancels.
* the O(n log n) closed form in :func:`cal.bootstrap.gini_sorted`, which the
  bootstrap and the point estimate actually call, *is* a difference of nearly
  equal terms. Without its guard it returns +/-2.2e-16 on uniform vectors whose
  counts are not integers, i.e. a negative Gini.

So AC2 is enforced on both paths, and on the report object as a whole, not just
on the helper a reader might assume is used.

Hand-worked non-uniform values, worked out on paper:

    [1, 2, 3]      mean = 2,   sum|xi-xj| over 9 pairs = 0+1+2+1+0+1+2+1+0 = 8
                   G = 8 / (2 * 3**2 * 2) = 8/36 = 2/9  = 0.2222222222222222

    [1, 1, 1, 1, 5] mean = 1.8, sum|xi-xj| = 8 pairs * 4 = 32
                   G = 32 / (2 * 5**2 * 1.8) = 32/90 = 16/45 = 0.3555555555555556

    [0, 0, 0, 0, 10] mean = 2, sum|xi-xj| = 4 pairs of 10 and 4 of 10 = 80
                   G = 80 / (2 * 5**2 * 2) = 80/100 = 0.8
"""
import numpy as np
import pytest

from cal import bootstrap as bs
from cal import metrics as m


def test_gini_is_exactly_zero_for_uniform_exposure():
    counts = [7, 7, 7, 7, 7, 7]
    result = m.gini(counts)
    assert result == 0.0  # identity, not approx: AC2 asks for 0
    assert repr(result) == "0.0"


def test_gini_sorted_is_exactly_zero_for_uniform_non_integer_counts():
    """The path the report uses, on the input shape that breaks the closed form.

    Measured without the guard: ``gini_sorted([1/3]*7)`` = -2.220446049250313e-16
    and ``gini_sorted([0.1]*9)`` = +2.220446049250313e-16. A negative inequality
    coefficient in a report is not a rounding detail, it is an impossible value.
    """
    for vec in ([1 / 3] * 7, [0.1] * 9, [2.5] * 4, [1 / 7] * 23):
        got = bs.gini_sorted(np.asarray(vec, dtype=float))
        assert got == 0.0, (vec[:2], repr(got))
        assert m.gini(vec) == 0.0
    # integer counts happened to cancel exactly even without the guard,
    # so an integer-only test would have hidden this defect
    assert bs.gini_sorted(np.asarray([7.0] * 6)) == 0.0


def test_gini_uniform_single_enterprise():
    assert m.gini([5]) == 0.0


def test_gini_hand_value_two_nine():
    assert m.gini([1, 2, 3]) == pytest.approx(2 / 9, abs=1e-12)


def test_gini_hand_value_sixteen_forty_fifth():
    assert m.gini([1, 1, 1, 1, 5]) == pytest.approx(16 / 45, abs=1e-12)


def test_gini_hand_value_zero_tail():
    assert m.gini([0, 0, 0, 0, 10]) == pytest.approx(0.8, abs=1e-12)


def test_gini_all_zero_is_none_not_zero():
    """No exposure at all is not "perfectly equal exposure" -- report nothing."""
    assert m.gini([0, 0, 0]) is None


def test_report_level_gini_is_exactly_zero_for_a_uniform_replay():
    """AC2 as the reviewer sees it: the number inside ``metrics.json``.

    Six enterprises, four cards, every card recommending every enterprise once,
    so every enterprise has exactly 4 recommendations. Asserting on the report
    object closes the gap that let a mutant survive: guarding only the helper
    that the report does not call proves nothing.
    """
    from cal.eval_match import build_report

    ents = [{"enterprise_id": "e%d" % i, "joined_on": "2026-01-01"} for i in range(6)]
    cards, labels = [], {}
    for c in range(4):
        ranked = [{"enterprise_id": "e%d" % i, "score": round(0.9 - 0.01 * i, 4)} for i in range(6)]
        cards.append({"card_id": "c%d" % c, "requirement_type": "supply", "ranked": ranked})
        labels["c%d" % c] = {"e%d" % i: (i % 3) for i in range(6)}
    replay = {
        "policy_version": "t", "generated_at": "2026-11-30T00:00:00+08:00",
        "snapshot_date": "2026-11-30", "display_threshold": 0.5,
        "enterprises": ents, "cards": cards,
    }
    report = build_report(replay, {"labels": labels}, resamples=20)
    block = report["global"]["exposure_gini"]
    assert block["value"] == 0.0
    assert repr(block["value"]) == "0.0"
    # a uniform replay must not produce a negative interval either
    assert block["ci95"]["lo"] == 0.0 and block["ci95"]["hi"] == 0.0
    assert block["bootstrap_mean"] == 0.0


def test_gini_empty_is_none():
    assert m.gini([]) is None


def test_gini_definition_and_sorted_form_agree():
    """Independent oracle: the O(n**2) definition vs the rank-based closed form.

    The bootstrap uses the fast form 1,000 times; if the two disagree the CI is
    built on a different statistic than the point estimate.
    """
    rng = np.random.default_rng(7)
    for n in (2, 3, 8, 17, 40):
        for _ in range(20):
            counts = rng.integers(0, 25, size=n)
            if counts.sum() == 0:
                continue
            slow = m.gini([float(c) for c in counts])
            fast = bs.gini_sorted(counts.astype(float))
            assert slow == pytest.approx(fast, abs=1e-12), (n, counts.tolist())


def test_gini_permutation_invariant():
    base = [1, 2, 3, 9, 0]
    g1 = m.gini(base)
    g2 = m.gini(list(reversed(base)))
    assert g1 == pytest.approx(g2, abs=1e-15)


def test_gini_scale_invariant():
    """Multiplying every exposure by a constant must not change inequality."""
    assert m.gini([1, 2, 3]) == pytest.approx(m.gini([100, 200, 300]), abs=1e-12)
