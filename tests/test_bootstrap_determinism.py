"""Bootstrap: seed determinism, cluster unit, and interval sanity.

The ticket fixes three things — resample grouped by requirement card, 1,000
draws, fixed seed. Each has a test here, because "we used a seed" is the kind of
claim that survives a code read and dies under a rerun.
"""
import numpy as np
import pytest

from cal import bootstrap as bs
from cal import eval_match as em
from fixtures.hand_sample import LABELS, REPLAY


def test_same_seed_same_interval_different_process():
    """Re-running the whole report twice yields identical CI bounds."""
    em.validate_documents(REPLAY, LABELS)
    a = em.build_report(REPLAY, LABELS)
    b = em.build_report(REPLAY, LABELS)
    assert em.canonical_json(a) == em.canonical_json(b)


def test_different_seed_changes_the_interval_but_not_the_point_estimate():
    """On the 94-card sample the draw grid is fine enough that two seeds differ.

    The 3-card hand sample cannot be used here: its resample distribution only
    takes a handful of values, so every seed collapses onto the same interval.
    """
    from fixtures.generate_fixtures import build

    replay, labels = build()
    em.validate_documents(replay, labels)
    a = em.build_report(replay, labels, seed=1, resamples=300)
    b = em.build_report(replay, labels, seed=2, resamples=300)
    assert a["global"]["mrr"]["value"] == b["global"]["mrr"]["value"]
    assert a["global"]["mrr"]["ci95"] != b["global"]["mrr"]["ci95"]


def test_resample_count_is_one_thousand_by_default():
    assert bs.RESAMPLES == 1000
    assert bs.SEED == 20261204


def test_seed_is_echoed_into_the_output():
    em.validate_documents(REPLAY, LABELS)
    report = em.build_report(REPLAY, LABELS, seed=99, resamples=7)
    assert report["seed"] == 99
    assert report["resamples"] == 7


def test_resampling_unit_is_the_card_not_the_row():
    """Same totals, card resampling vs row resampling: the CI must be wider.

    Hand-derivable oracle. Two cards, A accepts 25 of 25 shown, B accepts 0 of 25
    (pooled 0.5). Resampling *cards* can only draw AA, AB or BB, so the draw
    values are 1.0, 0.5, 0.0; P(AA) = P(BB) = 1/4, both far above the 2.5% tail,
    so the percentile interval is exactly [0.0, 1.0].

    Resampling the 50 candidates as if they were independent gives a mean of 50
    Bernoulli(0.5) draws -- an interval around 0.5 a few tenths wide. That is the
    too-tight interval this ticket's data would produce if the cluster were
    ignored: candidates inside one card share a query and a candidate set.
    """
    rng_wide = bs.make_rng(11)
    wide = bs.bootstrap_pooled([25, 0], [25, 25], rng_wide, resamples=1000)["ci"]
    assert wide == {"lo": 0.0, "hi": 1.0}

    rng_narrow = bs.make_rng(11)
    narrow = bs.bootstrap_pooled(
        [1] * 25 + [0] * 25, [1] * 50, rng_narrow, resamples=1000
    )["ci"]
    assert 0.30 < narrow["lo"] < narrow["hi"] < 0.70
    assert (wide["hi"] - wide["lo"]) > (narrow["hi"] - narrow["lo"])


def test_bootstrap_pooled_matches_weighted_ratio_by_hand():
    """Resampling multiplies each card's numerator and denominator by its multiplicity.

    acc=[2,1], shown=[4,2]: the three possible draws are AA -> 4/8, BB -> 2/4 and
    AB -> 3/6, all exactly 0.5, so the whole bootstrap distribution collapses onto
    the point estimate and the interval must be [0.5, 0.5].

    acc=[3,1], shown=[4,4]: AA -> 6/8 = 0.75, BB -> 2/8 = 0.25, AB -> 4/8 = 0.5,
    each with probability >= 1/4, so the 2.5/97.5 percentiles are 0.25 and 0.75.
    """
    rng_a = bs.make_rng(0)
    out_a = bs.bootstrap_pooled([2, 1], [4, 2], rng_a, resamples=200)["ci"]
    assert out_a == {"lo": 0.5, "hi": 0.5}

    rng_b = bs.make_rng(0)
    out_b = bs.bootstrap_pooled([3, 1], [4, 4], rng_b, resamples=200)["ci"]
    assert out_b == {"lo": 0.25, "hi": 0.75}

    # and the weighted-ratio arithmetic those draws are built from
    mult = np.array([2, 1], dtype=float)
    assert float((mult * np.asarray([2, 1])).sum() / (mult * np.asarray([4, 2])).sum()) == pytest.approx(3 / 6, abs=1e-12)


def test_percentile_interval_bounds_are_ordered_and_bracket_the_point():
    """Card-level estimates must be bracketed; set-level exposure must not be assumed so.

    The macro and pooled statistics are averages of per-card values, so the card
    bootstrap is unbiased for them and the interval must contain the point
    estimate. The exposure statistics are *set-level*: resampling with
    replacement duplicates whole candidate lists, which concentrates exposure, so
    the resampling distribution is not centred on the value computed once over
    the replay. For those the report ships ``bootstrap_mean`` next to the
    interval instead of pretending the interval is centred — see the README.
    """
    em.validate_documents(REPLAY, LABELS)
    report = em.build_report(REPLAY, LABELS)
    for name in bs.MACRO_METRICS + bs.POOLED_METRICS:
        block = report["global"][name]
        ci = block["ci95"]
        assert ci["lo"] <= ci["hi"], name
        assert ci["lo"] - 1e-9 <= block["value"] <= ci["hi"] + 1e-9, (name, ci, block["value"])
        assert block["bootstrap_mean"] is not None, name
    for name in bs.EXPOSURE_METRICS:
        block = report["global"][name]
        ci = block["ci95"]
        assert ci["lo"] <= ci["hi"], name
        assert block["bootstrap_mean"] is not None, name


def test_exposure_bootstrap_mean_is_reported_because_the_set_statistic_is_biased():
    """Concrete bias, hand-derivable on a two-card / three-enterprise sample.

    Universe e1,e2,e3. card1 recommends e1, card2 recommends e2.
    Tenure: e1 new (10d), e2 not (500d), e3 new (0d).

    Point estimates over the replay (counts [1,1,0], total 2, n 3, mean 2/3):
      gini   = 4 / (2 * 9 * 2/3) = 1/3      (four ordered pairs differ, by 1 each)
      head   = ceil(0.1*3) = 1 -> 1/2
      cover  = 2 of 3 ever in a top-10 -> 2/3
      newmem = (e1 + e3) / 2 = 1/2

    Card draws are (c1,c1), (c1,c2), (c2,c1), (c2,c2), each probability 1/4:
      gini   2/3, 1/3, 1/3, 2/3   -> expectation 1/2      (biased *up*)
      head   1 , 1/2, 1/2, 1      -> expectation 3/4      (biased *up*)
      cover  1/3, 2/3, 2/3, 1/3   -> expectation 1/2      (biased *down*)
      newmem 1  , 1/2, 1/2, 0     -> expectation 1/2      (unbiased here)

    So the resampling distribution is not centred on the reported value, and a
    reader who assumes the interval is centred on it is misreading the output.
    ``bootstrap_mean`` is what makes that visible instead of hiding it. The
    assertions carry a tolerance because 4,000 draws estimate these expectations,
    they do not reproduce them exactly — the arithmetic above is the oracle.
    """
    universe = ["e1", "e2", "e3"]
    cards = [
        {"card_id": "c1", "ranked": [{"enterprise_id": "e1", "score": 0.9}]},
        {"card_id": "c2", "ranked": [{"enterprise_id": "e2", "score": 0.8}]},
    ]
    tenure_map = {"e1": 10, "e2": 500, "e3": 0}
    frame = bs.ExposureFrame(universe, cards)
    tenure = np.asarray([tenure_map[e] for e in frame.universe], dtype=int)

    point = frame.point(tenure)
    assert point["supply_coverage"] == pytest.approx(2 / 3, abs=1e-12)
    assert point["exposure_gini"] == pytest.approx(1 / 3, abs=1e-12)
    assert point["head_concentration"] == pytest.approx(1 / 2, abs=1e-12)
    assert point["new_member_exposure_share"] == pytest.approx(1 / 2, abs=1e-12)

    out = frame.bootstrap(tenure, bs.make_rng(3), resamples=4000)
    assert out["exposure_gini"]["bootstrap_mean"] == pytest.approx(1 / 2, abs=0.05)
    assert out["head_concentration"]["bootstrap_mean"] == pytest.approx(3 / 4, abs=0.05)
    assert out["supply_coverage"]["bootstrap_mean"] == pytest.approx(1 / 2, abs=0.05)
    assert out["new_member_exposure_share"]["bootstrap_mean"] == pytest.approx(1 / 2, abs=0.05)
    # direction of the bias, stated so a future change that breaks it is caught
    assert out["exposure_gini"]["bootstrap_mean"] > point["exposure_gini"]
    assert out["head_concentration"]["bootstrap_mean"] > point["head_concentration"]
    assert out["supply_coverage"]["bootstrap_mean"] < point["supply_coverage"]


def test_distribution_stats_reports_mean_and_draw_count():
    stats = bs.distribution_stats([0.2, 0.4, 0.6])
    # numpy linear interpolation on 3 points: 0.2 + 0.05*0.2 and 0.4 + 0.95*0.2
    assert stats["ci95"]["lo"] == pytest.approx(0.21, abs=1e-12)
    assert stats["ci95"]["hi"] == pytest.approx(0.59, abs=1e-12)
    assert stats["bootstrap_mean"] == pytest.approx(0.4, abs=1e-12)
    assert stats["bootstrap_draws"] == 3
    empty = bs.distribution_stats([])
    assert empty["ci95"] is None and empty["bootstrap_mean"] is None
    assert empty["bootstrap_draws"] == 0


def test_undefined_values_do_not_become_zero_draws():
    """A card whose NDCG is undefined must be dropped, not averaged in as 0."""
    assert bs.macro_point([None, None]) is None
    assert bs.macro_point([0.5, None]) == pytest.approx(0.5, abs=1e-15)
    assert bs.percentile_interval([None, None]) is None


def test_frame_and_direct_definition_agree_on_coverage_and_head():
    """Independent oracle: matrix frame vs the dictionary path in cal.metrics."""
    from cal import metrics as m

    cards = [
        {"card_id": "c1", "ranked": [{"enterprise_id": "e1", "score": 0.9},
                                    {"enterprise_id": "e2", "score": 0.8}]},
        {"card_id": "c2", "ranked": [{"enterprise_id": "e1", "score": 0.9}]},
    ]
    universe = ["e1", "e2", "e3", "e4"]
    tenure_map = {"e1": 10, "e2": 500, "e3": 0, "e4": 89}
    frame = bs.ExposureFrame(universe, cards)
    tenure = np.asarray([tenure_map[e] for e in frame.universe], dtype=int)
    got = frame.point(tenure)
    direct = m.exposure_metrics(cards, universe, tenure_map)
    for k in got:
        assert got[k] == pytest.approx(direct[k], abs=1e-12), k
