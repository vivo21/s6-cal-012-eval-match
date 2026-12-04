"""End-to-end check of the whole pipeline against the 3-card hand sample.

Every expected number below is derived in a comment from ``fixtures/hand_sample.py``
by hand — no expected value in this file is produced by running the code.

Exposure vector over the 6-enterprise universe, counting one recommendation per
enterprise per card (sorted by id):

    ent-0001: card1, card3          -> 2
    ent-0002: card1, card2          -> 2
    ent-0003: card1                 -> 1
    ent-0004: card1, card2, card3   -> 3
    ent-0005: card2                 -> 1
    ent-0006: card3                 -> 1
    total = 10, mean = 10/6

Precision@5 (each card's list is shorter than 5, so each denominator is its own
length; ranked order follows the descending scores in the fixture):
    card1 rel [3, 0, 2, 1] -> hits 2 of 4 -> 2/4
    card2 rel [2, 3, 0]    -> hits 2 of 3 -> 2/3
    card3 rel [1, 0, 1]    -> hits 0 of 3 -> 0/3
    macro = (2/4 + 2/3 + 0/3) / 3 = 0.388888888888889

MRR:
    card1 first rel>=2 at rank 1 -> 1
    card2 first rel>=2 at rank 1 -> 1
    card3 none                    -> 0
    macro = 2/3

Adoption rate (display threshold 0.5, pooled over shown candidates):
    shown: card1 0.90/0.70/0.55 -> 3 (0.40 is below the threshold)
           card2 0.80/0.60/0.52 -> 3
           card3 0.75/0.65/0.51 -> 3
           total shown = 9
    accepted (rel>=2 among shown): card1 -> ent-0001(3), ent-0003(2) = 2
                                   card2 -> ent-0002(2), ent-0004(3) = 2
                                   card3 -> none = 0
           total = 4
    rate = 4/9 = 0.444444444444444

NDCG@10 (gain 2**rel-1, discount log2(rank+1)), worked with exact arithmetic:
    card1 rel [3,0,2,1]: DCG = 7 + 0 + 3/2 + 1/log2(5) = 8.930676558073393
                         ideal [3,2,1,0]: IDCG = 7 + 3/log2(3) + 1/log2(4) = 9.392789260714372
                         NDCG = 0.950801333894099
    card2 rel [2,3,0]:   DCG = 3 + 3/log2(4) + 0 = 7.416508275000202
                         ideal [3,2,0]:    IDCG = 7 + 3/log2(3) + 1/log2(4) = 8.892789260714372
                         NDCG = 0.833991232398149
    card3 rel [1,0,1]:   DCG = 1 + 0 + 1/log2(4) = 1.500000000000000
                         ideal [1,1,0]:    IDCG = 1 + 1/log2(3) = 1.630929753571457
                         NDCG = 0.919720789148188
    mean = 0.901504451813478

Supply coverage: all six enterprises appear in some top-10 -> 6/6 = 1.0
Head concentration: n=6 -> head = ceil(0.6) = 1 enterprise, the busiest is
    ent-0004 with 3 of 10 recommendations -> 0.3
New-member share (tenure measured to snapshot 2026-11-30):
    ent-0004 joined 2026-10-20 -> 41 days  <= 90 -> counts
    ent-0005 joined 2026-06-01 -> 182 days  > 90 -> does not count
    all others joined in 2025 -> > 90
    fresh recommendations = ent-0004's 3 -> 3/10 = 0.3
Gini over [2,2,1,3,1,1] (mean 10/6):
    sum_i sum_j |xi-xj| over the 36 ordered pairs = 28
    G = 28 / (2 * 36 * (10/6)) = 28/120 = 0.233333333333333
"""
import pytest

from cal import eval_match as em
from cal import metrics as m
from fixtures.hand_sample import LABELS, REPLAY


@pytest.fixture(scope="module")
def report():
    em.validate_documents(REPLAY, LABELS)
    return em.build_report(REPLAY, LABELS, resamples=50)


def test_row_counts_and_universe(report):
    assert report["counts"]["cards"] == 3
    assert report["counts"]["candidate_enterprises"] == 6
    assert report["counts"]["shown_candidates"] == 9
    assert report["counts"]["accepted_candidates"] == 4
    assert report["counts"]["truncated_at_5"] == 3
    assert report["counts"]["truncated_at_10"] == 3


def test_per_card_rows(report):
    rows = {r["card_id"]: r for r in report["cards"]}

    # card1: rel [3, 0, 2, 1]
    assert rows["hand-card-1"]["precision_at_5"] == pytest.approx(2 / 4, abs=1e-12)
    assert rows["hand-card-1"]["mrr"] == pytest.approx(1.0, abs=1e-12)
    assert rows["hand-card-1"]["ndcg_at_10"] == pytest.approx(0.950801333894099, abs=1e-12)

    # card2: rel [2, 3, 0]
    assert rows["hand-card-2"]["precision_at_5"] == pytest.approx(2 / 3, abs=1e-12)
    assert rows["hand-card-2"]["mrr"] == pytest.approx(1.0, abs=1e-12)
    assert rows["hand-card-2"]["ndcg_at_10"] == pytest.approx(0.833991232398149, abs=1e-12)

    # card3: rel [1, 0, 1] -- no relevant label, but gain(1)=1 keeps NDCG defined
    assert rows["hand-card-3"]["precision_at_5"] == 0.0
    assert rows["hand-card-3"]["mrr"] == 0.0
    assert rows["hand-card-3"]["ndcg_at_10"] == pytest.approx(0.919720789148188, abs=1e-12)


def test_global_quality_metrics(report):
    g = report["global"]
    assert g["precision_at_5"]["value"] == pytest.approx((2 / 4 + 2 / 3 + 0) / 3, abs=1e-12)
    assert g["precision_at_10"]["value"] == g["precision_at_5"]["value"]
    assert g["mrr"]["value"] == pytest.approx(2 / 3, abs=1e-12)
    assert g["review_adoption_rate"]["value"] == pytest.approx(4 / 9, abs=1e-12)
    ndcg_mean = (0.950801333894099 + 0.833991232398149 + 0.919720789148188) / 3
    assert g["ndcg_at_10"]["value"] == pytest.approx(ndcg_mean, abs=1e-12)


def test_global_exposure_metrics(report):
    g = report["global"]
    assert g["supply_coverage"]["value"] == pytest.approx(1.0, abs=1e-12)
    assert g["head_concentration"]["value"] == pytest.approx(0.3, abs=1e-12)
    assert g["new_member_exposure_share"]["value"] == pytest.approx(0.3, abs=1e-12)
    assert g["exposure_gini"]["value"] == pytest.approx(28 / 120, abs=1e-12)


def test_confidence_intervals_present_for_every_metric(report):
    """The ticket says *all* metrics get a bootstrap interval."""
    for name in ("precision_at_5", "precision_at_10", "ndcg_at_10", "mrr",
                 "review_adoption_rate", "supply_coverage", "exposure_gini",
                 "head_concentration", "new_member_exposure_share"):
        assert report["global"][name]["ci95"] is not None, name
        assert report["global"][name]["ci95"]["lo"] <= report["global"][name]["ci95"]["hi"]


def test_subgroups_below_threshold_report_only_the_count(report):
    """Both hand-sample types have <30 cards, so both are size-only.

    The dedicated 29-vs-30 boundary test is ``tests/test_small_subgroup_reports_count_only.py``;
    this one only confirms the shipped sample is not secretly emitting numbers
    for groups the ticket says must stay silent.
    """
    subs = report["subgroups"]
    assert set(subs) == {"supply", "demand"}
    for req_type, n in (("supply", 2), ("demand", 1)):
        assert subs[req_type]["n"] == n
        assert subs[req_type]["metrics"] is None
        assert set(subs[req_type].keys()) == {"n", "metrics", "note"}


def test_run_record_row_is_pending_review(report):
    row = em.to_run_row(report, run_id="run-test")
    assert row["state"] == "pending_review"
    assert row["payload_sha256"] == em.sha256_text(em.canonical_json(report))
    store = em.LocalRunRecord()
    assert store.write_pending_review(row) == "run-test"
    with pytest.raises(ValueError):
        store.write_pending_review({"state": "approved", "run_id": "x"})
