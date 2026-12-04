"""AC1 — NDCG@10 on three hand-constructed samples equals the hand calculation.

The expected values here were worked out on paper with 60-digit exact
arithmetic (a separate code path from the implementation, which adds in IEEE-754
double order). Each sample's table is reproduced in the docstring so a reviewer
can redo the arithmetic without running anything.

Notation: gain g = 2**rel - 1, discount d(rank) = log2(rank + 1),
DCG@10 = sum g/d over the first 10 ranks, IDCG@10 = same with the card's own
labels sorted best-first and truncated to 10.

Sample A -- ten candidates, labels with ties (a 3 appears twice):
    rank :  1    2    3  4    5    6    7  8    9   10
    rel  :  3    2    0  1    2    3    0  1    0    2
    g    :  7    3    0  1    3    7    0  1    0    3
    d    :  1  1.585  2  2.322  2.585  2.807  3  3.170  3.322  3.459
    g/d  : 7.000000000000000, 1.892789260714372, 0, 0.430676558073393,
           1.160558421703625, 2.493450309756155, 0, 0.315464876785729,
           0, 0.867194478953664
    DCG@10  = 14.160133905986938
    ideal labels: 3 3 2 2 2 1 1 0 0 0
    g/d     : 7.000000000000000, 4.416508275000202, 1.500000000000000,
              1.292029674220179, 1.160558421703625, 0.356207187108022,
              0.333333333333333, 0, 0, 0
    IDCG@10 = 16.058636891365361
    NDCG@10 = 14.160133905986938 / 16.058636891365361 = 0.881776828368338

Sample B -- only four candidates, so the ranked list is shorter than K:
    rel  :  2    0    2    1
    g/d  : 3.000000000000000, 0, 1.500000000000000, 0.430676558073393
    DCG@10  = 4.930676558073393
    ideal labels: 2 2 1 0
    g/d     : 3.000000000000000, 1.892789260714372, 0.500000000000000, 0
    IDCG@10 = 5.392789260714372
    NDCG@10 = 0.914309148698356

Sample C -- twelve candidates, so rank 11..12 are cut by the K=10 window:
    rel  :  0    1    0    0    2    0    1    0    0    0   (0, 3 cut)
    g/d  : 0, 0.630929753571457, 0, 0, 1.160558421703625, 0,
           0.333333333333333, 0, 0, 0
    DCG@10  = 2.124821508608416
    ideal labels (all twelve sorted, then cut to 10): 3 2 1 1 0 0 0 0 0 0
    g/d     : 7.000000000000000, 1.892789260714372, 0.500000000000000,
              0.430676558073393, 0, 0, 0, 0, 0, 0
    IDCG@10 = 9.823465818787765
    NDCG@10 = 0.216300595716902

Note the asymmetry Sample C pins down: the label at rank 12 does not add to
DCG@10 (it was not shown inside the window) but it *does* enter the ideal
ordering, because the card could have promoted it. Getting that wrong in DCG
only, or in IDCG only, is the most common NDCG bug -- hence the intermediates
are asserted, not just the ratio.
"""
import pytest

from cal import metrics as m

TOL = 1e-12

SAMPLE_A = [3, 2, 0, 1, 2, 3, 0, 1, 0, 2]
SAMPLE_B = [2, 0, 2, 1]
SAMPLE_C = [0, 1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 3]

HAND = {
    "A": {
        "rel": SAMPLE_A,
        "dcg": 14.160133905986938,
        "idcg": 16.058636891365361,
        "ndcg": 0.881776828368338,
    },
    "B": {
        "rel": SAMPLE_B,
        "dcg": 4.930676558073393,
        "idcg": 5.392789260714372,
        "ndcg": 0.914309148698356,
    },
    "C": {
        "rel": SAMPLE_C,
        "dcg": 2.124821508608416,
        "idcg": 9.823465818787765,
        "ndcg": 0.216300595716902,
    },
}


def test_ndcg_sample_a_ties_in_labels():
    parts = m.ndcg_parts(SAMPLE_A, 10)
    assert parts["dcg"] == pytest.approx(HAND["A"]["dcg"], abs=TOL)
    assert parts["idcg"] == pytest.approx(HAND["A"]["idcg"], abs=TOL)
    assert parts["ndcg"] == pytest.approx(HAND["A"]["ndcg"], abs=TOL)


def test_ndcg_sample_b_shorter_than_cutoff():
    parts = m.ndcg_parts(SAMPLE_B, 10)
    assert parts["dcg"] == pytest.approx(HAND["B"]["dcg"], abs=TOL)
    assert parts["idcg"] == pytest.approx(HAND["B"]["idcg"], abs=TOL)
    assert parts["ndcg"] == pytest.approx(HAND["B"]["ndcg"], abs=TOL)


def test_ndcg_sample_c_labels_outside_the_window_enter_the_ideal_only():
    parts = m.ndcg_parts(SAMPLE_C, 10)
    assert parts["dcg"] == pytest.approx(HAND["C"]["dcg"], abs=TOL)
    assert parts["idcg"] == pytest.approx(HAND["C"]["idcg"], abs=TOL)
    assert parts["ndcg"] == pytest.approx(HAND["C"]["ndcg"], abs=TOL)


def test_ndcg_ratio_is_implied_by_the_premil_table():
    """The docstring ratio must equal the asserted number (guards a typo in the table)."""
    for name in ("A", "B", "C"):
        h = HAND[name]
        assert h["ndcg"] == pytest.approx(h["dcg"] / h["idcg"], abs=1e-15)


def test_ndcg_undefined_when_every_label_has_zero_gain():
    """IDCG is 0 only when all labels are rel 0 -> None, never 0.0."""
    assert m.ndcg_at_k([0, 0, 0, 0], 10) is None
    assert m.ndcg_parts([0, 0, 0], 10)["idcg"] == 0.0
    # the contrast that makes the boundary explicit: one rel=1 label has
    # gain 1, so the card is scorable even though nothing is *relevant*
    assert m.ndcg_at_k([0, 1, 0, 1], 10) is not None


def test_gain_and_discount_are_the_documented_values():
    assert m.gain(0) == 0.0
    assert m.gain(1) == 1.0
    assert m.gain(2) == 3.0
    assert m.gain(3) == 7.0
    assert m.discount(1) == pytest.approx(1.0, abs=TOL)
    assert m.discount(2) == pytest.approx(1.584962500721156, abs=TOL)


def test_ndcg_is_one_for_the_ideal_ordering():
    """Sanity bound a wrong discount cancels in the ratio but not here."""
    assert m.ndcg_at_k([3, 2, 1, 0], 10) == pytest.approx(1.0, abs=TOL)
