"""AC3 — a requirement type with fewer than 30 samples reports its size only.

The boundary is on the *card* count, not the candidate count: a subgroup of 29
requirement cards emits ``{"n": 29, "metrics": null, "note": ...}`` and nothing
else, while 30 cards emit the full metric block. Asserting the exact key set is
what makes the difference observable — a report that quietly keeps the interval
fields but nulls the values would still tempt a reader into quoting a range built
on 29 cards.
"""
import pytest

from cal import metrics as m
from cal.eval_match import Group, build_report, card_rows


def make_docs(n_by_type):
    """Two requirement types with a chosen card count each; small and synthetic."""
    ents = [
        {"enterprise_id": "ent-%03d" % i, "joined_on": "2026-01-02"}
        for i in range(12)
    ]
    cards = []
    labels = {}
    n = 0
    for req_type, count in n_by_type.items():
        for _ in range(count):
            ranked = [
                {"enterprise_id": "ent-%03d" % ((n + j) % 12), "score": round(0.9 - 0.05 * j, 3)}
                for j in range(6)
            ]
            cards.append({"card_id": "c-%04d" % n, "requirement_type": req_type, "ranked": ranked})
            labels["c-%04d" % n] = {e["enterprise_id"]: (j % 4) for j, e in enumerate(ranked)}
            n += 1
    replay = {
        "policy_version": "t",
        "generated_at": "2026-11-30T00:00:00+08:00",
        "snapshot_date": "2026-11-30",
        "display_threshold": 0.5,
        "enterprises": ents,
        "cards": cards,
    }
    return replay, {"labels": labels}


def build(n_by_type):
    replay, labels = make_docs(n_by_type)
    return build_report(replay, labels, resamples=20)


def test_threshold_constant_is_thirty():
    assert m.MIN_SUBGROUP_CARDS == 30


def test_29_card_group_emits_size_only():
    report = build({"small": 29, "large": 30})
    small = report["subgroups"]["small"]
    assert small["n"] == 29
    assert small["metrics"] is None
    assert set(small.keys()) == {"n", "metrics", "note"}
    assert small["note"] == "sample size below the reporting threshold"


def test_30_card_group_emits_full_metrics():
    report = build({"small": 29, "large": 30})
    large = report["subgroups"]["large"]
    assert large["n"] == 30
    assert large["metrics"] is not None
    for name in ("precision_at_5", "precision_at_10", "ndcg_at_10", "mrr",
                 "review_adoption_rate", "supply_coverage", "exposure_gini",
                 "head_concentration", "new_member_exposure_share"):
        assert name in large["metrics"], name
        assert large["metrics"][name]["value"] is not None


def test_no_partial_numbers_leak_into_a_small_group():
    """A small group must not carry interval keys either."""
    report = build({"small": 1, "large": 31})
    small = report["subgroups"]["small"]
    blob = repr(small)
    for forbidden in ("ci95", "precision", "ndcg", "gini"):
        assert forbidden not in blob, forbidden


def test_boundary_is_card_count_not_candidate_count():
    """29 cards with 290 candidates is still a small group."""
    replay, labels = make_docs({"small": 29})
    for card in replay["cards"]:
        card["ranked"] = card["ranked"] * 10  # 60 candidates per card
        labels["labels"][card["card_id"]] = {
            e["enterprise_id"]: (i % 4) for i, e in enumerate(card["ranked"])
        }
    report = build_report(replay, labels, resamples=20)
    assert report["subgroups"]["small"]["n"] == 29
    assert report["subgroups"]["small"]["metrics"] is None


def test_group_exposes_n_rows_for_auditing():
    replay, labels = make_docs({"t": 31})
    rows = card_rows(replay, labels)
    tenure = {e["enterprise_id"]: 300 for e in replay["enterprises"]}
    g = Group(replay, rows, tenure)
    assert len(g.rows) == 31
    assert g.metrics(include_ci=False)["exposure_gini"]["ci95"] is None
