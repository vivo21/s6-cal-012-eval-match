"""Three hand-checkable sample documents (the ticket's "三个手工构造的小样本").

Deliberately tiny: 3 cards, 6 enterprises, every relevance label written by
hand. A reviewer can verify supply coverage, Gini, head concentration, new-
member share, Precision@5/@10, MRR and the adoption rate against these three
cards with paper and a calculator, which is not possible with the generated
94-card sample. The hand values and the derivations live in
``tests/test_hand_sample_end_to_end.py``.

Snapshot date 2026-11-30. Tenure = days between ``joined_on`` and the snapshot.
``ent-0004`` joined 2026-10-20 -> 41 days, inside the 90-day window; ``ent-0005``
joined 2026-06-01 -> 182 days, outside it. That pair is the whole point of the
new-member metric being checkable by hand.
"""
from __future__ import annotations

REPLAY = {
    "policy_version": "replay-hand-v1",
    "generated_at": "2026-11-30T00:00:00+08:00",
    "snapshot_date": "2026-11-30",
    "display_threshold": 0.5,
    "note": "fully fictional; six synthetic enterprises",
    "enterprises": [
        {"enterprise_id": "ent-0001", "joined_on": "2025-01-05"},
        {"enterprise_id": "ent-0002", "joined_on": "2025-06-15"},
        {"enterprise_id": "ent-0003", "joined_on": "2025-09-01"},
        {"enterprise_id": "ent-0004", "joined_on": "2026-10-20"},
        {"enterprise_id": "ent-0005", "joined_on": "2026-06-01"},
        {"enterprise_id": "ent-0006", "joined_on": "2025-03-03"},
    ],
    "cards": [
        {
            "card_id": "hand-card-1",
            "requirement_type": "supply",
            "ranked": [
                {"enterprise_id": "ent-0001", "score": 0.90},
                {"enterprise_id": "ent-0002", "score": 0.70},
                {"enterprise_id": "ent-0003", "score": 0.55},
                {"enterprise_id": "ent-0004", "score": 0.40},
            ],
        },
        {
            "card_id": "hand-card-2",
            "requirement_type": "supply",
            "ranked": [
                {"enterprise_id": "ent-0002", "score": 0.80},
                {"enterprise_id": "ent-0004", "score": 0.60},
                {"enterprise_id": "ent-0005", "score": 0.52},
            ],
        },
        {
            "card_id": "hand-card-3",
            "requirement_type": "demand",
            "ranked": [
                {"enterprise_id": "ent-0006", "score": 0.75},
                {"enterprise_id": "ent-0001", "score": 0.65},
                {"enterprise_id": "ent-0004", "score": 0.51},
            ],
        },
    ],
}

LABELS = {
    "labels": {
        "hand-card-1": {"ent-0001": 3, "ent-0002": 0, "ent-0003": 2, "ent-0004": 1},
        "hand-card-2": {"ent-0002": 2, "ent-0004": 3, "ent-0005": 0},
        # no label reaches the relevant threshold (>=2): Precision and MRR
        # contribute zero for this card, while NDCG stays defined because
        # gain(1) = 1 makes IDCG non-zero
        "hand-card-3": {"ent-0006": 1, "ent-0001": 0, "ent-0004": 1},
    }
}
