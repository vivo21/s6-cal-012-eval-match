"""Builds the fictional sample documents deterministically.

Nothing here touches the network or any client system: the "replay" is a small
synthetic matching log, every enterprise id is of the form ``ent-0007`` and every
requirement card id is ``card-0042``. The generator is checked in so a reviewer
can regenerate the samples with one command instead of trusting a committed
binary blob.

    python fixtures/generate_fixtures.py --out-dir fixtures
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

import numpy as np

SNAPSHOT_DATE = "2026-11-30"
DOCUMENT_STAMP = "2026-11-30T00:00:00+08:00"
DISPLAY_THRESHOLD = 0.45
REQUIREMENT_TYPES = ("supply", "demand", "partnership")
UNIVERSE_SIZE = 60

# card counts per requirement type: supply and partnership clear the 30-card
# reporting threshold, *demand* deliberately sits below it. The acceptance
# criterion names demand ("Demand type segments with fewer than 30 samples only
# output the sample count"), so the shipped output sample has to demonstrate that
# sentence and not merely some other group of the same size.
CARDS_PER_TYPE = {"supply": 34, "demand": 29, "partnership": 31}


def _rng(seed: int = 20261204) -> np.random.Generator:
    return np.random.default_rng(np.random.PCG64(seed))


def enterprises(rng: np.random.Generator) -> List[Dict[str, str]]:
    out = []
    for i in range(UNIVERSE_SIZE):
        # a spread of tenures: some inside the 90-day window, some far outside
        tenure = int(rng.integers(0, 400))
        year = 2026
        month = 1 + (tenure // 13) % 11
        day = 1 + tenure % 27
        out.append({
            "enterprise_id": "ent-%04d" % i,
            "joined_on": "%04d-%02d-%02d" % (year, month, day),
        })
    return out


def cards(rng: np.random.Generator) -> List[Dict]:
    """One candidate list per card, scores descending so rank order is explicit."""
    out: List[Dict] = []
    n = 0
    for req_type in REQUIREMENT_TYPES:
        for _ in range(CARDS_PER_TYPE[req_type]):
            size = int(rng.integers(6, 14))
            pool = rng.choice(UNIVERSE_SIZE, size=size, replace=False)
            scores = sorted((float(x) for x in rng.uniform(0.2, 0.95, size=size)), reverse=True)
            out.append({
                "card_id": "card-%04d" % n,
                "requirement_type": req_type,
                "ranked": [
                    {"enterprise_id": "ent-%04d" % int(eid), "score": round(float(s), 4)}
                    for eid, s in zip(pool, scores)
                ],
            })
            n += 1
    return out


# every 19th card gets an all-zero label set. Fixed stride rather than a random
# draw so the shipped output sample always contains the "NDCG undefined" case
# the policy exists for -- a random 5% could produce zero such cards and the
# sample would silently stop demonstrating the rule.
ALL_ZERO_STRIDE = 19


def labels(rng: np.random.Generator, card_list: List[Dict]) -> Dict:
    """Graded relevance 0..3, with a deterministic all-irrelevant subset."""
    mapping: Dict[str, Dict[str, int]] = {}
    for i, card in enumerate(card_list):
        if i % ALL_ZERO_STRIDE == 0:
            mapping[card["card_id"]] = {e["enterprise_id"]: 0 for e in card["ranked"]}
        else:
            mapping[card["card_id"]] = {
                e["enterprise_id"]: int(rng.integers(0, 4)) for e in card["ranked"]
            }
    return {"labels": mapping}


def build(seed: int = 20261204):
    rng = _rng(seed)
    ents = enterprises(rng)
    card_list = cards(rng)
    lab = labels(rng, card_list)
    replay = {
        "policy_version": "replay-fictional-v1",
        "generated_at": DOCUMENT_STAMP,
        "snapshot_date": SNAPSHOT_DATE,
        "display_threshold": DISPLAY_THRESHOLD,
        "note": "fully fictional data; enterprise ids and dates are synthetic",
        "enterprises": ents,
        "cards": card_list,
    }
    return replay, lab


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="fixtures")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    replay, lab = build(args.seed)
    for name, doc in (("replay.json", replay), ("labels.json", lab)):
        path = os.path.join(args.out_dir, name)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(doc, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        print("wrote %s" % path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
