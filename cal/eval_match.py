"""cal eval-match — replay results + relevance labels in, metric report out.

    python -m cal.eval_match --replay fixtures/replay.json \
                             --labels fixtures/labels.json \
                             --out sample_output/metrics.json

Two runs over the same inputs with the same seed write byte-identical files
(``tests/test_determinism.py`` asserts the sha256). That is only possible
because ``generated_at`` is echoed from the replay document instead of read off
the wall clock — see :func:`build_report`.
"""
from __future__ import annotations

import argparse
import datetime as dt

import numpy as np
import hashlib
import json
import sys
from typing import Dict, List, Optional, Sequence

from . import bootstrap as bs
from . import metrics as m

POLICY_VERSION = "cal-eval-match-v1"
REPORT_DECIMALS = 12


# --------------------------------------------------------------------------
# loading & validation
# --------------------------------------------------------------------------

def load_documents(replay_path: str, labels_path: str) -> Dict:
    with open(replay_path, "r", encoding="utf-8") as f:
        replay = json.load(f)
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    validate_documents(replay, labels)
    return {"replay": replay, "labels": labels}


def validate_documents(replay: Dict, labels: Dict) -> None:
    """Fail loudly on structural problems instead of returning a shrug.

    A metric computed over a document that silently lost its labels is worse
    than no metric at all: it looks like evidence.
    """
    if "cards" not in replay or not isinstance(replay["cards"], list):
        raise ValueError("replay document needs a 'cards' list")
    if "display_threshold" not in replay:
        raise ValueError("replay document needs 'display_threshold'")
    if "snapshot_date" not in replay:
        raise ValueError("replay document needs 'snapshot_date'")
    if "enterprises" not in replay:
        raise ValueError("replay document needs 'enterprises' (the candidate universe)")
    for key in ("requirement_type", "ranked"):
        for i, card in enumerate(replay["cards"]):
            if key not in card:
                raise ValueError("replay card %d is missing '%s'" % (i, key))
    if "labels" not in labels:
        raise ValueError("labels document needs a 'labels' mapping")

    card_ids = {c["card_id"] for c in replay["cards"]}
    if len(card_ids) != len(replay["cards"]):
        raise ValueError("replay has duplicate card_id values")
    missing = sorted(card_ids - set(labels["labels"].keys()))
    if missing:
        raise ValueError("cards without relevance labels: %s" % ", ".join(missing))

    universe = {e["enterprise_id"] for e in replay["enterprises"]}
    for card in replay["cards"]:
        for entry in card["ranked"]:
            if "enterprise_id" not in entry or "score" not in entry:
                raise ValueError("card %s has a ranked entry without enterprise_id/score" % card["card_id"])
            if entry["enterprise_id"] not in universe:
                raise ValueError(
                    "card %s recommends %s which is not in the candidate universe"
                    % (card["card_id"], entry["enterprise_id"])
                )


def tenure_days(join_date: str, snapshot_date: str) -> int:
    """Whole days between joining and the replay snapshot (negative = joined later)."""
    d0 = dt.date.fromisoformat(join_date)
    d1 = dt.date.fromisoformat(snapshot_date)
    return (d1 - d0).days


# --------------------------------------------------------------------------
# per-card rows
# --------------------------------------------------------------------------

def card_rows(replay: Dict, labels: Dict) -> List[Dict]:
    label_map = labels["labels"]
    rows: List[Dict] = []
    for card in replay["cards"]:
        cid = card["card_id"]
        rel_by_id = label_map[cid]
        ranked_rel: List[int] = [int(rel_by_id.get(e["enterprise_id"], 0)) for e in card["ranked"]]
        parts = m.ndcg_parts(ranked_rel, m.K_LONG)
        shown = [(e["score"], int(rel_by_id.get(e["enterprise_id"], 0))) for e in card["ranked"]]
        above = [(s, r) for s, r in shown if s >= replay["display_threshold"]]
        rows.append({
            "card_id": cid,
            "requirement_type": card["requirement_type"],
            "ranked_length": len(ranked_rel),
            "truncated_at_5": len(ranked_rel) < m.K_SHORT,
            "truncated_at_10": len(ranked_rel) < m.K_LONG,
            "precision_at_5": m.precision_at_k(ranked_rel, m.K_SHORT),
            "precision_at_10": m.precision_at_k(ranked_rel, m.K_LONG),
            "ndcg_at_10": parts["ndcg"],
            "dcg_at_10": parts["dcg"],
            "idcg_at_10": parts["idcg"],
            "mrr": m.reciprocal_rank(ranked_rel),
            "shown_candidates": len(above),
            "accepted_candidates": sum(1 for _, r in above if r >= m.RELEVANT_AT),
            "relevant_labels": sum(1 for r in ranked_rel if r >= m.RELEVANT_AT),
        })
    return rows


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def _with_ci(point: Optional[float], ci: Optional[Dict[str, float]],
             bootstrap_mean: Optional[float] = None) -> Dict:
    """One metric block: point estimate, interval, and the resampling mean.

    The mean is reported because for the exposure metrics the cluster bootstrap
    is biased upwards (a card drawn twice duplicates its whole candidate list,
    which concentrates exposure), so the interval need not contain ``value``.
    Hiding that behind an interval alone would be a dishonest read of the own
    output; see the README section on it.
    """
    return {"value": point, "ci95": ci, "bootstrap_mean": bootstrap_mean}


class Group:
    """A set of requirement cards: their metric rows plus their exposure frame.

    Exposure is a set-level statistic, so it has to be recomputed from the raw
    cards of whatever set is being reported (all cards, or one requirement
    type). Keeping the frame per group is what lets a subgroup report exposure
    CIs without re-reading the replay document.
    """

    def __init__(self, replay: Dict, rows: Sequence[Dict], tenure_days_by_id: Dict[str, int]) -> None:
        by_id = {c["card_id"]: c for c in replay["cards"]}
        self.cards = [by_id[r["card_id"]] for r in rows]
        self.rows = list(rows)
        universe = [e["enterprise_id"] for e in replay["enterprises"]]
        self.frame = bs.ExposureFrame(universe, self.cards)
        self.tenure = np.asarray(
            [tenure_days_by_id.get(e, -1) for e in self.frame.universe], dtype=int
        )

    def metrics(self, include_ci: bool, seed: int = bs.SEED, resamples: int = bs.RESAMPLES) -> Dict[str, Dict]:
        """Point estimates, optionally with bootstrap intervals.

        ``seed`` and ``resamples`` are threaded through rather than left at the
        module defaults: the report echoes them, so an interval that ignored them
        would make the output self-describing but wrong.
        """
        block: Dict[str, Dict] = {}
        for name in bs.MACRO_METRICS:
            point = bs.macro_point([r[name] for r in self.rows])
            ci, mean = None, None
            if include_ci:
                draw = bs.bootstrap_macro([r[name] for r in self.rows], _rng(seed), resamples)
                ci, mean = draw["ci"], draw["bootstrap_mean"]
            block[name] = _with_ci(point, ci, mean)

        point = bs.pooled_point(
            sum(r["accepted_candidates"] for r in self.rows),
            sum(r["shown_candidates"] for r in self.rows),
        )
        ci, mean = None, None
        if include_ci:
            draw = bs.bootstrap_pooled(
                [r["accepted_candidates"] for r in self.rows],
                [r["shown_candidates"] for r in self.rows],
                _rng(seed),
                resamples,
            )
            ci, mean = draw["ci"], draw["bootstrap_mean"]
        block["review_adoption_rate"] = _with_ci(point, ci, mean)

        exposure = self.frame.point(self.tenure)
        if include_ci:
            ci_by_name = self.frame.bootstrap(self.tenure, _rng(seed), resamples)
            for name in bs.EXPOSURE_METRICS:
                block[name] = _with_ci(exposure[name], ci_by_name[name]["ci95"],
                                       ci_by_name[name]["bootstrap_mean"])
        else:
            for name in bs.EXPOSURE_METRICS:
                block[name] = _with_ci(exposure[name], None, None)
        return block


def _rng(seed: int) -> "object":
    """Fresh generator per metric: each metric gets the same, independent stream.

    Created per call so one metric's resample count cannot shift the stream the
    next metric draws from — the intervals stay stable when a metric is added.
    """
    return bs.make_rng(seed)


def subgroup_blocks(groups_by_type: Dict[str, Group], seed: int = bs.SEED,
                    resamples: int = bs.RESAMPLES) -> Dict[str, Dict]:
    """Per requirement type: full metrics at >=30 cards, size only below that.

    The "size only" branch is the acceptance criterion, so it deliberately
    carries no interval fields and no metric fields — a partial number under a
    29-card group is exactly what the ticket forbids.
    """
    out: Dict[str, Dict] = {}
    for req_type in sorted(groups_by_type):
        group = groups_by_type[req_type]
        n = len(group.rows)
        if n < m.MIN_SUBGROUP_CARDS:
            out[req_type] = {
                "n": n,
                "metrics": None,
                "note": "sample size below the reporting threshold",
            }
        else:
            out[req_type] = {
                "n": n,
                "metrics": group.metrics(include_ci=True, seed=seed, resamples=resamples),
            }
    return out


def build_report(replay: Dict, labels: Dict, seed: int = bs.SEED, resamples: int = bs.RESAMPLES) -> Dict:
    rows = card_rows(replay, labels)
    universe = [e["enterprise_id"] for e in replay["enterprises"]]
    snapshot = replay["snapshot_date"]
    # only enterprises that actually carry a join date get a tenure; a missing
    # join date is a data-quality finding, not a crash and not a tenure of 0
    # (0 days would silently count the enterprise as a brand-new member)
    tenure = {
        e["enterprise_id"]: tenure_days(e["joined_on"], snapshot)
        for e in replay["enterprises"]
        if e.get("joined_on")
    }

    inconsistent = sorted(eid for eid, t in tenure.items() if t < 0)
    no_join = sorted(e["enterprise_id"] for e in replay["enterprises"] if not e.get("joined_on"))

    global_group = Group(replay, rows, tenure)
    by_type: Dict[str, List[Dict]] = {}
    for row in rows:
        by_type.setdefault(row["requirement_type"], []).append(row)
    groups_by_type = {t: Group(replay, rs, tenure) for t, rs in by_type.items()}

    return {
        "policy_version": POLICY_VERSION,
        # echoed from the input document, never from the wall clock, so two runs
        # over the same inputs are byte-identical and the sha256 is meaningful
        "generated_at": replay.get("generated_at", "unspecified"),
        "seed": seed,
        "resamples": resamples,
        "thresholds": {
            "relevant_at": m.RELEVANT_AT,
            "display_threshold": replay["display_threshold"],
            "new_member_days": m.NEW_MEMBER_DAYS,
            "head_share": m.HEAD_SHARE,
            "min_subgroup_cards": m.MIN_SUBGROUP_CARDS,
        },
        "counts": {
            "cards": len(rows),
            "candidate_enterprises": len(universe),
            "truncated_at_5": sum(1 for r in rows if r["truncated_at_5"]),
            "truncated_at_10": sum(1 for r in rows if r["truncated_at_10"]),
            "cards_with_no_relevant_label": sum(1 for r in rows if r["relevant_labels"] == 0),
            "shown_candidates": sum(r["shown_candidates"] for r in rows),
            "accepted_candidates": sum(r["accepted_candidates"] for r in rows),
        },
        "global": global_group.metrics(include_ci=True, seed=seed, resamples=resamples),
        "subgroups": subgroup_blocks(groups_by_type, seed=seed, resamples=resamples),
        "data_quality": {
            "enterprises_without_join_date": no_join,
            "join_date_after_snapshot": inconsistent,
        },
        "cards": rows,
    }


def canonical_json(report: Dict) -> str:
    """Key-sorted, indent-stable serialisation — the bytes the sha256 is taken over."""
    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# calibration run record port
# --------------------------------------------------------------------------

class RunRecordPort:
    """One-function port to the calibration run record.

    The real table belongs to another ticket, so this module depends on a port,
    not on a schema. The integration point is documented in the README; the
    local fake below keeps the tests hermetic.
    """

    def write_pending_review(self, run_row: Dict) -> str:  # pragma: no cover - interface
        raise NotImplementedError


class LocalRunRecord(RunRecordPort):
    """In-memory fake: keeps rows so tests can assert what would have been written."""

    def __init__(self) -> None:
        self.rows: List[Dict] = []

    def write_pending_review(self, run_row: Dict) -> str:
        if run_row.get("state") != "pending_review":
            raise ValueError("this ticket may only write pending_review rows")
        self.rows.append(run_row)
        return run_row["run_id"]


def to_run_row(report: Dict, run_id: str) -> Dict:
    return {
        "run_id": run_id,
        "state": "pending_review",
        "policy_version": report["policy_version"],
        "seed": report["seed"],
        "resamples": report["resamples"],
        "payload_sha256": sha256_text(canonical_json(report)),
        "metrics": report["global"],
        "subgroups": report["subgroups"],
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def run(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="cal.eval_match", description=__doc__.splitlines()[0])
    ap.add_argument("--replay", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", help="write the JSON report here; stdout always prints it too")
    ap.add_argument("--seed", type=int, default=bs.SEED)
    ap.add_argument("--resamples", type=int, default=bs.RESAMPLES)
    ap.add_argument("--record", action="store_true", help="also write a pending_review row to the run-record port")
    args = ap.parse_args(argv)

    docs = load_documents(args.replay, args.labels)
    report = build_report(docs["replay"], docs["labels"], seed=args.seed, resamples=args.resamples)
    text = canonical_json(report)

    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    if args.record:
        store = LocalRunRecord()
        store.write_pending_review(to_run_row(report, run_id="run-" + sha256_text(text)[:12]))
        print("run record rows: %d" % len(store.rows), file=sys.stderr)

    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
