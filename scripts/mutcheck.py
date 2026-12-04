"""Defect injection: proves the tests can actually catch the bugs they claim to.

Each mutant is a single targeted edit to a real line of ``cal/``. A mutant that
survives (tests still pass) means the corresponding acceptance criterion is not
really covered. Run:

    python scripts/mutcheck.py

Writes the raw per-mutant result to ``audit/mutcheck.json``.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (name, file, exact original line, mutated line, which AC it should be caught by)
MUTANTS = [
    (
        "ndcg_zero_instead_of_null",
        "cal/metrics.py",
        "    ideal = idcg_at_k(ranked_rel, k)\n    if ideal == 0.0:\n        return None\n    return dcg_at_k(ranked_rel, k) / ideal",
        "    ideal = idcg_at_k(ranked_rel, k)\n    if ideal == 0.0:\n        return 0.0\n    return dcg_at_k(ranked_rel, k) / ideal",
        "AC1 / policy: an unscorable card must not become a perfect zero",
    ),
    (
        "gain_linear_instead_of_exponential",
        "cal/metrics.py",
        "    return float(2 ** _check_rel(rel) - 1)",
        "    return float(_check_rel(rel))",
        "AC1: the hand-computed DCG tables stop matching",
    ),
    (
        "discount_off_by_one",
        "cal/metrics.py",
        "    return math.log2(rank + 1)",
        "    return math.log2(rank + 2)",
        "AC1: rank 1 would be discounted, breaking every hand table",
    ),
    (
        "idcg_from_all_candidates_not_the_card",
        "cal/metrics.py",
        "    ideal = sorted((_check_rel(r) for r in all_rel), reverse=True)[:k]",
        "    ideal = sorted((_check_rel(r) for r in all_rel), reverse=False)[:k]",
        "AC1: ideal ordering stops being ideal",
    ),
    (
        # measured, not assumed: removing the guard from the *double sum* changes
        # nothing, because on an exactly uniform vector every |xi-xj| term is
        # already 0. This is an equivalent mutant, recorded so the next reader
        # does not mistake it for a coverage hole -- the real hazard is the
        # closed form below.
        "gini_definition_guard_removed",
        "cal/metrics.py",
        "    first = counts[0]\n    if all(c == first for c in counts):\n        return 0.0",
        "    first = counts[0]\n    if False:\n        return 0.0",
        "EQUIVALENT mutant, expected to survive: the double sum is already exactly 0 on a uniform vector",
    ),
    (
        "gini_all_zero_returns_zero",
        "cal/metrics.py",
        "    if total == 0.0:\n        return None\n    first = counts[0]",
        "    if total == 0.0:\n        return 0.0\n    first = counts[0]",
        "AC2 companion: no exposure must not read as perfect equality",
    ),
    (
        "gini_denominator_missing_mean",
        "cal/metrics.py",
        "    return num / (2.0 * n * n * mean)",
        "    return num / (2.0 * n * n)",
        "AC2 companion: scale invariance and every hand vector break",
    ),
    (
        "gini_sorted_no_uniform_guard",
        "cal/bootstrap.py",
        "    if np.all(counts == counts[0]):\n        return 0.0",
        "    if False:\n        return 0.0",
        "AC2 on the path the report uses: returns +/-2.2e-16 (a negative Gini) on uniform non-integer counts",
    ),
    (
        "gini_sorted_wrong_weight",
        "cal/bootstrap.py",
        "    weighted = float(np.dot(np.arange(1, n + 1, dtype=float), order))",
        "    weighted = float(np.dot(np.arange(0, n, dtype=float), order))",
        "cross-check: closed form and definition stop agreeing",
    ),
    (
        "subgroup_threshold_31",
        "cal/metrics.py",
        "MIN_SUBGROUP_CARDS = 30    # below this a subgroup reports its size only",
        "MIN_SUBGROUP_CARDS = 31    # below this a subgroup reports its size only",
        "AC3: the 30-card control group stops reporting metrics",
    ),
    (
        "subgroup_small_block_keeps_metrics",
        "cal/eval_match.py",
        '            out[req_type] = {\n                "n": n,\n                "metrics": None,\n                "note": "sample size below the reporting threshold",\n            }',
        '            out[req_type] = {\n                "n": n,\n                "metrics": group.metrics(include_ci=True, seed=seed, resamples=resamples),\n                "note": "sample size below the reporting threshold",\n            }',
        "AC3: a 29-card group starts publishing numbers",
    ),
    (
        "relevant_at_1",
        "cal/metrics.py",
        "RELEVANT_AT = 2            # relevance >= 2 counts as relevant",
        "RELEVANT_AT = 1            # relevance >= 2 counts as relevant",
        "AC1 + adoption: precision and MRR stop matching the hand tables",
    ),
    (
        "precision_denominator_padded",
        "cal/metrics.py",
        "    denom = min(k, len(rels))",
        "    denom = k",
        "short-list policy: a 3-candidate card would be scored out of 5",
    ),
    (
        "new_member_excludes_90_days",
        "cal/metrics.py",
        "        if 0 <= tenure <= NEW_MEMBER_DAYS:",
        "        if 0 <= tenure < NEW_MEMBER_DAYS:",
        "the 90-day boundary is inclusive; the boundary test must fail",
    ),
    (
        "head_uses_floor_not_ceil",
        "cal/metrics.py",
        "    head_n = max(1, math.ceil(HEAD_SHARE * n))",
        "    head_n = max(1, math.floor(HEAD_SHARE * n))",
        "head set definition: at n=10 the head must be exactly 1 enterprise",
    ),
    (
        "bootstrap_resamples_rows_not_cards",
        "cal/bootstrap.py",
        "        pick = rng.integers(0, n, size=n)\n        mult = np.bincount(pick, minlength=n).astype(float)\n        denom = float((mult * shown).sum())",
        "        pick = rng.integers(0, n, size=n * 4)\n        mult = np.bincount(pick, minlength=n).astype(float) / 4.0\n        denom = float((mult * shown).sum())",
        "cluster unit: the pooled interval would change shape",
    ),
    (
        "seed_ignored_by_bootstrap",
        "cal/eval_match.py",
        "                draw = bs.bootstrap_macro([r[name] for r in self.rows], _rng(seed), resamples)",
        "                draw = bs.bootstrap_macro([r[name] for r in self.rows], _rng(bs.SEED), resamples)",
        "self-description: --seed would be echoed but never used",
    ),
    (
        "missing_join_date_crashes",
        "cal/eval_match.py",
        "        if e.get(\"joined_on\")",
        "        if True",
        "data_quality promise: a missing join date must be reported, not a KeyError",
    ),
]


def run_one(name: str, rel: str, old: str, new: str, why: str) -> dict:
    path = os.path.join(ROOT, rel)
    with open(path, "r", encoding="utf-8") as f:
        src = f.read()
    if src.count(old) != 1:
        return {"name": name, "status": "patch_miss",
                "detail": "anchor matched %d times" % src.count(old)}
    tmp = tempfile.mkdtemp(prefix="mut_")
    backup = os.path.join(tmp, os.path.basename(rel))
    shutil.copy2(path, backup)
    try:
        with open(path, "w", encoding="utf-8", newline="") as f:
            f.write(src.replace(old, new, 1))
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "--no-header"],
                              cwd=ROOT, capture_output=True, text=True, timeout=600)
        killed = proc.returncode != 0
        first = ""
        for line in proc.stdout.splitlines():
            if line.startswith("FAILED") or line.startswith("ERROR"):
                first = line.strip()
                break
        # An EQUIVALENT mutant changes no observable behaviour, so surviving is
        # the correct outcome. Reporting it as "SURVIVED" without that label is
        # how a real coverage hole gets lost among expected noise.
        expected_equivalent = why.startswith("EQUIVALENT")
        if expected_equivalent:
            status = "equivalent_survived" if not killed else "equivalent_but_killed"
        else:
            status = "killed" if killed else "SURVIVED"
        return {"name": name, "status": status,
                "first_failure": first, "expected_failure_reason": why}
    finally:
        shutil.copy2(backup, path)


def main() -> int:
    results = []
    for name, rel, old, new, why in MUTANTS:
        r = run_one(name, rel, old, new, why)
        print("%-42s %s" % (r["name"], r["status"]))
        if r["status"] == "SURVIVED":
            print("    !! survived: %s" % why)
        results.append(r)
    killed = sum(1 for r in results if r["status"] == "killed")
    equivalent = sum(1 for r in results if r["status"] == "equivalent_survived")
    total = len(results)
    print("\n%d killed, %d equivalent (expected to survive), of %d mutants"
          % (killed, equivalent, total))
    os.makedirs(os.path.join(ROOT, "audit"), exist_ok=True)
    with open(os.path.join(ROOT, "audit", "mutcheck.json"), "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"killed": killed, "equivalent_survived": equivalent,
                            "total": total, "results": results},
                           ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    real_failures = total - killed - equivalent
    return 0 if real_failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
