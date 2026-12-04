"""The shipped sample output must itself demonstrate the acceptance criteria.

``sample_output/metrics.json`` is a deliverable the reviewer opens first. A test
over it is cheap insurance that the committed sample is (a) regenerable from the
checked-in generator and (b) still shows the three behaviours the ticket asked
for, instead of a stale file from an earlier policy.

Nothing here recomputes the expected numbers from the implementation — the
hand-computed oracles live in the other test modules. This module checks the
*shape* and the named policy decisions.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "sample_output", "metrics.json")
FIXTURE_DIR = os.path.join(ROOT, "fixtures")


def load_sample():
    with open(SAMPLE, "r", encoding="utf-8") as f:
        return json.load(f)


def test_sample_output_is_regenerable_and_byte_stable(tmp_path):
    """Regenerating fixtures + rerunning the CLI reproduces the committed file.

    This is the byte-level reproducibility promise, asserted against the actual
    shipped artifact rather than against a throwaway document.
    """
    gen = subprocess.run(
        [sys.executable, "fixtures/generate_fixtures.py", "--out-dir", str(tmp_path)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert gen.returncode == 0, gen.stderr
    out = tmp_path / "metrics.json"
    run = subprocess.run(
        [sys.executable, "-m", "cal.eval_match",
         "--replay", str(tmp_path / "replay.json"),
         "--labels", str(tmp_path / "labels.json"),
         "--out", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert run.returncode == 0, run.stderr
    rebuilt = out.read_bytes()
    shipped = open(SAMPLE, "rb").read()
    assert hashlib.sha256(rebuilt).hexdigest() == hashlib.sha256(shipped).hexdigest()


def test_sample_covers_every_named_metric_with_an_interval():
    report = load_sample()
    for name, block in report["global"].items():
        assert block["value"] is not None, name
        assert block["ci95"] is not None, name
        assert block["ci95"]["lo"] <= block["ci95"]["hi"], name
        assert block["bootstrap_mean"] is not None, name


def test_sample_reports_demand_as_size_only():
    """AC3, read straight off the sample the reviewer opens.

    AC3 says the *demand* segment under 30 samples outputs the sample count
    only. The sample generator keeps demand at 29 cards for exactly this reason.
    """
    report = load_sample()
    demand = report["subgroups"]["demand"]
    assert demand["n"] == 29
    assert demand["metrics"] is None
    assert set(demand.keys()) == {"n", "metrics", "note"}
    # and the neighbouring group is the control: same policy, above the line
    supply = report["subgroups"]["supply"]
    assert supply["n"] == 34
    assert supply["metrics"] is not None


def test_sample_contains_undefined_ndcg_cards():
    """The all-zero-label card exists in the sample, and NDCG is null not 0."""
    report = load_sample()
    nulls = [c for c in report["cards"] if c["ndcg_at_10"] is None]
    assert nulls, "the sample must demonstrate the undefined-NDCG policy"
    for c in nulls:
        assert c["idcg_at_10"] == 0.0
        assert c["relevant_labels"] == 0
    assert report["counts"]["cards_with_no_relevant_label"] == len(nulls)


def test_sample_echoes_the_pinned_seed_and_resample_count():
    report = load_sample()
    assert report["seed"] == 20261204
    assert report["resamples"] == 1000
    # echoed from the input document, never from the wall clock
    with open(os.path.join(FIXTURE_DIR, "replay.json"), "r", encoding="utf-8") as f:
        replay = json.load(f)
    assert report["generated_at"] == replay["generated_at"]
