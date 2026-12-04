"""Input validation and CLI behaviour.

The failure modes here matter because the report is consumed by another team's
calibration run record: a document that lost its labels must not come back as a
report full of zeros.
"""
import json
import os
import subprocess
import sys

import pytest

from cal import eval_match as em

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def valid_docs():
    return (
        {
            "policy_version": "t",
            "generated_at": "2026-11-30T00:00:00+08:00",
            "snapshot_date": "2026-11-30",
            "display_threshold": 0.5,
            "enterprises": [{"enterprise_id": "e1", "joined_on": "2026-01-01"}],
            "cards": [{"card_id": "c1", "requirement_type": "supply",
                       "ranked": [{"enterprise_id": "e1", "score": 0.9}]}],
        },
        {"labels": {"c1": {"e1": 2}}},
    )


def test_missing_top_level_keys_are_rejected():
    for key in ("cards", "display_threshold", "snapshot_date", "enterprises"):
        replay, labels = valid_docs()
        bad = dict(replay)
        bad.pop(key)
        with pytest.raises(ValueError, match=key):
            em.validate_documents(bad, labels)


def test_card_without_requirement_type_is_rejected():
    replay, labels = valid_docs()
    replay["cards"][0].pop("requirement_type")
    with pytest.raises(ValueError, match="requirement_type"):
        em.validate_documents(replay, labels)


def test_card_without_labels_is_rejected():
    replay, labels = valid_docs()
    labels["labels"] = {}
    with pytest.raises(ValueError, match="without relevance labels"):
        em.validate_documents(replay, labels)


def test_duplicate_card_ids_are_rejected():
    replay, labels = valid_docs()
    replay["cards"].append(dict(replay["cards"][0]))
    labels["labels"]["c1"] = {"e1": 2}
    with pytest.raises(ValueError, match="duplicate card_id"):
        em.validate_documents(replay, labels)


def test_recommended_enterprise_outside_the_universe_is_rejected():
    replay, labels = valid_docs()
    replay["cards"][0]["ranked"][0]["enterprise_id"] = "ghost"
    labels["labels"]["c1"] = {"ghost": 2}
    with pytest.raises(ValueError, match="not in the candidate universe"):
        em.validate_documents(replay, labels)


def test_tenure_is_whole_days_and_can_be_negative():
    assert em.tenure_days("2026-10-20", "2026-11-30") == 41
    assert em.tenure_days("2026-06-01", "2026-11-30") == 182
    assert em.tenure_days("2026-12-10", "2026-11-30") == -10


def test_join_date_after_snapshot_is_reported_not_crashed():
    replay, labels = valid_docs()
    replay["enterprises"][0]["joined_on"] = "2026-12-15"
    report = em.build_report(replay, labels, resamples=20)
    assert report["data_quality"]["join_date_after_snapshot"] == ["e1"]


def test_enterprise_without_join_date_is_reported():
    replay, labels = valid_docs()
    replay["enterprises"].append({"enterprise_id": "e2"})
    replay["cards"][0]["ranked"].append({"enterprise_id": "e2", "score": 0.4})
    labels["labels"]["c1"]["e2"] = 0
    report = em.build_report(replay, labels, resamples=20)
    assert report["data_quality"]["enterprises_without_join_date"] == ["e2"]


# ---- CLI -----------------------------------------------------------------

def run_cli(tmp_path, extra=()):
    replay, labels = valid_docs()
    rpath = tmp_path / "replay.json"
    lpath = tmp_path / "labels.json"
    rpath.write_text(json.dumps(replay), encoding="utf-8")
    lpath.write_text(json.dumps(labels), encoding="utf-8")
    out = tmp_path / "out.json"
    cmd = [sys.executable, "-m", "cal.eval_match",
           "--replay", str(rpath), "--labels", str(lpath), "--out", str(out)] + list(extra)
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return proc, out


def test_cli_writes_a_file_and_prints_the_same_document(tmp_path):
    proc, out = run_cli(tmp_path)
    assert proc.returncode == 0, proc.stderr
    body = out.read_text(encoding="utf-8")
    assert body == proc.stdout
    doc = json.loads(body)
    assert doc["policy_version"] == em.POLICY_VERSION
    assert doc["global"]["precision_at_5"]["value"] == 1.0


def test_cli_is_byte_identical_across_two_processes(tmp_path):
    """The bid's determinism claim, tested across processes, not in-process."""
    proc1, out1 = run_cli(tmp_path, extra=())
    proc2, out2 = run_cli(tmp_path, extra=())
    assert out1.read_text(encoding="utf-8") == out2.read_text(encoding="utf-8")
    digest_a = em.sha256_text(out1.read_text(encoding="utf-8"))
    digest_b = em.sha256_text(out2.read_text(encoding="utf-8"))
    assert digest_a == digest_b


def test_cli_record_flag_writes_a_pending_review_row(tmp_path, capsys):
    proc, out = run_cli(tmp_path, extra=["--record"])
    assert proc.returncode == 0, proc.stderr
    assert "run record rows: 1" in proc.stderr


def test_cli_rejects_a_bad_document(tmp_path):
    replay, labels = valid_docs()
    labels["labels"] = {}
    rpath = tmp_path / "replay.json"
    lpath = tmp_path / "labels.json"
    rpath.write_text(json.dumps(replay), encoding="utf-8")
    lpath.write_text(json.dumps(labels), encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "cal.eval_match", "--replay", str(rpath), "--labels", str(lpath)],
        cwd=ROOT, capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert "without relevance labels" in proc.stderr
