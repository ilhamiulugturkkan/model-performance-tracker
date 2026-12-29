"""Tests for the Gemma calibration: made-up rows and the committed thresholds.json, no burst database."""

import copy
import json
import random

import pytest

from experiments import calibrate_gemma as cal
from experiments.calibrate_latency import write_latency_section
from experiments.calibrate_length import (
    THRESHOLDS_PATH,
    keep_gemma,
    write_length_section,
)
from experiments.calibrate_text import write_text_section
from src.detectors import output_dist, output_latency, output_length
from src.detectors.pass_rate import load_thresholds

API = {
    "metric": "pass rate",
    "approximate": ["api|math"],
    "thresholds": {"api|math": 2.0},
    "length": {"approximate": [], "thresholds": {"api|math": None}},
    "text": {"approximate": [], "thresholds": {"api|math": {"lines": 1.0}}},
    "latency": {"approximate": [], "thresholds": {"api|math": 9.0}},
}


def entries():
    keys = [f"{m}|{c}" for m in cal.BURST_RUNS for c in cal.CATEGORIES]
    new = {
        name: {"thresholds": dict.fromkeys(keys, 5.0), "approximate": []}
        for name in cal.EFFECTS
    }
    new["pass_rate"]["approximate"] = [f"{cal.B12}|structured"]
    return new


def test_windows_have_12_different_repeats_per_probe():
    rows = [{"probe_id": p, "repeat_no": n} for p in "ab" for n in range(40)]
    rows += [{"probe_id": "short", "repeat_no": n} for n in range(7)]
    a, b = cal.draw_windows(rows, random.Random(0))
    for probe, size in (("a", 12), ("b", 12), ("short", 3)):
        drawn = [r["repeat_no"] for w in (a, b) for r in w if r["probe_id"] == probe]
        assert len(drawn) == len(set(drawn)) == 2 * size


def test_the_limit_is_the_plain_percentile_with_no_scaling():
    effects = [i / 1000 for i in range(1001)]
    assert cal.limit("pass_rate", effects) == pytest.approx(0.998)
    assert cal.limit("length", [0.0] * 10) is None


def test_adding_gemma_changes_no_other_entry_and_can_be_repeated():
    data = copy.deepcopy(API)
    cal.add_entries(data, entries())
    once = copy.deepcopy(data)
    cal.add_entries(data, entries())
    for result in (once, data):
        assert result["thresholds"]["api|math"] == 2.0
        assert result["approximate"] == ["api|math", f"{cal.B12}|structured"]
        assert result["length"]["thresholds"]["api|math"] is None
        assert result["text"]["thresholds"]["api|math"] == {"lines": 1.0}
        assert result["latency"] == API["latency"]
        for key in cal.NO_LENGTH_LIMIT:
            assert key not in result["length"]["thresholds"]
            assert result["gemma"]["unusable_length"][key] == 5.0


def test_a_missing_burst_database_raises_and_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(cal, "GEMMA_DB", tmp_path / "nope.db")
    with pytest.raises(FileNotFoundError):
        cal.burst_rows(cal.E4B, "math")
    assert not (tmp_path / "nope.db").exists()


def test_the_committed_limits_reach_the_detectors():
    data = load_thresholds()
    for model in cal.BURST_RUNS:
        for category in cal.CATEGORIES:
            key = f"{model}|{category}"
            assert data["thresholds"][key] > 0
            assert output_dist.known_thresholds(data, key)
            assert output_latency.known_threshold(data, key) is None
            has_length = output_length.known_threshold(data, key) is not None
            assert has_length == (key not in cal.NO_LENGTH_LIMIT)


@pytest.mark.parametrize(
    "name,write",
    [("length", write_length_section), ("text", write_text_section), ("latency", write_latency_section)],
)  # fmt: skip
def test_recalibrating_the_api_models_keeps_the_gemma_limits(tmp_path, name, write):
    data = json.loads(THRESHOLDS_PATH.read_text(encoding="utf-8"))
    data["latency"]["thresholds"][f"{cal.E4B}|math"] = 3.0  # none is stored yet
    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    write({"approximate": [], "thresholds": {"api|math": 7.0}}, path)
    after = json.loads(path.read_text(encoding="utf-8"))
    old = data[name]["thresholds"]
    gemma = {k: v for k, v in old.items() if k.startswith("ggml-org/gemma-4")}
    assert gemma and after[name]["thresholds"] == {"api|math": 7.0, **gemma}
    assert {k: v for k, v in after.items() if k != name} == {
        k: v for k, v in data.items() if k != name
    }


def test_the_noise_report_keeps_everything_but_the_api_pass_rate_limits():
    old = load_thresholds()
    new = {"metric": "pass rate", "approximate": [], "thresholds": {"api|math": 7.0}}
    merged = {**old, **keep_gemma(new, old)}  # what experiments/noise_report.py writes
    for name in ("length", "text", "latency", "gemma"):
        assert merged[name] == old[name]
    assert merged["thresholds"]["api|math"] == 7.0
    assert (
        merged["thresholds"][f"{cal.B12}|math"] == old["thresholds"][f"{cal.B12}|math"]
    )
    assert merged["approximate"] == [f"{cal.E4B}|structured", f"{cal.B12}|structured"]
