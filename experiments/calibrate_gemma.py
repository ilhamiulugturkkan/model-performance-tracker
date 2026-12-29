"""Calibration of the Gemma limits for the pass-rate, length and text detectors.

Same rule as the API models (99.8th percentile of the no-change effects, 1 false alarm in 500), with
one difference: Gemma has two no-change bursts, so each probe has 40 repeats. That is enough to draw
two windows of 12, the size of a real window, so nothing has to be scaled from 10 to 12 repeats.

The held-out probes (--split heldout) have one burst of 20 repeats, so there the windows are 10
against 10, scaled to 12 like the API models. Their limits go in a "heldout" section of their own.

Not calibrated here:
  - latency: one quiet burst says nothing about how speed differs between runs.
  - E4B length for math and "all": some math probes flip between a bare number and a long worked
    answer, so the percent change explodes and the limit would catch nothing. The keys are left out
    (the detector then never alarms) and the limits they would have had are kept in the "gemma" section.

The API calibration scripts keep these entries when they rewrite their sections (keep_gemma).

Run:  python -m experiments.calibrate_gemma                    (the scheduled probes)
      python -m experiments.calibrate_gemma --split heldout    (the held-out probes)
"""

import argparse
import json
import random
from datetime import UTC, datetime
from multiprocessing import Pool
from pathlib import Path

from experiments import calibrate_length, calibrate_text
from experiments.calibrate_length import (
    CATEGORIES,
    MIN_VARYING,
    PROD_REPEATS,
    SCALE,
    THRESHOLDS_PATH,
    _git_commit,
    length_threshold,
)
from src.db.connection import connect
from src.detectors.data import SPLITS, load_window
from src.detectors.output_dist import compare_window_features
from src.detectors.output_length import compare_window_output_lengths
from src.detectors.pass_rate import compare_windows
from src.providers.models import MODELS

GEMMA_DB = Path(__file__).resolve().parent.parent / "mpt_gemma_burst.db"
E4B, B12 = MODELS["gemma-e4b"]["model"], MODELS["gemma-12b"]["model"]
BURST_RUNS = {E4B: [3, 5], B12: [4, 6]}
HELDOUT_DB = GEMMA_DB.with_name("mpt_gemma_heldout.db")
HELDOUT_RUNS = {E4B: [1], B12: [2]}
NO_LENGTH_LIMIT = (f"{E4B}|math", f"{E4B}|all")
CHUNKS, SPLITS_PER_CHUNK = 8, 2500  # 20,000 splits per key, spread over processes

EFFECTS = {
    "pass_rate": lambda a, b: compare_windows(a, b)[3],
    "length": lambda a, b: compare_window_output_lengths(a, b)["effect"],
    "text": lambda a, b: compare_window_features(a, b)["effects"],
}


def draw_windows(rows, rng):
    """Two no-change windows of 12 different repeats per probe (fewer if a probe has under 24)."""
    by_probe = {}
    for row in rows:
        by_probe.setdefault(row["probe_id"], []).append(row)
    window_a, window_b = [], []
    for probe_rows in by_probe.values():
        half = min(PROD_REPEATS, len(probe_rows) // 2)
        drawn = rng.sample(probe_rows, 2 * half)
        window_a += drawn[:half]
        window_b += drawn[half:]
    return window_a, window_b


def burst_rows(model, category, split="scheduled"):
    heldout = split == "heldout"
    db, runs = (HELDOUT_DB, HELDOUT_RUNS) if heldout else (GEMMA_DB, BURST_RUNS)
    if not db.exists():  # connect() would silently create an empty one
        raise FileNotFoundError(f"burst database not found: {db}")
    conn = connect(str(db))
    try:
        return load_window(model, category, runs[model], conn=conn, split=split)
    finally:
        conn.close()


def _effects_job(job):
    model, category, detector, seed, split = job
    rows, rng = burst_rows(model, category, split), random.Random(seed)
    return (model, category, detector), [
        EFFECTS[detector](*draw_windows(rows, rng)) for _ in range(SPLITS_PER_CHUNK)
    ]


def limit(detector, effects, split="scheduled"):
    """The limit for 12-repeat windows.

    The shared functions scale 10 to 12 repeats. That fits the held-out burst; the scheduled
    windows already have 12, so there it is undone.
    """
    undo = 1 if split == "heldout" else SCALE
    if detector != "text":
        value = length_threshold([e for e in effects if e is not None])
        return None if value is None else round(value / undo, 4)
    entry = calibrate_text.text_thresholds(effects)
    return calibrate_text._rounded(
        entry and {k: v and v / undo for k, v in entry.items()}
    )


def varying_probes(detector, rows):
    if detector == "length":
        return calibrate_length.count_varying_probes(rows)
    if detector == "text":
        return calibrate_text.count_varying_probes(rows)
    scores = {}
    for row in rows:
        scores.setdefault(row["probe_id"], set()).add(row["score"])
    return sum(len(values) > 1 for values in scores.values())


def build_entries(split="scheduled"):
    """{detector: {"thresholds": {key: limit}, "approximate": [keys]}} for both sizes."""
    jobs = [
        (model, category, detector, seed, split)
        for category in reversed(CATEGORIES)  # the biggest first
        for model in BURST_RUNS
        for detector in EFFECTS
        for seed in range(CHUNKS)
    ]
    effects = {}
    with Pool(12) as pool:
        for key, chunk in pool.imap(_effects_job, jobs):
            effects.setdefault(key, []).extend(chunk)
    entries = {name: {"thresholds": {}, "approximate": []} for name in EFFECTS}
    for detector, entry in entries.items():
        for model in BURST_RUNS:
            for category in CATEGORIES:
                key = f"{model}|{category}"
                value = limit(detector, effects[model, category, detector], split)
                entry["thresholds"][key] = value
                varying = varying_probes(detector, burst_rows(model, category, split))
                if value is not None and varying < MIN_VARYING:
                    entry["approximate"].append(key)
    return entries


def add_entries(data, entries):
    """Put the Gemma limits next to the others in `data`. Nothing else in it changes."""
    length = entries["length"]["thresholds"]
    unusable = {key: length.pop(key) for key in NO_LENGTH_LIMIT if key in length}
    sections = {
        "pass_rate": data,
        "length": data["length"],
        "text": data["text"],
    }
    for detector, section in sections.items():
        new = entries[detector]
        section["thresholds"].update(new["thresholds"])
        others = [k for k in section["approximate"] if k not in new["thresholds"]]
        section["approximate"] = others + new["approximate"]
    data["gemma"] = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git_commit(),
        "burst_runs": BURST_RUNS,
        "method": (
            "applies to every ggml-org/gemma-4 key in the pass-rate, length and text limits: "
            "99.8th percentile of the no-change effects between two windows of 12 repeats per probe, "
            "drawn without replacement from the 40 repeats of two bursts (no scaling)"
        ),
        "n_splits": CHUNKS * SPLITS_PER_CHUNK,
        "unusable_length": unusable,
        "latency": "not calibrated",
    }


def add_heldout_entries(data, entries):
    """Put the held-out limits in data["heldout"], shaped like the top level. Nothing else changes."""
    length = dict(entries["length"]["thresholds"])
    unusable = {key: length.pop(key) for key in NO_LENGTH_LIMIT if key in length}
    data["heldout"] = {
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "commit": _git_commit(),
        "burst_db": HELDOUT_DB.name,
        "burst_runs": HELDOUT_RUNS,
        "method": (
            "held-out probes only: 99.8th percentile of the no-change effects between two windows of "
            "10 repeats per probe, drawn without replacement from one burst of 20 repeats, scaled "
            "from 10 to 12 repeats by sqrt(10/12)"
        ),
        "n_splits": CHUNKS * SPLITS_PER_CHUNK,
        "unusable_length": unusable,
        "approximate": entries["pass_rate"]["approximate"],
        "thresholds": entries["pass_rate"]["thresholds"],
        "length": {
            "approximate": [k for k in entries["length"]["approximate"] if k in length],
            "thresholds": length,
        },
        "text": entries["text"],
        "latency": {"approximate": [], "thresholds": {}},  # not calibrated
    }


def main(path=THRESHOLDS_PATH, split="scheduled"):
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if json.dumps(data, indent=2) + "\n" != raw:
        raise ValueError(f"{path} is not in canonical format; refusing to rewrite it")
    entries = build_entries(split)
    (add_heldout_entries if split == "heldout" else add_entries)(data, entries)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")
    for detector, entry in entries.items():
        for key, value in entry["thresholds"].items():
            print(f"{detector:10} {key:50} {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calibrate the Gemma limits.")
    parser.add_argument("--split", choices=SPLITS, default="scheduled")
    main(split=parser.parse_args().split)
