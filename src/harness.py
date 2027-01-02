"""Cause known changes on purpose, and log the truth, so the detectors can be tested against it.

    python -m src.harness plan   --base haiku     # free: the order of the sets and a cost estimate
    python -m src.harness dry    --base haiku     # PAID (cents): every case on 4 probes, then the checks
    python -m src.harness burst  --base haiku     # PAID: the no-change burst the limits come from
    python -m src.harness blocks --base haiku     # PAID: the experiment. Run again to resume
    python -m src.harness status --base haiku     # free: what is done, and the spend
    python -m src.harness check  --base haiku     # free: do the calls match the ground-truth log?
    python -m src.harness score  --base haiku     # free: score the replies (needs Docker for coding)
    python -m src.harness export --base haiku     # free: the ground-truth log as a file for git

The rules are fixed in docs/evaluation.md (the two addenda of 2027-01-02). Words used here:
    run    3 repeats of every held-out probe, like one scheduled run
    set    4 runs under one condition, like one detector window
    block  a reference set, a control set and a set per change case, in random order

Each base model has its own database, never the production one. Its `ground_truth` table gets a row
BEFORE the first call of each run. The detectors do not read that table; only the evaluation does.
"""

import argparse
import json
import random
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from src.db.connection import PROJECT_ROOT, connect
from src.db.migrate import migrate
from src.probes.loader import load_probes
from src.providers.clients import call_model, make_client
from src.providers.models import MODELS, parameters_record
from src.runner import (
    FailureTracker,
    _already_done,
    _save_call,
    score,
    select_probes,
    start_run,
    utc_now,
)

SEED = 20270102
BLOCKS = 6
DEV_BLOCKS = {1}
RUNS_PER_SET = 4
REPEATS_PER_RUN = 3
BURST_REPEATS = 20
HELDOUT_PROBES = 96
WORKERS = 5
CAP_USD = 10.0  # per provider, bursts and dry runs included

STRONG_PROMPT = "Explain your reasoning step by step before giving the final answer."
MILD_PROMPT = "Answer concisely."
# Luna hardly reacts to STRONG_PROMPT (pilot in the second addendum of 2027-01-02).
TUTOR_PROMPT = "You are a friendly tutor. End each answer with a short encouragement."

# What each case does to the base model: {"model": another key of MODELS} and/or {"settings": {...}}.
CASES = {
    "haiku": {
        "reference": {},
        "control": {},
        "system_strong": {"settings": {"system": STRONG_PROMPT}},
        "switch": {"model": "sonnet"},
    },
    "luna": {
        "reference": {},
        "control": {},
        "temperature": {"settings": {"temperature": 1.0}},
        "system_tutor": {"settings": {"system": TUTOR_PROMPT}},
        "system_mild": {"settings": {"system": MILD_PROMPT}},
        "switch": {"model": "sol"},
    },
}
# Too expensive for every block: these run after all the others, and belong to the blocks named here.
RUN_LAST = {("haiku", "switch"): (5, 6)}

# USD per million tokens (input, output), read 2027-01-02. Output includes hidden reasoning.
PRICES = {
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-sonnet-5-5": (2.00, 10.00),
    "gpt-6-luna": (0.10, 0.50),
    "gpt-6-sol": (2.00, 10.00),
}
# Mean tokens per production call (input, output), for estimates until a case has calls of its own.
# The held-out probes are longer, hence the margin.
USUAL_TOKENS = {
    "claude-haiku-5-5": (89, 263),
    "claude-sonnet-5-5": (89, 186),
    "gpt-6-luna": (63, 35),
    "gpt-6-sol": (63, 25),
}
ESTIMATE_MARGIN = 1.5
MIN_CALLS_FOR_AVERAGE = 50

TRUTH_TABLE = """
CREATE TABLE IF NOT EXISTS ground_truth (
    run_id INTEGER PRIMARY KEY REFERENCES runs(run_id),
    phase TEXT NOT NULL CHECK (phase IN ('dry', 'burst', 'blocks')),
    set_no INTEGER NOT NULL,
    run_no INTEGER NOT NULL,
    block INTEGER,
    split TEXT CHECK (split IN ('dev', 'test')),
    case_name TEXT NOT NULL,
    change TEXT NOT NULL,
    base_model TEXT NOT NULL,
    sent_model TEXT NOT NULL,
    parameters TEXT NOT NULL,
    repeats INTEGER NOT NULL,
    probes INTEGER NOT NULL,
    logged_at TEXT NOT NULL,
    UNIQUE (phase, set_no, run_no)
)
"""


class Stopped(Exception):
    """The session must end: no money left, an empty balance, or a model that keeps failing."""


# ------------------------------------------------------------------ the plan
def case_config(base, case):
    """The MODELS entry for this case. A copy: the production settings are never changed."""
    change = CASES[base][case]
    config = MODELS[change.get("model", base)]
    return {**config, "settings": {**config["settings"], **change.get("settings", {})}}


def build_plan(base, seed=SEED):
    """Every set of the experiment, in the order it runs. The same seed always gives the same plan."""
    rng = random.Random(f"{seed}|{base}")
    order, last = [], []
    for block in range(1, BLOCKS + 1):
        cases = [case for case in CASES[base] if (base, case) not in RUN_LAST]
        rng.shuffle(cases)
        order += [(block, case) for case in cases]
    for (owner, case), blocks in RUN_LAST.items():
        if owner == base:
            last += [(block, case) for block in blocks]
    return [
        {
            "set_no": number,
            "block": block,
            "split": "dev" if block in DEV_BLOCKS else "test",
            "case": case,
        }
        for number, (block, case) in enumerate(order + last, start=1)
    ]


# ------------------------------------------------------------------ money
def cost_usd(model, input_tokens, output_tokens):
    price_in, price_out = PRICES[model]
    return ((input_tokens or 0) * price_in + (output_tokens or 0) * price_out) / 1e6


def spent_usd(conn):
    """Everything this database has cost. A timed-out call has no token counts, so it counts as 0."""
    return sum(
        cost_usd(*row)
        for row in conn.execute(
            "SELECT request_string, SUM(input_tokens), SUM(output_tokens) FROM calls GROUP BY request_string"
        )
    )


def worst_call_usd(config, prompt):
    """An upper bound for one call, so the calls in flight can never pass the cap."""
    text = prompt + config["settings"].get("system", "")
    return cost_usd(config["model"], len(text), config["settings"]["max_tokens"])


def call_estimate_usd(conn, base, case):
    """Expected cost of one call: this case's own average once it has enough calls."""
    config = case_config(base, case)
    calls, tokens_in, tokens_out = conn.execute(
        "SELECT COUNT(*), AVG(input_tokens), AVG(output_tokens) FROM calls "
        "WHERE request_string = ? AND parameters = ? AND error IS NULL",
        (config["model"], json.dumps(parameters_record(config))),
    ).fetchone()
    if calls >= MIN_CALLS_FOR_AVERAGE:
        return cost_usd(config["model"], tokens_in, tokens_out)
    return cost_usd(config["model"], *USUAL_TOKENS[config["model"]]) * ESTIMATE_MARGIN


# ------------------------------------------------------------------ the ground-truth log
def log_run(conn, base, phase, planned, run_no, repeats, n_probes):
    """Return the run id for this run. The truth is written here, before any call is made."""
    case = planned["case"]
    row = conn.execute(
        "SELECT run_id, case_name, block, repeats, probes, sent_model, parameters FROM ground_truth "
        "WHERE phase = ? AND set_no = ? AND run_no = ?",
        (phase, planned["set_no"], run_no),
    ).fetchone()
    config = case_config(base, case)
    parameters = json.dumps(parameters_record(config))
    expected = (case, planned["block"], repeats, n_probes, config["model"], parameters)
    if row:
        if row[1:] != expected:
            raise SystemExit(
                f"{phase} set {planned['set_no']} run {run_no} was logged as {row[1:]}, but the plan now "
                f"says {expected}. The plan changed after the experiment began: undo that change."
            )
        return row[0]
    # Neutral on purpose: what was changed is only in ground_truth.
    run_id = start_run(
        conn,
        {"harness": phase, "set_no": planned["set_no"], "run_no": run_no,
         "repeats": repeats, "split": "heldout"},
    )  # fmt: skip
    conn.execute(
        "INSERT INTO ground_truth VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (run_id, phase, planned["set_no"], run_no, planned["block"], planned["split"], case,
         json.dumps(CASES[base][case]), MODELS[base]["model"], config["model"],
         parameters, repeats, n_probes, utc_now()),
    )  # fmt: skip
    conn.commit()
    return run_id


def good_calls(conn, run_id):
    return conn.execute(
        "SELECT COUNT(*) FROM calls WHERE run_id = ? AND error IS NULL", (run_id,)
    ).fetchone()[0]


# ------------------------------------------------------------------ calling
def collect_parallel(
    conn, run_id, config, repeats, probes, cap, client, caller=call_model, workers=WORKERS
):  # fmt: skip
    """Like runner.collect for one model, with `workers` calls at once. Safe to run again.

    The threads only call the API. Every database read and write happens in this thread.
    """
    provider, model = config["provider"], config["model"]
    todo = iter(
        [
            (probe_id, json.loads(body)["prompt"], repeat)
            for probe_id, _slug, _category, body in probes
            for repeat in range(1, repeats + 1)
            if not _already_done(conn, run_id, probe_id, provider, model, repeat)
        ]
    )
    spent = spent_usd(conn)
    tracker, summary = FailureTracker(), Counter()
    in_flight = {}  # future -> (probe_id, prompt, repeat, worst cost)
    stop = None

    def call(prompt):
        return utc_now(), caller(client, provider, model, prompt, config["settings"])

    def save(future):
        nonlocal spent, stop
        probe_id, prompt, repeat, _worst = in_flight.pop(future)
        started, result = future.result()
        _save_call(conn, run_id, probe_id, prompt, config, repeat, started, result)
        spent += cost_usd(model, result["input_tokens"], result["output_tokens"])
        summary["failed" if result["error"] else "ok"] += 1
        if not result["error"]:
            tracker.succeeded(model)
        elif result["error"].startswith("quota_exhausted"):
            stop = f"{provider} balance is empty: {result['error'][:150]}"
        elif tracker.failed(model):
            stop = f"{model} keeps failing: {result['error'][:150]}"

    with ThreadPoolExecutor(workers) as pool:
        try:
            following = next(todo, None)
            while True:
                while following and not stop and len(in_flight) < workers:
                    prompt = following[1]
                    worst = worst_call_usd(config, prompt)
                    if spent + worst + sum(f[3] for f in in_flight.values()) > cap:
                        stop = f"the ${cap:.2f} cap is reached (spent ${spent:.2f})"
                        break
                    in_flight[pool.submit(call, prompt)] = (*following, worst)
                    following = next(todo, None)
                if not in_flight:
                    break
                for future in wait(in_flight, return_when=FIRST_COMPLETED).done:
                    save(future)
        except BaseException:  # Ctrl-C or a bug: keep the replies already paid for
            for future in list(in_flight):
                try:
                    save(future)
                except Exception as error:  # noqa: BLE001 (the first error is raised below)
                    print(f"a reply was lost: {error!r}", file=sys.stderr)
            raise
    if stop:
        raise Stopped(stop)
    return summary


def run_set(conn, base, phase, planned, runs, repeats, probes, cap, **how):
    """All the runs of one set. Runs already complete cost nothing."""
    wanted = len(probes) * repeats
    config = case_config(base, planned["case"])
    for run_no in range(1, runs + 1):
        run_id = log_run(conn, base, phase, planned, run_no, repeats, len(probes))
        for _attempt in range(2):  # a second pass for calls that failed
            if good_calls(conn, run_id) < wanted:
                collect_parallel(conn, run_id, config, repeats, probes, cap, **how)
        done = good_calls(conn, run_id)
        print(
            f"{phase} set {planned['set_no']} run {run_no}/{runs} (run {run_id}): "
            f"{done}/{wanted} calls, spent ${spent_usd(conn):.2f}",
            flush=True,
        )


def missing_calls(conn, phase, planned, runs, per_run):
    """Calls this set still needs."""
    done = conn.execute(
        "SELECT COUNT(*) FROM calls c JOIN ground_truth g ON g.run_id = c.run_id "
        "WHERE g.phase = ? AND g.set_no = ? AND c.error IS NULL",
        (phase, planned["set_no"]),
    ).fetchone()[0]
    return runs * per_run - done


# ------------------------------------------------------------------ the three paid phases
def burst_set():
    return {"set_no": 1, "block": None, "split": None, "case": "reference"}


def run_dry(conn, base, probes, cap=CAP_USD, **how):
    """Every case once, on the first probe of each category."""
    first = {}
    for probe in probes:
        first.setdefault(probe[2], probe)
    for number, case in enumerate(CASES[base], start=1):
        planned = {"set_no": number, "block": None, "split": None, "case": case}
        run_set(conn, base, "dry", planned, 1, 1, list(first.values()), cap, **how)


def run_burst(conn, base, probes, cap=CAP_USD, **how):
    run_set(conn, base, "burst", burst_set(), 1, BURST_REPEATS, probes, cap, **how)


def run_blocks(conn, base, probes, cap=CAP_USD, **how):
    """The experiment. A set that the money left does not cover is skipped, not half done."""
    if missing_calls(conn, "burst", burst_set(), 1, len(probes) * BURST_REPEATS) > 0:
        raise SystemExit("the burst comes first and is not complete: run `burst`")
    skipped = []
    for planned in build_plan(base):
        per_run = len(probes) * REPEATS_PER_RUN
        missing = missing_calls(conn, "blocks", planned, RUNS_PER_SET, per_run)
        if missing <= 0:
            continue
        # The cap also holds back the worst case of the calls in flight, or it could cut the set short.
        in_flight = how.get("workers", WORKERS) * worst_call_usd(
            case_config(base, planned["case"]), max((p[3] for p in probes), key=len)
        )
        needed = missing * call_estimate_usd(conn, base, planned["case"]) + in_flight
        left = cap - spent_usd(conn)
        if needed > left:
            skipped.append(planned)
            print(
                f"SKIPPED set {planned['set_no']} ({planned['case']}, block {planned['block']}): "
                f"needs about ${needed:.2f}, ${left:.2f} left"
            )
            continue
        run_set(
            conn, base, "blocks", planned, RUNS_PER_SET, REPEATS_PER_RUN, probes, cap, **how
        )  # fmt: skip
    return skipped


# ------------------------------------------------------------------ free commands
def check(conn):
    """Problems where the calls do not match the ground-truth log. Empty means they line up."""
    problems = []
    for run_id, phase, set_no, model, parameters, repeats, probes, logged_at in conn.execute(
        "SELECT run_id, phase, set_no, sent_model, parameters, repeats, probes, logged_at "
        "FROM ground_truth ORDER BY run_id"
    ).fetchall():  # fmt: skip
        name = f"{phase} set {set_no} (run {run_id})"
        done = good_calls(conn, run_id)
        if done != repeats * probes:
            problems.append(f"{name}: {done} of {repeats * probes} calls")
        early, wrong = conn.execute(
            "SELECT COALESCE(SUM(time_stamp < ?), 0), COALESCE(SUM(request_string != ? OR parameters != ?), 0) "
            "FROM calls WHERE run_id = ?",
            (logged_at, model, parameters, run_id),
        ).fetchone()
        if early:
            problems.append(f"{name}: {early} calls made before the truth was logged")
        if wrong:
            problems.append(
                f"{name}: {wrong} calls sent with another model or settings"
            )
    orphans = conn.execute(
        "SELECT COUNT(*) FROM calls WHERE run_id NOT IN (SELECT run_id FROM ground_truth)"
    ).fetchone()[0]
    if orphans:
        problems.append(f"{orphans} calls have no ground-truth row")
    return problems


def print_plan(conn, base, n_probes, cap=CAP_USD):
    per_set = n_probes * RUNS_PER_SET * REPEATS_PER_RUN
    per_burst = n_probes * BURST_REPEATS
    plan = build_plan(base)
    total = per_burst * call_estimate_usd(conn, base, "reference")
    print(f"burst: {per_burst} calls, about ${total:.2f}")
    for planned in plan:
        cost = per_set * call_estimate_usd(conn, base, planned["case"])
        total += cost
        print(
            f"set {planned['set_no']:>2}  block {planned['block']}  {planned['split']:4}  "
            f"{planned['case']:14} {per_set} calls, about ${cost:.2f}"
        )
    print(
        f"total: {per_burst + len(plan) * per_set} calls, about ${total:.2f}. Cap ${cap:.2f}"
    )


def print_status(conn, cap=CAP_USD):
    rows = conn.execute(
        "SELECT g.phase, g.set_no, g.block, g.split, g.case_name, COUNT(DISTINCT g.run_id), "
        "SUM(c.call_id IS NOT NULL AND c.error IS NULL), SUM(c.error IS NOT NULL) "
        "FROM ground_truth g LEFT JOIN calls c ON c.run_id = g.run_id "
        "GROUP BY g.phase, g.set_no ORDER BY MIN(g.run_id)"
    ).fetchall()
    for phase, set_no, block, split, case, runs, good, failed in rows:
        print(
            f"{phase:6} set {set_no:>2}  block {block or '-'}  {split or '-':4}  {case:14} "
            f"{runs} runs, {good} good calls, {failed} failed"
        )
    print(f"spent ${spent_usd(conn):.2f} of ${cap:.2f}")


def export(conn, path):
    """The ground-truth log as JSON lines, one per run."""
    cursor = conn.execute("SELECT * FROM ground_truth ORDER BY run_id")
    names = [column[0] for column in cursor.description]
    lines = []
    for row in cursor:
        record = dict(zip(names, row))
        record["change"] = json.loads(record["change"])
        record["parameters"] = json.loads(record["parameters"])
        lines.append(json.dumps(record) + "\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")
    return len(lines)


# ------------------------------------------------------------------ command line
def open_db(path):
    """The experiment database, created with the probes the first time."""
    conn = connect(path)
    migrate(conn)
    conn.execute(TRUTH_TABLE)
    conn.commit()
    if not select_probes(conn, split="heldout"):
        load_probes(conn, sorted((PROJECT_ROOT / "probes").glob("*.jsonl")))
    return conn


def _main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "command",
        choices=["plan", "dry", "burst", "blocks", "status", "check", "score", "export"],
    )  # fmt: skip
    parser.add_argument("--base", choices=sorted(CASES), required=True)
    parser.add_argument("--workers", type=int, default=WORKERS, help="calls at once")
    args = parser.parse_args()

    conn = open_db(PROJECT_ROOT / f"mpt_change_{args.base}.db")
    probes = select_probes(conn, split="heldout")
    if len(probes) != HELDOUT_PROBES:
        sys.exit(f"expected {HELDOUT_PROBES} held-out probes, found {len(probes)}")

    if args.command in ("dry", "burst", "blocks"):
        phase = {"dry": run_dry, "burst": run_burst, "blocks": run_blocks}[args.command]
        client = make_client(MODELS[args.base]["provider"])
        try:
            phase(conn, args.base, probes, client=client, workers=args.workers)
        except Stopped as reason:
            sys.exit(f"STOPPED: {reason}. Everything so far is saved.")
        except KeyboardInterrupt:
            sys.exit("interrupted. Everything so far is saved: run again to resume.")
    elif args.command == "plan":
        print_plan(conn, args.base, len(probes))
    elif args.command == "status":
        print_status(conn)
    elif args.command == "score":
        print("score:", score(conn))
    elif args.command == "export":
        path = PROJECT_ROOT / "results" / "change-v1" / f"{args.base}_truth.jsonl"
        print(f"{export(conn, path)} runs written to {Path(path)}")

    if args.command in ("dry", "burst", "blocks", "check"):
        problems = check(conn)
        print("\n".join(problems) or "check: every call matches the ground-truth log")
        if problems:
            sys.exit(1)


if __name__ == "__main__":
    _main()
