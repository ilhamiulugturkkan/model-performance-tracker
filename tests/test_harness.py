"""Tests for the change harness. A fake caller stands in for the APIs (it costs nothing)."""

import copy
import json
import threading
from collections import Counter

import pytest

from src import harness
from src.db.connection import connect
from src.db.migrate import migrate
from src.harness import (
    CASES,
    Stopped,
    build_plan,
    case_config,
    check,
    collect_parallel,
    cost_usd,
    export,
    run_blocks,
    run_burst,
    run_dry,
    spent_usd,
)
from src.probes.loader import load_probes
from src.providers.models import MODELS
from src.runner import select_probes, start_run


def probe(number):
    return {
        "id": f"math_{number:03}", "version": "v1", "category": "math", "topic": "integers", "split": "heldout",
        "prompt": f"What is {number} + 2? Reply with only the number.", "scorer": "numeric_match",
        "expected": number + 2, "tolerance": 0,
    }  # fmt: skip


@pytest.fixture
def conn(tmp_path):
    connection = connect(tmp_path / "test.db")
    migrate(connection)
    connection.execute(harness.TRUTH_TABLE)
    path = tmp_path / "math.jsonl"
    path.write_text("".join(json.dumps(probe(n)) + "\n" for n in (1, 2)))
    load_probes(connection, [path])
    yield connection
    connection.close()


@pytest.fixture
def probes(conn):
    return select_probes(conn, split="heldout")


class Caller:
    """A fake for call_model that remembers what was sent."""

    def __init__(self, tokens=(100, 10), error=None):
        self.tokens, self.error = tokens, error
        self.sent, self.lock = [], threading.Lock()

    def __call__(self, client, provider, model, prompt, settings):
        with self.lock:
            self.sent.append((model, settings))
            error = self.error(len(self.sent)) if self.error else None
        return {
            "returned_model": model, "text": None if error else "4", "raw_response": "{}",
            "input_tokens": None if error else self.tokens[0],
            "output_tokens": None if error else self.tokens[1],
            "reasoning_tokens": 0, "latency": 0.1, "http_status": 200, "error": error, "attempts": 1,
            "finish_reason": "end_turn", "request_id": "r", "fingerprint": None,
        }  # fmt: skip


def count(conn, sql, *args):
    return conn.execute(sql, args).fetchone()[0]


# ------------------------------------------------------------------ the plan
def test_the_plan_is_the_one_pre_registered():
    haiku, luna = (Counter(s["case"] for s in build_plan(b)) for b in ("haiku", "luna"))
    assert haiku == {"reference": 6, "control": 6, "system_strong": 6, "switch": 2}
    assert luna == dict.fromkeys(CASES["luna"], 6)
    test_sets = [s for b in CASES for s in build_plan(b) if s["split"] == "test"]
    cases = Counter(s["case"] for s in test_sets)
    assert cases.pop("reference") == 10 and cases.pop("control") == 10
    assert sum(cases.values()) == 27  # the number of change trials in the addendum


def test_the_plan_is_fixed_by_the_seed_and_the_order_varies_between_blocks():
    assert build_plan("luna") == build_plan("luna")
    assert build_plan("luna") != build_plan("luna", seed=1)
    orders = {
        tuple(s["case"] for s in build_plan("luna") if s["block"] == b)
        for b in range(1, 7)
    }
    assert len(orders) > 1


def test_the_expensive_sonnet_sets_run_last_and_are_test_sets():
    assert [(s["case"], s["split"]) for s in build_plan("haiku")[-2:]] == [
        ("switch", "test")
    ] * 2


def test_each_case_changes_one_thing_and_leaves_production_alone():
    before = copy.deepcopy(MODELS)
    base = MODELS["luna"]
    assert case_config("luna", "reference") == case_config("luna", "control") == base
    hot = case_config("luna", "temperature")
    assert hot["settings"] == {**base["settings"], "temperature": 1.0}
    tutor = case_config("luna", "system_tutor")
    assert tutor["settings"] == {**base["settings"], "system": harness.TUTOR_PROMPT}
    assert case_config("luna", "switch") == MODELS["sol"]
    assert case_config("haiku", "switch") == MODELS["sonnet"]
    assert MODELS == before


# ------------------------------------------------------------------ calling in parallel
def test_five_calls_really_run_at_once(conn, probes):
    barrier = threading.Barrier(5, timeout=5)  # opens only when 5 threads wait together
    fake = Caller()

    def caller(*args):
        barrier.wait()
        return fake(*args)

    run_id = start_run(conn, {})
    summary = collect_parallel(
        conn, run_id, MODELS["luna"], 5, probes, 10, None, caller
    )
    assert summary == {"ok": 10}
    assert count(conn, "SELECT COUNT(*) FROM calls") == 10


def test_never_more_than_the_allowed_number_at_once(conn, probes):
    running, most, lock = 0, 0, threading.Lock()
    fake = Caller()

    def caller(*args):
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        threading.Event().wait(0.005)
        with lock:
            running -= 1
        return fake(*args)

    collect_parallel(
        conn, start_run(conn, {}), MODELS["luna"], 10, probes, 10, None, caller, workers=3
    )  # fmt: skip
    assert most == 3


def test_an_empty_balance_stops_and_the_same_run_resumes(conn, probes):
    run_id = start_run(conn, {})
    broke = Caller(error=lambda n: "quota_exhausted: no credit" if n > 2 else None)
    with pytest.raises(Stopped, match="balance is empty"):
        collect_parallel(
            conn, run_id, MODELS["luna"], 3, probes, 10, None, broke, workers=1
        )
    assert len(broke.sent) == 3
    again = Caller()
    collect_parallel(conn, run_id, MODELS["luna"], 3, probes, 10, None, again)
    assert len(again.sent) == 4  # only the calls still missing
    assert count(conn, "SELECT COUNT(*) FROM calls WHERE error IS NULL") == 6


def test_three_failures_in_a_row_stop_the_session(conn, probes):
    down = Caller(error=lambda n: "server_error: down")
    with pytest.raises(Stopped, match="keeps failing"):
        collect_parallel(
            conn, start_run(conn, {}), MODELS["luna"], 5, probes, 10, None, down, workers=1
        )  # fmt: skip
    assert len(down.sent) == 3


def test_a_crash_keeps_the_other_replies_already_paid_for(conn, probes):
    fake, lock, seen = Caller(), threading.Lock(), []

    def caller(*args):
        with lock:
            seen.append(1)
            first = len(seen) == 1
        if first:
            raise ValueError("a bug")
        return fake(*args)

    with pytest.raises(ValueError, match="a bug"):
        collect_parallel(
            conn, start_run(conn, {}), MODELS["luna"], 2, probes, 10, None, caller, workers=4
        )  # fmt: skip
    assert count(conn, "SELECT COUNT(*) FROM calls") == len(fake.sent) >= 1


# ------------------------------------------------------------------ money
def test_cost_uses_the_price_of_the_model_that_was_sent():
    assert cost_usd("gpt-6-luna", 1_000_000, 1_000_000) == pytest.approx(0.60)
    assert cost_usd("claude-sonnet-5-5", 1_000_000, 1_000_000) == pytest.approx(12.0)
    assert cost_usd("gpt-6-sol", None, None) == 0


def test_the_cap_is_never_passed_even_by_the_largest_replies(conn, probes):
    cap = 0.5
    largest = Caller(tokens=(40, 4096))
    with pytest.raises(Stopped, match="cap is reached"):
        collect_parallel(
            conn, start_run(conn, {}), MODELS["sonnet"], 50, probes, cap, None, largest
        )
    assert 0.4 < spent_usd(conn) <= cap


def test_earlier_runs_count_towards_the_cap(conn, probes):
    collect_parallel(
        conn, start_run(conn, {}), MODELS["luna"], 1, probes, 10, None, Caller()
    )
    with pytest.raises(Stopped, match="cap is reached"):
        collect_parallel(
            conn, start_run(conn, {}), MODELS["luna"], 1, probes, spent_usd(conn), None, Caller()
        )  # fmt: skip


def test_a_set_the_money_does_not_cover_is_skipped_whole(conn, probes):
    usual = Caller(tokens=(134, 395))  # Haiku replies that cost what the estimate says
    run_burst(conn, "haiku", probes, client=None, caller=usual)
    haiku_sets = 18 * 24 * cost_usd("claude-haiku-5-5", 134, 395)
    one_and_a_half = 1.5 * 24 * cost_usd("claude-sonnet-5-5", 89, 186) * 1.5
    in_flight = 5 * cost_usd("claude-sonnet-5-5", 1000, 4096)
    cap = spent_usd(conn) + haiku_sets + one_and_a_half + in_flight
    skipped = run_blocks(conn, "haiku", probes, cap=cap, client=None, caller=usual)
    assert [(s["case"], s["block"]) for s in skipped] == [("switch", 6)]
    sonnet = MODELS["sonnet"]["model"]
    sql = "SELECT COUNT(*) FROM calls WHERE request_string = ?"
    assert count(conn, sql, sonnet) == 24  # one whole set, and nothing of the other
    assert check(conn) == []


# ------------------------------------------------------------------ the ground truth
def test_the_truth_is_logged_before_the_first_call(conn, probes, tmp_path):
    fake = Caller()
    path = tmp_path / "test.db"

    def caller(client, provider, model, prompt, settings):
        other = connect(path)  # what is really on disk while the call is being made
        row = other.execute(
            "SELECT sent_model, parameters FROM ground_truth ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
        other.close()
        assert row[0] == model
        logged = json.loads(row[1])
        assert logged.get("system") == settings.get("system")
        assert logged["temperature"] == settings["temperature"]
        return fake(client, provider, model, prompt, settings)

    run_dry(conn, "luna", probes, client=None, caller=caller)
    assert len(fake.sent) == 6  # six cases x one category


def test_the_experiment_end_to_end_then_again_for_free(conn, probes):
    caller = Caller()
    run_burst(conn, "luna", probes, client=None, caller=caller)
    assert len(caller.sent) == 40
    assert run_blocks(conn, "luna", probes, client=None, caller=caller) == []
    assert (
        len(caller.sent) == 40 + 36 * 4 * 3 * 2
    )  # 36 sets, 4 runs, 3 repeats, 2 probes
    assert check(conn) == []
    hot = count(
        conn,
        "SELECT COUNT(*) FROM calls WHERE json_extract(parameters, '$.temperature') = 1.0",
    )
    assert hot == 6 * 24

    again = Caller()
    run_burst(conn, "luna", probes, client=None, caller=again)
    run_blocks(conn, "luna", probes, client=None, caller=again)
    assert again.sent == []


def test_blocks_refuse_to_start_before_the_burst(conn, probes):
    with pytest.raises(SystemExit, match="burst"):
        run_blocks(conn, "luna", probes, client=None, caller=Caller())


def test_a_plan_changed_midway_is_refused(conn, probes, monkeypatch):
    run_burst(conn, "luna", probes, client=None, caller=Caller())
    broke = Caller(error=lambda n: "quota_exhausted: x" if n > 5 else None)
    with pytest.raises(Stopped):
        run_blocks(conn, "luna", probes, client=None, caller=broke)
    plan = build_plan("luna")
    plan[0], plan[1] = {**plan[1], "set_no": 1}, {**plan[0], "set_no": 2}
    monkeypatch.setattr(harness, "build_plan", lambda base: plan)
    with pytest.raises(SystemExit, match="plan changed"):
        run_blocks(conn, "luna", probes, client=None, caller=Caller())


def test_a_prompt_reworded_midway_is_refused(conn, probes, monkeypatch):
    run_dry(conn, "luna", probes, client=None, caller=Caller())
    reworded = {**CASES["luna"], "system_mild": {"settings": {"system": "Be brief."}}}
    monkeypatch.setitem(CASES, "luna", reworded)
    with pytest.raises(SystemExit, match="plan changed"):
        run_dry(conn, "luna", probes, client=None, caller=Caller())


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("UPDATE calls SET request_string = 'other' WHERE call_id = 1", "another model"),
        ("UPDATE calls SET parameters = '{}' WHERE call_id = 1", "another model"),
        ("UPDATE calls SET time_stamp = '2020-01-01' WHERE call_id = 1", "before the truth"),
        ("DELETE FROM calls WHERE call_id = 1", "0 of 1 calls"),
        ("DELETE FROM ground_truth WHERE run_id = 1", "no ground-truth row"),
    ],
)  # fmt: skip
def test_check_catches_calls_that_do_not_match_the_log(conn, probes, damage, message):
    run_dry(conn, "haiku", probes, client=None, caller=Caller())
    assert check(conn) == []
    conn.execute(damage)
    assert any(message in problem for problem in check(conn))


def test_export_writes_one_line_per_run(conn, probes, tmp_path):
    run_dry(conn, "haiku", probes, client=None, caller=Caller())
    path = tmp_path / "out" / "truth.jsonl"
    assert export(conn, path) == 4
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1]["change"] == {"model": "sonnet"}
    assert rows[-1]["base_model"] == "claude-haiku-5-5"
    assert rows[-1]["sent_model"] == "claude-sonnet-5-5"
