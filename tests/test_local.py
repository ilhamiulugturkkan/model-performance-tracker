"""Tests for the self-hosted models. The real SDK and runner run; llama-server is faked, never contacted."""

import hashlib
import json
import sys
from pathlib import Path

import httpx2
import openai
import pytest

from src import runner
from src.db.connection import connect
from src.db.migrate import migrate
from src.probes.loader import load_probes
from src.providers.clients import make_client
from src.providers.local import LocalServerError, call_seed
from src.providers.models import DEFAULT_MODELS, MODELS

E4B, B12 = MODELS["gemma-e4b"], MODELS["gemma-12b"]
WEIGHTS = b"pretend weights"
PROBES = [
    {
        "id": f"math_00{n}", "version": "v1", "category": "math", "topic": "integers", "split": "scheduled",
        "prompt": f"What is {n} + 0? Reply with only the number.", "scorer": "numeric_match",
        "expected": n, "tolerance": 0,
    }
    for n in (1, 2)
]  # fmt: skip


class FakeServer:
    """Answers like llama-server b13709 (field names copied from the real /v1/models and /props)."""

    def __init__(self, folder, config=E4B):
        self.loaded, self.build, self.finish = (
            config["model"],
            "b13709-4d2408eae",
            "stop",
        )
        self.sent = []  # the body of every chat completion
        self.path = folder / config["file"]["revision"] / "model.gguf"
        self.path.parent.mkdir()
        self.path.write_bytes(WEIGHTS)

    def __call__(self, request):
        if request.url.path == "/v1/models":
            return httpx2.Response(
                200, json={"object": "list", "data": [{"id": self.loaded}]}
            )
        if request.url.path == "/props":
            params = {"top_k": 64, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0, "samplers": ["top_k"]}  # fmt: skip
            return httpx2.Response(200, json={
                "default_generation_settings": {"params": params, "n_ctx": 8192}, "total_slots": 1,
                "model_ftype": "Q4_0", "model_path": str(self.path), "build_info": self.build,
            })  # fmt: skip
        assert request.url.path == "/v1/chat/completions"
        self.sent.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": self.loaded,
            "system_fingerprint": self.build,
            "choices": [{"index": 0, "finish_reason": self.finish, "message": {"role": "assistant", "content": "1"}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 2, "total_tokens": 22},
        })  # fmt: skip

    def client(self):
        return openai.OpenAI(
            base_url="http://localhost:8080/v1", api_key="local", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(self)),
        )  # fmt: skip


@pytest.fixture
def server(tmp_path, monkeypatch):
    sha256 = hashlib.sha256(WEIGHTS).hexdigest()
    for config in (E4B, B12):
        monkeypatch.setitem(config, "file", {**config["file"], "sha256": sha256})
    return FakeServer(tmp_path)


@pytest.fixture
def db_path(tmp_path):
    path = tmp_path / "test.db"
    connection = connect(path)
    migrate(connection)
    probes = tmp_path / "math.jsonl"
    probes.write_text("".join(json.dumps(p) + "\n" for p in PROBES), encoding="utf-8")
    load_probes(connection, [probes])
    connection.close()
    return path


@pytest.fixture
def conn(db_path):
    connection = connect(db_path)
    yield connection
    connection.close()


def collect(conn, server, key="gemma-e4b", repeats=3):
    run_id = runner.start_run(conn, {"models": [key]})
    clients = {"local": server.client()}
    return run_id, runner.collect(
        conn, run_id, [key], repeats, clients=clients, notify=lambda m: None
    )


# ------------------------------------------------------------------ scheduled runs
def test_a_run_that_names_no_model_never_includes_a_local_one():
    service = Path(__file__).parents[1] / "systemd" / "mpt-run.service"
    command = next(
        line
        for line in service.read_text(encoding="utf-8").splitlines()
        if line.startswith("ExecStart=")
    )
    scheduled = command.split(" -m src.runner ")[1].split()
    models = runner.build_parser().parse_args(scheduled).models
    assert models == DEFAULT_MODELS == ["haiku", "luna", "sol", "sonnet", "terra"]
    assert not [key for key in models if MODELS[key]["provider"] == "local"]


def test_a_local_model_runs_when_it_is_named():
    args = runner.build_parser().parse_args(["run", "--models", "gemma-e4b"])
    assert args.models == ["gemma-e4b"]


# ------------------------------------------------------------------ seeds
def test_seeds_are_unique_reproducible_and_pinned():
    cells = [(r, p, n) for r in (1, 2) for p in range(1, 69) for n in range(1, 21)]
    seeds = [call_seed(*cell) for cell in cells]
    assert len(set(seeds)) == len(cells)
    assert seeds == [call_seed(*cell) for cell in cells]
    assert all(0 <= seed < 2**32 - 1 for seed in seeds)
    # A literal value: this also fails if the seed ever depends on the Python process.
    assert call_seed(1, 2, 3) == 1429506155


# ------------------------------------------------------------------ calls
def test_what_is_sent_and_what_is_stored(conn, server):
    run_id, summary = collect(conn, server)
    assert summary == {"ok": 6}  # 2 probes x 3 repeats
    for body in server.sent:
        assert body["model"] == E4B["model"]
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert (body["temperature"], body["max_tokens"]) == (1.0, 4096)

    rows = conn.execute(
        "SELECT probe_id, repeat_no, json_extract(parameters, '$.seed'), fingerprint, cost, provider, "
        "request_string, received_string, raw_output, input_tokens, output_tokens, finish_reason "
        "FROM calls ORDER BY call_id"
    ).fetchall()
    assert [row[2] for row in rows] == [body["seed"] for body in server.sent]
    assert [row[2] for row in rows] == [call_seed(run_id, r[0], r[1]) for r in rows]
    assert len({row[2] for row in rows}) == 6
    for row in rows:
        assert row[3:] == (
            "b13709-4d2408eae", 0, "local", E4B["model"], E4B["model"], "1", 20, 2, "stop",
        )  # fmt: skip


def test_a_reply_cut_by_the_token_limit_is_not_scored(conn, server):
    server.finish = "length"
    run_id, _ = collect(conn, server, repeats=1)
    assert runner.score(conn, run_id) == {"skipped_truncated": 2}


def test_the_local_client_never_carries_the_openai_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "real-key")
    client = make_client("local")
    assert client.api_key == "local" and client.max_retries == 0
    assert str(client.base_url) == "http://localhost:8080/v1/"


# ------------------------------------------------------------------ the wrong model
def test_the_wrong_model_aborts_before_anything_is_sent_or_saved(conn, server):
    with pytest.raises(LocalServerError, match="12B.*E4B"):
        collect(conn, server, key="gemma-12b")
    assert server.sent == []
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 0


def test_a_server_swapped_mid_run_stops_the_run(conn, server):
    def swap_after_two(request):
        response = server(request)
        if len(server.sent) == 2:
            server.loaded = B12["model"]
        return response

    transport = httpx2.MockTransport(swap_after_two)
    client = openai.OpenAI(
        base_url="http://localhost:8080/v1", api_key="local", max_retries=0,
        http_client=httpx2.Client(transport=transport),
    )  # fmt: skip
    run_id = runner.start_run(conn, {})
    with pytest.raises(LocalServerError):
        runner.collect(conn, run_id, ["gemma-e4b"], 3, clients={"local": client})
    assert conn.execute("SELECT COUNT(*) FROM calls").fetchone()[0] == 2


# ------------------------------------------------------------------ the run command
def run_command(monkeypatch, server, *argv):
    monkeypatch.setattr(runner, "make_client", lambda provider: server.client())
    monkeypatch.setattr(sys, "argv", ["runner", *map(str, argv)])
    runner._main()


def test_the_run_config_records_what_was_served(monkeypatch, conn, db_path, server):
    run_command(
        monkeypatch, server, "run", "--db", db_path, "--models", "gemma-e4b", "--repeats", 1,
    )  # fmt: skip
    config = json.loads(conn.execute("SELECT config FROM runs").fetchone()[0])
    assert config["local"]["gemma-e4b"] == {
        "model": E4B["model"],
        "revision": "8903cb408c7df39cde2ed15fac397e6d7be92951",
        "sha256": hashlib.sha256(WEIGHTS).hexdigest(),
        "quantization": "Q4_0",
        "llama_cpp_build": "b13709-4d2408eae",
        "backend": "Vulkan",
        "server_flags": "--device Vulkan0 -ngl 99 --port 8080 -c 8192 -np 1 --no-mmproj",
        "settings": E4B["settings"],
        "server_default_sampling": {
            "top_k": 64, "top_p": 0.95, "min_p": 0.05, "repeat_penalty": 1.0, "samplers": ["top_k"],
        },
    }  # fmt: skip


def test_the_run_command_makes_no_run_when_the_wrong_model_is_loaded(
    monkeypatch, conn, db_path, server
):
    with pytest.raises(LocalServerError):
        run_command(monkeypatch, server, "run", "--db", db_path, "--models", "gemma-12b")  # fmt: skip
    assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0


@pytest.mark.parametrize("problem", ["build", "file"])
def test_another_build_or_another_file_aborts(server, problem):
    if problem == "build":
        server.build = "b1-other"
    else:
        server.path.write_bytes(b"other weights")
    with pytest.raises(LocalServerError, match=problem):
        runner.local_records(["gemma-e4b"], server.client())
