"""Self-hosted models behind llama-server: is the right one loaded, what a run records, and call seeds."""

import hashlib
from pathlib import Path

LOCAL_HOST = "http://localhost:8080"
LLAMA_CPP_BUILD = "b13709-4d2408eae"
CONTEXT_TOKENS = 8192
SLOTS = 1
# The server does not report its backend or GPU flags, so these two are declared, not checked.
BACKEND = "Vulkan"
SERVER_FLAGS = (
    f"--device Vulkan0 -ngl 99 --port 8080 -c {CONTEXT_TOKENS} -np {SLOTS} --no-mmproj"
)
SAMPLING_KEYS = ("top_k", "top_p", "min_p", "repeat_penalty", "samplers")


class LocalServerError(RuntimeError):
    """llama-server is not serving what was asked for. The run must stop, not record a failed call."""


def call_seed(run_id, probe_id, repeat):
    """The same call always gets the same seed. 2**32 - 1 is left out: llama.cpp reads it as 'random'."""
    digest = hashlib.sha256(f"{run_id}:{probe_id}:{repeat}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**32 - 1)


def with_seed(config, run_id, probe_id, repeat):
    seed = call_seed(run_id, probe_id, repeat)
    return {**config, "settings": {**config["settings"], "seed": seed}}


def check_loaded(client, model):
    loaded = [entry.id for entry in client.models.list().data]
    if loaded != [model]:
        raise LocalServerError(f"asked for {model}, but llama-server has {loaded}")


def server_record(client, config):
    """Check the running server against what we expect, and return what goes in the run config."""
    check_loaded(client, config["model"])
    props = client.get(f"{LOCAL_HOST}/props", cast_to=object)
    path = Path(props["model_path"])
    with path.open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
    expected = config["file"]
    checks = {
        "llama.cpp build": (props["build_info"], LLAMA_CPP_BUILD),
        "context size": (props["default_generation_settings"]["n_ctx"], CONTEXT_TOKENS),
        "slots": (props["total_slots"], SLOTS),
        "quantization": (props["model_ftype"], expected["quantization"]),
        "revision": (path.parent.name, expected["revision"]),
        "file sha256": (sha256, expected["sha256"]),
    }
    wrong = [
        f"{name} is {got}, expected {want}"
        for name, (got, want) in checks.items()
        if got != want
    ]
    if wrong:
        raise LocalServerError("; ".join(wrong))
    sampling = props["default_generation_settings"]["params"]
    return {
        "model": config["model"],
        **expected,
        "llama_cpp_build": LLAMA_CPP_BUILD,
        "backend": BACKEND,
        "server_flags": SERVER_FLAGS,
        "settings": config["settings"],
        "server_default_sampling": {key: sampling.get(key) for key in SAMPLING_KEYS},
    }
