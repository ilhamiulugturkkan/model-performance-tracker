# All models' configs to evaluate

# Self-hosted Gemma: thinking off, and temperature 1.0 because at 0 every reply is identical.
GEMMA_SETTINGS = {
    "max_tokens": 4096,
    "temperature": 1.0,
    "chat_template_kwargs": {"enable_thinking": False},
}

MODELS = {
    "haiku": {
        "provider": "anthropic",
        "model": "claude-haiku-5-5",
        "settings": {"max_tokens": 4096},
    },
    "sonnet": {
        "provider": "anthropic",
        "model": "claude-sonnet-5-5",
        "settings": {"max_tokens": 4096},
    },
    "luna": {
        "provider": "openai",
        "model": "gpt-6-luna",
        "settings": {"max_tokens": 4096, "temperature": 0, "reasoning_effort": "none"},
    },
    "terra": {
        "provider": "openai",
        "model": "gpt-6.1-terra",
        "settings": {"max_tokens": 4096, "temperature": 0, "reasoning_effort": "none"},
    },
    "sol": {
        "provider": "openai",
        "model": "gpt-6-sol",
        "settings": {"max_tokens": 4096, "temperature": 0, "reasoning_effort": "none"},
    },
    "gemma-e4b": {
        "provider": "local",
        "model": "ggml-org/gemma-4-E4B-it-GGUF:Q4_0",
        "settings": GEMMA_SETTINGS,
        "file": {
            "revision": "8903cb408c7df39cde2ed15fac397e6d7be92951",
            "sha256": "a555b900214b477d8880e7832e0b8925e139b0159640036b09fe472b6f2097f2",
            "quantization": "Q4_0",
        },
    },
    "gemma-12b": {
        "provider": "local",
        "model": "ggml-org/gemma-4-12B-it-GGUF:Q4_0",
        "settings": GEMMA_SETTINGS,
        "file": {
            "revision": "501d13dba70e3c02b1b12c78fd9e6b08ad413960",
            "sha256": "3712b9bd32cae83a22f67ee7a4466d8d7a4f21646ac8a07d19bf9418e8767a70",
            "quantization": "Q4_0",
        },
    },
}

# What runs when no model is named, which is what the scheduled service does. Local models are never in it.
DEFAULT_MODELS = sorted(k for k, c in MODELS.items() if c["provider"] != "local")


def parameters_record(config):
    """What goes in calls.parameters: the settings, plus anything that was NOT settable."""
    record = dict(config["settings"])
    if "temperature" not in record:
        record["temperature"] = "provider default (not settable)"
    return record
