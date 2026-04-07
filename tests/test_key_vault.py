from __future__ import annotations

import asyncio

import pytest

from fun.infrastructure.key_vault import KeyVault, get_key_vault, reset_key_vault


def _run(coro):
    return asyncio.get_event_loop().run_until_complete(coro) if False else asyncio.run(coro)


def test_prewarm_success_and_cached_get():
    async def fetch(name):
        return f"v-{name}"

    kv = KeyVault(fetch_secret=fetch)
    _run(kv.startup_prewarm(["a", "b"]))
    assert kv.get_secret("a") == "v-a"
    assert kv.get_secret("b") == "v-b"


def test_retry_then_success():
    calls = {"n": 0}

    async def flaky(name):
        calls["n"] += 1
        if calls["n"] < 3:
            raise RuntimeError("nope")
        return "ok"

    kv = KeyVault(fetch_secret=flaky, max_attempts=5, base_delay=0.0)
    _run(kv.startup_prewarm(["x"]))
    assert kv.get_secret("x") == "ok"
    assert calls["n"] == 3


def test_retry_exhausted_raises():
    async def always_fail(name):
        raise RuntimeError("boom")

    kv = KeyVault(fetch_secret=always_fail, max_attempts=2, base_delay=0.0)
    with pytest.raises(RuntimeError, match="boom"):
        _run(kv.startup_prewarm(["x"]))


def test_get_secret_missing_raises():
    kv = KeyVault()
    with pytest.raises(KeyError):
        kv.get_secret("nope")


def test_singleton_identity():
    reset_key_vault()
    a = get_key_vault()
    b = get_key_vault()
    assert a is b
    reset_key_vault()
    assert get_key_vault() is not a
