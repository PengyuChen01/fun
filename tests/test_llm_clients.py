from __future__ import annotations

import sys
import types
from unittest.mock import AsyncMock, MagicMock

import pytest

from fun.llm_clients.factory import LLMClientFactory


def _install_fake_module(name: str, module: types.ModuleType) -> None:
    sys.modules[name] = module
    # Also set parent attrs for dotted names.
    if "." in name:
        parent_name, child = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name)
        if parent is not None:
            setattr(parent, child, module)


@pytest.fixture
def fake_anthropic(monkeypatch):
    mod = types.ModuleType("anthropic")
    block = MagicMock()
    block.text = "hi from claude"
    resp = MagicMock()
    resp.content = [block]
    client = MagicMock()
    client.messages.create = AsyncMock(return_value=resp)
    mod.AsyncAnthropic = MagicMock(return_value=client)
    _install_fake_module("anthropic", mod)
    yield client


@pytest.fixture
def fake_gemini(monkeypatch):
    google = types.ModuleType("google")
    genai = types.ModuleType("google.generativeai")
    resp = MagicMock()
    resp.text = "hi from gemini"
    model = MagicMock()
    model.generate_content_async = AsyncMock(return_value=resp)
    genai.GenerativeModel = MagicMock(return_value=model)
    genai.configure = MagicMock()
    google.generativeai = genai
    _install_fake_module("google", google)
    _install_fake_module("google.generativeai", genai)
    yield model


@pytest.fixture
def fake_openai(monkeypatch):
    mod = types.ModuleType("openai")
    choice = MagicMock()
    choice.message.content = "hi from azure"
    resp = MagicMock()
    resp.choices = [choice]
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=resp)
    mod.AsyncAzureOpenAI = MagicMock(return_value=client)
    _install_fake_module("openai", mod)
    yield client


@pytest.mark.asyncio
async def test_anthropic_smoke(fake_anthropic):
    client = LLMClientFactory.create(
        "anthropic", {"model": "claude-opus-4-6", "api_key": "x"}
    )
    out = await client.complete(
        [{"role": "system", "content": "be nice"}, {"role": "user", "content": "hi"}]
    )
    assert out == "hi from claude"
    fake_anthropic.messages.create.assert_awaited_once()


@pytest.mark.asyncio
async def test_gemini_smoke(fake_gemini):
    client = LLMClientFactory.create(
        "gemini", {"model": "gemini-1.5-pro", "api_key": "x"}
    )
    out = await client.complete([{"role": "user", "content": "hi"}])
    assert out == "hi from gemini"
    fake_gemini.generate_content_async.assert_awaited_once()


@pytest.mark.asyncio
async def test_azure_smoke(fake_openai):
    client = LLMClientFactory.create(
        "azure",
        {
            "model": "gpt-4o",
            "deployment": "gpt-4o",
            "api_key": "x",
            "azure_endpoint": "https://example.openai.azure.com",
        },
    )
    out = await client.complete([{"role": "user", "content": "hi"}])
    assert out == "hi from azure"
    fake_openai.chat.completions.create.assert_awaited_once()


def test_unknown_provider():
    with pytest.raises(ValueError):
        LLMClientFactory.create("nope", {"model": "x"})
