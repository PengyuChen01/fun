import asyncio
import os
from unittest.mock import MagicMock

import pytest

from fun.infrastructure.observability import (
    BlobArtifactUploader,
    get_uploader,
    traceable,
)


def test_traceable_sync_noop(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    @traceable(name="t")
    def add(a, b):
        return a + b

    assert add(2, 3) == 5
    assert add.__name__ == "add"


def test_traceable_async_noop(monkeypatch):
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)

    @traceable(name="t")
    async def aadd(a, b):
        return a + b

    assert asyncio.run(aadd(2, 3)) == 5
    assert aadd.__name__ == "aadd"


def test_blob_uploader_str_encoding():
    client = MagicMock()
    up = BlobArtifactUploader(client, container="art")
    uri = up.upload_artifact("foo.json", '{"a":1}')
    assert uri == "blob://art/foo.json"
    name, data = client.upload_blob.call_args[0]
    assert name == "foo.json"
    assert data == b'{"a":1}'
    assert isinstance(data, bytes)


def test_blob_uploader_bytes_passthrough():
    client = MagicMock()
    up = BlobArtifactUploader(client)
    uri = up.upload_artifact("x.bin", b"\x00\x01")
    assert uri == "blob://artifacts/x.bin"
    client.upload_blob.assert_called_once_with("x.bin", b"\x00\x01")


def test_get_uploader_none_when_env_unset(monkeypatch):
    monkeypatch.delenv("BLOB_STORAGE_CONN", raising=False)
    assert get_uploader() is None
