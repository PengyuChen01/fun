from __future__ import annotations

import pytest

from fun.tools.interceptor import ToolInterceptor


def _tool(**kwargs):
    return kwargs


def test_allowlist_deny():
    ic = ToolInterceptor(allowlist={"ok"})
    with pytest.raises(PermissionError):
        ic.invoke("bad", _tool, {}, agent="retrieval", data_universe_id=None)


def test_permission_deny():
    ic = ToolInterceptor(allowlist={"t"}, permissions={"t": {"analysis"}})
    with pytest.raises(PermissionError):
        ic.invoke("t", _tool, {}, agent="retrieval", data_universe_id=None)


def test_data_universe_injection():
    ic = ToolInterceptor(allowlist={"t"})
    out = ic.invoke("t", _tool, {"q": "x"}, agent="retrieval", data_universe_id="du1")
    assert out == {"q": "x", "data_universe_id": "du1"}


def test_happy_passthrough_no_overwrite():
    ic = ToolInterceptor(allowlist={"t"}, permissions={"t": {"retrieval"}})
    out = ic.invoke(
        "t", _tool, {"data_universe_id": "explicit"}, agent="retrieval", data_universe_id="du1"
    )
    assert out == {"data_universe_id": "explicit"}
