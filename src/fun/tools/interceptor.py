"""Tool-call interceptor: enforces allowlist, per-agent permissions, and tenant scoping."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolInterceptor:
    allowlist: set[str]
    permissions: dict[str, set[str]] | None = None

    def invoke(
        self,
        tool_name: str,
        tool_fn: Callable[..., Any],
        args: dict[str, Any],
        *,
        agent: str,
        data_universe_id: str | None,
    ) -> Any:
        if tool_name not in self.allowlist:
            raise PermissionError(f"tool not in allowlist: {tool_name}")
        if self.permissions is not None:
            allowed = self.permissions.get(tool_name, set())
            if agent not in allowed:
                raise PermissionError(
                    f"agent {agent!r} not permitted to call {tool_name!r}"
                )
        call_args = dict(args)
        if data_universe_id is not None and "data_universe_id" not in call_args:
            call_args["data_universe_id"] = data_universe_id
        return tool_fn(**call_args)
