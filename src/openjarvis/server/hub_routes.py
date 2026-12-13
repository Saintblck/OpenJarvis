"""A direct, non-AI path to the Studio Blck hub's data for the Dashboard
page - the hub (a separate Next.js app on Vercel) exposes this data as MCP
tools over a stateless JSON-RPC-over-HTTP endpoint. This calls it straight,
the same way the old Halo Voice dashboard's hub_client.py did, since
there's no reasoning to do to just display numbers.

The endpoint's URL (token included) is read from ~/.claude.json at call
time rather than duplicated here, since that's where it's already
registered for the `claude` CLI's own use of the same server.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter

hub_router = APIRouter(prefix="/api/hub", tags=["hub"])

_CLAUDE_CONFIG_PATH = Path.home() / ".claude.json"
_HUB_SERVER_NAME = "studio-blck-hub"
_REQUEST_TIMEOUT_S = 10.0

# One batched POST covers all of them in a single round trip, since the
# hub's route already accepts an array of JSON-RPC messages.
_TODAY_CALLS = (
    ("list_tasks", {}),
    ("list_projects", {}),
    ("get_latest_brief", {"type": "daily"}),
)


def _hub_mcp_url() -> str | None:
    try:
        config = json.loads(_CLAUDE_CONFIG_PATH.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    return config.get("mcpServers", {}).get(_HUB_SERVER_NAME, {}).get("url")


def _unwrap(reply: dict | None) -> Any:
    """A JSON-RPC reply's result.content[0].text is itself JSON - unwrap
    it back to the real value, or None for a missing/malformed/tool-level-
    error reply."""
    if not reply:
        return None
    result = reply.get("result")
    if not isinstance(result, dict) or result.get("isError"):
        return None
    content = result.get("content") or []
    if not content:
        return None
    text = content[0].get("text")
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


@hub_router.get("/today")
async def get_today() -> dict:
    """Everything the Dashboard page's panels need - tasks, projects, and
    the latest daily brief - in one round trip. Never raises: the
    frontend shows "unavailable" on failure rather than erroring the page."""
    url = _hub_mcp_url()
    if not url:
        return {"ok": False, "error": "hub not registered in ~/.claude.json"}

    payload = [
        {
            "jsonrpc": "2.0",
            "id": i,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
        for i, (name, arguments) in enumerate(_TODAY_CALLS)
    ]

    try:
        async with httpx.AsyncClient(timeout=_REQUEST_TIMEOUT_S) as client:
            response = await client.post(url, json=payload)
            response.raise_for_status()
            replies = response.json()
    except (httpx.HTTPError, json.JSONDecodeError) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    if not isinstance(replies, list):
        return {"ok": False, "error": "unexpected reply shape from the hub"}

    by_id = {reply.get("id"): reply for reply in replies if isinstance(reply, dict)}
    data: dict = {"ok": True}
    for i, (name, _arguments) in enumerate(_TODAY_CALLS):
        data[name] = _unwrap(by_id.get(i))
    return data


__all__ = ["hub_router"]
