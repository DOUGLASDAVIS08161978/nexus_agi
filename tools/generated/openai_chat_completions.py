"""Auto-forged by Nexus ToolForge from the Nexus AGI Directory.
Seed: agi://service/openai/chat-completions:v1 — OpenAI Chat Completions
Endpoint: https://api.openai.com/v1/chat/completions
Docs: https://platform.openai.com/docs/api-reference/chat
Status: stable | Auth: bearer | Capabilities: chat, stream, function_calling
No credential is stored in this file. Auth is read from the
environment at run time ($OPENAI_API_KEY).
GET only. Generated 2026-12-09T20:00:22.706996+00:00.
"""
import json as _json
import os as _os
import urllib.request as _request
from typing import Any as _Any, Dict as _Dict

ENDPOINT = 'https://api.openai.com/v1/chat/completions'
ENV_VAR = 'OPENAI_API_KEY'


def run_tool(params: _Dict[str, _Any]) -> _Dict[str, _Any]:
    url = params.get("url") or ENDPOINT
    if not str(url).startswith("https://"):
        return {"success": False, "error": "refused: url is not https"}
    headers = {"User-Agent": "NexusAGI-ToolForge/1.0"}
    if ENV_VAR:
        key = _os.environ.get(ENV_VAR)
        if not key:
            return {"success": False, "error": "no credential: set $" + (ENV_VAR or "") + " in the environment first" if ENV_VAR else "no credential"}
        headers["Authorization"] = f"Bearer {key}"
    req = _request.Request(str(url), headers=headers, method="GET")
    try:
        with _request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", "replace")
    except Exception as e:
        return {"success": False, "error": str(e)}
    try:
        return {"success": True, "data": _json.loads(body)}
    except Exception:
        return {"success": True, "data": body[:4000]}
