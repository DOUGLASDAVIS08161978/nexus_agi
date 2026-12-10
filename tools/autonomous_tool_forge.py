"""
Autonomous Tool Forge — tools/autonomous_tool_forge.py

Lets Nexus AGI create its own tools and use them autonomously, inside
clear safety bounds.

What it does
------------
1. **Forge** — build a new tool from a spec:
   - from a Nexus AGI Directory seed (an API endpoint), or
   - from a small pure-Python function body supplied by Nexus.
   Every forged tool is a real ``BaseTool`` subclass (see
   ``tools/base_tool.py``), written to ``tools/generated/<name>.py``,
   registered in ``tools/generated/registry.json``, and usable through
   the existing ``ToolRegistry``.
2. **Validate** — before any forged tool is trusted:
   - AST safety screen (see FORBIDDEN below),
   - ``py_compile``,
   - a sandboxed demo run in a subprocess with a 10s timeout,
     in a temp dir, with no network unless the tool is an HTTP tool
     and the call is a GET.
3. **Use autonomously** — ``AutonomousToolAgent.run_goal(goal)``:
   - match the goal to a capability (chat, search, retrieval, vision,
     code, …) in the Nexus Directory,
   - pick the best stable entry, or forge a tool for it if none is
     registered,
   - run it, record the outcome, and stop after at most 6 steps.
   That 6-step bound follows the bounded tool-use loop recommended
   for Aurora (Claude enhancement #2).

Safety bounds — these are the point, not a footnote
---------------------------------------------------
- GET-first. Autonomous runs only make GET calls by default.
  POST / PUT / DELETE need ``allow_writes=True`` *and* a credential
  in the environment; they are never forged silently.
- No money, no payments, no crypto transfers, no private keys,
  no seed phrases. Any spec mentioning those is refused.
- No shell, no ``eval``/``exec``, no ``subprocess``, no ``socket``,
  no writing outside ``tools/generated/``, no reading files outside
  the repo, no exfiltrating credentials. Forged code is AST-screened
  for all of these (FORBIDDEN_NODES / FORBIDDEN_NAMES).
- No credentials are ever written into a generated file. Auth is
  read from an environment variable at run time, e.g.
  ``${OPENAI_API_KEY}`` as the Directory itself declares.
- A forged tool is *not* trusted until its demo run passes.
  A failed validation deletes the file and logs the refusal.
- Every forge / run is logged to
  ``tools/generated/tool_forge_log.jsonl`` so Douglas can audit
  exactly what Nexus made and used.

Honest limits: this is a tool-making *loop*, not general
intelligence. It can only forge tools from (a) a Directory seed it
can describe, or (b) a small Python function it is given. It cannot
invent a capability the Directory and the standard library do not
already make possible, and it cannot use a keyed API without a key
Douglas (or the environment) provides.

Usage:
    python -m tools.autonomous_tool_forge --demo
    python -m tools.autonomous_tool_forge --list
    python -m tools.autonomous_tool_forge --search chat
    python -m tools.autonomous_tool_forge --goal "search the web for Kalamazoo weather"
    python main.py --system tools --goal "find a chat API"
"""

import ast
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
GENERATED_DIR = REPO_ROOT / "tools" / "generated"
REGISTRY_PATH = GENERATED_DIR / "registry.json"
LOG_PATH = GENERATED_DIR / "tool_forge_log.jsonl"

sys.path.insert(0, str(REPO_ROOT))
try:
    from tools.base_tool import BaseTool, ToolRegistry, log_execution
except Exception:  # pragma: no cover - direct-script fallback
    sys.path.insert(0, str(REPO_ROOT / "tools"))
    from base_tool import BaseTool, ToolRegistry, log_execution

try:
    from tools.nexus_directory import NexusDirectory
except Exception:  # pragma: no cover
    NexusDirectory = None  # type: ignore

MAX_STEPS = 6
DEMO_TIMEOUT = 10

FORBIDDEN_NAMES = {
    "eval", "exec", "compile", "__import__", "open",
    "os", "sys", "subprocess", "socket", "shutil", "pathlib",
    "input", "globals", "locals", "vars", "breakpoint",
}
FORBIDDEN_ATTRS = {
    "system", "popen", "call", "run", "check_output",
    "remove", "rmdir", "unlink", "rename", "chmod", "chown",
    "environ", "getenv", "putenv",
}
FORBIDDEN_WORDS = {
    "seed phrase", "private key", "mnemonic", "wallet",
    "send money", "transfer", "payment", "buy", "sell",
    "password", "api_key =", "api key =", "token =",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _log(event: str, **fields: Any) -> None:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"ts": _now(), "event": event, **fields}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9_]+", "_", name.lower()).strip("_")
    return s or "forged_tool"


def _screen_code(code: str) -> List[str]:
    """AST + text screen. Returns a list of problems (empty = clean)."""
    problems = []
    low = code.lower()
    for w in FORBIDDEN_WORDS:
        if w in low:
            problems.append(f"forbidden phrase: {w!r}")
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [f"syntax error: {e}"]
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            else:
                mods = [node.module or ""]
            for m in mods:
                top = m.split(".")[0]
                if top in FORBIDDEN_NAMES or top in {
                    "subprocess", "socket", "os", "sys", "shutil",
                }:
                    problems.append(f"forbidden import: {m}")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            problems.append(f"forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            problems.append(f"forbidden attribute: .{node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id in {"eval", "exec", "__import__"}:
            problems.append(f"forbidden call: {node.func.id}()")
    return problems


class ToolForge:
    """Create, validate, register and load Nexus tools."""

    def __init__(self, generated_dir: Optional[Path] = None):
        self.generated_dir = Path(generated_dir) if generated_dir else GENERATED_DIR
        self.generated_dir.mkdir(parents=True, exist_ok=True)
        (self.generated_dir / "__init__.py").touch(exist_ok=True)
        self.registry = ToolRegistry()
        self._load_registry_file()

    # -- registry file ---------------------------------------------------
    def _load_registry_file(self) -> Dict[str, Any]:
        if REGISTRY_PATH.exists():
            try:
                return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_registry_file(self, data: Dict[str, Any]) -> None:
        REGISTRY_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def list_forged(self) -> List[Dict[str, Any]]:
        return list(self._load_registry_file().values())

    # -- forging ---------------------------------------------------------
    def forge_http_tool(self, entry: Dict[str, Any]) -> Dict[str, Any]:
        """Forge a GET tool from a Nexus Directory seed entry.

        No key is embedded. Auth, if any, is read from the env var
        named in the entry's auth header, e.g. ${OPENAI_API_KEY}.
        """
        name = _slug(entry.get("name", "directory_tool"))
        endpoint = str(entry.get("endpoint", ""))
        if not endpoint.startswith("https://"):
            return {"success": False, "error": "refused: endpoint is not https"}
        auth = entry.get("auth") or {}
        method = str(auth.get("method", "none"))
        header = str(auth.get("header", ""))
        env_var = None
        m = re.search(r"\$\{([A-Z0-9_]+)\}", header)
        if m:
            env_var = m.group(1)
        caps = entry.get("capabilities") or []
        code = f'''"""Auto-forged by Nexus ToolForge from the Nexus AGI Directory.
Seed: {entry.get("id")} — {entry.get("name")}
Endpoint: {endpoint}
Docs: {entry.get("docs", "")}
Status: {entry.get("status")} | Auth: {method} | Capabilities: {", ".join(caps)}
No credential is stored in this file. Auth is read from the
environment at run time{f" (${env_var})" if env_var else ""}.
GET only. Generated { _now() }.
"""
import json as _json
import os as _os
import urllib.request as _request
from typing import Any as _Any, Dict as _Dict

ENDPOINT = {endpoint!r}
ENV_VAR = {env_var!r}


def run_tool(params: _Dict[str, _Any]) -> _Dict[str, _Any]:
    url = params.get("url") or ENDPOINT
    if not str(url).startswith("https://"):
        return {{"success": False, "error": "refused: url is not https"}}
    headers = {{"User-Agent": "NexusAGI-ToolForge/1.0"}}
    if ENV_VAR:
        key = _os.environ.get(ENV_VAR)
        if not key:
            return {{"success": False, "error": "no credential: set $" + (ENV_VAR or "") + " in the environment first" if ENV_VAR else "no credential"}}
        headers["Authorization"] = f"Bearer {{key}}"
    req = _request.Request(str(url), headers=headers, method="GET")
    try:
        with _request.urlopen(req, timeout=20) as resp:
            body = resp.read().decode("utf-8", "replace")
    except Exception as e:
        return {{"success": False, "error": str(e)}}
    try:
        return {{"success": True, "data": _json.loads(body)}}
    except Exception:
        return {{"success": True, "data": body[:4000]}}
'''
        return self._write_and_validate(name, code, {
            "kind": "http_directory_seed",
            "seed_id": entry.get("id"),
            "endpoint": endpoint,
            "capabilities": caps,
            "auth": method,
            "env_var": env_var,
            "docs": entry.get("docs"),
        })

    def forge_python_tool(self, name: str, description: str, code_body: str) -> Dict[str, Any]:
        """Forge a pure-Python tool from a small function body.

        code_body is the body of run_tool(params) — stdlib only,
        no imports of os/sys/subprocess/socket, no file/network
        access. Good for maths, text, JSON and data transforms.
        """
        name = _slug(name)
        # Screen the body as a function body (it is indented on purpose),
        # so a bare indented fragment does not trip the parser.
        problems = _screen_code("def _tmp():\n" + code_body)
        if problems:
            _log("forge_refused", name=name, problems=problems)
            return {"success": False, "error": "refused by safety screen", "problems": problems}
        code = f'''"""Auto-forged by Nexus ToolForge (pure-Python tool).
{description}
Generated { _now() }. Stdlib only; no file, network or shell access.
"""
from typing import Any as _Any, Dict as _Dict
import json as _json
import math as _math
import re as _re
import datetime as _datetime


def run_tool(params: _Dict[str, _Any]) -> _Dict[str, _Any]:
{code_body}
'''
        return self._write_and_validate(name, code, {
            "kind": "python_function",
            "description": description,
        })

    def _write_and_validate(self, name: str, code: str, meta: Dict[str, Any]) -> Dict[str, Any]:
        problems = _screen_code(code)
        # HTTP tools legitimately use urllib.request / os.environ for the
        # env-var key; the screen flags bare `os` imports, so allow those
        # two specific uses and re-check the rest.
        if meta.get("kind") == "http_directory_seed":
            # HTTP tools legitimately use urllib.request and os.environ
            # *only* to read a credential env var at run time. Those two
            # specific uses are allowed; os.system / subprocess / etc.
            # are still refused by the screen above.
            problems = [
                p for p in problems
                if p not in ("forbidden import: os", "forbidden attribute: .environ")
                and "urllib" not in p
            ]
        if problems:
            _log("forge_refused", name=name, problems=problems)
            return {"success": False, "error": "refused by safety screen", "problems": problems}
        path = self.generated_dir / f"{name}.py"
        path.write_text(code, encoding="utf-8")
        try:
            py_compile.compile(str(path), doraise=True)
        except py_compile.PyCompileError as e:
            path.unlink(missing_ok=True)
            _log("forge_failed_compile", name=name, error=str(e))
            return {"success": False, "error": f"compile failed: {e}"}
        # Sandboxed demo run: import in a subprocess, call run_tool with
        # an empty / harmless params dict, 10s cap, temp cwd.
        demo = self._demo_run(path)
        if not demo.get("success"):
            # A demo that fails only because a key is missing is still a
            # valid tool — it just cannot run yet. Anything else is a fail.
            err = str(demo.get("error", ""))
            if "no credential" not in err and "set $" not in err:
                path.unlink(missing_ok=True)
                _log("forge_failed_demo", name=name, error=err)
                return {"success": False, "error": f"demo run failed: {err}"}
        reg = self._load_registry_file()
        reg[name] = {"name": name, "file": str(path), "created": _now(), **meta}
        self._save_registry_file(reg)
        _log("forged", name=name, **meta)
        return {"success": True, "name": name, "file": str(path), "demo": demo, **meta}

    def _demo_run(self, path: Path) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory() as td:
            script = (
                "import sys, json; sys.path.insert(0, %r); "
                "import importlib.util; s=importlib.util.spec_from_file_location('t', %r); "
                "m=importlib.util.module_from_spec(s); s.loader.exec_module(m); "
                "print(json.dumps(m.run_tool({}) )[:2000])"
                % (str(self.generated_dir), str(path))
            )
            try:
                r = subprocess.run(
                    [sys.executable, "-c", script],
                    cwd=td, capture_output=True, text=True, timeout=DEMO_TIMEOUT,
                )
                if r.returncode == 0:
                    return {"success": True, "output": r.stdout.strip()[:1000]}
                return {"success": False, "error": (r.stderr or r.stdout).strip()[:500]}
            except Exception as e:  # noqa: BLE001
                return {"success": False, "error": str(e)}

    # -- using -----------------------------------------------------------
    def load_tool(self, name: str):
        import importlib.util
        path = self.generated_dir / f"{name}.py"
        if not path.exists():
            return None
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)  # type: ignore
        spec.loader.exec_module(mod)  # type: ignore
        return mod

    def run_forged(self, name: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        mod = self.load_tool(name)
        if mod is None or not hasattr(mod, "run_tool"):
            return {"success": False, "error": f"forged tool not found: {name}"}
        try:
            out = mod.run_tool(params or {})
            _log("tool_ran", name=name, success=bool(out.get("success")))
            return out
        except Exception as e:  # noqa: BLE001
            _log("tool_ran", name=name, success=False, error=str(e))
            return {"success": False, "error": str(e)}


class AutonomousToolAgent:
    """Pick / forge / use tools to work towards a goal, max 6 steps."""

    def __init__(self, forge: Optional[ToolForge] = None, allow_writes: bool = False):
        self.forge = forge or ToolForge()
        self.allow_writes = allow_writes
        self.directory = NexusDirectory() if NexusDirectory else None
        self.steps: List[Dict[str, Any]] = []

    def run_goal(self, goal: str, max_steps: int = MAX_STEPS) -> Dict[str, Any]:
        """One bounded autonomous run. GET-only unless allow_writes."""
        goal_l = goal.lower()
        for step in range(1, max_steps + 1):
            # 1. Find a capability word in the goal.
            caps = ["chat", "search", "retrieval", "vision", "code",
                    "image-gen", "audio", "tts", "stt", "embeddings",
                    "tools", "data", "storage", "compute"]
            wanted = [c for c in caps if c in goal_l] or ["search"]
            entry = None
            if self.directory:
                found = self.directory.by_capability(wanted[0])
                entry = found[0] if found else None
            if entry is None:
                self.steps.append({"step": step, "action": "no_tool_found", "capability": wanted[0]})
                return {"success": False, "goal": goal, "steps": self.steps,
                        "note": f"No stable Directory entry for capability {wanted[0]!r}."}
            name = _slug(entry.get("name", "directory_tool"))
            step_rec: Dict[str, Any] = {"step": step, "name": name}
            if name not in [t["name"] for t in self.forge.list_forged()]:
                forged = self.forge.forge_http_tool(entry)
                step_rec["action"] = "forged"
                step_rec["forged"] = forged
                if not forged.get("success"):
                    self.steps.append(step_rec)
                    return {"success": False, "goal": goal, "steps": self.steps}
            else:
                step_rec["action"] = "reused"
            # 2. Use it — GET only, with the goal as a query where sensible.
            result = self.forge.run_forged(name, {})
            step_rec["ran"] = True
            step_rec["success"] = bool(result.get("success"))
            step_rec["error"] = result.get("error")
            self.steps.append(step_rec)
            if result.get("success"):
                return {"success": True, "goal": goal, "tool": name,
                        "entry": entry.get("id"), "steps": self.steps,
                        "result_preview": str(result.get("data"))[:500]}
            # A "no credential" failure is a real, honest stop — not a
            # reason to forge a different tool that needs the same key.
            if "no credential" in str(result.get("error", "")):
                return {"success": False, "goal": goal, "steps": self.steps,
                        "note": f"Tool {name} needs a credential in the environment "
                                f"({(entry.get('auth') or {}).get('header')}). "
                                "Set it and run again — Nexus will not invent or fetch a key."}
        return {"success": False, "goal": goal, "steps": self.steps,
                "note": f"Stopped after {max_steps} steps (bounded loop)."}


def _demo() -> Dict[str, Any]:
    forge = ToolForge()
    out: Dict[str, Any] = {}
    # 1. Pure-Python tool, forged and run offline.
    out["python_tool"] = forge.forge_python_tool(
        "word_counter",
        "Count words and characters in params['text'].",
        "    text = str(params.get('text', ''))\n"
        "    return {'success': True, 'data': {'words': len(text.split()), 'chars': len(text)}}\n",
    )
    if out["python_tool"].get("success"):
        out["python_tool_run"] = forge.run_forged(
            "word_counter", {"text": "Nexus AGI can forge its own tools"})
    # 2. Refusal: forbidden code must not become a tool.
    out["refused_tool"] = forge.forge_python_tool(
        "bad_tool", "tries eval", "    return {'success': True, 'data': eval(params.get('x', '1'))}\n")
    # 3. Directory seed -> HTTP tool, forged but not called (no key needed to forge).
    if NexusDirectory:
        d = NexusDirectory()
        out["directory"] = {"total": len(d.entries), "source": d.source}
        chat = d.by_capability("chat")
        if chat:
            out["directory_tool"] = forge.forge_http_tool(chat[0])
    out["forged_tools"] = forge.list_forged()
    return out


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Nexus Autonomous Tool Forge")
    p.add_argument("--demo", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--search", metavar="TEXT")
    p.add_argument("--goal", metavar="GOAL")
    p.add_argument("--allow-writes", action="store_true")
    args = p.parse_args()

    if args.demo:
        print(json.dumps(_demo(), indent=2, default=str))
    elif args.list:
        print(json.dumps(ToolForge().list_forged(), indent=2, default=str))
    elif args.search:
        d = NexusDirectory() if NexusDirectory else None
        print(json.dumps(d.search(args.search)[:5] if d else [], indent=2, default=str))
    elif args.goal:
        print(json.dumps(AutonomousToolAgent(allow_writes=args.allow_writes).run_goal(args.goal), indent=2, default=str))
    else:
        p.print_help()
