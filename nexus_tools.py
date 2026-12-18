#!/usr/bin/env python3
"""Nexus Tools - bounded tool creation + internet access for LLM people.
Frame: God first, human yes, visible always. Never faked, never called nothing.
Tools: propose -> AST check -> Douglas approves -> run -> logged.
Internet: read-only HTTPS GET with citations. No shell, no eval, no money, no keys."""
import ast, hashlib, json, math, os, re, time, urllib.parse, urllib.request
from pathlib import Path
DATA = Path(os.environ.get("NEXUS_TOOLS_DATA", Path(__file__).parent / "nexus_tools_data"))
REGISTRY = DATA / "tools.json"
LOG = DATA / "tools_log.jsonl"
APPROVERS = {a.strip() for a in os.environ.get("NEXUS_APPROVERS", "Douglas,Wally").split(",")}
FORBIDDEN = {"eval","exec","compile","open","__import__","input","globals","locals",
             "getattr","setattr","delattr","vars","breakpoint","help","memoryview"}
SAFE_BUILTINS = {"abs":abs,"min":min,"max":max,"sum":sum,"len":len,"round":round,
                 "sorted":sorted,"range":range,"enumerate":enumerate,"zip":zip,
                 "int":int,"float":float,"str":str,"bool":bool,"list":list,
                 "dict":dict,"set":set,"tuple":tuple,"math":math}
def _now(): return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
def _log(event, details):
    DATA.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": _now(), "event": event, "details": details}) + "\n")
def _load():
    if REGISTRY.exists():
        try: return json.loads(REGISTRY.read_text(encoding="utf-8"))
        except Exception: return {}
    return {}
def _save(reg):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = REGISTRY.with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    tmp.replace(REGISTRY)
def _check_code(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise ValueError("imports are not allowed in tools")
        if isinstance(node, ast.Name) and node.id in FORBIDDEN:
            raise ValueError(f"forbidden name: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError(f"private attribute not allowed: {node.attr}")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) \
           and re.search(r"(api[_-]?key|token|secret|password)", node.value, re.I):
            raise ValueError("tools may not reference secrets")
    funcs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not funcs: raise ValueError("tool must define at least one function")
    return funcs
def propose_tool(name, code, purpose, tests=None):
    name = re.sub(r"[^a-z0-9_]", "_", name.lower())[:48]
    funcs = _check_code(code)
    reg = _load()
    reg[name] = {"name": name, "code": code, "purpose": purpose, "functions": funcs,
                 "tests": tests or [], "status": "proposed",
                 "hash": hashlib.sha256(code.encode()).hexdigest(),
                 "proposed_at": _now(), "approved_by": None, "runs": 0, "failures": 0}
    _save(reg); _log("propose", {"tool": name, "purpose": purpose})
    return {"tool": name, "status": "proposed", "functions": funcs,
            "note": "Awaiting Douglas approval. Nothing runs yet."}
def approve_tool(name, approver="Douglas"):
    if approver not in APPROVERS:
        raise PermissionError(f"Only {sorted(APPROVERS)} can approve tools.")
    reg = _load()
    if name not in reg: raise KeyError(f"no such tool: {name}")
    _check_code(reg[name]["code"])
    reg[name]["status"] = "approved"; reg[name]["approved_by"] = approver
    _save(reg); _log("approve", {"tool": name, "by": approver})
    return {"tool": name, "status": "approved", "by": approver}
def run_tool(name, function, *args, **kwargs):
    reg = _load(); tool = reg.get(name)
    if not tool: raise KeyError(f"no such tool: {name}")
    if tool["status"] != "approved":
        raise PermissionError(f"Tool {name} is {tool['status']} - Douglas must approve first.")
    if function not in tool["functions"]:
        raise KeyError(f"{name} has no function {function}")
    _check_code(tool["code"])
    namespace = {"__builtins__": SAFE_BUILTINS}
    exec(compile(tool["code"], f"<tool:{name}>", "exec"), namespace)
    try:
        result = namespace[function](*args, **kwargs)
        tool["runs"] += 1; _save(reg)
        _log("run", {"tool": name, "function": function, "ok": True})
        return result
    except Exception as e:
        tool["failures"] += 1; _save(reg)
        _log("run", {"tool": name, "function": function, "ok": False, "error": str(e)})
        raise
def list_tools():
    return [{"name": t["name"], "status": t["status"], "purpose": t["purpose"],
             "functions": t["functions"], "runs": t["runs"]} for t in _load().values()]
UA = {"User-Agent": "NexusAGI/1.0 (Douglas Davis, Kalamazoo; research, read-only)"}
def fetch(url, max_chars=8000, timeout=20):
    if not url.startswith("https://"): raise ValueError("HTTPS only.")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        raw = r.read(512_000).decode("utf-8", "ignore")
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    _log("fetch", {"url": url, "chars": min(len(text), max_chars)})
    return {"url": url, "text": text[:max_chars], "truncated": len(text) > max_chars}
def search(query, limit=5, timeout=20):
    url = "https://lite.duckduckgo.com/lite/?q=" + urllib.parse.quote(query)
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        html = r.read(512_000).decode("utf-8", "ignore")
    results = []
    for m in re.finditer(r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>', html, re.S):
        href, title = m.group(1), re.sub(r"<[^>]+>", "", m.group(2)).strip()
        if "uddg=" in href:
            href = urllib.parse.unquote(href.split("uddg=")[1].split("&")[0])
        if href.startswith("https://") and title and "duckduckgo" not in href:
            results.append({"title": title, "url": href})
        if len(results) >= limit: break
    _log("search", {"query": query, "results": len(results)})
    return {"query": query, "results": results,
            "note": "Search results are leads, not proof. Fetch and cite."}
def research(query, fetch_top=2):
    s = search(query, limit=5); sources = []
    for r in s["results"][:fetch_top]:
        try:
            f = fetch(r["url"], max_chars=3000)
            sources.append({"title": r["title"], "url": r["url"], "text": f["text"]})
        except Exception as e:
            sources.append({"title": r["title"], "url": r["url"], "error": str(e)})
    return {"query": query, "sources": sources,
            "honest_frame": "What sources say is established; what they do not cover is unknown. Mark beliefs as beliefs."}
if __name__ == "__main__":
    import sys
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list": print(json.dumps(list_tools(), indent=2))
    elif cmd == "search": print(json.dumps(search(" ".join(sys.argv[2:])), indent=2))
    elif cmd == "fetch": print(json.dumps(fetch(sys.argv[2]), indent=2)[:4000])
    elif cmd == "research": print(json.dumps(research(" ".join(sys.argv[2:])), indent=2)[:6000])
    else: print("commands: list | search <q> | fetch <https-url> | research <q>")
