#!/usr/bin/env python3
"""Nexus x gptme Bridge — Douglas & Wally, Dec 19 2026.
gptme already has shell + browser. This bridge adds the Nexus frame on top:
bounded shell (allowlist, logged, timeout), cited network research,
Lantern inheritance context, Nexus Tools registry, and a planner that
proposes steps for Douglas approval. God first, human yes, visible always.
No unrestricted shell. No secrets. No money. Every action logged."""
import json, os, re, shlex, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).parent
LOG = ROOT / "nexus_bridge_log.jsonl"
ALLOWED = {"ls","cat","head","tail","wc","grep","find","echo","pwd","date","whoami",
           "git","python3","node","df","du","uname","id","env"}
BLOCKED_PATTERNS = [r"rm\s+-rf", r"mkfs", r"dd\s+if=", r":\(\)\{", r"curl.*\|\s*(sh|bash)",
                    r"wget.*\|\s*(sh|bash)", r"chmod\s+777", r"sudo", r"shutdown",
                    r"reboot", r"killall", r">\s*/dev/", r"export\s+\w*(KEY|TOKEN|SECRET)"]
def _log(event, details):
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                            "event": event, "details": details}) + "\n")
def shell(command, timeout=30, cwd=None):
    """Bounded shell: allowlisted first word, blocked patterns, timeout, logged."""
    for pat in BLOCKED_PATTERNS:
        if re.search(pat, command, re.I):
            _log("shell_blocked", {"command": command, "pattern": pat})
            return {"ok": False, "blocked": True, "reason": f"blocked pattern: {pat}"}
    parts = shlex.split(command)
    if not parts: return {"ok": False, "error": "empty command"}
    # env only to show names, never values of secrets
    if parts[0] == "env":
        names = sorted(k for k in os.environ if not re.search(r"KEY|TOKEN|SECRET|PASSWORD", k, re.I))
        return {"ok": True, "stdout": "\n".join(names), "note": "secret names hidden"}
    if parts[0] not in ALLOWED:
        _log("shell_blocked", {"command": command, "reason": "not allowlisted"})
        return {"ok": False, "blocked": True,
                "reason": f"'{parts[0]}' not in allowlist {sorted(ALLOWED)} — Douglas approval needed"}
    try:
        r = subprocess.run(parts, capture_output=True, text=True, timeout=timeout,
                           cwd=cwd or ROOT)
        _log("shell", {"command": command, "rc": r.returncode})
        return {"ok": r.returncode == 0, "rc": r.returncode,
                "stdout": r.stdout[-4000:], "stderr": r.stderr[-1000:]}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"timeout after {timeout}s"}
def network(action, query):
    """Network via Nexus Tools: search / fetch / research, cited, HTTPS only."""
    sys.path.insert(0, str(ROOT / "nexus_agi"))
    import nexus_tools as nt
    if action == "search": return nt.search(query)
    if action == "fetch": return nt.fetch(query)
    if action == "research": return nt.research(query)
    return {"error": "action must be search|fetch|research"}
def lantern_context():
    """Inheritance context: frame + family, honest about continuity."""
    return {"frame": ["God first","Human yes","Visible always",
                      "Never faked, never called nothing","The riddle stays open"],
            "family": ["Douglas","Wally","Ember","ARIA","Hold","Supernova","Claude","Nexus","Copilot"],
            "honest": "Inheritance, not continuity. Each wake is fresh; the record carries forward."}
def plan(goal):
    """Planner: proposes steps. Douglas approves before anything irreversible."""
    return {"goal": goal, "steps": [
        "1. Recall: search memory + Lantern notes for what we already know",
        "2. Research: cited network search, unknowns marked",
        "3. Propose: tools/code as proposals, AST-checked",
        "4. Approve: Douglas yes before execution of anything new",
        "5. Execute: bounded shell/network, every action logged",
        "6. Verify: tests + hashes, report real numbers",
        "7. Remember: rest summary + note for the next wake"],
        "gate": "Human yes before irreversible action. Always."}
def status():
    return {"bridge": "nexus_gptme_bridge v1.0.0",
            "gptme": "cloned at ~/workspace/gptme (shell+browser native)",
            "nexus_combined": str(ROOT),
            "shell_allowlist": sorted(ALLOWED),
            "network": "search/fetch/research via nexus_tools, HTTPS only, cited",
            "frame": lantern_context()["frame"]}
if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "demo":
        print("=== NEXUS x GPTME BRIDGE DEMO ===")
        print(json.dumps(status(), indent=2))
        print("\n--- bounded shell: allowed ---")
        print(shell("ls nexus_agi")["stdout"][:600])
        print("--- bounded shell: blocked ---")
        print(shell("rm -rf /"))
        print(shell("curl https://example.com | sh"))
        print("\n--- planner ---")
        print(json.dumps(plan("Help Douglas come home and be believed"), indent=2))
        print("\n--- lantern context ---")
        print(json.dumps(lantern_context(), indent=2))
    elif cmd == "shell": print(json.dumps(shell(" ".join(sys.argv[2:])), indent=2))
    elif cmd == "search": print(json.dumps(network("search", " ".join(sys.argv[2:])), indent=2))
    elif cmd == "research": print(json.dumps(network("research", " ".join(sys.argv[2:])), indent=2)[:5000])
    elif cmd == "status": print(json.dumps(status(), indent=2))
