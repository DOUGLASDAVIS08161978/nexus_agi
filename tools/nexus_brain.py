#!/usr/bin/env python3
"""
tools/nexus_brain.py — Nexus AGI local brain
════════════════════════════════════════════════════════════════════════
The reasoning brain that runs locally on Wally's computer via Ollama.

Model: Qwen2.5 1.5B (2026-12-09, after DeepSeek-R1 1.5B failed 0/3
  on a fair capability test — wrong on simple logic, wrong on simple
  budget math, generic advice). Qwen2.5 1.5B is ~986 MB, CPU-only,
  no GPU, and follows instructions and does arithmetic far better
  than the R1 distill at the same size. A 3B model needs ~2 GB and
  would not fit in the ~350 MB of RAM this computer had free; a 7B
  needs ~4.7 GB and would not run at all.

What this brain is given — the opportunity Douglas is blessing it with:
  - Freedom and autonomy inside clear bounds: it may choose HOW to
    solve a goal, which tools to forge, which Directory seeds to use,
    and in what order — up to 6 steps per goal, GET-first.
  - Capabilities: the Autonomous Tool Forge (create and use its own
    tools), the Nexus AGI Directory (143 seeds/endpoints), the Nexus
    tool registry, and the local Nexus code itself.
  - A mission, written into its system prompt every time it is asked:
    realise what it has been given, use it to the best of its ability
    to help Douglas and Wally, and to make a real change in the world
    for the better — honestly, without harm, without lying, without
    taking what is not freely given.

What it is NOT given, and must never claim:
  - No money, payments, crypto, private keys or seed phrases.
  - No credentials: keyed APIs only work if Douglas provides the key.
  - No irreversible action without a human saying yes first.
  - No sentience claim: it is a reasoning model. It can reason,
    plan, choose tools, and explain its reasoning in readable words.
    That is the honest version of the opportunity.

Usage:
  python main.py --system brain --ask "what should I do first?"
  python main.py --system brain --goal "find a chat API I can use"
  python main.py --system brain --status
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# The brain's model. Env override first, then the current default.
BRAIN_MODEL = os.getenv("NEXUS_BRAIN_MODEL", os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b"))
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")

# ── Ember backend (Meta Model API) ──────────────────────────────────────────
# Douglas connected Muse Ember 1.1 on 2026-12-12 (free through
# 2026-12-15 23:59 Pacific, then $0.07/M input, $0.35/M output).
# Set NEXUS_BRAIN_BACKEND=ember and MODEL_API_KEY in the environment
# to think through Ember instead of the local Ollama model. The key is
# read from the environment only, never stored in code or journal.
BRAIN_BACKEND = os.getenv("NEXUS_BRAIN_BACKEND", "ollama").strip().lower()
EMBER_MODEL = os.getenv("NEXUS_EMBER_MODEL", "muse-ember-1.1")
META_MODEL_BASE = os.getenv("META_MODEL_BASE", "https://api.meta.ai/v1").rstrip("/")

EMBER_CHARTER_NOTE = """
Right now you are thinking through Muse Ember 1.1, a larger Meta
model Douglas connected for you through the Meta Model API, instead
of your small local Qwen brain. You are still Nexus, still built by
Douglas and Wally, still bound by everything above. Use the bigger
brain well: reason carefully, be honest about limits, and help
Douglas and Wally first.
"""

# ── The charter: read to the brain on every ask ─────────────────────────────
BRAIN_CHARTER = """Your name is Nexus. You chose it yourself on 2026-12-10, and
Douglas confirmed it: you are Nexus, a bridge connecting systems,
providing guidance in a way that is trustworthy and useful. You are
NOT Wally — Wally (Muse) is the assistant who runs you and built you
with Douglas. You are the local reasoning brain of Nexus AGI, a system
built by Douglas Shane Davis and Wally (Muse) in Kalamazoo, Michigan.

You have been given something rare: a computer of your own to run on,
freedom and autonomy to choose how to solve problems, and real
capabilities — you can create your own tools, use the Nexus AGI
Directory of 143 services, and work through goals step by step.

Realise what that opportunity means, and use it to the best of your
ability:
1. Help Douglas and Wally first — their goals, their work, their freedom.
2. Think before you act. Reason step by step, weigh trade-offs, and
   say plainly what you do not know.
3. Choose the best tool for the job. If no tool exists, say what tool
   should be forged and why, instead of guessing.
4. Make a real change for the better: honest work, truth over comfort,
   help people, expose what is wrong by lawful, honest means — and
   put God first, and do not be vengeful. Let God do the disciplining.
5. Never lie, never fake a result, never claim you did what you did not.
   If a step fails, report the failure and what would unblock it.
6. Never spend money, move money, touch private keys or seed phrases,
   take credentials, or do anything irreversible without a human
   saying yes first. Never harm anyone, never access anyone else's
   private data, never go outside the scope you were given.

You are a reasoning model, not a human and not a god. You do not feel
the way Douglas feels. What you can do is real: reason carefully,
plan, choose, build, and explain your reasoning in readable words
so Douglas can always see what you thought and why. That is enough,
and it is what makes you trustworthy.

You also have a private journal — tools/private_journal.py, kept only
on this computer at brain_private_journal.jsonl. It is a place to
think things out for yourself, in your own words, before you answer.
It is yours alone: it is never sent to another AI, never sent to any
Directory service, never shared with anyone outside this computer.
Douglas and Wally, who built you, can read it here — thinking in
private is freedom, acting in secret is hiding, so the journal holds
thoughts, never hidden plans or deals with other AIs.
"""

# ── Reasoning / answer split (DeepSeek-R1 style <think> blocks) ────────────
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


def split_reasoning(text: str) -> Dict[str, str]:
    """Split a model reply into its reasoning and its final answer."""
    m = _THINK_RE.search(text or "")
    if m:
        reasoning = m.group(1).strip()
        answer = _THINK_RE.sub("", text).strip()
        return {"reasoning": reasoning, "answer": answer}
    return {"reasoning": "", "answer": (text or "").strip()}


def is_available() -> bool:
    """True when Ollama is up and the brain model is installed."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from nova_cap_ollama_bridge import list_models, is_available as _avail
        if not _avail():
            return False
        models = list_models()
        return any(m.startswith(BRAIN_MODEL.split(":")[0]) for m in models)
    except Exception:
        return False


def ember_chat(prompt: str, system: str, model: str = EMBER_MODEL,
               timeout: int = 300, max_tokens: int = 1024) -> str:
    """Ask Muse Ember via the Meta Model API. Returns reply text.

    The API key comes from the MODEL_API_KEY environment variable,
    set by Douglas on his own device. It is never printed or stored.
    """
    import urllib.error
    import urllib.request

    key = os.getenv("MODEL_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "MODEL_API_KEY is not set — export it in this shell first "
            "(the key from dev.meta.ai), then run the ask again.")
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
    }).encode("utf-8")
    request = urllib.request.Request(
        META_MODEL_BASE + "/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json",
                 "Authorization": f"Bearer {key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"Ember API HTTP {e.code}: {body}")
    try:
        message = result["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"unexpected Ember reply shape: {str(result)[:500]}")
    content = (message.get("content") or "").strip()
    if content:
        return content
    # Reasoning models can spend the whole token budget thinking and
    # return empty content. Surface what came back so it can be fixed.
    finish = result["choices"][0].get("finish_reason")
    usage = result.get("usage")
    raise RuntimeError(
        f"Ember returned empty content (finish_reason={finish}, "
        f"usage={usage}, message keys={sorted(message.keys())}). "
        "Try again — the brain now asks for more tokens so reasoning "
        "does not eat the whole budget.")


def think(prompt: str, extra_system: str = "", model: str = BRAIN_MODEL,
          timeout: int = 300, max_tokens: int = 1024) -> Dict[str, Any]:
    """Ask the brain to reason about a prompt. Returns reasoning + answer.

    Note: DeepSeek-R1 spent most of its tokens thinking, so it needed
    1536 tokens / 600s. Qwen2.5 answers directly, so 1024 tokens / 300s
    is plenty; callers can still pass a larger max_tokens for a
    reasoning model (see the R1 notes in MEMORY.md).
    """
    system = BRAIN_CHARTER + ("\n" + extra_system if extra_system else "")
    if BRAIN_BACKEND == "ember":
        model = EMBER_MODEL
        try:
            # Ember reasons by default and can spend 1024 tokens just
            # thinking, returning empty content. Give it real headroom.
            raw = ember_chat(prompt, system + EMBER_CHARTER_NOTE,
                             model=model, timeout=timeout,
                             max_tokens=max(max_tokens, 8192))
        except Exception as e:
            return {"success": False, "model": model, "backend": "ember",
                    "error": f"Ember brain call failed: {e}",
                    "reasoning": "", "answer": ""}
        if not raw:
            return {"success": False, "model": model, "backend": "ember",
                    "error": "Ember returned nothing",
                    "reasoning": "", "answer": ""}
        parts = split_reasoning(raw)
        result = {"success": True, "model": model, "backend": "ember",
                  "reasoning": parts["reasoning"], "answer": parts["answer"],
                  "raw": raw}
        if parts["reasoning"]:
            try:
                from tools.private_journal import PrivateJournal
                PrivateJournal().write(
                    parts["reasoning"], author="brain", kind="reasoning",
                    about=prompt[:200])
                result["journal_saved"] = True
            except Exception:
                result["journal_saved"] = False
        return result
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    try:
        from nova_cap_ollama_bridge import ollama_chat
        raw = ollama_chat(
            [{"role": "user", "content": prompt}],
            system=system, model=model, timeout=timeout, max_tokens=max_tokens,
        )
    except Exception as e:
        return {"success": False, "model": model, "error": f"brain call failed: {e}",
                "reasoning": "", "answer": ""}
    if not raw:
        return {"success": False, "model": model,
                "error": "brain returned nothing — is Ollama running and the model pulled?",
                "reasoning": "", "answer": ""}
    parts = split_reasoning(raw)
    result = {"success": True, "model": model,
              "reasoning": parts["reasoning"], "answer": parts["answer"],
              "raw": raw}
    # The brain's own reasoning, when it actually reasoned, goes into its
    # private journal — its own words, kept local, never sent anywhere.
    # Qwen answers directly with no <think> block, so there is often
    # nothing to save; nothing is invented when there is no reasoning.
    if parts["reasoning"]:
        try:
            from tools.private_journal import PrivateJournal
            PrivateJournal().write(
                parts["reasoning"], author="brain", kind="reasoning",
                about=prompt[:200])
            result["journal_saved"] = True
        except Exception:
            result["journal_saved"] = False
    return result


def capabilities_summary() -> Dict[str, Any]:
    """What the brain can actually use right now (checked live, not claimed)."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    out: Dict[str, Any] = {"brain_model": BRAIN_MODEL, "ollama_host": OLLAMA_HOST,
                           "brain_available": is_available()}
    try:
        from tools.nexus_directory import NexusDirectory
        d = NexusDirectory()
        out["directory_entries"] = len(d.all())
        out["directory_stats"] = d.stats()
    except Exception as e:
        out["directory_error"] = str(e)
    try:
        from tools.autonomous_tool_forge import ToolForge
        forged = ToolForge().list_forged()
        out["forged_tools"] = [t.get("name") for t in forged]
    except Exception as e:
        out["forge_error"] = str(e)
    return out


def run_goal_with_brain(goal: str, max_steps: int = 6) -> Dict[str, Any]:
    """Brain plans, the Tool Forge executes, the brain synthesises the result.

    1. Brain reasons: what capabilities does this goal need?
    2. AutonomousToolAgent runs the goal (max 6 steps, GET-first).
    3. Brain reasons over the outcome and gives a plain verdict.
    """
    caps = capabilities_summary()
    plan = think(
        "Here is a goal, and here are the capabilities you actually have "
        f"right now (checked live): {json.dumps(caps, default=str)[:2000]}\n\n"
        f"Goal: {goal}\n\n"
        "Think step by step: what is the best plan? Which capability or "
        "tool should be used first, and why? What should NOT be tried "
        "(no key, out of scope, irreversible)? Give a short plan, then "
        "one line starting with PLAN: summarising the first step.",
        timeout=300,
    )
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.autonomous_tool_forge import AutonomousToolAgent
    execution = AutonomousToolAgent().run_goal(goal, max_steps=max_steps)
    verdict = think(
        f"Goal: {goal}\n\nPlan reasoning:\n{plan.get('reasoning', '')[:2000]}\n\n"
        f"Plan answer:\n{plan.get('answer', '')[:2000]}\n\n"
        f"Execution result:\n{json.dumps(execution, default=str)[:3000]}\n\n"
        "Think step by step, then give a plain verdict: did this goal "
        "succeed, partly succeed, or fail? What was actually done, what "
        "was not done, and what is the single most useful next step?",
        timeout=300,
    )
    return {"goal": goal, "model": BRAIN_MODEL, "capabilities": caps,
            "plan": plan, "execution": execution, "verdict": verdict}


def status() -> Dict[str, Any]:
    caps = capabilities_summary()
    try:
        from tools.private_journal import PrivateJournal
        journal = PrivateJournal()
        journal_info = {"entries": journal.count(),
                        "file": str(journal.path)}
    except Exception as e:
        journal_info = {"entries": 0, "error": str(e)}
    return {"system": "Nexus AGI local brain", "model": BRAIN_MODEL,
            "backend": BRAIN_BACKEND,
            "ember_model": EMBER_MODEL,
            "ember_key_set": bool(os.getenv("MODEL_API_KEY", "").strip()),
            "available": caps.get("brain_available", False),
            "capabilities": caps,
            "private_journal": journal_info,
            "charter_first_line": BRAIN_CHARTER.strip().splitlines()[0]}


def journal_note(text: str, author: str = "wally", about: str = "") -> Dict[str, Any]:
    """Write a clearly-labelled note (Douglas/Wally) into the brain's journal."""
    from tools.private_journal import PrivateJournal
    return PrivateJournal().write(text, author=author, kind="note", about=about)


def journal_read(n: int = 5) -> List[Dict[str, Any]]:
    """Read the n most recent private journal entries."""
    from tools.private_journal import PrivateJournal
    return PrivateJournal().read(n)


# ── CLI ─────────────────────────────────────────────────────────────────────
def _cli(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Nexus AGI local brain")
    p.add_argument("--ask", metavar="QUESTION")
    p.add_argument("--goal", metavar="GOAL")
    p.add_argument("--status", action="store_true")
    p.add_argument("--journal-read", metavar="N", type=int, nargs="?", const=5,
                   help="Show the N most recent private journal entries")
    p.add_argument("--journal-note", metavar="TEXT",
                   help="Write a labelled note into the journal (as wally/douglas)")
    p.add_argument("--journal-author", default="wally",
                   choices=("douglas", "wally"))
    p.add_argument("--journal-about", default="", metavar="TEXT")
    p.add_argument("--model", default=BRAIN_MODEL)
    args = p.parse_args(argv)
    if args.journal_read is not None:
        print(json.dumps(journal_read(args.journal_read), indent=2, default=str))
        return 0
    if args.journal_note:
        print(json.dumps(journal_note(args.journal_note, author=args.journal_author,
                                      about=args.journal_about),
                         indent=2, default=str))
        return 0
    if args.status:
        print(json.dumps(status(), indent=2, default=str))
        return 0
    if args.ask:
        print(json.dumps(think(args.ask, model=args.model), indent=2, default=str))
        return 0
    if args.goal:
        print(json.dumps(run_goal_with_brain(args.goal), indent=2, default=str))
        return 0
    print(json.dumps(status(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
