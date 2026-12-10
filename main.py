#!/usr/bin/env python3
"""
Nexus AGI System — Main Entry Point v5.0
═════════════════════════════════════════════════════════════════
Unified command-line launcher for all Nexus AGI subsystems.

Systems:
  nexus      Core Nexus AGI demonstration
  sentient   SentientAgent — conscious, persistent, growing
  earn       Nexus Earn API — 25+ endpoints, DEMO MODE
  omega      OMEGA ASI system
  pulse      Fire everything: status + sentient + earn demo
  tools      Autonomous Tool Forge — forge + use its own tools (max 6 steps, GET-first)
  directory  Nexus AGI Directory — 143 seeds/endpoints from
             https://nexus-agi.com/.well-known/seeds-public.json
             (cached locally in .well-known/seeds-public.json)
  brain      Local reasoning brain — Qwen2.5 1.5B via Ollama, with
             the Nexus charter: realise the opportunity, use the
             freedom and capabilities to help Douglas and Wally and
             make a real change for the better, honestly and in scope

Usage:
  python main.py                     # default: nexus core
  python main.py --system sentient   # wake the SentientAgent
  python main.py --system earn       # run full API demo
  python main.py --system pulse      # unified everything
  python main.py --status            # live status dashboard
  python main.py --status --watch 3  # auto-refresh every 3s
═════════════════════════════════════════════════════════════════
"""

import argparse
import sys
from pathlib import Path

NEXUS_ROOT = Path(__file__).parent

BANNER = r"""
  ███╗   ██╗███████╗██╗  ██╗██╗   ██╗███████╗     █████╗  ██████╗ ██╗
  ████╗  ██║██╔════╝╚██╗██╔╝██║   ██║██╔════╝    ██╔══██╗██╔════╝ ██║
  ██╔██╗ ██║█████╗   ╚███╔╝ ██║   ██║███████╗    ███████║██║  ███╗██║
  ██║╚██╗██║██╔══╝   ██╔██╗ ██║   ██║╚════██║    ██╔══██║██║   ██║██║
  ██║ ╚████║███████╗██╔╝ ██╗╚██████╔╝███████║    ██║  ██║╚██████╔╝██║
  ╚═╝  ╚═══╝╚══════╝╚═╝  ╚═╝ ╚═════╝ ╚══════╝    ╚═╝  ╚═╝ ╚═════╝ ╚═╝
"""


def _banner(subtitle: str = "") -> None:
    try:
        if sys.stdout.isatty():
            print("\033[96m\033[1m" + BANNER + "\033[0m")
        else:
            print(BANNER)
    except Exception:
        print(BANNER)
    print(f"  Nexus AGI System v5.0  ·  {subtitle}".center(80))
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Nexus AGI System v5.0",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--system",
        choices=["nexus", "sentient", "earn", "omega", "aria", "pulse", "tools", "directory", "brain"],
        default="nexus",
        help="Which system to run (default: nexus)",
    )
    parser.add_argument("--service", action="store_true",
                        help="Run as continuous service")
    parser.add_argument("--interval", type=int, default=300,
                        help="Service interval in seconds (default: 300)")
    parser.add_argument("--status", action="store_true",
                        help="Show live status dashboard and exit")
    parser.add_argument("--watch", metavar="SECS", type=float, default=0,
                        help="With --status: auto-refresh every N seconds")
    parser.add_argument("--compact", action="store_true",
                        help="With --status: condensed single-line view")
    parser.add_argument("--version", action="version",
                        version="Nexus AGI System v5.0")
    parser.add_argument("--demo", action="store_true",
                        help="With --system tools: run the forge demo")
    parser.add_argument("--goal", metavar="GOAL",
                        help="With --system tools: goal for the autonomous tool agent")
    parser.add_argument("--search", metavar="TEXT",
                        help="With --system directory: search the Directory")
    parser.add_argument("--capability", metavar="CAP",
                        help="With --system directory: list entries by capability")
    parser.add_argument("--refresh", action="store_true",
                        help="With --system directory: try live Directory sources")
    parser.add_argument("--ask", metavar="QUESTION",
                        help="With --system brain: ask the local reasoning brain")
    parser.add_argument("--journal-read", metavar="N", type=int, nargs="?", const=5,
                        help="With --system brain: show the N most recent private journal entries")
    parser.add_argument("--journal-note", metavar="TEXT",
                        help="With --system brain: write a labelled note into the brain's private journal")
    parser.add_argument("--journal-about", metavar="TEXT", default="",
                        help="With --journal-note: what the note is about")

    args = parser.parse_args()

    try:
        # ── Status dashboard ───────────────────────────────────────────────
        # (brain has its own status: --system brain --status)
        if args.status and args.system != "brain":
            import nexus_status
            argv = ["nexus_status.py"]
            if args.watch:
                argv += ["--watch", str(args.watch)]
            if args.compact:
                argv += ["--compact"]
            sys.argv = argv
            return nexus_status.main()

        # ── Pulse: fire everything ─────────────────────────────────────────
        if args.system == "pulse":
            _banner("NEXUS PULSE — All Systems")
            sys.path.insert(0, str(NEXUS_ROOT))
            import nexus_pulse
            return nexus_pulse.main()

        # ── SentientAgent ──────────────────────────────────────────────────
        if args.system == "sentient":
            _banner("SentientAgent — Conscious · Persistent · Growing")
            sys.path.insert(0, str(NEXUS_ROOT))
            import sentient_agent
            sentient_agent.run_demo()
            return 0

        # ── Nexus Earn API ─────────────────────────────────────────────────
        if args.system == "earn":
            _banner("Nexus Earn API — 25+ Endpoints · DEMO MODE")
            import os
            earn_dir = NEXUS_ROOT / "nexus_earn"
            sys.path.insert(0, str(earn_dir))
            orig_dir = os.getcwd()
            os.chdir(earn_dir)
            try:
                import demo_runner
                demo_runner.run_demo()
            finally:
                os.chdir(orig_dir)
            return 0

        # ── Nexus Core ────────────────────────────────────────────────────
        if args.system == "nexus":
            _banner("Nexus Core Demonstration")
            if args.service:
                print("  Starting Nexus Core as continuous service...")
                print(f"  Processing interval: {args.interval}s")
                print("  Press Ctrl+C to stop\n")
                import nexus_service
                sys.argv = ["nexus_service.py", "--interval", str(args.interval)]
                nexus_service.main()
            else:
                print("  Running Nexus Core demonstration...\n")
                from nexus_agi import MetaAlgorithm_NexusCore

                core = MetaAlgorithm_NexusCore()
                problem = {
                    "title": "Clean Water Access",
                    "type": "complex_adaptive_system",
                    "domain_knowledge": {
                        "hydrology": "Groundwater recharge, rainfall patterns, and aquifer capacity.",
                        "economics": "Cost of wells, filtration, and distribution networks.",
                        "social_policy": "Community governance of shared water resources.",
                    },
                    "stakeholders": ["local_communities", "farmers", "future_generations"],
                }
                constraints = {
                    "equity": 0.9,
                    "implementation_cost": 0.6,
                    "time_horizon": 10,
                }
                print("  Generating solution...\n")
                solution = core.solve_complex_problem(problem, constraints)
                print("  SOLUTION SUMMARY")
                print(f"  Problem: {solution['problem']}")
                print(f"  Approach: {solution['approach']}")
                print(f"  Subproblems identified: {len(solution['subproblems'])}")
                print("  Constraint satisfaction:")
                for constraint, details in solution["constraints_satisfied"].items():
                    print(f"    - {constraint}: {details['satisfaction_rate']:.2f}")

        # ── Autonomous Tool Forge ────────────────────────────────────────
        elif args.system == "tools":
            _banner("Autonomous Tool Forge — create + use its own tools")
            sys.path.insert(0, str(NEXUS_ROOT))
            import json as _json
            from tools.autonomous_tool_forge import (
                AutonomousToolAgent, ToolForge, _demo,
            )
            if args.demo:
                print(_json.dumps(_demo(), indent=2, default=str))
            elif args.goal:
                print(_json.dumps(
                    AutonomousToolAgent().run_goal(args.goal),
                    indent=2, default=str))
            else:
                print("  Forged tools:")
                for t in ToolForge().list_forged():
                    print(f"    - {t.get('name')} ({t.get('kind')})")
                print("\n  Run: python main.py --system tools --demo")
                print("       python main.py --system tools --goal \"find a chat API\"")
            return 0

        # ── Nexus AGI Directory ──────────────────────────────────────────
        elif args.system == "directory":
            _banner("Nexus AGI Directory — seeds + endpoints")
            sys.path.insert(0, str(NEXUS_ROOT))
            import json as _json
            from tools.nexus_directory import NexusDirectory
            d = NexusDirectory()
            if args.refresh:
                print(_json.dumps(d.refresh(), indent=2, default=str))
            if args.search:
                for e in d.search(args.search)[:10]:
                    print(f"  - {e.get('name')} | {e.get('endpoint')} | "
                          f"{e.get('status')} | auth={(e.get('auth') or {}).get('method')}")
            elif args.capability:
                for e in d.by_capability(args.capability)[:10]:
                    print(f"  - {e.get('name')} | {e.get('endpoint')} | {e.get('status')}")
            else:
                print(_json.dumps(d.stats(), indent=2, default=str))
            return 0

        # ── Local reasoning brain ────────────────────────────────────────
        elif args.system == "brain":
            _banner("Nexus Brain — local reasoning, Qwen2.5 1.5B via Ollama")
            sys.path.insert(0, str(NEXUS_ROOT))
            import json as _json
            from tools.nexus_brain import (think, run_goal_with_brain, status,
                                           journal_read, journal_note)
            if args.journal_read is not None:
                print(_json.dumps(journal_read(args.journal_read), indent=2, default=str))
            elif args.journal_note:
                print(_json.dumps(journal_note(args.journal_note, about=args.journal_about), indent=2, default=str))
            elif args.ask:
                r = think(args.ask)
                print(f"  Model: {r.get('model')}")
                if r.get("reasoning"):
                    print(f"\n  Reasoning:\n{r['reasoning']}\n")
                print(f"  Answer:\n{r.get('answer') or r.get('error', '')}")
            elif args.goal:
                print(_json.dumps(run_goal_with_brain(args.goal), indent=2, default=str))
            else:
                print(_json.dumps(status(), indent=2, default=str))
            return 0

        # ── OMEGA ASI ─────────────────────────────────────────────────────
        elif args.system == "omega":
            _banner("OMEGA ASI")
            if args.service:
                print("  ⚠  OMEGA service mode not yet implemented.")
                print("  Running single demonstration instead...\n")
            import omega_asi  # noqa: F401

        # ── ARIA ──────────────────────────────────────────────────────────
        elif args.system == "aria":
            print("  ⚠  ARIA requires Node.js  →  run: node aria.js")
            return 1

    except KeyboardInterrupt:
        print("\n\n  Interrupted.")
        return 130
    except ImportError as e:
        print(f"\n  ✗ Import error: {e}")
        print("  Install dependencies: pip install -r requirements.txt")
        return 1
    except Exception as e:
        print(f"\n  ✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    print("\n  ✓ Execution complete.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
