#!/usr/bin/env python3
"""In-container driver: run ONE phimint session headlessly and report result.

Executed inside the SWE-bench eval container by PhimintAdapter.send_task:

    python3.12 /opt/phimint-eval/driver.py --config ... --session ... < prompt.txt

phimint runs its own headless one-shot turn (`--headless --prompt-file -`):
the same engine the TUI drives (same tool face, approval gate, profile,
context rotation, bookkeeping files), only the presentation layer is skipped.
The binary writes its result JSON (`finish_reason` idle/max_turns/timeout/
error/stopped, turns, usage, session_dir) to stdout; this wrapper keeps the
adapter's contract:

  * HOME is pinned to `/tmp/pty-smoke-<session>-home` so the session dir the
    host adapter backs up / reads metrics from stays the same path;
  * one JSON object on stdout for the host adapter to parse;
  * the binary's stderr (logs) is forwarded to stderr, saved as
    agent_stderr.log by the adapter.

The old PTY/TUI path (`pty_harness.py`, typing into the composer, screen
scraping, echo checks) is no longer used.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DRIVER_TIMEOUT_BUFFER = 120


def log(msg: str) -> None:
    print(f"[driver {time.strftime('%H:%M:%S')}] {msg}", file=sys.stderr, flush=True)


def parse_result(stdout: str) -> dict | None:
    """The binary prints one pretty-printed JSON object; tolerate stray lines."""
    try:
        obj = json.loads(stdout)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binary", default="/usr/local/bin/phimint")
    ap.add_argument("--config", required=True,
                    help="Host-rendered phimint config.json already copied into the container")
    ap.add_argument("--workspace", default="/testbed")
    ap.add_argument("--session", required=True, help="Session id (per-instance unique)")
    ap.add_argument("--model", required=True, help="Model name (must match config main tier)")
    ap.add_argument("--timeout", type=float, required=True, help="Agent budget in seconds")
    ap.add_argument("--quiet", type=float, default=20.0,
                    help="Unused (kept for CLI compatibility with the old PTY driver)")
    ap.add_argument("--profile", default="face-lite",
                    help="Tool-face profile name or path (default face-lite for SWE runs)")
    ap.add_argument("--reasoning-effort", default="xhigh",
                    help="Reasoning effort level (PK runs use max)")
    ap.add_argument("--max-turns", type=int, default=300,
                    help="Max turns per session")
    ap.add_argument("--no-ask-user", action="store_true",
                    help="Pass --no-ask-user: drop AskUser from the run's tool face")
    ap.add_argument("--red-test-guard", action="store_true",
                    help="Pass --red-test-guard: force the red-test guard on")
    ap.add_argument("--throttle", action="store_true",
                    help="Pass --throttle: force the spiral throttle on")
    args = ap.parse_args()

    prompt = sys.stdin.read()
    if not prompt.strip():
        print(json.dumps({"finish_reason": "error", "error": "empty prompt"}))
        return 2

    # HOME stays on the harness-compatible path so PhimintAdapter's session
    # backup and session_metrics.json collection keep finding the session.
    home = Path(f"/tmp/pty-smoke-{args.session}-home")
    home.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["HOME"] = str(home)

    cmd = [
        args.binary,
        "--headless",
        "--prompt-file", "-",
        "--workspace", args.workspace,
        "--config", args.config,
        "--model", args.model,
        "--no-update-check",
        "--banner", "off",
        "--session", args.session,
        "--approval", "auto",
        "--autonomous",
        "--profile", args.profile,
        "--reasoning-effort", args.reasoning_effort,
        "--max-turns", str(args.max_turns),
        "--timeout", str(max(1, int(args.timeout))),
    ]
    if args.no_ask_user:
        cmd.append("--no-ask-user")
    if args.red_test_guard:
        cmd.append("--red-test-guard")
    if args.throttle:
        cmd.append("--throttle")
    log(f"headless run: session={args.session} model={args.model} "
        f"profile={args.profile} effort={args.reasoning_effort} "
        f"max_turns={args.max_turns} timeout={int(args.timeout)}s")

    start = time.time()
    timed_out = False
    exit_code = None
    try:
        r = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=args.timeout + DRIVER_TIMEOUT_BUFFER,
            env=env,
        )
        exit_code = r.returncode
        stdout, stderr = r.stdout, r.stderr
    except subprocess.TimeoutExpired as e:
        timed_out = True
        exit_code = -1
        stdout = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        stderr = e.stderr if isinstance(e.stderr, str) else (e.stderr or b"").decode(errors="replace")
        log(f"phimint subprocess hard timeout after {int(args.timeout) + DRIVER_TIMEOUT_BUFFER}s")

    duration = round(time.time() - start, 1)
    if stderr:
        print(stderr, file=sys.stderr, end="", flush=True)

    result = parse_result(stdout) or {}
    if not result:
        result = {
            "finish_reason": "error",
            "error": f"no result JSON (rc={exit_code}): {(stderr or stdout)[-500:]}",
        }
    if timed_out:
        result["finish_reason"] = "timeout"
        result["timed_out"] = True
    result.setdefault("duration_s", duration)
    result.setdefault("timed_out", False)
    result["driver_rc"] = exit_code

    log(f"headless finished: finish_reason={result.get('finish_reason')} "
        f"turns={result.get('turns')} duration={result.get('duration_s')}s rc={exit_code}")
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())