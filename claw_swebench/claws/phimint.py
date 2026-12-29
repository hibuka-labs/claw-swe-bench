
import json
import logging
import os
import shutil
import subprocess
import time
from pathlib import Path

from claw_swebench.config import CLAW_CONFIGS_DIR, CLAW_PYTHON_HOME
from claw_swebench.claws.base import BaseClawAdapter, decode_output
from claw_swebench.secrets import render_config_dir
from claw_swebench.types import AgentResult

logger = logging.getLogger(__name__)

PHIMINT_BIN = os.environ.get("PHIMINT_BIN", "/usr/local/bin/phimint")
PHIMINT_EVAL_MOUNT = "/opt/phimint-eval"
CONTAINER_WORKSPACE_DIR = "/tmp/phimint-workspace"
CONTAINER_CONFIG_PATH = f"{CONTAINER_WORKSPACE_DIR}/config.json"
SUBPROCESS_TIMEOUT_BUFFER = 300


def _require_deepseek_api_key() -> str:
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is not set; export it before running."
        )
    return key


class PhimintAdapter(BaseClawAdapter):
    """phimint (hibuka-labs/phimint) — a TUI agent, driven over a PTY.

    The binary and a standalone Python are bind-mounted read-only into the
    eval container; `driver.py` boots phimint on a fresh PTY, submits the
    shared prompt, waits for the session to finish, and quits. The patch is
    still collected runner-side by the orchestrator (`git diff`), never
    agent-reported.
    """

    name = "phimint"

    def __init__(self, model: str, timeout: int, max_turns: int | None = None):
        super().__init__(model, timeout, max_turns)
        self.api_key = _require_deepseek_api_key()
        self.base_url = os.environ.get(
            "PHIMINT_BASE_URL", "https://api.deepseek.com/v1"
        ).strip().rstrip("/")
        # Defaults for the ${...} placeholders in config.json (the explicit
        # fixup below is authoritative either way).
        os.environ.setdefault("PHIMINT_BASE_URL", self.base_url)
        os.environ.setdefault("PHIMINT_PROTOCOL", "deepseek")
        os.environ.setdefault("PHIMINT_MODEL", model)
        self.config_dir = render_config_dir("phimint")
        self._sessions: dict[str, tuple[str, str]] = {}
        self._write_container_config()

    def _write_container_config(self) -> None:
        """Pin the rendered config to this run's model/key/base URL."""
        cfg_path = self.config_dir / "config.json"
        cfg = json.loads(cfg_path.read_text())
        cfg["base_url"] = self.base_url
        cfg["api_key"] = self.api_key
        cfg["protocol"] = os.environ.get("PHIMINT_PROTOCOL", "deepseek")
        cfg["main"] = self.model
        cfg["lite"] = self.model
        cfg["advanced"] = self.model
        cfg.setdefault("ui", {}).setdefault("tips", {}).setdefault("enabled", False)
        thr = os.environ.get("PHIMINT_THROTTLE", "").strip().lower()
        if thr in ("on", "off", "1", "0", "true", "false"):
            cfg.setdefault("agent", {})["throttle"] = {
                "enabled": thr in ("on", "1", "true"),
            }
        cfg_path.write_text(json.dumps(cfg, indent=2))

    def container_run_args(self, instance_id: str) -> list[str]:
        args = [
            "-v", f"{PHIMINT_BIN}:/usr/local/bin/phimint:ro",
        ]
        # The harness python is a Linux host path on the eval box; a local
        # Mac dev box has no such path, so the container's own python3 is
        # used there instead of bind-mounting a missing directory.
        if os.path.isdir(CLAW_PYTHON_HOME):
            args += ["-v", f"{CLAW_PYTHON_HOME}:{CLAW_PYTHON_HOME}:ro"]
        args += ["-v", f"{CLAW_CONFIGS_DIR / 'phimint'}:{PHIMINT_EVAL_MOUNT}:ro"]
        sp = os.environ.get("PHIMINT_SYS_PROMPT_FILE", "")
        if sp:
            args += ["-v", f"{sp}:/opt/phimint-sys-prompt.txt:ro"]
        return args

    def post_container_start(self, workspace) -> None:
        workspace.run_in_container(f"mkdir -p {CONTAINER_WORKSPACE_DIR}")
        ok = workspace.copy_to_container(
            str(self.config_dir / "config.json"), CONTAINER_CONFIG_PATH
        )
        if not ok:
            raise RuntimeError("Failed to copy phimint config into the container")

    @staticmethod
    def _session_container_path(session_id: str) -> str:
        # harness.World(tag) homes at /tmp/pty-smoke-<tag>-home with HOME set
        # there, so phimint records sessions under it.
        return f"/tmp/pty-smoke-{session_id}-home/.phimint/sessions/{session_id}"

    def send_task(
        self,
        prompt: str,
        agent_id: str,
        container_name: str,
        artifact_dir: Path | None = None,
        instance_id: str | None = None,
    ) -> AgentResult:
        if artifact_dir:
            artifact_dir.mkdir(parents=True, exist_ok=True)

        stdout_path = artifact_dir / "agent_stdout.log" if artifact_dir else None
        stderr_path = artifact_dir / "agent_stderr.log" if artifact_dir else None

        cmd = [
            "docker", "exec", "-i",
        ]
        if os.environ.get("PHIMINT_SYS_PROMPT_FILE", ""):
            cmd += ["-e", "PHIMINT_SYS_PROMPT_FILE=/opt/phimint-sys-prompt.txt"]
        py = f"{CLAW_PYTHON_HOME}/bin/python3.12" if os.path.isdir(CLAW_PYTHON_HOME) else "python3"
        cmd += [
            container_name,
            py,
            f"{PHIMINT_EVAL_MOUNT}/driver.py",
            "--config", CONTAINER_CONFIG_PATH,
            "--workspace", "/testbed",
            "--session", agent_id,
            "--model", self.model,
            "--timeout", str(self.timeout),
            "--profile", os.environ.get("PHIMINT_PROFILE", "face-lite"),
            "--reasoning-effort", os.environ.get("PHIMINT_REASONING_EFFORT", "xhigh"),
            "--max-turns", os.environ.get("PHIMINT_MAX_TURNS", "300"),
        ]
        if os.environ.get("PHIMINT_NO_ASK_USER", "").strip().lower() in ("1", "on", "true"):
            cmd.append("--no-ask-user")
        if os.environ.get("PHIMINT_RED_TEST_GUARD", "").strip().lower() in ("1", "on", "true"):
            cmd.append("--red-test-guard")
        if os.environ.get("PHIMINT_THROTTLE", "").strip().lower() in ("1", "on", "true"):
            cmd.append("--throttle")

        start_time = time.time()
        timed_out = False
        try:
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                timeout=self.timeout + SUBPROCESS_TIMEOUT_BUFFER,
            )
            exit_code = result.returncode
            stdout = result.stdout
            stderr = result.stderr
        except subprocess.TimeoutExpired as e:
            timed_out = True
            exit_code = -1
            stdout = decode_output(e.stdout)
            stderr = decode_output(e.stderr)
            logger.warning(
                "phimint driver timed out after %ds for %s",
                self.timeout + SUBPROCESS_TIMEOUT_BUFFER, instance_id,
            )

        duration = round(time.time() - start_time, 1)

        if stdout_path:
            stdout_path.write_text(stdout)
        if stderr_path:
            stderr_path.write_text(stderr)

        driver_result = _parse_driver_json(stdout)
        finish_reason = driver_result.get("finish_reason", "error")
        if timed_out:
            finish_reason = "timeout"
        elif finish_reason == "error" and exit_code != 0:
            finish_reason = "error"

        self._sessions[agent_id] = (container_name, self._session_container_path(agent_id))

        return AgentResult(
            success=finish_reason == "idle",
            timeout=timed_out or finish_reason == "timeout",
            exit_code=exit_code,
            finish_reason=finish_reason,
            stdout_path=stdout_path,
            stderr_path=stderr_path,
            session_id=agent_id,
            duration_seconds=driver_result.get("duration_s", duration),
            usage={},
        )

    def collect_usage(self, workspace, artifact_dir: Path) -> dict:
        """Best-effort token usage from the in-container session_metrics.json."""
        session_id = f"swe-{workspace.instance_id}".replace(".", "-")
        src = f"{self._session_container_path(session_id)}/session_metrics.json"
        dst = artifact_dir / "session_metrics.json"
        if not workspace.copy_from_container(src, str(dst)):
            return {}
        try:
            metrics = json.loads(dst.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        usage = {
            "input_tokens": metrics.get("total_input_tokens", 0),
            "output_tokens": metrics.get("total_output_tokens", 0),
            "thinking_tokens": metrics.get("total_thinking_tokens", 0),
            "estimated_cost": metrics.get("estimated_cost", 0.0),
            "total_turns": metrics.get("total_turns", 0),
            "total_tool_calls": metrics.get("total_tool_calls", 0),
        }
        return {k: v for k, v in usage.items() if v}

    def backup_session(self, agent_id: str, dest: Path) -> None:
        entry = self._sessions.pop(agent_id, None)
        if not entry:
            return
        container_name, session_path = entry
        target = dest / "session"
        # ISS-014: `docker cp` into an EXISTING dir nests the copy inside it,
        # leaving stale files from a previous run at the top level. Remove the
        # old backup first so `session/` always holds THIS run's logs.
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
        result = subprocess.run(
            ["docker", "cp", f"{container_name}:{session_path}", str(target)],
            capture_output=True,
        )
        if result.returncode != 0:
            logger.warning(
                "session backup failed for %s: %s",
                agent_id, result.stderr.decode(errors="replace").strip()[:200],
            )


def _parse_driver_json(stdout: str) -> dict:
    """The driver prints exactly one JSON object; tolerate stray lines."""
    for line in reversed((stdout or "").splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                continue
    return {}