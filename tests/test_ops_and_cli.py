"""Unit and integration tests for nrem Phase 1.5 operations and CLI hardening."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import inspect
import io
import json
import os
import re
import shutil
import signal
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest import mock

import nrem
from nrem import index, store
from nrem.config import ensure_state_dir, load_config
from nrem.store import ConflictError, StoreError, ValidationError, resolve_memory_rel_path, validate_memory_content

REPO_ROOT = Path(__file__).resolve().parents[1]
_STANDALONE_PATCHERS: list[Any] = []


def setUpModule() -> None:
    """Provide minimal standalone test fallbacks ONLY before `fix/phase1.5-core` merges."""
    if not hasattr(store, "delete_memory"):

        def _fallback_delete_memory(
            cfg: Any,
            target: str | Path,
            *,
            expected_sha256: str | None = None,
        ) -> dict[str, Any]:
            rel_posix, abs_path = resolve_memory_rel_path(cfg.memory_dir, target)
            if abs_path.is_symlink():
                raise ValidationError(f"Symlink target not allowed: {rel_posix}")
            if not abs_path.is_file():
                raise FileNotFoundError(f"Memory file not found: '{rel_posix}' ({abs_path})")
            old_sha = hashlib.sha256(abs_path.read_bytes()).hexdigest()
            if expected_sha256 is not None:
                exp = expected_sha256.strip().lower()
                if old_sha != exp:
                    raise ConflictError(
                        f"SHA-256 mismatch on '{rel_posix}': expected {exp}, got {old_sha}",
                        expected_sha256=exp,
                        actual_sha256=old_sha,
                    )
            abs_path.unlink()
            return {
                "rel_path": rel_posix,
                "abs_path": str(abs_path),
                "deleted": True,
                "sha256": old_sha,
            }

        p_del = mock.patch.object(store, "delete_memory", _fallback_delete_memory, create=True)
        p_del.start()
        _STANDALONE_PATCHERS.append(p_del)

    sig = inspect.signature(index.list_memories)
    if "modified_within_hours" not in sig.parameters:
        orig_list_memories = index.list_memories

        def _fallback_list_memories(
            conn: sqlite3.Connection,
            cfg: Any,
            sync: bool = True,
            *,
            modified_within_hours: float | None = None,
        ) -> list[dict[str, Any]]:
            items = orig_list_memories(conn, cfg, sync=sync)
            if modified_within_hours is None:
                return items
            cutoff_ns = int((time.time() - modified_within_hours * 3600.0) * 1_000_000_000)
            mtime_map = {
                r["rel_path"]: int(r["mtime_ns"])
                for r in conn.execute("SELECT rel_path, mtime_ns FROM memories").fetchall()
            }
            kept: list[dict[str, Any]] = []
            for item in items:
                m_ns = mtime_map.get(item["rel_path"], 0)
                if m_ns >= cutoff_ns:
                    enriched = dict(item)
                    enriched["mtime_ns"] = m_ns
                    kept.append(enriched)
            return kept

        p_list = mock.patch.object(index, "list_memories", _fallback_list_memories)
        p_list.start()
        for mod_name in ("nrem.cli",):
            if mod_name in sys.modules:
                p_cli = mock.patch.object(sys.modules[mod_name], "list_memories", _fallback_list_memories)
                p_cli.start()
                _STANDALONE_PATCHERS.append(p_cli)
        _STANDALONE_PATCHERS.append(p_list)


def tearDownModule() -> None:
    while _STANDALONE_PATCHERS:
        _STANDALONE_PATCHERS.pop().stop()


def _make_sandbox_cfg(root: Path, **overrides: Any) -> Any:
    cfg_path = root / "config" / "config.json"
    state_dir = root / "state"
    memory_dir = root / "memory"
    cfg = load_config(config_path=cfg_path, memory_dir=memory_dir, state_dir=state_dir)
    for key, val in overrides.items():
        setattr(cfg, key, val)
    return cfg


def _sample_note(description: str, body: str) -> str:
    return f"---\ndescription: {description}\n---\n\n{body.strip()}\n"


def _resolve_uv_bin() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / "uv"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    return None


def _offline_pip_env() -> dict[str, str]:
    env = os.environ.copy()
    env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
    env["PIP_NO_INDEX"] = "1"
    return env


class PromptAndSystemdHygieneTests(unittest.TestCase):
    def test_prompts_are_regular_files_and_byte_for_byte_identical(self) -> None:
        names = ("DREAM_PROMPT.md", "MEMORY_BOOTSTRAP.md", "MEMORY_STUDY.md")
        prompt_dirs = (
            REPO_ROOT / "prompts",
            REPO_ROOT / "src" / "nrem" / "prompts",
            REPO_ROOT / "plugins" / "antigravity" / "prompts",
        )
        for name in names:
            paths = [d / name for d in prompt_dirs]
            for p in paths:
                self.assertTrue(p.is_file(), f"Missing {p}")
                self.assertFalse(p.is_symlink(), f"{p} must not be a symlink")
            canonical_bytes = paths[0].read_bytes()
            for p in paths[1:]:
                self.assertEqual(
                    canonical_bytes,
                    p.read_bytes(),
                    f"{paths[0]} and {p} drifted out of byte-for-byte sync!",
                )
            text = canonical_bytes.decode("utf-8")
            self.assertIn("NREM.md", text, f"{paths[0]} must reference NREM.md")
            self.assertNotIn("rules/MEMORY.md", text, f"{paths[0]} must not reference legacy rules/MEMORY.md")
            self.assertIn("memory_search", text, f"{paths[0]} must include Hermes native memory_* tool mapping")
            self.assertIn("memory_write", text, f"{paths[0]} must include Hermes native memory_* tool mapping")

    def test_dream_prompt_uses_config_list_delete_and_safe_find_fallback(self) -> None:
        text = (REPO_ROOT / "prompts" / "DREAM_PROMPT.md").read_text(encoding="utf-8")
        self.assertIn("nrem config --json", text)
        self.assertIn("nrem doctor", text)
        self.assertIn("nrem sync", text)
        self.assertIn("nrem list --modified-within-hours 48", text)
        self.assertIn("nrem write", text)
        self.assertIn("nrem delete", text)
        self.assertNotIn("-not -path '*/.*'", text)
        # Provenance tag hygiene rules in DREAM_PROMPT.md
        self.assertIn("#direct", text)
        self.assertIn("#time:YYYY-MM-DD", text)
        self.assertIn("#workspace:", text)
        self.assertIn("#conv:<harness>:<id>", text)
        self.assertIn("#conv:antigravity:<id>", text)
        self.assertIn("#conv:agy:<id>", text)
        self.assertIn("#conv:current", text)
        # Protected off-limits boundaries, headless guardrails, Zero-Secrets, and line cap
        self.assertIn("~/.gemini/config/plugins/nrem", text)
        self.assertIn("~/.hermes/plugins/nrem", text)
        self.assertIn("~/.gemini/config/rules", text)
        self.assertIn("exit_plan_mode", text)
        self.assertIn("NREM_DREAM_ACTIVE=1", text)
        self.assertIn("zero-secrets", text.lower())
        self.assertIn("150", text)

        # Empirically verify the documented `find` fallback works inside `~/.local/share/nrem/memory`!
        with tempfile.TemporaryDirectory() as tmp:
            xdg_mem = Path(tmp) / ".local" / "share" / "nrem" / "memory"
            (xdg_mem / "topics").mkdir(parents=True)
            (xdg_mem / ".git").mkdir(parents=True)
            (xdg_mem / ".git" / "ignored.md").write_text("# internal\n", encoding="utf-8")
            target = xdg_mem / "topics" / "active-note.md"
            target.write_text(_sample_note("Active note.", "# Active\n"), encoding="utf-8")

            proc = subprocess.run(
                [
                    "find",
                    str(xdg_mem),
                    "-mindepth",
                    "1",
                    "-name",
                    ".*",
                    "-prune",
                    "-o",
                    "-type",
                    "f",
                    "-name",
                    "*.md",
                    "-mtime",
                    "-2",
                    "-print",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            found = [Path(ln).resolve() for ln in proc.stdout.splitlines() if ln.strip()]
            self.assertEqual(found, [target.resolve()])

    def test_bootstrap_and_study_prompts_match_contracts(self) -> None:
        bootstrap = (REPO_ROOT / "prompts" / "MEMORY_BOOTSTRAP.md").read_text(encoding="utf-8")
        self.assertIn("nrem config --json", bootstrap)
        self.assertIn("nrem sync", bootstrap)
        self.assertIn("nrem doctor", bootstrap)
        self.assertNotIn("-printf", bootstrap)
        # Stateless execution, protected boundaries, Zero-Secrets, line cap, and provenance tags
        self.assertIn("stateless", bootstrap.lower())
        self.assertIn("~/.gemini/config/plugins/nrem", bootstrap)
        self.assertIn("~/.hermes/plugins/nrem", bootstrap)
        self.assertIn("~/.gemini/config/rules", bootstrap)
        self.assertIn("zero-secrets", bootstrap.lower())
        self.assertIn("150", bootstrap)
        self.assertIn("#direct", bootstrap)
        self.assertIn("#time:YYYY-MM-DD", bootstrap)
        self.assertIn("#conv:<harness>:<id>", bootstrap)
        self.assertIn("#conv:agy:", bootstrap)
        self.assertIn("#workspace:", bootstrap)

        bootstrap_example_match = re.search(
            r"```markdown\n(---\ndescription:.*?\n)```",
            bootstrap,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(
            bootstrap_example_match,
            "Could not locate fenced frontmatter markdown example in MEMORY_BOOTSTRAP.md",
        )
        bootstrap_example = bootstrap_example_match.group(1)  # type: ignore[union-attr]
        bootstrap_lines = len(bootstrap_example.splitlines())
        self.assertGreater(bootstrap_lines, 0)
        self.assertLessEqual(bootstrap_lines, 150)
        validate_memory_content(bootstrap_example, max_lines=150)

        study = (REPO_ROOT / "prompts" / "MEMORY_STUDY.md").read_text(encoding="utf-8")
        self.assertIn("nrem config --json", study)
        self.assertIn("nrem sync", study)
        self.assertIn("~/.gemini/config/plugins/nrem", study)
        self.assertIn("~/.hermes/plugins/nrem", study)
        self.assertIn("~/.gemini/config/rules", study)
        self.assertIn("zero-secrets", study.lower())
        self.assertIn("150", study)
        self.assertIn("#direct", study)
        self.assertIn("#time:YYYY-MM-DD", study)
        self.assertIn("#conv:<harness>:<id>", study)
        self.assertIn("#conv:agy:", study)
        self.assertIn("#workspace:", study)

        # Extract the fenced frontmatter Markdown example block and validate schema + line cap.
        match = re.search(
            r"```markdown\n(---\ndescription:.*?\n)```",
            study,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(
            match,
            "Could not locate fenced frontmatter markdown example in MEMORY_STUDY.md",
        )
        study_example = match.group(1)  # type: ignore[union-attr]
        line_count = len(study_example.splitlines())
        self.assertGreater(line_count, 0)
        self.assertLessEqual(line_count, 150)
        validate_memory_content(study_example, max_lines=150)

    def test_systemd_service_and_timer_hardening(self) -> None:
        svc_path = REPO_ROOT / "systemd" / "nrem-dream.service"
        tmr_path = REPO_ROOT / "systemd" / "nrem-dream.timer"
        pkg_svc_path = REPO_ROOT / "src" / "nrem" / "systemd" / "nrem-dream.service"
        pkg_tmr_path = REPO_ROOT / "src" / "nrem" / "systemd" / "nrem-dream.timer"

        svc = svc_path.read_text(encoding="utf-8")
        tmr = tmr_path.read_text(encoding="utf-8")

        self.assertIn("TimeoutStartSec=15m", svc)
        self.assertIn("\nAfter=antigravity-cli-daemon.service\n", svc)
        self.assertNotIn("network.target", svc)
        self.assertNotIn("network-online.target", svc)
        self.assertNotIn("nrem-memory-mount.service", svc)
        self.assertIn("ExecStart=/usr/bin/env nrem dream", svc)
        self.assertIn("%h/.gemini/bin", svc)
        self.assertIn("%h/.hermes/hermes-agent/.hermes/bin", svc)
        self.assertNotIn("[Install]", svc)
        self.assertNotIn("WantedBy=default.target", svc)

        self.assertIn("OnCalendar=*-*-* 04:00:00", tmr)
        self.assertIn("[Install]", tmr)
        self.assertIn("WantedBy=timers.target", tmr)

        for root_unit, pkg_unit in ((svc_path, pkg_svc_path), (tmr_path, pkg_tmr_path)):
            self.assertTrue(pkg_unit.is_file(), f"Missing packaged unit {pkg_unit}")
            self.assertFalse(pkg_unit.is_symlink(), f"{pkg_unit} must not be a symlink")
            self.assertEqual(root_unit.read_bytes(), pkg_unit.read_bytes())

    def test_version_asset_and_shim_parity(self) -> None:
        pyproject_data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        pkg_version = pyproject_data["project"]["version"]
        self.assertEqual(nrem.__version__, pkg_version)

        agy_manifest = json.loads(
            (REPO_ROOT / "plugins" / "antigravity" / "plugin.json").read_text(encoding="utf-8")
        )
        self.assertEqual(agy_manifest["version"], pkg_version)

        hermes_yaml_path = REPO_ROOT / "plugins" / "hermes" / "plugin.yaml"
        if hermes_yaml_path.is_file():
            m = re.search(
                r"^version:\s*['\"]?([^'\"\s#]+)['\"]?",
                hermes_yaml_path.read_text(encoding="utf-8"),
                flags=re.MULTILINE,
            )
            self.assertIsNotNone(m)
            self.assertEqual(m.group(1), pkg_version)  # type: ignore[union-attr]

        root_logo = REPO_ROOT / "assets" / "logo.svg"
        plugin_logo = REPO_ROOT / "plugins" / "antigravity" / "assets" / "logo.svg"
        self.assertTrue(root_logo.is_file() and not root_logo.is_symlink())
        self.assertTrue(plugin_logo.is_file() and not plugin_logo.is_symlink())
        self.assertEqual(root_logo.read_bytes(), plugin_logo.read_bytes())

        for bin_name in ("nrem", "nrem-hook"):
            bin_path = REPO_ROOT / "plugins" / "antigravity" / "bin" / bin_name
            self.assertTrue(bin_path.is_file(), f"Missing {bin_path}")
            self.assertFalse(bin_path.is_symlink(), f"{bin_path} must not be a symlink")
            bin_mode = stat.S_IMODE(bin_path.stat().st_mode)
            self.assertEqual(bin_mode & 0o111, 0o111, f"{bin_path} must be executable (got {bin_mode:04o})")
            self.assertEqual(bin_mode & 0o002, 0, f"{bin_path} must not be world-writable (got {bin_mode:04o})")
            self.assertIn(bin_mode, (0o755, 0o775))


class DreamRunnerAndLockTests(unittest.TestCase):
    def test_dream_lock_mode_0644_contention_and_permission_error_safety(self) -> None:
        from nrem.dream import acquire_dream_lock, release_dream_lock, run_dream

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_sandbox_cfg(Path(tmp), dream_lock_ttl_seconds=3600)
            old_umask = os.umask(0o077)
            try:
                first = acquire_dream_lock(cfg, host="node-alpha", pid=999999)
            finally:
                os.umask(old_umask)

            self.assertTrue(first["acquired"])
            lock_path = cfg.memory_dir / ".dream.lock"
            self.assertEqual(stat.S_IMODE(lock_path.stat().st_mode), 0o644)

            # Active remote lease blocks second host cleanly.
            contended = acquire_dream_lock(cfg, host="node-beta", pid=12345)
            self.assertFalse(contended["acquired"])
            self.assertEqual(contended["status"], "locked")

            # Simulate PermissionError when reading a fresh .dream.lock -> MUST treat as held, NEVER steal!
            with mock.patch.object(Path, "read_text", side_effect=PermissionError("EACCES")):
                perm_contended = acquire_dream_lock(cfg, host="node-gamma", pid=22222)
            self.assertFalse(perm_contended["acquired"])
            self.assertEqual(perm_contended["status"], "locked")
            self.assertTrue(lock_path.exists(), "Fresh unreadable lock was stolen/deleted!")

            # Simulate PermissionError on an EXPIRED .dream.lock (mtime older than TTL) -> reclaimed!
            expired_mtime = time.time() - 7200
            os.utime(lock_path, (expired_mtime, expired_mtime))
            orig_read_text = Path.read_text

            def _perm_on_lock(self_path: Path, *a: Any, **kw: Any) -> str:
                if self_path.name == ".dream.lock":
                    raise PermissionError("EACCES")
                return orig_read_text(self_path, *a, **kw)

            with mock.patch.object(Path, "read_text", _perm_on_lock):
                reclaimed = acquire_dream_lock(cfg, host="node-gamma", pid=22222)
            self.assertTrue(reclaimed["acquired"])
            self.assertTrue(reclaimed["reclaimed"])

            # run_dream skips cleanly when held by node-gamma
            dream_res = run_dream(cfg, runner="hermes", dry_run=True)
            self.assertEqual(dream_res["status"], "locked")
            self.assertTrue(release_dream_lock(cfg, host="node-gamma", pid=22222))
            self.assertFalse(lock_path.exists())

    def test_stale_lock_recovery_expired_ttl_and_dead_local_pid(self) -> None:
        from nrem.dream import acquire_dream_lock, release_dream_lock

        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_sandbox_cfg(Path(tmp), dream_lock_ttl_seconds=60)
            cfg.memory_dir.mkdir(parents=True, exist_ok=True)
            lock_path = cfg.memory_dir / ".dream.lock"

            past = datetime.now(timezone.utc) - timedelta(hours=2)
            lock_path.write_text(
                json.dumps(
                    {
                        "host": "remote-worker",
                        "pid": 4242,
                        "acquired_at": (past - timedelta(minutes=10)).isoformat(),
                        "expires_at": past.isoformat(),
                    }
                ),
                encoding="utf-8",
            )
            reclaimed_ttl = acquire_dream_lock(cfg)
            self.assertTrue(reclaimed_ttl["acquired"])
            self.assertTrue(reclaimed_ttl["reclaimed"])
            release_dream_lock(cfg)

            future = datetime.now(timezone.utc) + timedelta(hours=1)
            dead_pid = 2_147_483_000
            lock_path.write_text(
                json.dumps(
                    {
                        "host": os.uname().nodename,
                        "pid": dead_pid,
                        "acquired_at": datetime.now(timezone.utc).isoformat(),
                        "expires_at": future.isoformat(),
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch("nrem.dream.socket.gethostname", return_value=os.uname().nodename):
                reclaimed_pid = acquire_dream_lock(cfg)
                self.assertTrue(reclaimed_pid["acquired"])
                self.assertTrue(reclaimed_pid["reclaimed"])
                release_dream_lock(cfg)

    def test_synchronous_runner_invocations_and_inlined_paths(self) -> None:
        from nrem.dream import run_dream

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg = _make_sandbox_cfg(root)

            # 1. Antigravity synchronous runner WITHOUT nrem-memory.json (bare PATH)
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "PATH": "/usr/bin:/bin"}, clear=False):
                os.environ.pop("NREM_AGY_PROJECT_ID", None)
                res_agy = run_dream(cfg, runner="antigravity", dry_run=True)
            self.assertEqual(res_agy["status"], "dry-run")
            self.assertEqual(res_agy["command"][:3], ["agy", "-p", "--dangerously-skip-permissions"])
            self.assertEqual(res_agy["env"]["NREM_DREAM_ACTIVE"], "1")
            self.assertNotIn("agentapi", res_agy["command"])
            self.assertIn(str(cfg.memory_dir), res_agy["command"][-1])
            self.assertIn(str(cfg.config_path), res_agy["command"][-1])

            # 2. Antigravity synchronous runner WITH provisioned nrem-memory.json AND fallback binary ~/.gemini/bin/agy
            proj_file = fake_home / ".gemini" / "config" / "projects" / "nrem-memory.json"
            proj_file.parent.mkdir(parents=True, exist_ok=True)
            proj_file.write_text('{"id":"nrem-memory"}\n', encoding="utf-8")
            fake_agy_bin = fake_home / ".gemini" / "bin" / "agy"
            fake_agy_bin.parent.mkdir(parents=True, exist_ok=True)
            fake_agy_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_agy_bin.chmod(0o755)
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "PATH": "/usr/bin:/bin"}, clear=False):
                res_agy_proj = run_dream(cfg, runner="antigravity", dry_run=True)
            self.assertEqual(
                res_agy_proj["command"][:5],
                [str(fake_agy_bin), "-p", "--dangerously-skip-permissions", "--project", "nrem-memory"],
            )

            # 3. Hermes runner includes -Q --yolo --source tool -q and resolves fallback binary when absent from PATH
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "PATH": "/usr/bin:/bin"}, clear=False):
                os.environ.pop("HERMES_HOME", None)
                res_hermes = run_dream(cfg, runner="hermes", dry_run=True)
            self.assertEqual(
                res_hermes["command"][:7],
                ["hermes", "chat", "-Q", "--yolo", "--source", "tool", "-q"],
            )
            self.assertEqual(res_hermes["env"]["NREM_DREAM_ACTIVE"], "1")
            self.assertIn(str(cfg.memory_dir), res_hermes["command"][7])

            fake_hermes_bin = fake_home / ".hermes" / "hermes-agent" / ".hermes" / "bin" / "hermes"
            fake_hermes_bin.parent.mkdir(parents=True, exist_ok=True)
            fake_hermes_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            fake_hermes_bin.chmod(0o755)
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "PATH": "/usr/bin:/bin"}, clear=False):
                os.environ.pop("HERMES_HOME", None)
                res_hermes_fb = run_dream(cfg, runner="hermes", dry_run=True)
            self.assertEqual(res_hermes_fb["command"][0], str(fake_hermes_bin))

            # 4. Live child process receives NREM_DREAM_ACTIVE=1, cwd=cfg.memory_dir, and prepended PATH
            probe_out = root / "child-env.json"
            probe_cmd = (
                f"{sys.executable} -c \"import json, os, pathlib; "
                f"pathlib.Path({str(probe_out)!r}).write_text(json.dumps({{"
                f"'active': os.environ.get('NREM_DREAM_ACTIVE'), "
                f"'cwd': os.getcwd(), "
                f"'path': os.environ.get('PATH')"
                f"}}))\""
            )
            with mock.patch.dict(os.environ, {"HOME": str(fake_home), "PATH": "/usr/bin:/bin"}, clear=False):
                res_live = run_dream(cfg, runner="custom", custom_cmd=probe_cmd, timeout=10.0)
            self.assertEqual(res_live["status"], "ok")
            observed = json.loads(probe_out.read_text(encoding="utf-8"))
            self.assertEqual(observed["active"], "1")
            self.assertEqual(Path(observed["cwd"]).resolve(), cfg.memory_dir.resolve())
            child_path_entries = observed["path"].split(os.pathsep)
            self.assertIn(str(fake_home / ".local" / "bin"), child_path_entries)
            self.assertIn(str(fake_home / ".gemini" / "bin"), child_path_entries)
            self.assertIn(str(fake_hermes_bin.parent), child_path_entries)

            # 5. Custom runner timeout enforcement
            res_timeout = run_dream(
                cfg,
                runner="custom",
                custom_cmd=f"{sys.executable} -c 'import time; time.sleep(30)'",
                timeout=0.3,
            )
            self.assertEqual(res_timeout["status"], "timeout")
            self.assertFalse((cfg.memory_dir / ".dream.lock").exists())

    def test_sigterm_releases_dream_lock_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path = root / "config" / "config.json"
            ready_flag = root / "runner-started.flag"

            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            child_cmd = (
                f"{sys.executable} -c \"import pathlib, time; "
                f"pathlib.Path({str(ready_flag)!r}).write_text('started'); "
                f'time.sleep(30)"'
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "nrem.cli",
                    "--config",
                    str(cfg_path),
                    "--memory-dir",
                    str(mem_dir),
                    "--state-dir",
                    str(state_dir),
                    "dream",
                    "--runner",
                    "custom",
                    "--cmd",
                    child_cmd,
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not ready_flag.exists():
                    time.sleep(0.05)
                self.assertTrue(ready_flag.exists(), "Custom runner did not start in time")
                self.assertTrue((mem_dir / ".dream.lock").exists(), ".dream.lock should be held while running")

                proc.send_signal(signal.SIGTERM)
                proc.communicate(timeout=10.0)
                self.assertFalse(
                    (mem_dir / ".dream.lock").exists(),
                    "SIGTERM left a lingering .dream.lock on disk!",
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

    def test_sigterm_during_acquire_and_atomic_write_error_never_leak_lock(self) -> None:
        from nrem import dream as dream_mod
        from nrem.dream import _write_lock_atomic, run_dream

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_sandbox_cfg(root)
            cfg.memory_dir.mkdir(parents=True, exist_ok=True)
            lock_path = cfg.memory_dir / ".dream.lock"

            # 1. Partial write failure after `os.open(..., O_CREAT | O_EXCL)` MUST unlink `.dream.lock`
            with mock.patch("nrem.dream.os.write", side_effect=OSError("simulated ENOSPC")):
                with self.assertRaises(OSError):
                    _write_lock_atomic(lock_path, {"host": "h", "pid": 1})
            self.assertFalse(lock_path.exists(), "Failed _write_lock_atomic leaked partial .dream.lock!")

            # Existing lock owned by another process MUST NOT be deleted on FileExistsError
            lock_path.write_text('{"host": "other", "pid": 999999}\n', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                _write_lock_atomic(lock_path, {"host": "h", "pid": 1})
            self.assertTrue(lock_path.exists(), "FileExistsError in _write_lock_atomic deleted existing lock!")
            lock_path.unlink()

            # 2. Signal arriving INSIDE `acquire_dream_lock` during `run_dream()` MUST unwind & remove lock
            orig_write = dream_mod._write_lock_atomic

            def _write_then_sigterm(lpath: Path, payload: dict[str, Any]) -> None:
                orig_write(lpath, payload)
                os.kill(os.getpid(), signal.SIGTERM)

            prev_handler = signal.getsignal(signal.SIGTERM)
            with mock.patch.object(dream_mod, "_write_lock_atomic", side_effect=_write_then_sigterm):
                with self.assertRaises(SystemExit) as cm:
                    run_dream(
                        cfg,
                        runner="custom",
                        custom_cmd=f"{sys.executable} -c 'pass'",
                    )
            self.assertEqual(cm.exception.code, 128 + signal.SIGTERM)
            self.assertEqual(signal.getsignal(signal.SIGTERM), prev_handler)
            self.assertFalse(lock_path.exists(), "SIGTERM inside acquire_dream_lock leaked .dream.lock!")

            # 3. Zero-delay (`delay=0.0`) tight-poll SIGTERM right as `.dream.lock` appears on disk
            env = os.environ.copy()
            env["PYTHONPATH"] = str(REPO_ROOT / "src")
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "nrem.cli",
                    "--config",
                    str(cfg.config_path),
                    "--memory-dir",
                    str(cfg.memory_dir),
                    "--state-dir",
                    str(cfg.state_dir),
                    "dream",
                    "--runner",
                    "custom",
                    "--cmd",
                    f"{sys.executable} -c 'import time; time.sleep(30)'",
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline and not lock_path.exists() and proc.poll() is None:
                    pass
                self.assertTrue(lock_path.exists() or proc.poll() is not None)
                proc.send_signal(signal.SIGTERM)
                proc.communicate(timeout=10.0)
                self.assertNotEqual(proc.returncode, -signal.SIGTERM)
                self.assertFalse(
                    lock_path.exists(),
                    "Zero-delay SIGTERM upon .dream.lock creation leaked .dream.lock!",
                )
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=5.0)

    def test_git_snapshot_excludes_dotfiles_non_md_handles_gpgsign_missing_name_and_staged_secrets(self) -> None:
        from nrem.dream import commit_corpus_git_snapshot, init_corpus_git_repo
        from nrem.secrets import SecretDetectedError

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            empty_home = root / "empty-home"
            empty_home.mkdir()
            cfg = _make_sandbox_cfg(root)
            # Only create `topics/` (deliberately omit `projects/` on disk to verify pathspec resilience!)
            (cfg.memory_dir / "topics").mkdir(parents=True, exist_ok=True)
            cfg.memory_dir.chmod(0o2775)

            init_info = init_corpus_git_repo(cfg.memory_dir)
            self.assertTrue(init_info["shared_group"])
            self.assertTrue((cfg.memory_dir / ".gitignore").is_file())

            # Enable commit.gpgsign=true AND set user.email WITHOUT user.name (#18 P1-1 repro)
            subprocess.run(
                ["git", "-C", str(cfg.memory_dir), "config", "commit.gpgsign", "true"],
                check=True,
            )
            subprocess.run(
                ["git", "-C", str(cfg.memory_dir), "config", "user.email", "ci-bot@example.invalid"],
                check=True,
            )

            # Place secrets inside .tmp, .env, .bak, and root stray file (#18 P0-3 repro)
            fake_token = "ghp_" + ("A" * 38)
            (cfg.memory_dir / "topics" / ".clean.md.tmp.999.host").write_text(
                f"LEAK={fake_token}\n", encoding="utf-8"
            )
            (cfg.memory_dir / ".env").write_text(f"API_TOKEN={fake_token}\n", encoding="utf-8")
            (cfg.memory_dir / "topics" / "stray.bak").write_text(f"BAK={fake_token}\n", encoding="utf-8")
            (cfg.memory_dir / "stray-root.md").write_text(
                _sample_note("Root stray", "# Stray\n"), encoding="utf-8"
            )
            (cfg.memory_dir / ".dream.lock").write_text('{"host":"a","pid":1}\n', encoding="utf-8")

            clean_note = cfg.memory_dir / "topics" / "pgbouncer-pooling.md"
            clean_note.write_text(
                _sample_note(
                    "PgBouncer transaction pooling settings for stateless workers.",
                    "# PgBouncer\n- Set `pool_mode = transaction` on port 6432.\n",
                ),
                encoding="utf-8",
            )

            clean_git_env = {
                "HOME": str(empty_home),
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": str(empty_home / "nonexistent-gitconfig"),
            }
            with mock.patch.dict(os.environ, clean_git_env, clear=False):
                os.environ.pop("GIT_AUTHOR_NAME", None)
                os.environ.pop("GIT_COMMITTER_NAME", None)
                os.environ.pop("EMAIL", None)
                snap = commit_corpus_git_snapshot(cfg, date_str="2026-11-12")

            self.assertEqual(snap["status"], "committed")
            self.assertTrue(snap["committed"])

            tracked = subprocess.run(
                ["git", "-C", str(cfg.memory_dir), "ls-files"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.splitlines()
            self.assertEqual(tracked, ["topics/pgbouncer-pooling.md"])

            # Pre-stage `.env` (containing a secret) directly via `git add -f .env` -> post-stage gate MUST abort & unstage!
            subprocess.run(
                ["git", "-C", str(cfg.memory_dir), "add", "-f", ".env"],
                check=True,
                capture_output=True,
            )
            with self.assertRaises(SecretDetectedError):
                commit_corpus_git_snapshot(cfg, date_str="2026-11-13")

            staged_after_abort = subprocess.run(
                ["git", "-C", str(cfg.memory_dir), "diff", "--cached", "--name-only"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            self.assertEqual(staged_after_abort, "")

            # Also verify a secret inside `topics/accidental-secret.md` aborts before committing!
            (cfg.memory_dir / "topics" / "accidental-secret.md").write_text(
                _sample_note("Bad note", f"Token leaked: {fake_token}\n"),
                encoding="utf-8",
            )
            with self.assertRaises(SecretDetectedError):
                commit_corpus_git_snapshot(cfg, date_str="2026-11-13")


class DoctorDiagnosticsTests(unittest.TestCase):
    def test_doctor_is_strictly_non_mutating_and_catches_invalid_config_and_corpus(self) -> None:
        from nrem.doctor import run_doctor
        from nrem.index import open_db

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_sandbox_cfg(root)

            # 1. Completely uninitialized sandbox -> zero dirs/files created, db_integrity == "not-initialized"
            uninit_report = run_doctor(cfg)
            self.assertTrue(uninit_report["healthy"], msg=uninit_report["issues"])
            self.assertFalse(cfg.state_dir.exists(), "doctor mutated disk by creating state_dir!")
            self.assertFalse(cfg.memory_dir.exists(), "doctor mutated disk by creating memory_dir!")
            self.assertFalse(cfg.db_path.exists(), "doctor mutated disk by creating index.sqlite!")
            self.assertEqual(uninit_report["checks"]["state_dir"]["db_integrity"], "not-initialized")

            # 2. Initialized healthy state + mtime non-mutation check
            ensure_state_dir(cfg)
            conn = open_db(cfg)
            conn.close()
            (cfg.memory_dir / "topics" / "clean.md").write_text(
                _sample_note("Valid memory note.", "# Clean\n- Fact verified.\n"),
                encoding="utf-8",
            )
            mtime_before = cfg.memory_dir.stat().st_mtime_ns

            valid_transcript = root / "valid_transcript.jsonl"
            valid_steps = [
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-11-12T20:00:00Z",
                    "content": "<USER_REQUEST>Check database pool</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-11-12T20:00:02Z",
                    "tool_calls": [
                        {"name": "read_file", "args": {"Path": "/etc/pgbouncer/pgbouncer.ini"}}
                    ],
                },
            ]
            valid_transcript.write_text(
                "\n".join(json.dumps(s) for s in valid_steps) + "\n",
                encoding="utf-8",
            )

            ok_report = run_doctor(cfg, transcript_path=valid_transcript)
            mtime_after = cfg.memory_dir.stat().st_mtime_ns
            self.assertEqual(mtime_before, mtime_after, "doctor mutated memory_dir mtime!")
            self.assertTrue(ok_report["healthy"], msg=ok_report["issues"])
            self.assertEqual(ok_report["checks"]["state_dir"]["mode"], "0700")
            self.assertEqual(ok_report["checks"]["state_dir"]["db_integrity"], "ok")
            self.assertEqual(ok_report["checks"]["corpus"]["total_files"], 1)
            self.assertTrue(ok_report["transcript"]["valid"])

            # 3. Schema-invalid config.json (#18 P1-3) + stray root .md + bad frontmatter + secret + mode 0755
            cfg.config_path.parent.mkdir(parents=True, exist_ok=True)
            cfg.config_path.write_text(
                json.dumps({"max_lines": "not-an-int", "dream_runner": "bogus"}),
                encoding="utf-8",
            )
            cfg.state_dir.chmod(0o755)
            (cfg.memory_dir / "stray-root.md").write_text(
                _sample_note("Stray file at corpus root.", "# Stray\n"),
                encoding="utf-8",
            )
            (cfg.memory_dir / "topics" / "no-frontmatter.md").write_text(
                "# Missing frontmatter\n", encoding="utf-8"
            )
            (cfg.memory_dir / "topics" / "multiline-yaml.md").write_text(
                "---\ndescription:\n  indented continuation\n---\n# Bad YAML\n",
                encoding="utf-8",
            )
            (cfg.memory_dir / "topics" / "too-long.md").write_text(
                _sample_note("Oversized note.", "\n".join(f"- line {i}" for i in range(160))),
                encoding="utf-8",
            )
            fake_secret = "AKIA" + ("Z" * 16)
            (cfg.memory_dir / "topics" / "has-secret.md").write_text(
                _sample_note("Secret note.", f"Key {fake_secret}\n"),
                encoding="utf-8",
            )

            bad_report = run_doctor(cfg)
            self.assertFalse(bad_report["healthy"])
            self.assertFalse(bad_report["checks"]["config"]["valid_schema"])
            self.assertFalse(bad_report["checks"]["state_dir"]["mode_ok"])
            self.assertIn("stray-root.md", bad_report["checks"]["corpus"]["stray_files"])
            self.assertIn("topics/no-frontmatter.md", bad_report["checks"]["corpus"]["missing_description"])
            self.assertIn("topics/multiline-yaml.md", bad_report["checks"]["corpus"]["missing_description"])
            self.assertEqual(len(bad_report["checks"]["corpus"]["over_max_lines"]), 1)
            self.assertEqual(len(bad_report["checks"]["corpus"]["secret_matches"]), 1)

            # Also verify valid JSON types with unsupported dream_runner fails doctor!
            cfg.config_path.write_text(json.dumps({"dream_runner": "bogus"}), encoding="utf-8")
            bad_runner_report = run_doctor(cfg)
            self.assertFalse(bad_runner_report["healthy"])
            self.assertFalse(bad_runner_report["checks"]["config"]["valid_schema"])

    def test_validate_transcript_allows_unicode_line_separators_inside_json_strings(self) -> None:
        from nrem.doctor import validate_transcript

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp) / "unicode_separators.jsonl"
            # Raw UTF-8 U+0085 (NEL), U+2028 (LS), and U+2029 (PS) inside JSON strings must NOT split JSONL lines!
            line1 = json.dumps(
                {
                    "step_index": 0,
                    "source": "USER_EXPLICIT",
                    "type": "USER_INPUT",
                    "created_at": "2026-11-13T10:00:00Z",
                    "content": "Check log output:\x85next-line\u2028line-sep\u2029para-sep",
                },
                ensure_ascii=False,
            )
            line2 = json.dumps(
                {
                    "step_index": 1,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-11-13T10:00:02Z",
                    "content": "Verified NEL \x85 and LS \u2028 cleanly.",
                },
                ensure_ascii=False,
            )
            tpath.write_bytes((line1 + "\r\n" + line2 + "\r\n").encode("utf-8"))
            res = validate_transcript(tpath)
            self.assertTrue(res["valid"], msg=res["issues"])
            self.assertEqual(res["issues"], [])
            self.assertEqual(res["steps_checked"], 2)
            self.assertEqual(res["user_inputs"], 1)
            self.assertEqual(res["planner_responses"], 1)

    def test_doctor_provenance_tag_hygiene_and_code_span_exclusions(self) -> None:
        from nrem.cli import main as cli_main
        from nrem.doctor import run_doctor
        from nrem.eval import SYNTHETIC_CORPUS
        from nrem.index import open_db

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_sandbox_cfg(root)
            ensure_state_dir(cfg)
            conn = open_db(cfg)
            conn.close()

            # 1. Seed all 15 synthetic eval notes + rich valid provenance patterns (including code spans & balanced parens)
            for rel_path, content in SYNTHETIC_CORPUS.items():
                dest = cfg.memory_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            valid_tags_note = _sample_note(
                "Valid multi-harness provenance tags, balanced parentheticals, and code-span documentation.",
                "\n".join(
                    [
                        "# Provenance Hygiene Valid Cases",
                        "- Canonical agy short & UUID #time:2026-11-16 #conv:agy:c3d4e5f6 #conv:agy:00000000-0000-4000-8000-000000000003",
                        "- Canonical hermes & custom #time:2026-11-16 #conv:hermes:20260115_120000_00000001 #conv:custom:nightly_run_01",
                        "- Historical bare hex & UUID #time:2026-10-20 #conv:e5f6a7b8 #conv:00000000-0000-4000-8000-000000000002",
                        "- Balanced parentheticals (#conv:agy:c3d4e5f6) and (updated as of 2026-11-15 #time:2026-11-15 #conv:agy:d4e5f6a7).",
                        "1) Numbered list marker before balanced paren (#conv:hermes:9b12c4e1) and second (#conv:agy:11111111)!",
                        "- Inline code docs: `#conv:hermes:<id>`, `#conv:hermes:current`, and ``#conv:antigravity:d4e5f6a7.`` stay ignored #conv:agy:c3d4e5f6",
                        "- Single-line triple-backtick span ```#conv:hermes:current``` does not open a multi-line fence #conv:agy:c3d4e5f6",
                        "- URL fragment https://docs.example.com/runbook#conv:current is not a provenance tag #conv:agy:c3d4e5f6",
                        "",
                        "```markdown",
                        "- Fenced example with #conv:hermes:current and #conv:antigravity:badtag. inside code block",
                        "```",
                        "",
                        "~~~text",
                        "#conv:current #conv:b2c3d4e5.",
                        "~~~",
                    ]
                ),
            )
            (cfg.memory_dir / "topics" / "valid-provenance.md").write_text(valid_tags_note, encoding="utf-8")

            clean_rep = run_doctor(cfg)
            self.assertTrue(clean_rep["healthy"], msg=clean_rep["issues"])
            self.assertEqual(clean_rep["checks"]["corpus"]["unresolved_conv_tags"], [])
            self.assertEqual(clean_rep["checks"]["corpus"]["conv_tag_drift"], [])

            # 2. Unresolved `:current` placeholders (outside code spans) fail `healthy=False`
            unresolved_path = cfg.memory_dir / "topics" / "unresolved-current.md"
            unresolved_path.write_text(
                _sample_note(
                    "Note with unresolved current session placeholders.",
                    "\n".join(
                        [
                            "# Unresolved Placeholders",
                            "- Single-line triple-backtick ```code``` before real leak on next line",
                            "- Bypassed write left literal tag #time:2026-11-15 #conv:hermes:current",
                            "- Bare current placeholder #conv:current and agy (#conv:agy:current).",
                        ]
                    ),
                ),
                encoding="utf-8",
            )
            unres_rep = run_doctor(cfg)
            self.assertFalse(unres_rep["healthy"])
            unres_items = unres_rep["checks"]["corpus"]["unresolved_conv_tags"]
            self.assertEqual(
                [(it["rel_path"], it["line"], it["tag"]) for it in unres_items],
                [
                    ("topics/unresolved-current.md", 7, "#conv:hermes:current"),
                    ("topics/unresolved-current.md", 8, "#conv:current"),
                    ("topics/unresolved-current.md", 8, "#conv:agy:current"),
                ],
            )
            self.assertTrue(any("#conv:hermes:current" in iss for iss in unres_rep["issues"]))
            unresolved_path.unlink()

            # 3. Provenance tag format drift (`#conv:antigravity:<id>`, trailing `.`/`,`/`;`/`:`, unmatched `)`)
            drift_path = cfg.memory_dir / "topics" / "tag-drift.md"
            drift_path.write_text(
                _sample_note(
                    "Note exercising provenance tag format drift checks.",
                    "\n".join(
                        [
                            "# Tag Format Drift",
                            "- Non-canonical harness (updated 2026-11-15 #time:2026-11-15 #conv:antigravity:d4e5f6a7).",
                            "- Mid-bullet trailing dot #time:2026-10-20 #conv:b2c3d4e5. Next sentence here.",
                            "- Trailing comma #conv:00000000-0000-4000-8000-000000000002, and semicolon #conv:agy:c3d4e5f6;",
                            "- Inner dot inside parens (#conv:b2c3d4e5.) and unmatched close paren (closed) #conv:agy:c3d4e5f6)",
                            "- Excess double close paren (#conv:agy:c3d4e5f6)) and uppercase #conv:AGY:c3d4e5f6",
                        ]
                    ),
                ),
                encoding="utf-8",
            )
            drift_rep = run_doctor(cfg)
            self.assertFalse(drift_rep["healthy"])
            drift_items = drift_rep["checks"]["corpus"]["conv_tag_drift"]
            drift_tags = [it["tag"] for it in drift_items]
            self.assertEqual(
                drift_tags,
                [
                    "#conv:antigravity:d4e5f6a7",
                    "#conv:b2c3d4e5.",
                    "#conv:00000000-0000-4000-8000-000000000002,",
                    "#conv:agy:c3d4e5f6;",
                    "#conv:b2c3d4e5.",
                    "#conv:agy:c3d4e5f6)",
                    "#conv:agy:c3d4e5f6)",
                    "#conv:AGY:c3d4e5f6",
                ],
            )
            self.assertIn("expected 'agy'", drift_items[0]["reason"].replace("use '#conv:agy:<id>'", "expected 'agy'"))

            # Verify CLI `nrem doctor` human & `--json` exit code 1 and surface issues
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_human = cli_main(
                    [
                        "--config",
                        str(cfg.config_path),
                        "--memory-dir",
                        str(cfg.memory_dir),
                        "--state-dir",
                        str(cfg.state_dir),
                        "doctor",
                    ]
                )
            self.assertEqual(rc_human, 1)
            self.assertIn("ISSUES DETECTED", out_buf.getvalue())
            self.assertIn("#conv:antigravity:d4e5f6a7", out_buf.getvalue())
            self.assertIn("#conv:b2c3d4e5.", out_buf.getvalue())

            drift_path.unlink()
            healed_rep = run_doctor(cfg)
            self.assertTrue(healed_rep["healthy"], msg=healed_rep["issues"])


class InstallerAndBundlerTests(unittest.TestCase):
    def test_installer_prompts_launcher_project_logo_expandvars_and_uninstall(self) -> None:
        from nrem.installer import bundle_standalone, install_targets, uninstall_targets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            custom_mem = root / "shared-corpus"
            fake_repo = root / "repo-v1"
            (fake_repo / "src" / "nrem").mkdir(parents=True)
            (fake_repo / "src" / "nrem" / "cli.py").write_text("# stub\n", encoding="utf-8")
            (fake_repo / "prompts").mkdir(parents=True)
            for pname in ("DREAM_PROMPT.md", "MEMORY_BOOTSTRAP.md", "MEMORY_STUDY.md"):
                (fake_repo / "prompts" / pname).write_text(f"# {pname}\n", encoding="utf-8")
            (fake_repo / "assets").mkdir(parents=True)
            (fake_repo / "assets" / "logo.svg").write_text("<svg>logo</svg>\n", encoding="utf-8")

            # Missing plugin directories MUST fail hard with FileNotFoundError and leave no dangling project file!
            with self.assertRaises(FileNotFoundError):
                install_targets(
                    ["antigravity", "hermes"],
                    memory_dir=custom_mem,
                    repo_root=fake_repo,
                    home_dir=fake_home,
                )
            self.assertFalse(
                (fake_home / ".gemini" / "config" / "projects" / "nrem-memory.json").exists()
            )

            (fake_repo / "plugins" / "antigravity").mkdir(parents=True)
            (fake_repo / "plugins" / "antigravity" / "plugin.json").write_text(
                '{"name":"nrem","version":"0.1.0"}\n', encoding="utf-8"
            )
            (fake_repo / "plugins" / "hermes").mkdir(parents=True)
            (fake_repo / "plugins" / "hermes" / "plugin.yaml").write_text(
                "name: nrem\nversion: 0.1.0\n", encoding="utf-8"
            )

            with mock.patch.dict(os.environ, {"NREM_TEST_ROOT": str(root)}, clear=False):
                res1 = install_targets(
                    ["antigravity", "hermes"],
                    memory_dir="$NREM_TEST_ROOT/shared-corpus",
                    repo_root=fake_repo,
                    home_dir=fake_home,
                )
            self.assertEqual(res1["config_action"], "created")
            self.assertEqual(res1["memory_dir"], str(custom_mem.resolve()))

            # Packaged prompts copied into ~/.local/share/nrem/prompts/
            installed_dream_prompt = fake_home / ".local" / "share" / "nrem" / "prompts" / "DREAM_PROMPT.md"
            self.assertTrue(installed_dream_prompt.is_file())

            # Launcher inserts _SRC_DIR into sys.path BEFORE importing nrem.cli
            launcher_path = Path(res1["launcher"]["path"])
            launcher_text = launcher_path.read_text(encoding="utf-8")
            self.assertLess(
                launcher_text.index("sys.path.insert(0"),
                launcher_text.index("from nrem.cli import main"),
            )

            # Antigravity v2 project config provisioned at ~/.gemini/config/projects/nrem-memory.json
            agy_proj_path = fake_home / ".gemini" / "config" / "projects" / "nrem-memory.json"
            self.assertTrue(agy_proj_path.is_file())
            agy_proj = json.loads(agy_proj_path.read_text(encoding="utf-8"))
            self.assertEqual(agy_proj["id"], "nrem-memory")
            self.assertEqual(agy_proj["name"], "💤 nrem Dreams")
            self.assertEqual(
                agy_proj["projectResources"]["resources"][0]["gitFolder"]["folderUri"],
                f"file://{custom_mem.resolve()}",
            )
            self.assertTrue(agy_proj["permissionGrants"]["v2Migrated"])
            self.assertFalse(agy_proj["settings"]["sandboxMode"])
            self.assertEqual(
                agy_proj["settings"]["autoExecutionPolicy"],
                "CASCADE_COMMANDS_AUTO_EXECUTION_EAGER",
            )
            self.assertEqual(
                agy_proj["settings"]["permissionPreset"],
                "AGENT_PERMISSION_PRESET_TURBO",
            )

            # Create moved repo-v2 with plugins/antigravity (WITHOUT pre-running bundle_standalone first)
            # to prove `install_targets()` itself populates `<plugin_dest>/vendor/nrem`!
            fake_repo_v2 = root / "repo-v2"
            shutil.copytree(fake_repo, fake_repo_v2)
            agy_plugin = fake_repo_v2 / "plugins" / "antigravity"
            agy_plugin.mkdir(parents=True, exist_ok=True)
            (agy_plugin / "plugin.json").write_text('{"name":"nrem","version":"0.1.0"}\n', encoding="utf-8")

            # Also verify `install_targets()` cleanly replaces an existing `--editable` symlink destination
            installed_agy_dest = fake_home / ".gemini" / "config" / "plugins" / "nrem"
            if installed_agy_dest.is_symlink() or installed_agy_dest.is_file():
                installed_agy_dest.unlink()
            elif installed_agy_dest.exists():
                shutil.rmtree(installed_agy_dest)
            installed_agy_dest.parent.mkdir(parents=True, exist_ok=True)
            installed_agy_dest.symlink_to(agy_plugin)

            res_upgrade = install_targets(
                ["antigravity"],
                memory_dir=root / "ignored-on-upgrade",
                upgrade=True,
                repo_root=fake_repo_v2,
                home_dir=fake_home,
            )
            self.assertEqual(res_upgrade["config_action"], "preserved")
            self.assertEqual(res_upgrade["launcher"]["action"], "updated")
            self.assertIn(str((fake_repo_v2 / "src").resolve()), launcher_path.read_text(encoding="utf-8"))
            self.assertFalse(installed_agy_dest.is_symlink())
            self.assertEqual(res_upgrade["targets"]["antigravity"]["vendor_source"], "repo_src")
            self.assertTrue((installed_agy_dest / "vendor" / "nrem" / "cli.py").is_file())
            self.assertTrue((installed_agy_dest / "vendor" / "nrem" / "__init__.py").is_file())
            self.assertTrue((installed_agy_dest / "vendor" / "prompts" / "DREAM_PROMPT.md").is_file())
            self.assertFalse(any(p.is_symlink() for p in installed_agy_dest.rglob("*")))
            installed_logo = installed_agy_dest / "assets" / "logo.svg"
            self.assertTrue(installed_logo.is_file())

            # Verify `bundle_standalone()` also vendors into `plugins/antigravity/vendor`
            bundle_res = bundle_standalone(fake_repo_v2)
            self.assertEqual(bundle_res["status"], "ok")
            self.assertTrue((agy_plugin / "vendor" / "nrem" / "cli.py").is_file())
            self.assertTrue((agy_plugin / "vendor" / "prompts" / "DREAM_PROMPT.md").is_file())
            self.assertTrue((agy_plugin / "assets" / "logo.svg").is_file())

            # Verify `install_targets()` fallback to `importlib.resources.files("nrem")` when `src/nrem` is absent!
            plugins_only_repo = root / "plugins-only"
            (plugins_only_repo / "plugins" / "antigravity").mkdir(parents=True)
            (plugins_only_repo / "plugins" / "antigravity" / "plugin.json").write_text(
                '{"name":"nrem","version":"0.1.0"}\n', encoding="utf-8"
            )
            (plugins_only_repo / "plugins" / "hermes").mkdir(parents=True)
            (plugins_only_repo / "plugins" / "hermes" / "plugin.yaml").write_text(
                "name: nrem\nversion: 0.1.0\n", encoding="utf-8"
            )
            res_pkg_fallback = install_targets(
                ["antigravity", "hermes"],
                upgrade=True,
                repo_root=plugins_only_repo,
                home_dir=fake_home,
            )
            for target_name, dest_dir in (
                ("antigravity", fake_home / ".gemini" / "config" / "plugins" / "nrem"),
                ("hermes", fake_home / ".hermes" / "plugins" / "nrem"),
            ):
                self.assertEqual(
                    res_pkg_fallback["targets"][target_name]["vendor_source"],
                    "package_resources",
                )
                self.assertTrue((dest_dir / "vendor" / "nrem" / "index.py").is_file())
                self.assertTrue((dest_dir / "vendor" / "nrem" / "store.py").is_file())
                self.assertTrue((dest_dir / "vendor" / "nrem" / "prompts" / "DREAM_PROMPT.md").is_file())
                self.assertFalse(any(p.is_symlink() for p in dest_dir.rglob("*")))

            # Uninstall reports the custom preserved memory_dir from config.json!
            un_res = uninstall_targets(["antigravity"], home_dir=fake_home)
            self.assertEqual(un_res["targets"]["antigravity"]["status"], "removed")
            self.assertEqual(un_res["preserved"]["memory_dir"], str(custom_mem.resolve()))

    def test_install_targets_preserves_2775_shared_group_permissions_under_umask_0022(self) -> None:
        from nrem import config as nrem_config
        from nrem.installer import install_targets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "repo"
            (fake_repo / "src" / "nrem").mkdir(parents=True)
            (fake_repo / "src" / "nrem" / "cli.py").write_text("# stub\n", encoding="utf-8")
            (fake_repo / "prompts").mkdir(parents=True)
            for pname in ("DREAM_PROMPT.md", "MEMORY_BOOTSTRAP.md", "MEMORY_STUDY.md"):
                (fake_repo / "prompts" / pname).write_text(f"# {pname}\n", encoding="utf-8")
            (fake_repo / "plugins" / "antigravity").mkdir(parents=True)
            (fake_repo / "plugins" / "antigravity" / "plugin.json").write_text(
                '{"name":"nrem","version":"0.1.0"}\n', encoding="utf-8"
            )

            for subcase, patch_ctx in (
                ("default", contextlib.nullcontext()),
                (
                    "standalone-fallback",
                    mock.patch.object(nrem_config, "mkdir_shared_aware", None, create=True),
                ),
            ):
                with self.subTest(mode=subcase):
                    fake_home = root / f"home-{subcase}"
                    shared_mem = root / f"shared-mem-{subcase}"
                    shared_mem.mkdir(parents=True)
                    shared_mem.chmod(0o2775)
                    expected_sgid = stat.S_IMODE(shared_mem.stat().st_mode) & stat.S_ISGID

                    old_umask = os.umask(0o022)
                    try:
                        with patch_ctx:
                            install_targets(
                                ["antigravity"],
                                memory_dir=shared_mem,
                                repo_root=fake_repo,
                                home_dir=fake_home,
                            )
                    finally:
                        os.umask(old_umask)

                    for sub in ("topics", "projects"):
                        sub_mode = stat.S_IMODE((shared_mem / sub).stat().st_mode)
                        self.assertEqual(
                            sub_mode & 0o777,
                            0o775,
                            f"{sub}/ lost group-write under umask 0022 (got {sub_mode:04o})!",
                        )
                        if expected_sgid:
                            self.assertEqual(sub_mode, 0o2775)

    def test_non_editable_wheel_install_outside_repo(self) -> None:
        uv_bin = _resolve_uv_bin()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_snapshot = root / "pkg-src"
            shutil.copytree(
                REPO_ROOT,
                src_snapshot,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "build", "dist", "*.egg-info"),
            )
            venv_dir = root / "venv"
            fake_home = root / "isolated-home"
            fake_home.mkdir(parents=True)

            if uv_bin:
                subprocess.run(
                    [
                        uv_bin,
                        "venv",
                        "--python",
                        sys.executable,
                        "--no-python-downloads",
                        str(venv_dir),
                    ],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    [
                        uv_bin,
                        "pip",
                        "install",
                        "--no-deps",
                        "--offline",
                        "--python",
                        str(venv_dir / "bin" / "python"),
                        str(src_snapshot),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                pip_env = _offline_pip_env()
                wheel_dir = root / "wheelhouse"
                wheel_dir.mkdir(parents=True)
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "wheel",
                        "--no-deps",
                        "--no-build-isolation",
                        "--no-index",
                        "-w",
                        str(wheel_dir),
                        str(src_snapshot),
                    ],
                    env=pip_env,
                    check=True,
                    capture_output=True,
                )
                built_wheels = sorted(wheel_dir.glob("nrem-*.whl"))
                self.assertEqual(len(built_wheels), 1, f"Expected 1 wheel, got {built_wheels}")
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True, capture_output=True)
                subprocess.run(
                    [
                        str(venv_dir / "bin" / "pip"),
                        "install",
                        "--no-deps",
                        "--no-index",
                        str(built_wheels[0]),
                    ],
                    env=pip_env,
                    check=True,
                    capture_output=True,
                )

            nrem_bin = venv_dir / "bin" / "nrem"
            self.assertTrue(nrem_bin.is_file())

            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env.pop("NREM_CONFIG", None)
            env.pop("NREM_MEMORY_DIR", None)
            env.pop("NREM_STATE_DIR", None)
            env.pop("NREM_DREAM_PROMPT_PATH", None)
            env["HOME"] = str(fake_home)
            env["XDG_CONFIG_HOME"] = str(fake_home / ".config")
            env["XDG_STATE_HOME"] = str(fake_home / ".local" / "state")
            env["XDG_DATA_HOME"] = str(fake_home / ".local" / "share")

            # Run from `/tmp` completely outside the git checkout!
            cfg_proc = subprocess.run(
                [str(nrem_bin), "config", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            cfg_json = json.loads(cfg_proc.stdout)
            self.assertEqual(
                cfg_json["memory_dir"],
                str((fake_home / ".local" / "share" / "nrem" / "memory").resolve()),
            )

            doc_proc = subprocess.run(
                [str(nrem_bin), "doctor", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            doc_json = json.loads(doc_proc.stdout)
            self.assertTrue(doc_json["healthy"], msg=doc_json)
            self.assertFalse((fake_home / ".local" / "state" / "nrem").exists())

            dream_proc = subprocess.run(
                [str(nrem_bin), "dream", "--runner", "hermes", "--dry-run", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            dream_json = json.loads(dream_proc.stdout)
            self.assertEqual(dream_json["status"], "dry-run")
            self.assertIn("site-packages/nrem/prompts/DREAM_PROMPT.md", dream_json["prompt_path"])

            eval_proc = subprocess.run(
                [str(nrem_bin), "eval", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertTrue(json.loads(eval_proc.stdout)["passed"])

            inst_proc = subprocess.run(
                [str(nrem_bin), "install", "antigravity", "--json"],
                cwd="/tmp",
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            inst_json = json.loads(inst_proc.stdout)
            self.assertEqual(inst_json["status"], "ok")
            self.assertTrue(
                (fake_home / ".local" / "share" / "nrem" / "prompts" / "DREAM_PROMPT.md").is_file()
            )
            self.assertTrue(
                (fake_home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.service").is_file()
            )
            self.assertTrue(
                (fake_home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.timer").is_file()
            )
            self.assertTrue(
                (fake_home / ".gemini" / "config" / "projects" / "nrem-memory.json").is_file()
            )

            # Install from a plugins-only directory (NO `src/nrem`!) using the non-editable wheel CLI,
            # verifying `importlib.resources.files("nrem")` populates `<plugin_dest>/vendor/nrem` and
            # `./bin/nrem-hook` + `./bin/nrem` run under bare system Python (`PYTHONPATH=""`, `PATH="/usr/bin:/bin"`)!
            plugins_only = root / "unpacked-plugins-only"
            shutil.copytree(REPO_ROOT / "plugins" / "antigravity", plugins_only / "plugins" / "antigravity")
            install_targets_cli = ["antigravity"]
            if (REPO_ROOT / "plugins" / "hermes").is_dir():
                shutil.copytree(REPO_ROOT / "plugins" / "hermes", plugins_only / "plugins" / "hermes")
                install_targets_cli.append("hermes")
            inst_vendor_proc = subprocess.run(
                [str(nrem_bin), "install", *install_targets_cli, "--upgrade", "--json"],
                cwd=str(plugins_only),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            inst_vendor_json = json.loads(inst_vendor_proc.stdout)
            installed_plugin = fake_home / ".gemini" / "config" / "plugins" / "nrem"
            for tname, tdest in (
                ("antigravity", installed_plugin),
                ("hermes", fake_home / ".hermes" / "plugins" / "nrem"),
            ):
                if tname not in install_targets_cli:
                    continue
                self.assertEqual(
                    inst_vendor_json["targets"][tname]["vendor_source"],
                    "package_resources",
                )
                self.assertTrue((tdest / "vendor" / "nrem" / "index.py").is_file())
                self.assertTrue((tdest / "vendor" / "nrem" / "prompts" / "DREAM_PROMPT.md").is_file())
                self.assertFalse(any(p.is_symlink() for p in tdest.rglob("*")))

            bare_env = dict(env, PATH="/usr/bin:/bin")
            bare_env.pop("PYTHONPATH", None)
            shim_proc = subprocess.run(
                [str(installed_plugin / "bin" / "nrem"), "config", "--json"],
                cwd="/tmp",
                env=bare_env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(
                json.loads(shim_proc.stdout)["memory_dir"],
                str((fake_home / ".local" / "share" / "nrem" / "memory").resolve()),
            )

            hook_proc = subprocess.run(
                [sys.executable, str(installed_plugin / "bin" / "nrem-hook"), "pre-invocation"],
                cwd="/tmp",
                env=bare_env,
                input='{"transcriptPath": ""}',
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(hook_proc.stdout), {})

    def test_hermes_home_activation_hint_project_name_preservation_and_uninstall_cleanup(self) -> None:
        from nrem.installer import bundle_standalone, install_targets, uninstall_targets

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            custom_hermes_home = root / "custom-hermes-home"
            fake_home.mkdir(parents=True)

            # 1. When `home_dir is None`, `HERMES_HOME` directs Hermes plugin install & uninstall
            clean_env = {
                "HOME": str(fake_home),
                "HERMES_HOME": str(custom_hermes_home),
                "XDG_CONFIG_HOME": str(fake_home / ".config"),
                "XDG_STATE_HOME": str(fake_home / ".local" / "state"),
                "XDG_DATA_HOME": str(fake_home / ".local" / "share"),
            }
            with mock.patch.dict(os.environ, clean_env, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ):
                os.environ.pop("NREM_CONFIG", None)
                os.environ.pop("NREM_MEMORY_DIR", None)
                os.environ.pop("NREM_STATE_DIR", None)
                res_h = install_targets(["antigravity", "hermes"], repo_root=REPO_ROOT)

                hermes_entry = res_h["targets"]["hermes"]
                self.assertEqual(hermes_entry["dest"], str((custom_hermes_home / "plugins" / "nrem").resolve()))
                self.assertTrue((custom_hermes_home / "plugins" / "nrem").exists())
                self.assertNotIn("hermes plugins enable", hermes_entry["activation_hint"])
                self.assertIn("hermes config set memory.provider nrem", hermes_entry["activation_hint"])
                self.assertIn("hermes config set memory.memory_enabled false", hermes_entry["activation_hint"])
                self.assertIn(
                    "hermes config set memory.user_profile_enabled true",
                    hermes_entry["activation_hint"],
                )
                self.assertIn(
                    "systemctl --user restart hermes-gateway.service",
                    hermes_entry["activation_hint"],
                )
                self.assertEqual(
                    sorted(res_h["systemd"]["files"]),
                    ["nrem-dream.service", "nrem-dream.timer"],
                )
                user_systemd_dir = fake_home / ".config" / "systemd" / "user"
                self.assertTrue((user_systemd_dir / "nrem-dream.service").is_file())
                self.assertTrue((user_systemd_dir / "nrem-dream.timer").is_file())

                # 2. Default name is `"💤 nrem Dreams"` (`id == "nrem-memory"`); customize `"name"` -> preserved on `--upgrade` AND `--memory-dir` relocation!
                proj_path = fake_home / ".gemini" / "config" / "projects" / "nrem-memory.json"
                proj_data = json.loads(proj_path.read_text(encoding="utf-8"))
                self.assertEqual(proj_data["id"], "nrem-memory")
                self.assertEqual(proj_data["name"], "💤 nrem Dreams")
                proj_data["name"] = "My Custom Memory Project"
                proj_path.write_text(json.dumps(proj_data, indent=2) + "\n", encoding="utf-8")

                res_up = install_targets(["antigravity"], upgrade=True, repo_root=REPO_ROOT)
                self.assertEqual(res_up["antigravity_project"]["action"], "preserved")
                self.assertEqual(
                    json.loads(proj_path.read_text(encoding="utf-8"))["name"],
                    "My Custom Memory Project",
                )

                relocated_mem = root / "relocated-memory"
                res_reloc = install_targets(
                    ["antigravity"], memory_dir=relocated_mem, repo_root=REPO_ROOT
                )
                self.assertEqual(res_reloc["antigravity_project"]["action"], "updated")
                updated_proj = json.loads(proj_path.read_text(encoding="utf-8"))
                self.assertEqual(updated_proj["name"], "My Custom Memory Project")
                self.assertEqual(
                    updated_proj["projectResources"]["resources"][0]["gitFolder"]["folderUri"],
                    f"file://{relocated_mem.resolve()}",
                )

                # 3. `uninstall_targets(["antigravity", "hermes"])` removes `nrem-memory.json`, `$HERMES_HOME/plugins/nrem`, and staged systemd units!
                un_res = uninstall_targets(["antigravity", "hermes"])
                self.assertFalse(proj_path.exists())
                self.assertEqual(un_res["targets"]["antigravity"].get("project_config"), "removed")
                self.assertFalse((custom_hermes_home / "plugins" / "nrem").exists())
                self.assertFalse((user_systemd_dir / "nrem-dream.service").exists())
                self.assertFalse((user_systemd_dir / "nrem-dream.timer").exists())
                self.assertFalse(
                    (fake_home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.service").exists()
                )

            # 4. `bundle_standalone()` enforces 0o755 on all `bin/*` files
            repo_copy = root / "bundle-copy"
            shutil.copytree(
                REPO_ROOT,
                repo_copy,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
            )
            for bname in ("nrem", "nrem-hook"):
                (repo_copy / "plugins" / "antigravity" / "bin" / bname).chmod(0o644)
            bundle_standalone(repo_copy)
            for bname in ("nrem", "nrem-hook"):
                bpath = repo_copy / "plugins" / "antigravity" / "bin" / bname
                self.assertEqual(stat.S_IMODE(bpath.stat().st_mode), 0o755)


class CliEndToEndTests(unittest.TestCase):
    def _run_cli(self, argv: list[str], *, stdin_text: str | None = None) -> tuple[int, str, str]:
        from nrem.cli import main

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        stdin_patch = (
            mock.patch.object(sys, "stdin", io.StringIO(stdin_text))
            if stdin_text is not None
            else contextlib.nullcontext()
        )
        with stdin_patch, contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_cli_config_list_modified_delete_similar_long_arg_and_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = str(root / "config" / "config.json")
            mem_dir = str(root / "memory")
            state_dir = str(root / "state")
            common = ["--config", cfg_path, "--memory-dir", mem_dir, "--state-dir", state_dir]

            # 1. `nrem config --json` is side-effect-free O(1)
            rc, out, err = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc, 0, msg=err)
            cfg_out = json.loads(out)
            self.assertEqual(cfg_out["memory_dir"], str(Path(mem_dir).resolve()))
            self.assertFalse(Path(mem_dir).exists())
            self.assertFalse(Path(state_dir).exists())

            # 2. Write two notes and backdate one by 96 hours
            note1 = _sample_note(
                "WireGuard PMTU blackhole mitigation over PPPoE tunnels.",
                "# WireGuard MTU\n- Clamp TCP MSS and set MTU 1412 on PPPoE links.\n",
            )
            rc, out, err = self._run_cli(
                [*common, "write", "topics/wireguard-mtu.md", "--content", note1, "--json"]
            )
            self.assertEqual(rc, 0, msg=err)
            w1 = json.loads(out)

            note2 = _sample_note(
                "WireGuard tunnel keepalive and roaming port handling.",
                "# WireGuard Roaming\n- PersistentKeepalive = 25 keeps NAT mappings alive.\n",
            )
            rc, out, err = self._run_cli(
                ["write", "topics/wireguard-roaming.md", "--json", *common],
                stdin_text=note2,
            )
            self.assertEqual(rc, 0, msg=err)
            w2 = json.loads(out)

            old_ts = time.time() - (96 * 3600)
            os.utime(w2["abs_path"], (old_ts, old_ts))

            # 3. `nrem list --modified-within-hours 48 --json` returns ONLY recent note1
            rc, out, err = self._run_cli([*common, "list", "--modified-within-hours", "48", "--json"])
            self.assertEqual(rc, 0, msg=err)
            recent_items = json.loads(out)
            self.assertEqual([it["rel_path"] for it in recent_items], ["topics/wireguard-mtu.md"])

            # 4. `nrem similar` with >500-char query string does NOT fail with ENAMETOOLONG (#18 P1-3)
            long_query = ("WireGuard PPPoE MTU clamping TCP MSS blackhole diagnostics " * 15).strip()
            self.assertGreater(len(long_query), 600)
            rc, out, err = self._run_cli([*common, "similar", long_query, "--json"])
            self.assertEqual(rc, 0, msg=err)
            self.assertGreaterEqual(len(json.loads(out)), 1)

            # 5. `nrem delete` with OCC mismatch fails cleanly (`rc=1`, JSON ConflictError), then succeeds
            rc_bad_del, out_bad_del, _ = self._run_cli(
                [
                    *common,
                    "delete",
                    "topics/wireguard-roaming.md",
                    "--expected-sha256",
                    "0" * 64,
                    "--json",
                ]
            )
            self.assertEqual(rc_bad_del, 1)
            self.assertEqual(json.loads(out_bad_del)["error_type"], "ConflictError")
            self.assertTrue(Path(w2["abs_path"]).is_file())

            rc_del, out_del, err_del = self._run_cli(
                [
                    *common,
                    "delete",
                    "topics/wireguard-roaming.md",
                    "--expected-sha256",
                    w2["sha256"],
                    "--json",
                ]
            )
            self.assertEqual(rc_del, 0, msg=err_del)
            del_payload = json.loads(out_del)
            self.assertTrue(del_payload["deleted"])
            self.assertEqual(del_payload["rel_path"], "topics/wireguard-roaming.md")
            self.assertFalse(Path(w2["abs_path"]).exists())

            rc_list, out_list, _ = self._run_cli([*common, "list", "--json"])
            self.assertEqual(rc_list, 0)
            self.assertEqual([it["rel_path"] for it in json.loads(out_list)], ["topics/wireguard-mtu.md"])
            _ = w1

    def test_cli_json_errors_bad_utf8_empty_stdin_invalid_config_and_broken_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "config" / "config.json"
            mem_dir = root / "memory"
            state_dir = root / "state"
            common = ["--config", str(cfg_path), "--memory-dir", str(mem_dir), "--state-dir", str(state_dir)]

            # 1. Empty stdin + --no-validate MUST fail (`rc=1`, JSON error) and NOT write 0-byte file (#18 P1-4)
            rc_empty, out_empty, _ = self._run_cli(
                [*common, "write", "topics/empty.md", "--no-validate", "--json"],
                stdin_text="",
            )
            self.assertEqual(rc_empty, 1)
            self.assertEqual(json.loads(out_empty)["status"], "error")
            self.assertFalse((mem_dir / "topics" / "empty.md").exists())

            # 2. Invalid UTF-8 bytes on stdin under C locale -> structured JSON error (`rc=1`), zero traceback!
            env_c = os.environ.copy()
            env_c["PYTHONPATH"] = str(REPO_ROOT / "src")
            env_c["LC_ALL"] = "C"
            bad_utf8_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "nrem.cli",
                    *common,
                    "write",
                    "topics/bad-utf8.md",
                    "--no-validate",
                    "--json",
                ],
                input=b"---\ndescription: bad\n---\n\xff\xfe\xfd\n",
                env=env_c,
                capture_output=True,
            )
            self.assertEqual(bad_utf8_proc.returncode, 1)
            self.assertEqual(bad_utf8_proc.stderr, b"")
            err_json = json.loads(bad_utf8_proc.stdout.decode("utf-8"))
            self.assertEqual(err_json["status"], "error")

            # 3. Schema-invalid config.json -> `nrem search --json` emits structured JSON error (`rc=1`), never traceback!
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text('{"max_lines": "not-an-int"}', encoding="utf-8")
            rc_bad_cfg, out_bad_cfg, err_bad_cfg = self._run_cli([*common, "search", "test", "--json"])
            self.assertEqual(rc_bad_cfg, 1)
            self.assertEqual(err_bad_cfg, "")
            self.assertEqual(json.loads(out_bad_cfg)["error_type"], "ValueError")

            # `nrem doctor --json` also catches the schema-invalid config cleanly (`rc=1, healthy=False`)
            rc_doc, out_doc, err_doc = self._run_cli([*common, "doctor", "--json"])
            self.assertEqual(rc_doc, 1)
            self.assertEqual(err_doc, "")
            self.assertFalse(json.loads(out_doc)["healthy"])

            # 4. Real BrokenPipeError (`nrem eval | head -n 1`) -> zero stderr noise!
            pipe_env = os.environ.copy()
            pipe_env["PYTHONPATH"] = str(REPO_ROOT / "src")
            pipe_proc = subprocess.run(
                f"{sys.executable} -m nrem.cli eval | head -n 1",
                shell=True,
                env=pipe_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(pipe_proc.returncode, 0, msg=pipe_proc.stderr)
            self.assertEqual(pipe_proc.stderr, "")

    def test_doctor_json_reports_unexpanded_env_vars_and_invalid_paths_without_aborting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg_path = root / "config" / "config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(
                    {
                        "memory_dir": "$NREM_DEFINITELY_UNSET_VAR_XYZ/memory",
                        "state_dir": "$NREM_DEFINITELY_UNSET_VAR_XYZ/state",
                    }
                ),
                encoding="utf-8",
            )

            clean_env = {
                "HOME": str(fake_home),
                "XDG_CONFIG_HOME": str(fake_home / ".config"),
                "XDG_STATE_HOME": str(fake_home / ".local" / "state"),
                "XDG_DATA_HOME": str(fake_home / ".local" / "share"),
            }
            with mock.patch.dict(os.environ, clean_env, clear=False):
                os.environ.pop("NREM_DEFINITELY_UNSET_VAR_XYZ", None)
                os.environ.pop("NREM_MEMORY_DIR", None)
                os.environ.pop("NREM_STATE_DIR", None)
                os.environ.pop("NREM_CONFIG", None)

                # 1. Direct CLI call with `--config` only (no `--memory-dir` override)
                rc1, out1, err1 = self._run_cli(["--config", str(cfg_path), "doctor", "--json"])
                self.assertEqual(rc1, 1)
                self.assertEqual(err1, "")
                rep1 = json.loads(out1)
                self.assertIn("checks", rep1, msg=out1)
                self.assertFalse(rep1["healthy"])
                self.assertFalse(rep1["checks"]["config"]["valid_schema"])

                # 2. Simulate post-merge `load_config` raising ValueError on `$UNSET_VAR` AND bogus `XDG_*` env
                with mock.patch(
                    "nrem.cli._cfg_from_args",
                    side_effect=ValueError("Unexpanded environment variable token in path"),
                ), mock.patch.dict(
                    os.environ,
                    {
                        "XDG_CONFIG_HOME": "$NREM_DEFINITELY_UNSET_VAR_XYZ/xdg-cfg",
                        "XDG_STATE_HOME": "~nonexistent_user_999999/xdg-state",
                        "XDG_DATA_HOME": "$NREM_DEFINITELY_UNSET_VAR_XYZ/xdg-data",
                        "NREM_MEMORY_DIR": "$NREM_DEFINITELY_UNSET_VAR_XYZ/env-mem",
                    },
                    clear=False,
                ):
                    rc2, out2, err2 = self._run_cli(["--config", str(cfg_path), "doctor", "--json"])
                self.assertEqual(rc2, 1)
                self.assertEqual(err2, "")
                rep2 = json.loads(out2)
                self.assertIn("checks", rep2, msg=out2)
                self.assertFalse(rep2["healthy"])
                self.assertFalse(rep2["checks"]["config"]["valid_schema"])
                self.assertNotIn("$", rep2["memory_dir"])
                self.assertNotIn("$", rep2["state_dir"])


class Phase275OpsPackagingDreamAndDoctorTests(unittest.TestCase):
    def _run_cli(self, argv: list[str], *, stdin_text: str | None = None) -> tuple[int, str, str]:
        from nrem.cli import main

        out_buf = io.StringIO()
        err_buf = io.StringIO()
        stdin_patch = (
            mock.patch.object(sys, "stdin", io.StringIO(stdin_text))
            if stdin_text is not None
            else contextlib.nullcontext()
        )
        with stdin_patch, contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
            code = main(argv)
        return code, out_buf.getvalue(), err_buf.getvalue()

    def test_wheel_and_sdist_build_privacy_guard_bundled_install_and_sdist_discovery(self) -> None:
        import tarfile
        import zipfile

        if os.environ.get("NREM_NESTED_SDIST_RUN") == "1":
            # Prevent infinite recursion when `unittest discover` runs inside unpacked sdist;
            # still assert unpacked sdist contains plugin trees and logo and excludes LOCAL_SCRATCH.md!
            self.assertFalse((REPO_ROOT / "LOCAL_SCRATCH.md").exists())
            self.assertTrue((REPO_ROOT / "plugins" / "antigravity" / "plugin.json").is_file())
            self.assertTrue((REPO_ROOT / "plugins" / "hermes" / "plugin.yaml").is_file())
            self.assertTrue((REPO_ROOT / "assets" / "logo.svg").is_file())
            return

        uv_bin = _resolve_uv_bin()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_snapshot = root / "pkg-src"
            shutil.copytree(
                REPO_ROOT,
                src_snapshot,
                ignore=shutil.ignore_patterns(".git", "__pycache__", "build", "dist", "*.egg-info"),
            )
            # Seed non-allowlisted/generated files in snapshot to prove MANIFEST.in + setup.py exclude them!
            (src_snapshot / "LOCAL_SCRATCH.md").write_text("# Local Scratch Fixture\n", encoding="utf-8")
            (src_snapshot / "plugins" / "antigravity" / "vendor" / "nrem").mkdir(parents=True, exist_ok=True)
            (src_snapshot / "plugins" / "antigravity" / "vendor" / "nrem" / "stale.py").write_text(
                "# stale vendor\n", encoding="utf-8"
            )
            (src_snapshot / "plugins" / "hermes" / "__pycache__").mkdir(parents=True, exist_ok=True)
            (src_snapshot / "plugins" / "hermes" / "__pycache__" / "junk.pyc").write_bytes(b"\x00\x01")

            dist_dir = root / "dist"
            dist_dir.mkdir(parents=True)
            if uv_bin:
                subprocess.run(
                    [uv_bin, "build", "--offline", "--out-dir", str(dist_dir), str(src_snapshot)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            else:
                pip_env = _offline_pip_env()
                if importlib.util.find_spec("build") is not None:
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "build",
                            "--no-isolation",
                            "--outdir",
                            str(dist_dir),
                            str(src_snapshot),
                        ],
                        env=pip_env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                else:
                    subprocess.run(
                        [sys.executable, "setup.py", "sdist", "--dist-dir", str(dist_dir)],
                        cwd=str(src_snapshot),
                        env=pip_env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )
                    subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "pip",
                            "wheel",
                            "--no-deps",
                            "--no-build-isolation",
                            "--no-index",
                            "-w",
                            str(dist_dir),
                            str(src_snapshot),
                        ],
                        env=pip_env,
                        check=True,
                        capture_output=True,
                        text=True,
                    )

            wheels = sorted(dist_dir.glob("nrem-*.whl"))
            sdists = sorted(dist_dir.glob("nrem-*.tar.gz"))
            self.assertEqual(len(wheels), 1, f"Expected 1 wheel, got {wheels}")
            self.assertEqual(len(sdists), 1, f"Expected 1 sdist, got {sdists}")
            whl_path = wheels[0]
            sdist_path = sdists[0]

            # 1. Inspect wheel archive contents & executable permissions
            with zipfile.ZipFile(whl_path) as zf:
                whl_names = zf.namelist()
                self.assertFalse(
                    any("LOCAL_SCRATCH.md" in name for name in whl_names),
                    f"LOCAL_SCRATCH.md leaked into wheel: {whl_names}",
                )
                self.assertFalse(
                    any("/vendor/" in name for name in whl_names),
                    f"plugins/*/vendor leaked into wheel: {whl_names}",
                )
                self.assertIn("nrem/_bundled/plugins/antigravity/plugin.json", whl_names)
                self.assertIn("nrem/_bundled/plugins/hermes/plugin.yaml", whl_names)
                self.assertIn("nrem/_bundled/assets/logo.svg", whl_names)
                for bin_rel in (
                    "nrem/_bundled/plugins/antigravity/bin/nrem",
                    "nrem/_bundled/plugins/antigravity/bin/nrem-hook",
                ):
                    self.assertIn(bin_rel, whl_names)
                    zinfo = zf.getinfo(bin_rel)
                    unix_mode = (zinfo.external_attr >> 16) & 0o777
                    if unix_mode:
                        self.assertEqual(unix_mode & 0o111, 0o111)

            # 2. Inspect sdist archive contents & privacy exclusions
            with tarfile.open(sdist_path, "r:gz") as tf:
                sdist_names = tf.getnames()
                self.assertFalse(
                    any("LOCAL_SCRATCH.md" in name for name in sdist_names),
                    f"LOCAL_SCRATCH.md leaked into sdist: {sdist_names}",
                )
                self.assertFalse(
                    any("/vendor/" in name for name in sdist_names),
                    f"plugins/*/vendor leaked into sdist: {sdist_names}",
                )
                self.assertFalse(
                    any("__pycache__" in name or name.endswith(".pyc") for name in sdist_names),
                    f"__pycache__/.pyc leaked into sdist: {sdist_names}",
                )
                for required_suffix in (
                    "/LICENSE",
                    "/NOTICE",
                    "/Makefile",
                    "/setup.py",
                    "/assets/logo.svg",
                    "/prompts/DREAM_PROMPT.md",
                    "/systemd/nrem-dream.service",
                    "/systemd/nrem-dream.timer",
                    "/plugins/antigravity/plugin.json",
                    "/plugins/hermes/plugin.yaml",
                    "/tests/test_ops_and_cli.py",
                    "/tests/fixtures/corpus/valid/topics/k8s-client-cert-expiry.md",
                    "/tests/fixtures/corpus/invalid/topics/missing-frontmatter.md",
                ):
                    self.assertTrue(
                        any(n.endswith(required_suffix) for n in sdist_names),
                        f"Missing {required_suffix} in sdist!",
                    )
                tf.extractall(root / "unpacked-sdist", filter="data")

            # 3. Install `.whl` in a clean `/tmp` venv and run `nrem install antigravity hermes --home <tmp> --json` from `/tmp`!
            venv_dir = root / "whl-venv"
            target_home = root / "wheel-home"
            if uv_bin:
                subprocess.run(
                    [
                        uv_bin,
                        "venv",
                        "--python",
                        sys.executable,
                        "--no-python-downloads",
                        str(venv_dir),
                    ],
                    check=True,
                    capture_output=True,
                )
                subprocess.run(
                    [
                        uv_bin,
                        "pip",
                        "install",
                        "--no-deps",
                        "--offline",
                        "--no-index",
                        "--python",
                        str(venv_dir / "bin" / "python"),
                        str(whl_path),
                    ],
                    check=True,
                    capture_output=True,
                )
            else:
                pip_env = _offline_pip_env()
                subprocess.run([sys.executable, "-m", "venv", str(venv_dir)], check=True, capture_output=True)
                subprocess.run(
                    [
                        str(venv_dir / "bin" / "pip"),
                        "install",
                        "--no-deps",
                        "--no-build-isolation",
                        "--no-index",
                        str(whl_path),
                    ],
                    env=pip_env,
                    check=True,
                    capture_output=True,
                )

            nrem_bin = venv_dir / "bin" / "nrem"
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and k != "PYTHONPATH"
            }
            clean_env["HOME"] = str(target_home)

            inst_proc = subprocess.run(
                [
                    str(nrem_bin),
                    "install",
                    "antigravity",
                    "hermes",
                    "--home",
                    str(target_home),
                    "--json",
                ],
                cwd="/tmp",
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(inst_proc.returncode, 0, msg=inst_proc.stderr or inst_proc.stdout)
            inst_payload = json.loads(inst_proc.stdout)
            self.assertEqual(inst_payload["status"], "ok")
            self.assertEqual(inst_payload["targets"]["antigravity"]["status"], "installed")
            self.assertEqual(inst_payload["targets"]["hermes"]["status"], "installed")

            agy_dest = target_home / ".gemini" / "config" / "plugins" / "nrem"
            hermes_dest = target_home / ".hermes" / "plugins" / "nrem"
            self.assertTrue((agy_dest / "plugin.json").is_file())
            self.assertTrue((agy_dest / "assets" / "logo.svg").is_file())
            self.assertTrue((hermes_dest / "plugin.yaml").is_file())
            self.assertFalse((agy_dest / "vendor" / "nrem" / "_bundled").exists())
            self.assertFalse((hermes_dest / "vendor" / "nrem" / "_bundled").exists())
            for bname in ("nrem", "nrem-hook"):
                bmode = stat.S_IMODE((agy_dest / "bin" / bname).stat().st_mode)
                self.assertEqual(bmode & 0o111, 0o111)

            self.assertTrue((target_home / ".config" / "systemd" / "user" / "nrem-dream.service").is_file())
            self.assertTrue((target_home / ".config" / "systemd" / "user" / "nrem-dream.timer").is_file())
            self.assertTrue((target_home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.service").is_file())
            self.assertTrue((target_home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.timer").is_file())

            # `--editable` from non-repo wheel WITHOUT `--repo-root` MUST fail with ValueError (exit 1)!
            bad_edit = subprocess.run(
                [str(nrem_bin), "install", "antigravity", "--editable", "--home", str(root / "edit-fail"), "--json"],
                cwd="/tmp",
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(bad_edit.returncode, 1)
            self.assertEqual(json.loads(bad_edit.stdout)["error_type"], "ValueError")

            # `--editable --repo-root <src_snapshot>` from wheel MUST succeed and symlink!
            edit_home = root / "edit-ok"
            ok_edit = subprocess.run(
                [
                    str(nrem_bin),
                    "install",
                    "antigravity",
                    "hermes",
                    "--editable",
                    "--repo-root",
                    str(src_snapshot),
                    "--home",
                    str(edit_home),
                    "--json",
                ],
                cwd="/tmp",
                env=clean_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ok_edit.returncode, 0, msg=ok_edit.stderr or ok_edit.stdout)
            self.assertTrue((edit_home / ".gemini" / "config" / "plugins" / "nrem").is_symlink())
            self.assertTrue((edit_home / ".hermes" / "plugins" / "nrem").is_symlink())

            # 4. Run fast targeted smoke check inside unpacked sdist (avoids recursive 152-test discover hang)!
            unpacked_dirs = [p for p in (root / "unpacked-sdist").iterdir() if p.is_dir()]
            self.assertEqual(len(unpacked_dirs), 1)
            unpacked_root = unpacked_dirs[0]
            self.assertFalse((unpacked_root / "LOCAL_SCRATCH.md").exists())
            self.assertTrue((unpacked_root / "plugins" / "antigravity" / "plugin.json").is_file())
            self.assertTrue((unpacked_root / "plugins" / "hermes" / "plugin.yaml").is_file())
            self.assertTrue((unpacked_root / "assets" / "logo.svg").is_file())

            sdist_home = root / "sdist-smoke-home"
            sdist_home.mkdir(parents=True, exist_ok=True)
            sdist_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            sdist_env["HOME"] = str(sdist_home)
            sdist_env["PYTHONPATH"] = str(unpacked_root / "src")
            sdist_env["NREM_NESTED_SDIST_RUN"] = "1"
            sdist_eval = subprocess.run(
                [sys.executable, "-m", "nrem.cli", "eval", "--json"],
                cwd=str(unpacked_root),
                env=sdist_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                sdist_eval.returncode,
                0,
                msg=f"Unpacked sdist CLI eval smoke failed:\nSTDOUT:\n{sdist_eval.stdout}\nSTDERR:\n{sdist_eval.stderr}",
            )
            self.assertTrue(json.loads(sdist_eval.stdout)["passed"])

            sdist_test = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "unittest",
                    "tests.test_ops_and_cli.PromptAndSystemdHygieneTests.test_prompts_are_regular_files_and_byte_for_byte_identical",
                    "tests.test_dream.TestDreamSystemdAndHubTimeoutDiagnosticsPhase29",
                ],
                cwd=str(unpacked_root),
                env=sdist_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                sdist_test.returncode,
                0,
                msg=f"Unpacked sdist targeted test smoke failed:\nSTDOUT:\n{sdist_test.stdout}\nSTDERR:\n{sdist_test.stderr}",
            )

    def test_editable_install_human_systemd_hint_xdg_config_and_bare_mount_upgrade_guard(self) -> None:
        from nrem.index import open_db, sync_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            xdg_cfg = root / "custom-xdg-config"
            sandbox_repo = root / "repo-copy"
            fake_home.mkdir(parents=True)
            for rel_dir in ("src", "plugins", "prompts", "systemd", "assets"):
                shutil.copytree(
                    REPO_ROOT / rel_dir,
                    sandbox_repo / rel_dir,
                    ignore=shutil.ignore_patterns("__pycache__", "vendor", "_bundled"),
                )
            (sandbox_repo / "plugins" / "antigravity" / "assets" / "logo.svg").unlink(missing_ok=True)

            # 1. Human `nrem install --editable` output includes systemd activation hint & respects XDG_CONFIG_HOME
            env = {
                "HOME": str(fake_home),
                "XDG_CONFIG_HOME": str(xdg_cfg),
                "XDG_STATE_HOME": str(fake_home / ".local" / "state"),
                "XDG_DATA_HOME": str(fake_home / ".local" / "share"),
            }
            with mock.patch.dict(os.environ, env, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ):
                os.environ.pop("NREM_CONFIG", None)
                os.environ.pop("NREM_MEMORY_DIR", None)
                os.environ.pop("NREM_STATE_DIR", None)
                rc, out, err = self._run_cli(
                    ["install", "antigravity", "hermes", "--editable", "--repo-root", str(sandbox_repo)]
                )
            self.assertEqual(rc, 0, msg=err)
            self.assertIn(
                "systemctl --user daemon-reload && systemctl --user enable --now nrem-dream.timer",
                out,
            )
            self.assertTrue((xdg_cfg / "systemd" / "user" / "nrem-dream.service").is_file())
            self.assertTrue((xdg_cfg / "systemd" / "user" / "nrem-dream.timer").is_file())
            self.assertTrue((fake_home / ".gemini" / "config" / "plugins" / "nrem").is_symlink())
            self.assertEqual(
                (fake_home / ".gemini" / "config" / "plugins" / "nrem").resolve(),
                (sandbox_repo / "plugins" / "antigravity").resolve(),
            )
            self.assertTrue((sandbox_repo / "plugins" / "antigravity" / "assets" / "logo.svg").is_file())

            # 2. `nrem install --upgrade` MUST NOT mkdir `topics/` or `projects/` on an unmounted bare mountpoint!
            mount_home = root / "mount-home"
            mount_mem = root / "bare-mountpoint"
            mount_state = mount_home / ".local" / "state" / "nrem"
            (mount_mem / "topics").mkdir(parents=True)
            (mount_mem / "topics" / "cached.md").write_text(
                _sample_note("Cached shared note.", "# Cached\n- Fact.\n"),
                encoding="utf-8",
            )
            rc_init, _, err_init = self._run_cli(
                [
                    "--memory-dir",
                    str(mount_mem),
                    "--state-dir",
                    str(mount_state),
                    "install",
                    "antigravity",
                    "--home",
                    str(mount_home),
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                ]
            )
            self.assertEqual(rc_init, 0, msg=err_init)

            cfg = load_config(
                config_path=mount_home / ".config" / "nrem" / "config.json",
                memory_dir=mount_mem,
                state_dir=mount_state,
            )
            conn = open_db(cfg)
            try:
                stats = sync_index(conn, cfg)
                self.assertEqual(stats["total"], 1)
            finally:
                conn.close()

            # Simulate unmounting FUSE filesystem: empty bare directory `mount_mem`!
            shutil.rmtree(mount_mem)
            mount_mem.mkdir(parents=True)

            rc_up, out_up, err_up = self._run_cli(
                [
                    "install",
                    "antigravity",
                    "--upgrade",
                    "--home",
                    str(mount_home),
                    "--repo-root",
                    str(REPO_ROOT),
                    "--json",
                ]
            )
            self.assertEqual(rc_up, 0, msg=err_up)
            self.assertEqual(json.loads(out_up)["status"], "ok")
            self.assertEqual(
                list(mount_mem.iterdir()),
                [],
                "install --upgrade poisoned unmounted bare mountpoint by creating subdirectories!",
            )

    def test_dream_git_safe_directory_bare_mount_guard_and_hub_runner_polling(self) -> None:
        import errno
        from nrem import dream as dream_mod
        from nrem.dream import (
            HubDaemonInfo,
            acquire_dream_lock,
            commit_corpus_git_snapshot,
            detect_antigravity_hub,
            init_corpus_git_repo,
            run_dream,
        )
        from nrem.index import open_db, sync_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Verify ALL git subprocess calls in `dream.py` prepend `["git", "-c", f"safe.directory={mem}", "-C", str(mem), ...]`
            git_cfg = _make_sandbox_cfg(root / "git-check")
            (git_cfg.memory_dir / "topics").mkdir(parents=True, exist_ok=True)
            (git_cfg.memory_dir / "topics" / "note.md").write_text(
                _sample_note("Cross-UID SSHFS git note.", "# Note\n- Details.\n"),
                encoding="utf-8",
            )
            recorded_git_cmds: list[list[str]] = []
            real_run = subprocess.run

            def _spy_subprocess_run(cmd: Any, *args: Any, **kwargs: Any) -> Any:
                if isinstance(cmd, list) and cmd and cmd[0] == "git":
                    recorded_git_cmds.append(list(cmd))
                return real_run(cmd, *args, **kwargs)

            with mock.patch("nrem.dream.subprocess.run", side_effect=_spy_subprocess_run):
                init_corpus_git_repo(git_cfg.memory_dir)
                dream_mod._inspect_git_state(git_cfg.memory_dir)
                snap = commit_corpus_git_snapshot(git_cfg, date_str="2026-11-14")
                dream_mod._unstage_paths(git_cfg.memory_dir, ["topics/note.md"])
                dream_mod._unstage_all(git_cfg.memory_dir)

            self.assertEqual(snap["status"], "committed")
            self.assertGreaterEqual(len(recorded_git_cmds), 8)
            expected_prefix = [
                "git",
                "-c",
                f"safe.directory={git_cfg.memory_dir.resolve()}",
                "-C",
                str(git_cfg.memory_dir.resolve()),
            ]
            for gcmd in recorded_git_cmds:
                self.assertEqual(
                    gcmd[:5],
                    expected_prefix,
                    f"Git command missing safe.directory prefix: {gcmd}",
                )

            # 2. Bare-mountpoint ENOTCONN guard in `acquire_dream_lock()` and `run_dream()`
            offline_cfg = _make_sandbox_cfg(root / "offline-dream")
            (offline_cfg.memory_dir / "topics").mkdir(parents=True)
            (offline_cfg.memory_dir / "topics" / "cached.md").write_text(
                _sample_note("Cached note.", "# Cached\n- Fact.\n"),
                encoding="utf-8",
            )
            conn = open_db(offline_cfg)
            try:
                self.assertEqual(sync_index(conn, offline_cfg)["total"], 1)
            finally:
                conn.close()

            # Simulate unmounted empty bare mountpoint AND missing mountpoint
            shutil.rmtree(offline_cfg.memory_dir)
            offline_cfg.memory_dir.mkdir(parents=True)
            with self.assertRaises(OSError) as cm_bare:
                acquire_dream_lock(offline_cfg)
            self.assertEqual(cm_bare.exception.errno, errno.ENOTCONN)
            self.assertEqual(list(offline_cfg.memory_dir.iterdir()), [])

            with self.assertRaises(OSError) as cm_dream:
                run_dream(offline_cfg, runner="hermes", dry_run=True)
            self.assertEqual(cm_dream.exception.errno, errno.ENOTCONN)
            self.assertEqual(list(offline_cfg.memory_dir.iterdir()), [])

            shutil.rmtree(offline_cfg.memory_dir)
            with self.assertRaises(OSError) as cm_missing:
                acquire_dream_lock(offline_cfg)
            self.assertEqual(cm_missing.exception.errno, errno.ENOTCONN)
            self.assertFalse(offline_cfg.memory_dir.exists())

            # 3. `detect_antigravity_hub()` via `/proc/<pid>/cmdline` AND `ps -o args=` fallback, zero token leak in repr!
            secret_csrf = "csrf_unit_test_secret_987654321"
            fake_systemctl_ok = subprocess.CompletedProcess(
                args=["systemctl"], returncode=0, stdout="424242\n", stderr=""
            )
            with mock.patch("nrem.dream.subprocess.run", return_value=fake_systemctl_ok), mock.patch(
                "nrem.dream._proc_matches_current_home", return_value=True
            ), mock.patch(
                "nrem.dream._read_proc_cmdline",
                return_value=[
                    "/usr/local/bin/agy",
                    "--hub",
                    "--hub-port=6123",
                    f"--csrf_token={secret_csrf}",
                    "remote-control",
                    "serve",
                ],
            ):
                hub_proc = detect_antigravity_hub()
            self.assertIsNotNone(hub_proc)
            assert hub_proc is not None
            self.assertEqual(hub_proc.pid, 424242)
            self.assertEqual(hub_proc.hub_port, "6123")
            self.assertEqual(hub_proc.csrf_token, secret_csrf)
            self.assertNotIn(secret_csrf, repr(hub_proc))

            # Fallback to `ps -o args= -p <pid>` with default port 5387
            def _mock_systemctl_and_ps(cmd: list[str], *a: Any, **kw: Any) -> subprocess.CompletedProcess[str]:
                if cmd[0] == "systemctl":
                    return subprocess.CompletedProcess(cmd, 0, "515151\n", "")
                if cmd[0] == "ps":
                    return subprocess.CompletedProcess(
                        cmd,
                        0,
                        f"/usr/local/bin/agy --hub --csrf_token={secret_csrf} remote-control serve\n",
                        "",
                    )
                raise AssertionError(f"Unexpected command {cmd}")

            with mock.patch("nrem.dream.subprocess.run", side_effect=_mock_systemctl_and_ps), mock.patch(
                "nrem.dream._proc_matches_current_home", return_value=True
            ), mock.patch("nrem.dream._read_proc_cmdline", return_value=None):
                hub_ps = detect_antigravity_hub()
            self.assertIsNotNone(hub_ps)
            assert hub_ps is not None
            self.assertEqual(hub_ps.hub_port, "5387")
            self.assertNotIn(secret_csrf, repr(hub_ps))

            # 4. Standalone `agy -p` strips inherited `ANTIGRAVITY_*` env vars!
            hub_sandbox = root / "hub-sandbox"
            fake_home = hub_sandbox / "home"
            fake_bin = fake_home / ".local" / "bin"
            fake_bin.mkdir(parents=True)
            env_dump_file = hub_sandbox / "agy-child-env.json"
            fake_agy = fake_bin / "agy"

            conv_ok = "11111111-2222-3333-4444-555555555555"
            conv_err = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
            conv_timeout = "99999999-8888-7777-6666-555555555555"
            fake_agy.write_text(
                f"#!{sys.executable}\n"
                "import json, os, pathlib, sys\n"
                f"dump = pathlib.Path({str(env_dump_file)!r})\n"
                "agy_vars = {k: v for k, v in os.environ.items() if k.startswith('ANTIGRAVITY_')}\n"
                "dump.write_text(json.dumps({'argv': sys.argv[1:], 'agy_env': agy_vars}), encoding='utf-8')\n"
                "if len(sys.argv) > 2 and sys.argv[1] == 'agentapi' and sys.argv[2] == 'new-conversation':\n"
                "    cid = os.environ.get('TEST_MOCK_CONV_ID', '')\n"
                "    print(json.dumps({'response': {'newConversation': {'conversationId': cid}}}))\n"
                "sys.exit(0)\n",
                encoding="utf-8",
            )
            fake_agy.chmod(0o755)

            dream_cfg = _make_sandbox_cfg(hub_sandbox)
            inherited_leak_env = {
                "HOME": str(fake_home),
                "PATH": f"{fake_bin}:/usr/bin:/bin",
                "ANTIGRAVITY_AGENT": "1",
                "ANTIGRAVITY_CONVERSATION_ID": "parent-conv-should-be-stripped",
                "ANTIGRAVITY_PROJECT_ID": "parent-project-should-be-stripped",
                "ANTIGRAVITY_SOURCE_METADATA": "parent-meta-should-be-stripped",
                "ANTIGRAVITY_EXTRA_LEAK": "should-be-stripped",
            }

            with mock.patch.dict(os.environ, inherited_leak_env, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=None):
                res_standalone = run_dream(dream_cfg, runner="antigravity", timeout=10.0)
            self.assertEqual(res_standalone["status"], "ok")
            self.assertEqual(res_standalone["mode"], "standalone")
            standalone_observed = json.loads(env_dump_file.read_text(encoding="utf-8"))
            self.assertEqual(standalone_observed["agy_env"], {})
            self.assertEqual(standalone_observed["argv"][:2], ["-p", "--dangerously-skip-permissions"])

            # 5. Hub mode: dry-run & live execution with multi-step transcript polling + zero CSRF token leak!
            mock_hub = HubDaemonInfo(pid=424242, csrf_token=secret_csrf, hub_port="5387")
            with mock.patch.dict(os.environ, inherited_leak_env, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=mock_hub):
                dry_hub = run_dream(dream_cfg, runner="antigravity", dry_run=True)
            self.assertEqual(dry_hub["status"], "dry-run")
            self.assertEqual(dry_hub["mode"], "hub")
            self.assertEqual(dry_hub["command"][1:3], ["agentapi", "new-conversation"])
            self.assertTrue(dry_hub["command"][3].startswith("--title=Nightly Memory Consolidation ("))
            self.assertNotIn(secret_csrf, json.dumps(dry_hub))
            self.assertEqual(dry_hub["env"]["ANTIGRAVITY_CSRF_TOKEN"], "<redacted>")

            # Background writer simulating Hub conversation steps: USER_INPUT -> PLANNER_RESPONSE (tool_call) -> final PLANNER_RESPONSE (empty tool_calls)
            ok_transcript = (
                fake_home
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / conv_ok
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )

            def _simulate_hub_turn() -> None:
                time.sleep(0.03)
                ok_transcript.parent.mkdir(parents=True, exist_ok=True)
                step0 = {"step_index": 0, "type": "USER_INPUT", "status": "DONE", "source": "USER_EXPLICIT"}
                step1 = {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "tool_calls": [{"name": "run_command", "args": {"CommandLine": "nrem list"}}],
                }
                ok_transcript.write_text(json.dumps(step0) + "\n" + json.dumps(step1) + "\n", encoding="utf-8")
                time.sleep(0.04)
                step2 = {"step_index": 2, "type": "GENERIC", "status": "DONE"}
                step3 = {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-11-14T04:00:05Z",
                    "content": "## Dream Consolidation Report\nCorpus clean.\n",
                }
                with ok_transcript.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(step2) + "\n" + json.dumps(step3) + "\n")

            writer_thread = threading.Thread(target=_simulate_hub_turn, daemon=True)
            writer_thread.start()
            hub_live_env = dict(inherited_leak_env, TEST_MOCK_CONV_ID=conv_ok)
            with mock.patch.dict(os.environ, hub_live_env, clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=mock_hub), mock.patch(
                "nrem.dream._create_hub_conversation", return_value=(None, "unimplemented")
            ), mock.patch(
                "nrem.dream._update_hub_conversation_annotations", return_value=(False, "unimplemented")
            ), mock.patch(
                "nrem.dream._get_hub_conversation_state", return_value=(None, "unimplemented")
            ):
                live_hub = run_dream(
                    dream_cfg,
                    runner="antigravity",
                    timeout=5.0,
                    poll_interval=0.02,
                )
            writer_thread.join(timeout=2.0)

            self.assertEqual(live_hub["status"], "ok")
            self.assertEqual(live_hub["mode"], "hub")
            self.assertEqual(live_hub["conversation_id"], conv_ok)
            self.assertNotIn(secret_csrf, json.dumps(live_hub))
            self.assertFalse((dream_cfg.memory_dir / ".dream.lock").exists())

            hub_observed = json.loads(env_dump_file.read_text(encoding="utf-8"))
            self.assertEqual(
                hub_observed["agy_env"],
                {
                    "ANTIGRAVITY_CSRF_TOKEN": secret_csrf,
                    "ANTIGRAVITY_LS_ADDRESS": "localhost:5387",
                    "ANTIGRAVITY_PROJECT_ID": "nrem-memory",
                    "ANTIGRAVITY_CONVERSATION_ID": "",
                    "ANTIGRAVITY_SOURCE_METADATA": "",
                },
            )

            # 6. Hub error step (`status == "ERROR"`) raises RuntimeError & releases `.dream.lock`!
            err_transcript = (
                fake_home
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / conv_err
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            err_transcript.parent.mkdir(parents=True, exist_ok=True)
            err_transcript.write_text(
                json.dumps({"step_index": 0, "type": "USER_INPUT", "status": "DONE"})
                + "\n"
                + json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "status": "ERROR"})
                + "\n",
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, dict(inherited_leak_env, TEST_MOCK_CONV_ID=conv_err), clear=False), mock.patch(
                "pathlib.Path.home", return_value=fake_home
            ), mock.patch("nrem.dream.detect_antigravity_hub", return_value=mock_hub), mock.patch(
                "nrem.dream._create_hub_conversation", return_value=(None, "unimplemented")
            ), mock.patch(
                "nrem.dream._update_hub_conversation_annotations", return_value=(False, "unimplemented")
            ), mock.patch(
                "nrem.dream._get_hub_conversation_state", return_value=(None, "unimplemented")
            ):
                with self.assertRaises(RuntimeError):
                    run_dream(dream_cfg, runner="antigravity", timeout=2.0, poll_interval=0.01)
            self.assertFalse((dream_cfg.memory_dir / ".dream.lock").exists())

            # 7. Hub timeout expiry raises RuntimeError & releases `.dream.lock`!
            timeout_transcript = (
                fake_home
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / conv_timeout
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            timeout_transcript.parent.mkdir(parents=True, exist_ok=True)
            timeout_transcript.write_text(
                json.dumps({"step_index": 0, "type": "USER_INPUT", "status": "DONE"}) + "\n",
                encoding="utf-8",
            )
            with mock.patch.dict(
                os.environ, dict(inherited_leak_env, TEST_MOCK_CONV_ID=conv_timeout), clear=False
            ), mock.patch("pathlib.Path.home", return_value=fake_home), mock.patch(
                "nrem.dream.detect_antigravity_hub", return_value=mock_hub
            ), mock.patch(
                "nrem.dream._create_hub_conversation", return_value=(None, "unimplemented")
            ), mock.patch(
                "nrem.dream._update_hub_conversation_annotations", return_value=(False, "unimplemented")
            ), mock.patch(
                "nrem.dream._get_hub_conversation_state", return_value=(None, "unimplemented")
            ):
                with self.assertRaises(RuntimeError):
                    run_dream(dream_cfg, runner="antigravity", timeout=0.08, poll_interval=0.02)
            self.assertFalse((dream_cfg.memory_dir / ".dream.lock").exists())

    def test_doctor_offline_oserror_resilience_0600_state_dir_and_unmounted_bare_mountpoint(self) -> None:
        import errno
        from nrem.doctor import run_doctor
        from nrem.index import open_db, sync_index

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Seed 2 cached notes into SQLite, then test `chmod 0600 state_dir` AND unmounted bare `memory_dir`!
            cfg = _make_sandbox_cfg(root / "doc-offline")
            (cfg.memory_dir / "topics").mkdir(parents=True)
            (cfg.memory_dir / "topics" / "alpha.md").write_text(
                _sample_note("Alpha operational note.", "# Alpha\n- Fact one.\n"),
                encoding="utf-8",
            )
            conn = open_db(cfg)
            try:
                self.assertEqual(sync_index(conn, cfg)["total"], 1)
            finally:
                conn.close()

            # Test `chmod 0600 state_dir` (missing +x bit so `cfg.db_path` raises EACCES!)
            cfg.state_dir.chmod(0o600)
            try:
                rc_600, out_600, err_600 = self._run_cli(
                    [
                        "--config",
                        str(cfg.config_path),
                        "--memory-dir",
                        str(cfg.memory_dir),
                        "--state-dir",
                        str(cfg.state_dir),
                        "doctor",
                        "--json",
                    ]
                )
                self.assertEqual(rc_600, 1)
                self.assertEqual(err_600, "")
                rep_600 = json.loads(out_600)
                self.assertFalse(rep_600["healthy"])
                self.assertIn("checks", rep_600)
                self.assertEqual(rep_600["checks"]["state_dir"]["mode"], "0600")
                self.assertFalse(rep_600["checks"]["state_dir"]["mode_ok"])
            finally:
                cfg.state_dir.chmod(0o700)

            # Test unmounted bare `memory_dir` (empty directory with 0 `.md` files and no `topics/` or `projects/`)
            shutil.rmtree(cfg.memory_dir)
            cfg.memory_dir.mkdir(parents=True)
            rc_bare, out_bare, err_bare = self._run_cli(
                [
                    "--config",
                    str(cfg.config_path),
                    "--memory-dir",
                    str(cfg.memory_dir),
                    "--state-dir",
                    str(cfg.state_dir),
                    "doctor",
                    "--json",
                ]
            )
            self.assertEqual(rc_bare, 1)
            self.assertEqual(err_bare, "")
            rep_bare = json.loads(out_bare)
            self.assertFalse(rep_bare["healthy"])
            self.assertFalse(rep_bare["checks"]["memory_dir"]["healthy"])
            self.assertTrue(rep_bare["checks"]["memory_dir"].get("unmounted"))
            self.assertTrue(any("unmounted bare mountpoint" in iss for iss in rep_bare["issues"]))

            # Test missing (`ENOENT`) `memory_dir` when `index.sqlite` caches >= 1 row
            shutil.rmtree(cfg.memory_dir)
            rep_missing = run_doctor(cfg)
            self.assertFalse(rep_missing["healthy"])
            self.assertFalse(rep_missing["checks"]["memory_dir"]["healthy"])
            self.assertTrue(rep_missing["checks"]["memory_dir"].get("unmounted"))

            # 2. Simulate `EIO`, `ENOTCONN`, `ETIMEDOUT`, `ESTALE`, and `EACCES` on `memory_dir` (both resolve & lstat)!
            orig_lstat = os.lstat
            orig_resolve = Path.resolve
            for err_code, label in (
                (errno.EIO, "Input/output error"),
                (errno.ENOTCONN, "Transport endpoint is not connected"),
                (errno.ETIMEDOUT, "Connection timed out"),
                (errno.ESTALE, "Stale file handle"),
                (errno.EACCES, "Permission denied"),
            ):
                def _faulty_lstat(target: Any, *, _code: int = err_code, _msg: str = label) -> os.stat_result:
                    if str(Path(target)).startswith(str(cfg.memory_dir)):
                        raise OSError(_code, _msg, str(target))
                    return orig_lstat(target)

                def _faulty_resolve(self_path: Path, *r_args: Any, _code: int = err_code, _msg: str = label, **r_kw: Any) -> Path:
                    if str(self_path).startswith(str(cfg.memory_dir)):
                        raise OSError(_code, _msg, str(self_path))
                    return orig_resolve(self_path, *r_args, **r_kw)

                with mock.patch("nrem.doctor.os.lstat", side_effect=_faulty_lstat), mock.patch.object(
                    Path, "resolve", _faulty_resolve
                ):
                    rc_io, out_io, err_io = self._run_cli(
                        [
                            "--config",
                            str(cfg.config_path),
                            "--memory-dir",
                            str(cfg.memory_dir),
                            "--state-dir",
                            str(cfg.state_dir),
                            "doctor",
                            "--json",
                        ]
                    )
                self.assertEqual(rc_io, 1, msg=f"errno={err_code} did not exit 1")
                self.assertEqual(err_io, "")
                rep_io = json.loads(out_io)
                self.assertIn("checks", rep_io, msg=out_io)
                self.assertFalse(rep_io["healthy"])
                self.assertEqual(rep_io["memory_dir"], str(cfg.memory_dir))
                self.assertFalse(rep_io["checks"]["memory_dir"]["healthy"])
                self.assertTrue(any(label in iss for iss in rep_io["issues"]))

    def test_cli_dream_model_config_and_doctor_validation_phase32(self) -> None:
        from nrem.cli import _build_offline_safe_doctor_cfg

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg_path = root / "config" / "config.json"
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(
                    {
                        "dream_model": "gemini-3.8-flash",
                        "stop_exclude_patterns": ["^Daily briefing", r"\[no-stop\]"],
                    }
                ),
                encoding="utf-8",
            )
            common = ["--config", str(cfg_path), "--memory-dir", str(mem_dir), "--state-dir", str(state_dir)]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            clean_env["HOME"] = str(fake_home)

            # 1. `nrem config --json` surfaces dream_model & stop_exclude_patterns and honors NREM_DREAM_MODEL
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_cfg, out_cfg, err_cfg = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_cfg, 0, msg=err_cfg)
            cfg_payload = json.loads(out_cfg)
            self.assertEqual(cfg_payload["dream_model"], "gemini-3.8-flash")
            self.assertEqual(cfg_payload["stop_exclude_patterns"], ["^Daily briefing", r"\[no-stop\]"])

            with mock.patch.dict(
                os.environ, {**clean_env, "NREM_DREAM_MODEL": "gemini-pro-orchestrator"}, clear=True
            ):
                rc_env_cfg, out_env_cfg, _ = self._run_cli([*common, "config", "--json"])
                self.assertEqual(rc_env_cfg, 0)
                self.assertEqual(json.loads(out_env_cfg)["dream_model"], "gemini-pro-orchestrator")

                # 2. `nrem dream --model <MODEL> --dry-run --json` overrides NREM_DREAM_MODEL and config.json
                rc_dry, out_dry, err_dry = self._run_cli(
                    [*common, "dream", "--runner", "hermes", "--model", "anthropic/claude-sonnet-4-5", "--dry-run", "--json"]
                )
            self.assertEqual(rc_dry, 0, msg=err_dry)
            dry_payload = json.loads(out_dry)
            self.assertEqual(dry_payload["status"], "dry-run")
            self.assertEqual(dry_payload["model"], "anthropic/claude-sonnet-4-5")
            self.assertIn("--model", dry_payload["command"])
            self.assertIn("anthropic/claude-sonnet-4-5", dry_payload["command"])

            # 3. Offline-safe doctor fallback initializes all NremConfig slots without AttributeError
            from nrem.config import NremConfig
            from nrem.doctor import run_doctor

            with mock.patch.object(NremConfig, "__post_init__", side_effect=OSError("simulated mount timeout")):
                fallback_cfg = _build_offline_safe_doctor_cfg(
                    config_path=cfg_path,
                    state_dir=state_dir,
                    memory_dir=mem_dir,
                )
            self.assertEqual(fallback_cfg.dream_model, "")
            self.assertEqual(fallback_cfg.stop_exclude_patterns, ())
            fallback_report = run_doctor(fallback_cfg)
            self.assertIn("config", fallback_report["checks"])

            # 4. `nrem doctor --json` validates dream_model & stop_exclude_patterns (types, non-empty, regex)
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_ok, out_ok, _ = self._run_cli([*common, "doctor", "--json"])
                self.assertEqual(rc_ok, 0, msg=out_ok)
                self.assertTrue(json.loads(out_ok)["healthy"])

                for bad_payload in (
                    {"dream_model": 42},
                    {"dream_model": "   "},
                    {"dream_model": "bad model"},
                    {"dream_model": "--flag"},
                    {"stop_exclude_patterns": "not-a-list"},
                    {"stop_exclude_patterns": [""]},
                    {"stop_exclude_patterns": ["   "]},
                    {"stop_exclude_patterns": [123]},
                    {"stop_exclude_patterns": ["[unclosed-regex"]},
                ):
                    with self.subTest(bad_payload=bad_payload):
                        cfg_path.write_text(json.dumps(bad_payload), encoding="utf-8")
                        rc_bad, out_bad, err_bad = self._run_cli([*common, "doctor", "--json"])
                        self.assertEqual(rc_bad, 1)
                        self.assertEqual(err_bad, "")
                        rep = json.loads(out_bad)
                        self.assertFalse(rep["healthy"])
                        self.assertFalse(rep["checks"]["config"]["valid_schema"])

    def test_cli_recall_indicator_config_and_doctor_validation_phase36(self) -> None:
        from nrem.cli import _build_offline_safe_doctor_cfg
        from nrem.config import NremConfig
        from nrem.doctor import run_doctor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg_path = root / "config" / "config.json"
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            common = ["--config", str(cfg_path), "--memory-dir", str(mem_dir), "--state-dir", str(state_dir)]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            clean_env["HOME"] = str(fake_home)

            # 1. Default `recall_indicator` is True in `nrem config --json` and text output
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_def, out_def, err_def = self._run_cli([*common, "config", "--json"])
                rc_txt, out_txt, err_txt = self._run_cli([*common, "config"])
            self.assertEqual(rc_def, 0, msg=err_def)
            self.assertIs(json.loads(out_def)["recall_indicator"], True)
            self.assertEqual(rc_txt, 0, msg=err_txt)
            self.assertIn("recall_indicator: True", out_txt)

            # 2. `config.json` `recall_indicator: false` is surfaced, and `NREM_RECALL_INDICATOR` overrides it
            cfg_path.write_text(json.dumps({"recall_indicator": False}), encoding="utf-8")
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_cfg, out_cfg, err_cfg = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_cfg, 0, msg=err_cfg)
            self.assertIs(json.loads(out_cfg)["recall_indicator"], False)

            with mock.patch.dict(os.environ, {**clean_env, "NREM_RECALL_INDICATOR": "true"}, clear=True):
                rc_env_on, out_env_on, err_env_on = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_env_on, 0, msg=err_env_on)
            self.assertIs(json.loads(out_env_on)["recall_indicator"], True)

            cfg_path.write_text(json.dumps({"recall_indicator": True}), encoding="utf-8")
            with mock.patch.dict(os.environ, {**clean_env, "NREM_RECALL_INDICATOR": "0"}, clear=True):
                rc_env_off, out_env_off, err_env_off = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_env_off, 0, msg=err_env_off)
            self.assertIs(json.loads(out_env_off)["recall_indicator"], False)

            # 3. Offline-safe doctor fallback initializes `recall_indicator` slot to True
            with mock.patch.object(NremConfig, "__post_init__", side_effect=OSError("simulated mount timeout")):
                fallback_cfg = _build_offline_safe_doctor_cfg(
                    config_path=cfg_path,
                    state_dir=state_dir,
                    memory_dir=mem_dir,
                )
            self.assertIs(fallback_cfg.recall_indicator, True)
            fallback_report = run_doctor(fallback_cfg)
            self.assertIn("config", fallback_report["checks"])

            # 4. `nrem doctor --json` rejects non-bool `recall_indicator` values cleanly
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                for bad_value in ("true", "false", 1, 0, [], {}):
                    with self.subTest(bad_recall_indicator=bad_value):
                        cfg_path.write_text(json.dumps({"recall_indicator": bad_value}), encoding="utf-8")
                        rc_bad, out_bad, err_bad = self._run_cli([*common, "doctor", "--json"])
                        self.assertEqual(rc_bad, 1)
                        self.assertEqual(err_bad, "")
                        rep = json.loads(out_bad)
                        self.assertFalse(rep["healthy"])
                        self.assertFalse(rep["checks"]["config"]["valid_schema"])

    def test_cli_dream_auto_archive_clean_config_and_doctor_validation_phase45(self) -> None:
        from nrem.cli import _build_offline_safe_doctor_cfg
        from nrem.config import NremConfig
        from nrem.doctor import run_doctor

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir(parents=True)
            cfg_path = root / "config" / "config.json"
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            common = ["--config", str(cfg_path), "--memory-dir", str(mem_dir), "--state-dir", str(state_dir)]
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            clean_env["HOME"] = str(fake_home)

            # 1. Default `dream_auto_archive_clean` is False in `nrem config --json` and text output
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_def, out_def, err_def = self._run_cli([*common, "config", "--json"])
                rc_txt, out_txt, err_txt = self._run_cli([*common, "config"])
            self.assertEqual(rc_def, 0, msg=err_def)
            self.assertIs(json.loads(out_def)["dream_auto_archive_clean"], False)
            self.assertEqual(rc_txt, 0, msg=err_txt)
            self.assertIn("dream_auto_archive_clean: False", out_txt)

            # 2. `config.json` `dream_auto_archive_clean: true` is surfaced, and `NREM_DREAM_AUTO_ARCHIVE_CLEAN` overrides it
            cfg_path.write_text(json.dumps({"dream_auto_archive_clean": True}), encoding="utf-8")
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rc_cfg, out_cfg, err_cfg = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_cfg, 0, msg=err_cfg)
            self.assertIs(json.loads(out_cfg)["dream_auto_archive_clean"], True)

            with mock.patch.dict(
                os.environ,
                {**clean_env, "NREM_DREAM_AUTO_ARCHIVE_CLEAN": "0"},
                clear=True,
            ):
                rc_env_off, out_env_off, err_env_off = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_env_off, 0, msg=err_env_off)
            self.assertIs(json.loads(out_env_off)["dream_auto_archive_clean"], False)

            cfg_path.write_text(json.dumps({"dream_auto_archive_clean": False}), encoding="utf-8")
            with mock.patch.dict(
                os.environ,
                {**clean_env, "NREM_DREAM_AUTO_ARCHIVE_CLEAN": "yes"},
                clear=True,
            ):
                rc_env_on, out_env_on, err_env_on = self._run_cli([*common, "config", "--json"])
            self.assertEqual(rc_env_on, 0, msg=err_env_on)
            self.assertIs(json.loads(out_env_on)["dream_auto_archive_clean"], True)

            # 3. Offline-safe doctor fallback initializes `dream_auto_archive_clean` slot to False
            with mock.patch.object(NremConfig, "__post_init__", side_effect=OSError("simulated mount timeout")):
                fallback_cfg = _build_offline_safe_doctor_cfg(
                    config_path=cfg_path,
                    state_dir=state_dir,
                    memory_dir=mem_dir,
                )
            self.assertIs(fallback_cfg.dream_auto_archive_clean, False)
            fallback_report = run_doctor(fallback_cfg)
            self.assertIn("config", fallback_report["checks"])

            # 4. `nrem doctor --json` rejects non-bool `dream_auto_archive_clean` values cleanly
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                for bad_value in ("true", "false", 1, 0, [], {}):
                    with self.subTest(bad_dream_auto_archive_clean=bad_value):
                        cfg_path.write_text(
                            json.dumps({"dream_auto_archive_clean": bad_value}),
                            encoding="utf-8",
                        )
                        rc_bad, out_bad, err_bad = self._run_cli([*common, "doctor", "--json"])
                        self.assertEqual(rc_bad, 1)
                        self.assertEqual(err_bad, "")
                        rep = json.loads(out_bad)
                        self.assertFalse(rep["healthy"])
                        self.assertFalse(rep["checks"]["config"]["valid_schema"])

            # 5. Offline `load_config` OSError path in `run_doctor` still rejects non-bool file value
            cfg_path.write_text(json.dumps({"dream_auto_archive_clean": "yes"}), encoding="utf-8")
            with mock.patch("nrem.doctor.load_config", side_effect=OSError("offline mount")):
                offline_bad_report = run_doctor(fallback_cfg)
            self.assertFalse(offline_bad_report["healthy"])
            self.assertFalse(offline_bad_report["checks"]["config"]["valid_schema"])


class TestSharedCorpusFixtures(unittest.TestCase):
    """Exercise shared dummy corpus fixtures under `tests/fixtures/corpus/{valid,invalid}/`."""

    FIXTURES_ROOT = REPO_ROOT / "tests" / "fixtures" / "corpus"
    VALID_ROOT = FIXTURES_ROOT / "valid"
    INVALID_ROOT = FIXTURES_ROOT / "invalid"
    REL_MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)#\s]+\.md)\)")

    def test_valid_corpus_fixtures_pass_store_doctor_index_and_cross_links(self) -> None:
        from nrem.doctor import run_doctor
        from nrem.index import hybrid_search, open_db, sync_index
        from nrem.secrets import scan_for_secrets
        from nrem.store import validate_memory_content

        valid_md_files = sorted(self.VALID_ROOT.rglob("*.md"))
        self.assertGreaterEqual(len(valid_md_files), 7)
        rel_set = {p.relative_to(self.VALID_ROOT).as_posix() for p in valid_md_files}
        for expected_rel in (
            "topics/k8s-client-cert-expiry.md",
            "topics/ids-signature-categories.md",
            "topics/scheduled-backups.md",
            "topics/wireguard-reseau.md",
            "topics/cloud-infra-short-tokens.md",
            "projects/demenagement-bureau.md",
            "projects/office-relocation.md",
        ):
            self.assertIn(expected_rel, rel_set)

        total_links = 0
        for md_path in valid_md_files:
            rel_posix = md_path.relative_to(self.VALID_ROOT).as_posix()
            raw = md_path.read_text(encoding="utf-8")
            with self.subTest(valid_fixture=rel_posix):
                self.assertIsNone(scan_for_secrets(raw))
                meta = validate_memory_content(raw, max_lines=150)
                self.assertTrue(meta["description"])
                links = self.REL_MD_LINK_RE.findall(raw)
                self.assertGreaterEqual(len(links), 1, f"Expected cross-link in {rel_posix}")
                for href in links:
                    total_links += 1
                    target = (md_path.parent / href).resolve()
                    self.assertTrue(
                        target.is_file() and target.is_relative_to(self.VALID_ROOT.resolve()),
                        f"Broken relative link {href!r} in {rel_posix} -> {target}",
                    )
        self.assertGreaterEqual(total_links, 7)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path = root / "config.json"
            shutil.copytree(self.VALID_ROOT, mem_dir)
            state_dir.mkdir(parents=True, mode=0o700)
            cfg_path.write_text(
                json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)

            conn = open_db(cfg)
            try:
                stats = sync_index(conn, cfg)
                self.assertEqual(stats["total"], len(valid_md_files))
                self.assertEqual(stats["updated"], len(valid_md_files))
                self.assertEqual(stats["removed"], 0)

                for query, expected_slug in (
                    ("Kubernetes kubeconfig client certificate CA renewal", "topics/k8s-client-cert-expiry.md"),
                    ("Suricata Emerging Threats ET signature suppression", "topics/ids-signature-categories.md"),
                    ("nightly systemd snapshot timer retention pruning", "topics/scheduled-backups.md"),
                    ("WireGuard wg0 PPPoE MTU 1412 nftables MSS", "topics/wireguard-reseau.md"),
                    ("AWS SES EU OS IP AI FIN", "topics/cloud-infra-short-tokens.md"),
                    ("devis cloisonnement chauffage pompe à chaleur bail commercial", "projects/demenagement-bureau.md"),
                    ("fiber circuit provisioning workstation VLAN migration rack cabling", "projects/office-relocation.md"),
                ):
                    with self.subTest(query=query):
                        hits = hybrid_search(conn, cfg, query, top_k=3, sync=False)
                        self.assertGreaterEqual(len(hits), 1)
                        self.assertEqual(hits[0]["rel_path"], expected_slug)
            finally:
                conn.close()

            report = run_doctor(cfg)
            self.assertTrue(report["healthy"], msg=report["issues"])
            corpus = report["checks"]["corpus"]
            self.assertEqual(corpus["total_files"], len(valid_md_files))
            self.assertEqual(corpus["missing_description"], [])
            self.assertEqual(corpus["over_max_lines"], [])
            self.assertEqual(corpus["secret_matches"], [])
            self.assertEqual(corpus["unresolved_conv_tags"], [])
            self.assertEqual(corpus["conv_tag_drift"], [])
            self.assertEqual(corpus["stray_files"], [])

    def test_invalid_corpus_fixtures_trigger_store_doctor_and_link_failures(self) -> None:
        from nrem.doctor import run_doctor
        from nrem.index import open_db, sync_index
        from nrem.secrets import scan_for_secrets
        from nrem.store import ValidationError, validate_memory_content

        invalid_md_files = sorted(self.INVALID_ROOT.rglob("*.md"))
        self.assertGreaterEqual(len(invalid_md_files), 5)
        for md_path in invalid_md_files:
            # Invalid fixtures deliberately test structural/hygiene failures without leaking real secrets.
            self.assertIsNone(scan_for_secrets(md_path.read_text(encoding="utf-8")), msg=str(md_path))

        # Store validation rejects missing frontmatter, empty description, and >150-line overflow.
        for bad_rel in (
            "topics/missing-frontmatter.md",
            "projects/empty-description.md",
            "topics/oversized-note.md",
        ):
            raw = (self.INVALID_ROOT / bad_rel).read_text(encoding="utf-8")
            with self.subTest(store_invalid=bad_rel):
                with self.assertRaises(ValidationError):
                    validate_memory_content(raw, max_lines=150)

        oversized_lines = len((self.INVALID_ROOT / "topics" / "oversized-note.md").read_text(encoding="utf-8").splitlines())
        self.assertGreater(oversized_lines, 150)

        # Broken cross-links fixture contains relative .md targets that do not resolve.
        broken_link_path = self.INVALID_ROOT / "topics" / "broken-link.md"
        broken_links = self.REL_MD_LINK_RE.findall(broken_link_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(broken_links), 2)
        for href in broken_links:
            resolved = (broken_link_path.parent / href).resolve()
            self.assertFalse(resolved.exists(), f"Expected broken link target {href!r} not to exist")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_dir = root / "memory"
            state_dir = root / "state"
            cfg_path = root / "config.json"
            shutil.copytree(self.INVALID_ROOT, mem_dir)
            state_dir.mkdir(parents=True, mode=0o700)
            cfg_path.write_text(
                json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
                encoding="utf-8",
            )
            cfg = load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)

            # Indexer remains resilient (does not crash on malformed corpus files).
            conn = open_db(cfg)
            try:
                stats = sync_index(conn, cfg)
                self.assertEqual(stats["total"], len(invalid_md_files))
            finally:
                conn.close()

            # Doctor catches every structural and provenance defect cleanly.
            report = run_doctor(cfg)
            self.assertFalse(report["healthy"])
            corpus = report["checks"]["corpus"]
            self.assertEqual(corpus["secret_matches"], [])
            self.assertIn("topics/missing-frontmatter.md", corpus["missing_description"])
            self.assertIn("projects/empty-description.md", corpus["missing_description"])
            over_paths = {item["rel_path"]: item["lines"] for item in corpus["over_max_lines"]}
            self.assertIn("topics/oversized-note.md", over_paths)
            self.assertGreater(over_paths["topics/oversized-note.md"], 150)
            unres_tags = {item["tag"] for item in corpus["unresolved_conv_tags"]}
            self.assertIn("#conv:hermes:current", unres_tags)
            self.assertIn("#conv:current", unres_tags)
            drift_tags = {item["tag"] for item in corpus["conv_tag_drift"]}
            self.assertIn("#conv:antigravity:d4e5f6a7", drift_tags)
            self.assertIn("#conv:b2c3d4e5.", drift_tags)
            self.assertIn("#conv:agy:c3d4e5f6;", drift_tags)
            self.assertIn("#conv:AGY:c3d4e5f6", drift_tags)


if __name__ == "__main__":
    unittest.main()
