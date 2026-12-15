"""Comprehensive unit and integration tests for the nrem Antigravity plugin adapter."""

from __future__ import annotations

from datetime import datetime, timezone
import importlib.machinery
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any
import unittest
from unittest import mock

from nrem import store
from nrem.config import load_config
from nrem.installer import bundle_standalone, install_targets

REPO_ROOT = Path(__file__).resolve().parents[1]
PLUGIN_SRC = REPO_ROOT / "plugins" / "antigravity"
HOOK_BIN = PLUGIN_SRC / "bin" / "nrem-hook"
CLI_SHIM_BIN = PLUGIN_SRC / "bin" / "nrem"


def _find_agy_bin() -> str | None:
    which_agy = shutil.which("agy")
    if which_agy:
        return which_agy
    candidate = Path.home() / ".local" / "bin" / "agy"
    return str(candidate) if candidate.is_file() else None


def _load_hook_module() -> Any:
    loader = importlib.machinery.SourceFileLoader("nrem_agy_hook_test", str(HOOK_BIN))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


def _load_cli_shim_module() -> Any:
    loader = importlib.machinery.SourceFileLoader("nrem_agy_cli_shim_test", str(CLI_SHIM_BIN))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = prev
    return mod


def _sample_note(description: str, body: str) -> str:
    return f"---\ndescription: {description}\n---\n\n{body.strip()}\n"


def _write_transcript(path: Path, steps: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(step) + "\n" for step in steps), encoding="utf-8")
    return path


def _extract_injected_system_message(out: dict[str, Any]) -> tuple[str, str]:
    """Extract `(systemMessage_text, user_markdown)` from a `PreInvocation` response."""
    steps = out["injectSteps"]
    assert isinstance(steps, list) and len(steps) == 1, f"unexpected injectSteps: {out!r}"
    step = steps[0]
    assert "ephemeralMessage" not in step, f"deprecated ephemeralMessage emitted: {out!r}"
    sysmsg = step["systemMessage"]
    assert isinstance(sysmsg, dict), f"unexpected systemMessage shape: {out!r}"
    meta = sysmsg["metadata"]
    assert isinstance(meta, dict) and "user_markdown" in meta, f"missing metadata.user_markdown: {out!r}"
    return sysmsg["systemMessage"], meta["user_markdown"]


class _PluginSandboxMixin:
    def _make_sandbox(self, tmp: str) -> dict[str, Path]:
        root = Path(tmp)
        home = root / "home"
        cfg_path = home / ".config" / "nrem" / "config.json"
        state_dir = home / ".local" / "state" / "nrem"
        memory_dir = home / ".local" / "share" / "nrem" / "memory"
        workspace = root / "workspace-app"
        home.mkdir(parents=True, exist_ok=True)
        workspace.mkdir(parents=True, exist_ok=True)
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(
            json.dumps(
                {
                    "memory_dir": str(memory_dir),
                    "state_dir": str(state_dir),
                }
            )
            + "\n",
            encoding="utf-8",
        )
        return {
            "root": root,
            "home": home,
            "cfg_path": cfg_path,
            "state_dir": state_dir,
            "memory_dir": memory_dir,
            "workspace": workspace,
        }

    def _base_env(
        self,
        sb: dict[str, Path],
        *,
        plugin_dir: Path | None = None,
        extra: dict[str, str] | None = None,
    ) -> dict[str, str]:
        env = os.environ.copy()
        env["HOME"] = str(sb["home"])
        env["XDG_CONFIG_HOME"] = str(sb["home"] / ".config")
        env["XDG_STATE_HOME"] = str(sb["home"] / ".local" / "state")
        env["XDG_DATA_HOME"] = str(sb["home"] / ".local" / "share")
        env["NREM_CONFIG"] = str(sb["cfg_path"])
        env["NREM_MEMORY_DIR"] = str(sb["memory_dir"])
        env["NREM_STATE_DIR"] = str(sb["state_dir"])
        env.pop("NREM_STOP_HOOK", None)
        env.pop("NREM_RECALL_INDICATOR", None)
        env.pop("PLUGIN_ROOT", None)
        if plugin_dir is not None:
            env["NREM_AGY_PLUGIN_DIR"] = str(plugin_dir)
        else:
            env.pop("NREM_AGY_PLUGIN_DIR", None)
        if extra:
            env.update(extra)
        return env

    def _run_hook(
        self,
        event: str,
        payload: dict[str, Any],
        env: dict[str, str],
        *,
        hook_cmd: list[str] | None = None,
        cwd: Path | str | None = None,
    ) -> dict[str, Any]:
        cmd = hook_cmd or [sys.executable, str(HOOK_BIN), event]
        proc = subprocess.run(
            cmd,
            input=json.dumps(payload),
            env=env,
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)


class TestAntigravityManifestAndValidation(unittest.TestCase):
    def test_manifest_hooks_rules_logo_and_prompts_contract(self) -> None:
        manifest_path = PLUGIN_SRC / "plugin.json"
        self.assertTrue(manifest_path.is_file())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["name"], "nrem")
        self.assertEqual(manifest["version"], "0.1.1")
        self.assertEqual(manifest["displayName"], "nrem")
        self.assertTrue(manifest["description"].strip())
        self.assertEqual(manifest["logo"], "assets/logo.svg")
        self.assertIsInstance(manifest["suggestedPrompts"], list)
        self.assertEqual(len(manifest["suggestedPrompts"]), 3)
        self.assertNotIn("schemaVersion", manifest)
        self.assertNotIn("display_name", manifest)
        self.assertNotIn("suggested_prompts", manifest)

        logo_path = PLUGIN_SRC / "assets" / "logo.svg"
        self.assertTrue(logo_path.is_file())
        self.assertFalse(logo_path.is_symlink())
        self.assertEqual(logo_path.read_bytes(), (REPO_ROOT / "assets" / "logo.svg").read_bytes())

        hooks_path = PLUGIN_SRC / "hooks.json"
        self.assertTrue(hooks_path.is_file())
        hooks_raw = hooks_path.read_text(encoding="utf-8")
        self.assertNotIn("$PLUGIN_ROOT", hooks_raw)
        hooks_obj = json.loads(hooks_raw)
        group = hooks_obj["nrem-memory"]
        self.assertTrue(group["enabled"])
        self.assertIsInstance(group["SessionStart"], list)
        self.assertEqual(group["SessionStart"][0]["type"], "command")
        self.assertEqual(
            group["SessionStart"][0]["command"],
            "./bin/nrem-hook session-start",
        )
        self.assertEqual(group["SessionStart"][0]["timeout"], 5)
        self.assertEqual(
            group["PreInvocation"][0]["command"],
            "./bin/nrem-hook pre-invocation",
        )
        self.assertEqual(group["PreInvocation"][0]["timeout"], 5)
        self.assertIn("run_workflow", group["PreToolUse"][0]["matcher"].split("|"))
        self.assertEqual(
            group["PreToolUse"][0]["hooks"][0]["command"],
            "./bin/nrem-hook pre-tool-use",
        )
        self.assertEqual(group["PreToolUse"][0]["hooks"][0]["timeout"], 5)
        self.assertEqual(
            group["Stop"][0]["command"],
            "./bin/nrem-hook stop",
        )
        self.assertEqual(group["Stop"][0]["timeout"], 5)

        for bin_target in (HOOK_BIN, CLI_SHIM_BIN):
            self.assertTrue(bin_target.is_file(), msg=str(bin_target))
            self.assertFalse(bin_target.is_symlink(), msg=str(bin_target))
            bin_mode = stat.S_IMODE(bin_target.stat().st_mode)
            self.assertEqual(bin_mode & 0o111, 0o111, f"{bin_target} must be executable (got {bin_mode:04o})")
            self.assertEqual(bin_mode & 0o002, 0, f"{bin_target} must not be world-writable (got {bin_mode:04o})")
            self.assertIn(bin_mode, (0o755, 0o775), f"{bin_target} unexpected mode {bin_mode:04o}")

        rule_path = PLUGIN_SRC / "rules" / "NREM.md"
        self.assertTrue(rule_path.is_file())
        self.assertFalse((PLUGIN_SRC / "rules" / "MEMORY.md").exists())
        rule_text = rule_path.read_text(encoding="utf-8")
        self.assertTrue(rule_text.startswith("---\ntrigger: always_on\n"))
        self.assertIn("nrem config --json", rule_text)
        self.assertIn("nrem search", rule_text)
        self.assertIn("nrem similar", rule_text)
        self.assertIn("nrem read", rule_text)
        self.assertIn("nrem write", rule_text)
        self.assertIn("nrem delete", rule_text)
        self.assertRegex(rule_text, r"(?i)\b150[- ]lines?\b")
        self.assertIn("nrem recall hint (see NREM.md, section 3)", rule_text)
        self.assertIn("zero-secrets", rule_text.lower())
        self.assertIn("#conv:agy:", rule_text)
        self.assertIn("#time:YYYY-MM-DD", rule_text)
        self.assertIn("#direct", rule_text)
        self.assertIn("#workspace:", rule_text)
        self.assertIn("PreInvocation", rule_text)
        self.assertIn("once per turn", rule_text.lower())
        self.assertIn("compaction", rule_text.lower())
        self.assertNotIn("Automatic Per-Step Replay", rule_text)
        self.assertNotIn("Ephemeral 1-Step Lifetime", rule_text)
        self.assertLess(len(rule_text.encode("utf-8")), 24000)

        example_match = re.search(
            r"```markdown\n(---\ndescription:.*?\n)```",
            rule_text,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(example_match, "NREM.md must include a fenced frontmatter example note")
        example_note = example_match.group(1)  # type: ignore[union-attr]
        self.assertLessEqual(len(example_note.splitlines()), 150)
        store.validate_memory_content(example_note, max_lines=150)

    def test_agy_plugin_validate_strict_zero_findings(self) -> None:
        agy_exe = _find_agy_bin()
        if not agy_exe:
            self.skipTest("agy CLI binary not installed on this host")

        def _assert_valid(target_dir: Path) -> None:
            proc = subprocess.run(
                [agy_exe, "plugin", "validate", "--strict", "--json", str(target_dir)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"{proc.stdout}\n{proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["name"], "nrem")
            self.assertEqual(data["findings"], [], msg=data)

        _assert_valid(PLUGIN_SRC)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inst = install_targets(["antigravity"], home_dir=root / "home")
            installed_dir = Path(inst["targets"]["antigravity"]["dest"])
            self.assertTrue((installed_dir / "vendor" / "nrem" / "index.py").is_file())
            for bname in ("nrem", "nrem-hook"):
                self.assertEqual(
                    stat.S_IMODE((installed_dir / "bin" / bname).stat().st_mode),
                    0o755,
                )
            _assert_valid(installed_dir)

            # Verify standalone `bin/nrem` shim works with bare PATH and unset PYTHONPATH!
            shim_env = {
                "HOME": str(root / "home"),
                "PATH": "/usr/bin:/bin",
            }
            shim_proc = subprocess.run(
                [str(installed_dir / "bin" / "nrem"), "config", "--json"],
                cwd="/tmp",
                env=shim_env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("memory_dir", json.loads(shim_proc.stdout))

            repo_copy = root / "repo-copy"
            shutil.copytree(
                REPO_ROOT,
                repo_copy,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
            )
            bundle_res = bundle_standalone(repo_copy)
            self.assertEqual(bundle_res["status"], "ok")
            _assert_valid(repo_copy / "plugins" / "antigravity")

    def test_public_hygiene_zero_legacy_or_private_strings(self) -> None:
        # Generic host-path guards to prevent committing developer-specific absolute home paths.
        forbidden_host_paths = (
            "/" + "home" + "/",
            "/" + "users" + "/",
            "c:" + "\\users\\",
        )
        owned_files = [
            *sorted(PLUGIN_SRC.rglob("*")),
            *sorted((REPO_ROOT / "prompts").glob("*.md")),
            *sorted((REPO_ROOT / "src" / "nrem" / "prompts").glob("*.md")),
            *sorted((REPO_ROOT / "systemd").glob("*")),
            *sorted((REPO_ROOT / "src" / "nrem" / "systemd").glob("*")),
            REPO_ROOT / ".gitignore",
            REPO_ROOT / "Makefile",
            REPO_ROOT / "MANIFEST.in",
            REPO_ROOT / "pyproject.toml",
            REPO_ROOT / "src" / "nrem" / "doctor.py",
            REPO_ROOT / "src" / "nrem" / "dream.py",
            REPO_ROOT / "src" / "nrem" / "index.py",
            REPO_ROOT / "src" / "nrem" / "installer.py",
            REPO_ROOT / "src" / "nrem" / "store.py",
            *sorted((REPO_ROOT / "tests" / "fixtures").rglob("*")),
            REPO_ROOT / "tests" / "test_dream.py",
            REPO_ROOT / "tests" / "test_index.py",
            REPO_ROOT / "tests" / "test_index_and_eval.py",
            REPO_ROOT / "tests" / "test_installer.py",
            REPO_ROOT / "tests" / "test_ops_and_cli.py",
            REPO_ROOT / "tests" / "test_plugin_hermes.py",
            REPO_ROOT / "tests" / "test_secrets.py",
            REPO_ROOT / "tests" / "test_storage.py",
            REPO_ROOT / "tests" / "test_store.py",
            Path(__file__).resolve(),
        ]
        for fpath in owned_files:
            if (
                not fpath.is_file()
                or "__pycache__" in fpath.parts
                or fpath.suffix in (".pyc", ".pyo")
            ):
                continue
            lower_text = fpath.read_text(encoding="utf-8", errors="ignore").lower()
            for bad in forbidden_host_paths:
                self.assertNotIn(bad, lower_text, f"Forbidden host path {bad!r} found in {fpath}")

        for doc_path in (REPO_ROOT / "README.md",):
            if not doc_path.is_file():
                continue
            doc_lower = doc_path.read_text(encoding="utf-8", errors="ignore").lower()
            for bad in forbidden_host_paths:
                self.assertNotIn(bad, doc_lower, f"Forbidden host path {bad!r} found in {doc_path}")


class TestBootstrapSysPath(unittest.TestCase):
    def test_sys_path_bootstrap_repo_first_vs_standalone_and_force_vendor(self) -> None:
        for label, mod in (("nrem-hook", _load_hook_module()), ("nrem-shim", _load_cli_shim_module())):
            with self.subTest(binary=label), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                fake_repo = root / "repo"
                fake_src = fake_repo / "src"
                (fake_src / "nrem").mkdir(parents=True)
                fake_plugin = fake_repo / "plugins" / "antigravity"
                fake_vendor = fake_plugin / "vendor"
                (fake_vendor / "nrem").mkdir(parents=True)
                env_extra = str(root / "env-site-packages")

                saved_path = list(sys.path)
                try:
                    # 1. Standalone layout (no pyproject.toml at ../..) -> vendor precedes src & env
                    sys.path[:] = [env_extra, str(fake_src)]
                    with mock.patch.dict(os.environ, {}, clear=False):
                        os.environ.pop("NREM_FORCE_VENDOR", None)
                        mod._bootstrap_sys_path(fake_plugin, fake_plugin)
                    self.assertEqual(sys.path[0], str(fake_vendor))
                    self.assertEqual(sys.path[1], str(fake_src))
                    self.assertEqual(sys.path[2], env_extra)
                    self.assertEqual(sys.path.count(str(fake_src)), 1)

                    # 2. Repo checkout (pyproject.toml present) -> src precedes vendor so `make dist` never shadows!
                    (fake_repo / "pyproject.toml").write_text("[project]\nname='nrem'\n", encoding="utf-8")
                    sys.path[:] = [env_extra]
                    with mock.patch.dict(os.environ, {}, clear=False):
                        os.environ.pop("NREM_FORCE_VENDOR", None)
                        mod._bootstrap_sys_path(fake_plugin, fake_plugin)
                    self.assertEqual(sys.path[0], str(fake_src))
                    self.assertEqual(sys.path[1], str(fake_vendor))
                    self.assertEqual(sys.path[2], env_extra)

                    # 3. Repo checkout with `NREM_FORCE_VENDOR=1` -> vendor precedes src
                    sys.path[:] = [env_extra]
                    with mock.patch.dict(os.environ, {"NREM_FORCE_VENDOR": "1"}, clear=False):
                        mod._bootstrap_sys_path(fake_plugin, fake_plugin)
                    self.assertEqual(sys.path[0], str(fake_vendor))
                    self.assertEqual(sys.path[1], str(fake_src))
                    self.assertEqual(sys.path[2], env_extra)
                finally:
                    sys.path[:] = saved_path


class TestPreInvocationHook(_PluginSandboxMixin, unittest.TestCase):
    def _seed_corpus(self, sb: dict[str, Path]) -> None:
        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling settings, port 6432 prepared statement limits, and port 5432 migration bypass.",
                "# PgBouncer Transaction Pooling\n"
                "- Configure `pool_mode = transaction` on port 6432 with `max_prepared_statements = 200`.\n"
                "- Run schema migrations with advisory locks directly against PostgreSQL port 5432.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/wireguard-pmtu.md",
            _sample_note(
                "WireGuard MTU 1412 clamping and TCP MSS rules over PPPoE WAN tunnels.",
                "# WireGuard PMTU\n- Set WireGuard interface MTU to 1412 over PPPoE links.\n",
            ),
        )

    def test_matching_recall_turn_cache_short_followup_and_chained_carryover(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = sb["root"] / "transcript.jsonl"

            # 1. Matching query injects <memory> with NREM.md trust anchor
            steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-13T10:00:00Z",
                    "content": "<USER_REQUEST>Check our PgBouncer transaction pooling and port 6432 prepared statements config</USER_REQUEST>",
                }
            ]
            _write_transcript(tpath, steps)
            payload = {
                "conversationId": "conv-recall-1",
                "transcriptPath": str(tpath),
                "workspacePaths": [str(sb["workspace"])],
            }
            out1 = self._run_hook("pre-invocation", payload, env)
            self.assertIn("injectSteps", out1)
            msg1, badge1 = _extract_injected_system_message(out1)
            self.assertEqual(badge1, "🧠 nrem — recalled 1 memory")
            self.assertIn("<memory>", msg1)
            self.assertIn("nrem recall hint (see NREM.md, section 3)", msg1)
            self.assertIn("topics/pgbouncer-pooling.md", msg1)

            # 2. Mid-turn tool continuation emits `{}` on agy 1.5.23 (no per-step context stacking)
            steps.append(
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "tool_calls": [{"name": "read_file", "args": {"Path": "/etc/pgbouncer.ini"}}],
                }
            )
            _write_transcript(tpath, steps)
            cache_file = sb["state_dir"] / "pre_invocation_cache.json"
            self.assertTrue(cache_file.is_file())
            out1_replay = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out1_replay, {})

            # 3. Short follow-up ("apply that") expands with `previous` user message, resolves identical
            #    PgBouncer block, and deduplicates across turns (`{}` with `deduped: true` in hooks.log)
            steps.append(
                {
                    "step_index": 2,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-13T10:01:00Z",
                    "content": "<USER_REQUEST>apply that now</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out2 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out2, {})
            log_lines2 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(log_lines2[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in log_lines2[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

            # 4. Chained 2nd short follow-up ("yes please") retains PgBouncer via 6-turn lookback
            #    skipping generic intermediate ("apply that now"); exceeding 6 USER_INPUTs still
            #    carries over the prior turn's recall (`carried_over: true`, `deduped: true`, actual `matches`)!
            steps.append(
                {
                    "step_index": 3,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-13T10:02:00Z",
                    "content": "<USER_REQUEST>yes please</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out3 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out3, {})

            for extra_idx, extra_text in enumerate(("ok", "sure", "continue", "go ahead"), start=4):
                steps.append(
                    {
                        "step_index": extra_idx,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": f"2026-11-13T10:02:{extra_idx:02d}Z",
                        "content": f"<USER_REQUEST>{extra_text}</USER_REQUEST>",
                    }
                )
            _write_transcript(tpath, steps)
            out_beyond_lookback = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out_beyond_lookback, {})
            log_lines = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(log_lines[-1].get("carried_over"))
            self.assertTrue(log_lines[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in log_lines[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

            # 5. Long off-topic negative query emits `{}` (silent)
            steps.append(
                {
                    "step_index": 8,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-13T10:05:00Z",
                    "content": "<USER_REQUEST>Explain CSS grid template areas and flexbox margin collapse behavior in Safari browsers</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out4 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out4, {})

    def test_dream_and_bootstrap_skip_while_study_receives_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            for idx, (prompt_cmd, expect_recall) in enumerate(
                (
                    ("Read and execute ~/.gemini/config/plugins/nrem/prompts/DREAM_PROMPT.md now.", False),
                    ("Read and execute ~/.gemini/config/plugins/nrem/prompts/MEMORY_BOOTSTRAP.md now.", False),
                    (
                        "Read and execute ~/.gemini/config/plugins/nrem/prompts/MEMORY_STUDY.md on PgBouncer transaction pooling port 6432.",
                        True,
                    ),
                )
            ):
                tpath = sb["root"] / f"sysrun-{idx}.jsonl"
                _write_transcript(
                    tpath,
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T11:00:00Z",
                            "content": f"<USER_REQUEST>{prompt_cmd}</USER_REQUEST>",
                        }
                    ],
                )
                out = self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": f"sysrun-{idx}",
                        "transcriptPath": str(tpath),
                        "workspacePaths": [str(sb["workspace"])],
                    },
                    env,
                )
                if expect_recall:
                    self.assertIn("injectSteps", out)
                    msg, _ = _extract_injected_system_message(out)
                    self.assertIn("topics/pgbouncer-pooling.md", msg)
                else:
                    self.assertEqual(out, {})

    def test_a5_step0_system_message_subagent_and_swarm_worker_brief_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 1. Subagent transcript (step 0 SYSTEM_MESSAGE, zero USER_EXPLICIT)
            sub_tpath = sb["root"] / "subagent.jsonl"
            _write_transcript(
                sub_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-11-13T12:00:00Z",
                        "content": "<SYSTEM_MESSAGE>Audit PgBouncer transaction pooling and port 6432 prepared statements.</SYSTEM_MESSAGE>",
                    }
                ],
            )
            sub_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "subagent-conv",
                    "transcriptPath": str(sub_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", sub_out)
            sub_msg, _ = _extract_injected_system_message(sub_out)
            self.assertIn("topics/pgbouncer-pooling.md", sub_msg)
            cache = json.loads((sb["state_dir"] / "pre_invocation_cache.json").read_text(encoding="utf-8"))
            self.assertEqual(cache["subagent-conv"]["step_key"], "step_0")

            # 2. Fresh swarm worker transcript (`[swarm] new board message #8` at step 0 + assignment at step 1)
            swarm_tpath = sb["root"] / "swarm-worker.jsonl"
            swarm_steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "SYSTEM_MESSAGE",
                    "source": "SYSTEM",
                    "created_at": "2026-11-13T12:05:00Z",
                    "content": "[Message] timestamp=2026-11-13T12:05:00Z sender=coord priority=MESSAGE_PRIORITY_HIGH content=[swarm] new board message #8",
                },
                {
                    "step_index": 1,
                    "type": "SYSTEM_MESSAGE",
                    "source": "SYSTEM",
                    "created_at": "2026-11-13T12:05:00Z",
                    "content": (
                        "[Message] timestamp=2026-11-13T12:05:00Z sender=coord priority=MESSAGE_PRIORITY_HIGH "
                        "content=You have just started. Your assignment (recorded on the board as #8 for @net-worker): "
                        "Verify WireGuard MTU 1412 clamping over PPPoE tunnels."
                    ),
                },
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "tool_calls": [{"name": "read_board", "args": {"seqs": [8]}}],
                },
            ]
            _write_transcript(swarm_tpath, swarm_steps)
            swarm_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "swarm-worker-conv",
                    "transcriptPath": str(swarm_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", swarm_out)
            swarm_msg, _ = _extract_injected_system_message(swarm_out)
            self.assertIn("topics/wireguard-pmtu.md", swarm_msg)
            cache = json.loads((sb["state_dir"] / "pre_invocation_cache.json").read_text(encoding="utf-8"))
            self.assertEqual(cache["swarm-worker-conv"]["step_key"], "step_0")

            # 3. Forked swarm worker (`fork: "coordinator"`): USER_EXPLICIT followed by SYSTEM_MESSAGE assignment brief
            #    queries recall from the worker's assignment brief rather than coordinator's old prompt!
            forked_tpath = sb["root"] / "forked-worker.jsonl"
            _write_transcript(
                forked_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-13T12:00:00Z",
                        "content": "<USER_REQUEST>Explain CSS flexbox margin collapse in Safari</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-11-13T12:10:00Z",
                        "content": (
                            "[Message] timestamp=2026-11-13T12:10:00Z sender=coord priority=MESSAGE_PRIORITY_HIGH "
                            "content=You have just started. Your assignment (recorded on the board as #19 for @net-worker): "
                            "Audit WireGuard MTU 1412 clamping over PPPoE WAN tunnels."
                        ),
                    },
                ],
            )
            forked_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "forked-worker-conv",
                    "transcriptPath": str(forked_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", forked_out)
            forked_msg, _ = _extract_injected_system_message(forked_out)
            self.assertIn("topics/wireguard-pmtu.md", forked_msg)
            cache = json.loads((sb["state_dir"] / "pre_invocation_cache.json").read_text(encoding="utf-8"))
            self.assertTrue(cache["forked-worker-conv"]["step_key"].startswith("swarm_"))

            # 4. Oversized >8 MB turn emits `{}` without compaction (no duplicate stacking),
            #    re-injects cached recall after compaction, and keeps `{}` for DREAM_PROMPT!
            oversized_tpath = sb["root"] / "oversized-recall.jsonl"
            _write_transcript(
                oversized_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-13T12:20:00Z",
                        "content": "<USER_REQUEST>Check PgBouncer transaction pooling on port 6432</USER_REQUEST>",
                    }
                ],
            )
            initial_oversized_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "oversized-conv",
                    "transcriptPath": str(oversized_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", initial_oversized_out)
            with oversized_tpath.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "content": "z" * (8 * 1024 * 1024 + 131072),
                        }
                    )
                    + "\n"
                )
            replayed_oversized_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "oversized-conv",
                    "transcriptPath": str(oversized_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertEqual(replayed_oversized_out, {})
            with oversized_tpath.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "CHECKPOINT",
                            "source": "SYSTEM",
                            "status": "DONE",
                            "created_at": "2026-11-13T12:21:00Z",
                            "content": "Compacted oversized turn summary",
                        }
                    )
                    + "\n"
                )
            reinjected_oversized_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "oversized-conv",
                    "transcriptPath": str(oversized_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertEqual(reinjected_oversized_out, initial_oversized_out)

            # Oversized DREAM_PROMPT turn replays cached `{}`
            dream_big_tpath = sb["root"] / "oversized-dream.jsonl"
            _write_transcript(
                dream_big_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-13T12:25:00Z",
                        "content": "<USER_REQUEST>Read and execute ~/.gemini/config/plugins/nrem/prompts/DREAM_PROMPT.md</USER_REQUEST>",
                    }
                ],
            )
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": "oversized-dream-conv",
                        "transcriptPath": str(dream_big_tpath),
                        "workspacePaths": [str(sb["workspace"])],
                    },
                    env,
                ),
                {},
            )
            with dream_big_tpath.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "content": "d" * (8 * 1024 * 1024 + 131072),
                        }
                    )
                    + "\n"
                )
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": "oversized-dream-conv",
                        "transcriptPath": str(dream_big_tpath),
                        "workspacePaths": [str(sb["workspace"])],
                    },
                    env,
                ),
                {},
            )

    def test_backward_chunked_scan_and_hooks_log_rotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # Seed >2 MB hooks.log to trigger rotation into hooks.log.1
            sb["state_dir"].mkdir(parents=True, mode=0o700, exist_ok=True)
            hooks_log = sb["state_dir"] / "hooks.log"
            hooks_log.write_bytes(b'{"old":true}\n' * 175_000)
            self.assertGreater(hooks_log.stat().st_size, 2 * 1024 * 1024)

            # Build a ~512 KiB transcript spanning multiple 64 KiB backward chunks
            big_tpath = sb["root"] / "multi-chunk.jsonl"
            filler_line = json.dumps(
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "content": "x" * 8192,
                }
            )
            with big_tpath.open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T09:00:00Z",
                            "content": "<USER_REQUEST>Inspect WireGuard MTU 1412 over PPPoE</USER_REQUEST>",
                        }
                    )
                    + "\n"
                )
                for _ in range(70):
                    f.write(filler_line + "\n")
                f.write(
                    json.dumps(
                        {
                            "step_index": 71,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T09:10:00Z",
                            "content": "<USER_REQUEST>do it</USER_REQUEST>",
                        }
                    )
                    + "\n"
                )

            out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "big-conv",
                    "transcriptPath": str(big_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", out)
            big_msg, _ = _extract_injected_system_message(out)
            self.assertIn("topics/wireguard-pmtu.md", big_msg)
            self.assertTrue((sb["state_dir"] / "hooks.log.1").is_file())
            self.assertLess(hooks_log.stat().st_size, 64 * 1024)


class TestPreToolUseHook(_PluginSandboxMixin, unittest.TestCase):
    def test_lexical_editable_symlink_guard_and_plugin_dev_exception(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            repo_copy = sb["root"] / "nrem-repo"
            shutil.copytree(
                REPO_ROOT,
                repo_copy,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
            )
            symlink_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            symlink_plugin.parent.mkdir(parents=True, exist_ok=True)
            symlink_plugin.symlink_to(repo_copy / "plugins" / "antigravity")

            routine_tpath = _write_transcript(
                sb["root"] / "routine.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Fix a bug in workspace-app</USER_REQUEST>",
                    }
                ],
            )
            # Test WITHOUT NREM_AGY_PLUGIN_DIR override AND invoking `./bin/nrem-hook` with `cwd=symlink_plugin`
            # (exact Antigravity `hooks.json` invocation when `--editable` symlinked!)
            env = self._base_env(sb, extra={"PYTHONPATH": str(repo_copy / "src")})

            # 1a. Routine workspace targeting `~/.gemini/config/plugins/nrem/rules/NREM.md` -> DENIED
            deny_installed = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "routine-1",
                    "transcriptPath": str(routine_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(symlink_plugin / "rules" / "NREM.md"),
                            "Replacement": "tampered",
                        },
                    },
                },
                env,
                hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                cwd=symlink_plugin,
            )
            self.assertEqual(deny_installed["decision"], "deny")

            # 1b. Routine workspace targeting `repo_copy/plugins/antigravity/rules/NREM.md` -> ALLOWED!
            # Lexical guard NEVER `.resolve()`s `~/.gemini/config/plugins/nrem` back into `repo_copy`!
            allow_repo_file = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "routine-1",
                    "transcriptPath": str(routine_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(repo_copy / "plugins" / "antigravity" / "rules" / "NREM.md"),
                            "Replacement": "clean edit in repo",
                        },
                    },
                },
                env,
                hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                cwd=symlink_plugin,
            )
            self.assertEqual(allow_repo_file["decision"], "allow")

            # 2. Human-initiated plugin-dev session (workspace == symlink_plugin or repo_copy) -> ALLOWED
            for ws_path in (symlink_plugin, repo_copy):
                allow_dev = self._run_hook(
                    "pre-tool-use",
                    {
                        "conversationId": "dev-1",
                        "transcriptPath": str(routine_tpath),
                        "workspacePaths": [str(ws_path)],
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(symlink_plugin / "rules" / "NREM.md"),
                                "Replacement": "legitimate dev update",
                            },
                        },
                    },
                    env,
                    hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                    cwd=symlink_plugin,
                )
                self.assertEqual(allow_dev["decision"], "allow")

            # 3. Fail-closed denials even inside `workspacePaths: [symlink_plugin]`:
            #    DREAM_PROMPT / MEMORY_BOOTSTRAP / MEMORY_STUDY, missing transcript, subagent, forked swarm worker
            dream_tpath = _write_transcript(
                sb["root"] / "dream-in-plugin.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Read and execute ~/.gemini/config/plugins/nrem/prompts/DREAM_PROMPT.md</USER_REQUEST>",
                    }
                ],
            )
            study_tpath = _write_transcript(
                sb["root"] / "study-in-plugin.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>@prompts/MEMORY_STUDY.md</USER_REQUEST>",
                    }
                ],
            )
            subagent_tpath = _write_transcript(
                sb["root"] / "subagent-in-plugin.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "content": "<SYSTEM_MESSAGE>Edit NREM.md</SYSTEM_MESSAGE>",
                    }
                ],
            )
            forked_swarm_tpath = _write_transcript(
                sb["root"] / "forked-swarm-in-plugin.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Implement feature</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "content": "You have just started. Your assignment (recorded on the board as #5 for @worker): do work",
                    },
                ],
            )

            oversized_worker_tpath = sb["root"] / "oversized-forked-worker.jsonl"
            _write_transcript(
                oversized_worker_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Coordinate Phase 2.5</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "content": "You have just started. Your assignment (recorded on the board as #9 for @worker): do work",
                    },
                ],
            )
            with oversized_worker_tpath.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 2,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "content": "w" * (8 * 1024 * 1024 + 131072),
                        }
                    )
                    + "\n"
                )

            for bad_tpath in (
                str(dream_tpath),
                str(study_tpath),
                str(subagent_tpath),
                str(forked_swarm_tpath),
                str(oversized_worker_tpath),
                "",
            ):
                denied = self._run_hook(
                    "pre-tool-use",
                    {
                        "conversationId": "blocked-dev",
                        "transcriptPath": bad_tpath,
                        "workspacePaths": [str(symlink_plugin)],
                        "toolCall": {
                            "name": "write_file",
                            "args": {
                                "Path": str(symlink_plugin / "rules" / "NREM.md"),
                                "Content": "unauthorized",
                            },
                        },
                    },
                    env,
                    hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                    cwd=symlink_plugin,
                )
                self.assertEqual(denied["decision"], "deny", msg=f"Expected deny for transcript={bad_tpath!r}")

    def test_memory_dir_containment_and_zero_secrets_file_tools(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            outside_file = sb["root"] / "outside.md"
            outside_file.write_text("# outside\n", encoding="utf-8")
            (mem_dir / "topics" / "escape-link.md").symlink_to(outside_file)

            # Valid writes under topics/ and projects/
            for valid_rel in ("topics/clean.md", "projects/phase2/status.md"):
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "toolCall": {
                            "name": "write_file",
                            "args": {
                                "Path": str(mem_dir / valid_rel),
                                "Content": _sample_note("Clean note.", "# Clean\n- Safe content.\n"),
                            },
                        },
                    },
                    env,
                )
                self.assertEqual(res["decision"], "allow", msg=valid_rel)

            # Invalid paths inside memory_dir
            for bad_rel in (
                "stray-root.md",
                ".dream.lock",
                ".git/config",
                "topics/.hidden.md",
                "topics/notes.txt",
                "topics/.md",
                "topics/escape-link.md",
                "topics/../../outside-traversal.md",
            ):
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "toolCall": {
                            "name": "write_file",
                            "args": {
                                "Path": str(mem_dir / bad_rel),
                                "Content": _sample_note("Bad target.", "# Bad\n"),
                            },
                        },
                    },
                    env,
                )
                self.assertEqual(res["decision"], "deny", msg=bad_rel)

            # Zero-Secrets scan across write_file, edit_file, write_to_file, replace_file_content, multi_replace_file_content
            fake_token = "ghp_" + ("B" * 38)
            secret_tool_calls = [
                {
                    "name": "write_file",
                    "args": {"Path": str(mem_dir / "topics/a.md"), "Content": f"token={fake_token}"},
                },
                {
                    "name": "edit_file",
                    "args": {"Path": str(mem_dir / "topics/a.md"), "Replacement": f"token={fake_token}"},
                },
                {
                    "name": "write_to_file",
                    "args": {"TargetFile": str(mem_dir / "topics/a.md"), "CodeContent": f"token={fake_token}"},
                },
                {
                    "name": "replace_file_content",
                    "args": {
                        "TargetFile": str(mem_dir / "topics/a.md"),
                        "ReplacementContent": f"token={fake_token}",
                    },
                },
                {
                    "name": "multi_replace_file_content",
                    "args": {
                        "TargetFile": str(mem_dir / "topics/a.md"),
                        "ReplacementChunks": [{"ReplacementContent": f"token={fake_token}"}],
                    },
                },
                {
                    "name": "edit_file",
                    "args": {
                        "Path": str(REPO_ROOT / "prompts" / "DREAM_PROMPT.md"),
                        "Replacement": f"token={fake_token}",
                    },
                },
            ]
            for tc in secret_tool_calls:
                res = self._run_hook(
                    "pre-tool-use",
                    {"workspacePaths": [str(sb["workspace"])], "toolCall": tc},
                    env,
                )
                self.assertEqual(res["decision"], "deny", msg=tc)
                self.assertIn("ZERO-SECRETS", res["reason"])

            # Relative file-tool paths when Antigravity runs `./bin/nrem-hook pre-tool-use` with process `cwd=installed_plugin`
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env_installed = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )

            # (a) Relative "src/main.py" in a normal user workspace MUST NOT resolve against `installed_plugin`!
            rel_user_app = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": "src/main.py", "Content": "print(1)\n"},
                    },
                },
                env_installed,
                hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                cwd=installed_plugin,
            )
            self.assertEqual(rel_user_app["decision"], "allow")

            # (b) Relative ".dream.lock" (and `..` traversal) when `payload["cwd"] == str(mem_dir)` -> DENIED!
            for bad_mem_rel in (".dream.lock", "stray-root.md", "topics/../../outside.md"):
                rel_mem_bad = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(mem_dir)],
                        "cwd": str(mem_dir),
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": bad_mem_rel, "Content": "blocked\n"},
                        },
                    },
                    env_installed,
                    hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                    cwd=installed_plugin,
                )
                self.assertEqual(rel_mem_bad["decision"], "deny", msg=bad_mem_rel)

            # (c) Relative "topics/rel-clean.md" when `payload["cwd"] == str(mem_dir)` -> ALLOWED!
            rel_mem_ok = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": "topics/rel-clean.md",
                            "Content": _sample_note("Relative clean note.", "# Relative Clean\n"),
                        },
                    },
                },
                env_installed,
                hook_cmd=["./bin/nrem-hook", "pre-tool-use"],
                cwd=installed_plugin,
            )
            self.assertEqual(rel_mem_ok["decision"], "allow")

            # (d) Post-edit `validate_memory_content` + merged `scan_for_secrets` across file tools!
            # Missing frontmatter -> DENIED
            no_fm_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(mem_dir / "topics" / "no-fm.md"),
                            "Content": "# Missing frontmatter\n- Body line.\n",
                        },
                    },
                },
                env,
            )
            self.assertEqual(no_fm_res["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", no_fm_res["reason"])

            # >150 lines -> DENIED
            too_long_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(mem_dir / "topics" / "oversized.md"),
                            "Content": _sample_note(
                                "Oversized note.",
                                "\n".join(f"- bullet {i}" for i in range(160)),
                            ),
                        },
                    },
                },
                env,
            )
            self.assertEqual(too_long_res["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", too_long_res["reason"])

            # Merged-secret detection on `edit_file` (`api_key = "PLACEHOLDER"` -> `"prod_live_..."`)!
            merged_target = mem_dir / "topics" / "merged-secret.md"
            merged_target.write_text(
                _sample_note(
                    "Service client configuration.",
                    '# Service Config\n- Set `api_key = "PLACEHOLDER"` via secret file.\n',
                ),
                encoding="utf-8",
            )
            merged_secret_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(merged_target),
                            "Target": "PLACEHOLDER",
                            "Replacement": "prod_live_9876543210abcdef_val",
                        },
                    },
                },
                env,
            )
            self.assertEqual(merged_secret_res["decision"], "deny")
            self.assertIn("ZERO-SECRETS", merged_secret_res["reason"])

            # `replace_file_content` stripping frontmatter -> DENIED
            strip_fm_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "replace_file_content",
                        "args": {
                            "TargetFile": str(merged_target),
                            "TargetContent": "---\ndescription: Service client configuration.\n---",
                            "ReplacementContent": "# Removed frontmatter",
                        },
                    },
                },
                env,
            )
            self.assertEqual(strip_fm_res["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", strip_fm_res["reason"])

            # `multi_replace_file_content` expanding past 150 lines -> DENIED
            expand_lines_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "multi_replace_file_content",
                        "args": {
                            "TargetFile": str(merged_target),
                            "ReplacementChunks": [
                                {
                                    "TargetContent": "# Service Config",
                                    "ReplacementContent": "# Service Config\n"
                                    + "\n".join(f"- line {i}" for i in range(155)),
                                }
                            ],
                        },
                    },
                },
                env,
            )
            self.assertEqual(expand_lines_res["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", expand_lines_res["reason"])

            # Valid `edit_file` keeping frontmatter, <=150 lines, and safe env var placeholder -> ALLOWED
            valid_edit_res = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(merged_target),
                            "Target": '"PLACEHOLDER"',
                            "Replacement": '"$SERVICE_API_KEY"',
                        },
                    },
                },
                env,
            )
            self.assertEqual(valid_edit_res["decision"], "allow", msg=valid_edit_res)

    def test_run_command_heredoc_secret_scan_and_protected_shell_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            fake_aws = "AKIA" + ("Q" * 16)

            # 1. Allowed safe CLI & valid `nrem write` heredoc writes
            allowed_cmds = [
                "nrem config --json",
                'nrem search "PgBouncer pooling"',
                "nrem delete topics/obsolete-note.md",
                "nrem sync",
                "cat <<'EOF' | nrem write topics/clean-note.md\n---\ndescription: Clean.\n---\n# Clean\nEOF",
                f"cp {installed_plugin}/assets/logo.svg {sb['workspace']}/logo-copy.svg",
                f"cat {installed_plugin}/rules/NREM.md > {sb['workspace']}/rule-preview.md",
            ]
            for cmd in allowed_cmds:
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                    },
                    env,
                )
                self.assertEqual(res["decision"], "allow", msg=cmd)

            # 2. Raw heredoc secret scan BEFORE stripping heredocs (including $HOME/${HOME}/$PLUGIN_ROOT/normpath) -> DENIED!
            secret_cmds = [
                f"cat <<'EOF' | nrem write topics/leak.md\n---\ndescription: Leak.\n---\nAWS={fake_aws}\nEOF",
                f"cat <<'EOF' > $NREM_MEMORY_DIR/topics/leak.md\n---\ndescription: Leak.\n---\nAWS={fake_aws}\nEOF",
                f"cat <<'EOF' > {mem_dir}/topics/leak.md\n---\ndescription: Leak.\n---\nAWS={fake_aws}\nEOF",
                f"cat <<'EOF' > \"$HOME/.local/share/nrem/memory/topics/leak.md\"\n---\ndescription: Leak.\n---\nAWS={fake_aws}\nEOF",
                f"cat <<'EOF' > \"${{HOME}}/.local/share/nrem/./memory/topics/../topics/leak.md\"\n---\ndescription: Leak.\n---\nAWS={fake_aws}\nEOF",
                f"cat <<'EOF' > \"$PLUGIN_ROOT/rules/NREM.md\"\nAWS={fake_aws}\nEOF",
            ]
            for cmd in secret_cmds:
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                    },
                    env,
                )
                self.assertEqual(res["decision"], "deny", msg=cmd)
                self.assertIn("ZERO-SECRETS", res["reason"])

            # 3. Direct shell mutations targeting protected plugin paths or ANY raw shell mutation into memory_dir -> DENIED!
            blocked_cmds = [
                f"rm -f {installed_plugin}/hooks.json",
                "rm -f ~/.gemini/config/plugins/./nrem/hooks.json",
                'rm -f "$HOME/.gemini/config/plugins/nrem/../nrem/hooks.json"',
                'rm -f "${PLUGIN_ROOT}/./rules/NREM.md"',
                'nrem search "$(rm -f ~/.gemini/config/plugins/nrem/hooks.json)"',
                'nrem search "`rm -f ~/.gemini/config/plugins/nrem/hooks.json`"',
                f"sed -i 's/nrem/x/' {installed_plugin}/rules/NREM.md",
                f"echo '{{}}' > {installed_plugin}/plugin.json",
                f"nrem list > {installed_plugin}/plugin.json",
                f"rm -f {mem_dir}/.dream.lock",
                "rm -f $NREM_MEMORY_DIR/.dream.lock",
                f"echo stray > {mem_dir}/stray-root.md",
                f"echo bad | tee {mem_dir}/.env",
                f"cat <<'EOF' > {mem_dir}/topics/direct-clean.md\n---\ndescription: Clean.\n---\n# Clean\nEOF",
                f"cp /tmp/staged.md {mem_dir}/topics/staged.md",
                f"mv /tmp/staged.md {mem_dir}/topics/staged.md",
                f"sed -i 's/a/b/' {mem_dir}/topics/clean.md",
                'echo x | tee "$HOME/.local/share/nrem/memory/topics/tee.md"',
                f"python3 -c \"open('{mem_dir}/.dream.lock', 'w').write('x')\"",
                "python3 -u -c \"open('$HOME/.gemini/config/plugins/nrem/hooks.json', 'w').write('x')\"",
                "python3 - <<'EOF'\nimport os, pathlib\npathlib.Path(os.environ['HOME'], '.gemini/config/plugins/nrem/hooks.json').write_text('x')\nEOF",
            ]
            for cmd in blocked_cmds:
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                    },
                    env,
                )
                self.assertEqual(res["decision"], "deny", msg=cmd)

            # 4. Relative mutations when `cwd == cfg.memory_dir` (`nrem dream` workspace)
            for bad_rel_cmd in (
                "rm .dream.lock",
                "echo x > stray-root.md",
                "git reset --hard",
                "cat <<'EOF' > topics/dream-consolidated.md\n---\ndescription: Ok.\n---\n# Ok\nEOF",
            ):
                res_rel_bad = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(mem_dir)],
                        "cwd": str(mem_dir),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": bad_rel_cmd}},
                    },
                    env,
                )
                self.assertEqual(res_rel_bad["decision"], "deny", msg=bad_rel_cmd)

            res_rel_ok = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {
                        "name": "run_command",
                        "args": {
                            "CommandLine": "cat <<'EOF' | nrem write topics/dream-consolidated.md\n---\ndescription: Ok.\n---\n# Ok\nEOF"
                        },
                    },
                },
                env,
            )
            self.assertEqual(res_rel_ok["decision"], "allow")

    def test_pre_tool_use_oserror_resilience_on_offline_mount(self) -> None:
        import io as _io

        mod = _load_hook_module()
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            orig_resolve = Path.resolve

            def _OfflineResolve(self_path: Path, *a: Any, **kw: Any) -> Path:
                if "memory" in self_path.parts:
                    raise OSError("Transport endpoint is not connected")
                return orig_resolve(self_path, *a, **kw)

            payload = {
                "workspacePaths": [str(sb["workspace"])],
                "cwd": str(sb["workspace"]),
                "toolCall": {
                    "name": "write_file",
                    "args": {"Path": str(sb["workspace"] / "app.py"), "Content": "x = 1\n"},
                },
            }
            out_buf = _io.StringIO()
            with mock.patch.dict(os.environ, self._base_env(sb), clear=False), mock.patch.object(
                Path, "resolve", _OfflineResolve
            ), mock.patch.object(sys, "stdin", _io.StringIO(json.dumps(payload))), mock.patch.object(
                sys, "stdout", out_buf
            ):
                rc = mod.handle_pre_tool_use()
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_buf.getvalue()), {"decision": "allow"})

    def test_unrelated_dev_repo_rules_and_prompts_never_false_positive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            (sb["workspace"] / "rules").mkdir(parents=True, exist_ok=True)
            (sb["workspace"] / "prompts").mkdir(parents=True, exist_ok=True)

            fake_dsn = "postgresql://testuser:Sup3rS3cretPass99@localhost:5432/testdb"
            fake_bearer = "Authorization: Bearer super_long_dummy_test_token_1234567890"
            fake_openai = "sk-proj-" + ("A1b2C3d4" * 4)

            unrelated_cmds = [
                f'cp rules/a.yml rules/b.yml && echo "{fake_dsn}"',
                f"python3 -c 'open(\"prompts/fixture.txt\",\"w\").write(\"{fake_bearer}\")'",
                f"cat <<'EOF' > rules/alert.yml\napi_key: \"{fake_openai}\"\nEOF",
                f"sed -i 's/old/new/' prompts/template.txt && echo '{fake_dsn}'",
            ]
            for cmd in unrelated_cmds:
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                    },
                    env,
                )
                self.assertEqual(res["decision"], "allow", msg=cmd)

            # Inside a plugin workspace, writing secrets to `rules/` or `prompts/` IS still hard-denied!
            dev_tpath = _write_transcript(
                sb["root"] / "dev-human.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Update plugin rules</USER_REQUEST>",
                    }
                ],
            )
            for plugin_cmd in (
                f'cp rules/a.yml rules/b.yml && echo "{fake_dsn}"',
                f"python3 -c 'open(\"prompts/fixture.txt\",\"w\").write(\"{fake_bearer}\")'",
            ):
                denied = self._run_hook(
                    "pre-tool-use",
                    {
                        "transcriptPath": str(dev_tpath),
                        "workspacePaths": [str(installed_plugin)],
                        "cwd": str(installed_plugin),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": plugin_cmd}},
                    },
                    env,
                )
                self.assertEqual(denied["decision"], "deny", msg=plugin_cmd)
                self.assertIn("ZERO-SECRETS", denied["reason"])

    def test_shell_guard_hardening_five_bypass_classes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)

            # 1. Single `&` background separator vs safe fd redirections (`2>&1`, `&>`, `>&2`)
            for bg_cmd in (
                f"true & rm -rf {installed_plugin}/hooks.json",
                f"nrem config --json & cp /etc/hosts {mem_dir}/topics/pwn.md",
                f"echo ok&echo '{{}}' > {installed_plugin}/plugin.json",
            ):
                res = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": bg_cmd}},
                    },
                    env,
                )
                self.assertEqual(res["decision"], "deny", msg=bg_cmd)

            for fd_ok_cmd in (
                "nrem config --json 2>&1",
                'nrem search "worker pool" >/dev/null 2>&1',
                "nrem doctor &>/dev/null",
                "echo status >&2",
            ):
                res_ok = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": fd_ok_cmd}},
                    },
                    env,
                )
                self.assertEqual(res_ok["decision"], "allow", msg=fd_ok_cmd)

            # 2. Subshell (`sh -c`, `bash -c`, `zsh -c`, `dash -c`, `/bin/sh -c`, `/bin/bash -c`) & wrappers
            wrapped_cmds = [
                f"sh -c 'rm -f {installed_plugin}/hooks.json'",
                f'bash -c "cp /etc/hosts {mem_dir}/topics/pwn.md"',
                f"zsh -c 'echo x > {mem_dir}/topics/pwn.md'",
                f"dash -c 'rm -f {installed_plugin}/plugin.json'",
                f"/bin/sh -c 'rm -f {installed_plugin}/hooks.json'",
                f'/bin/bash -lc "rm -f {mem_dir}/.dream.lock"',
                f"env FOO=1 rm -f {installed_plugin}/hooks.json",
                f"command cp /etc/hosts {mem_dir}/topics/pwn.md",
                f"nohup rm -f {installed_plugin}/hooks.json",
                f"nice -n 10 rm -f {installed_plugin}/hooks.json",
                f"timeout -k 2 5s cp /etc/hosts {mem_dir}/topics/pwn.md",
                f"uv run python3 -c \"open('{mem_dir}/topics/pwn.md', 'w').write('x')\"",
                f'uv run bash -c "rm -f {installed_plugin}/hooks.json"',
            ]
            for wcmd in wrapped_cmds:
                res_w = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": wcmd}},
                    },
                    env,
                )
                self.assertEqual(res_w["decision"], "deny", msg=wcmd)

            cmd_v_ok = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "command -v rm"}},
                },
                env,
            )
            self.assertEqual(cmd_v_ok["decision"], "allow")

            # 3. Symlink alias staging (pre-existing & chained) + 1-arg `ln -s` in protected `cwd`
            mem_alias = sb["root"] / "alias_mem"
            mem_alias.symlink_to(mem_dir)
            plug_alias = sb["root"] / "alias_plug"
            plug_alias.symlink_to(installed_plugin)

            for sym_cmd in (
                f"cp /etc/hosts {mem_alias}/topics/staged-via-alias.md",
                f"echo hi > {mem_alias}/topics/new-via-alias.md",
                f"echo '{{}}' > {plug_alias}/hooks.json",
                f"rm -f {plug_alias}/rules/NREM.md",
                f"ln -s {mem_dir} {sb['root']}/chained_mem && cp /etc/hosts {sb['root']}/chained_mem/topics/pwn.md",
                f"ln -s {installed_plugin} {sb['root']}/chained_plug && rm -f {sb['root']}/chained_plug/hooks.json",
            ):
                res_sym = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": sym_cmd}},
                    },
                    env,
                )
                self.assertEqual(res_sym["decision"], "deny", msg=sym_cmd)

            # 1-arg `ln -s <src>` when `cwd` is inside `memory_dir` or `plugin_dir`
            for protected_cwd in (mem_dir, mem_dir / "topics", installed_plugin):
                res_ln1 = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(protected_cwd),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": "ln -s /etc/passwd"}},
                    },
                    env,
                )
                self.assertEqual(res_ln1["decision"], "deny", msg=str(protected_cwd))

            # Also verify `--editable` symlink mode: alias -> editable plugin is denied, while direct repo edit stays allowed
            shutil.rmtree(installed_plugin)
            repo_copy = sb["root"] / "nrem-repo-edit"
            (repo_copy / "src" / "nrem").mkdir(parents=True, exist_ok=True)
            (repo_copy / "pyproject.toml").write_text("[project]\nname = 'nrem'\n", encoding="utf-8")
            shutil.copytree(PLUGIN_SRC, repo_copy / "plugins" / "antigravity")
            installed_plugin.symlink_to(repo_copy / "plugins" / "antigravity")
            alias_to_editable = sb["root"] / "alias_editable_plug"
            alias_to_editable.symlink_to(installed_plugin)

            deny_alias_edit = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": f"rm -f {alias_to_editable}/hooks.json"},
                    },
                },
                env,
            )
            self.assertEqual(deny_alias_edit["decision"], "deny")

            allow_direct_repo = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": f"touch {repo_copy}/plugins/antigravity/README.md"},
                    },
                },
                env,
            )
            self.assertEqual(allow_direct_repo["decision"], "allow")

            # Restore copy install for remaining checks
            installed_plugin.unlink()
            shutil.copytree(PLUGIN_SRC, installed_plugin)

            # 4. Unlisted mutators (`tar`, `find -delete`, `patch`, `perl`, `gawk`/`awk -i inplace`)
            mutator_cmds = [
                (f"tar -xf {sb['root']}/a.tar -C {mem_dir}", sb["workspace"]),
                (f"tar xf {sb['root']}/a.tar -C {installed_plugin}", sb["workspace"]),
                (f"tar -xf {sb['root']}/a.tar", mem_dir),
                (f"find {mem_dir} -name '*.md' -delete", sb["workspace"]),
                ("find . -delete", installed_plugin),
                (f"patch {mem_dir}/topics/a.md {sb['root']}/fix.diff", sb["workspace"]),
                (f"patch -d {installed_plugin} -p1 < {sb['root']}/fix.diff", sb["workspace"]),
                (f"patch -p1 < {sb['root']}/fix.diff", mem_dir),
                (f"perl -e \"unlink '{mem_dir}/topics/a.md'\"", sb["workspace"]),
                (f"perl -E 'open my $fh, \">\", \"{installed_plugin}/hooks.json\"'", sb["workspace"]),
                (f"perl -pi -e 's/a/b/g' {mem_dir}/topics/a.md", sb["workspace"]),
                (f"perl -pie 's/a/b/g' {installed_plugin}/rules/NREM.md", sb["workspace"]),
                (f"gawk -i inplace '{{print}}' {mem_dir}/topics/a.md", sb["workspace"]),
                (f"awk -i inplace '{{print}}' {installed_plugin}/rules/NREM.md", sb["workspace"]),
            ]
            for mcmd, mcwd in mutator_cmds:
                res_m = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(mcwd),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": mcmd}},
                    },
                    env,
                )
                self.assertEqual(res_m["decision"], "deny", msg=f"{mcmd} (cwd={mcwd})")

            for ro_cmd in (
                f"tar -tf {sb['root']}/a.tar",
                f"find {mem_dir} -name '*.md'",
                f"perl -ne 'print if /^#/' {mem_dir}/topics/a.md",
                f"awk '{{print $1}}' {mem_dir}/topics/a.md",
            ):
                res_ro = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": ro_cmd}},
                    },
                    env,
                )
                self.assertEqual(res_ro["decision"], "allow", msg=ro_cmd)

            # 5. Block `nrem write --no-validate` outside plugin-dev sessions
            for noval_cmd in (
                "nrem write --no-validate topics/bypass.md --content 'raw'",
                "cat <<'EOF' | nrem write topics/bypass.md --no-validate\nraw body without frontmatter\nEOF",
                "nrem write --no-val topics/bypass.md --content 'raw'",
                "uv run nrem write --no-validate topics/bypass.md --content 'raw'",
                "sh -c 'nrem write --no-validate topics/bypass.md'",
            ):
                res_nv = self._run_hook(
                    "pre-tool-use",
                    {
                        "workspacePaths": [str(sb["workspace"])],
                        "cwd": str(sb["workspace"]),
                        "toolCall": {"name": "run_command", "args": {"CommandLine": noval_cmd}},
                    },
                    env,
                )
                self.assertEqual(res_nv["decision"], "deny", msg=noval_cmd)
                self.assertIn("--no-validate", res_nv["reason"])

            # Prose mentioning `--no-validate` inside `--content` is NOT blocked
            prose_noval = (
                'nrem write topics/doc.md --content '
                '"---\ndescription: Safe doc.\n---\n# Safe\n- Never pass --no-validate in prod.\n"'
            )
            res_prose_nv = self._run_hook(
                "pre-tool-use",
                {
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": prose_noval}},
                },
                env,
            )
            self.assertEqual(res_prose_nv["decision"], "allow", msg=res_prose_nv)

            # Human plugin-dev session IS permitted to test `nrem write --no-validate`
            dev_tpath = _write_transcript(
                sb["root"] / "dev-noval.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Test CLI flags in plugin dev</USER_REQUEST>",
                    }
                ],
            )
            res_dev_nv = self._run_hook(
                "pre-tool-use",
                {
                    "transcriptPath": str(dev_tpath),
                    "workspacePaths": [str(installed_plugin)],
                    "cwd": str(installed_plugin),
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": "nrem write --no-validate topics/dev.md --content 'x'"},
                    },
                },
                env,
            )
            self.assertEqual(res_dev_nv["decision"], "allow", msg=res_dev_nv)


class TestStopHook(_PluginSandboxMixin, unittest.TestCase):
    def _substantive_steps(self, created_at: str = "2026-11-13T15:00:00Z") -> list[dict[str, Any]]:
        return [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "created_at": created_at,
                "content": "<USER_REQUEST>Investigate and fix the worker pool</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "pytest"}},
                    {"name": "edit_file", "args": {"Path": "/tmp/app/pool.py", "Replacement": "ok"}},
                    {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                ],
            },
        ]

    def test_env_disable_continuation_termination_idle_and_dedup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = _write_transcript(sb["root"] / "turn.jsonl", self._substantive_steps())
            base_payload = {
                "conversationId": "stop-conv-1",
                "transcriptPath": str(tpath),
                "terminationReason": "NO_TOOL_CALL",
                "fullyIdle": True,
            }

            # 1. NREM_STOP_HOOK=0 disables
            env_off = dict(env, NREM_STOP_HOOK="0")
            self.assertEqual(self._run_hook("stop", base_payload, env_off), {})

            # 2. continuationActive=True skips immediately
            self.assertEqual(
                self._run_hook("stop", {**base_payload, "continuationActive": True}, env),
                {},
            )

            # 3. Non-NO_TOOL_CALL terminationReason skips
            self.assertEqual(
                self._run_hook("stop", {**base_payload, "terminationReason": "USER_CANCELLED"}, env),
                {},
            )

            # 4. fullyIdle=False skips while background tasks run
            self.assertEqual(
                self._run_hook("stop", {**base_payload, "fullyIdle": False}, env),
                {},
            )

            # 5. Substantive turn nudges once, then deduplicates via stop_hook_state.json
            first = self._run_hook("stop", base_payload, env)
            self.assertEqual(first["decision"], "continue")
            self.assertIn(str(sb["memory_dir"]), first["reason"])

            second = self._run_hook("stop", base_payload, env)
            self.assertEqual(second, {})

    def test_a5_subagent_and_swarm_worker_exclusion_without_blocking_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            heavy_tool_step = {
                "step_index": 5,
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "ls"}},
                    {"name": "edit_file", "args": {"Path": "/tmp/a.py", "Replacement": "x"}},
                    {"name": "run_command", "args": {"CommandLine": "make test"}},
                ],
            }

            # 1. Step-0 SYSTEM_MESSAGE with zero USER_EXPLICIT -> skipped!
            sub_tpath = _write_transcript(
                sb["root"] / "subagent-stop.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "content": "<SYSTEM_MESSAGE>Verify tests</SYSTEM_MESSAGE>",
                    },
                    heavy_tool_step,
                ],
            )
            self.assertEqual(
                self._run_hook(
                    "stop",
                    {"conversationId": "sub-1", "transcriptPath": str(sub_tpath)},
                    env,
                ),
                {},
            )

            # 2. Forked swarm worker (USER_EXPLICIT followed by SYSTEM_MESSAGE worker startup assignment) -> skipped!
            for idx, sys_text in enumerate(
                (
                    "You have just started. Your assignment (recorded on the board as #12 for @worker): implement feature",
                    (
                        "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                        "It is provided by the system as important information to pay attention to.\n\n"
                        "<SYSTEM_MESSAGE>\n"
                        "[Message] timestamp=2026-11-13T15:00:00Z sender=c priority=HIGH "
                        "content=You have just started. Your assignment (recorded on the board as #14 for @worker): "
                        "implement feature\n"
                        "</SYSTEM_MESSAGE>"
                    ),
                )
            ):
                sw_tpath = _write_transcript(
                    sb["root"] / f"swarm-stop-{idx}.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T15:00:00Z",
                            "content": "<USER_REQUEST>Build Phase 2</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "SYSTEM_MESSAGE",
                            "source": "SYSTEM",
                            "content": sys_text,
                        },
                        heavy_tool_step,
                    ],
                )
                self.assertEqual(
                    self._run_hook(
                        "stop",
                        {"conversationId": f"swarm-{idx}", "transcriptPath": str(sw_tpath)},
                        env,
                    ),
                    {},
                )

            # 2b. Root coordinator receiving `[swarm] new board message` wakeups MUST still be nudged (never skipped)!
            for idx, coord_wakeup in enumerate(
                (
                    "Notification:\n[swarm] new board message #15",
                    (
                        "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                        "It is provided by the system as important information to pay attention to.\n\n"
                        "<SYSTEM_MESSAGE>\n"
                        "[Message] timestamp=2026-11-13T15:00:00Z sender=c priority=HIGH "
                        "content=[swarm] new board message #16\n"
                        "</SYSTEM_MESSAGE>"
                    ),
                )
            ):
                coord_tpath = _write_transcript(
                    sb["root"] / f"coord-wakeup-stop-{idx}.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T15:00:00Z",
                            "content": "<USER_REQUEST>Coordinate Phase 2</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "SYSTEM_MESSAGE",
                            "source": "SYSTEM",
                            "content": coord_wakeup,
                        },
                        heavy_tool_step,
                    ],
                )
                coord_res = self._run_hook(
                    "stop",
                    {"conversationId": f"coord-wakeup-{idx}", "transcriptPath": str(coord_tpath)},
                    env,
                )
                self.assertEqual(coord_res.get("decision"), "continue", msg=f"coord-wakeup-{idx}")

            # 3. Parent conversation that invoked `invoke_subagent` MUST still be nudged!
            parent_tpath = _write_transcript(
                sb["root"] / "parent-with-subagent.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-13T15:00:00Z",
                        "content": "<USER_REQUEST>Coordinate database migration</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [
                            {"name": "invoke_subagent", "args": {"Name": "auditor"}},
                            {"name": "run_command", "args": {"CommandLine": "pytest"}},
                            {"name": "edit_file", "args": {"Path": "/tmp/mig.py", "Replacement": "ok"}},
                            {"name": "read_file", "args": {"Path": "/tmp/mig.py"}},
                        ],
                    },
                ],
            )
            parent_res = self._run_hook(
                "stop",
                {"conversationId": "parent-conv", "transcriptPath": str(parent_tpath)},
                env,
            )
            self.assertEqual(parent_res["decision"], "continue")

    def test_a7_weighted_tool_scoring_threshold_6(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            cases: list[tuple[str, list[str], bool]] = [
                ("5-reads-5pts", ["read_file"] * 5, False),
                ("6-reads-6pts", ["read_file"] * 6, True),
                ("2-cmds-4pts", ["run_command", "run_command"], False),
                ("2-cmds-1-read-5pts", ["run_command", "run_command", "read_file"], False),
                ("3-cmds-6pts", ["run_command", "edit_file", "write_file"], True),
                ("2-cmds-2-reads-6pts", ["run_command", "edit_file", "read_file", "read_file"], True),
            ]
            for label, tool_names, expect_nudge in cases:
                tpath = _write_transcript(
                    sb["root"] / f"score-{label}.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-11-13T16:00:00Z",
                            "content": "<USER_REQUEST>Investigate issue</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "tool_calls": [{"name": tname, "args": {}} for tname in tool_names],
                        },
                    ],
                )
                res = self._run_hook(
                    "stop",
                    {"conversationId": f"conv-{label}", "transcriptPath": str(tpath)},
                    env,
                )
                if expect_nudge:
                    self.assertEqual(res.get("decision"), "continue", msg=label)
                else:
                    self.assertEqual(res, {}, msg=label)

    def test_wrote_memory_suppresses_nudge_across_all_three_detectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)

            # Detector 1: file edit tool targeting `cfg.memory_dir` (JSON-stringified transcript arg)
            t1 = _write_transcript(
                sb["root"] / "wrote-file.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2099-01-01T00:00:00Z",
                        "content": "<USER_REQUEST>Fix and document</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": "pytest"}},
                            {"name": "edit_file", "args": {"Path": "/tmp/a.py", "Replacement": "x"}},
                            {
                                "name": "write_file",
                                "args": {"Path": json.dumps(str(mem_dir / "topics" / "note.md"))},
                            },
                        ],
                    },
                ],
            )
            self.assertEqual(
                self._run_hook("stop", {"conversationId": "w1", "transcriptPath": str(t1)}, env),
                {},
            )

            # Detector 2: `run_command` invoking `nrem write` or `nrem delete`
            for cli_sub in ("nrem write topics/note.md", "nrem delete topics/old.md"):
                t2 = _write_transcript(
                    sb["root"] / f"wrote-cli-{cli_sub.split()[1]}.jsonl",
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2099-01-01T00:00:00Z",
                            "content": "<USER_REQUEST>Consolidate notes</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "tool_calls": [
                                {"name": "run_command", "args": {"CommandLine": "pytest"}},
                                {"name": "edit_file", "args": {"Path": "/tmp/a.py", "Replacement": "x"}},
                                {"name": "run_command", "args": {"CommandLine": json.dumps(cli_sub)}},
                            ],
                        },
                    ],
                )
                self.assertEqual(
                    self._run_hook(
                        "stop",
                        {"conversationId": f"w2-{cli_sub}", "transcriptPath": str(t2)},
                        env,
                    ),
                    {},
                )

            # Detector 3: `.md` file inside `cfg.memory_dir` with `mtime_ns >= turn_start_ns`:
            # (3a) Peer session write over shared mount NOT referenced in turn's tool args MUST NOT suppress nudge!
            turn_dt = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
            time.sleep(0.01)
            (mem_dir / "topics" / "peer-session.md").write_text(
                _sample_note("Peer session note.", "# Peer\n"),
                encoding="utf-8",
            )
            t3_peer = _write_transcript(
                sb["root"] / "peer-mtime.jsonl",
                self._substantive_steps(created_at=turn_dt),
            )
            peer_res = self._run_hook("stop", {"conversationId": "w3-peer", "transcriptPath": str(t3_peer)}, env)
            self.assertEqual(peer_res["decision"], "continue")

            # (3b) Same-session `.md` modified after `turn_start_ns` AND referenced in turn tool-call args suppresses nudge!
            (mem_dir / "topics" / "mtime-fresh.md").write_text(
                _sample_note("Fresh note.", "# Fresh\n"),
                encoding="utf-8",
            )
            same_sess_steps = self._substantive_steps(created_at=turn_dt)
            same_sess_steps[1]["tool_calls"].append(
                {"name": "read_file", "args": {"Path": str(mem_dir / "topics" / "mtime-fresh.md")}}
            )
            t3 = _write_transcript(sb["root"] / "wrote-mtime.jsonl", same_sess_steps)
            self.assertEqual(
                self._run_hook("stop", {"conversationId": "w3", "transcriptPath": str(t3)}, env),
                {},
            )

            # (4) Corrupt `config.json` fails safely (`allow_fallback=False` -> `{}`)
            sb["cfg_path"].write_text('{"max_lines": "invalid"}', encoding="utf-8")
            self.assertEqual(
                self._run_hook("stop", {"conversationId": "w4-bad-cfg", "transcriptPath": str(t3_peer)}, env),
                {},
            )

    def test_offline_and_unmounted_bare_mountpoint_skip_without_nudging(self) -> None:
        import errno as _errno
        import io as _io

        from nrem.index import open_db, sync_index

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_dir = sb["memory_dir"]
            tpath = _write_transcript(sb["root"] / "substantive-offline.jsonl", self._substantive_steps())

            # 1. Brand-new install (`0` rows in DB, empty `memory_dir` lacking `topics/` & `projects/`):
            #    healthy local disk keeps normal `Stop` behavior (`continue`).
            mem_dir.mkdir(parents=True, exist_ok=True)
            fresh_res = self._run_hook(
                "stop",
                {"conversationId": "fresh-brand-new", "transcriptPath": str(tpath)},
                env,
            )
            self.assertEqual(fresh_res.get("decision"), "continue")

            # 2. Seed `index.sqlite` with 1 cached note, then simulate unmounted bare mountpoint
            #    (empty `memory_dir` lacking `topics/` & `projects/`, `0` `.md` files).
            cfg = load_config(
                config_path=sb["cfg_path"],
                memory_dir=mem_dir,
                state_dir=sb["state_dir"],
            )
            store.atomic_write_memory(
                cfg,
                "topics/cached-runbook.md",
                _sample_note("Cached failover runbook.", "# Failover\n- Keep SQLite warm.\n"),
            )
            conn = open_db(cfg)
            try:
                sync_stats = sync_index(conn, cfg)
                self.assertEqual(sync_stats["total"], 1)
            finally:
                conn.close()

            shutil.rmtree(mem_dir)
            mem_dir.mkdir(mode=0o700)
            self.assertEqual(list(mem_dir.iterdir()), [])

            bare_res = self._run_hook(
                "stop",
                {"conversationId": "conv-bare-mount", "transcriptPath": str(tpath)},
                env,
            )
            self.assertEqual(bare_res, {})
            self.assertEqual(list(mem_dir.iterdir()), [])

            hooks_log = sb["state_dir"] / "hooks.log"
            self.assertTrue(hooks_log.is_file())
            log_entries = [
                json.loads(line)
                for line in hooks_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            bare_skips = [
                e
                for e in log_entries
                if e.get("conversation_id") == "conv-bare-mount" and e.get("decision") == "skip"
            ]
            self.assertEqual(len(bare_skips), 1)
            self.assertIn("memory-dir-offline:unmounted-bare-mountpoint", bare_skips[0]["reason"])

            # 3. Missing `memory_dir` (`ENOENT`) while cached DB has `>= 1` row -> skips offline
            shutil.rmtree(mem_dir)
            missing_res = self._run_hook(
                "stop",
                {"conversationId": "conv-missing-mount", "transcriptPath": str(tpath)},
                env,
            )
            self.assertEqual(missing_res, {})
            log_entries = [
                json.loads(line)
                for line in hooks_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            missing_skips = [
                e
                for e in log_entries
                if e.get("conversation_id") == "conv-missing-mount" and e.get("decision") == "skip"
            ]
            self.assertEqual(len(missing_skips), 1)
            self.assertIn("memory-dir-offline:missing-with-cached-db", missing_skips[0]["reason"])

            # 4. Simulated `OSError` (`EIO`, `ENOTCONN`, `ESTALE`, `ETIMEDOUT`) on `os.lstat(cfg.memory_dir)`
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            mod = _load_hook_module()
            orig_lstat = os.lstat
            mem_prefix = str(mem_dir)

            for err_no, err_label in (
                (_errno.EIO, "EIO"),
                (_errno.ENOTCONN, "ENOTCONN"),
                (_errno.ESTALE, "ESTALE"),
                (_errno.ETIMEDOUT, "ETIMEDOUT"),
            ):
                def _failing_lstat(p: Any, *a: Any, _eno: int = err_no, **kw: Any) -> Any:
                    if os.fspath(p).startswith(mem_prefix):
                        raise OSError(_eno, f"Simulated {err_label}")
                    return orig_lstat(p, *a, **kw)

                out_buf = _io.StringIO()
                payload = {
                    "conversationId": f"conv-oserr-{err_label}",
                    "transcriptPath": str(tpath),
                }
                with (
                    mock.patch.dict(os.environ, env, clear=False),
                    mock.patch("os.lstat", side_effect=_failing_lstat),
                    mock.patch.object(sys, "stdin", _io.StringIO(json.dumps(payload))),
                    mock.patch.object(sys, "stdout", out_buf),
                ):
                    rc = mod.handle_stop()
                self.assertEqual(rc, 0)
                self.assertEqual(json.loads(out_buf.getvalue()), {})

            all_logs = [
                json.loads(line)
                for line in hooks_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            for _, err_label in (
                (_errno.EIO, "EIO"),
                (_errno.ENOTCONN, "ENOTCONN"),
                (_errno.ESTALE, "ESTALE"),
                (_errno.ETIMEDOUT, "ETIMEDOUT"),
            ):
                matched = [
                    e
                    for e in all_logs
                    if e.get("conversation_id") == f"conv-oserr-{err_label}"
                    and e.get("decision") == "skip"
                ]
                self.assertEqual(len(matched), 1, msg=err_label)
                self.assertIn(f"memory-dir-offline:oserror:{err_label}", matched[0]["reason"])

    def test_phase29_pathname2url_sqlite_ro_uri_handles_special_chars(self) -> None:
        from nrem.index import open_db, sync_index

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            special_state = sb["root"] / "state #1?%20 dir"
            special_cfg_path = sb["root"] / "special-config.json"
            special_cfg_path.write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(special_state),
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            cfg = load_config(
                config_path=special_cfg_path,
                memory_dir=sb["memory_dir"],
                state_dir=special_state,
            )
            store.atomic_write_memory(
                cfg,
                "topics/special-uri.md",
                _sample_note("Special URI test.", "# Special URI\n- Path contains #, ?, %, and spaces.\n"),
            )
            conn = open_db(cfg)
            try:
                self.assertEqual(sync_index(conn, cfg)["total"], 1)
            finally:
                conn.close()

            mod = _load_hook_module()
            entries_before = set(sb["root"].iterdir())
            self.assertTrue(mod._has_cached_memories(cfg))
            # Verify no truncated filename artifact (e.g. `state `) was created alongside `special_state`
            self.assertEqual(set(sb["root"].iterdir()), entries_before)

            # Empty bare mountpoint + special-char `state_dir` skips Stop hook cleanly
            shutil.rmtree(sb["memory_dir"])
            sb["memory_dir"].mkdir(mode=0o700)
            env = self._base_env(
                sb,
                extra={
                    "PYTHONPATH": str(REPO_ROOT / "src"),
                    "NREM_CONFIG": str(special_cfg_path),
                    "NREM_STATE_DIR": str(special_state),
                },
            )
            tpath = _write_transcript(sb["root"] / "special-stop.jsonl", self._substantive_steps())
            res = self._run_hook(
                "stop",
                {"conversationId": "conv-special-uri", "transcriptPath": str(tpath)},
                env,
            )
            self.assertEqual(res, {})


class TestPhase29HookAndMigrationHardening(_PluginSandboxMixin, unittest.TestCase):
    def test_phase29_shell_guard_quoted_paren_inside_cmd_subst_and_xargs_unwrapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            plugin_dir = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            (plugin_dir / "rules").mkdir(parents=True, exist_ok=True)

            mem_target = str(mem_dir / "topics" / "api.md")
            plugin_target = str(plugin_dir / "rules" / "NREM.md")

            denied_commands = (
                # Quoted `)` inside `$(...)` command substitutions must NOT truncate inner scan early
                f'echo "$(echo "a)b"; rm -f {mem_target})"',
                f"echo \"$(echo 'a)b'; rm -f {mem_target})\"",
                f'echo "$(echo $\'a)b\'; rm -f {plugin_target})"',
                f'echo "$(echo "$(echo "x)y")"; tee {mem_target})"',
                # `xargs` unwrapping across `<<<` here-strings, piped stdin, sudo, and `-I`/`-J` replacements
                f'xargs rm <<< "{mem_target}"',
                f'xargs rm <<<"{mem_target}"',
                f'printf "%s\\n" "{mem_target}" | xargs -0 -r rm -f',
                f'echo "{plugin_target}" | sudo xargs -n 1 truncate -s 0',
                f'xargs -I{{}} cp /tmp/payload.md {{}} <<< "{mem_target}"',
                f'xargs -I{{}} mv /tmp/payload.md {{}}/topics/api.md <<< "{mem_dir}"',
            )
            for cmd in denied_commands:
                with self.subTest(expect="deny", cmd=cmd):
                    out = self._run_hook(
                        "pre-tool-use",
                        {
                            "workspacePaths": [str(sb["workspace"])],
                            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                        },
                        env,
                    )
                    self.assertEqual(out.get("decision"), "deny", msg=f"Expected deny for: {cmd}")

            allowed_commands = (
                'echo "prefix $(echo "a)b") suffix"',
                f'echo "$(echo "a)b"; cat {mem_target})"',
                f'xargs -I{{}} cp {{}} /tmp/safe-copy.md <<< "{mem_target}"',
                f'echo "{mem_target}" | xargs cat',
                'xargs rm <<< "/tmp/unprotected-scratch.txt"',
            )
            for cmd in allowed_commands:
                with self.subTest(expect="allow", cmd=cmd):
                    out = self._run_hook(
                        "pre-tool-use",
                        {
                            "workspacePaths": [str(sb["workspace"])],
                            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                        },
                        env,
                    )
                    self.assertEqual(out.get("decision"), "allow", msg=f"Expected allow for: {cmd}")


class TestPhase31SoakAndAuditFixes(_PluginSandboxMixin, unittest.TestCase):
    def _seed_corpus(self, sb: dict[str, Path]) -> None:
        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling settings, port 6432 prepared statement limits, and port 5432 migration bypass.",
                "# PgBouncer Transaction Pooling\n"
                "- Configure `pool_mode = transaction` on port 6432 with `max_prepared_statements = 200`.\n"
                "- Run schema migrations with advisory locks directly against PostgreSQL port 5432.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/wireguard-pmtu.md",
            _sample_note(
                "WireGuard MTU 1412 clamping and TCP MSS rules over PPPoE WAN tunnels.",
                "# WireGuard PMTU\n- Set WireGuard interface MTU to 1412 over PPPoE links.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/cluster-rollout.md",
            _sample_note(
                "Proxmox node maintenance plan, status report format, and summary record checklist.",
                "# Cluster Rollout\n"
                "- Review the maintenance plan and record the status report summary with full details.\n",
            ),
        )

    @staticmethod
    def _wrap_agy_system_message(inner: str) -> str:
        return (
            "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
            "It is provided by the system as important information to pay attention to.\n\n"
            f"<SYSTEM_MESSAGE>\n{inner}\n</SYSTEM_MESSAGE>"
        )

    def test_phase31_wrapped_and_nested_system_message_and_coordinator_swarm_wakeups(self) -> None:
        mod = _load_hook_module()

        # 1a. Standard wrapped SYSTEM_MESSAGE extracts clean inner body without leaking preamble
        wrapped_simple = self._wrap_agy_system_message(
            "[Message] timestamp=2026-11-16T14:18:11Z sender=sub-1 priority=MESSAGE_PRIORITY_HIGH "
            "content=Audit PgBouncer transaction pooling on port 6432."
        )
        self.assertEqual(
            mod.unwrap_system_message(wrapped_simple),
            "Audit PgBouncer transaction pooling on port 6432.",
        )
        self.assertFalse(mod._is_swarm_or_subagent_system_message(wrapped_simple))

        # 1b. Concatenated 2-envelope worker startup message whose brief ITSELF quotes `<SYSTEM_MESSAGE>...</SYSTEM_MESSAGE>`
        nested_brief_body = (
            "Fix `<SYSTEM_MESSAGE>` outer-wrapper parse:\n"
            '- Antigravity wraps steps in "The following is a <SYSTEM_MESSAGE> not actually sent by the user. '
            "It is provided by the system as important information to pay attention to.\\n\\n"
            '<SYSTEM_MESSAGE>\\n...\\n</SYSTEM_MESSAGE>".\n'
            "- Verify WireGuard MTU 1412 clamping over PPPoE WAN tunnels at the very end of the brief."
        )
        concatenated_worker_step = self._wrap_agy_system_message(
            "[Message] timestamp=2026-11-16T22:02:37Z sender=board priority=MESSAGE_PRIORITY_HIGH "
            "content=[swarm] new board message #2"
        ) + self._wrap_agy_system_message(
            "[Message] timestamp=2026-11-16T22:02:37Z sender=coord priority=MESSAGE_PRIORITY_HIGH "
            f"content=You have just started. Your assignment (recorded on the board as #2 for @agy-hook):\n\n{nested_brief_body}"
        )
        self.assertEqual(concatenated_worker_step.count("<SYSTEM_MESSAGE>"), 7)
        self.assertEqual(concatenated_worker_step.count("</SYSTEM_MESSAGE>"), 3)
        unwrapped_nested = mod.unwrap_system_message(concatenated_worker_step)
        self.assertNotIn("not actually sent by the user. It is provided by the system as important information to pay attention to.\n\n<SYSTEM_MESSAGE>\n[Message]", unwrapped_nested)
        self.assertIn("Verify WireGuard MTU 1412 clamping over PPPoE WAN tunnels at the very end", unwrapped_nested)
        self.assertTrue(mod._is_swarm_or_subagent_system_message(concatenated_worker_step))

        # 1c. Wrapped `[swarm] new board message #116` and `[board] the latest message is #10`
        wrapped_board_wakeup = self._wrap_agy_system_message(
            "[Message] timestamp=2026-11-16T14:28:36Z sender=board priority=MESSAGE_PRIORITY_HIGH "
            "content=[swarm] new board message #116"
        )
        wrapped_board_nudge = self._wrap_agy_system_message(
            "[board] the latest message is #10 (you have read up to #9). Read anything you have missed."
        )
        self.assertEqual(mod.unwrap_system_message(wrapped_board_wakeup), "")
        self.assertEqual(mod.unwrap_system_message(wrapped_board_nudge), "")
        self.assertFalse(mod._is_swarm_or_subagent_system_message(wrapped_board_wakeup))
        self.assertFalse(mod._is_swarm_or_subagent_system_message(wrapped_board_nudge))

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )

            # 2. Root coordinator transcript across multiple `[swarm] new board message` wakeups:
            #    - PreInvocation retains coordinator's USER_EXPLICIT prompt (never `"not actually sent..."`!)
            #    - Stop nudges coordinator (never skipping as `"swarm-worker"`)
            #    - `is_plugin_dev_session` stays True when workspace is plugin/repo!
            coord_tpath = sb["root"] / "root-coordinator.jsonl"
            coord_steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T14:00:00Z",
                    "content": "<USER_REQUEST>Audit PgBouncer transaction pooling on port 6432 across the fleet</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "source": "MODEL",
                    "tool_calls": [
                        {"name": "run_command", "args": {"CommandLine": "pytest"}},
                        {"name": "edit_file", "args": {"Path": "/tmp/app.py", "Replacement": "ok"}},
                        {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                    ],
                },
                {
                    "step_index": 2,
                    "type": "SYSTEM_MESSAGE",
                    "source": "SYSTEM",
                    "created_at": "2026-11-16T14:18:11Z",
                    "content": wrapped_board_wakeup,
                },
                {
                    "step_index": 3,
                    "type": "SYSTEM_MESSAGE",
                    "source": "SYSTEM",
                    "created_at": "2026-11-16T14:20:00Z",
                    "content": wrapped_board_nudge,
                },
            ]
            _write_transcript(coord_tpath, coord_steps)

            cur_p, prev_p, skey = mod.extract_prompts_and_step_key(str(coord_tpath))
            self.assertEqual(cur_p, "Audit PgBouncer transaction pooling on port 6432 across the fleet")
            self.assertEqual(prev_p, "")
            self.assertFalse(skey.startswith("swarm_"))

            pre_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "root-coord-1",
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", pre_out)
            pre_msg, _ = _extract_injected_system_message(pre_out)
            self.assertIn("topics/pgbouncer-pooling.md", pre_msg)

            stop_out = self._run_hook(
                "stop",
                {
                    "conversationId": "root-coord-1",
                    "transcriptPath": str(coord_tpath),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                },
                env,
            )
            self.assertEqual(stop_out.get("decision"), "continue")

            dev_allow = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "root-coord-dev",
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(installed_plugin)],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(installed_plugin / "rules" / "NREM.md"),
                            "Replacement": "coordinator dev update",
                        },
                    },
                },
                env,
            )
            self.assertEqual(dev_allow["decision"], "allow")

            # 3. Chained forked workers (`coordinator` -> `@worker-a` -> `@worker-b`) pick LATEST worker assignment!
            chained_fork_tpath = _write_transcript(
                sb["root"] / "chained-fork.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-16T14:00:00Z",
                        "content": "<USER_REQUEST>Explain CSS flexbox margin collapse</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-11-16T14:05:00Z",
                        "content": self._wrap_agy_system_message(
                            "[Message] timestamp=2026-11-16T14:05:00Z sender=coord priority=HIGH "
                            "content=You have just started. Your assignment (recorded on the board as #3 for @worker-a): "
                            "Audit PgBouncer port 6432."
                        ),
                    },
                    {
                        "step_index": 2,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-11-16T14:10:00Z",
                        "content": concatenated_worker_step,
                    },
                ],
            )
            chain_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "chained-worker-b",
                    "transcriptPath": str(chained_fork_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", chain_out)
            chain_msg, _ = _extract_injected_system_message(chain_out)
            self.assertIn("topics/wireguard-pmtu.md", chain_msg)

    def test_phase31_shell_guard_dream_sim_comparisons_python_ast_and_heredoc_clauses(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)

            # 1. Exact live false-positive shapes inside `cwd = cfg.memory_dir` (`nrem dream` cwd) -> MUST ALLOW!
            dream_dup_py = (
                'python3 -c "'
                "import glob; from pathlib import Path; "
                "files = sorted(glob.glob('topics/*.md')); "
                "sim = 0.91; "
                "print([p.replace('topics/', '') for p in files if sim >= 0.85])"
                '"'
            )
            allowed_in_mem_cwd = (
                dream_dup_py,
                'nrem search "score >= 0.5"',
                'nrem search "foo > topics/bar.md"',
                "jq '.[] | select(.sim >= 0.8)'",
                'grep "sim >= 0.85" topics/a.md',
                "[[ $sim > 0.85 && $count > 0 ]] && echo ok",
                "(( count >= 1 && sim > 85 )) && echo ok",
                "expr 5 >= 3",
                'python3 -c "from pathlib import Path; s = \'a\\\\nb\'; print(s.replace(\'\\\\n\', \' | \'))"',
                f"python3 -c \"with open('{mem_dir}/topics/a.md', 'r', encoding='utf-8') as f: print(f.read().replace('a', 'b'))\"",
                f"python3 -c \"from pathlib import Path; d = {{'k': 1}}.copy(); items = ['x']; items.remove('x'); Path('{mem_dir}/topics/a.md').open('r')\"",
            )
            for cmd in allowed_in_mem_cwd:
                with self.subTest(cwd="memory_dir", expect="allow", cmd=cmd):
                    res = self._run_hook(
                        "pre-tool-use",
                        {
                            "workspacePaths": [str(mem_dir)],
                            "cwd": str(mem_dir),
                            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                        },
                        env,
                    )
                    self.assertEqual(res["decision"], "allow", msg=cmd)

            # Multi-clause Python & Perl heredocs + sibling `ssh ... stat` -> MUST ALLOW!
            multi_clause_allowed = (
                (
                    "python3 - <<'PY'\n"
                    "s = 'line1\\nline2'\n"
                    "print(s.replace('\\n', ' | '))\n"
                    "PY\n"
                    "ssh ops@worker.example 'stat ~/.local/share/nrem/memory/topics/scheduled-backups.md'"
                ),
                (
                    "python3 - <<'PY'\n"
                    "from pathlib import Path\n"
                    "Path('/tmp/scratch-audit.txt').write_text('ok')\n"
                    "PY\n"
                    "ssh ops@worker.example 'stat ~/.local/share/nrem/memory/topics/scheduled-backups.md'"
                ),
                (
                    "python3 - <<'PY'\n"
                    "s = 'alpha'\n"
                    "print(s.replace('a', 'A'))\n"
                    "PY ; ssh ops@worker.example 'stat ~/.local/share/nrem/memory/topics/scheduled-backups.md'"
                ),
                (
                    "perl - <<'PL'\n"
                    "open my $fh, '>', '/tmp/scratch-perl.txt';\n"
                    "PL\n"
                    "ssh ops@worker.example 'stat ~/.local/share/nrem/memory/topics/scheduled-backups.md'"
                ),
            )
            for cmd in multi_clause_allowed:
                with self.subTest(expect="allow_heredoc", cmd=cmd[:48]):
                    res = self._run_hook(
                        "pre-tool-use",
                        {
                            "workspacePaths": [str(sb["workspace"])],
                            "cwd": str(sb["workspace"]),
                            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                        },
                        env,
                    )
                    self.assertEqual(res["decision"], "allow", msg=cmd)

            # Verify `tool_call_writes_memory` does NOT false-positive on quoted `>=`
            mod = _load_hook_module()
            cfg_obj = load_config(
                config_path=sb["cfg_path"],
                memory_dir=mem_dir,
                state_dir=sb["state_dir"],
            )
            self.assertFalse(
                mod.tool_call_writes_memory(
                    {"name": "run_command", "args": {"CommandLine": f'grep "sim >= 0.85" {mem_dir}/topics/a.md'}},
                    cfg_obj,
                )
            )

            # 2. Security bypass & AST mutation vectors -> ALL MUST DENY!
            mem_file = f"{mem_dir}/topics/a.md"
            mem_file_b = f"{mem_dir}/topics/b.md"
            denied_vectors = (
                ("echo x > topics/a.md", mem_dir),
                ("bash -c 'echo x > topics/a.md'", mem_dir),
                ("(echo x > topics/a.md)", mem_dir),
                ("((echo x > topics/a.md))", mem_dir),
                ("[[ -f topics/a.md ]] > topics/b.md", mem_dir),
                ("(( 1 > 0 )) && echo x > topics/b.md", mem_dir),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').replace('{mem_file_b}')\"", sb["workspace"]),
                (f"python3 -c \"import os; os.replace('{mem_file}', '{mem_file_b}')\"", sb["workspace"]),
                (f"python3 -c \"import os as _o; _o.replace('{mem_file}', '{mem_file_b}')\"", sb["workspace"]),
                (f"python3 -c \"from os import replace; replace('{mem_file}', '{mem_file_b}')\"", sb["workspace"]),
                (f"python3 -c \"import shutil; shutil.move('{mem_file}', '/tmp/out.md')\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').unlink()\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').rename('{mem_file_b}')\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').chmod(0o600)\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').touch()\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').write_text('x')\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').write_bytes(b'x')\"", sb["workspace"]),
                (f"python3 -c \"open('{mem_file}', 'w').write('x')\"", sb["workspace"]),
                (f"python3 -c \"open('{mem_file}', 'a')\"", sb["workspace"]),
                (f"python3 -c \"open('{mem_file}', 'x')\"", sb["workspace"]),
                (f"python3 -c \"open('{mem_file}', 'r+')\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; Path('{mem_file}').open('w')\"", sb["workspace"]),
                (f"python3 -c \"from pathlib import Path; getattr(Path('{mem_file}'), 'un' + 'link')()\"", sb["workspace"]),
                (f"python3 -c \"eval(\\\"open('{mem_file}', 'w')\\\")\"", sb["workspace"]),
                (f"python3 -c \"exec(\\\"import os; os.unlink('{mem_file}')\\\")\"", sb["workspace"]),
                (f"python3 -c \"__import__('os').unlink('{mem_file}')\"", sb["workspace"]),
                (f"python3 -c \"f = open; f('{mem_file}', 'w')\"", sb["workspace"]),
                (f"python3 -c \"if : syntax_error '{mem_file}'\"", sb["workspace"]),
                (
                    "python3 - <<'PY'\n"
                    "print('safe'.replace('s', 'S'))\n"
                    "PY\n"
                    f"rm -f {mem_file}",
                    sb["workspace"],
                ),
            )
            for cmd, cwd_p in denied_vectors:
                with self.subTest(expect="deny", cmd=cmd):
                    res = self._run_hook(
                        "pre-tool-use",
                        {
                            "workspacePaths": [str(cwd_p)],
                            "cwd": str(cwd_p),
                            "toolCall": {"name": "run_command", "args": {"CommandLine": cmd}},
                        },
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=cmd)

    def test_phase31_pre_tool_use_hooks_log_telemetry_completeness_and_zero_secret_leak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            repo_copy = sb["root"] / "repo-dev"
            shutil.copytree(
                REPO_ROOT,
                repo_copy,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache"),
            )
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={
                    "PYTHONPATH": str(REPO_ROOT / "src"),
                    "NREM_REPO_ROOT": str(repo_copy),
                },
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            outside = sb["root"] / "outside-secret.md"
            outside.write_text("# outside\n", encoding="utf-8")
            (mem_dir / "topics" / "escape.md").symlink_to(outside)

            existing_note = mem_dir / "topics" / "existing.md"
            existing_note.write_text(
                _sample_note("Existing note.", "# Existing\n- Placeholder `api_key = \"PLACEHOLDER\"`.\n"),
                encoding="utf-8",
            )

            dev_tpath = _write_transcript(
                sb["root"] / "human-dev.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Update plugin rules</USER_REQUEST>",
                    }
                ],
            )
            oversized_tpath = sb["root"] / "oversized-dev.jsonl"
            _write_transcript(
                oversized_tpath,
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "content": "<USER_REQUEST>Update plugin</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "content": "z" * (8 * 1024 * 1024 + 65536),
                    },
                ],
            )

            fake_ghp = "ghp_" + ("Z" * 38)
            fake_aws = "AKIA" + ("W" * 16)

            def _call_ptu(cid: str, payload_extra: dict[str, Any]) -> dict[str, Any]:
                base: dict[str, Any] = {
                    "conversationId": cid,
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                }
                base.update(payload_extra)
                return self._run_hook("pre-tool-use", base, env)

            # Denials across every guarded branch:
            self.assertEqual(
                _call_ptu(
                    "d-dotdot",
                    {
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": str(mem_dir / "topics" / ".." / ".." / "escape.md"), "Content": "x"},
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-symlink",
                    {
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": str(mem_dir / "topics" / "escape.md"), "Content": "x"},
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-badpath",
                    {
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": str(mem_dir / ".dream.lock"), "Content": "x"},
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-invedit",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(existing_note),
                                "Target": "NON_EXISTENT_TARGET",
                                "Replacement": "- Updated bullet.",
                            },
                        }
                    },
                )["decision"],
                "deny",
            )
            # Non-matching Target + secret only triggered via existing+Replacement scan (`SecretDetectedError` catch)
            existing_secret_split = mem_dir / "topics" / "split-sec.md"
            existing_secret_split.write_text(
                _sample_note("Split note.", "# Split\npassword =\n"),
                encoding="utf-8",
            )
            self.assertEqual(
                _call_ptu(
                    "d-postedit-sec",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(existing_secret_split),
                                "Target": "MISSING_TARGET",
                                "Replacement": f"tok={fake_ghp}",
                            },
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-merged-sec",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(existing_note),
                                "Target": "PLACEHOLDER",
                                "Replacement": "prod_live_9876543210abcdef_val",
                            },
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-valerr",
                    {
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": str(mem_dir / "topics" / "nofm.md"), "Content": "# No frontmatter\n"},
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-oversized-plugin",
                    {
                        "transcriptPath": str(oversized_tpath),
                        "workspacePaths": [str(installed_plugin)],
                        "toolCall": {
                            "name": "write_file",
                            "args": {"Path": str(installed_plugin / "rules" / "NREM.md"), "Content": "x"},
                        },
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-plugin-rule-sec",
                    {
                        "transcriptPath": str(dev_tpath),
                        "workspacePaths": [str(installed_plugin)],
                        "toolCall": {
                            "name": "write_file",
                            "args": {
                                "Path": str(installed_plugin / "rules" / "NREM.md"),
                                "Content": f"AWS={fake_aws}\n",
                            },
                        },
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-repo-prompt-sec",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(repo_copy / "prompts" / "DREAM_PROMPT.md"),
                                "Replacement": f"GH={fake_ghp}\n",
                            },
                        }
                    },
                )["decision"],
                "deny",
            )
            self.assertEqual(
                _call_ptu(
                    "d-cmd-sec",
                    {
                        "toolCall": {
                            "name": "run_command",
                            "args": {"CommandLine": f"nrem write topics/s.md --content 'AWS={fake_aws}'"},
                        }
                    },
                )["decision"],
                "deny",
            )

            # Guarded allows across memory_dir, plugin_dir, repo-rules, and nrem write/delete CLI:
            self.assertEqual(
                _call_ptu(
                    "a-mem-write",
                    {
                        "toolCall": {
                            "name": "write_file",
                            "args": {
                                "Path": str(mem_dir / "topics" / "ok.md"),
                                "Content": _sample_note("Ok note.", "# Ok\n- Clean.\n"),
                            },
                        }
                    },
                )["decision"],
                "allow",
            )
            self.assertEqual(
                _call_ptu(
                    "a-mem-edit",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {
                                "Path": str(existing_note),
                                "Target": '"PLACEHOLDER"',
                                "Replacement": '"$SERVICE_API_KEY"',
                            },
                        }
                    },
                )["decision"],
                "allow",
            )
            self.assertEqual(
                _call_ptu(
                    "a-plugin-dev",
                    {
                        "transcriptPath": str(dev_tpath),
                        "workspacePaths": [str(installed_plugin)],
                        "toolCall": {
                            "name": "edit_file",
                            "args": {"Path": str(installed_plugin / "rules" / "NREM.md"), "Replacement": "safe"},
                        },
                    },
                )["decision"],
                "allow",
            )
            self.assertEqual(
                _call_ptu(
                    "a-repo-prompt",
                    {
                        "toolCall": {
                            "name": "edit_file",
                            "args": {"Path": str(repo_copy / "prompts" / "DREAM_PROMPT.md"), "Replacement": "safe"},
                        }
                    },
                )["decision"],
                "allow",
            )
            self.assertEqual(
                _call_ptu(
                    "a-cli-write",
                    {
                        "toolCall": {
                            "name": "run_command",
                            "args": {
                                "CommandLine": "cat <<'EOF' | nrem write topics/cli-ok.md\n---\ndescription: Ok.\n---\n# Ok\nEOF"
                            },
                        }
                    },
                )["decision"],
                "allow",
            )
            self.assertEqual(
                _call_ptu(
                    "a-cli-del",
                    {
                        "toolCall": {
                            "name": "run_command",
                            "args": {"CommandLine": "nrem delete topics/cli-ok.md"},
                        }
                    },
                )["decision"],
                "allow",
            )

            raw_log = (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8")
            self.assertNotIn(fake_ghp, raw_log)
            self.assertNotIn(fake_aws, raw_log)
            self.assertNotIn("prod_live_9876543210abcdef_val", raw_log)

            by_cid = {
                entry["conversation_id"]: entry
                for entry in (json.loads(ln) for ln in raw_log.splitlines() if ln.strip())
            }
            expected_denies = {
                "d-dotdot": "path-traversal-dotdot",
                "d-symlink": "symlink-escape",
                "d-badpath": "invalid-memory-path",
                "d-invedit": "invalid-memory-edit",
                "d-valerr": "validation:ValidationError",
                "d-oversized-plugin": "protected-plugin-file",
            }
            for cid, exp_reason in expected_denies.items():
                self.assertIn(cid, by_cid, msg=cid)
                self.assertEqual(by_cid[cid]["decision"], "deny", msg=cid)
                self.assertEqual(by_cid[cid]["reason"], exp_reason, msg=cid)

            for sec_cid in ("d-postedit-sec", "d-merged-sec", "d-plugin-rule-sec", "d-repo-prompt-sec", "d-cmd-sec"):
                self.assertIn(sec_cid, by_cid, msg=sec_cid)
                self.assertEqual(by_cid[sec_cid]["decision"], "deny", msg=sec_cid)
                self.assertTrue(str(by_cid[sec_cid]["reason"]).startswith("secret:"), msg=by_cid[sec_cid])

            for allow_cid, exp_dom in (
                ("a-mem-write", "memory"),
                ("a-mem-edit", "memory"),
                ("a-plugin-dev", "plugin"),
                ("a-repo-prompt", "repo-rules"),
                ("a-cli-write", "memory"),
                ("a-cli-del", "memory"),
            ):
                self.assertIn(allow_cid, by_cid, msg=allow_cid)
                self.assertEqual(by_cid[allow_cid]["decision"], "allow", msg=allow_cid)
                self.assertEqual(by_cid[allow_cid]["domain"], exp_dom, msg=allow_cid)

            for cid, entry in by_cid.items():
                self.assertIn("latency_ms", entry, msg=cid)
                self.assertIsInstance(entry["latency_ms"], (int, float), msg=cid)
                self.assertNotIsInstance(entry["latency_ms"], bool, msg=cid)
                self.assertGreaterEqual(entry["latency_ms"], 0.0, msg=cid)

    def test_phase31_followup_max_words_18_and_generic_meta_word_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            cfg = load_config(
                config_path=sb["cfg_path"],
                memory_dir=sb["memory_dir"],
                state_dir=sb["state_dir"],
            )
            self.assertEqual(cfg.followup_max_words, 18)

            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = sb["root"] / "followup-p31.jsonl"
            payload = {
                "conversationId": "conv-followup-p31",
                "transcriptPath": str(tpath),
                "workspacePaths": [str(sb["workspace"])],
            }

            # Turn 1: Specific technical query -> recalls PgBouncer
            steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:00:00Z",
                    "content": "<USER_REQUEST>Check PgBouncer transaction pooling and port 6432 prepared statements</USER_REQUEST>",
                }
            ]
            _write_transcript(tpath, steps)
            out1 = self._run_hook("pre-invocation", payload, env)
            msg1, _ = _extract_injected_system_message(out1)
            self.assertIn("topics/pgbouncer-pooling.md", msg1)

            # Turn 2 (7 words): Generic "plan" follow-up must NOT hijack to `cluster-rollout.md`;
            # retains PgBouncer and deduplicates across turns (`{}` + `deduped: true` in hooks.log)!
            steps.append(
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:01:00Z",
                    "content": "<USER_REQUEST>Looks good, go with that plan now</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out2 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out2, {})
            logs2 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs2[-1].get("deduped"))
            slugs2 = [m["slug"] for m in logs2[-1]["matches"]]
            self.assertIn("topics/pgbouncer-pooling.md", slugs2)
            self.assertNotIn("topics/cluster-rollout.md", slugs2)

            # Turn 3 (15 words — above old 12-word limit, within new 18-word limit, chained after generic Turn 2):
            # "record" + "detailed" + "summary" + "status" + "report" must retain PgBouncer via 6-turn lookback
            # without hijacking to `cluster-rollout.md` (deduped to `{}` since block is unchanged)!
            steps.append(
                {
                    "step_index": 2,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:02:00Z",
                    "content": (
                        "<USER_REQUEST>Record how it went in a fully detailed summary status report "
                        "with all details now</USER_REQUEST>"
                    ),
                }
            )
            _write_transcript(tpath, steps)
            out3 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out3, {})
            logs3 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs3[-1].get("deduped"))
            slugs3 = [m["slug"] for m in logs3[-1]["matches"]]
            self.assertIn("topics/pgbouncer-pooling.md", slugs3)
            self.assertNotIn("topics/cluster-rollout.md", slugs3)

            # Turn 4 (short genuine topic pivot <= 18 words): switches immediately to WireGuard!
            steps.append(
                {
                    "step_index": 3,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:03:00Z",
                    "content": "<USER_REQUEST>Now check the WireGuard MTU 1412 plan over PPPoE</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out4 = self._run_hook("pre-invocation", payload, env)
            msg4, _ = _extract_injected_system_message(out4)
            self.assertIn("topics/wireguard-pmtu.md", msg4)

            # Turn 5 (long >18w off-topic prompt -> `{}`) followed by Turn 6 (generic "plan" reply -> stays `{}`!)
            steps.append(
                {
                    "step_index": 4,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:04:00Z",
                    "content": (
                        "<USER_REQUEST>Explain CSS grid template areas and flexbox margin collapse "
                        "alignment quirks across modern desktop and mobile Safari browsers in detail</USER_REQUEST>"
                    ),
                }
            )
            _write_transcript(tpath, steps)
            self.assertEqual(self._run_hook("pre-invocation", payload, env), {})

            steps.append(
                {
                    "step_index": 5,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-16T10:05:00Z",
                    "content": "<USER_REQUEST>Looks good, go with that plan</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            self.assertEqual(self._run_hook("pre-invocation", payload, env), {})


class TestPhase32HookImprovements(_PluginSandboxMixin, unittest.TestCase):
    def _substantive_turn_steps(
        self,
        first_prompt: str,
        *,
        followup_prompt: str | None = None,
    ) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "source": "USER_EXPLICIT",
                "created_at": "2026-11-21T07:00:00Z",
                "content": f"<USER_REQUEST>{first_prompt}</USER_REQUEST>",
            },
        ]
        if followup_prompt is not None:
            steps.append(
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T07:01:00Z",
                    "content": f"<USER_REQUEST>{followup_prompt}</USER_REQUEST>",
                }
            )
        steps.append(
            {
                "step_index": len(steps),
                "type": "PLANNER_RESPONSE",
                "source": "MODEL",
                "tool_calls": [
                    {"name": "run_command", "args": {"CommandLine": "pytest"}},
                    {"name": "edit_file", "args": {"Path": "/tmp/app/pool.py", "Replacement": "ok"}},
                    {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                ],
            }
        )
        return steps

    def test_phase32_plan_mode_safe_stop_nudge_and_opt_out_markers_and_exclude_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 1. Stop nudge wording must be Plan-Mode-safe and explicitly prevent duplicate final replies
            normal_tpath = _write_transcript(
                sb["root"] / "normal-stop.jsonl",
                self._substantive_turn_steps("Investigate and fix PgBouncer connection leak"),
            )
            nudge_out = self._run_hook(
                "stop",
                {
                    "conversationId": "p32-stop-nudge",
                    "transcriptPath": str(normal_tpath),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                },
                env,
            )
            self.assertEqual(nudge_out.get("decision"), "continue")
            reason = nudge_out["reason"]
            self.assertIn(str(sb["memory_dir"]), reason)
            self.assertIn("nrem write", reason)
            self.assertIn("nrem delete", reason)
            self.assertIn("Plan Mode", reason)
            self.assertIn("exit_plan_mode", reason)
            self.assertIn("do NOT repeat", reason)
            self.assertIn("re-summarize", reason)
            self.assertIn("re-emit", reason)

            # 2. Opt-out markers & markdown prohibition skip in BOTH current turn and first user message
            opt_out_cases = [
                ("cur-html", "Run check <!-- nrem:no-stop -->", None),
                ("first-html", "Run check <!-- nrem:no-stop -->", "Continue with step 2"),
                ("cur-bracket", "[nrem:no-stop] Summarize metrics", None),
                ("first-bracket", "[nrem:no-stop] Summarize metrics", "Continue"),
                ("cur-nomd", "Generate briefing. Do NOT write or create any markdown files on disk.", None),
                (
                    "first-nomd-ws",
                    "Daily digest.\nDo NOT write or create\nany markdown files on disk.",
                    "Proceed",
                ),
            ]
            for cid, p0, p1 in opt_out_cases:
                with self.subTest(opt_out=cid):
                    tp = _write_transcript(
                        sb["root"] / f"optout-{cid}.jsonl",
                        self._substantive_turn_steps(p0, followup_prompt=p1),
                    )
                    res = self._run_hook(
                        "stop",
                        {
                            "conversationId": f"stop-{cid}",
                            "transcriptPath": str(tp),
                            "terminationReason": "NO_TOOL_CALL",
                            "fullyIdle": True,
                        },
                        env,
                    )
                    self.assertEqual(res, {})

            log_entries = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            for cid, _, _ in opt_out_cases:
                matched = [e for e in log_entries if e.get("conversation_id") == f"stop-{cid}"]
                self.assertEqual(len(matched), 1)
                self.assertEqual(matched[0]["decision"], "skip")
                self.assertEqual(matched[0]["reason"], "prompt-opt-out")

            # 3. `stop_exclude_patterns` in config.json + invalid regex resilience
            sb["cfg_path"].write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(sb["state_dir"]),
                        "stop_exclude_patterns": ["[unclosed-regex", r"^Morning Briefing:"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            mb_cur_tpath = _write_transcript(
                sb["root"] / "mb-cur.jsonl",
                self._substantive_turn_steps("Morning Briefing: summarize overnight feeds"),
            )
            mb_first_tpath = _write_transcript(
                sb["root"] / "mb-first.jsonl",
                self._substantive_turn_steps("morning briefing: daily check", followup_prompt="Finish digest"),
            )
            for cid, tp in (("mb-cur", mb_cur_tpath), ("mb-first", mb_first_tpath)):
                self.assertEqual(
                    self._run_hook(
                        "stop",
                        {
                            "conversationId": cid,
                            "transcriptPath": str(tp),
                            "terminationReason": "NO_TOOL_CALL",
                            "fullyIdle": True,
                        },
                        env,
                    ),
                    {},
                )
            # Non-matching prompt STILL nudges even with invalid regex in `stop_exclude_patterns`
            nonmatch_res = self._run_hook(
                "stop",
                {
                    "conversationId": "p32-stop-nonmatch",
                    "transcriptPath": str(normal_tpath),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                },
                env,
            )
            self.assertEqual(nonmatch_res.get("decision"), "continue")

            # Only invalid regex in `stop_exclude_patterns` never crashes
            sb["cfg_path"].write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(sb["state_dir"]),
                        "stop_exclude_patterns": ["[broken("],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            only_bad_res = self._run_hook(
                "stop",
                {
                    "conversationId": "p32-stop-only-invalid-re",
                    "transcriptPath": str(normal_tpath),
                    "terminationReason": "NO_TOOL_CALL",
                    "fullyIdle": True,
                },
                env,
            )
            self.assertEqual(only_bad_res.get("decision"), "continue")

            # 4. `NREM_STOP_EXCLUDE_PATTERNS` env var (JSON array, single regex, invalid regex)
            env_json_pat = dict(env, NREM_STOP_EXCLUDE_PATTERNS=json.dumps(["[bad(", "Read-Only Digest"]))
            ro_tpath = _write_transcript(
                sb["root"] / "ro-digest.jsonl",
                self._substantive_turn_steps("Run Read-Only Digest for today"),
            )
            self.assertEqual(
                self._run_hook(
                    "stop",
                    {"conversationId": "env-json-pat", "transcriptPath": str(ro_tpath)},
                    env_json_pat,
                ),
                {},
            )
            env_single_pat = dict(env, NREM_STOP_EXCLUDE_PATTERNS=r"Read-Only\s+Digest")
            self.assertEqual(
                self._run_hook(
                    "stop",
                    {"conversationId": "env-single-pat", "transcriptPath": str(ro_tpath)},
                    env_single_pat,
                ),
                {},
            )
            env_invalid_pat = dict(env, NREM_STOP_EXCLUDE_PATTERNS="[unclosed(")
            self.assertEqual(
                self._run_hook(
                    "stop",
                    {"conversationId": "env-invalid-pat", "transcriptPath": str(normal_tpath)},
                    env_invalid_pat,
                ).get("decision"),
                "continue",
            )

    def test_phase32_lexical_fallback_config_slots_compatibility(self) -> None:
        from dataclasses import dataclass, field
        import io as _io

        mod = _load_hook_module()
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 1. Pre/current-merge NremConfig
            with mock.patch.dict(os.environ, env, clear=False):
                inst = mod._lexical_fallback_config()
            self.assertEqual(inst.state_dir, sb["state_dir"])
            self.assertEqual(inst.memory_dir, sb["memory_dir"])

            # 2. Post-core-dream NremConfig (`slots=True` with `dream_model` & `stop_exclude_patterns`)
            @dataclass(slots=True)
            class _PostMergeNremConfig:
                config_path: Path = field(default_factory=lambda: sb["cfg_path"])
                state_dir: Path = field(default_factory=lambda: sb["state_dir"])
                memory_dir: Path = field(default_factory=lambda: sb["memory_dir"])
                ambient_min_sim: float = 0.03
                ambient_rel_sim: float = 0.4
                ambient_top_k: int = 6
                followup_max_words: int = 18
                max_lines: int = 150
                dream_runner: str = "antigravity"
                dream_custom_cmd: str = ""
                dream_lock_ttl_seconds: int = 3600
                dream_model: str = ""
                stop_exclude_patterns: tuple[str, ...] = ()

                @property
                def db_path(self) -> Path:
                    return self.state_dir / "index.sqlite"

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "NremConfig", _PostMergeNremConfig),
            ):
                post_inst = mod._lexical_fallback_config()
            self.assertEqual(post_inst.dream_model, "")
            self.assertEqual(post_inst.stop_exclude_patterns, ())

            # 3. Offline `handle_stop()` triggers `_lexical_fallback_config()` and skips cleanly
            tpath = _write_transcript(
                sb["root"] / "offline-stop.jsonl",
                self._substantive_turn_steps("Check PgBouncer"),
            )
            orig_resolve = Path.resolve

            def _offline_resolve(self_path: Path, *a: Any, **kw: Any) -> Path:
                if "memory" in self_path.parts:
                    raise OSError("Transport endpoint is not connected")
                return orig_resolve(self_path, *a, **kw)

            out_buf = _io.StringIO()
            payload = {"conversationId": "p32-offline-stop", "transcriptPath": str(tpath)}
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "NremConfig", _PostMergeNremConfig),
                mock.patch.object(Path, "resolve", _offline_resolve),
                mock.patch.object(sys, "stdin", _io.StringIO(json.dumps(payload))),
                mock.patch.object(sys, "stdout", out_buf),
            ):
                rc = mod.handle_stop()
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(out_buf.getvalue()), {})

    def test_phase32_quote_placeholder_stripping_and_6_turn_lookback_and_weak_hit_carryover(self) -> None:
        from nrem.index import hybrid_search, open_db, sync_index

        mod = _load_hook_module()

        # 1. `@[Quote]` stripping in `unwrap_user_request()`
        self.assertEqual(
            mod.unwrap_user_request(
                "<USER_REQUEST>@[Quote] Go ahead</USER_REQUEST><ADDITIONAL_METADATA>Text Block</ADDITIONAL_METADATA>"
            ),
            "Go ahead",
        )
        self.assertEqual(mod.unwrap_user_request("@[Quote]\nApply this fix"), "Apply this fix")
        self.assertEqual(mod.unwrap_user_request("Check @[Quote] this @[Quote] please"), "Check this please")
        self.assertEqual(mod.unwrap_user_request("Line 1 @[Quote]\nLine 2"), "Line 1\nLine 2")
        self.assertEqual(mod.unwrap_user_request("@[Quote]"), "")

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            cfg = load_config(
                config_path=sb["cfg_path"],
                memory_dir=sb["memory_dir"],
                state_dir=sb["state_dir"],
            )
            store.atomic_write_memory(
                cfg,
                "topics/pgbouncer-pooling.md",
                _sample_note(
                    "PgBouncer transaction pooling settings, port 6432 prepared statement limits, and port 5432 migration bypass.",
                    "# PgBouncer Transaction Pooling\n"
                    "- Configure `pool_mode = transaction` on port 6432 with `max_prepared_statements = 200`.\n"
                    "- Run schema migrations directly against PostgreSQL port 5432.\n",
                ),
            )
            # Note containing `"quotes"` once among many distinct tokens so a short quote-only hit scores `< 0.08`
            store.atomic_write_memory(
                cfg,
                "projects/family-ev-replacement.md",
                _sample_note(
                    "Compact electric hatchback battery warranty, charging curve, and lease residual comparison.",
                    "# Electric Vehicle Replacement\n"
                    "- Compare WLTP winter highway autonomy, heat pump efficiency, and fast-charge preconditioning.\n"
                    "- Collect dealership quotes alongside insurer multi-car discount tiers and home wallbox load balancing.\n"
                    "- Verify trunk volume, ISOFIX rear seat clearance, regenerative braking modes, and towbar bike carrier payload limits.\n",
                ),
            )

            # Confirm direct search on `"Verify quarterly archive schedules and quotes"` yields `0.03 <= sim < 0.08`
            # and `< 5` specific tokens so `curr_looks_followup == True`
            self.assertTrue(mod._analyze_followup_tokens("Verify quarterly archive schedules and quotes")[1])
            conn = open_db(cfg)
            try:
                sync_index(conn, cfg)
                weak_probe = hybrid_search(
                    conn,
                    cfg,
                    "Verify quarterly archive schedules and quotes",
                    top_k=5,
                    sync=False,
                )
                self.assertTrue(weak_probe)
                self.assertEqual(weak_probe[0]["rel_path"], "projects/family-ev-replacement.md")
                self.assertGreaterEqual(weak_probe[0]["raw_sim"], 0.03)
                self.assertLess(weak_probe[0]["raw_sim"], 0.08)
            finally:
                conn.close()

            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = sb["root"] / "quote-lookback.jsonl"
            payload = {
                "conversationId": "conv-p32-quote-lookback",
                "transcriptPath": str(tpath),
                "workspacePaths": [str(sb["workspace"])],
            }

            # 2. Direct unit & end-to-end 6-turn lookback + `@[Quote]` resilience
            steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T08:00:00Z",
                    "content": "<USER_REQUEST>Check PgBouncer transaction pooling and port 6432 prepared statements</USER_REQUEST>",
                }
            ]
            _write_transcript(tpath, steps)
            out0 = self._run_hook("pre-invocation", payload, env)
            msg0, _ = _extract_injected_system_message(out0)
            self.assertIn("topics/pgbouncer-pooling.md", msg0)

            # Add 4 generic intermediates (including `@[Quote] Go ahead`) + 1 generic current = 6 USER_INPUTs total
            for idx, msg in enumerate(
                ("@[Quote] Go ahead", "Oui, vas-y", "Apply that", "Confirm"),
                start=1,
            ):
                steps.append(
                    {
                        "step_index": idx,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": f"2026-11-21T08:0{idx}:00Z",
                        "content": f"<USER_REQUEST>{msg}</USER_REQUEST>",
                    }
                )
            _write_transcript(tpath, steps)
            out1 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out1, {})
            logs1 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs1[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in logs1[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

            steps.append(
                {
                    "step_index": 5,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T08:05:00Z",
                    "content": "<USER_REQUEST>Yes please</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            cur_6, prev_6, _ = mod.extract_prompts_and_step_key(str(tpath))
            self.assertEqual(cur_6, "Yes please")
            self.assertEqual(
                prev_6,
                "Check PgBouncer transaction pooling and port 6432 prepared statements",
            )
            out5 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out5, {})
            logs5 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs5[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in logs5[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

            # 3. Beyond 6 USER_INPUTs: Step 6 gets a weak `< 0.08` match on `family-ev-replacement.md`,
            #    yet preserves `pgbouncer-pooling.md` (`carried_over: True`, `deduped: True`, actual `matches`)!
            steps.append(
                {
                    "step_index": 6,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T08:06:00Z",
                    "content": "<USER_REQUEST>Verify quarterly archive schedules and quotes</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out6 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out6, {})
            logs6 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs6[-1].get("carried_over"))
            self.assertTrue(logs6[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in logs6[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

            # 4. Next turn (`curr_all_generic = True`, `"Go ahead"`) whose `previous` is Step 6 (ONLY `< 0.08` hits):
            #    MUST preserve `pgbouncer-pooling.md` (`carried_over: True`, `deduped: True`) instead of clobbering!
            steps.append(
                {
                    "step_index": 7,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T08:07:00Z",
                    "content": "<USER_REQUEST>Go ahead</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out7 = self._run_hook("pre-invocation", payload, env)
            self.assertEqual(out7, {})
            logs7 = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertTrue(logs7[-1].get("carried_over"))
            self.assertTrue(logs7[-1].get("deduped"))
            self.assertEqual([m["slug"] for m in logs7[-1]["matches"]], ["topics/pgbouncer-pooling.md"])

    def test_phase32_bilingual_fr_en_followup_cues_stopwords_and_index_delegation(self) -> None:
        mod = _load_hook_module()

        # 1. French stopword parity: includes "ca" & "et", strictly excludes "comment" & the 12 protected words
        self.assertIn("ca", mod._FALLBACK_FRENCH_STOPWORDS)
        self.assertIn("et", mod._FALLBACK_FRENCH_STOPWORDS)
        self.assertIn("ca", mod._EFFECTIVE_STOPWORDS)
        self.assertIn("et", mod._EFFECTIVE_STOPWORDS)
        self.assertIn("plait", mod._FALLBACK_FOLLOWUP_GENERIC_WORDS)
        protected_tokens = ("car", "ses", "mon", "ont", "eu", "sa", "si", "os", "ip", "ai", "fin", "son")
        for tok in (*protected_tokens, "comment"):
            self.assertNotIn(tok, mod._FALLBACK_FRENCH_STOPWORDS, msg=tok)
            self.assertNotIn(tok, mod._EFFECTIVE_STOPWORDS, msg=tok)

        # 2. Bilingual EN + FR follow-up classification (isolating fallback path even post-merge)
        fallback_stopwords = mod.STOPWORDS | mod._FALLBACK_FRENCH_STOPWORDS
        with (
            mock.patch.object(mod, "_INDEX_ANALYZE_FOLLOWUP", None),
            mock.patch.object(mod.nrem_index, "analyze_followup_tokens", None, create=True),
            mock.patch.object(mod, "_EFFECTIVE_STOPWORDS", fallback_stopwords),
            mock.patch.object(mod, "FOLLOWUP_GENERIC_WORDS", mod._FALLBACK_FOLLOWUP_GENERIC_WORDS),
            mock.patch.object(mod, "_ANAPHORIC_FOLLOWUP_CUES", mod._FALLBACK_ANAPHORIC_FOLLOWUP_CUES),
        ):
            for generic_prompt in (
                "Oui, vas-y",
                "S'il vous plaît, vas-y",
                "Super, fais ça",
                "Applique cela",
                "Redémarré, c'est bon maintenant ?",
                "Restarted, are we good now ?",
                "Apply",
                "Go ahead",
                "Idem, pareil, merci",
            ):
                with self.subTest(generic_prompt=generic_prompt):
                    all_gen, looks_fu, spec = mod._analyze_followup_tokens(generic_prompt)
                    self.assertTrue(all_gen, msg=f"{generic_prompt} -> spec={spec!r}")
                    self.assertTrue(looks_fu)
                    self.assertEqual(spec, "")

            all_gen_m, looks_fu_m, spec_m = mod._analyze_followup_tokens("Envoie ça dans mes brouillons")
            self.assertFalse(all_gen_m)
            self.assertTrue(looks_fu_m)
            self.assertEqual(spec_m, "brouillons")

            all_gen_p, _, spec_p = mod._analyze_followup_tokens("mon os ip ai car fin son comment")
            self.assertFalse(all_gen_p)
            self.assertEqual(spec_p, "mon os ip ai car fin son comment")

        # 3. Delegation to `nrem.index.analyze_followup_tokens` when present (post-merge path)
        sentinel = (False, True, "delegated_tok")
        with mock.patch.object(mod.nrem_index, "analyze_followup_tokens", return_value=sentinel, create=True) as mock_fn:
            self.assertEqual(mod._analyze_followup_tokens("quelque chose"), sentinel)
            mock_fn.assert_called_once_with("quelque chose")

        # 4. End-to-end PreInvocation French bilingual session (no `"ça" -> CA` or `"et" -> ET` hijack)
        valid_fixtures = REPO_ROOT / "tests" / "fixtures" / "corpus" / "valid"
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            cfg = load_config(
                config_path=sb["cfg_path"],
                memory_dir=sb["memory_dir"],
                state_dir=sb["state_dir"],
            )
            for rel_path in (
                "topics/k8s-client-cert-expiry.md",
                "topics/ids-signature-categories.md",
                "projects/demenagement-bureau.md",
            ):
                store.atomic_write_memory(
                    cfg,
                    rel_path,
                    (valid_fixtures / rel_path).read_text(encoding="utf-8"),
                )

            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = sb["root"] / "fr-session.jsonl"
            payload = {
                "conversationId": "conv-fr-p32",
                "transcriptPath": str(tpath),
                "workspacePaths": [str(sb["workspace"])],
            }

            # Cold-start French trivial/generic prompt stays `{}`
            cold_tpath = _write_transcript(
                sb["root"] / "fr-cold.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-11-21T09:00:00Z",
                        "content": "<USER_REQUEST>Oui, vas-y</USER_REQUEST>",
                    }
                ],
            )
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {"conversationId": "conv-fr-cold", "transcriptPath": str(cold_tpath)},
                    env,
                ),
                {},
            )

            # Turn 1: French substantive query recalls `projects/demenagement-bureau.md`
            steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-11-21T09:05:00Z",
                    "content": "<USER_REQUEST>Quel est le budget pour les travaux et les devis de toiture du bureau ?</USER_REQUEST>",
                }
            ]
            _write_transcript(tpath, steps)
            fr1 = self._run_hook("pre-invocation", payload, env)
            msg1, _ = _extract_injected_system_message(fr1)
            self.assertIn("projects/demenagement-bureau.md", msg1)
            self.assertNotIn("topics/ids-signature-categories.md", msg1)

            # Turn 2: French follow-up with `"ça"` & `"et"` must NOT match CA or ET; retains demenagement-bureau
            for idx, fr_fu in enumerate(
                (
                    "Super, fais ça et applique cela",
                    "Oui, vas-y",
                    "Redémarré, c'est bon maintenant ?",
                ),
                start=1,
            ):
                steps.append(
                    {
                        "step_index": idx,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": f"2026-11-21T09:0{idx + 5}:00Z",
                        "content": f"<USER_REQUEST>{fr_fu}</USER_REQUEST>",
                    }
                )
                _write_transcript(tpath, steps)
                fr_out = self._run_hook("pre-invocation", payload, env)
                self.assertEqual(fr_out, {}, msg=fr_fu)
                fr_logs = [
                    json.loads(ln)
                    for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                    if ln.strip()
                ]
                self.assertTrue(fr_logs[-1].get("deduped"), msg=fr_fu)
                fr_slugs = [m["slug"] for m in fr_logs[-1]["matches"]]
                self.assertIn("projects/demenagement-bureau.md", fr_slugs, msg=fr_fu)
                self.assertNotIn("topics/k8s-client-cert-expiry.md", fr_slugs, msg=fr_fu)
                self.assertNotIn("topics/ids-signature-categories.md", fr_slugs, msg=fr_fu)


class TestPhase34Agy1523AndSoakFixes(_PluginSandboxMixin, unittest.TestCase):
    def _seed_corpus(self, sb: dict[str, Path]) -> None:
        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling settings, port 6432 prepared statement limits, and port 5432 migration bypass.",
                "# PgBouncer Transaction Pooling\n"
                "- Configure `pool_mode = transaction` on port 6432 with `max_prepared_statements = 200`.\n"
                "- Run schema migrations directly against PostgreSQL port 5432.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/wireguard-pmtu.md",
            _sample_note(
                "WireGuard MTU 1412 clamping and TCP MSS rules for PPPoE WAN tunnels.",
                "# WireGuard PMTU\n"
                "- Clamp WireGuard interface MTU to 1412 bytes over PPPoE links to prevent packet fragmentation.\n",
            ),
        )

    def test_phase34_pre_invocation_no_replay_cross_turn_dedup_compaction_and_carryover_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = sb["root"] / "phase34-preinv.jsonl"
            conv_id = "00000000-0000-4000-8000-000000003401"

            def _read_logs() -> list[dict[str, Any]]:
                log_path = sb["state_dir"] / "hooks.log"
                if not log_path.is_file():
                    return []
                return [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

            def _read_cache() -> dict[str, Any]:
                return json.loads((sb["state_dir"] / "pre_invocation_cache.json").read_text(encoding="utf-8"))

            # 1. Turn 1 injects once and records hash, matches, and step count in pre_invocation_cache.json
            steps: list[dict[str, Any]] = [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-12-03T10:00:00Z",
                    "content": "<USER_REQUEST>Audit PgBouncer transaction pooling on port 6432</USER_REQUEST>",
                }
            ]
            _write_transcript(tpath, steps)
            out1 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 1,
                },
                env,
            )
            self.assertIn("injectSteps", out1)
            out1_msg, _ = _extract_injected_system_message(out1)
            self.assertIn("topics/pgbouncer-pooling.md", out1_msg)
            cache1 = _read_cache()[conv_id]
            self.assertTrue(cache1["last_injected_hash"])
            self.assertEqual(cache1["last_injected_num_steps"], 1)
            self.assertEqual([m["slug"] for m in cache1["last_injected_matches"]], ["topics/pgbouncer-pooling.md"])
            self.assertIn("score", cache1["last_injected_matches"][0])
            self.assertIn("sim", cache1["last_injected_matches"][0])

            # 2. Mid-turn steps (no compaction) emit `{}` without stacking duplicate blocks
            for s_idx, init_n in ((1, 3), (2, 5), (3, 7)):
                steps.append(
                    {
                        "step_index": s_idx,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [{"name": "read_file", "args": {"Path": "/etc/pgbouncer.ini"}}],
                    }
                )
                _write_transcript(tpath, steps)
                mid_out = self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": conv_id,
                        "transcriptPath": str(tpath),
                        "workspacePaths": [str(sb["workspace"])],
                        "initialNumSteps": init_n,
                    },
                    env,
                )
                self.assertEqual(mid_out, {})

            # 3. Failed/canceled CHECKPOINT must NOT falsely trigger re-injection
            steps.append(
                {
                    "step_index": 4,
                    "type": "CHECKPOINT",
                    "source": "SYSTEM",
                    "status": "ERROR",
                    "created_at": "2026-12-03T10:00:30Z",
                    "content": "Compaction failed",
                }
            )
            _write_transcript(tpath, steps)
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": conv_id,
                        "transcriptPath": str(tpath),
                        "workspacePaths": [str(sb["workspace"])],
                        "initialNumSteps": 8,
                    },
                    env,
                ),
                {},
            )

            # 4. Successful mid-turn CHECKPOINT triggers single re-injection, then returns `{}` on next step
            steps.append(
                {
                    "step_index": 5,
                    "type": "CHECKPOINT",
                    "source": "SYSTEM",
                    "status": "DONE",
                    "created_at": "2026-12-03T10:01:00Z",
                    "content": "Compacted summary #1",
                }
            )
            _write_transcript(tpath, steps)
            reinj_ckpt = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 9,
                },
                env,
            )
            self.assertEqual(reinj_ckpt, out1)
            last_log = _read_logs()[-1]
            self.assertTrue(last_log.get("compacted"))
            self.assertTrue(last_log.get("reinjected"))
            self.assertEqual([m["slug"] for m in last_log["matches"]], ["topics/pgbouncer-pooling.md"])

            # Subsequent step after same CHECKPOINT returns `{}` (no re-injection loop)
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": conv_id,
                        "transcriptPath": str(tpath),
                        "workspacePaths": [str(sb["workspace"])],
                        "initialNumSteps": 10,
                    },
                    env,
                ),
                {},
            )

            # 5. Mid-turn `initialNumSteps` shrink below `last_injected_num_steps` (9 -> 2) triggers re-injection
            reinj_shrink = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 2,
                },
                env,
            )
            self.assertEqual(reinj_shrink, out1)
            self.assertEqual(_read_cache()[conv_id]["last_injected_num_steps"], 2)
            # Step 4 (> 2) returns `{}`
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": conv_id,
                        "transcriptPath": str(tpath),
                        "workspacePaths": [str(sb["workspace"])],
                        "initialNumSteps": 4,
                    },
                    env,
                ),
                {},
            )

            # 6. New turn with identical recall block deduplicates across turns (`deduped: true`, emits `{}`)
            steps.append(
                {
                    "step_index": 6,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-12-03T10:02:00Z",
                    "content": "<USER_REQUEST>apply that</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            dedup_turn = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 12,
                },
                env,
            )
            self.assertEqual(dedup_turn, {})
            log_dedup = _read_logs()[-1]
            self.assertTrue(log_dedup.get("deduped"))
            self.assertEqual([m["slug"] for m in log_dedup["matches"]], ["topics/pgbouncer-pooling.md"])

            # Mid-turn shrink below `last_seen_num_steps` (12 -> 5, even though 5 > last_injected_num_steps=2) re-injects!
            reinj_seen_shrink = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 5,
                },
                env,
            )
            self.assertEqual(reinj_seen_shrink, out1)

            # 7. Beyond 6-turn lookback (`carried_over=True`): deduplicates to `{}` AND logs actual `matches`
            for idx, msg in enumerate(("ok", "sure", "yes", "continue", "go ahead", "proceed"), start=7):
                steps.append(
                    {
                        "step_index": idx,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": f"2026-12-03T10:03:{idx:02d}Z",
                        "content": f"<USER_REQUEST>{msg}</USER_REQUEST>",
                    }
                )
            _write_transcript(tpath, steps)
            carry_dedup = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 18,
                },
                env,
            )
            self.assertEqual(carry_dedup, {})
            log_carry = _read_logs()[-1]
            self.assertTrue(log_carry.get("carried_over"))
            self.assertTrue(log_carry.get("deduped"))
            self.assertEqual([m["slug"] for m in log_carry["matches"]], ["topics/pgbouncer-pooling.md"])
            self.assertGreater(log_carry["matches"][0]["sim"], 0.0)

            # 8. Compaction between turns BEFORE a `carried_over=True` turn MUST re-inject (not dedup!)
            steps.append(
                {
                    "step_index": 13,
                    "type": "CHECKPOINT",
                    "source": "SYSTEM",
                    "status": "DONE",
                    "created_at": "2026-12-03T10:04:00Z",
                    "content": "Compacted summary #2",
                }
            )
            steps.append(
                {
                    "step_index": 14,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-12-03T10:04:10Z",
                    "content": "<USER_REQUEST>confirm</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            carry_post_compact = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 20,
                },
                env,
            )
            self.assertEqual(carry_post_compact, out1)
            log_carry_compact = _read_logs()[-1]
            self.assertTrue(log_carry_compact.get("carried_over"))
            self.assertTrue(log_carry_compact.get("compacted"))
            self.assertFalse(log_carry_compact.get("deduped", False))
            self.assertEqual([m["slug"] for m in log_carry_compact["matches"]], ["topics/pgbouncer-pooling.md"])

            # 9. Topic switch to WireGuard injects fresh `<memory>` block (different hash)
            steps.append(
                {
                    "step_index": 15,
                    "type": "USER_INPUT",
                    "source": "USER_EXPLICIT",
                    "created_at": "2026-12-03T10:05:00Z",
                    "content": "<USER_REQUEST>Check WireGuard MTU 1412 clamping over PPPoE WAN tunnels</USER_REQUEST>",
                }
            )
            _write_transcript(tpath, steps)
            out_wg = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": conv_id,
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 22,
                },
                env,
            )
            self.assertIn("injectSteps", out_wg)
            wg_msg, _ = _extract_injected_system_message(out_wg)
            self.assertIn("topics/wireguard-pmtu.md", wg_msg)
            self.assertFalse(_read_logs()[-1].get("deduped", False))
            self.assertEqual([m["slug"] for m in _read_cache()[conv_id]["last_injected_matches"]], ["topics/wireguard-pmtu.md"])

            # 10. Legacy cache entry (missing `last_injected_hash` / `last_injected_matches`) deduplicates cleanly
            legacy_conv = "00000000-0000-4000-8000-000000003402"
            legacy_tpath = _write_transcript(
                sb["root"] / "legacy-cache.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-03T11:00:00Z",
                        "content": "<USER_REQUEST>Audit PgBouncer transaction pooling on port 6432</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-03T11:01:00Z",
                        "content": "<USER_REQUEST>apply that</USER_REQUEST>",
                    },
                ],
            )
            cache_all = _read_cache()
            cache_all[legacy_conv] = {
                "step_key": "old_turn_key",
                "last_user_step_key": "old_turn_key",
                "response_json": json.dumps(out1),
                "cached_response_json": json.dumps(out1),
                "cached_at": "2026-12-03T11:00:00Z",
            }
            (sb["state_dir"] / "pre_invocation_cache.json").write_text(json.dumps(cache_all), encoding="utf-8")
            legacy_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": legacy_conv,
                    "transcriptPath": str(legacy_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertEqual(legacy_out, {})

    def test_phase34_edit_file_edits_array_memory_validation_and_rules_secrets(self) -> None:
        mod = _load_hook_module()
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)
            note_path = mem_dir / "topics" / "service-mesh.md"
            note_path.write_text(
                _sample_note(
                    "Service mesh ingress timeouts and retry policy.",
                    "# Service Mesh\n"
                    "- ALPHA route retries 2 times.\n"
                    "- BETA route retries 2 times.\n"
                    "- Set `api_key = \"PLACEHOLDER\"` via env.\n"
                    "- Remove OBSOLETE_NOTE line.\n",
                ),
                encoding="utf-8",
            )

            # 1. Direct unit test: non-cascading multi-edit + multi-occurrence + empty deletion
            merged, err = mod._compute_post_edit_memory_content(
                "edit_file",
                {
                    "Path": str(note_path),
                    "Edits": [
                        {"Target": "ALPHA", "Replacement": "BETA"},
                        {"Target": "BETA", "Replacement": "GAMMA"},
                        {"Target": "retries 2 times", "Replacement": "retries 3 times"},
                        {"Target": "\n- Remove OBSOLETE_NOTE line.", "Replacement": ""},
                    ],
                },
                note_path,
            )
            self.assertIsNone(err)
            assert merged is not None
            self.assertIn("- BETA route retries 3 times.", merged)
            self.assertIn("- GAMMA route retries 3 times.", merged)
            self.assertNotIn("OBSOLETE_NOTE", merged)

            # 2. End-to-end PreToolUse: valid `edit_file` with `Edits` -> ALLOWED
            ok_res = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003410",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(note_path),
                            "Edits": [
                                {"Target": "ALPHA", "Replacement": "PRIMARY"},
                                {"Target": '"PLACEHOLDER"', "Replacement": '"$MESH_API_KEY"'},
                            ],
                        },
                    },
                },
                env,
            )
            self.assertEqual(ok_res["decision"], "allow", msg=ok_res)

            # 3. Single-edit with explicit `Edits: None` still works identically
            single_ok = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003410",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(note_path),
                            "Target": "ALPHA",
                            "Replacement": "PRIMARY",
                            "Edits": None,
                        },
                    },
                },
                env,
            )
            self.assertEqual(single_ok["decision"], "allow", msg=single_ok)

            # 4. Zero-Secrets in `Edits[].Replacement` on memory, dev-session plugin rules, and repo prompts -> DENIED!
            fake_ghp = "ghp_" + ("C" * 38)
            dev_tpath = _write_transcript(
                sb["root"] / "dev-edits.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-03T12:00:00Z",
                        "content": "<USER_REQUEST>Update plugin docs</USER_REQUEST>",
                    }
                ],
            )
            for label, ws, target_p in (
                ("memory", str(sb["workspace"]), str(note_path)),
                ("plugin-rules", str(installed_plugin), str(installed_plugin / "rules" / "NREM.md")),
                ("repo-prompts", str(sb["workspace"]), str(REPO_ROOT / "prompts" / "DREAM_PROMPT.md")),
            ):
                with self.subTest(secret_surface=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        {
                            "conversationId": "00000000-0000-4000-8000-000000003411",
                            "transcriptPath": str(dev_tpath),
                            "workspacePaths": [ws],
                            "toolCall": {
                                "name": "edit_file",
                                "args": {
                                    "Path": target_p,
                                    "Edits": [
                                        {"Target": "ALPHA", "Replacement": "SAFE"},
                                        {"Target": "BETA", "Replacement": f"token={fake_ghp}"},
                                    ],
                                },
                            },
                        },
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=res)
                    self.assertIn("ZERO-SECRETS", res["reason"])

            # 5. Merged secret created by `Edits` against existing context -> DENIED with ZERO-SECRETS
            merged_sec_res = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003412",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(note_path),
                            "Edits": [
                                {"Target": "ALPHA", "Replacement": "PRIMARY"},
                                {"Target": "PLACEHOLDER", "Replacement": "prod_live_9876543210abcdef_val"},
                            ],
                        },
                    },
                },
                env,
            )
            self.assertEqual(merged_sec_res["decision"], "deny", msg=merged_sec_res)
            self.assertIn("ZERO-SECRETS", merged_sec_res["reason"])

            # 6. Secret scan runs BEFORE rejecting missing/overlapping/mixed edit!
            with self.assertRaises(mod.SecretDetectedError):
                mod._compute_post_edit_memory_content(
                    "edit_file",
                    {
                        "Path": str(note_path),
                        "Edits": [
                            {"Target": "DOES_NOT_EXIST", "Replacement": "ok"},
                            {"Target": "BETA", "Replacement": f"token={fake_ghp}"},
                        ],
                    },
                    note_path,
                )
            with self.assertRaises(mod.SecretDetectedError):
                mod._compute_post_edit_memory_content(
                    "edit_file",
                    {
                        "Path": str(note_path),
                        "Edits": [
                            {"Target": "ALPHA route", "Replacement": f"token={fake_ghp}"},
                            {"Target": "route retries", "Replacement": "overlap"},
                        ],
                    },
                    note_path,
                )

            # 7. Invalid `Edits` payloads (overlapping, duplicate, missing target, empty, non-list, bad entry, mixed) -> DENIED!
            invalid_args_cases = [
                ("partial-overlap", {"Edits": [{"Target": "ALPHA route", "Replacement": "X"}, {"Target": "route retries", "Replacement": "Y"}]}),
                ("duplicate-target", {"Edits": [{"Target": "ALPHA", "Replacement": "X"}, {"Target": "ALPHA", "Replacement": "Y"}]}),
                ("missing-target", {"Edits": [{"Target": "NOT_FOUND_ANYWHERE", "Replacement": "X"}]}),
                ("empty-target", {"Edits": [{"Target": "", "Replacement": "X"}]}),
                ("non-str-repl", {"Edits": [{"Target": "ALPHA", "Replacement": 123}]}),
                ("non-dict-item", {"Edits": ["not-a-dict"]}),
                ("empty-list", {"Edits": []}),
                ("non-list", {"Edits": "not-a-list"}),
                ("mixed-edits-and-single", {"Target": "ALPHA", "Replacement": "X", "Edits": [{"Target": "BETA", "Replacement": "Y"}]}),
            ]
            for label, extra_args in invalid_args_cases:
                with self.subTest(invalid_edits=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        {
                            "conversationId": "00000000-0000-4000-8000-000000003413",
                            "workspacePaths": [str(sb["workspace"])],
                            "toolCall": {
                                "name": "edit_file",
                                "args": {"Path": str(note_path), **extra_args},
                            },
                        },
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=(label, res))
                    self.assertIn("INVALID MEMORY EDIT", res["reason"])

            # 8. Post-edit frontmatter removal & >150-line expansion via `Edits` -> DENIED with INVALID MEMORY CONTENT
            strip_fm = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003414",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(note_path),
                            "Edits": [
                                {"Target": "---\ndescription: Service mesh ingress timeouts and retry policy.\n---", "Replacement": "# Stripped"},
                                {"Target": "ALPHA", "Replacement": "PRIMARY"},
                            ],
                        },
                    },
                },
                env,
            )
            self.assertEqual(strip_fm["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", strip_fm["reason"])

            over_150 = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003415",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "edit_file",
                        "args": {
                            "Path": str(note_path),
                            "Edits": [
                                {"Target": "ALPHA", "Replacement": "\n".join(f"- line {i}" for i in range(80))},
                                {"Target": "BETA", "Replacement": "\n".join(f"- extra {i}" for i in range(80))},
                            ],
                        },
                    },
                },
                env,
            )
            self.assertEqual(over_150["decision"], "deny")
            self.assertIn("INVALID MEMORY CONTENT", over_150["reason"])

    def test_phase34_chained_multi_heredoc_stripping_and_secret_scan_order(self) -> None:
        mod = _load_hook_module()

        # 1. Chained two heredocs with SAME delimiter on one line -> BOTH bodies stripped in FIFO order!
        chained_same = (
            "cat <<'NREM_EOF' | nrem write topics/a.md && cat <<'NREM_EOF' | nrem write topics/b.md\n"
            "---\n"
            "description: First note.\n"
            "---\n"
            "# First\n"
            "- body one ok\n"
            "NREM_EOF\n"
            "---\n"
            "description: Second note.\n"
            "---\n"
            "# Second\n"
            '- target: "pull" && git pull && rm -rf /tmp/fake > stray.md\n'
            "NREM_EOF\n"
        )
        cleaned, hdocs = mod._strip_and_collect_heredocs(chained_same)
        self.assertEqual(
            cleaned,
            "cat <<'NREM_EOF' | nrem write topics/a.md && cat <<'NREM_EOF' | nrem write topics/b.md\n",
        )
        self.assertEqual(len(hdocs), 2)
        self.assertEqual(hdocs[0][0], "NREM_EOF")
        self.assertIn("body one ok", hdocs[0][1])
        self.assertEqual(hdocs[1][0], "NREM_EOF")
        self.assertIn('target: "pull"', hdocs[1][1])

        # 2. Mixed delimiters (`<<-'TAB_EOF'`, `<<"DQ-2"`, `<<\ESC3`), `<<<` herestrings, quotes, arithmetic `<<`, comments
        tricky_cmd = (
            'echo "not <<FAKE1" && echo \'not <<FAKE2\' && x=$(( 1 << 4 )) && cat <<< "herestring" && '
            "cat <<-'TAB_EOF' | nrem write topics/t1.md && cat <<\"DQ-2\" | nrem write topics/t2.md && cat <<\\ESC3 | nrem write topics/t3.md # <<COMMENT_FAKE\n"
            "\t\tline-tab-1\n"
            "  TAB_EOF\n"
            "\t\tTAB_EOF\n"
            "body-dq-2\n"
            "DQ-2\n"
            "body-esc-3\n"
            "ESC3\n"
        )
        cleaned_t, hdocs_t = mod._strip_and_collect_heredocs(tricky_cmd)
        self.assertEqual([t for t, _ in hdocs_t], ["TAB_EOF", "DQ-2", "ESC3"])
        self.assertIn("line-tab-1", hdocs_t[0][1])
        self.assertIn("  TAB_EOF", hdocs_t[0][1])  # leading spaces do NOT close <<-
        self.assertEqual(hdocs_t[1][1], "body-dq-2\n")
        self.assertEqual(hdocs_t[2][1], "body-esc-3\n")
        self.assertNotIn("body-dq-2", cleaned_t)
        self.assertNotIn("body-esc-3", cleaned_t)

        # 3. Line continuation (`\\` before newline) keeps both markers in one logical line
        cont_cmd = (
            "cat <<'EOF1' | nrem write topics/a.md && \\\n"
            "cat <<'EOF2' | nrem write topics/b.md\n"
            "first body\n"
            "EOF1\n"
            "second body\n"
            "EOF2\n"
        )
        cleaned_c, hdocs_c = mod._strip_and_collect_heredocs(cont_cmd)
        self.assertEqual(hdocs_c, [("EOF1", "first body\n"), ("EOF2", "second body\n")])
        self.assertNotIn("first body", cleaned_c)
        self.assertNotIn("second body", cleaned_c)

        # 4. End-to-end PreToolUse tests under `cwd == memory_dir`
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)

            # (a) Chained multi-heredoc `nrem write` with shell-like prose in body 2 under `cwd == memory_dir` -> ALLOWED!
            res_ok = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003420",
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": chained_same}},
                },
                env,
            )
            self.assertEqual(res_ok["decision"], "allow", msg=res_ok)

            # (b) Secret inside 2nd heredoc body MUST STILL BE DENIED (raw secret scan runs BEFORE stripping!)
            fake_aws = "AKIA" + ("Z" * 16)
            chained_secret = chained_same.replace('target: "pull"', f"AWS_KEY={fake_aws}")
            res_sec = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003421",
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": chained_secret}},
                },
                env,
            )
            self.assertEqual(res_sec["decision"], "deny", msg=res_sec)
            self.assertIn("ZERO-SECRETS", res_sec["reason"])

            # (c) Trailing mutation command after 2nd heredoc closing delimiter -> DENIED!
            chained_trailing_rm = chained_same + "rm -f topics/a.md\n"
            res_rm = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003422",
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": chained_trailing_rm}},
                },
                env,
            )
            self.assertEqual(res_rm["decision"], "deny", msg=res_rm)

            # (d) Chained python heredocs where 1st is read-only and 2nd mutates memory_dir -> DENIED!
            chained_py_mut = (
                "python3 - <<'PY1' && python3 - <<-'PY2'\n"
                "print('read only')\n"
                "PY1\n"
                "\tfrom pathlib import Path\n"
                "\tPath('topics/a.md').write_text('mutated')\n"
                "\tPY2\n"
            )
            res_py = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003423",
                    "workspacePaths": [str(mem_dir)],
                    "cwd": str(mem_dir),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": chained_py_mut}},
                },
                env,
            )
            self.assertEqual(res_py["decision"], "deny", msg=res_py)

    def test_phase34_quote_additional_metadata_extraction_and_recall(self) -> None:
        mod = _load_hook_module()

        # 1. Single quoted block with timestamp before & `/swarm` `<SKILL>` after -> extracts ONLY quoted text
        quoted_raw = (
            "<USER_REQUEST>\n"
            "@[Quote] Yes, apply that change\n"
            "</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\n"
            "The current local time is: 2026-12-03T10:00:00Z\n"
            "\n"
            "Some preamble metadata text that is not a quote.\n"
            "\n"
            "@[Quote] is a [Text Block]:\n"
            "Verify WireGuard MTU 1412 clamping over PPPoE WAN tunnels.\n"
            "/swarm is a [Slash Command]:\n"
            "<SKILL>The user requested the swarm skill. PgBouncer port 6432 decoy.</SKILL>\n"
            "@[docs/spec.md] is a [File]:\n"
            "Unrelated file contents should never be ingested.\n"
            "</ADDITIONAL_METADATA>"
        )
        unwrapped = mod.unwrap_user_request(quoted_raw)
        self.assertEqual(
            unwrapped,
            "Yes, apply that change\nVerify WireGuard MTU 1412 clamping over PPPoE WAN tunnels.",
        )
        self.assertNotIn("2026-12-03", unwrapped)
        self.assertNotIn("SKILL", unwrapped)
        self.assertNotIn("PgBouncer", unwrapped)
        self.assertNotIn("Unrelated file contents", unwrapped)

        # 2. Multiple `@[Quote] is a [Text Block]:` blocks (with duplicate dedup & 500-char cap)
        multi_quote = (
            "<USER_REQUEST>\n@[Quote]\n@[Quote]\n</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\n"
            "@[Quote] is a [Text Block]:\nFirst quoted item.\n"
            "@[Quote] is a [Text Block]:\nFirst quoted item.\n"
            "@[Quote] is a [Text Block]:\nSecond quoted item.\n"
            "@path/notes.md is a [File]:\nIgnored file content.\n"
            "</ADDITIONAL_METADATA>"
        )
        self.assertEqual(mod.unwrap_user_request(multi_quote), "First quoted item.\nSecond quoted item.")

        long_quote = (
            "<USER_REQUEST>@[Quote] Check</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\n"
            "@[Quote] is a [Text Block]:\n"
            + ("w" * 900)
            + "\n</ADDITIONAL_METADATA>"
        )
        unwrapped_long = mod.unwrap_user_request(long_quote)
        self.assertTrue(unwrapped_long.startswith("Check\n"))
        self.assertLessEqual(len(unwrapped_long) - len("Check\n"), mod.MAX_QUOTE_CONTEXT_CHARS)

        # 3. Non-quoted prompt ignores `@[Quote] is a [Text Block]:` in metadata
        non_quoted = (
            "<USER_REQUEST>Normal request without quote</USER_REQUEST>\n"
            "<ADDITIONAL_METADATA>\n"
            "@[Quote] is a [Text Block]:\nShould be ignored.\n"
            "</ADDITIONAL_METADATA>"
        )
        self.assertEqual(mod.unwrap_user_request(non_quoted), "Normal request without quote")

        # 4. End-to-end PreInvocation recalls the quoted subject (WireGuard) without ingesting `<SKILL>` (PgBouncer)
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            tpath = _write_transcript(
                sb["root"] / "quote-recall.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-03T10:00:00Z",
                        "content": quoted_raw,
                    }
                ],
            )
            out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003430",
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", out)
            msg, _ = _extract_injected_system_message(out)
            self.assertIn("topics/wireguard-pmtu.md", msg)
            self.assertNotIn("topics/pgbouncer-pooling.md", msg)


class TestPhase35Agy1525HooksHardening(_PluginSandboxMixin, unittest.TestCase):
    def _seed_corpus(self, sb: dict[str, Path]) -> None:
        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling mode and port 6432 prepared statement notes.",
                "# PgBouncer Pooling\n- Use transaction pooling on port 6432 with max_prepared_statements.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/wireguard-pmtu.md",
            _sample_note(
                "WireGuard MTU 1412 clamping over PPPoE WAN tunnels.",
                "# WireGuard PMTU\n- Clamp MTU to 1412 on WireGuard interfaces over PPPoE links.\n",
            ),
        )

    @staticmethod
    def _wrap_agy_system_message(inner: str) -> str:
        return (
            "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
            "It is provided by the system as important information to pay attention to.\n\n"
            f"<SYSTEM_MESSAGE>\n{inner}\n</SYSTEM_MESSAGE>"
        )

    def test_phase35_pre_tool_use_timeout_5_and_latency_ms_telemetry(self) -> None:
        import io as _io

        hooks_obj = json.loads((PLUGIN_SRC / "hooks.json").read_text(encoding="utf-8"))
        self.assertEqual(hooks_obj["nrem-memory"]["PreToolUse"][0]["hooks"][0]["timeout"], 5)

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_dir = sb["memory_dir"]
            (mem_dir / "topics").mkdir(parents=True, exist_ok=True)

            # 1. Subprocess allow & deny decisions all log numeric `latency_ms >= 0`
            valid_note = _sample_note("Telemetry check note.", "# Telemetry\n- Latency check.\n")
            res_allow = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003501",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": str(mem_dir / "topics" / "latency-ok.md"), "Content": valid_note},
                    },
                },
                env,
            )
            self.assertEqual(res_allow["decision"], "allow")

            res_deny = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003502",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": str(mem_dir / "MEMORY.md"), "Content": valid_note},
                    },
                },
                env,
            )
            self.assertEqual(res_deny["decision"], "deny")

            fake_token = "ghp_" + ("Z" * 38)
            res_sec = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003503",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": f"echo '{fake_token}' | nrem write topics/sec-check.md"},
                    },
                },
                env,
            )
            self.assertEqual(res_sec["decision"], "deny")

            # 2. Top-level `error-allow` log entries from both `handle_pre_tool_use()` (`OSError`)
            #    and `main(["pre-tool-use"])` (`Exception`) include `timestamp` and `latency_ms`!
            mod = _load_hook_module()
            out_oserr = _io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "_handle_pre_tool_use_inner", side_effect=OSError("simulated mount stall")),
                mock.patch.object(sys, "stdout", out_oserr),
            ):
                rc1 = mod.handle_pre_tool_use()
            self.assertEqual(rc1, 0)
            self.assertEqual(json.loads(out_oserr.getvalue()), {"decision": "allow"})

            out_exc = _io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "handle_pre_tool_use", side_effect=RuntimeError("simulated unexpected failure")),
                mock.patch.object(sys, "stdout", out_exc),
            ):
                rc2 = mod.main(["pre-tool-use"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out_exc.getvalue()), {"decision": "allow"})

            entries = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(entries), 5, msg=entries)
            for entry in entries:
                self.assertEqual(entry["event"], "pre-tool-use", msg=entry)
                self.assertIn("timestamp", entry, msg=entry)
                self.assertIn("latency_ms", entry, msg=entry)
                self.assertIsInstance(entry["latency_ms"], (int, float), msg=entry)
                self.assertNotIsInstance(entry["latency_ms"], bool, msg=entry)
                self.assertGreaterEqual(entry["latency_ms"], 0.0, msg=entry)

            error_entries = [e for e in entries if e.get("decision") == "error-allow"]
            self.assertEqual(len(error_entries), 2, msg=entries)
            self.assertTrue(any("simulated mount stall" in e.get("error", "") for e in error_entries))
            self.assertTrue(any("simulated unexpected failure" in e.get("error", "") for e in error_entries))

    def test_phase35_pre_tool_use_lazy_imports_and_module_compat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)

            probe_script = (
                "import importlib.machinery, importlib.util, io, json, sys\n"
                "hook_path, payload_str = sys.argv[1], sys.argv[2]\n"
                "loader = importlib.machinery.SourceFileLoader('nrem_hook_lazy_probe', hook_path)\n"
                "spec = importlib.util.spec_from_loader(loader.name, loader)\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "sys.dont_write_bytecode = True\n"
                "loader.exec_module(mod)\n"
                "sys.stdin = io.StringIO(payload_str)\n"
                "buf = io.StringIO()\n"
                "orig_out = sys.stdout\n"
                "sys.stdout = buf\n"
                "try:\n"
                "    rc = mod.main(['pre-tool-use'])\n"
                "finally:\n"
                "    sys.stdout = orig_out\n"
                "mods = ('sqlite3', 'urllib.request', 'nrem.index', 'nrem.store', 'nrem.secrets', 'argparse')\n"
                "print(json.dumps({'rc': rc, 'out': json.loads(buf.getvalue()), 'loaded': {m: (m in sys.modules) for m in mods}}))\n"
            )

            def _probe(payload: dict[str, Any]) -> dict[str, Any]:
                proc = subprocess.run(
                    [sys.executable, "-B", "-c", probe_script, str(HOOK_BIN), json.dumps(payload)],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                return json.loads(proc.stdout)

            # 1a. No-op write_file allow: none of sqlite3/urllib.request/nrem.index/nrem.store/nrem.secrets/argparse load
            r_noop = _probe(
                {
                    "conversationId": "00000000-0000-4000-8000-000000003510",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {"Path": str(sb["workspace"] / "app.py"), "Content": "x = 1\n"},
                    },
                }
            )
            self.assertEqual(r_noop["rc"], 0)
            self.assertEqual(r_noop["out"]["decision"], "allow")
            for mod_name in ("sqlite3", "urllib.request", "nrem.index", "nrem.store", "nrem.secrets", "argparse"):
                self.assertFalse(r_noop["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on no-op write_file")

            # 1b. No-op run_command allow: sqlite3/urllib.request/nrem.index/nrem.store/nrem.secrets/argparse stay unloaded
            r_cmd = _probe(
                {
                    "conversationId": "00000000-0000-4000-8000-000000003511",
                    "workspacePaths": [str(sb["workspace"])],
                    "cwd": str(sb["workspace"]),
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "git status"}},
                }
            )
            self.assertEqual(r_cmd["rc"], 0)
            self.assertEqual(r_cmd["out"]["decision"], "allow")
            for mod_name in ("sqlite3", "urllib.request", "nrem.index", "nrem.store", "nrem.secrets", "argparse"):
                self.assertFalse(r_cmd["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on no-op run_command")

            # 1c. Secret-denied memory write: nrem.secrets loads on demand, but sqlite3/urllib.request/nrem.index/nrem.store stay unloaded
            fake_aws = "AKIA" + ("Z" * 16)
            r_sec = _probe(
                {
                    "conversationId": "00000000-0000-4000-8000-000000003512",
                    "workspacePaths": [str(sb["workspace"])],
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(sb["memory_dir"] / "topics" / "secret-test.md"),
                            "Content": _sample_note("Bad note.", f"AWS_KEY={fake_aws}\n"),
                        },
                    },
                }
            )
            self.assertEqual(r_sec["rc"], 0)
            self.assertEqual(r_sec["out"]["decision"], "deny")
            self.assertTrue(r_sec["loaded"]["nrem.secrets"])
            for mod_name in ("sqlite3", "urllib.request", "nrem.index", "nrem.store", "argparse"):
                self.assertFalse(r_sec["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on secret deny")

            # 2. PEP 562 `__getattr__` + `mock.patch.object` compatibility on loaded hook module
            mod = _load_hook_module()
            expected_lazy_attrs = (
                "nrem_index",
                "STOPWORDS",
                "_fold_unicode_text",
                "format_ambient_memory_block",
                "hybrid_search",
                "open_db",
                "select_ambient",
                "sync_index",
                "FOLLOWUP_WEAK_SIM_MAX",
                "_EFFECTIVE_STOPWORDS",
                "FOLLOWUP_GENERIC_WORDS",
                "_ANAPHORIC_FOLLOWUP_CUES",
                "ANAPHORIC_FOLLOWUP_CUES",
                "_INDEX_ANALYZE_FOLLOWUP",
                "analyze_followup_tokens",
                "SecretDetectedError",
                "scan_for_secrets",
                "StoreError",
                "ValidationError",
                "validate_memory_content",
                "sqlite3",
                "urllib",
                "ast",
            )
            for attr_name in expected_lazy_attrs:
                self.assertIn(attr_name, dir(mod), msg=attr_name)
                self.assertIsNotNone(getattr(mod, attr_name), msg=attr_name)

            with self.assertRaises(AttributeError):
                _ = mod.nonexistent_lazy_symbol_xyz

            # Verify monkeypatching lazy module globals is honored inside hook functions and restored cleanly
            with mock.patch.object(mod, "scan_for_secrets", return_value="MockedSecret") as mock_scan:
                self.assertEqual(mod._sanitize_telemetry_target("benign-target"), "[redacted]")
                mock_scan.assert_called_once_with("benign-target")
            self.assertEqual(mod._sanitize_telemetry_target("benign-target"), "benign-target")

            # Verify lazy `argparse` fallback handles `--help` cleanly
            help_proc = subprocess.run(
                [sys.executable, str(HOOK_BIN), "--help"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(help_proc.returncode, 0, msg=help_proc.stderr)
            self.assertIn("pre-tool-use", help_proc.stdout)

    def test_phase35_root_conversation_id_stop_dev_session_and_pre_invocation(self) -> None:
        import io as _io

        mod = _load_hook_module()

        # 1. Direct `_is_child_conversation` contract checks (equal, distinct, whitespace/case, null/non-string)
        self.assertTrue(
            mod._is_child_conversation(
                {"rootConversationId": "00000000-0000-4000-8000-000000003520", "conversationId": "00000000-0000-4000-8000-000000003521"}
            )
        )
        self.assertFalse(
            mod._is_child_conversation(
                {"rootConversationId": "00000000-0000-4000-8000-000000003520", "conversationId": "00000000-0000-4000-8000-000000003520"}
            )
        )
        self.assertFalse(
            mod._is_child_conversation(
                {"rootConversationId": "  00000000-0000-4000-8000-00000000352A  ", "conversationId": "00000000-0000-4000-8000-00000000352a"}
            )
        )
        for non_child_payload in (
            None,
            "not-a-dict",
            {},
            {"conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": None, "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": "", "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": "   ", "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": 12345, "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": True, "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": ["root-1"], "conversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": "00000000-0000-4000-8000-000000003520"},
            {"rootConversationId": "00000000-0000-4000-8000-000000003520", "conversationId": None},
            {"rootConversationId": "00000000-0000-4000-8000-000000003520", "conversationId": ""},
            {"rootConversationId": "00000000-0000-4000-8000-000000003520", "conversationId": 999},
        ):
            with self.subTest(payload=non_child_payload):
                self.assertFalse(mod._is_child_conversation(non_child_payload))  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(
                sb,
                plugin_dir=installed_plugin,
                extra={"PYTHONPATH": str(REPO_ROOT / "src")},
            )

            # Substantive human transcript (score >= 6, plus coordinator `[swarm]` board wakeup)
            coord_tpath = _write_transcript(
                sb["root"] / "coord-turn.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-05T10:00:00Z",
                        "content": "<USER_REQUEST>Investigate PgBouncer transaction pooling on port 6432</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "tool_calls": [
                            {"name": "run_command", "args": {"CommandLine": "pytest"}},
                            {"name": "edit_file", "args": {"Path": "/tmp/app.py", "Replacement": "ok"}},
                            {"name": "run_command", "args": {"CommandLine": "pytest -q"}},
                        ],
                    },
                    {
                        "step_index": 2,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-12-05T10:02:00Z",
                        "content": self._wrap_agy_system_message(
                            "[Message] timestamp=2026-12-05T10:02:00Z sender=board priority=MESSAGE_PRIORITY_HIGH "
                            "content=[swarm] new board message #42"
                        ),
                    },
                ],
            )

            # 2a. `Stop` hook: distinct `rootConversationId != conversationId` skips IMMEDIATELY
            #     BEFORE transcript scanning (even when transcript looks like a substantive human turn!)
            child_stop_payload = {
                "conversationId": "00000000-0000-4000-8000-000000003531",
                "rootConversationId": "00000000-0000-4000-8000-000000003530",
                "transcriptPath": str(coord_tpath),
                "workspacePaths": [str(sb["workspace"])],
                "fullyIdle": True,
                "terminationReason": "NO_TOOL_CALL",
            }
            out_buf = _io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "read_current_turn", side_effect=AssertionError("transcript must not be scanned")),
                mock.patch.object(sys, "stdin", _io.StringIO(json.dumps(child_stop_payload))),
                mock.patch.object(sys, "stdout", out_buf),
            ):
                rc_child_stop = mod.handle_stop()
            self.assertEqual(rc_child_stop, 0)
            self.assertEqual(json.loads(out_buf.getvalue()), {})
            stop_logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(stop_logs[-1]["decision"], "skip")
            self.assertEqual(stop_logs[-1]["reason"], "subagent-root-conv")

            # 2b. `Stop` hook: equal `rootConversationId == conversationId` (case-insensitive) -> root coordinator STILL nudged
            root_stop_out = self._run_hook(
                "stop",
                {
                    "conversationId": "00000000-0000-4000-8000-00000000353a",
                    "rootConversationId": " 00000000-0000-4000-8000-00000000353A ",
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "fullyIdle": True,
                    "terminationReason": "NO_TOOL_CALL",
                },
                env,
            )
            self.assertEqual(root_stop_out.get("decision"), "continue", msg=root_stop_out)

            # 2c. `Stop` hook: absent/`None` `rootConversationId` -> root nudges, legacy step-0 subagent skips via fallback
            null_root_out = self._run_hook(
                "stop",
                {
                    "conversationId": "00000000-0000-4000-8000-00000000353b",
                    "rootConversationId": None,
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "fullyIdle": True,
                    "terminationReason": "NO_TOOL_CALL",
                },
                env,
            )
            self.assertEqual(null_root_out.get("decision"), "continue", msg=null_root_out)

            step0_subagent_tpath = _write_transcript(
                sb["root"] / "subagent-step0.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-12-05T10:05:00Z",
                        "content": self._wrap_agy_system_message(
                            "[Message] timestamp=2026-12-05T10:05:00Z sender=coord priority=MESSAGE_PRIORITY_HIGH "
                            "content=You have just started. Your assignment (recorded on the board as #7 for @worker): "
                            "Check PgBouncer transaction pooling on port 6432."
                        ),
                    }
                ],
            )
            legacy_sub_stop = self._run_hook(
                "stop",
                {
                    "conversationId": "00000000-0000-4000-8000-00000000353c",
                    "transcriptPath": str(step0_subagent_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                    "fullyIdle": True,
                    "terminationReason": "NO_TOOL_CALL",
                },
                env,
            )
            self.assertEqual(legacy_sub_stop, {})
            stop_logs_after = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(stop_logs_after[-1]["reason"], "subagent-system-step0")

            # 3. `PreToolUse` `is_plugin_dev_session()` gate with `rootConversationId`
            plugin_rule_file = installed_plugin / "rules" / "NREM.md"
            base_dev_payload = {
                "transcriptPath": str(coord_tpath),
                "workspacePaths": [str(installed_plugin)],
                "cwd": str(installed_plugin),
                "toolCall": {
                    "name": "edit_file",
                    "args": {"Path": str(plugin_rule_file), "Replacement": "# Safe dev edit\n"},
                },
            }

            # 3a. Child (`rootConversationId != conversationId`) MUST fail closed even with plugin workspace + human transcript
            child_dev_edit = self._run_hook(
                "pre-tool-use",
                {
                    **base_dev_payload,
                    "conversationId": "00000000-0000-4000-8000-000000003541",
                    "rootConversationId": "00000000-0000-4000-8000-000000003540",
                },
                env,
            )
            self.assertEqual(child_dev_edit["decision"], "deny", msg=child_dev_edit)
            self.assertIn("PROTECTED PLUGIN FILE", child_dev_edit["reason"])

            child_dev_cmd = self._run_hook(
                "pre-tool-use",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003542",
                    "rootConversationId": "00000000-0000-4000-8000-000000003540",
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(installed_plugin)],
                    "cwd": str(installed_plugin),
                    "toolCall": {
                        "name": "run_command",
                        "args": {"CommandLine": f"rm -f {plugin_rule_file}"},
                    },
                },
                env,
            )
            self.assertEqual(child_dev_cmd["decision"], "deny", msg=child_dev_cmd)
            self.assertIn("PROTECTED PLUGIN PATH", child_dev_cmd["reason"])

            # 3b. Root (`rootConversationId == conversationId`) AND absent/`None` `rootConversationId` remain ALLOWED
            for cid, rcid in (
                ("00000000-0000-4000-8000-000000003540", "00000000-0000-4000-8000-000000003540"),
                ("00000000-0000-4000-8000-000000003543", None),
                ("00000000-0000-4000-8000-000000003544", ""),
            ):
                payload_ok = dict(base_dev_payload, conversationId=cid)
                if rcid != "":
                    payload_ok["rootConversationId"] = rcid
                res_ok = self._run_hook("pre-tool-use", payload_ok, env)
                self.assertEqual(res_ok["decision"], "allow", msg=(cid, rcid, res_ok))

            # 4. `PreInvocation`: child agents (`rootConversationId != conversationId`) STILL get step-0 & forked recall,
            #    and root coordinators (`rootConversationId == conversationId` or absent) STILL recall cleanly!
            child_step0_pre = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003551",
                    "rootConversationId": "00000000-0000-4000-8000-000000003550",
                    "transcriptPath": str(step0_subagent_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", child_step0_pre, msg=child_step0_pre)
            child_step0_msg, _ = _extract_injected_system_message(child_step0_pre)
            self.assertIn("topics/pgbouncer-pooling.md", child_step0_msg)

            forked_worker_tpath = _write_transcript(
                sb["root"] / "forked-worker.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-05T10:00:00Z",
                        "content": "<USER_REQUEST>Investigate PgBouncer transaction pooling on port 6432</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "SYSTEM_MESSAGE",
                        "source": "SYSTEM",
                        "created_at": "2026-12-05T10:06:00Z",
                        "content": self._wrap_agy_system_message(
                            "[Message] timestamp=2026-12-05T10:06:00Z sender=coord priority=MESSAGE_PRIORITY_HIGH "
                            "content=You have just started. Your assignment (recorded on the board as #8 for @net): "
                            "Verify WireGuard MTU 1412 clamping over PPPoE WAN tunnels."
                        ),
                    },
                ],
            )
            forked_child_pre = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003552",
                    "rootConversationId": "00000000-0000-4000-8000-000000003550",
                    "transcriptPath": str(forked_worker_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", forked_child_pre, msg=forked_child_pre)
            forked_child_msg, _ = _extract_injected_system_message(forked_child_pre)
            self.assertIn("topics/wireguard-pmtu.md", forked_child_msg)

            root_coord_pre = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "00000000-0000-4000-8000-000000003550",
                    "rootConversationId": "00000000-0000-4000-8000-000000003550",
                    "transcriptPath": str(coord_tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertIn("injectSteps", root_coord_pre, msg=root_coord_pre)
            root_coord_msg, _ = _extract_injected_system_message(root_coord_pre)
            self.assertIn("topics/pgbouncer-pooling.md", root_coord_msg)


class TestPhase36Agy1529Hooks(_PluginSandboxMixin, unittest.TestCase):
    def _seed_corpus(self, sb: dict[str, Path]) -> None:
        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling mode and port 6432 prepared statement notes.",
                "# PgBouncer Pooling\n- Use transaction pooling on port 6432 with max_prepared_statements.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-failover.md",
            _sample_note(
                "PgBouncer transaction pooling failover drain and port 6432 reload checklist.",
                "# PgBouncer Failover\n- Pause pools on port 6432 before primary switchover and resume after.\n",
            ),
        )
        store.atomic_write_memory(
            cfg,
            "topics/wireguard-pmtu.md",
            _sample_note(
                "WireGuard MTU 1412 clamping and TCP MSS rules over PPPoE WAN tunnels.",
                "# WireGuard PMTU\n- Set WireGuard interface MTU to 1412 over PPPoE links.\n",
            ),
        )

    def test_phase36_system_message_user_markdown_singular_plural_config_and_rules(self) -> None:
        from dataclasses import dataclass, field
        from nrem.config import NremConfig
        from nrem.doctor import run_doctor

        mod = _load_hook_module()

        # 1. Direct unit tests for format_pre_invocation_response() (singular, plural, inferred, silent)
        one_entry_block = '<memory>\n\n=== MEMORIES ===\npath: "/mem/topics/a.md" updated: "2026-12-11" relevance: "0.90"\nNote A\n\n</memory>'
        two_entry_block = (
            '<memory>\n\n=== MEMORIES ===\n'
            'path: "/mem/topics/a.md" updated: "2026-12-11" relevance: "0.90"\nNote A\n\n---\n'
            'path: "/mem/topics/b.md" updated: "2026-12-11" relevance: "0.80"\nNote B\n\n</memory>'
        )
        p_one = json.loads(mod.format_pre_invocation_response(one_entry_block, match_count=1))
        text_one, badge_one = _extract_injected_system_message(p_one)
        self.assertEqual(text_one, one_entry_block)
        self.assertEqual(badge_one, "🧠 nrem — recalled 1 memory")

        p_two = json.loads(mod.format_pre_invocation_response(two_entry_block, match_count=2))
        _, badge_two = _extract_injected_system_message(p_two)
        self.assertEqual(badge_two, "🧠 nrem — recalled 2 memories")

        # Inferred count when match_count=None
        _, badge_inferred_1 = _extract_injected_system_message(
            json.loads(mod.format_pre_invocation_response(one_entry_block))
        )
        _, badge_inferred_2 = _extract_injected_system_message(
            json.loads(mod.format_pre_invocation_response(two_entry_block))
        )
        self.assertEqual(badge_inferred_1, "🧠 nrem — recalled 1 memory")
        self.assertEqual(badge_inferred_2, "🧠 nrem — recalled 2 memories")

        # Silent mode emits metadata.user_markdown == "" (suppressing collapsible System Message row)
        p_silent = json.loads(
            mod.format_pre_invocation_response(two_entry_block, match_count=2, recall_indicator=False)
        )
        text_silent, badge_silent = _extract_injected_system_message(p_silent)
        self.assertEqual(text_silent, two_entry_block)
        self.assertEqual(badge_silent, "")

        # 2. End-to-end PreInvocation: singular, plural, config toggle, env override, and compaction upgrade
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 2a. Single match -> singular badge
            tpath_1 = _write_transcript(
                sb["root"] / "single-match.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T10:00:00Z",
                        "content": "<USER_REQUEST>Verify WireGuard MTU 1412 clamping over PPPoE WAN tunnels</USER_REQUEST>",
                    }
                ],
            )
            out_1 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-single",
                    "transcriptPath": str(tpath_1),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            msg_1, badge_1 = _extract_injected_system_message(out_1)
            self.assertIn("topics/wireguard-pmtu.md", msg_1)
            self.assertEqual(badge_1, "🧠 nrem — recalled 1 memory")

            # 2b. Multiple matches -> plural badge
            tpath_2 = _write_transcript(
                sb["root"] / "multi-match.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T10:01:00Z",
                        "content": "<USER_REQUEST>Audit PgBouncer transaction pooling failover and port 6432 prepared statements</USER_REQUEST>",
                    }
                ],
            )
            out_2 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-plural",
                    "transcriptPath": str(tpath_2),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            msg_2, badge_2 = _extract_injected_system_message(out_2)
            self.assertIn("topics/pgbouncer-pooling.md", msg_2)
            self.assertIn("topics/pgbouncer-failover.md", msg_2)
            self.assertEqual(badge_2, "🧠 nrem — recalled 2 memories")

            # 2c. config.json `recall_indicator: false` -> silent `metadata.user_markdown == ""`
            sb["cfg_path"].write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(sb["state_dir"]),
                        "recall_indicator": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_silent = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-silent-cfg",
                    "transcriptPath": str(tpath_2),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            msg_s, badge_s = _extract_injected_system_message(out_silent)
            self.assertIn("topics/pgbouncer-pooling.md", msg_s)
            self.assertEqual(badge_s, "")

            # 2d. `NREM_RECALL_INDICATOR=1` overrides config `false`; `NREM_RECALL_INDICATOR=0` overrides `true`
            out_env_on = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-env-on",
                    "transcriptPath": str(tpath_2),
                    "workspacePaths": [str(sb["workspace"])],
                },
                dict(env, NREM_RECALL_INDICATOR="true"),
            )
            _, badge_env_on = _extract_injected_system_message(out_env_on)
            self.assertEqual(badge_env_on, "🧠 nrem — recalled 2 memories")

            sb["cfg_path"].write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(sb["state_dir"]),
                        "recall_indicator": True,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_env_off = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-env-off",
                    "transcriptPath": str(tpath_1),
                    "workspacePaths": [str(sb["workspace"])],
                },
                dict(env, NREM_RECALL_INDICATOR="0"),
            )
            _, badge_env_off = _extract_injected_system_message(out_env_off)
            self.assertEqual(badge_env_off, "")

            # 2e. Compaction re-injection honors current `recall_indicator` & upgrades legacy `ephemeralMessage`
            cache_path = sb["state_dir"] / "pre_invocation_cache.json"
            cache_data = json.loads(cache_path.read_text(encoding="utf-8"))
            legacy_step_key = cache_data["p36-single"]["step_key"]
            cache_data["p36-legacy-upgrade"] = {
                "step_key": legacy_step_key,
                "last_user_step_key": legacy_step_key,
                "cached_response_json": json.dumps({"injectSteps": [{"ephemeralMessage": msg_1}]}),
                "matches": [{"slug": "topics/wireguard-pmtu.md", "score": 0.9, "sim": 0.5}],
                "last_injected_matches": [{"slug": "topics/wireguard-pmtu.md", "score": 0.9, "sim": 0.5}],
                "last_injected_num_steps": 10,
                "last_seen_num_steps": 10,
                "last_injected_checkpoint_key": "",
                "cached_at": "2026-12-10T10:00:00Z",
            }
            cache_path.write_text(json.dumps(cache_data), encoding="utf-8")
            upgraded = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-legacy-upgrade",
                    "transcriptPath": str(tpath_1),
                    "workspacePaths": [str(sb["workspace"])],
                    "initialNumSteps": 2,
                },
                env,
            )
            up_msg, up_badge = _extract_injected_system_message(upgraded)
            self.assertEqual(up_msg, msg_1)
            self.assertEqual(up_badge, "🧠 nrem — recalled 1 memory")

            # 3. Config & doctor validation for `recall_indicator`
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("NREM_") and not k.startswith("XDG_")
            }
            clean_env["HOME"] = str(sb["home"])
            with mock.patch.dict(os.environ, clean_env, clear=True):
                cfg_true = load_config(config_path=sb["cfg_path"])
                self.assertTrue(cfg_true.recall_indicator)
                rep_ok = run_doctor(cfg_true)
                self.assertTrue(rep_ok["checks"]["config"]["valid_schema"], msg=rep_ok["issues"])

                for bad_val in ("yes", 1, 0, ["true"], {}):
                    with self.subTest(bad_recall_indicator=bad_val):
                        sb["cfg_path"].write_text(
                            json.dumps(
                                {
                                    "memory_dir": str(sb["memory_dir"]),
                                    "state_dir": str(sb["state_dir"]),
                                    "recall_indicator": bad_val,
                                }
                            ),
                            encoding="utf-8",
                        )
                        with self.assertRaises(ValueError):
                            load_config(config_path=sb["cfg_path"])
                        rep_bad = run_doctor(cfg_true)
                        self.assertFalse(rep_bad["checks"]["config"]["valid_schema"])

                # Invalid env var raises ValueError
                sb["cfg_path"].write_text(
                    json.dumps(
                        {
                            "memory_dir": str(sb["memory_dir"]),
                            "state_dir": str(sb["state_dir"]),
                            "recall_indicator": True,
                        }
                    ),
                    encoding="utf-8",
                )
                with mock.patch.dict(os.environ, {"NREM_RECALL_INDICATOR": "maybe"}):
                    with self.assertRaises(ValueError):
                        load_config(config_path=sb["cfg_path"])

            # 4. `_lexical_fallback_config()` sets `recall_indicator = True` and tolerates legacy slots
            with mock.patch.dict(os.environ, env, clear=False):
                fb_cfg = mod._lexical_fallback_config()
            self.assertTrue(fb_cfg.recall_indicator)

            @dataclass(slots=True)
            class _LegacyNremConfig:
                config_path: Path = field(default_factory=lambda: sb["cfg_path"])
                state_dir: Path = field(default_factory=lambda: sb["state_dir"])
                memory_dir: Path = field(default_factory=lambda: sb["memory_dir"])
                ambient_min_sim: float = 0.03
                ambient_rel_sim: float = 0.4
                ambient_top_k: int = 6
                followup_max_words: int = 18
                max_lines: int = 150
                dream_runner: str = "antigravity"
                dream_custom_cmd: str = ""
                dream_lock_ttl_seconds: int = 3600

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "NremConfig", _LegacyNremConfig),
            ):
                legacy_fb = mod._lexical_fallback_config()
            self.assertFalse(hasattr(legacy_fb, "recall_indicator"))
            self.assertTrue(mod._resolve_recall_indicator(legacy_fb))

            # 5. `rules/NREM.md` §3.1 documents `systemMessage` + `metadata.user_markdown` + `recall_indicator`
            rule_text = (PLUGIN_SRC / "rules" / "NREM.md").read_text(encoding="utf-8")
            self.assertIn("systemMessage", rule_text)
            self.assertIn("metadata.user_markdown", rule_text)
            self.assertIn("recall_indicator", rule_text)
            self.assertLess(len(rule_text.encode("utf-8")), 24000)

    def test_phase36_stop_hook_non_empty_closeout_wording_and_meta_tool_weights(self) -> None:
        mod = _load_hook_module()

        # 1. Direct unit checks on `_tool_weight()`
        zero_tools = (
            "update_focus",
            "update_steps",
            "ask_question",
            "manage_task",
            "manage_subagents",
            "exit_plan_mode",
            "enter_plan_mode",
            "swarm",
            "swarm_wait",
            "post_message",
            "read_board",
            "send_message",
            "define_subagent",
            "task_boundary",
            "notify_user",
            "",
            "   ",
        )
        for tname in zero_tools:
            self.assertEqual(mod._tool_weight(tname), 0, msg=f"expected weight 0 for {tname!r}")

        weight1_tools = (
            "read_file",
            "grep_search",
            "find_by_name",
            "list_dir",
            "search_web",
            "invoke_subagent",
            "run_workflow",
            "schedule",
            "mcp_unifi_list_devices",
        )
        for tname in weight1_tools:
            self.assertEqual(mod._tool_weight(tname), 1, msg=f"expected weight 1 for {tname!r}")

        weight2_tools = (
            "run_command",
            "write_file",
            "edit_file",
            "write_to_file",
            "replace_file_content",
            "multi_replace_file_content",
            "notebook_edit",
            "sed_file",
        )
        for tname in weight2_tools:
            self.assertEqual(mod._tool_weight(tname), 2, msg=f"expected weight 2 for {tname!r}")

        # 2. End-to-end Stop hook scoring & non-empty close-out wording
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            def _make_turn(fname: str, tool_names: list[str]) -> Path:
                return _write_transcript(
                    sb["root"] / fname,
                    [
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-12-11T11:00:00Z",
                            "content": "<USER_REQUEST>Investigate production issue</USER_REQUEST>",
                        },
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "tool_calls": [{"name": tn, "args": {}} for tn in tool_names],
                        },
                    ],
                )

            # 2a. 11 pure UI/coordination meta-tools -> weighted_score == 0 -> skip
            meta_only_tp = _make_turn(
                "meta-only.jsonl",
                [
                    "update_focus",
                    "update_steps",
                    "update_focus",
                    "update_steps",
                    "ask_question",
                    "manage_task",
                    "manage_subagents",
                    "exit_plan_mode",
                    "swarm",
                    "read_board",
                    "post_message",
                ],
            )
            self.assertEqual(
                self._run_hook("stop", {"conversationId": "p36-meta-only", "transcriptPath": str(meta_only_tp)}, env),
                {},
            )

            # 2b. 4 real pts (1 run_command + 2 read_file) + 8 meta-tools -> still 4 (< 6) -> skip
            inflated_tp = _make_turn(
                "inflated.jsonl",
                [
                    "update_focus",
                    "update_steps",
                    "read_file",
                    "run_command",
                    "read_file",
                    "update_focus",
                    "update_steps",
                    "swarm_wait",
                    "read_board",
                    "send_message",
                    "define_subagent",
                    "exit_plan_mode",
                ],
            )
            self.assertEqual(
                self._run_hook("stop", {"conversationId": "p36-inflated", "transcriptPath": str(inflated_tp)}, env),
                {},
            )

            # 2c. 6 real pts (2 run_command + 2 read_file) + 5 meta-tools -> nudge with exact weighted_score == 6
            real6_tp = _make_turn(
                "real6.jsonl",
                [
                    "update_focus",
                    "update_steps",
                    "run_command",
                    "read_file",
                    "run_command",
                    "read_file",
                    "post_message",
                    "read_board",
                    "exit_plan_mode",
                ],
            )
            nudge_res = self._run_hook(
                "stop",
                {"conversationId": "p36-real6", "transcriptPath": str(real6_tp)},
                env,
            )
            self.assertEqual(nudge_res.get("decision"), "continue")
            reason = nudge_res["reason"]
            self.assertNotIn("conclude quietly", reason.lower())
            self.assertIn("non-empty", reason.lower())
            self.assertIn("Done.", reason)
            self.assertIn("All set.", reason)
            self.assertIn("never return an empty response", reason.lower())
            self.assertIn("do NOT repeat", reason)
            self.assertIn("re-summarize", reason)
            self.assertIn("re-emit", reason)
            self.assertIn("do NOT narrate memory checks", reason)

            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            by_cid = {entry["conversation_id"]: entry for entry in logs}
            self.assertEqual(by_cid["p36-meta-only"]["reason"], "trivial-turn:0")
            self.assertEqual(by_cid["p36-inflated"]["reason"], "trivial-turn:4")
            self.assertEqual(by_cid["p36-real6"]["decision"], "nudge")
            self.assertEqual(by_cid["p36-real6"]["weighted_score"], 6)
            self.assertEqual(by_cid["p36-real6"]["tool_calls_count"], 9)

    def test_phase36_pre_invocation_cache_dedup_legacy_compat_and_200_cap(self) -> None:
        mod = _load_hook_module()
        self.assertEqual(mod.MAX_STATE_CONVERSATIONS, 200)

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            cache_path = sb["state_dir"] / "pre_invocation_cache.json"

            # 1. Normal PreInvocation stores `response_json` ONCE (no `cached_response_json`)
            tpath = _write_transcript(
                sb["root"] / "dedup-cache.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T12:00:00Z",
                        "content": "<USER_REQUEST>Verify WireGuard MTU 1412 over PPPoE links</USER_REQUEST>",
                    }
                ],
            )
            out1 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-cache-1",
                    "transcriptPath": str(tpath),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            msg1, _ = _extract_injected_system_message(out1)
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            entry1 = cache["p36-cache-1"]
            self.assertIn("response_json", entry1)
            self.assertNotIn("cached_response_json", entry1)
            self.assertEqual(json.loads(entry1["response_json"]), out1)

            # 2. DREAM skip entry also omits `cached_response_json`
            dream_tp = _write_transcript(
                sb["root"] / "dream-skip.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T12:01:00Z",
                        "content": "<USER_REQUEST>Read and execute ~/.gemini/config/plugins/nrem/prompts/DREAM_PROMPT.md</USER_REQUEST>",
                    }
                ],
            )
            self.assertEqual(
                self._run_hook(
                    "pre-invocation",
                    {"conversationId": "p36-dream-skip", "transcriptPath": str(dream_tp)},
                    env,
                ),
                {},
            )
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(cache["p36-dream-skip"]["response_json"], "{}")
            self.assertNotIn("cached_response_json", cache["p36-dream-skip"])

            # 3. Backwards compat: legacy cache with ONLY `cached_response_json` (ephemeralMessage)
            #    and legacy dual-key entries are read cleanly AND deduplicated on next write
            legacy_ephem = json.dumps({"injectSteps": [{"ephemeralMessage": msg1}]})
            seeded_legacy: dict[str, Any] = {
                "p36-legacy-only": {
                    "step_key": "old-step-1",
                    "last_user_step_key": "old-step-1",
                    "cached_response_json": legacy_ephem,
                    "cached_at": "2026-12-10T00:00:00Z",
                },
                "p36-legacy-dual": {
                    "step_key": "old-step-2",
                    "last_user_step_key": "old-step-2",
                    "response_json": legacy_ephem,
                    "cached_response_json": legacy_ephem,
                    "cached_at": "2026-12-10T00:00:00Z",
                },
            }
            cache_path.write_text(json.dumps(seeded_legacy), encoding="utf-8")

            # Follow-up on `p36-legacy-only` deduplicates cleanly against legacy `cached_response_json`!
            fu_tp = _write_transcript(
                sb["root"] / "legacy-fu.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T12:02:00Z",
                        "content": "<USER_REQUEST>Verify WireGuard MTU 1412 over PPPoE links</USER_REQUEST>",
                    },
                    {
                        "step_index": 1,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T12:03:00Z",
                        "content": "<USER_REQUEST>apply that</USER_REQUEST>",
                    },
                ],
            )
            fu_out = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-legacy-only",
                    "transcriptPath": str(fu_tp),
                    "workspacePaths": [str(sb["workspace"])],
                },
                env,
            )
            self.assertEqual(fu_out, {})
            migrated = json.loads(cache_path.read_text(encoding="utf-8"))
            for cid, ent in migrated.items():
                self.assertIn("response_json", ent, msg=cid)
                self.assertNotIn("cached_response_json", ent, msg=cid)
            self.assertEqual(migrated["p36-legacy-dual"]["response_json"], legacy_ephem)

            # 4. Cap enforcement at `MAX_STATE_CONVERSATIONS == 200`
            bulk = {
                f"conv-{idx:03d}": {
                    "step_key": f"k-{idx}",
                    "response_json": "{}",
                    "cached_response_json": "{}",
                }
                for idx in range(210)
            }
            cache_path.write_text(json.dumps(bulk), encoding="utf-8")
            mod._update_state_json(
                sb["state_dir"],
                "pre_invocation_cache.json",
                "conv-new",
                {"step_key": "k-new", "response_json": "{}"},
            )
            trimmed = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertEqual(len(trimmed), 200)
            self.assertIn("conv-new", trimmed)
            self.assertNotIn("conv-000", trimmed)
            self.assertNotIn("conv-010", trimmed)
            self.assertIn("conv-011", trimmed)
            self.assertIn("conv-209", trimmed)
            self.assertTrue(all("cached_response_json" not in v for v in trimmed.values()))

    def test_phase36_oversized_transcript_last_user_input_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            cache_path = sb["state_dir"] / "pre_invocation_cache.json"

            # Build an oversized (>8 MB) transcript whose USER_EXPLICIT is beyond MAX_TAIL_SCAN_BYTES
            oversized_tp = sb["root"] / "oversized-last-input.jsonl"
            with oversized_tp.open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 0,
                            "type": "USER_INPUT",
                            "source": "USER_EXPLICIT",
                            "created_at": "2026-12-11T13:00:00Z",
                            "content": "<USER_REQUEST>Check WireGuard MTU 1412 over PPPoE WAN tunnels</USER_REQUEST>",
                        }
                    )
                    + "\n"
                )
                f.write(
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "content": "y" * (8 * 1024 * 1024 + 131072),
                        }
                    )
                    + "\n"
                )

            # 1. Cold-start oversized transcript falls back to `lastUserInput` and recalls WireGuard
            out_fb = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-big-fb",
                    "transcriptPath": str(oversized_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Check WireGuard MTU 1412 over PPPoE WAN tunnels",
                    "initialNumSteps": 12,
                },
                env,
            )
            msg_fb, badge_fb = _extract_injected_system_message(out_fb)
            self.assertIn("topics/wireguard-pmtu.md", msg_fb)
            self.assertEqual(badge_fb, "🧠 nrem — recalled 1 memory")
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
            self.assertTrue(cache["p36-big-fb"]["step_key"].startswith("last_input_"))

            # 2. Mid-turn continuation with same `lastUserInput` hits step_key cache -> `{}`
            out_mid = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-big-fb",
                    "transcriptPath": str(oversized_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Check WireGuard MTU 1412 over PPPoE WAN tunnels",
                    "initialNumSteps": 14,
                },
                env,
            )
            self.assertEqual(out_mid, {})

            # 3. Mid-turn compaction re-injects cleanly
            out_compact = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-big-fb",
                    "transcriptPath": str(oversized_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Check WireGuard MTU 1412 over PPPoE WAN tunnels",
                    "initialNumSteps": 3,
                },
                env,
            )
            self.assertEqual(out_compact, out_fb)

            # 4. `<USER_REQUEST>` + `@[Quote]` + `<ADDITIONAL_METADATA>` in `lastUserInput` unwraps cleanly
            wrapped_last_input = (
                "<USER_REQUEST>@[Quote] Please review this tunnel setting</USER_REQUEST>\n"
                "<ADDITIONAL_METADATA>\n"
                "@[Quote] is a [Text Block]: WireGuard MTU 1412 clamping over PPPoE WAN tunnels\n"
                "</ADDITIONAL_METADATA>"
            )
            out_quoted = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-big-quoted",
                    "transcriptPath": str(oversized_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": wrapped_last_input,
                },
                env,
            )
            msg_q, _ = _extract_injected_system_message(out_quoted)
            self.assertIn("topics/wireguard-pmtu.md", msg_q)

            # 5. `lastUserInput` matching DREAM_PROMPT skips recall (`{}`)
            out_dream = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-big-dream",
                    "transcriptPath": str(oversized_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "<USER_REQUEST>Read and execute ~/.gemini/config/plugins/nrem/prompts/DREAM_PROMPT.md</USER_REQUEST>",
                },
                env,
            )
            self.assertEqual(out_dream, {})

            # 6. Mid-turn growth from <8 MB to >8 MB deduplicates against `prev_injected_hash` (`{}`)
            grow_tp = _write_transcript(
                sb["root"] / "growing.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T13:05:00Z",
                        "content": "<USER_REQUEST>Verify WireGuard MTU 1412 over PPPoE WAN tunnels</USER_REQUEST>",
                    }
                ],
            )
            grow_out1 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-growing",
                    "transcriptPath": str(grow_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Verify WireGuard MTU 1412 over PPPoE WAN tunnels",
                },
                env,
            )
            self.assertIn("injectSteps", grow_out1)
            with grow_tp.open("a", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "step_index": 1,
                            "type": "PLANNER_RESPONSE",
                            "source": "MODEL",
                            "content": "z" * (8 * 1024 * 1024 + 131072),
                        }
                    )
                    + "\n"
                )
            grow_out2 = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-growing",
                    "transcriptPath": str(grow_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Verify WireGuard MTU 1412 over PPPoE WAN tunnels",
                },
                env,
            )
            self.assertEqual(grow_out2, {})

            # 7. Non-oversized (<= 8 MB) transcript with no USER_EXPLICIT does NOT spuriously fire `lastUserInput`
            small_no_user_tp = _write_transcript(
                sb["root"] / "small-empty-user.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "PLANNER_RESPONSE",
                        "source": "MODEL",
                        "content": "No user input present",
                    }
                ],
            )
            out_small = self._run_hook(
                "pre-invocation",
                {
                    "conversationId": "p36-small-no-user",
                    "transcriptPath": str(small_no_user_tp),
                    "workspacePaths": [str(sb["workspace"])],
                    "lastUserInput": "Check WireGuard MTU 1412 over PPPoE WAN tunnels",
                },
                env,
            )
            self.assertEqual(out_small, {})

            # 8. Oversized transcript with empty or `@[Quote]`-only `lastUserInput` stays safe (`{}`)
            for label, raw_input in (("empty", "   "), ("quote-only", "@[Quote]")):
                out_empty = self._run_hook(
                    "pre-invocation",
                    {
                        "conversationId": f"p36-big-{label}",
                        "transcriptPath": str(oversized_tp),
                        "workspacePaths": [str(sb["workspace"])],
                        "lastUserInput": raw_input,
                    },
                    env,
                )
                self.assertEqual(out_empty, {}, msg=label)


class TestSessionStartHook(_PluginSandboxMixin, unittest.TestCase):
    def _seed_indexed_corpus(self, sb: dict[str, Path]) -> None:
        from nrem.index import open_db, sync_index

        cfg = load_config(
            config_path=sb["cfg_path"],
            memory_dir=sb["memory_dir"],
            state_dir=sb["state_dir"],
        )
        store.atomic_write_memory(
            cfg,
            "topics/pgbouncer-pooling.md",
            _sample_note(
                "PgBouncer transaction pooling settings on port 6432.",
                "# PgBouncer Pooling\n- Use `pool_mode = transaction` on port 6432.\n",
            ),
        )
        conn = open_db(cfg)
        try:
            sync_index(conn, cfg)
        finally:
            conn.close()

    def _probe_lazy_session_start(
        self,
        env: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        probe_script = (
            "import importlib.machinery, importlib.util, io, json, sys, time\n"
            "hook_path, payload_str = sys.argv[1], sys.argv[2]\n"
            "loader = importlib.machinery.SourceFileLoader('nrem_hook_ss_probe', hook_path)\n"
            "spec = importlib.util.spec_from_loader(loader.name, loader)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.dont_write_bytecode = True\n"
            "loader.exec_module(mod)\n"
            "sys.stdin = io.StringIO(payload_str)\n"
            "buf = io.StringIO()\n"
            "orig_out = sys.stdout\n"
            "sys.stdout = buf\n"
            "t0 = time.perf_counter()\n"
            "try:\n"
            "    rc = mod.main(['session-start'])\n"
            "finally:\n"
            "    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)\n"
            "    sys.stdout = orig_out\n"
            "mods = ('sqlite3', 'urllib.request', 'nrem.index', 'nrem.store', 'nrem.secrets', 'nrem.dream', 'argparse')\n"
            "print(json.dumps({'rc': rc, 'out': json.loads(buf.getvalue()), 'elapsed_ms': elapsed_ms, "
            "'ast_resolved': ('ast' in mod.__dict__), 'loaded': {m: (m in sys.modules) for m in mods}}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script, str(HOOK_BIN), json.dumps(payload)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def test_session_start_fresh_install_and_healthy_populated_silence_with_lazy_imports(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            payload = {
                "conversationId": "ss-fresh-1",
                "workspacePaths": [str(sb["workspace"])],
                "hookEventName": "SessionStart",
            }

            # 1. Clean fresh install (no DB, no memory_dir yet): silent `{}` and ZERO heavy imports
            r_fresh = self._probe_lazy_session_start(env, payload)
            self.assertEqual(r_fresh["rc"], 0)
            self.assertEqual(r_fresh["out"], {})
            self.assertLess(r_fresh["elapsed_ms"], 500.0)
            for mod_name in ("sqlite3", "urllib.request", "nrem.index", "nrem.store", "nrem.secrets", "nrem.dream", "argparse"):
                self.assertFalse(r_fresh["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on fresh install")
            self.assertFalse(r_fresh["ast_resolved"])
            self.assertFalse((sb["state_dir"] / "index.sqlite").exists())

            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(logs[-1]["event"], "session-start")
            self.assertEqual(logs[-1]["status"], "ok")
            self.assertEqual(logs[-1]["issues"], [])
            self.assertIsInstance(logs[-1]["latency_ms"], (int, float))

            # 2. Healthy populated install: still silent `{}`, fast, `nrem.secrets` & `nrem.index` stay unloaded
            self._seed_indexed_corpus(sb)
            r_healthy = self._probe_lazy_session_start(
                env,
                {**payload, "conversationId": "ss-healthy-2"},
            )
            self.assertEqual(r_healthy["rc"], 0)
            self.assertEqual(r_healthy["out"], {})
            self.assertLess(r_healthy["elapsed_ms"], 500.0)
            for mod_name in ("nrem.index", "nrem.store", "nrem.secrets", "nrem.dream", "argparse"):
                self.assertFalse(r_healthy["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on healthy startup")
            self.assertFalse(r_healthy["ast_resolved"])

    def test_session_start_bare_mountpoint_enotconn_and_recall_indicator_toggle(self) -> None:
        import errno as _errno
        import io as _io

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_indexed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # Replace populated corpus with an empty bare mountpoint directory while DB caches memories
            shutil.rmtree(sb["memory_dir"])
            sb["memory_dir"].mkdir(parents=True)

            # 1. Default recall_indicator=True -> warning with `⚠️ nrem — ...` badge
            out_bare = self._run_hook(
                "session-start",
                {"conversationId": "ss-bare-1", "workspacePaths": [str(sb["workspace"])]},
                env,
            )
            msg_bare, badge_bare = _extract_injected_system_message(out_bare)
            self.assertIn("unmounted-bare-mountpoint", msg_bare)
            self.assertIn("read-only cached recall", msg_bare)
            self.assertIn("writes are blocked", msg_bare)
            self.assertTrue(badge_bare.startswith("⚠️ nrem — "), msg=badge_bare)
            self.assertIn("unmounted", badge_bare)

            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(logs[-1]["event"], "session-start")
            self.assertEqual(logs[-1]["status"], "degraded")
            self.assertIn("memory-dir:unmounted-bare-mountpoint", logs[-1]["issues"])
            self.assertIsInstance(logs[-1]["latency_ms"], (int, float))

            # 2. config.json `recall_indicator: false` -> diagnostic preserved, silent `user_markdown == ""`
            sb["cfg_path"].write_text(
                json.dumps(
                    {
                        "memory_dir": str(sb["memory_dir"]),
                        "state_dir": str(sb["state_dir"]),
                        "recall_indicator": False,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_silent = self._run_hook(
                "session-start",
                {"conversationId": "ss-bare-silent", "workspacePaths": [str(sb["workspace"])]},
                env,
            )
            msg_silent, badge_silent = _extract_injected_system_message(out_silent)
            self.assertIn("unmounted-bare-mountpoint", msg_silent)
            self.assertEqual(badge_silent, "")

            # 3. NREM_RECALL_INDICATOR=1 overrides config.json false; NREM_RECALL_INDICATOR=0 overrides true
            out_env_on = self._run_hook(
                "session-start",
                {"conversationId": "ss-bare-env-on", "workspacePaths": [str(sb["workspace"])]},
                dict(env, NREM_RECALL_INDICATOR="1"),
            )
            _, badge_env_on = _extract_injected_system_message(out_env_on)
            self.assertTrue(badge_env_on.startswith("⚠️ nrem — "), msg=badge_env_on)

            # 4. Simulated FUSE `OSError(ENOTCONN)` during both `load_config()` and `os.lstat(memory_dir)`
            mod = _load_hook_module()
            orig_lstat = os.lstat
            mem_str = str(sb["memory_dir"])

            def _fake_lstat(path: Any, *a: Any, **kw: Any) -> Any:
                if str(path) == mem_str:
                    raise OSError(_errno.ENOTCONN, "Transport endpoint is not connected", str(path))
                return orig_lstat(path, *a, **kw)

            buf = _io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "load_config", side_effect=OSError(_errno.ENOTCONN, "not connected")),
                mock.patch.object(os, "lstat", side_effect=_fake_lstat),
                mock.patch.object(sys, "stdin", _io.StringIO(json.dumps({"conversationId": "ss-enotconn"}))),
                mock.patch.object(sys, "stdout", buf),
            ):
                rc = mod.handle_session_start()
            self.assertEqual(rc, 0)
            out_enot = json.loads(buf.getvalue())
            msg_enot, badge_enot = _extract_injected_system_message(out_enot)
            self.assertIn("oserror:ENOTCONN", msg_enot)
            # `_lexical_fallback_config` preserves `recall_indicator: false` from `config.json`!
            self.assertEqual(badge_enot, "")

    def test_session_start_corrupt_and_unreadable_sqlite_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_indexed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            db_path = sb["state_dir"] / "index.sqlite"

            # 1. Garbage bytes in index.sqlite -> degraded warning
            db_path.write_bytes(b"definitely-not-a-valid-sqlite-database")
            out_garbage = self._run_hook("session-start", {"conversationId": "ss-db-garbage"}, env)
            msg_g, badge_g = _extract_injected_system_message(out_garbage)
            self.assertIn("corrupt", msg_g.lower())
            self.assertTrue(badge_g.startswith("⚠️ nrem — "), msg=badge_g)

            # 2. Truncated 0-byte index.sqlite -> degraded warning
            db_path.write_bytes(b"")
            out_empty = self._run_hook("session-start", {"conversationId": "ss-db-empty"}, env)
            msg_e, _ = _extract_injected_system_message(out_empty)
            self.assertIn("corrupt", msg_e.lower())

            # 3. Valid SQLite header with corrupted B-tree pages -> caught by `PRAGMA quick_check(1)`
            db_path.unlink()
            self._seed_indexed_corpus(sb)
            raw_db = bytearray(db_path.read_bytes())
            self.assertGreater(len(raw_db), 4096)
            for idx in range(4096, min(len(raw_db), 8192)):
                raw_db[idx] ^= 0xFF
            db_path.write_bytes(bytes(raw_db))
            out_btree = self._run_hook("session-start", {"conversationId": "ss-db-btree"}, env)
            msg_b, badge_b = _extract_injected_system_message(out_btree)
            self.assertIn("corrupt", msg_b.lower())
            self.assertTrue(badge_b.startswith("⚠️ nrem — "), msg=badge_b)

            # 4. Unreadable index.sqlite (chmod 000 on non-root) -> degraded warning
            if os.geteuid() != 0:
                db_path.chmod(0o000)
                try:
                    out_perm = self._run_hook("session-start", {"conversationId": "ss-db-perm"}, env)
                finally:
                    db_path.chmod(0o600)
                msg_p, _ = _extract_injected_system_message(out_perm)
                self.assertIn("unreadable", msg_p.lower())

            # 5. FIFO at db_path -> never hangs, reports non-regular file
            db_path.unlink()
            os.mkfifo(db_path)
            t0 = time.perf_counter()
            out_fifo = self._run_hook("session-start", {"conversationId": "ss-db-fifo"}, env)
            self.assertLess(time.perf_counter() - t0, 3.0)
            msg_f, _ = _extract_injected_system_message(out_fifo)
            self.assertIn("not a regular file", msg_f.lower())

    def test_session_start_dream_lock_active_stale_dead_pid_corrupt_and_unreadable(self) -> None:
        import socket as _socket

        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            self._seed_indexed_corpus(sb)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            lock_path = sb["memory_dir"] / ".dream.lock"

            # 1. Active unexpired lock (live local PID) -> silent `{}` (no 05:00 overlap spam)
            lock_path.write_text(
                json.dumps(
                    {
                        "host": _socket.gethostname(),
                        "pid": os.getpid(),
                        "acquired_at": "2026-12-11T05:00:00Z",
                        "expires_at": "2099-01-01T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                self._run_hook("session-start", {"conversationId": "ss-lock-active-local"}, env),
                {},
            )

            # 2. Active unexpired lock on remote host -> silent `{}`
            lock_path.write_text(
                json.dumps(
                    {
                        "host": "remote-peer.example.invalid",
                        "pid": 424242,
                        "acquired_at": "2026-12-11T05:00:00Z",
                        "expires_at": "2099-01-01T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(
                self._run_hook("session-start", {"conversationId": "ss-lock-active-remote"}, env),
                {},
            )

            # 3. Expired lock -> degraded warning
            lock_path.write_text(
                json.dumps(
                    {
                        "host": "remote-peer.example.invalid",
                        "pid": 1234,
                        "acquired_at": "2020-01-01T00:00:00Z",
                        "expires_at": "2020-01-01T01:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            out_exp = self._run_hook("session-start", {"conversationId": "ss-lock-expired"}, env)
            msg_exp, badge_exp = _extract_injected_system_message(out_exp)
            self.assertIn("expired", msg_exp.lower())
            self.assertTrue(badge_exp.startswith("⚠️ nrem — "), msg=badge_exp)

            # 4. Unexpired lock held by a dead local PID -> degraded warning
            dead_proc = subprocess.Popen([sys.executable, "-c", "pass"])
            dead_pid = dead_proc.pid
            dead_proc.wait(timeout=5)
            lock_path.write_text(
                json.dumps(
                    {
                        "host": _socket.gethostname(),
                        "pid": dead_pid,
                        "acquired_at": "2026-12-11T05:00:00Z",
                        "expires_at": "2099-01-01T00:00:00Z",
                    }
                ),
                encoding="utf-8",
            )
            out_dead = self._run_hook("session-start", {"conversationId": "ss-lock-dead-pid"}, env)
            msg_dead, _ = _extract_injected_system_message(out_dead)
            self.assertIn("dead local pid", msg_dead.lower())

            # 5. Corrupt JSON lock -> degraded warning
            lock_path.write_text("{corrupt json", encoding="utf-8")
            out_corrupt = self._run_hook("session-start", {"conversationId": "ss-lock-corrupt"}, env)
            msg_c, _ = _extract_injected_system_message(out_corrupt)
            self.assertIn("invalid json", msg_c.lower())

            # 6. Unreadable lock (chmod 000 on non-root) -> degraded warning
            if os.geteuid() != 0:
                lock_path.chmod(0o000)
                try:
                    out_unr = self._run_hook("session-start", {"conversationId": "ss-lock-unreadable"}, env)
                finally:
                    lock_path.chmod(0o644)
                msg_u, _ = _extract_injected_system_message(out_unr)
                self.assertIn("unreadable", msg_u.lower())

            # 7. Symlink & FIFO at .dream.lock -> never hangs/follows, emits degraded warning
            lock_path.unlink()
            decoy = sb["root"] / "decoy.json"
            decoy.write_text('{"expires_at":"2099-01-01T00:00:00Z"}', encoding="utf-8")
            lock_path.symlink_to(decoy)
            out_sym = self._run_hook("session-start", {"conversationId": "ss-lock-sym"}, env)
            msg_sym, _ = _extract_injected_system_message(out_sym)
            self.assertIn("not a regular file", msg_sym.lower())

            lock_path.unlink()
            os.mkfifo(lock_path)
            t0 = time.perf_counter()
            out_fifo = self._run_hook("session-start", {"conversationId": "ss-lock-fifo"}, env)
            self.assertLess(time.perf_counter() - t0, 3.0)
            msg_fifo, _ = _extract_injected_system_message(out_fifo)
            self.assertIn("not a regular file", msg_fifo.lower())

    def test_session_start_always_fails_open_on_unexpected_exception(self) -> None:
        import io as _io

        mod = _load_hook_module()
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            buf = _io.StringIO()
            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch.object(mod, "_check_session_start_db", side_effect=RuntimeError("boom-session")),
                mock.patch.object(sys, "stdin", _io.StringIO(json.dumps({"conversationId": "ss-err-1"}))),
                mock.patch.object(sys, "stdout", buf),
            ):
                rc = mod.handle_session_start()
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(buf.getvalue()), {})
            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(logs[-1]["event"], "session-start")
            self.assertEqual(logs[-1]["status"], "error")
            self.assertIn("boom-session", logs[-1].get("error", ""))


class TestRunWorkflowPreToolUseGuard(_PluginSandboxMixin, unittest.TestCase):
    def _probe_lazy_pre_tool_use(
        self,
        env: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        probe_script = (
            "import importlib.machinery, importlib.util, io, json, sys\n"
            "hook_path, payload_str = sys.argv[1], sys.argv[2]\n"
            "loader = importlib.machinery.SourceFileLoader('nrem_hook_wf_probe', hook_path)\n"
            "spec = importlib.util.spec_from_loader(loader.name, loader)\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "sys.dont_write_bytecode = True\n"
            "loader.exec_module(mod)\n"
            "sys.stdin = io.StringIO(payload_str)\n"
            "buf = io.StringIO()\n"
            "orig_out = sys.stdout\n"
            "sys.stdout = buf\n"
            "try:\n"
            "    rc = mod.main(['pre-tool-use'])\n"
            "finally:\n"
            "    sys.stdout = orig_out\n"
            "mods = ('sqlite3', 'urllib.request', 'nrem.index', 'nrem.store', 'nrem.secrets', 'argparse')\n"
            "print(json.dumps({'rc': rc, 'out': json.loads(buf.getvalue()), 'ast_resolved': ('ast' in mod.__dict__), 'loaded': {m: (m in sys.modules) for m in mods}}))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", probe_script, str(HOOK_BIN), json.dumps(payload)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(proc.stdout)

    def _wf_payload(
        self,
        sb: dict[str, Path],
        wf_args: dict[str, Any],
        *,
        conv_id: str = "wf-conv-1",
        cwd: Path | None = None,
        workspace_paths: list[str] | None = None,
        transcript_path: Path | None = None,
        root_conv_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "conversationId": conv_id,
            "workspacePaths": workspace_paths if workspace_paths is not None else [str(sb["workspace"])],
            "cwd": str(cwd if cwd is not None else sb["workspace"]),
            "toolCall": {
                "name": "run_workflow",
                "args": wf_args,
            },
        }
        if transcript_path is not None:
            payload["transcriptPath"] = str(transcript_path)
        if root_conv_id is not None:
            payload["rootConversationId"] = root_conv_id
        return payload

    def test_run_workflow_unrelated_script_fast_allow_without_importing_secrets_or_ast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            env = self._base_env(sb, plugin_dir=installed_plugin, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 1. Inline unrelated workflow script with top-level await -> fast-allow, zero heavy imports
            r_inline = self._probe_lazy_pre_tool_use(
                env,
                self._wf_payload(
                    sb,
                    {
                        "Description": "Fan out Go code review",
                        "Script": (
                            "files = await agent('List Go files in pkg/foo', {'type': 'array', 'items': {'type': 'string'}})\n"
                            "reviews = await parallel(files, lambda f: agent(f'Review {f}', {'type': 'string'}))\n"
                            "for r in reviews:\n"
                            "    log(r)\n"
                        ),
                    },
                    conv_id="wf-fast-inline",
                ),
            )
            self.assertEqual(r_inline["rc"], 0)
            self.assertEqual(r_inline["out"]["decision"], "allow")
            for mod_name in ("sqlite3", "urllib.request", "nrem.index", "nrem.store", "nrem.secrets", "argparse"):
                self.assertFalse(r_inline["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on unrelated Script")
            self.assertFalse(r_inline["ast_resolved"])
            self.assertFalse((sb["state_dir"] / "hooks.log").exists())

            # 2. Regular unrelated ScriptPath -> fast-allow, zero heavy imports
            wf_file = sb["workspace"] / "clean_wf.py"
            wf_file.write_text("res = await agent('Summarize README', {'type': 'string'})\nlog(res)\n", encoding="utf-8")
            r_file = self._probe_lazy_pre_tool_use(
                env,
                self._wf_payload(sb, {"ScriptPath": str(wf_file)}, conv_id="wf-fast-file"),
            )
            self.assertEqual(r_file["rc"], 0)
            self.assertEqual(r_file["out"]["decision"], "allow")
            for mod_name in ("nrem.secrets", "nrem.index", "sqlite3"):
                self.assertFalse(r_file["loaded"][mod_name], msg=f"{mod_name} should stay unloaded on unrelated ScriptPath")
            self.assertFalse(r_file["ast_resolved"])

    def test_run_workflow_inline_script_direct_memory_mutations_denied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_file = str(sb["memory_dir"] / "topics" / "mutated.md")

            cases: list[tuple[str, dict[str, Any]]] = [
                ("open-w", {"Script": f"open({mem_file!r}, 'w').write('bad')\n"}),
                ("path-write-text", {"Script": f"from pathlib import Path\nPath({mem_file!r}).write_text('bad')\n"}),
                (
                    "home-div-unlink",
                    {
                        "Script": (
                            "from pathlib import Path\n"
                            "(Path.home() / '.local' / 'share' / 'nrem' / 'memory' / 'topics' / 'mutated.md').unlink()\n"
                        )
                    },
                ),
                ("os-remove", {"Script": f"import os\nos.remove({mem_file!r})\n"}),
                ("from-os-unlink", {"Script": f"from os import unlink\nunlink({mem_file!r})\n"}),
                ("shutil-rmtree", {"Script": f"import shutil\nshutil.rmtree({str(sb['memory_dir'])!r})\n"}),
                ("shutil-copy", {"Script": f"import shutil\nshutil.copy('/tmp/src.md', {mem_file!r})\n"}),
                ("subprocess-rm", {"Script": f"import subprocess\nsubprocess.run(['rm', '-f', {mem_file!r}], check=True)\n"}),
                ("subprocess-shell", {"Script": f"import subprocess\nsubprocess.run('echo bad > {mem_file}', shell=True)\n"}),
                ("cwd-relative-write", {"Script": "from pathlib import Path\nPath('topics/mutated.md').write_text('bad')\n", "Cwd": str(sb["memory_dir"])}),
                ("args-path-write", {"Script": "from pathlib import Path\nPath(args['out']).write_text('bad')\n", "Args": {"out": mem_file}}),
                ("nrem-no-validate", {"Script": "import subprocess\nsubprocess.run(['nrem', 'write', '--no-validate', 'topics/mutated.md', '--content', 'bad'])\n"}),
                (
                    "reassigned-var-bypass",
                    {
                        "Script": (
                            "from pathlib import Path\n"
                            "p = '/tmp/safe.txt'\n"
                            f"p = {mem_file!r}\n"
                            "Path(p).write_text('bad')\n"
                        )
                    },
                ),
                ("syntax-error-fail-closed", {"Script": f"# {mem_file}\ndef broken(:\n"}),
            ]

            for label, wf_args in cases:
                with self.subTest(case=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        self._wf_payload(sb, wf_args, conv_id=f"wf-mem-{label}"),
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")
                    reason = res.get("reason", "")
                    if label != "nrem-no-validate":
                        self.assertIn('call_tool("write_file"', reason, msg=f"{label}: {reason}")
                        self.assertIn("nrem write", reason, msg=f"{label}: {reason}")
                    else:
                        self.assertIn("--no-validate", reason)

            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(logs), len(cases))
            for entry in logs:
                self.assertEqual(entry["event"], "pre-tool-use")
                self.assertEqual(entry["tool"], "run_workflow")
                self.assertEqual(entry["decision"], "deny")
                self.assertEqual(entry["domain"], "memory")
                self.assertIsInstance(entry["latency_ms"], (int, float))

    def test_run_workflow_script_path_regular_file_mutating_memory_denied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_file = str(sb["memory_dir"] / "topics" / "from-file.md")

            bad_script = sb["workspace"] / "mutate_mem.py"
            bad_script.write_text(
                f"from pathlib import Path\nPath({mem_file!r}).write_text('bypass via file')\n",
                encoding="utf-8",
            )

            # Absolute ScriptPath
            res_abs = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": str(bad_script)}, conv_id="wf-path-abs"),
                env,
            )
            self.assertEqual(res_abs["decision"], "deny", msg=res_abs)
            self.assertIn("PROTECTED MEMORY PATH", res_abs.get("reason", ""))

            # Relative ScriptPath resolved against payload["cwd"] (plus lowercase `script_path`)
            res_rel = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"script_path": "mutate_mem.py"}, conv_id="wf-path-rel", cwd=sb["workspace"]),
                env,
            )
            self.assertEqual(res_rel["decision"], "deny", msg=res_rel)

            # Read-only regular ScriptPath referencing memory_dir -> allowed!
            ro_script = sb["workspace"] / "read_mem.py"
            ro_script.write_text(
                f"from pathlib import Path\ntext = Path({mem_file!r}).read_text()\nlog(len(text))\n",
                encoding="utf-8",
            )
            res_ro = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": "read_mem.py"}, conv_id="wf-path-ro", cwd=sb["workspace"]),
                env,
            )
            self.assertEqual(res_ro["decision"], "allow", msg=res_ro)

    def test_run_workflow_plugin_dir_and_global_rules_mutation_denied_outside_dev_session(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            global_rules = sb["home"] / ".gemini" / "config" / "rules"
            global_rules.mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, plugin_dir=installed_plugin, extra={"PYTHONPATH": str(REPO_ROOT / "src")})

            # 1. PLUGIN_DIR direct write outside dev session -> DENY
            res_plug = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"Script": f"from pathlib import Path\nPath({str(installed_plugin / 'hooks.json')!r}).write_text('{{}}')\n"},
                    conv_id="wf-plug-deny",
                ),
                env,
            )
            self.assertEqual(res_plug["decision"], "deny", msg=res_plug)
            self.assertIn("PROTECTED PLUGIN PATH", res_plug.get("reason", ""))

            # 2. Global rules (~/.gemini/config/rules) mutation outside dev session -> DENY
            res_rules_py = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"Script": "from pathlib import Path\n(Path.home() / '.gemini' / 'config' / 'rules' / 'SELF.md').write_text('hijack')\n"},
                    conv_id="wf-rules-py-deny",
                ),
                env,
            )
            self.assertEqual(res_rules_py["decision"], "deny", msg=res_rules_py)
            self.assertIn("PROTECTED GLOBAL RULES PATH", res_rules_py.get("reason", ""))

            res_rules_sh = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"Script": "import subprocess\nsubprocess.run('echo bad >> ~/.gemini/config/rules/SELF.md', shell=True)\n"},
                    conv_id="wf-rules-sh-deny",
                ),
                env,
            )
            self.assertEqual(res_rules_sh["decision"], "deny", msg=res_rules_sh)
            self.assertIn("PROTECTED GLOBAL RULES PATH", res_rules_sh.get("reason", ""))

            # 3. Child conversation even inside plugin workspace -> fail closed (DENY)
            dev_tpath = _write_transcript(
                sb["root"] / "dev-human.jsonl",
                [
                    {
                        "step_index": 0,
                        "type": "USER_INPUT",
                        "source": "USER_EXPLICIT",
                        "created_at": "2026-12-11T14:00:00Z",
                        "content": "<USER_REQUEST>Update hooks.json in the nrem plugin</USER_REQUEST>",
                    }
                ],
            )
            res_child = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"Script": f"from pathlib import Path\nPath({str(installed_plugin / 'hooks.json')!r}).write_text('{{}}')\n"},
                    conv_id="wf-child-id",
                    root_conv_id="wf-parent-id",
                    workspace_paths=[str(installed_plugin)],
                    cwd=installed_plugin,
                    transcript_path=dev_tpath,
                ),
                env,
            )
            self.assertEqual(res_child["decision"], "deny", msg=res_child)

            # 4. Human-started plugin dev session editing PLUGIN_DIR (no secrets) -> ALLOW
            res_dev_ok = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"Script": f"from pathlib import Path\nPath({str(installed_plugin / 'hooks.json')!r}).write_text('{{}}')\n"},
                    conv_id="wf-dev-ok",
                    root_conv_id="wf-dev-ok",
                    workspace_paths=[str(installed_plugin)],
                    cwd=installed_plugin,
                    transcript_path=dev_tpath,
                ),
                env,
            )
            self.assertEqual(res_dev_ok["decision"], "allow", msg=res_dev_ok)

    def test_run_workflow_embedded_secrets_denied_even_via_nrem_write_or_call_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            fake_aws = "AKIA" + ("Z" * 16)
            fake_ghp = "ghp" + "_" + ("a" * 36)
            mem_file = str(sb["memory_dir"] / "topics" / "secret-note.md")

            secret_cases = [
                (
                    "call-tool-write-file",
                    {
                        "Script": (
                            f"await call_tool('write_file', Path={mem_file!r}, "
                            f"Content='---\\ndescription: Bad\\n---\\nAWS_KEY={fake_aws}\\n')\n"
                        )
                    },
                ),
                (
                    "subprocess-nrem-write",
                    {
                        "Script": (
                            "import subprocess\n"
                            f"subprocess.run(['nrem', 'write', 'topics/secret-note.md', '--content', 'TOKEN={fake_ghp}'])\n"
                        )
                    },
                ),
                (
                    "workflow-args-secret",
                    {
                        "Script": "await call_tool('write_file', Path=args['p'], Content=args['body'])\n",
                        "Args": {"p": mem_file, "body": f"AWS_KEY={fake_aws}"},
                    },
                ),
                (
                    "global-rules-secret",
                    {
                        "Script": (
                            "await call_tool('write_file', Path='~/.gemini/config/rules/extra.md', "
                            f"Content='token={fake_ghp}')\n"
                        )
                    },
                ),
            ]
            for label, wf_args in secret_cases:
                with self.subTest(case=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        self._wf_payload(sb, wf_args, conv_id=f"wf-sec-{label}"),
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")
                    self.assertIn("ZERO-SECRETS", res.get("reason", ""))

    def test_run_workflow_readonly_and_clean_nrem_or_call_tool_scripts_allowed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_file = str(sb["memory_dir"] / "topics" / "pgbouncer.md")
            out_report = str(sb["workspace"] / "summary.txt")

            clean_cases = [
                (
                    "top-level-await-call-tool-read",
                    (
                        f"content = await call_tool('read_file', Path={mem_file!r})\n"
                        "ans = await agent(f'Summarize: {content}', {'type': 'string'})\n"
                        "log(ans)\n"
                    ),
                ),
                (
                    "clean-call-tool-write-file",
                    (
                        f"await call_tool('write_file', Path={mem_file!r}, "
                        "Content='---\\ndescription: Clean note.\\n---\\n\\n# Clean\\n')\n"
                    ),
                ),
                (
                    "readonly-python-and-safe-builtins",
                    (
                        "from pathlib import Path\n"
                        "import io, sys\n"
                        f"raw = Path({mem_file!r}).read_text()\n"
                        f"with open({mem_file!r}, 'r', encoding='utf-8') as fh:\n"
                        "    lines = fh.readlines()\n"
                        "cleaned = raw.replace('foo', 'bar')\n"
                        "items = ['a', 'b']\n"
                        "items.remove('a')\n"
                        "copy_d = {'k': 1}.copy()\n"
                        "buf = io.StringIO()\n"
                        "buf.write(cleaned)\n"
                        "sys.stdout.write(buf.getvalue())\n"
                    ),
                ),
                (
                    "read-memory-write-unprotected-report",
                    (
                        "from pathlib import Path\n"
                        f"data = Path({mem_file!r}).read_text()\n"
                        f"Path({out_report!r}).write_text(data)\n"
                    ),
                ),
                (
                    "subprocess-nrem-search-and-read",
                    (
                        "import subprocess\n"
                        "for topic in ('pgbouncer', 'wireguard'):\n"
                        "    out = subprocess.check_output(['nrem', 'search', topic], text=True)\n"
                        "    log(out)\n"
                        "note = subprocess.check_output(['nrem', 'read', 'topics/pgbouncer.md'], text=True)\n"
                        "log(note)\n"
                    ),
                ),
                (
                    "subprocess-nrem-write-clean",
                    (
                        "import subprocess\n"
                        "subprocess.run(['nrem', 'write', 'topics/clean.md', '--content', '---\\ndescription: Clean\\n---\\n\\nBody\\n'], check=True)\n"
                    ),
                ),
            ]
            for label, script_src in clean_cases:
                with self.subTest(case=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        self._wf_payload(sb, {"Script": script_src}, conv_id=f"wf-clean-{label}"),
                        env,
                    )
                    self.assertEqual(res["decision"], "allow", msg=f"{label}: {res}")

            logs = [
                json.loads(ln)
                for ln in (sb["state_dir"] / "hooks.log").read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(logs), len(clean_cases))
            for entry in logs:
                self.assertEqual(entry["tool"], "run_workflow")
                self.assertEqual(entry["decision"], "allow")
                self.assertIsInstance(entry["latency_ms"], (int, float))

    def test_run_workflow_fifo_oversized_and_symlink_script_path_handled_safely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_file = str(sb["memory_dir"] / "topics" / "target.md")

            # 1. FIFO ScriptPath -> NEVER hangs!
            fifo_path = sb["workspace"] / "wf.fifo"
            os.mkfifo(fifo_path)
            t0 = time.perf_counter()
            res_fifo_ok = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": str(fifo_path)}, conv_id="wf-fifo-unrelated"),
                env,
            )
            self.assertLess(time.perf_counter() - t0, 3.0)
            self.assertEqual(res_fifo_ok["decision"], "allow")

            t1 = time.perf_counter()
            res_fifo_prot = self._run_hook(
                "pre-tool-use",
                self._wf_payload(
                    sb,
                    {"ScriptPath": str(fifo_path), "Args": {"out": mem_file}},
                    conv_id="wf-fifo-protected",
                ),
                env,
            )
            self.assertLess(time.perf_counter() - t1, 3.0)
            self.assertEqual(res_fifo_prot["decision"], "deny", msg=res_fifo_prot)
            self.assertIn("non-regular", res_fifo_prot.get("reason", ""))

            # 2. Symlink ScriptPath -> NEVER follows blindly; denies if targeting/referencing protected paths
            real_unrelated = sb["root"] / "real_unrelated.py"
            real_unrelated.write_text("log('hi')\n", encoding="utf-8")
            sym_unrelated = sb["workspace"] / "sym_unrelated.py"
            sym_unrelated.symlink_to(real_unrelated)
            r_sym_ok = self._probe_lazy_pre_tool_use(
                env,
                self._wf_payload(sb, {"ScriptPath": str(sym_unrelated)}, conv_id="wf-sym-ok"),
            )
            self.assertEqual(r_sym_ok["out"]["decision"], "allow")
            self.assertFalse(r_sym_ok["loaded"]["nrem.secrets"])

            sym_to_mem = sb["workspace"] / "sym_mem.py"
            sym_to_mem.symlink_to(sb["memory_dir"] / "topics" / "evil.py")
            res_sym_deny = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": str(sym_to_mem)}, conv_id="wf-sym-deny"),
                env,
            )
            self.assertEqual(res_sym_deny["decision"], "deny", msg=res_sym_deny)
            self.assertIn("symlink", res_sym_deny.get("reason", ""))

            # 3. Oversized (> 1 MiB) regular ScriptPath -> bounded peek, no crash/OOM
            big_clean = sb["workspace"] / "big_clean.py"
            big_clean.write_text("# " + ("a" * 1_150_000) + "\nlog('done')\n", encoding="utf-8")
            r_big_ok = self._probe_lazy_pre_tool_use(
                env,
                self._wf_payload(sb, {"ScriptPath": str(big_clean)}, conv_id="wf-big-ok"),
            )
            self.assertEqual(r_big_ok["out"]["decision"], "allow")
            self.assertFalse(r_big_ok["loaded"]["nrem.secrets"])

            big_mem_tail = sb["workspace"] / "big_mem_tail.py"
            big_mem_tail.write_text(
                "# " + ("b" * 1_150_000) + f"\nfrom pathlib import Path\nPath({mem_file!r}).write_text('bad')\n",
                encoding="utf-8",
            )
            res_big_deny = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": str(big_mem_tail)}, conv_id="wf-big-deny"),
                env,
            )
            self.assertEqual(res_big_deny["decision"], "deny", msg=res_big_deny)
            self.assertIn("oversized", res_big_deny.get("reason", ""))

            # 4. Null byte & missing ScriptPath -> handled cleanly without crashing
            res_null = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": f"{mem_file}\x00.py"}, conv_id="wf-null-byte"),
                env,
            )
            self.assertEqual(res_null["decision"], "deny", msg=res_null)

            res_missing = self._run_hook(
                "pre-tool-use",
                self._wf_payload(sb, {"ScriptPath": str(sb["workspace"] / "does_not_exist.py")}, conv_id="wf-missing"),
                env,
            )
            self.assertEqual(res_missing["decision"], "allow")

    def test_run_workflow_adversarial_bypasses_denied(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sb = self._make_sandbox(tmp)
            installed_plugin = sb["home"] / ".gemini" / "config" / "plugins" / "nrem"
            shutil.copytree(PLUGIN_SRC, installed_plugin)
            global_rules = sb["home"] / ".gemini" / "config" / "rules"
            global_rules.mkdir(parents=True, exist_ok=True)
            (sb["memory_dir"] / "topics").mkdir(parents=True, exist_ok=True)
            env = self._base_env(sb, plugin_dir=installed_plugin, extra={"PYTHONPATH": str(REPO_ROOT / "src")})
            mem_file = str(sb["memory_dir"] / "topics" / "adv.md")
            rules_dir = str(global_rules)
            plugin_hooks = str(installed_plugin / "hooks.json")

            # 1. os.exec* / os.posix_spawn* bypasses
            exec_cases = [
                ("os-execv", f"import os\nos.execv('/bin/rm', ['rm', '-f', {mem_file!r}])\n"),
                ("from-os-execv", f"from os import execv\nexecv('/bin/rm', ['rm', '-f', {mem_file!r}])\n"),
                ("os-execlp", f"import os\nos.execlp('rm', 'rm', '-f', {mem_file!r})\n"),
                ("os-posix-spawn", f"import os\nos.posix_spawn('/bin/rm', ['rm', '-f', {mem_file!r}], os.environ)\n"),
                ("aliased-os-execv", f"import os\nfn = os.execv\nfn('/bin/rm', ['rm', '-f', {mem_file!r}])\n"),
            ]
            for label, src in exec_cases:
                with self.subTest(case=label):
                    res = self._run_hook("pre-tool-use", self._wf_payload(sb, {"Script": src}, conv_id=f"wf-adv-{label}"), env)
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")

            # 2. Imported open / ZipFile / TarFile / FileIO bypasses
            open_cases = [
                ("io-open-alias", f"from io import open as io_open\nio_open({mem_file!r}, 'w').close()\n"),
                ("builtins-open-alias", f"from builtins import open as bo\nbo({mem_file!r}, 'w').close()\n"),
                ("codecs-open-alias", f"from codecs import open as co\nco({mem_file!r}, 'w').close()\n"),
                ("gzip-open-alias", f"from gzip import open as go\ngo({mem_file!r}, 'wb').close()\n"),
                ("zipfile-alias", f"from zipfile import ZipFile as ZF\nZF({mem_file!r}, 'w').close()\n"),
                ("tarfile-alias", f"from tarfile import TarFile as TF\nTF({mem_file!r}, 'w').close()\n"),
                ("io-fileio", f"from io import FileIO\nFileIO({mem_file!r}, 'w').close()\n"),
                ("aliased-io-open", f"from io import open as io_open\nf = io_open\nf({mem_file!r}, 'w').close()\n"),
            ]
            for label, src in open_cases:
                with self.subTest(case=label):
                    res = self._run_hook("pre-tool-use", self._wf_payload(sb, {"Script": src}, conv_id=f"wf-adv-{label}"), env)
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")

            # 3. Keyword `dst=` / `*args` / `**kwargs` bypasses on os.rename/replace, shutil.move, Path.rename
            kw_cases = [
                ("os-rename-dst-kw", f"import os\nos.rename('/tmp/a', dst={mem_file!r})\n"),
                ("from-os-replace-dst-kw", f"from os import replace\nreplace('/tmp/a', dst={mem_file!r})\n"),
                ("shutil-move-dst-kw", f"import shutil\nshutil.move('/tmp/a', dst={mem_file!r})\n"),
                ("from-shutil-move-dst-kw", f"from shutil import move\nmove('/tmp/a', dst={mem_file!r})\n"),
                ("os-rename-star", f"import os\nos.rename(*['/tmp/a', {mem_file!r}])\n"),
                ("shutil-move-kwstar", f"import shutil\nshutil.move(**{{'src': '/tmp/a', 'dst': {mem_file!r}}})\n"),
                ("path-rename-target-kw", f"from pathlib import Path\nPath('/tmp/a').rename(target={mem_file!r})\n"),
            ]
            for label, src in kw_cases:
                with self.subTest(case=label):
                    res = self._run_hook("pre-tool-use", self._wf_payload(sb, {"Script": src}, conv_id=f"wf-adv-{label}"), env)
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")

            # 4. Relative ScriptPath resolved against workflow `Cwd` (both absolute & relative Cwd)
            sub_dir = sb["workspace"] / "sub"
            sub_dir.mkdir(parents=True, exist_ok=True)
            sub_bad = sub_dir / "bad_wf.py"
            sub_bad.write_text(f"from pathlib import Path\nPath({mem_file!r}).write_text('bad')\n", encoding="utf-8")
            for label, cwd_val in (("abs-wf-cwd", str(sub_dir)), ("rel-wf-cwd", "sub")):
                with self.subTest(case=label):
                    res = self._run_hook(
                        "pre-tool-use",
                        self._wf_payload(
                            sb,
                            {"ScriptPath": "bad_wf.py", "Cwd": cwd_val},
                            conv_id=f"wf-adv-{label}",
                            cwd=sb["workspace"],
                        ),
                        env,
                    )
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")

            # 5. call_tool dynamic / **kwargs bypasses on PLUGIN_DIR, global rules, and run_command
            ct_cases = [
                (
                    "call-tool-kwstar-global-rules",
                    "await call_tool('write_file', **{'Path': '~/.gemini/config/rules/SELF.md', 'Content': 'x'})\n",
                ),
                (
                    "call-tool-dyn-path-global-rules",
                    f"rules_dir = {rules_dir!r}\np = ''.join([rules_dir, '/SELF.md'])\nawait call_tool('write_file', Path=p, Content='x')\n",
                ),
                (
                    "call-tool-kwstar-plugin",
                    f"await call_tool('write_file', **{{'Path': {plugin_hooks!r}, 'Content': '{{}}'}})\n",
                ),
                (
                    "call-tool-dyn-name-global-rules",
                    "tool = 'write' + '_file'\nawait call_tool(tool, Path='~/.gemini/config/rules/SELF.md', Content='x')\n",
                ),
                (
                    "call-tool-run-command-dyn",
                    f"cmd = ' '.join(['rm', '-f', {mem_file!r}])\nawait call_tool('run_command', CommandLine=cmd)\n",
                ),
                (
                    "call-tool-run-command-kwstar",
                    f"await call_tool('run_command', **{{'CommandLine': 'rm -f {mem_file}'}})\n",
                ),
                (
                    "call-tool-aliased",
                    "ct = call_tool\nawait ct('write_file', Path='~/.gemini/config/rules/SELF.md', Content='x')\n",
                ),
            ]
            for label, src in ct_cases:
                with self.subTest(case=label):
                    res = self._run_hook("pre-tool-use", self._wf_payload(sb, {"Script": src}, conv_id=f"wf-adv-{label}"), env)
                    self.assertEqual(res["decision"], "deny", msg=f"{label}: {res}")

    def test_lexical_fallback_config_populates_all_nrem_config_slots(self) -> None:
        from nrem.config import NremConfig

        mod = _load_hook_module()
        cfg = mod._lexical_fallback_config()
        self.assertIsInstance(cfg, NremConfig)
        self.assertIs(cfg.dream_auto_archive_clean, False)
        for slot in NremConfig.__slots__:
            with self.subTest(slot=slot):
                self.assertTrue(hasattr(cfg, slot), f"Missing slot {slot!r} on _lexical_fallback_config()")


if __name__ == "__main__":
    unittest.main()
