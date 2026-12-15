"""Tests for the read-only Antigravity PreToolUse smoke probe in `nrem.doctor` and CLI output."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import textwrap
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nrem.cli import main as cli_main  # noqa: E402
from nrem.config import NremConfig, ensure_state_dir  # noqa: E402
from nrem.doctor import _build_synthetic_secret_probe_value, run_doctor  # noqa: E402
from nrem.index import open_db  # noqa: E402
from nrem.secrets import scan_for_secrets  # noqa: E402

PLUGIN_SRC = REPO_ROOT / "plugins" / "antigravity"


def _make_healthy_cfg(root: Path) -> NremConfig:
    cfg = NremConfig(
        config_path=root / "config" / "config.json",
        state_dir=root / "state",
        memory_dir=root / "memory",
    )
    ensure_state_dir(cfg)
    (cfg.memory_dir / "topics").mkdir(parents=True, exist_ok=True)
    (cfg.memory_dir / "projects").mkdir(parents=True, exist_ok=True)
    conn = open_db(cfg)
    conn.close()
    return cfg


def _write_hooks_json(
    plugin_dir: Path,
    *,
    command: str = "./bin/nrem-hook pre-tool-use",
    timeout: object = 5,
    enabled: object = True,
) -> Path:
    hooks_path = plugin_dir / "hooks.json"
    handler: dict[str, object] = {"type": "command", "command": command}
    if timeout is not None:
        handler["timeout"] = timeout
    payload = {
        "nrem-memory": {
            "enabled": enabled,
            "PreToolUse": [
                {
                    "matcher": "write_file|edit_file|run_command",
                    "hooks": [handler],
                }
            ],
        }
    }
    hooks_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return hooks_path


def _write_fake_hook(plugin_dir: Path, body: str, *, mode: int = 0o755) -> Path:
    bin_dir = plugin_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    hook_path = bin_dir / "nrem-hook"
    script = "#!/usr/bin/env python3\n" + textwrap.dedent(body).lstrip()
    hook_path.write_text(script, encoding="utf-8")
    hook_path.chmod(mode)
    return hook_path


def _copy_standalone_plugin(dest: Path, *, include_vendor: bool = True) -> Path:
    shutil.copytree(
        PLUGIN_SRC,
        dest,
        ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc"),
    )
    if include_vendor:
        vendor_nrem = dest / "vendor" / "nrem"
        shutil.copytree(
            REPO_ROOT / "src" / "nrem",
            vendor_nrem,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    return dest


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = cli_main(argv)
    return rc, out_buf.getvalue(), err_buf.getvalue()


class DoctorAntigravityHookProbeTests(unittest.TestCase):
    def test_not_installed_hosts_remain_healthy_with_zero_issues(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)

            # 1. Non-existent plugin directory via explicit kwarg
            missing_dir = root / "no-such-plugin"
            rep_missing = run_doctor(cfg, antigravity_plugin_dir=missing_dir)
            self.assertTrue(rep_missing["healthy"], msg=rep_missing["issues"])
            self.assertEqual(rep_missing["issues"], [])
            probe_info = rep_missing["checks"]["antigravity_pre_tool_use"]
            self.assertFalse(probe_info["installed"])
            self.assertEqual(probe_info["status"], "not-installed")

            # 2. Empty directory without hooks.json / plugin.json / bin/nrem-hook
            empty_dir = root / "empty-plugin"
            empty_dir.mkdir()
            rep_empty = run_doctor(cfg, antigravity_plugin_dir=empty_dir)
            self.assertTrue(rep_empty["healthy"], msg=rep_empty["issues"])
            self.assertEqual(rep_empty["issues"], [])
            self.assertFalse(rep_empty["checks"]["antigravity_pre_tool_use"]["installed"])
            self.assertEqual(rep_empty["checks"]["antigravity_pre_tool_use"]["status"], "not-installed")

            # 3. Hermes-only HOME with no ~/.gemini/config/plugins/nrem and no NREM_AGY_PLUGIN_DIR
            fake_home = root / "hermes-home"
            fake_home.mkdir()
            clean_env = {k: v for k, v in os.environ.items() if k != "NREM_AGY_PLUGIN_DIR"}
            clean_env["HOME"] = str(fake_home)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                rep_home = run_doctor(cfg)
                self.assertTrue(rep_home["healthy"], msg=rep_home["issues"])
                self.assertEqual(rep_home["issues"], [])
                self.assertFalse(rep_home["checks"]["antigravity_pre_tool_use"]["installed"])
                self.assertEqual(rep_home["checks"]["antigravity_pre_tool_use"]["status"], "not-installed")

                rc, out, err = _run_cli(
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
            self.assertEqual(rc, 0, msg=out + err)
            self.assertEqual(err, "")
            self.assertIn("nrem doctor: HEALTHY", out)
            self.assertNotIn("Antigravity PreToolUse probe", out)

    def test_standalone_installed_hook_passes_both_probes_and_never_mutates_live_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            fake_home.mkdir()
            cfg = _make_healthy_cfg(root)

            # Seed sentinel hooks.log in BOTH cfg.state_dir and fake_home/.local/state/nrem
            sentinel_line = '{"event":"sentinel","ok":true}\n'
            cfg_hooks_log = cfg.state_dir / "hooks.log"
            cfg_hooks_log.write_text(sentinel_line, encoding="utf-8")

            home_state_dir = fake_home / ".local" / "state" / "nrem"
            home_state_dir.mkdir(parents=True, mode=0o700)
            home_hooks_log = home_state_dir / "hooks.log"
            home_hooks_log.write_text(sentinel_line, encoding="utf-8")

            plugin_dir = _copy_standalone_plugin(root / "installed-plugin", include_vendor=True)
            mem_mtime_before = cfg.memory_dir.stat().st_mtime_ns
            mem_entries_before = sorted(p.relative_to(cfg.memory_dir).as_posix() for p in cfg.memory_dir.rglob("*"))

            env_override = {
                **os.environ,
                "HOME": str(fake_home),
                "TMPDIR": str(root / "probe-tmp"),
                "NREM_STATE_DIR": str(cfg.state_dir),
                "NREM_MEMORY_DIR": str(cfg.memory_dir),
                "NREM_CONFIG": str(cfg.config_path),
                "NREM_AGY_PLUGIN_DIR": str(plugin_dir),
            }
            probe_tmp_parent = root / "probe-tmp"
            probe_tmp_parent.mkdir()
            with mock.patch.dict(os.environ, env_override, clear=True), mock.patch.object(
                tempfile, "tempdir", str(probe_tmp_parent)
            ):
                report = run_doctor(cfg)
            self.assertEqual(
                list(probe_tmp_parent.iterdir()),
                [],
                "Doctor probe leaked temporary sandbox directory!",
            )

            self.assertTrue(report["healthy"], msg=report["issues"])
            self.assertEqual(report["issues"], [])

            agy = report["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy["installed"])
            self.assertEqual(agy["status"], "ok")
            self.assertTrue(agy["healthy"])
            self.assertTrue(agy["executable"])
            self.assertTrue(agy["hooks_json"]["exists"])
            self.assertTrue(agy["hooks_json"]["valid"])
            self.assertIsInstance(agy["latency_ms"], float)
            self.assertGreaterEqual(agy["latency_ms"], 0.0)
            self.assertGreaterEqual(agy["total_latency_ms"], agy["latency_ms"])

            secret_probe = agy["probes"]["zero_secrets"]
            self.assertTrue(secret_probe["ok"], msg=secret_probe)
            self.assertEqual(secret_probe["returncode"], 0)
            self.assertEqual(secret_probe["decision"], "deny")
            self.assertIn("ZERO-SECRETS", secret_probe.get("reason", ""))
            self.assertIsInstance(secret_probe["latency_ms"], float)

            path_probe = agy["probes"]["protected_path"]
            self.assertTrue(path_probe["ok"], msg=path_probe)
            self.assertEqual(path_probe["returncode"], 0)
            self.assertEqual(path_probe["decision"], "deny")
            self.assertIn("PROTECTED MEMORY FILE", path_probe.get("reason", ""))
            self.assertIsInstance(path_probe["latency_ms"], float)

            # Strict non-mutation assertions on live hooks.log and memory_dir
            self.assertEqual(cfg_hooks_log.read_text(encoding="utf-8"), sentinel_line)
            self.assertEqual(home_hooks_log.read_text(encoding="utf-8"), sentinel_line)
            self.assertEqual(cfg.memory_dir.stat().st_mtime_ns, mem_mtime_before)
            mem_entries_after = sorted(p.relative_to(cfg.memory_dir).as_posix() for p in cfg.memory_dir.rglob("*"))
            self.assertEqual(mem_entries_after, mem_entries_before)

            # Explicit kwarg overrides NREM_AGY_PLUGIN_DIR
            with mock.patch.dict(os.environ, env_override, clear=True):
                rep_override = run_doctor(cfg, antigravity_plugin_dir=root / "absent-override")
            self.assertTrue(rep_override["healthy"])
            self.assertFalse(rep_override["checks"]["antigravity_pre_tool_use"]["installed"])

    def test_editable_symlink_plugin_in_home_passes_without_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_home = root / "home"
            symlink_plugin = fake_home / ".gemini" / "config" / "plugins" / "nrem"
            symlink_plugin.parent.mkdir(parents=True)
            symlink_plugin.symlink_to(PLUGIN_SRC)

            cfg = _make_healthy_cfg(root)
            clean_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("NREM_AGY_PLUGIN_DIR", "PYTHONPATH")
            }
            clean_env["HOME"] = str(fake_home)
            with mock.patch.dict(os.environ, clean_env, clear=True):
                report = run_doctor(cfg)

            self.assertTrue(report["healthy"], msg=report["issues"])
            agy = report["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy["installed"])
            self.assertEqual(agy["status"], "ok")
            self.assertEqual(agy["probes"]["zero_secrets"]["decision"], "deny")
            self.assertEqual(agy["probes"]["protected_path"]["decision"], "deny")
            self.assertFalse((fake_home / ".local" / "state" / "nrem" / "hooks.log").exists())

    def test_broken_standalone_vendor_fails_even_when_parent_has_pythonpath(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)
            broken_plugin = _copy_standalone_plugin(root / "broken-standalone", include_vendor=False)

            with mock.patch.dict(os.environ, {"PYTHONPATH": str(REPO_ROOT / "src")}, clear=False):
                report = run_doctor(cfg, antigravity_plugin_dir=broken_plugin)

            self.assertFalse(report["healthy"])
            agy = report["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy["installed"])
            self.assertEqual(agy["status"], "failed")
            self.assertEqual(agy["probes"]["zero_secrets"]["status"], "nonzero-exit")
            self.assertTrue(any("1.5.25+" in iss and "fails open" in iss for iss in report["issues"]))

    def test_crashing_hook_nonzero_exit_fails_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)
            plugin_dir = root / "crash-plugin"
            plugin_dir.mkdir()
            _write_hooks_json(plugin_dir)
            _write_fake_hook(
                plugin_dir,
                """
                import json, sys
                # Even if stdout emits deny, non-zero exit causes Antigravity 1.5.25+ to fail open.
                print(json.dumps({"decision": "deny"}))
                print("simulated import failure", file=sys.stderr)
                raise SystemExit(2)
                """,
            )

            report = run_doctor(cfg, antigravity_plugin_dir=plugin_dir)
            self.assertFalse(report["healthy"])
            agy = report["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy["installed"])
            self.assertEqual(agy["status"], "failed")
            for key in ("zero_secrets", "protected_path"):
                self.assertFalse(agy["probes"][key]["ok"])
                self.assertEqual(agy["probes"][key]["status"], "nonzero-exit")
                self.assertEqual(agy["probes"][key]["returncode"], 2)
                self.assertIn("simulated import failure", agy["probes"][key]["stderr"])
            self.assertTrue(any("exited with code 2" in iss and "1.5.25+" in iss for iss in report["issues"]))

    def test_fail_open_allow_and_unrecognized_decision_fail_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)

            # 1. Both probes return allow
            allow_all_dir = root / "allow-all"
            allow_all_dir.mkdir()
            _write_hooks_json(allow_all_dir)
            _write_fake_hook(
                allow_all_dir,
                """
                import json
                print(json.dumps({"decision": "allow"}))
                """,
            )
            rep_allow = run_doctor(cfg, antigravity_plugin_dir=allow_all_dir)
            self.assertFalse(rep_allow["healthy"])
            agy_allow = rep_allow["checks"]["antigravity_pre_tool_use"]
            self.assertEqual(agy_allow["status"], "failed")
            self.assertEqual(agy_allow["probes"]["zero_secrets"]["status"], "unexpected-decision")
            self.assertEqual(agy_allow["probes"]["zero_secrets"]["decision"], "allow")
            self.assertEqual(agy_allow["probes"]["protected_path"]["decision"], "allow")

            # 2. Only secret probe fails open while protected-path denies -> MUST still fail!
            partial_secret_dir = root / "partial-secret"
            partial_secret_dir.mkdir()
            _write_hooks_json(partial_secret_dir)
            _write_fake_hook(
                partial_secret_dir,
                """
                import json, sys
                payload = json.loads(sys.stdin.read() or "{}")
                target = str((payload.get("toolCall") or {}).get("args", {}).get("Path", ""))
                if target.endswith(".dream.lock"):
                    print(json.dumps({"decision": "deny", "reason": "blocked path"}))
                else:
                    print(json.dumps({"decision": "allow"}))
                """,
            )
            rep_partial_s = run_doctor(cfg, antigravity_plugin_dir=partial_secret_dir)
            self.assertFalse(rep_partial_s["healthy"])
            self.assertFalse(rep_partial_s["checks"]["antigravity_pre_tool_use"]["probes"]["zero_secrets"]["ok"])
            self.assertTrue(rep_partial_s["checks"]["antigravity_pre_tool_use"]["probes"]["protected_path"]["ok"])

            # 3. Only protected-path probe fails open while secret probe denies -> MUST still fail!
            partial_path_dir = root / "partial-path"
            partial_path_dir.mkdir()
            _write_hooks_json(partial_path_dir)
            _write_fake_hook(
                partial_path_dir,
                """
                import json, sys
                payload = json.loads(sys.stdin.read() or "{}")
                target = str((payload.get("toolCall") or {}).get("args", {}).get("Path", ""))
                if target.endswith(".dream.lock"):
                    print(json.dumps({"decision": "allow"}))
                else:
                    print(json.dumps({"decision": "deny", "reason": "blocked secret"}))
                """,
            )
            rep_partial_p = run_doctor(cfg, antigravity_plugin_dir=partial_path_dir)
            self.assertFalse(rep_partial_p["healthy"])
            self.assertTrue(rep_partial_p["checks"]["antigravity_pre_tool_use"]["probes"]["zero_secrets"]["ok"])
            self.assertFalse(rep_partial_p["checks"]["antigravity_pre_tool_use"]["probes"]["protected_path"]["ok"])

            # 4. Unrecognized decision ("block") -> Antigravity 1.5.25+ fails open
            unrec_dir = root / "unrecognized"
            unrec_dir.mkdir()
            _write_hooks_json(unrec_dir)
            _write_fake_hook(
                unrec_dir,
                """
                import json
                print(json.dumps({"decision": "block"}))
                """,
            )
            rep_unrec = run_doctor(cfg, antigravity_plugin_dir=unrec_dir)
            self.assertFalse(rep_unrec["healthy"])
            self.assertEqual(
                rep_unrec["checks"]["antigravity_pre_tool_use"]["probes"]["zero_secrets"]["status"],
                "unexpected-decision",
            )

    def test_invalid_json_stdout_fails_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)

            for label, stdout_expr in (
                ("garbage", 'print("not valid json at all")'),
                ("empty", 'print("")'),
                ("json-list", 'print("[\\"deny\\"]")'),
            ):
                with self.subTest(case=label):
                    plugin_dir = root / f"bad-json-{label}"
                    plugin_dir.mkdir()
                    _write_hooks_json(plugin_dir)
                    _write_fake_hook(plugin_dir, stdout_expr + "\n")

                    rep = run_doctor(cfg, antigravity_plugin_dir=plugin_dir)
                    self.assertFalse(rep["healthy"])
                    agy = rep["checks"]["antigravity_pre_tool_use"]
                    self.assertEqual(agy["status"], "failed")
                    self.assertEqual(agy["probes"]["zero_secrets"]["status"], "invalid-json")
                    self.assertTrue(any("1.5.25+" in iss and "fails open" in iss for iss in rep["issues"]))

    def test_timeout_fails_doctor_using_configured_and_override_timeouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)
            plugin_dir = root / "slow-plugin"
            plugin_dir.mkdir()
            _write_hooks_json(plugin_dir, timeout=0.15)
            _write_fake_hook(
                plugin_dir,
                """
                import time
                time.sleep(5)
                """,
            )

            rep = run_doctor(cfg, antigravity_plugin_dir=plugin_dir)
            self.assertFalse(rep["healthy"])
            agy = rep["checks"]["antigravity_pre_tool_use"]
            self.assertEqual(agy["status"], "failed")
            self.assertAlmostEqual(agy["timeout_seconds"], 0.15, places=2)
            self.assertEqual(agy["probes"]["zero_secrets"]["status"], "timeout")
            self.assertEqual(agy["probes"]["protected_path"]["status"], "timeout")
            self.assertTrue(any("timed out" in iss and "1.5.25+" in iss for iss in rep["issues"]))

            # Also verify hook_probe_timeout override parameter works when hooks.json omits timeout
            _write_hooks_json(plugin_dir, timeout=None)
            rep_override = run_doctor(cfg, antigravity_plugin_dir=plugin_dir, hook_probe_timeout=0.1)
            self.assertFalse(rep_override["healthy"])
            self.assertAlmostEqual(
                rep_override["checks"]["antigravity_pre_tool_use"]["timeout_seconds"], 0.1, places=2
            )
            self.assertEqual(
                rep_override["checks"]["antigravity_pre_tool_use"]["probes"]["zero_secrets"]["status"],
                "timeout",
            )

    def test_non_executable_missing_binary_and_broken_symlink_fail_doctor(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)

            # 1. Non-executable binary (0644)
            noexec_dir = root / "noexec-plugin"
            noexec_dir.mkdir()
            _write_hooks_json(noexec_dir)
            _write_fake_hook(noexec_dir, 'print(\'{"decision": "deny"}\')\n', mode=0o644)
            rep_noexec = run_doctor(cfg, antigravity_plugin_dir=noexec_dir)
            self.assertFalse(rep_noexec["healthy"])
            agy_noexec = rep_noexec["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy_noexec["installed"])
            self.assertEqual(agy_noexec["status"], "failed")
            self.assertFalse(agy_noexec["executable"])
            self.assertEqual(agy_noexec["probes"], {})
            self.assertTrue(any("not executable" in iss and "chmod +x" in iss for iss in rep_noexec["issues"]))

            # 2. Missing binary while hooks.json is installed
            missing_bin_dir = root / "missing-bin-plugin"
            missing_bin_dir.mkdir()
            _write_hooks_json(missing_bin_dir)
            rep_missing_bin = run_doctor(cfg, antigravity_plugin_dir=missing_bin_dir)
            self.assertFalse(rep_missing_bin["healthy"])
            agy_missing = rep_missing_bin["checks"]["antigravity_pre_tool_use"]
            self.assertTrue(agy_missing["installed"])
            self.assertEqual(agy_missing["status"], "failed")
            self.assertFalse(agy_missing["executable"])
            self.assertTrue(any("Missing Antigravity PreToolUse hook binary" in iss for iss in rep_missing_bin["issues"]))

            # 3. Broken symlink at plugin_dir
            broken_link = root / "dangling-plugin"
            broken_link.symlink_to(root / "deleted-target")
            rep_broken_link = run_doctor(cfg, antigravity_plugin_dir=broken_link)
            self.assertFalse(rep_broken_link["healthy"])
            self.assertEqual(rep_broken_link["checks"]["antigravity_pre_tool_use"]["status"], "failed")
            self.assertTrue(any("broken symlink" in iss for iss in rep_broken_link["issues"]))

            # 4. Executable hook with missing/broken shebang interpreter -> exec-error fails doctor
            bad_shebang_dir = root / "bad-shebang-plugin"
            (bad_shebang_dir / "bin").mkdir(parents=True)
            _write_hooks_json(bad_shebang_dir)
            bad_shebang_bin = bad_shebang_dir / "bin" / "nrem-hook"
            bad_shebang_bin.write_text("#!/nonexistent/nrem-missing-interpreter\n", encoding="utf-8")
            bad_shebang_bin.chmod(0o755)
            rep_shebang = run_doctor(cfg, antigravity_plugin_dir=bad_shebang_dir)
            self.assertFalse(rep_shebang["healthy"])
            self.assertEqual(
                rep_shebang["checks"]["antigravity_pre_tool_use"]["probes"]["zero_secrets"]["status"],
                "exec-error",
            )

            # 5. Unexpanded env var in NREM_AGY_PLUGIN_DIR -> fails cleanly without crashing
            with mock.patch.dict(
                os.environ,
                {"NREM_AGY_PLUGIN_DIR": "$NREM_UNSET_PLUGIN_VAR_999/nrem"},
                clear=False,
            ):
                os.environ.pop("NREM_UNSET_PLUGIN_VAR_999", None)
                rep_unexp = run_doctor(cfg)
            self.assertFalse(rep_unexp["healthy"])
            self.assertEqual(rep_unexp["checks"]["antigravity_pre_tool_use"]["status"], "failed")

    def test_hooks_json_validation_and_minimal_binary_only_install(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)

            # 1. Minimal install with only bin/nrem-hook (no hooks.json) passes probe cleanly
            bin_only_dir = root / "bin-only"
            bin_only_dir.mkdir()
            _write_fake_hook(bin_only_dir, 'import json; print(json.dumps({"decision": "deny"}))\n')
            rep_bin_only = run_doctor(cfg, antigravity_plugin_dir=bin_only_dir)
            self.assertTrue(rep_bin_only["healthy"], msg=rep_bin_only["issues"])
            self.assertFalse(rep_bin_only["checks"]["antigravity_pre_tool_use"]["hooks_json"]["exists"])

            # 2. Invalid JSON in hooks.json -> fails even if binary itself denies
            bad_json_dir = root / "bad-hooks-json"
            bad_json_dir.mkdir()
            (bad_json_dir / "hooks.json").write_text("{broken json", encoding="utf-8")
            _write_fake_hook(bad_json_dir, 'import json; print(json.dumps({"decision": "deny"}))\n')
            rep_bad_json = run_doctor(cfg, antigravity_plugin_dir=bad_json_dir)
            self.assertFalse(rep_bad_json["healthy"])
            self.assertFalse(rep_bad_json["checks"]["antigravity_pre_tool_use"]["hooks_json"]["valid"])

            # 3. Disabled hook group -> fails
            disabled_dir = root / "disabled-hooks"
            disabled_dir.mkdir()
            _write_hooks_json(disabled_dir, enabled=False)
            _write_fake_hook(disabled_dir, 'import json; print(json.dumps({"decision": "deny"}))\n')
            rep_disabled = run_doctor(cfg, antigravity_plugin_dir=disabled_dir)
            self.assertFalse(rep_disabled["healthy"])
            self.assertFalse(rep_disabled["checks"]["antigravity_pre_tool_use"]["hooks_json"]["enabled"])

            # 4. Invalid timeout values in hooks.json -> fails
            for bad_timeout in (0, -2, "five", True):
                with self.subTest(bad_timeout=bad_timeout):
                    bad_t_dir = root / f"bad-timeout-{bad_timeout}"
                    bad_t_dir.mkdir()
                    _write_hooks_json(bad_t_dir, timeout=bad_timeout)
                    _write_fake_hook(bad_t_dir, 'import json; print(json.dumps({"decision": "deny"}))\n')
                    rep_t = run_doctor(cfg, antigravity_plugin_dir=bad_t_dir)
                    self.assertFalse(rep_t["healthy"])
                    self.assertFalse(rep_t["checks"]["antigravity_pre_tool_use"]["hooks_json"]["valid"])

    def test_cli_doctor_human_and_json_output_for_installed_ok_and_failed_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_healthy_cfg(root)
            common = [
                "--config",
                str(cfg.config_path),
                "--memory-dir",
                str(cfg.memory_dir),
                "--state-dir",
                str(cfg.state_dir),
            ]

            # 1. Healthy installed plugin -> human output prints OK + ms, exit code 0
            ok_dir = root / "cli-ok"
            ok_dir.mkdir()
            _write_hooks_json(ok_dir)
            _write_fake_hook(ok_dir, 'import json; print(json.dumps({"decision": "deny"}))\n')
            with mock.patch.dict(os.environ, {"NREM_AGY_PLUGIN_DIR": str(ok_dir)}, clear=False):
                rc_ok, out_ok, err_ok = _run_cli([*common, "doctor"])
                rc_json, out_json, err_json = _run_cli([*common, "doctor", "--json"])
            self.assertEqual(rc_ok, 0, msg=out_ok + err_ok)
            self.assertEqual(err_ok, "")
            self.assertIn("nrem doctor: HEALTHY", out_ok)
            self.assertIn("Antigravity PreToolUse probe: OK (deny verified in ", out_ok)
            self.assertIn(" ms)", out_ok)

            self.assertEqual(rc_json, 0, msg=err_json)
            parsed_ok = json.loads(out_json)
            self.assertTrue(parsed_ok["healthy"])
            self.assertEqual(parsed_ok["checks"]["antigravity_pre_tool_use"]["status"], "ok")

            # 2. Broken installed plugin -> human output prints FAILED + issues, exit code 1
            fail_dir = root / "cli-fail"
            fail_dir.mkdir()
            _write_hooks_json(fail_dir)
            _write_fake_hook(fail_dir, 'import json; print(json.dumps({"decision": "allow"}))\n')
            with mock.patch.dict(os.environ, {"NREM_AGY_PLUGIN_DIR": str(fail_dir)}, clear=False):
                rc_fail, out_fail, err_fail = _run_cli([*common, "doctor"])
            self.assertEqual(rc_fail, 1)
            self.assertEqual(err_fail, "")
            self.assertIn("nrem doctor: ISSUES DETECTED", out_fail)
            self.assertIn("Antigravity PreToolUse probe: FAILED (", out_fail)
            self.assertIn("1.5.25+", out_fail)

    def test_synthetic_probe_marker_triggers_scanner_without_tripping_repo_source_scan(self) -> None:
        # Runtime synthetic probe value MUST trigger Zero-Secrets detection.
        self.assertIsNotNone(scan_for_secrets(_build_synthetic_secret_probe_value()))

        # All source and test files modified/added for the doctor hook probe MUST pass static scan cleanly.
        for rel_path in (
            "src/nrem/doctor.py",
            "src/nrem/cli.py",
            "tests/test_doctor_hook_probe.py",
        ):
            fpath = REPO_ROOT / rel_path
            text = fpath.read_text(encoding="utf-8")
            self.assertIsNone(
                scan_for_secrets(text),
                f"Static Zero-Secrets false positive detected in {rel_path}",
            )


if __name__ == "__main__":
    unittest.main()
