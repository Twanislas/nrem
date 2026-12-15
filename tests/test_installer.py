"""Unit tests for Phase 2.9 installer source resolution, launcher shim fallbacks, and config defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import nrem.installer as installer
from nrem.installer import _ensure_cli_launcher, install_targets

REPO_ROOT = Path(__file__).resolve().parents[1]


def _clean_env_without_repo_overrides(home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for key in (
        "NREM_REPO_ROOT",
        "NREM_CONFIG",
        "NREM_MEMORY_DIR",
        "NREM_STATE_DIR",
        "XDG_CONFIG_HOME",
        "XDG_STATE_HOME",
        "XDG_DATA_HOME",
        "HERMES_HOME",
    ):
        env.pop(key, None)
    env["HOME"] = str(home)
    if extra:
        env.update(extra)
    return env


class TestInstallerPhase29(unittest.TestCase):
    def _build_fake_bundled_root(self, root: Path) -> Path:
        bundled = root / "fake_bundled"
        agy_dst = bundled / "plugins" / "antigravity"
        hermes_dst = bundled / "plugins" / "hermes"
        shutil.copytree(
            REPO_ROOT / "plugins" / "antigravity",
            agy_dst,
            ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc"),
        )
        shutil.copytree(
            REPO_ROOT / "plugins" / "hermes",
            hermes_dst,
            ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc"),
        )
        (agy_dst / "BUNDLED_MARKER.txt").write_text("from-bundled-wheel\n", encoding="utf-8")
        (hermes_dst / "BUNDLED_MARKER.txt").write_text("from-bundled-wheel\n", encoding="utf-8")
        logo_src = REPO_ROOT / "assets" / "logo.svg"
        if logo_src.is_file():
            (bundled / "assets").mkdir(parents=True, exist_ok=True)
            shutil.copy2(logo_src, bundled / "assets" / "logo.svg")
        return bundled

    def test_bundled_root_wins_over_cwd_hijack_and_stale_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_bundled = self._build_fake_bundled_root(root)
            fake_site_installer = root / "venv" / "lib" / "python3.12" / "site-packages" / "nrem" / "installer.py"
            fake_site_installer.parent.mkdir(parents=True, exist_ok=True)
            fake_site_installer.write_text("# stub\n", encoding="utf-8")

            # 1. Unrelated plugin repo in cwd (has plugins/antigravity + plugins/hermes, no src/nrem/__init__.py)
            hijack_cwd = root / "unrelated-plugin-repo"
            for target in ("antigravity", "hermes"):
                tdir = hijack_cwd / "plugins" / target
                tdir.mkdir(parents=True, exist_ok=True)
                (tdir / "HIJACK_MARKER.txt").write_text("hijacked\n", encoding="utf-8")

            # 2. Stale nrem checkout in cwd (has src/nrem/__init__.py + stale plugins/prompts/systemd)
            stale_cwd = root / "stale-nrem-checkout"
            (stale_cwd / "src" / "nrem").mkdir(parents=True, exist_ok=True)
            (stale_cwd / "src" / "nrem" / "__init__.py").write_text("__version__ = '0.0.1'\n", encoding="utf-8")
            for target in ("antigravity", "hermes"):
                sdir = stale_cwd / "plugins" / target
                shutil.copytree(
                    REPO_ROOT / "plugins" / target,
                    sdir,
                    ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc"),
                )
                (sdir / "STALE_MARKER.txt").write_text("stale-checkout\n", encoding="utf-8")
            (stale_cwd / "prompts").mkdir(parents=True, exist_ok=True)
            (stale_cwd / "prompts" / "DREAM_PROMPT.md").write_text("STALE_DREAM_SENTINEL\n", encoding="utf-8")
            (stale_cwd / "systemd").mkdir(parents=True, exist_ok=True)
            (stale_cwd / "systemd" / "nrem-dream.service").write_text("[Unit]\nDescription=STALE_UNIT_SENTINEL\n", encoding="utf-8")
            (stale_cwd / "systemd" / "nrem-dream.timer").write_text(
                "[Unit]\nDescription=STALE_TIMER_SENTINEL\n\n[Timer]\nPersistent=true\n",
                encoding="utf-8",
            )

            saved_cwd = Path.cwd()
            try:
                for label, active_cwd in (("hijack", hijack_cwd), ("stale-checkout", stale_cwd)):
                    with self.subTest(cwd_kind=label):
                        home = root / f"home-{label}"
                        env = _clean_env_without_repo_overrides(home)
                        os.chdir(active_cwd)
                        with (
                            mock.patch.dict(os.environ, env, clear=True),
                            mock.patch.object(installer, "_BUNDLED_ROOT", fake_bundled),
                            mock.patch.object(installer, "__file__", str(fake_site_installer)),
                        ):
                            resolved = installer._default_repo_root(prefer_bundled=True)
                            self.assertEqual(resolved, fake_bundled)

                            res_initial = install_targets(["antigravity", "hermes"], home_dir=home)
                            self.assertEqual(res_initial["status"], "ok")
                            res_upgrade = install_targets(
                                ["antigravity", "hermes"],
                                home_dir=home,
                                upgrade=True,
                            )
                            self.assertEqual(res_upgrade["status"], "ok")

                        agy_installed = home / ".gemini" / "config" / "plugins" / "nrem"
                        hermes_installed = home / ".hermes" / "plugins" / "nrem"
                        self.assertTrue((agy_installed / "BUNDLED_MARKER.txt").is_file())
                        self.assertTrue((hermes_installed / "BUNDLED_MARKER.txt").is_file())
                        self.assertFalse((agy_installed / "HIJACK_MARKER.txt").exists())
                        self.assertFalse((hermes_installed / "HIJACK_MARKER.txt").exists())
                        self.assertFalse((agy_installed / "STALE_MARKER.txt").exists())
                        self.assertFalse((hermes_installed / "STALE_MARKER.txt").exists())

                        installed_dream = (
                            home / ".local" / "share" / "nrem" / "prompts" / "DREAM_PROMPT.md"
                        ).read_text(encoding="utf-8")
                        self.assertNotIn("STALE_DREAM_SENTINEL", installed_dream)
                        self.assertEqual(
                            installed_dream,
                            (REPO_ROOT / "prompts" / "DREAM_PROMPT.md").read_text(encoding="utf-8"),
                        )
                        self.assertIn("exit_plan_mode", installed_dream)
                        self.assertIn("NREM.md", installed_dream)

                        installed_unit = (
                            home / ".config" / "systemd" / "user" / "nrem-dream.service"
                        ).read_text(encoding="utf-8")
                        self.assertNotIn("STALE_UNIT_SENTINEL", installed_unit)
                        self.assertIn("\nAfter=antigravity-cli-daemon.service\n", installed_unit)
                        self.assertNotIn("network.target", installed_unit)
                        self.assertNotIn("nrem-memory-mount.service", installed_unit)

                        installed_timer = (
                            home / ".config" / "systemd" / "user" / "nrem-dream.timer"
                        ).read_text(encoding="utf-8")
                        self.assertNotIn("STALE_TIMER_SENTINEL", installed_timer)
                        self.assertIn("\nPersistent=false\n", installed_timer)
                        self.assertNotIn("Persistent=true", installed_timer)
            finally:
                os.chdir(saved_cwd)

    def test_wheel_install_and_upgrade_inside_stale_checkout_end_to_end(self) -> None:
        if os.environ.get("NREM_NESTED_SDIST_RUN") == "1":
            self.skipTest("Skip nested wheel build inside sdist test run")
        uv_bin = shutil.which("uv")
        if not uv_bin:
            self.skipTest("uv binary not available")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build_src = root / "build-src"
            shutil.copytree(
                REPO_ROOT,
                build_src,
                ignore=shutil.ignore_patterns(".git", "__pycache__", ".pytest_cache", "dist", "build", "*.egg-info"),
            )
            dist_dir = root / "dist"
            subprocess.run(
                [uv_bin, "build", "--wheel", "--out-dir", str(dist_dir), str(build_src)],
                check=True,
                capture_output=True,
                text=True,
            )
            wheels = list(dist_dir.glob("nrem-*.whl"))
            self.assertEqual(len(wheels), 1)

            venv_dir = root / "wheel-venv"
            subprocess.run([uv_bin, "venv", str(venv_dir)], check=True, capture_output=True, text=True)
            subprocess.run(
                [uv_bin, "pip", "install", "--python", str(venv_dir / "bin" / "python"), str(wheels[0])],
                check=True,
                capture_output=True,
                text=True,
            )

            stale_dir = root / "stale-checkout"
            (stale_dir / "src" / "nrem").mkdir(parents=True, exist_ok=True)
            (stale_dir / "src" / "nrem" / "__init__.py").write_text("__version__ = '0.0.0'\n", encoding="utf-8")
            for target in ("antigravity", "hermes"):
                (stale_dir / "plugins" / target).mkdir(parents=True, exist_ok=True)
                (stale_dir / "plugins" / target / "POISON_CWD.txt").write_text("poison\n", encoding="utf-8")

            home = root / "wheel-home"
            home.mkdir(parents=True, exist_ok=True)
            env = _clean_env_without_repo_overrides(home, extra={"PATH": f"{venv_dir / 'bin'}:/usr/bin:/bin"})
            env.pop("PYTHONPATH", None)

            for extra_args in (["install", "--json"], ["install", "--upgrade", "--json"]):
                proc = subprocess.run(
                    [str(venv_dir / "bin" / "nrem"), *extra_args],
                    cwd=str(stale_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    check=True,
                )
                payload = json.loads(proc.stdout)
                self.assertEqual(payload["status"], "ok")

            agy_dest = home / ".gemini" / "config" / "plugins" / "nrem"
            hermes_dest = home / ".hermes" / "plugins" / "nrem"
            self.assertTrue((agy_dest / "plugin.json").is_file())
            self.assertTrue((hermes_dest / "plugin.yaml").is_file())
            self.assertFalse((agy_dest / "POISON_CWD.txt").exists())
            self.assertFalse((hermes_dest / "POISON_CWD.txt").exists())

    def test_cwd_fallback_requires_src_nrem_init_py_for_editable_and_unbundled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_unbundled = root / "no_bundled_here"
            fake_site_installer = root / "venv" / "lib" / "python3.12" / "site-packages" / "nrem" / "installer.py"
            fake_site_installer.parent.mkdir(parents=True, exist_ok=True)
            fake_site_installer.write_text("# stub\n", encoding="utf-8")

            # Impostor repo with `plugins/antigravity` but WITHOUT `src/nrem/__init__.py`
            impostor = root / "impostor-repo"
            (impostor / "plugins" / "antigravity").mkdir(parents=True, exist_ok=True)
            (impostor / "plugins" / "hermes").mkdir(parents=True, exist_ok=True)
            self.assertFalse(installer._is_nrem_repo_checkout(impostor))

            # Genuine repo checkout with `src/nrem/__init__.py` + `plugins/antigravity`
            valid_checkout = root / "valid-checkout"
            (valid_checkout / "src" / "nrem").mkdir(parents=True, exist_ok=True)
            (valid_checkout / "src" / "nrem" / "__init__.py").write_text("__version__ = '0.1.0'\n", encoding="utf-8")
            shutil.copytree(
                REPO_ROOT / "plugins" / "antigravity",
                valid_checkout / "plugins" / "antigravity",
                ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc"),
            )
            nested_sub = valid_checkout / "subdir" / "deeper"
            nested_sub.mkdir(parents=True, exist_ok=True)
            self.assertTrue(installer._is_nrem_repo_checkout(valid_checkout))

            saved_cwd = Path.cwd()
            try:
                home_imp = root / "home-impostor"
                env_imp = _clean_env_without_repo_overrides(home_imp)
                os.chdir(impostor)
                with (
                    mock.patch.dict(os.environ, env_imp, clear=True),
                    mock.patch.object(installer, "_BUNDLED_ROOT", fake_unbundled),
                    mock.patch.object(installer, "__file__", str(fake_site_installer)),
                ):
                    self.assertNotEqual(installer._default_repo_root(prefer_bundled=False), impostor)
                    with self.assertRaisesRegex(ValueError, "Editable install"):
                        install_targets(["antigravity"], home_dir=home_imp, editable=True)

                home_valid = root / "home-valid"
                env_valid = _clean_env_without_repo_overrides(home_valid)
                os.chdir(nested_sub)
                with (
                    mock.patch.dict(os.environ, env_valid, clear=True),
                    mock.patch.object(installer, "_BUNDLED_ROOT", fake_unbundled),
                    mock.patch.object(installer, "__file__", str(fake_site_installer)),
                ):
                    self.assertEqual(
                        installer._default_repo_root(prefer_bundled=False),
                        valid_checkout.resolve(),
                    )
                    res = install_targets(["antigravity"], home_dir=home_valid, editable=True)
                    self.assertEqual(res["status"], "ok")
                    symlink_dest = home_valid / ".gemini" / "config" / "plugins" / "nrem"
                    self.assertTrue(symlink_dest.is_symlink())
                    self.assertEqual(
                        symlink_dest.resolve(),
                        (valid_checkout / "plugins" / "antigravity").resolve(),
                    )
            finally:
                os.chdir(saved_cwd)

    def test_default_dream_runner_in_generated_config_matches_selected_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cases = (
                ("hermes-only", ["hermes"], "hermes"),
                ("agy-only", ["antigravity"], "antigravity"),
                ("both-default", None, "antigravity"),
                ("both-explicit", ["antigravity", "hermes"], "antigravity"),
            )
            for label, targets, expected_runner in cases:
                with self.subTest(case=label):
                    home = root / f"home-{label}"
                    res = install_targets(targets, home_dir=home, repo_root=REPO_ROOT)
                    self.assertEqual(res["config_action"], "created")
                    cfg_json = json.loads(
                        (home / ".config" / "nrem" / "config.json").read_text(encoding="utf-8")
                    )
                    self.assertEqual(cfg_json.get("dream_runner"), expected_runner)

            # Subsequent `--upgrade` with `["hermes"]` preserves an existing `"antigravity"` config.json
            home_agy = root / "home-agy-only"
            res_up = install_targets(["hermes"], home_dir=home_agy, repo_root=REPO_ROOT, upgrade=True)
            self.assertEqual(res_up["config_action"], "preserved")
            preserved_cfg = json.loads(
                (home_agy / ".config" / "nrem" / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(preserved_cfg.get("dream_runner"), "antigravity")

    def test_stdlib_cli_launcher_vendor_fallbacks_when_src_dir_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            missing_src = root / "deleted-checkout" / "src"

            # 1. Antigravity vendor fallback (`~/.gemini/config/plugins/nrem/vendor`)
            home_agy = root / "home-agy"
            install_targets(["antigravity"], home_dir=home_agy, repo_root=REPO_ROOT)
            bin_agy = root / "bin-agy"
            _ensure_cli_launcher(bin_agy, missing_src, upgrade=True)
            proc_agy = subprocess.run(
                [sys.executable, str(bin_agy / "nrem"), "config", "--json"],
                cwd="/tmp",
                env={"HOME": str(home_agy), "PATH": "/usr/bin:/bin"},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("memory_dir", json.loads(proc_agy.stdout))

            # 2. Hermes default vendor fallback (`~/.hermes/plugins/nrem/vendor`, no `.gemini` dir)
            home_hermes = root / "home-hermes"
            install_targets(["hermes"], home_dir=home_hermes, repo_root=REPO_ROOT)
            self.assertFalse((home_hermes / ".gemini").exists())
            bin_hermes = root / "bin-hermes"
            _ensure_cli_launcher(bin_hermes, missing_src, upgrade=True)
            proc_hermes = subprocess.run(
                [sys.executable, str(bin_hermes / "nrem"), "config", "--json"],
                cwd="/tmp",
                env={"HOME": str(home_hermes), "PATH": "/usr/bin:/bin"},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(proc_hermes.stdout)["dream_runner"], "hermes")

            # 3. Custom `HERMES_HOME` vendor fallback (`$HERMES_HOME/plugins/nrem/vendor`)
            home_custom = root / "home-empty"
            home_custom.mkdir(parents=True, exist_ok=True)
            custom_hermes_home = root / "custom-hermes-dir"
            shutil.copytree(home_hermes / ".hermes" / "plugins", custom_hermes_home / "plugins")
            proc_custom = subprocess.run(
                [sys.executable, str(bin_hermes / "nrem"), "config", "--json"],
                cwd="/tmp",
                env={
                    "HOME": str(home_custom),
                    "HERMES_HOME": str(custom_hermes_home),
                    "PATH": "/usr/bin:/bin",
                },
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("memory_dir", json.loads(proc_custom.stdout))

            # 4. Neither `_SRC_DIR` nor any vendor directory exists -> fails cleanly with ModuleNotFoundError
            proc_fail = subprocess.run(
                [sys.executable, str(bin_hermes / "nrem"), "config", "--json"],
                cwd="/tmp",
                env={"HOME": str(home_custom), "PATH": "/usr/bin:/bin"},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc_fail.returncode, 0)
            self.assertIn("ModuleNotFoundError", proc_fail.stderr)

    def test_hermes_exclusive_activation_hint_has_no_plugins_enable_anywhere(self) -> None:
        hint = installer._HERMES_ACTIVATION_HINT
        self.assertNotIn("hermes plugins enable", hint)
        self.assertIn("hermes config set memory.provider nrem", hint)
        self.assertIn("hermes config set memory.memory_enabled false", hint)
        self.assertIn("hermes config set memory.user_profile_enabled true", hint)
        self.assertIn("systemctl --user restart hermes-gateway.service", hint)

        with tempfile.TemporaryDirectory() as tmp:
            res = install_targets(["hermes"], home_dir=Path(tmp) / "h", repo_root=REPO_ROOT)
            self.assertNotIn("hermes plugins enable", res["targets"]["hermes"]["activation_hint"])

        for doc_name in ("README.md",):
            text = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
            self.assertNotIn("hermes plugins enable", text, msg=doc_name)

        for py_path in sorted((REPO_ROOT / "src" / "nrem").rglob("*.py")):
            if "_bundled" in py_path.parts:
                continue
            self.assertNotIn(
                "hermes plugins enable",
                py_path.read_text(encoding="utf-8"),
                msg=str(py_path),
            )

    def test_antigravity_project_name_defaults_legacy_upgrade_and_custom_preservation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            home = root / "home"
            proj_path = home / ".gemini" / "config" / "projects" / "nrem-memory.json"

            # (a) Fresh install sets id == "nrem-memory" and name == "💤 nrem Dreams"
            res_fresh = install_targets(["antigravity"], home_dir=home, repo_root=REPO_ROOT)
            self.assertEqual(res_fresh["targets"]["antigravity"]["project_config"]["action"], "created")
            proj_fresh = json.loads(proj_path.read_text(encoding="utf-8"))
            self.assertEqual(proj_fresh["id"], "nrem-memory")
            self.assertEqual(proj_fresh["name"], "💤 nrem Dreams")

            # (b) Legacy "name": "nrem-memory" (and blank/missing name) migrates to "💤 nrem Dreams" on upgrade=True
            for legacy_case, legacy_val in (("legacy", "nrem-memory"), ("blank", "   "), ("missing", None)):
                with self.subTest(legacy_case=legacy_case):
                    proj_legacy = dict(proj_fresh)
                    if legacy_val is None:
                        proj_legacy.pop("name", None)
                    else:
                        proj_legacy["name"] = legacy_val
                    proj_path.write_text(json.dumps(proj_legacy, indent=2) + "\n", encoding="utf-8")

                    res_mig = install_targets(
                        ["antigravity"], home_dir=home, repo_root=REPO_ROOT, upgrade=True
                    )
                    self.assertEqual(res_mig["targets"]["antigravity"]["project_config"]["action"], "updated")
                    migrated = json.loads(proj_path.read_text(encoding="utf-8"))
                    self.assertEqual(migrated["id"], "nrem-memory")
                    self.assertEqual(migrated["name"], "💤 nrem Dreams")

                    # (c) A second upgrade=True on "💤 nrem Dreams" returns action == "preserved"
                    res_noop = install_targets(
                        ["antigravity"], home_dir=home, repo_root=REPO_ROOT, upgrade=True
                    )
                    self.assertEqual(res_noop["targets"]["antigravity"]["project_config"]["action"], "preserved")

            # (d) User-customized "name": "My Custom Memory Project" is preserved across upgrade=True and memory_dir relocation
            proj_custom = json.loads(proj_path.read_text(encoding="utf-8"))
            proj_custom["name"] = "My Custom Memory Project"
            proj_path.write_text(json.dumps(proj_custom, indent=2) + "\n", encoding="utf-8")

            res_custom_up = install_targets(
                ["antigravity"], home_dir=home, repo_root=REPO_ROOT, upgrade=True
            )
            self.assertEqual(res_custom_up["targets"]["antigravity"]["project_config"]["action"], "preserved")
            self.assertEqual(
                json.loads(proj_path.read_text(encoding="utf-8"))["name"],
                "My Custom Memory Project",
            )

            relocated_mem = root / "relocated-memory"
            res_reloc = install_targets(
                ["antigravity"], home_dir=home, memory_dir=relocated_mem, repo_root=REPO_ROOT
            )
            self.assertEqual(res_reloc["targets"]["antigravity"]["project_config"]["action"], "updated")
            relocated_proj = json.loads(proj_path.read_text(encoding="utf-8"))
            self.assertEqual(relocated_proj["id"], "nrem-memory")
            self.assertEqual(relocated_proj["name"], "My Custom Memory Project")
            self.assertEqual(
                relocated_proj["projectResources"]["resources"][0]["gitFolder"]["folderUri"],
                f"file://{relocated_mem.resolve()}",
            )

    def test_install_stages_hardened_dream_timer_and_prompt_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            res = install_targets(["antigravity"], home_dir=home, repo_root=REPO_ROOT)
            self.assertEqual(res["status"], "ok")

            canonical_timer = (REPO_ROOT / "systemd" / "nrem-dream.timer").read_bytes()
            self.assertEqual(
                canonical_timer,
                (REPO_ROOT / "src" / "nrem" / "systemd" / "nrem-dream.timer").read_bytes(),
            )
            for staged_timer in (
                home / ".config" / "systemd" / "user" / "nrem-dream.timer",
                home / ".local" / "share" / "nrem" / "systemd" / "nrem-dream.timer",
            ):
                self.assertEqual(staged_timer.read_bytes(), canonical_timer, msg=str(staged_timer))
                timer_text = staged_timer.read_text(encoding="utf-8")
                self.assertIn("\nPersistent=false\n", timer_text)
                self.assertNotIn("Persistent=true", timer_text)

            canonical_prompt = (REPO_ROOT / "prompts" / "DREAM_PROMPT.md").read_bytes()
            for staged_prompt in (
                home / ".local" / "share" / "nrem" / "prompts" / "DREAM_PROMPT.md",
                home / ".gemini" / "config" / "plugins" / "nrem" / "prompts" / "DREAM_PROMPT.md",
                home / ".gemini" / "config" / "plugins" / "nrem" / "vendor" / "prompts" / "DREAM_PROMPT.md",
            ):
                self.assertEqual(staged_prompt.read_bytes(), canonical_prompt, msg=str(staged_prompt))
                staged_text = staged_prompt.read_text(encoding="utf-8")
                self.assertIn("exit_plan_mode", staged_text)
                self.assertIn("NREM.md", staged_text)


if __name__ == "__main__":
    unittest.main()
