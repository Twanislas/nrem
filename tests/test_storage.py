"""Unit tests for nrem Phase 1 & 1.5 foundation: config, secrets, and Markdown store."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import stat
import tempfile
import time
import tomllib
import unittest
from unittest import mock

import nrem
from nrem.config import (
    NremConfig,
    ensure_memory_dirs,
    ensure_state_dir,
    is_group_shared_dir,
    load_config,
    mkdir_shared_aware,
    save_config,
)
from nrem.index import open_db, sync_index
from nrem.secrets import (
    SECRET_PATTERNS,
    SecretDetectedError,
    assert_no_secrets,
    scan_for_secrets,
)
from nrem.store import (
    CONV_TAG_RE,
    WRITABLE_SUBDIRS,
    ConflictError,
    MemoryNotFoundError,
    PathTraversalError,
    StoreError,
    ValidationError,
    atomic_write_memory,
    delete_memory,
    extract_conv_tags,
    extract_title,
    format_conv_tag,
    parse_frontmatter,
    read_memory,
    resolve_memory_rel_path,
    validate_memory_content,
)


class PackageMetadataTests(unittest.TestCase):
    def test_version_and_pyproject_contract(self) -> None:
        self.assertEqual(nrem.__version__, "0.1.0")
        repo_root = Path(__file__).resolve().parent.parent
        pyproject_path = repo_root / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
        self.assertEqual(data["build-system"]["build-backend"], "setuptools.build_meta")
        self.assertEqual(data["project"]["name"], "nrem")
        self.assertEqual(data["project"]["version"], "0.1.0")
        self.assertEqual(data["project"]["requires-python"], ">=3.11")
        self.assertEqual(data["project"]["license"], "Apache-2.0")
        self.assertEqual(data["project"]["license-files"], ["LICENSE", "NOTICE"])
        self.assertEqual(data["project"]["dependencies"], [])
        self.assertEqual(data["project"]["scripts"]["nrem"], "nrem.cli:main")
        self.assertEqual(data["tool"]["setuptools"]["packages"]["find"]["where"], ["src"])

        license_path = repo_root / "LICENSE"
        notice_path = repo_root / "NOTICE"
        self.assertTrue(license_path.is_file())
        self.assertTrue(notice_path.is_file())
        self.assertIn("Version 2.0, January 2004", license_path.read_text(encoding="utf-8"))
        self.assertIn(
            "Copyright 2026 Twanislas (https://github.com/Twanislas/nrem)",
            notice_path.read_text(encoding="utf-8"),
        )


class ConfigTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.fake_home = self.root / "home"
        self.fake_home.mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _clean_env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("NREM_") and not k.startswith("XDG_")
        }
        env["HOME"] = str(self.fake_home)
        if extra:
            env.update(extra)
        return env

    def test_slots_and_default_properties(self) -> None:
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            cfg = load_config()
            self.assertFalse(hasattr(cfg, "__dict__"))
            self.assertEqual(
                cfg.config_path,
                (self.fake_home / ".config" / "nrem" / "config.json").resolve(),
            )
            self.assertEqual(
                cfg.state_dir,
                (self.fake_home / ".local" / "state" / "nrem").resolve(),
            )
            self.assertEqual(
                cfg.memory_dir,
                (self.fake_home / ".local" / "share" / "nrem" / "memory").resolve(),
            )
            self.assertEqual(cfg.db_path, cfg.state_dir / "index.sqlite")
            self.assertEqual(cfg.hook_log_path, cfg.state_dir / "hooks.log")
            self.assertEqual(cfg.ambient_min_sim, 0.03)
            self.assertEqual(cfg.ambient_rel_sim, 0.4)
            self.assertEqual(cfg.ambient_top_k, 6)
            self.assertEqual(cfg.followup_max_words, 18)
            self.assertEqual(cfg.max_lines, 150)
            self.assertEqual(cfg.dream_runner, "antigravity")
            self.assertEqual(cfg.dream_custom_cmd, "")
            self.assertEqual(cfg.dream_lock_ttl_seconds, 3600)
            self.assertIs(cfg.dream_auto_archive_clean, False)

    def test_three_tier_xdg_precedence_and_env_expansion(self) -> None:
        xdg_cfg = self.root / "xdg_cfg"
        xdg_state = self.root / "xdg_state"
        xdg_data = self.root / "xdg_data"
        shared_mount = self.root / "mnt_corpus"

        env = self._clean_env(
            {
                "XDG_CONFIG_HOME": str(xdg_cfg),
                "XDG_STATE_HOME": str(xdg_state),
                "XDG_DATA_HOME": str(xdg_data),
                "SHARED_CORPUS_ROOT": str(shared_mount),
            }
        )

        # Tier 4: XDG base directory defaults when config.json is absent.
        with mock.patch.dict(os.environ, env, clear=True):
            cfg_xdg = load_config()
            self.assertEqual(cfg_xdg.config_path, (xdg_cfg / "nrem" / "config.json").resolve())
            self.assertEqual(cfg_xdg.state_dir, (xdg_state / "nrem").resolve())
            self.assertEqual(cfg_xdg.memory_dir, (xdg_data / "nrem" / "memory").resolve())

            # Tier 3: config.json overrides XDG defaults & expands ~ and $VARS.
            saved_path = save_config(
                {
                    "memory_dir": "$SHARED_CORPUS_ROOT/notes",
                    "state_dir": "~/custom_state",
                    "ambient_min_sim": 0.05,
                    "ambient_rel_sim": 0.5,
                    "ambient_top_k": 10,
                    "followup_max_words": 15,
                    "max_lines": 120,
                    "dream_runner": "hermes",
                    "dream_custom_cmd": "echo dream",
                    "dream_lock_ttl_seconds": 1800,
                }
            )
            self.assertEqual(saved_path, (xdg_cfg / "nrem" / "config.json").resolve())
            cfg_json = load_config()
            self.assertEqual(cfg_json.memory_dir, (shared_mount / "notes").resolve())
            self.assertEqual(cfg_json.state_dir, (self.fake_home / "custom_state").resolve())
            self.assertEqual(cfg_json.ambient_min_sim, 0.05)
            self.assertEqual(cfg_json.ambient_rel_sim, 0.5)
            self.assertEqual(cfg_json.ambient_top_k, 10)
            self.assertEqual(cfg_json.followup_max_words, 15)
            self.assertEqual(cfg_json.max_lines, 120)
            self.assertEqual(cfg_json.dream_runner, "hermes")
            self.assertEqual(cfg_json.dream_custom_cmd, "echo dream")
            self.assertEqual(cfg_json.dream_lock_ttl_seconds, 1800)

        # Tier 2: NREM_* environment variables override config.json and XDG.
        alt_cfg_file = self.root / "alt" / "custom.json"
        save_config({"memory_dir": str(self.root / "from_alt_json"), "max_lines": 99}, alt_cfg_file)
        env_tier2 = dict(env)
        env_tier2["NREM_CONFIG"] = str(alt_cfg_file)
        env_tier2["NREM_MEMORY_DIR"] = str(self.root / "from_env_mem")
        env_tier2["NREM_STATE_DIR"] = str(self.root / "from_env_state")

        with mock.patch.dict(os.environ, env_tier2, clear=True):
            cfg_env = load_config()
            self.assertEqual(cfg_env.config_path, alt_cfg_file.resolve())
            self.assertEqual(cfg_env.memory_dir, (self.root / "from_env_mem").resolve())
            self.assertEqual(cfg_env.state_dir, (self.root / "from_env_state").resolve())
            self.assertEqual(cfg_env.max_lines, 99)

            # Tier 1: Explicit function arguments override NREM_* env vars and config.json.
            explicit_cfg_file = self.root / "explicit" / "cfg.json"
            cfg_explicit = load_config(
                config_path=explicit_cfg_file,
                memory_dir=self.root / "explicit_mem",
                state_dir=self.root / "explicit_state",
            )
            self.assertEqual(cfg_explicit.config_path, explicit_cfg_file.resolve())
            self.assertEqual(cfg_explicit.memory_dir, (self.root / "explicit_mem").resolve())
            self.assertEqual(cfg_explicit.state_dir, (self.root / "explicit_state").resolve())

    def test_save_config_permissions_and_merge(self) -> None:
        cfg_file = self.root / "secure_cfg" / "config.json"
        out = save_config({"memory_dir": self.root / "mem_a", "ambient_top_k": 4}, cfg_file)
        self.assertEqual(out, cfg_file.resolve())

        dir_mode = stat.S_IMODE(cfg_file.parent.stat().st_mode)
        file_mode = stat.S_IMODE(cfg_file.stat().st_mode)
        self.assertEqual(dir_mode, 0o700)
        self.assertEqual(file_mode, 0o600)

        # Subsequent save_config merges keys cleanly while preserving permissions.
        save_config({"dream_runner": "custom"}, cfg_file)
        merged = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.assertEqual(merged["memory_dir"], str(self.root / "mem_a"))
        self.assertEqual(merged["ambient_top_k"], 4)
        self.assertEqual(merged["dream_runner"], "custom")
        self.assertEqual(stat.S_IMODE(cfg_file.stat().st_mode), 0o600)

    def test_ensure_state_and_memory_dirs(self) -> None:
        state_dir = self.root / "lax_state"
        state_dir.mkdir(mode=0o755)
        state_dir.chmod(0o755)
        self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o755)

        mem_dir = self.root / "corpus"
        cfg = NremConfig(
            config_path=self.root / "config.json",
            state_dir=state_dir,
            memory_dir=mem_dir,
        )
        ensure_state_dir(cfg)
        ensure_memory_dirs(cfg)

        self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o700)
        self.assertTrue((mem_dir / "topics").is_dir())
        self.assertTrue((mem_dir / "projects").is_dir())

    def test_malformed_config_raises_value_error(self) -> None:
        bad_cfg = self.root / "broken.json"
        bad_cfg.write_text("{not valid json", encoding="utf-8")
        with self.assertRaises(ValueError):
            load_config(config_path=bad_cfg)

    def test_config_nan_bounds_non_scalars_unset_env_and_save_config_protection(self) -> None:
        cfg_file = self.root / "validation.json"

        # Boundary values that ARE valid: max_lines=4, ambient_top_k=0, dream_lock_ttl_seconds=1.
        cfg_file.write_text(
            json.dumps(
                {
                    "max_lines": 4,
                    "ambient_top_k": 0,
                    "followup_max_words": 0,
                    "dream_lock_ttl_seconds": 1,
                    "ambient_min_sim": 0.0,
                    "ambient_rel_sim": 0.0,
                }
            ),
            encoding="utf-8",
        )
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            valid_edge = load_config(config_path=cfg_file)
            self.assertEqual(valid_edge.max_lines, 4)
            self.assertEqual(valid_edge.ambient_top_k, 0)
            self.assertEqual(valid_edge.dream_lock_ttl_seconds, 1)

        invalid_payloads: list[dict[str, object]] = [
            {"ambient_min_sim": "NaN"},
            {"ambient_min_sim": "Infinity"},
            {"ambient_rel_sim": "-Infinity"},
            {"ambient_min_sim": -0.01},
            {"ambient_rel_sim": -0.5},
            {"ambient_min_sim": [0.03]},
            {"ambient_min_sim": True},
            {"max_lines": 3},
            {"max_lines": 0},
            {"max_lines": 12.5},
            {"max_lines": [150]},
            {"max_lines": {"lines": 150}},
            {"ambient_top_k": -1},
            {"followup_max_words": -1},
            {"dream_lock_ttl_seconds": 0},
            {"dream_lock_ttl_seconds": -60},
            {"memory_dir": 12345},
            {"memory_dir": ["/tmp/mem"]},
            {"state_dir": False},
            {"memory_dir": "$UNSET_NREM_TEST_VAR/memory"},
            {"state_dir": "${UNSET_NREM_STATE_VAR}/state"},
        ]
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            for idx, payload in enumerate(invalid_payloads):
                with self.subTest(idx=idx, payload=payload):
                    cfg_file.write_text(json.dumps(payload), encoding="utf-8")
                    with self.assertRaises(ValueError):
                        load_config(config_path=cfg_file)

            # Also check direct NremConfig construction rejects NaN/out-of-bounds.
            with self.assertRaises(ValueError):
                NremConfig(ambient_min_sim=float("nan"))
            with self.assertRaises(ValueError):
                NremConfig(max_lines=3)
            with self.assertRaises(ValueError):
                NremConfig(dream_lock_ttl_seconds=0)

        # save_config MUST raise ValueError (not wipe file!) when existing config.json is broken.
        broken_cfg = self.root / "broken_save.json"
        original_broken = '{"memory_dir": "/some/important/path", }\n'
        broken_cfg.write_text(original_broken, encoding="utf-8")
        with self.assertRaises(ValueError):
            save_config({"ambient_top_k": 5}, config_path=broken_cfg)
        self.assertEqual(broken_cfg.read_text(encoding="utf-8"), original_broken)

        non_dict_cfg = self.root / "array_save.json"
        non_dict_cfg.write_text("[1, 2, 3]\n", encoding="utf-8")
        with self.assertRaises(ValueError):
            save_config({"ambient_top_k": 5}, config_path=non_dict_cfg)
        self.assertEqual(non_dict_cfg.read_text(encoding="utf-8"), "[1, 2, 3]\n")

    def test_dream_auto_archive_clean_config_precedence_and_validation(self) -> None:
        cfg_file = self.root / "dream_archive_cfg.json"

        # 1. Default is False (opt-in)
        with mock.patch.dict(os.environ, self._clean_env(), clear=True):
            cfg_default = load_config(config_path=cfg_file)
            self.assertIs(cfg_default.dream_auto_archive_clean, False)

            # 2. JSON round-trip (true and false)
            save_config({"dream_auto_archive_clean": True}, config_path=cfg_file)
            self.assertIs(load_config(config_path=cfg_file).dream_auto_archive_clean, True)
            save_config({"dream_auto_archive_clean": False}, config_path=cfg_file)
            self.assertIs(load_config(config_path=cfg_file).dream_auto_archive_clean, False)

        # 3. NREM_DREAM_AUTO_ARCHIVE_CLEAN env overrides config.json
        for truthy in ("1", "true", "TRUE", "yes", "on", "  True  "):
            with self.subTest(truthy_env=truthy):
                with mock.patch.dict(
                    os.environ,
                    self._clean_env({"NREM_DREAM_AUTO_ARCHIVE_CLEAN": truthy}),
                    clear=True,
                ):
                    self.assertIs(load_config(config_path=cfg_file).dream_auto_archive_clean, True)

        save_config({"dream_auto_archive_clean": True}, config_path=cfg_file)
        for falsy in ("0", "false", "FALSE", "no", "off", "  Off  "):
            with self.subTest(falsy_env=falsy):
                with mock.patch.dict(
                    os.environ,
                    self._clean_env({"NREM_DREAM_AUTO_ARCHIVE_CLEAN": falsy}),
                    clear=True,
                ):
                    self.assertIs(load_config(config_path=cfg_file).dream_auto_archive_clean, False)

        # Empty / whitespace env falls back to config.json value
        for blank in ("", "   "):
            with self.subTest(blank_env=blank):
                with mock.patch.dict(
                    os.environ,
                    self._clean_env({"NREM_DREAM_AUTO_ARCHIVE_CLEAN": blank}),
                    clear=True,
                ):
                    self.assertIs(load_config(config_path=cfg_file).dream_auto_archive_clean, True)

        # 4. Invalid JSON values, invalid env values, and invalid direct NremConfig values raise ValueError
        for bad_json in ("true", "false", 1, 0, [], {}):
            with self.subTest(bad_json=bad_json):
                cfg_file.write_text(json.dumps({"dream_auto_archive_clean": bad_json}), encoding="utf-8")
                with mock.patch.dict(os.environ, self._clean_env(), clear=True):
                    with self.assertRaises(ValueError):
                        load_config(config_path=cfg_file)

        save_config({"dream_auto_archive_clean": False}, config_path=cfg_file)
        for bad_env in ("maybe", "2", "enabled"):
            with self.subTest(bad_env=bad_env):
                with mock.patch.dict(
                    os.environ,
                    self._clean_env({"NREM_DREAM_AUTO_ARCHIVE_CLEAN": bad_env}),
                    clear=True,
                ):
                    with self.assertRaises(ValueError):
                        load_config(config_path=cfg_file)
        with mock.patch(
            "nrem.config.os.environ",
            self._clean_env({"NREM_DREAM_AUTO_ARCHIVE_CLEAN": "true\x00"}),
        ):
            with self.assertRaises(ValueError):
                load_config(config_path=cfg_file)

        for bad_direct in ("true", 1, 0, None, []):
            with self.subTest(bad_direct=bad_direct):
                with self.assertRaises(ValueError):
                    NremConfig(
                        config_path=cfg_file,
                        state_dir=self.root / "st",
                        memory_dir=self.root / "mem",
                        dream_auto_archive_clean=bad_direct,  # type: ignore[arg-type]
                    )

    def test_concurrent_multithreaded_save_config(self) -> None:
        cfg_file = self.root / "threaded_cfg" / "config.json"

        def worker(tid: int) -> None:
            for step in range(15):
                save_config({f"key_{tid}": step, "ambient_top_k": 6}, cfg_file)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(worker, i) for i in range(8)]
            for fut in futures:
                fut.result()

        parsed = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["ambient_top_k"], 6)
        self.assertEqual(list(cfg_file.parent.glob(".*tmp*")), [])

    def test_is_group_shared_dir_ignores_synthetic_0777_mounts(self) -> None:
        self.assertFalse(is_group_shared_dir(self.root / "missing_dir"))

        mode_expectations = (
            (0o0700, False),
            (0o0755, False),
            (0o0777, False),  # Synthetic FUSE/NAS ACL mount without S_ISGID
            (0o0775, True),   # Group-writable without world-write
            (0o2755, True),   # Explicit setgid bit
            (0o2775, True),   # Explicit setgid + group-write
            (0o2777, True),   # Explicit setgid overrides S_IWOTH
        )
        for idx, (mode, expected) in enumerate(mode_expectations):
            d = self.root / f"mode_check_{idx}_{mode:04o}"
            d.mkdir()
            os.chmod(d, mode)
            with self.subTest(mode=oct(mode)):
                self.assertEqual(is_group_shared_dir(d), expected)

        acl_root = self.root / "fuse_acl_0777"
        acl_root.mkdir()
        os.chmod(acl_root, 0o0777)
        with mock.patch("nrem.config.os.chmod") as mock_chmod:
            mkdir_shared_aware(acl_root / "topics" / "nested")
            self.assertTrue((acl_root / "topics" / "nested").is_dir())
            mock_chmod.assert_not_called()


class SecretScannerTests(unittest.TestCase):
    def test_secret_patterns_true_positives(self) -> None:
        self.assertGreaterEqual(len(SECRET_PATTERNS), 8)

        # Build synthetic test credentials dynamically so static repo scanners are not tripped.
        rsa_header = "-----BEGIN " + "RSA PRIVATE KEY-----"
        pkcs8_header = "-----BEGIN " + "PRIVATE KEY-----"
        openssh_header = "-----BEGIN " + "OPENSSH PRIVATE KEY-----"
        google_key = "AIza" + ("SyA1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"[:35])
        gh_classic = "ghp_" + ("A1b2C3d4E5" * 4)
        gh_fine = "github_pat_" + ("11ABCDEF0123_" * 4)
        sk_ant = "sk-ant-" + ("api03-9876543210abcdef" * 2)
        sk_proj = "sk-proj-" + ("AbCdEfGhIjKlMnOpQrStUvWxYz0123"[:26])
        slack_tok = "xoxb-" + "123456789012-1234567890123-abcdefABCDEF012345"
        aws_akia = "AKIA" + "IOSFODNN7EXAMPLE"
        aws_asia = "ASIA" + "1234567890ABCDEF"
        jwt_tok = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IlRlc3QifQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        tg_tok = "123456789:" + ("AAH1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q"[:35])
        pw_assign = 'db_password = "' + "Sup3r$ecret!Pass2026" + '"'
        pw_passphrase_hyphen = 'password = "' + "correct-horse-battery-staple" + '"'
        pw_passphrase_spaces = 'password = "' + "correct horse battery staple" + '"'
        json_assign = '{"api_key": "' + "live_9f86d081884c7d659a2feaa0" + '"}'
        yaml_api_key = 'api_key: "' + "k8s-webhook-secret-998877" + '"'
        secret_alnum = 'secret = "' + "s3cr3tV4lu3LongEnough123" + '"'
        secret_hex = 'secret: "' + "9f8e7d6c5b4a3f2e1d098765" + '"'
        token_symbols = "token = " + "Kx9#mP2$vL8@qR5!nZ3w"
        client_secret_assign = 'client_secret = "' + "cs_live_a1b2c3d4e5f6071829" + '"'
        cli_assign = "--csrf_token=" + "9f86d081884c7d659a2feaa0c55ad015"

        # Phase 1.5 (#19 P1-3) expanded true positives:
        wg_b64_pad2 = "PrivateKey = " + "cG9zdGdyZXNxbC1wZ2JvdW5jZXItc2VjcmV0" + "=="
        env_b64_pad1 = "SECRET_KEY=" + "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" + "="
        aws_secret_access = 'AWS_SECRET_ACCESS_KEY = "' + "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY" + '"'
        camel_db_pw = 'dbPassword: "' + "Pr0d!Postgres#9988" + '"'
        camel_jwt_sec = 'jwtSecret: "' + "9f86d081884c7d659a2feaa0c55ad015" + '"'
        uri_pg = "postgres://" + "dbuser:pass@db.example.internal:5432/ledger"
        uri_redis = "redis://" + ":pass@cache.example.internal:6379/0"
        uri_https = "https://" + "ci-bot:pass@git.example.com/org/repo.git"
        auth_bearer = "Authorization: Bearer " + "9f86d081884c7d659a2feaa0c55ad015"
        auth_basic = "Authorization: Basic " + "dXNlcjpzM2NyM3RQYXNz" + "=="
        auth_token = 'authorization: Token ' + "a1b2c3d4e5f60718293a4b5c"
        curl_hdr_quote = 'curl -H "X-API-Key: ' + "9f86d081884c7d659a2feaa0c55ad015" + '"'
        cli_space_tok = "service-cli --token " + "9f86d081884c7d659a2feaa0c55ad015"
        age_key = "AGE-SECRET-KEY-1" + ("QPZRY9X8GF2TVDW0S3JN54KHCE6M" * 2)
        hf_tok = "hf_" + ("AbCdEfGhIjKlMnOpQrStUvWxYz01234567"[:34])
        stripe_sk = "sk_live_" + ("51AbCdEfGhIjKlMnOpQrStUvWxYz012345"[:26])
        stripe_rk = "rk_live_" + ("99AbCdEfGhIjKlMnOpQrStUvWxYz012345"[:26])
        stripe_wh = "whsec_" + ("a1b2c3d4e5f60718293a4b5c6d7e8f90"[:28])
        gitlab_pat = "glpat-" + "AbCdEfGhIjKlMnOpQrSt12"
        npm_tok = "npm_" + ("a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"[:36])
        pypi_tok = "pypi-" + "AgEIcHlwaS5vcmcCJGNlY2U1YjA0LTIz"

        samples = [
            rsa_header,
            pkcs8_header,
            openssh_header,
            f"key={google_key}",
            f"Authorization: token {gh_classic}",
            f"pat={gh_fine}",
            f"ANTHROPIC={sk_ant}",
            f"OPENAI={sk_proj}",
            f"SLACK={slack_tok}",
            f"aws_id={aws_akia}",
            f"aws_temp={aws_asia}",
            f"Bearer {jwt_tok}",
            f"telegram={tg_tok}",
            pw_assign,
            pw_passphrase_hyphen,
            pw_passphrase_spaces,
            json_assign,
            yaml_api_key,
            secret_alnum,
            secret_hex,
            token_symbols,
            client_secret_assign,
            cli_assign,
            wg_b64_pad2,
            env_b64_pad1,
            aws_secret_access,
            camel_db_pw,
            camel_jwt_sec,
            uri_pg,
            uri_redis,
            uri_https,
            auth_bearer,
            auth_basic,
            auth_token,
            curl_hdr_quote,
            cli_space_tok,
            age_key,
            hf_tok,
            stripe_sk,
            stripe_rk,
            stripe_wh,
            gitlab_pat,
            npm_tok,
            pypi_tok,
        ]

        for sample in samples:
            with self.subTest(sample=sample[:28]):
                matched = scan_for_secrets(sample)
                self.assertIsNotNone(matched, f"Expected secret detection for: {sample[:40]}")
                with self.assertRaises(SecretDetectedError) as ctx:
                    assert_no_secrets(sample)
                self.assertIsInstance(ctx.exception, ValueError)
                self.assertEqual(ctx.exception.pattern_name, matched)

    def test_secret_scanner_false_positives_ignored(self) -> None:
        safe_snippets = [
            "api_key = '<placeholder>'",
            'password = "<insert-password-here>"',
            'api_key = "YOUR_API_KEY_HERE"',
            'secret_key = "REPLACE_WITH_PRODUCTION_SECRET"',
            'auth_token = "REDACTED"',
            'password = "$DB_PASSWORD"',
            'bearer_token = "${SERVICE_AUTH_TOKEN}"',
            "secret: $VAULT_RUNTIME_SECRET",
            "password_file = '/run/secrets/postgres_password'",
            "private_key: ~/.ssh/id_ed25519",
            'api_key = os.environ["SERVICE_API_KEY"]',
            "token_endpoint: https://auth.example.org/oauth2/token",
            "- password: configurable via PAM stack and hardware security keys",
            "Token: short-lived OAuth2 PKCE rotation every 15 minutes",
            "PWD=/workspace/service-runner/current",
            "secretName: ingress-gateway-tls-certificate",
            "token = refresh_access_token(client_session)",
            "rootCAs: [{secret: ingress-mtls-ca}]",
            'rootCAs: [{secret: "ingress-mtls-ca"}]',
            "secret: external-dns-cloudflare",
            'secret: "external-dns-cloudflare"',
            "token: kubernetes-service-account",
            "token: 'kubernetes-service-account'",
            "secret: cert-manager/ingress-mtls-ca",
            "tls_secret: gateway-wildcard-tls-v2",
            '--csrf_token="$(openssl rand -hex 16)"',
            'password="$(cat /run/secrets/service_pw)"',
            # Phase 1.5 (#19 P1-3) verified safe K8s slugs, prose docs, and code identifiers:
            "secret: s3-backup-credentials",
            "secret: v2-gateway-tls",
            "token: k8s-cluster-admin",
            "secretKey: cloudflare-api-token",
            'secretKey: "cloudflare-api-token"',
            "private_key: tls-ingress-private-key",
            '{"password": "string (min 12 chars, argon2id hashed)"}',
            'password: "configured via Vault dynamic secrets"',
            'api_key: "loaded from environment variable at startup"',
            "Client(api_key=settings_api_key_value)",
            "connect(password=db_password_from_config, timeout=5)",
            "postgres://app_user:<password>@localhost:5432/app",
            "postgres://app_user:$DB_PASSWORD@localhost:5432/app",
            "https://api.example.com:8443/v1/users?email=ops@example.com",
            "Authorization: Bearer <token>",
            "Authorization: Bearer $SERVICE_TOKEN",
            "- Flag --token authenticates requests against the gateway",
            "pypi-package-release-workflow",
        ]
        for snippet in safe_snippets:
            with self.subTest(snippet=snippet):
                self.assertIsNone(scan_for_secrets(snippet))
                assert_no_secrets(snippet)

    def test_phase25_modern_ecosystem_true_positives(self) -> None:
        self.assertGreaterEqual(len(SECRET_PATTERNS), 25)

        hex32 = "9f86d081884c7d659a2feaa0c55ad015"
        hex40 = hex32 + "a1b2c3d4"
        hex48 = hex40 + "e5f60718"
        hex64 = hex32 + "1b2c3d4e5f60718293a4b5c6d7e8f901"
        alnum36 = "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789"
        alnum52 = alnum36 + "9876543210zyxwvu"

        ecosystem_samples = [
            # Cloud, Infrastructure, & Cryptography
            "aws_bill=" + "ABIA" + "1234567890ABCDEF",
            "aws_ctx=" + "ACCA" + "9876543210FEDCBA",
            "aws_a3t=" + "A3T0" + "A1B2C3D4E5F6G7H8",
            "bedrock=" + "ABSK" + ("QmVkcm9ja0FwaUtleVBhZGRpbmdVmFsdWU="[:32] * 3),
            "aws_secret_access_key = " + "wJalrXUtnFEMI/K7MDENG/bPxRfiCY9876543210",
            "gcp_oauth=" + "GOCSPX-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4",
            "gcp_tok=" + "ya29." + "a0AfH6SMB1c2D3e4F5g6H7i8J9k0L1m2N3o4P5q6",
            '{"type": "service_account", "private_key": "-----BEGIN '
            + 'PRIVATE KEY-----\\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSj\\n"}',
            '{"private_key": "' + "MIIEvgIBADANBgkqhkiG9w0BAQEFAASCBKgwggSk" + '"}',
            "DefaultEndpointsProtocol=https;AccountName=blobs;AccountKey="
            + "Eby8vdM02xNOcqFlqUwJPLlmEtlCDXJ1OUzFT50uSRZ6IFsuFq2UVErCz4I6tq/K1SZFPTOtr/KBHBeksoGMGw=="
            + ";EndpointSuffix=core.windows.net",
            "https://blobs.blob.core.windows.net/c/f.tar?sv=2022-11-02&sp=r&sig="
            + "Y2xvdWRStorageSignatureValue98765%2Fabcd%3D",
            "az_secret=" + "xYz8Q~" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7",
            'AZURE_CLIENT_SECRET="' + "az_live_secret_9876543210abcdef" + '"',
            "cf_origin=" + "v1.0-" + hex32[:24] + "-" + hex64 + hex32,
            "cloudflared service install " + "eyJhIjoi" + (alnum36 * 2) + "==",
            "TS_AUTHKEY=" + "tskey-auth-" + "k123456CNTRL-" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6",
            "ts_api=" + "tskey-api-" + "k987654CNTRL-" + "z9Y8x7W6v5U4t3S2r1Q0p9O8n7M6l5K4",
            "ts_oauth=" + "tskey-client-" + "k112233CNTRL-" + "AbCdEfGhIjKlMnOpQrStUvWxYz012345",
            "ts_scim=" + "tskey-scim-" + "k445566CNTRL-" + "0123456789AbCdEfGhIjKlMnOpQrStUv",
            "do_pat=" + "dop_v1_" + hex64,
            "do_oauth=" + "doo_v1_" + hex64,
            "do_ref=" + "dor_v1_" + hex64,
            "VAULT_TOKEN=" + "hvs." + "CAESIJ1a2B3c4D5e6F7g8H9i0JkLmNoPqRsTuVwXyZ",
            "vault_batch=" + "hvb." + "AAAAAQJ9z8Y7x6W5v4U3t2S1r0QpOnMlKjIhGfEdCbA",
            "vault_rec=" + "hvr." + "RecoveryTokenValue9876543210AbCdEf",
            "tf_cloud=" + "a1b2c3d4e5f6g7.atlasv1." + (alnum36 + "abcd1234"),
            "pulumi=" + "pul-" + hex40,
            "Authorization: PVEAPIToken=backup-bot@pam!nightly="
            + "a1b2c3d4-e5f6-4789-abcd-9876543210fe",
            "pve_tok = automation@pve!ci-runner=" + "f47ac10b-58cc-4372-a567-0e02b2c3d479",
            "PrivateKey = " + "aB1cD2eF3gH4iJ5kL6mN7oP8qR9sT0uV1wX2yZ3aB4c" + "=",
            "PresharedKey = " + "zY9xW8vU7tS6rQ5pO4nM3lK2jI1hG0fE9dC8bA7zY6x" + "=",
            "AGE-SECRET-KEY-1" + "QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7LQPZRY9X8GF2TVDW0S3JN54KHCE",
            "AGE-SECRET-KEY-PQ-1" + "QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7LQPZRY9X8GF2TVDW0S3JN54KHCE",
            "-----BEGIN " + "EC PRIVATE KEY-----",
            "-----BEGIN " + "ENCRYPTED PRIVATE KEY-----",
            "-----BEGIN " + "PGP PRIVATE KEY BLOCK-----",
            "  PuTTY-User-Key-File-3: " + "ssh-ed25519\nEncryption: none",
            # AI & LLM Providers
            "OPENAI_SVC=" + "sk-svcacct-" + alnum36,
            "OPENAI_USER=" + "sk-None-" + alnum36,
            "OPENAI_LEG=" + "sk-" + "a1B2c3D4e5F6g7H8i9J0" + "T3BlbkFJ" + "k1L2m3N4o5P6q7R8s9T0",
            "ANTHROPIC_ADMIN=" + "sk-ant-admin01-" + alnum36,
            "HF_ORG=" + "api_org_" + alnum36[:34],
            "GROQ_API_KEY=" + "gsk_" + alnum52,
            "PERPLEXITY_KEY=" + "pplx-" + alnum52[:48],
            "XAI_API_KEY=" + "xai-" + (alnum52 + alnum36[:28]),
            "OPENROUTER_KEY=" + "sk-or-v1-" + hex64,
            "REPLICATE_API_TOKEN=" + "r8_" + alnum52[:37],
            "FIREWORKS_API_KEY=" + "fw_" + alnum36[:32],
            "TAVILY_API_KEY=" + "tvly-dev-" + alnum36[:30],
            "FIRECRAWL_API_KEY=" + "fc-" + hex32,
            # Git, CI/CD, & Package Registries
            "gh_oauth=" + "gho_" + alnum36,
            "gh_user=" + "ghu_" + alnum36,
            "gh_srv=" + "ghs_" + alnum36,
            "gh_ref=" + "ghr_" + alnum36,
            "gh_pat_long=" + "github_pat_" + "11ABCDEF0123456789_" + (alnum36 + alnum36[:27]),
            "gl_trig=" + "glptt-" + alnum36[:28],
            "gl_run=" + "glrt-" + alnum36[:28],
            "gl_dep=" + "gldt-" + alnum36[:28],
            "gl_soat=" + "glsoat-" + alnum36[:28],
            "gl_cbt=" + "glcbt-" + alnum36[:28],
            "gl_leg_run=" + "GR1348941" + alnum36[:24],
            "pypi_full=" + "pypi-AgEIcHlwaS5vcmc" + (alnum52 + "AbCdEfGh12"),
            "docker_pat=" + "dckr_pat_" + alnum36[:28],
            "docker_oat=" + "dckr_oat_" + alnum36[:28],
            "gem_key=" + "rubygems_" + hex48,
            # Messaging, Auth, Observability, SaaS, DSNs, Headers, & CLI
            "slack_user=" + "xoxp-" + "123456789012-987654321098-abcdefABCDEF0123456789",
            "slack_cfg=" + "xoxe.xoxp-1-" + (alnum52 + alnum36),
            "slack_app=" + "xapp-1-A012B34C56D-1234567890123-" + hex64,
            "https://hooks.slack.com/services/" + "T0123456789/B9876543210/a1B2c3D4e5F6g7H8i9J0k1L2",
            "tg_12=" + "123456789012:" + "AA" + alnum36[:33],
            "discord_bot=" + "MTIzNDU2Nzg5MDEyMzQ1Njc4OQ.Gh7k9L." + alnum36[:32],
            "https://discord.com/api/webhooks/123456789012345678/" + (alnum52 + "AbCdEfGhIjKlMnOpQr"),
            "https://discordapp.com/api/webhooks/987654321/" + (alnum52 + "ZyXwVuTsRqPoNmLkJi"),
            # Home Assistant / signed JWT (non-demo payload)
            "HASS_TOKEN="
            + "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            + "eyJpc3MiOiI5ZjhjN2I2YTVkNGUzZjIiLCJpYXQiOjE3MDAwMDAwMDB9."
            + "k9L8m7N6o5P4q3R2s1T0u9V8w7X6y5Z4a3B2c1D0e9F",
            "sendgrid=" + "SG." + alnum36[:22] + "." + alnum52[:43],
            "linear=" + "lin_api_" + alnum52[:40],
            "notion=" + "ntn_" + alnum52[:46],
            "notion_leg=" + "secret_" + alnum52[:43],
            "grafana_sa=" + "glsa_" + alnum36[:32] + "_9a8b7c6d",
            "grafana_cloud=" + "glc_" + (alnum36 + "ab12=="),
            "grafana_leg1=" + "glJrIjoi" + (alnum52 + "ab12=="),
            "grafana_leg2=" + "eyJrIjoi" + (alnum52 + "cd34=="),
            "DD_API_KEY=" + hex32,
            "datadog_app_key: " + hex40,
            "sentry_org=" + "sntrys_" + (alnum52 + "ab12"),
            "sentry_usr=" + "sntryu_" + hex64,
            "postgresql://" + "app_rw:Pr0d!PgPass99@db.example.internal:5432/core",
            "mysql://" + "svc_user:My$qlS3cr3t88@mysql.example.internal:3306/app",
            "mariadb://" + "maria_rw:M4ria!Pass77@maria.example.internal:3306/app",
            "mongodb://" + "admin:M0ngo!Pass66@mongo.example.internal:27017/admin",
            "mongodb+srv://" + "atlas_rw:Atl4s!Pass55@cluster0.example.mongodb.net/prod",
            "rediss://" + "default:R3dis!TlsPass44@cache.example.internal:6380/0",
            "amqp://" + "worker:R4bbit!Pass33@mq.example.internal:5672/vhost",
            "amqps://" + "worker:R4bbit!Tls22@mq.example.internal:5671/vhost",
            "clickhouse://" + "analytics:Cl1ck!House11@ch.example.internal:9000/default",
            "dsn = svc_user:" + "GoMysql!Pass99@tcp(10.20.30.40:3306)/ledger",
            "Authorization: ApiKey " + alnum36[:28],
            "worker --password=" + "Pr0d!CliPass#2026",
            'worker --password "' + "Pr0d!CliPass#2026" + '"',
            "deploy --api-key=" + alnum36[:28],
            "deploy --secret=" + alnum36[:28],
            "curl -sS -u " + "release_bot:Pr0d!BasicAuth99 https://registry.example.com/v2/",
        ]

        for sample in ecosystem_samples:
            with self.subTest(sample=sample[:36]):
                matched = scan_for_secrets(sample)
                self.assertIsNotNone(matched, f"Expected secret detection for: {sample[:48]}")
                with self.assertRaises(SecretDetectedError) as ctx:
                    assert_no_secrets(sample)
                self.assertEqual(ctx.exception.pattern_name, matched)

    def test_phase25_scoped_entropy_and_prose_false_positive_immunity(self) -> None:
        # Canonical public jwt.io & RFC 7515 specimen tokens (explicitly exempted)
        jwt_io_demo = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )
        rfc7515_demo = (
            "eyJ0eXAiOiJKV1QiLA0KICJhbGciOiJIUzI1NiJ9."
            "eyJpc3MiOiJqb2UiLA0KICJleHAiOjEzMDA4MTkzODAsDQogImh0dHA6Ly9leGFtcGxlLmNvbS9pc19yb290Ijp0cnVlfQ."
            "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
        )

        safe_phase25 = [
            # High-entropy unanchored prose identifiers (> 4.3 bits/char) that break naive entropy scanners
            "Google Drive folder ID: 1aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456",
            "https://docs.google.com/spreadsheets/d/1BxiMVs0XRA5nFMdKvBdBZjgmUUqptlbs74OgvE2upms/edit",
            "Container digest: sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "Pinned commit 8f4e2b1c9a0d7e6f5b4c3d2e1f0a9b8c7d6e5f4a on release branch",
            "Cluster UUID: 550e8400-e29b-41d4-a716-446655440000",
            "Provenance refs: (#conv:agy:00000000-0000-4000-8000-000000000001, #conv:hermes:9b12c4e1)",
            "#conv:1234567890:AAH1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q",
            "Kubernetes controller symbol: AbstractHorizontalPodAutoscalerControllerV2Beta2",
            "systemd unit: dev-disk-by\\x2duuid-550e8400\\x2de29b\\x2d41d4.device",
            # Public GCP key ID (non-secret) & Proxmox token IDs without secret values
            '{"private_key_id": "d8f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2c3d4e5f6"}',
            "Proxmox token identifier: backup-svc@pam!nightly-snapshot",
            "PVEAPIToken=backup-svc@pam!nightly=<token-uuid>",
            "backup-svc@pam!nightly=00000000-0000-0000-0000-000000000000",
            # Public JWT specimens
            f"Example debugger token: {jwt_io_demo}",
            f"RFC 7515 specimen: {rfc7515_demo}",
            # Zero/X-filled vendor placeholders & scoped-entropy rejection on structural/short-prefix patterns
            "AKIA0000000000000000",
            "AKIA" + ("X" * 16),
            "dop_v1_" + ("0" * 64),
            "gsk_" + ("0" * 52),
            "AccountKey=" + ("A" * 86) + "==;EndpointSuffix=core.windows.net",
            "M11111111111111111111111.111111.Aa11111111111111111111111111",
            "secret_" + ("A" * 20) + ("a" * 20) + "111",
            "sk-" + ("A" * 24),
            # Kebab-case slugs and package names sharing prefixes with vendor tokens
            "Model pipeline: sk-learn-classification-pipeline",
            "Runbook: glpat-token-rotation-policy and tvly-search-adapter",
            "Slack manifest: xoxb-bot-manifest-template and tskey-auth-setup-guide",
            # Placeholders across assignments, DSNs, headers, CLI flags, and cURL
            'password = "changeme"',
            'api_key = "dummy_key_for_unit_tests"',
            'secret = "example_placeholder_value"',
            'client_secret = "***"',
            'AZURE_CLIENT_SECRET = "${AZURE_CLIENT_SECRET}"',
            "AccountKey=<azure-storage-account-key>;EndpointSuffix=core.windows.net",
            "https://blobs.blob.core.windows.net/c/f?sv=2022-11-02&sig=REDACTED",
            "postgresql://app_user:${POSTGRES_PASSWORD}@db.example.internal:5432/app",
            "mongodb+srv://admin:<password>@cluster0.example.mongodb.net/prod",
            "redis://:changeme@localhost:6379/0",
            "amqps://worker:REDACTED@mq.example.internal:5671/vhost",
            "clickhouse://default:***@ch.example.internal:9000/default",
            "worker --password=<placeholder> --api-key=$SERVICE_API_KEY",
            "worker --private-key=/etc/ssl/private/worker.key --token=REDACTED",
            "curl -u admin:$REGISTRY_PASSWORD https://registry.example.com/v2/",
            "curl -u admin:<token> https://registry.example.com/v2/",
            "curl -u user:pass https://localhost:8443/healthz",
        ]

        for snippet in safe_phase25:
            with self.subTest(snippet=snippet[:44]):
                self.assertIsNone(scan_for_secrets(snippet))
                assert_no_secrets(snippet)

    def test_secret_scanner_latency_budget(self) -> None:
        synthetic_note = "\n".join(
            [
                "---",
                'description: "Production Kubernetes ingress, TLS rotation, and PostgreSQL failover runbook"',
                "---",
                "",
                "# Ingress & Database Operations → Architecture Notes ✅",
                "",
            ]
            + [
                f"- Step {idx}: verify `secretName: gateway-tls-v{idx % 5}` digest "
                f"`sha256:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b8{idx:02d}` "
                f"and DSN `postgresql://app:$DB_PASS@pg-{idx % 3}.example.internal:5432/core` "
                f"(#conv:agy:00000000-0000-4000-8000-0000000001{idx:02d})"
                for idx in range(90)
            ]
        )
        # Warm up regex caches once, then time 40 full scans.
        self.assertIsNone(scan_for_secrets(synthetic_note))
        iters = 40
        t0 = time.perf_counter()
        for _ in range(iters):
            self.assertIsNone(scan_for_secrets(synthetic_note))
        avg_ms = ((time.perf_counter() - t0) * 1000.0) / iters
        # Budget target is < 1 ms on normal hardware; allow 5 ms ceiling against noisy CI CPU steal.
        self.assertLess(avg_ms, 5.0, f"scan_for_secrets too slow: {avg_ms:.3f} ms/note")

    def test_phase275_redos_100kb_under_20ms(self) -> None:
        n = 100_000
        adversarial_payloads = {
            "pem_100k": "-----BEGIN " + ("A " * (n // 2)),
            "pem_words_100k": "-----BEGIN " + ("RSA " * (n // 4)),
            "curl_100k": "curl " + ("-H x " * (n // 5)) + "-u user:pass",
            "uri_colon_100k": "https://" + ("a:" * (n // 2)) + "@host",
            "uri_tcp_100k": ("a:" * (n // 2)) + "@tcp(host:3306)",
            "uri_tcp_comma_100k": "user:" + ("a" * n) + ",@tcp(host:3306)",
            "az_sig_100k": "?sig=" + ("a" * n) + "!",
            "unquoted_eq_bad_end_100k": "password=" + ("a" * n) + "(",
            "cli_flag_prefix_100k": "--" + ("a-" * (n // 2)) + "password=foo",
            "mysql_100k": "mysql " + ("-u root " * (n // 8)),
            "netrc_100k": "machine host " + ("login user " * (n // 11)),
            "slug_100k": "secret: " + ("abc-" * (n // 4)) + "!",
            "yaml_multiline_100k": ("  " + ("a_" * 20) + "password:\n  short\n") * (n // 60),
        }
        for name, payload in adversarial_payloads.items():
            with self.subTest(pattern=name):
                best_ms = self._best_scan_ms(payload)
                self.assertLess(
                    best_ms,
                    20.0,
                    f"100 KB ReDoS budget exceeded on {name}: {best_ms:.2f} ms >= 20 ms",
                )

    @staticmethod
    def _time_single_scan_ms(payload: str) -> float:
        t0 = time.perf_counter()
        scan_for_secrets(payload)
        return (time.perf_counter() - t0) * 1000.0

    @classmethod
    def _best_scan_ms(
        cls, payload: str, *, budget_ms: float = 20.0, max_runs: int = 5
    ) -> float:
        scan_for_secrets(payload)
        best = float("inf")
        for attempt in range(max_runs):
            elapsed_ms = cls._time_single_scan_ms(payload)
            if elapsed_ms < best:
                best = elapsed_ms
            if best < budget_ms:
                return best
            if attempt + 1 < max_runs:
                time.sleep(0.005)
        return best

    def test_phase275_markdown_yaml_cli_webhook_and_slug_hardening(self) -> None:
        hex32 = "9f86d081884c7d659a2feaa0c55ad015"
        pw_val = "SuperSecret" + "123!Prod"
        must_catch = [
            # Markdown backticks & bold/italic around keys and values
            f"- password: `{pw_val}`",
            f"db_password = `{pw_val}`",
            f"- `api_key`: `{hex32}`",
            f"- **password**: {pw_val}",
            f"- **password:** {pw_val}",
            f"- _password_: {pw_val}",
            f"- ***client_secret***: cs_live_{hex32[:18]}",
            # Anchored `***` prefix before a real secret must NOT be exempted
            f'password = "***{pw_val}"',
            # 2-line YAML block-scalar & next-line indented credential values
            f"password: |\n  {pw_val}Value",
            f"api_key: >-\n  live_{hex32}",
            f"password:\n  {pw_val}Value",
            f"  dbPassword: |+\n    # runtime secret\n    {pw_val}Value",
            # 8-11 char mixed-class colon assignments & CLI space-separated lowercase secrets
            "password: " + "Pr0d!Pass9",
            "api_key: " + "K9#mP2$v",
            "mysql --password " + "supersecretpasswordonlylower",
            # Slack incoming/workflow webhooks, compact mysql -p, .netrc, presigned URLs, UUID/hex secrets
            "https://hooks.slack.com/services/" + "T01234567/B89012345/a1B2c3D4e5F6g7H8i9J0k1L2",
            "https://hooks.slack.com/workflows/" + "T01234567/A89012345/9876543210abcdefABCDEF",
            "mysql -h db.example.internal -u root -p" + pw_val,
            f"mysqldump -u backup -p'{pw_val}' ledger",
            f"machine api.example.com login bot password {pw_val}",
            f"machine api.example.com\n  login bot\n  password {pw_val}",
            f"https://storage.googleapis.com/bucket/obj?X-Goog-Signature={hex32}abcdef012345",
            "secret: 550e8400-e29b-41d4-a716-446655440000",
            f"secret: prod-{hex32}",
        ]
        for sample in must_catch:
            with self.subTest(must_catch=sample[:48]):
                matched = scan_for_secrets(sample)
                self.assertIsNotNone(matched, f"Expected secret detection for: {sample!r}")
                with self.assertRaises(SecretDetectedError):
                    assert_no_secrets(sample)

        must_exempt = [
            # RFC 1123 digit-leading & 1-8 digit date slug segments
            "secret: 1password-connect-credentials",
            "secret: 0auth-gateway-proxy",
            "secret: tls-wildcard-20261114",
            'secret: "cert-manager/tls-wildcard-20261114"',
            # Backticked placeholders, env vars, file paths, booleans, and anchored `***`
            "- password: `<placeholder>`",
            "- api_key: `$SERVICE_API_KEY`",
            "- api_key: `${SERVICE_API_KEY}`",
            "- password: `/run/secrets/db_password`",
            "- password: `none`",
            'password = "***"',
            "- password: `***`",
            # Safe 2-line YAML nested mappings, placeholders, sibling keys, and bare `mysql -p`
            "secret:\n  name: ingress-mtls-ca",
            "password: |\n  ${DB_PASSWORD}",
            "password: >-\n  <insert-password-here>",
            f"  password:\n  sibling_key: {pw_val}Value",
            f"Prose heading about password:\n  {pw_val}Value",
            "mysql -u root -p",
            "mysql -u root -p$MYSQL_PWD",
            "mkdir -p /var/lib/service/releases",
        ]
        for safe in must_exempt:
            with self.subTest(must_exempt=safe[:48]):
                self.assertIsNone(scan_for_secrets(safe), f"Unexpected false positive on: {safe!r}")
                assert_no_secrets(safe)


class StoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.cfg = NremConfig(
            config_path=self.root / "config.json",
            state_dir=self.root / "state",
            memory_dir=self.root / "memory",
        )
        ensure_state_dir(self.cfg)
        ensure_memory_dirs(self.cfg)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_frontmatter_and_title_parsing(self) -> None:
        raw = (
            "---\n"
            'description: "PostgreSQL pgBouncer transaction pooling pitfalls"\n'
            "tags: postgres, pooling\n"
            "---\n\n"
            "# pgBouncer Transaction Pooling\n\n"
            "- Prepared statements require protocol-level tracking.\n"
        )
        meta, body = parse_frontmatter(raw)
        self.assertEqual(
            meta["description"],
            "PostgreSQL pgBouncer transaction pooling pitfalls",
        )
        self.assertEqual(meta["tags"], "postgres, pooling")
        self.assertTrue(body.startswith("# pgBouncer Transaction Pooling"))
        self.assertEqual(
            extract_title(body, "topics/pgbouncer.md"),
            "pgBouncer Transaction Pooling",
        )
        self.assertEqual(
            extract_title("No H1 heading here\nJust bullets.", "topics/wireguard-mtu.md"),
            "wireguard-mtu",
        )

    def test_frontmatter_less_markdown_starting_with_hr_preserves_content(self) -> None:
        hr_doc = (
            "---\n"
            "# Section One\n\n"
            "Important operational steps before failover.\n\n"
            "---\n"
            "# Section Two\n"
            "- Verify replica lag.\n"
        )
        meta, body = parse_frontmatter(hr_doc)
        self.assertEqual(meta, {})
        self.assertIn("# Section One", body)
        self.assertEqual(extract_title(body, "topics/failover.md"), "Section One")

        hr_heading_only = "---\n# Section One\n---\n# Section Two\n"
        meta2, body2 = parse_frontmatter(hr_heading_only)
        self.assertEqual(meta2, {})
        self.assertIn("# Section One", body2)

    def test_provenance_conv_tags_legacy_and_namespaced(self) -> None:
        self.assertEqual(format_conv_tag("c3d4e5f6"), "#conv:c3d4e5f6")
        self.assertEqual(format_conv_tag("c3d4e5f6", "agy"), "#conv:agy:c3d4e5f6")
        self.assertEqual(
            format_conv_tag("9b12c4e1-abcd", harness="hermes"),
            "#conv:hermes:9b12c4e1-abcd",
        )

        text = (
            "- Tuned WireGuard MTU to 1380 (#conv:agy:c3d4e5f6)\n"
            "- Confirmed on secondary gateway (#conv:hermes:9b12c4e1)\n"
            "- Imported historical root cause (#conv:deadbeef01)\n"
            "- Duplicate mention (#conv:agy:c3d4e5f6) and ignored short #conv:abc\n"
        )
        tags = extract_conv_tags(text)
        self.assertEqual(
            tags,
            [
                ("agy", "c3d4e5f6"),
                ("hermes", "9b12c4e1"),
                (None, "deadbeef01"),
            ],
        )
        self.assertIsNotNone(CONV_TAG_RE.search("#conv:agy:00000000-0000-4000-8000-000000000004"))

        with self.assertRaises(ValidationError):
            format_conv_tag("short")
        with self.assertRaises(ValidationError):
            format_conv_tag("c3d4e5f6", harness="bad/harness")

    def test_validate_memory_content_rules(self) -> None:
        valid = (
            "---\n"
            "description: Concise summary of Linux inotify watcher limits\n"
            "---\n\n"
            "# Linux inotify Limits\n"
            "- Raise fs.inotify.max_user_watches=524288 in /etc/sysctl.d/99-inotify.conf.\n"
        )
        meta = validate_memory_content(valid, max_lines=150)
        self.assertEqual(
            meta["description"],
            "Concise summary of Linux inotify watcher limits",
        )

        # Leading UTF-8 BOM is accepted and stripped cleanly
        bom_meta = validate_memory_content("\ufeff" + valid, max_lines=150)
        self.assertEqual(
            bom_meta["description"],
            "Concise summary of Linux inotify watcher limits",
        )

        # Missing frontmatter
        with self.assertRaises(ValidationError):
            validate_memory_content("# Title without frontmatter\n- fact\n")

        # Unclosed frontmatter
        with self.assertRaises(ValidationError):
            validate_memory_content("---\ndescription: unclosed\n# Heading\n")

        # Empty description
        with self.assertRaises(ValidationError):
            validate_memory_content("---\ndescription:   \n---\n# Heading\n")

        # Empty body after frontmatter (#19 P2-2)
        with self.assertRaises(ValidationError):
            validate_memory_content("---\ndescription: Valid summary\n---\n   \n")

        # Multi-line YAML block scalar description
        with self.assertRaises(ValidationError):
            validate_memory_content(
                "---\ndescription: |\n  line one\n  line two\n---\n# Heading\n"
            )

        # Unicode line separators inside frontmatter / description (#19 P1-4)
        for bad_sep in ("\u2028", "\u2029", "\x85", "\v", "\f"):
            with self.subTest(bad_sep=repr(bad_sep)):
                with self.assertRaises(ValidationError):
                    validate_memory_content(
                        f"---\ndescription: First{bad_sep}injected: second\n---\n# Heading\n"
                    )

        # Lone UTF-16 surrogate wrapped into ValidationError (#19 P1-4)
        with self.assertRaises(ValidationError):
            validate_memory_content("---\ndescription: bad \ud800 surrogate\n---\n# Body\n")

        # Exactly 150 lines passes; 151 lines raises ValidationError
        header_lines = ["---", "description: Line budget boundary check", "---", "# Boundary"]
        exact_150 = "\n".join(header_lines + [f"- item {i}" for i in range(146)]) + "\n"
        self.assertEqual(len(exact_150.splitlines()), 150)
        validate_memory_content(exact_150, max_lines=150)

        over_150 = exact_150 + "- item overflow\n"
        self.assertEqual(len(over_150.splitlines()), 151)
        with self.assertRaises(ValidationError):
            validate_memory_content(over_150, max_lines=150)

        # Secret inside otherwise valid memory raises SecretDetectedError
        leaked = valid + "\nAWS_KEY=" + "AKIA" + "IOSFODNN7EXAMPLE\n"
        with self.assertRaises(SecretDetectedError):
            validate_memory_content(leaked)

    def test_resolve_memory_rel_path_and_traversal_blocking(self) -> None:
        self.assertEqual(WRITABLE_SUBDIRS, ("topics", "projects"))

        rel, abs_p = resolve_memory_rel_path(self.cfg.memory_dir, "topics/sqlite-wal.md")
        self.assertEqual(rel, "topics/sqlite-wal.md")
        self.assertEqual(abs_p, (self.cfg.memory_dir / "topics" / "sqlite-wal.md").resolve())

        rel2, abs_p2 = resolve_memory_rel_path(
            self.cfg.memory_dir,
            self.cfg.memory_dir / "projects" / "engine" / "roadmap-notes.md",
        )
        self.assertEqual(rel2, "projects/engine/roadmap-notes.md")
        self.assertEqual(
            abs_p2,
            (self.cfg.memory_dir / "projects" / "engine" / "roadmap-notes.md").resolve(),
        )

        # Traversal escaping memory_dir -> PathTraversalError
        for escaped in (
            "../outside.md",
            "topics/../../outside.md",
            str(self.root / "outside.md"),
            "/etc/passwd",
        ):
            with self.subTest(escaped=escaped):
                with self.assertRaises(PathTraversalError):
                    resolve_memory_rel_path(self.cfg.memory_dir, escaped)

        # Symlink inside topics/ pointing outside memory_dir -> PathTraversalError
        outside_file = self.root / "outside_target.md"
        outside_file.write_text("---\ndescription: external\n---\n", encoding="utf-8")
        symlink_path = self.cfg.memory_dir / "topics" / "escape_link.md"
        symlink_path.symlink_to(outside_file)
        with self.assertRaises(PathTraversalError):
            resolve_memory_rel_path(self.cfg.memory_dir, "topics/escape_link.md")

        # Symlink loop inside topics/ -> ValidationError (StoreError), never raw RuntimeError
        loop_link = self.cfg.memory_dir / "topics" / "loop_self.md"
        loop_link.symlink_to(loop_link)
        with self.assertRaises(ValidationError) as loop_ctx:
            resolve_memory_rel_path(self.cfg.memory_dir, "topics/loop_self.md")
        self.assertIsInstance(loop_ctx.exception, StoreError)

        # Internal symlink inside topics/ -> ValidationError
        real_internal = self.cfg.memory_dir / "topics" / "real_target.md"
        real_internal.write_text("---\ndescription: real\n---\n# Real\n", encoding="utf-8")
        internal_link = self.cfg.memory_dir / "topics" / "internal_link.md"
        internal_link.symlink_to(real_internal)
        with self.assertRaises(ValidationError):
            resolve_memory_rel_path(self.cfg.memory_dir, "topics/internal_link.md")

        # Invalid subdirectories, dotfiles, and extensions -> ValidationError
        for invalid in (
            "root.md",
            "archive/old.md",
            "topics/.hidden.md",
            ".git/config",
            "topics/notes.txt",
            "topics/.md",
            "",
            "topics/null\x00byte.md",
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValidationError):
                    resolve_memory_rel_path(self.cfg.memory_dir, invalid)

    def test_atomic_write_read_occ_and_zero_secrets_override_guard(self) -> None:
        note_v1 = (
            "---\n"
            "description: Redis allkeys-lru cache eviction tuning\n"
            "---\n\n"
            "# Redis Eviction\n"
            "- Set maxmemory-policy allkeys-lru for pure cache tiers (#conv:agy:c3d4e5f6)"
        )
        # Create-if-not-exists with expected_sha256="" succeeds and normalizes trailing newline.
        res1 = atomic_write_memory(
            self.cfg,
            "topics/redis-eviction.md",
            note_v1,
            expected_sha256="",
        )
        self.assertEqual(res1["rel_path"], "topics/redis-eviction.md")
        self.assertTrue(Path(res1["abs_path"]).is_file())
        self.assertTrue(Path(res1["abs_path"]).read_text(encoding="utf-8").endswith("\n"))
        expected_bytes = (note_v1 + "\n").encode("utf-8")
        self.assertEqual(res1["bytes"], len(expected_bytes))
        self.assertEqual(res1["sha256"], hashlib.sha256(expected_bytes).hexdigest())
        self.assertEqual(res1["lines"], len((note_v1 + "\n").splitlines()))

        # Ensure no leftover .tmp.* staging files exist.
        leftovers = list((self.cfg.memory_dir / "topics").glob(".*tmp*"))
        self.assertEqual(leftovers, [])

        # Read back and verify fields.
        loaded = read_memory(self.cfg, "topics/redis-eviction.md")
        self.assertEqual(loaded["sha256"], res1["sha256"])
        self.assertEqual(loaded["content"], note_v1 + "\n")
        self.assertEqual(
            loaded["meta"]["description"],
            "Redis allkeys-lru cache eviction tuning",
        )
        self.assertIn("# Redis Eviction", loaded["body"])
        self.assertEqual(loaded["lines"], res1["lines"])

        # expected_sha256="" on an ALREADY existing file must fail with ConflictError.
        with self.assertRaises(ConflictError):
            atomic_write_memory(
                self.cfg,
                "topics/redis-eviction.md",
                note_v1,
                expected_sha256="",
            )

        # Stale SHA-256 must fail with ConflictError and preserve original content.
        with self.assertRaises(ConflictError):
            atomic_write_memory(
                self.cfg,
                "topics/redis-eviction.md",
                note_v1 + "\n- extra bullet\n",
                expected_sha256="0" * 64,
            )
        self.assertEqual(read_memory(self.cfg, "topics/redis-eviction.md")["sha256"], res1["sha256"])

        # Matching expected_sha256 updates cleanly.
        note_v2 = note_v1 + "\n- Reserve 15% memory overhead for replica buffers.\n"
        res2 = atomic_write_memory(
            self.cfg,
            "topics/redis-eviction.md",
            note_v2,
            expected_sha256=res1["sha256"],
        )
        self.assertNotEqual(res2["sha256"], res1["sha256"])
        self.assertEqual(read_memory(self.cfg, "topics/redis-eviction.md")["sha256"], res2["sha256"])

        # validate=False skips frontmatter check, BUT STILL blocks empty content, surrogates, and secrets!
        raw_unvalidated = "# Scratch migration note without frontmatter\n- valid when validate=False\n"
        res_unval = atomic_write_memory(
            self.cfg,
            "projects/scratch.md",
            raw_unvalidated,
            validate=False,
        )
        self.assertEqual(res_unval["rel_path"], "projects/scratch.md")

        for empty_val in ("", "   ", "\n\t\r\n  "):
            with self.assertRaises(ValidationError):
                atomic_write_memory(
                    self.cfg,
                    "projects/scratch.md",
                    empty_val,
                    validate=False,
                )

        with self.assertRaises(ValidationError):
            atomic_write_memory(
                self.cfg,
                "projects/scratch.md",
                "# Bad surrogate \ud800\n",
                validate=False,
            )

        secret_payload = "token = '" + "ghp_" + ("Z9y8X7w6V5" * 4) + "'\n"
        with self.assertRaises(SecretDetectedError):
            atomic_write_memory(
                self.cfg,
                "projects/scratch.md",
                secret_payload,
                validate=False,
            )

    def test_bom_stripping_and_bare_cr_normalization_on_disk(self) -> None:
        cr_note = (
            "\ufeff---\r"
            "description: Classic CR and BOM normalization check\r\n"
            "---\r"
            "# Normalization\r"
            "- Bullet one\r"
            "- Bullet two"
        )
        res = atomic_write_memory(self.cfg, "topics/cr-bom.md", cr_note)
        raw_disk = Path(res["abs_path"]).read_bytes()
        self.assertNotIn(b"\r", raw_disk)
        self.assertFalse(raw_disk.startswith(b"\xef\xbb\xbf"))
        self.assertEqual(res["lines"], 6)

    def test_fifo_and_directory_targets_rejected_without_blocking(self) -> None:
        fifo_path = self.cfg.memory_dir / "topics" / "trap_pipe.md"
        os.mkfifo(fifo_path)

        dir_target = self.cfg.memory_dir / "topics" / "trap_dir.md"
        dir_target.mkdir()

        valid_note = "---\ndescription: Valid note\n---\n# Body\n- text\n"

        def _timeout_handler(signum: int, frame: object) -> None:
            raise TimeoutError("Blocked opening FIFO!")

        old_handler = signal.signal(signal.SIGALRM, _timeout_handler)
        signal.alarm(2)
        try:
            for bad_rel in ("topics/trap_pipe.md", "topics/trap_dir.md"):
                with self.assertRaises(ValidationError):
                    atomic_write_memory(self.cfg, bad_rel, valid_note)
                with self.assertRaises(ValidationError):
                    atomic_write_memory(self.cfg, bad_rel, valid_note, expected_sha256="0" * 64)
                with self.assertRaises(ValidationError):
                    read_memory(self.cfg, bad_rel)
                with self.assertRaises(ValidationError):
                    delete_memory(self.cfg, bad_rel)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

    def test_delete_memory_occ_and_safety_guards(self) -> None:
        note = "---\ndescription: Ephemeral incident note\n---\n# Incident\n- Resolved.\n"
        written = atomic_write_memory(self.cfg, "projects/sub/ephemeral.md", note)

        # Mismatched expected_sha256 raises ConflictError and keeps file intact
        with self.assertRaises(ConflictError):
            delete_memory(
                self.cfg,
                "projects/sub/ephemeral.md",
                expected_sha256="f" * 64,
            )
        self.assertTrue(Path(written["abs_path"]).is_file())

        # Matching expected_sha256 unlinks cleanly and returns contract dict
        deleted = delete_memory(
            self.cfg,
            "projects/sub/ephemeral.md",
            expected_sha256=written["sha256"].upper(),
        )
        self.assertEqual(
            deleted,
            {
                "rel_path": "projects/sub/ephemeral.md",
                "abs_path": written["abs_path"],
                "deleted": True,
                "sha256": written["sha256"],
            },
        )
        self.assertFalse(Path(written["abs_path"]).exists())

        # Deleting a missing file raises MemoryNotFoundError (both FileNotFoundError & StoreError)
        with self.assertRaises(FileNotFoundError):
            delete_memory(self.cfg, "projects/sub/ephemeral.md")
        with self.assertRaises(MemoryNotFoundError):
            delete_memory(self.cfg, "projects/sub/ephemeral.md")

        # Deleting outside topics/projects or escaping memory_dir is blocked
        archive_dir = self.cfg.memory_dir / "archive"
        archive_dir.mkdir(exist_ok=True)
        (archive_dir / "keep.md").write_text(note, encoding="utf-8")
        with self.assertRaises(ValidationError):
            delete_memory(self.cfg, "archive/keep.md")
        self.assertTrue((archive_dir / "keep.md").is_file())

        with self.assertRaises(PathTraversalError):
            delete_memory(self.cfg, "../outside.md")

    def test_shared_mount_2775_and_0664_permissions_across_umasks(self) -> None:
        shared_mem = self.root / "shared_group_mount"
        shared_mem.mkdir()
        os.chmod(shared_mem, 0o2775)

        shared_cfg = NremConfig(
            config_path=self.root / "shared_cfg.json",
            state_dir=self.root / "shared_state",
            memory_dir=shared_mem,
        )

        old_umask = os.umask(0o077)
        try:
            ensure_memory_dirs(shared_cfg)
            self.assertEqual(stat.S_IMODE((shared_mem / "topics").stat().st_mode), 0o2775)
            self.assertEqual(stat.S_IMODE((shared_mem / "projects").stat().st_mode), 0o2775)

            # New file under umask 0077 inside 2775 dir gets 0664
            note_v1 = "---\ndescription: Shared group note v1\n---\n# Shared\n- v1\n"
            w1 = atomic_write_memory(shared_cfg, "topics/shared-note.md", note_v1)
            p1 = Path(w1["abs_path"])
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o664)

            # Switch to daemon umask 0022: overwrite preserves 0664, nested subdirs get 2775
            os.umask(0o022)
            note_v2 = "---\ndescription: Shared group note v2\n---\n# Shared\n- v2\n"
            atomic_write_memory(shared_cfg, "topics/shared-note.md", note_v2)
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o664)

            nested = atomic_write_memory(
                shared_cfg,
                "projects/nested_sub/deep_dir/architecture.md",
                note_v1,
            )
            nested_path = Path(nested["abs_path"])
            self.assertEqual(
                stat.S_IMODE((shared_mem / "projects" / "nested_sub").stat().st_mode),
                0o2775,
            )
            self.assertEqual(
                stat.S_IMODE((shared_mem / "projects" / "nested_sub" / "deep_dir").stat().st_mode),
                0o2775,
            )
            self.assertEqual(stat.S_IMODE(nested_path.stat().st_mode), 0o664)

            # Custom file mode (e.g. 0640) on an existing file is also preserved on overwrite
            os.chmod(p1, 0o640)
            atomic_write_memory(shared_cfg, "topics/shared-note.md", note_v1)
            self.assertEqual(stat.S_IMODE(p1.stat().st_mode), 0o640)
        finally:
            os.umask(old_umask)

    def test_eight_thread_atomic_write_memory_contention(self) -> None:
        def writer(thread_idx: int) -> None:
            for iteration in range(25):
                body = (
                    f"---\n"
                    f"description: Contended concurrent write from worker {thread_idx} step {iteration}\n"
                    f"---\n"
                    f"# Contended Note\n"
                    f"- Worker {thread_idx} iteration {iteration}\n"
                )
                atomic_write_memory(self.cfg, "topics/contended.md", body)

        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(writer, idx) for idx in range(8)]
            for fut in futures:
                fut.result()

        final_doc = read_memory(self.cfg, "topics/contended.md")
        self.assertIn("Contended concurrent write", final_doc["meta"]["description"])
        leftovers = list((self.cfg.memory_dir / "topics").glob(".*tmp*"))
        self.assertEqual(leftovers, [])

    def test_read_memory_allows_any_subdir_under_memory_dir_and_blocks_escape(self) -> None:
        readonly_dir = self.cfg.memory_dir / "archive"
        readonly_dir.mkdir(parents=True, exist_ok=True)
        legacy_file = readonly_dir / "legacy-note.md"
        legacy_file.write_text(
            "---\ndescription: Archived architecture note\n---\n# Legacy\n",
            encoding="utf-8",
        )
        doc = read_memory(self.cfg, "archive/legacy-note.md")
        self.assertEqual(doc["rel_path"], "archive/legacy-note.md")
        self.assertEqual(doc["meta"]["description"], "Archived architecture note")

        with self.assertRaises(PathTraversalError):
            read_memory(self.cfg, "../outside.md")

        with self.assertRaises(FileNotFoundError):
            read_memory(self.cfg, "topics/does-not-exist.md")
        with self.assertRaises(StoreError):
            read_memory(self.cfg, "topics/does-not-exist.md")

    def test_atomic_write_cleans_up_temp_file_on_replace_failure(self) -> None:
        content = "---\ndescription: Temp cleanup verification\n---\n# Cleanup\n"
        with mock.patch("nrem.store.os.replace", side_effect=OSError("simulated fs error")):
            with self.assertRaises(OSError):
                atomic_write_memory(self.cfg, "topics/fail.md", content)

        self.assertFalse((self.cfg.memory_dir / "topics" / "fail.md").exists())
        leftovers = list((self.cfg.memory_dir / "topics").glob(".*tmp*"))
        self.assertEqual(leftovers, [])

    def test_sshfs_fuse_unsupported_fsync_tolerated_while_io_errors_raise(self) -> None:
        unsupported_errnos = (
            errno.EINVAL,
            errno.ENOSYS,
            errno.EOPNOTSUPP,
            getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
        )
        for idx, code in enumerate(unsupported_errnos):
            note = (
                f"---\n"
                f"description: SSHFS mount fsync errno {code} resilience check {idx}\n"
                f"---\n"
                f"# SSHFS Write {idx}\n"
                f"- Mount without fsync@openssh.com succeeds cleanly.\n"
            )
            with self.subTest(errno_code=code):
                with mock.patch(
                    "nrem.store.os.fsync",
                    side_effect=OSError(code, "fsync unsupported on remote SFTP mount"),
                ):
                    res = atomic_write_memory(self.cfg, "topics/sshfs-note.md", note)
                loaded = read_memory(self.cfg, "topics/sshfs-note.md")
                self.assertEqual(loaded["sha256"], res["sha256"])
                self.assertEqual(loaded["content"], note)
                self.assertEqual(list((self.cfg.memory_dir / "topics").glob(".*tmp*")), [])

        # Real storage failures (ENOSPC, EIO, EROFS) MUST still raise, unlink .tmp.*, and preserve prior file!
        baseline = read_memory(self.cfg, "topics/sshfs-note.md")
        for fatal_code in (errno.ENOSPC, errno.EIO, errno.EROFS):
            with self.subTest(fatal_errno=fatal_code):
                with mock.patch(
                    "nrem.store.os.fsync",
                    side_effect=OSError(fatal_code, "simulated storage hardware/quota failure"),
                ):
                    with self.assertRaises(OSError) as ctx:
                        atomic_write_memory(
                            self.cfg,
                            "topics/sshfs-note.md",
                            "---\ndescription: Should not land\n---\n# Aborted\n- disk error\n",
                        )
                self.assertEqual(ctx.exception.errno, fatal_code)
                self.assertEqual(list((self.cfg.memory_dir / "topics").glob(".*tmp*")), [])
                self.assertEqual(read_memory(self.cfg, "topics/sshfs-note.md")["sha256"], baseline["sha256"])

    def test_sshfs_sftp_v3_replace_existing_file_fallback_and_rollback(self) -> None:
        real_replace = os.replace
        note_v1 = "---\ndescription: Initial SFTP v3 note\n---\n# Note\n- v1\n"
        note_v2 = "---\ndescription: Updated SFTP v3 note EPERM\n---\n# Note\n- v2\n"
        note_v3 = "---\ndescription: Updated SFTP v3 note EEXIST\n---\n# Note\n- v3\n"

        def sftp_v3_no_overwrite_eperm(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            if Path(dst).exists():
                raise PermissionError(errno.EPERM, "SFTP v3 SSH_FX_FAILURE on existing target")
            real_replace(src, dst)

        def sftp_v3_no_overwrite_eexist(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            if Path(dst).exists():
                raise FileExistsError(errno.EEXIST, "FUSE rename onto existing target rejected")
            real_replace(src, dst)

        # 1. Initial create (dst absent) + overwrite under EPERM & EEXIST on existing dst
        with mock.patch("nrem.store.os.replace", side_effect=sftp_v3_no_overwrite_eperm):
            w1 = atomic_write_memory(self.cfg, "topics/sftp-v3.md", note_v1)
            self.assertEqual(read_memory(self.cfg, "topics/sftp-v3.md")["content"], note_v1)

            w2 = atomic_write_memory(
                self.cfg,
                "topics/sftp-v3.md",
                note_v2,
                expected_sha256=w1["sha256"],
            )
            self.assertEqual(read_memory(self.cfg, "topics/sftp-v3.md")["content"], note_v2)

        with mock.patch("nrem.store.os.replace", side_effect=sftp_v3_no_overwrite_eexist):
            w3 = atomic_write_memory(
                self.cfg,
                "topics/sftp-v3.md",
                note_v3,
                expected_sha256=w2["sha256"],
            )
            self.assertEqual(read_memory(self.cfg, "topics/sftp-v3.md")["content"], note_v3)

        topics_dir = self.cfg.memory_dir / "topics"
        self.assertEqual(list(topics_dir.glob(".*tmp*")), [])
        self.assertEqual(list(topics_dir.glob(".*bak*")), [])

        # 2. Genuine EPERM (even staging dst -> .bak fails, or dst does not exist) must raise cleanly
        with mock.patch(
            "nrem.store.os.replace",
            side_effect=PermissionError(errno.EPERM, "read-only directory permission denied"),
        ):
            with self.assertRaises(PermissionError):
                atomic_write_memory(self.cfg, "topics/new-denied.md", note_v1)
            with self.assertRaises(PermissionError):
                atomic_write_memory(self.cfg, "topics/sftp-v3.md", note_v1)

        self.assertFalse((topics_dir / "new-denied.md").exists())
        self.assertEqual(read_memory(self.cfg, "topics/sftp-v3.md")["sha256"], w3["sha256"])
        self.assertEqual(list(topics_dir.glob(".*tmp*")), [])
        self.assertEqual(list(topics_dir.glob(".*bak*")), [])

        # 3. Mid-fallback failure (dst -> .bak succeeds, tmp -> dst fails with EIO) rolls back .bak -> dst
        call_num = 0

        def fail_on_promote(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                raise PermissionError(errno.EPERM, "SFTP v3 existing target")
            if call_num == 2:
                # Stage dst -> .bak succeeds
                real_replace(src, dst)
                return
            if call_num == 3:
                # Promote tmp -> dst fails mid-flight
                raise OSError(errno.EIO, "network transport dropped during promote")
            # Rollback .bak -> dst succeeds
            real_replace(src, dst)

        with mock.patch("nrem.store.os.replace", side_effect=fail_on_promote):
            with self.assertRaises(OSError) as io_ctx:
                atomic_write_memory(self.cfg, "topics/sftp-v3.md", note_v1)
        self.assertEqual(ctx_io_check := io_ctx.exception.errno, errno.EIO)
        self.assertEqual(ctx_io_check, errno.EIO)
        self.assertEqual(read_memory(self.cfg, "topics/sftp-v3.md")["sha256"], w3["sha256"])
        self.assertEqual(list(topics_dir.glob(".*tmp*")), [])
        self.assertEqual(list(topics_dir.glob(".*bak*")), [])

    def test_unmounted_bare_mountpoint_blocks_atomic_write_while_empty_install_succeeds(self) -> None:
        note = "---\ndescription: Offline mountpoint protection test\n---\n# Offline Guard\n- Safe.\n"

        # 1. Brand-new empty install (no index.sqlite, missing memory_dir) creates topics/ & projects/ normally
        fresh_no_db = NremConfig(
            config_path=self.root / "fresh1_cfg.json",
            state_dir=self.root / "fresh1_state",
            memory_dir=self.root / "fresh1_mem",
        )
        self.assertFalse(fresh_no_db.db_path.exists())
        self.assertFalse(fresh_no_db.memory_dir.exists())
        w_fresh1 = atomic_write_memory(fresh_no_db, "topics/bootstrap.md", note, expected_sha256="")
        self.assertTrue(Path(w_fresh1["abs_path"]).is_file())

        # 2. Brand-new empty install (index.sqlite exists with 0 rows, bare memory_dir) also succeeds
        fresh_empty_db = NremConfig(
            config_path=self.root / "fresh2_cfg.json",
            state_dir=self.root / "fresh2_state",
            memory_dir=self.root / "fresh2_mem",
        )
        fresh_empty_db.memory_dir.mkdir(parents=True)
        conn_empty = open_db(fresh_empty_db)
        conn_empty.close()
        shutil.rmtree(fresh_empty_db.memory_dir)
        fresh_empty_db.memory_dir.mkdir(parents=True)
        self.assertEqual(list(fresh_empty_db.memory_dir.iterdir()), [])
        w_fresh2 = atomic_write_memory(fresh_empty_db, "projects/init.md", note, expected_sha256="")
        self.assertTrue(Path(w_fresh2["abs_path"]).is_file())

        # 3. Populate index.sqlite with >= 1 cached row, then simulate unmounted missing & bare memory_dir
        mounted_cfg = NremConfig(
            config_path=self.root / "mounted_cfg.json",
            state_dir=self.root / "mounted_state",
            memory_dir=self.root / "mounted_mem",
        )
        conn = open_db(mounted_cfg)
        try:
            written_orig = atomic_write_memory(mounted_cfg, "topics/existing.md", note)
            self.assertEqual(sync_index(conn, mounted_cfg)["total"], 1)
        finally:
            conn.close()

        backup_dir = self.root / "mounted_mem_backup"
        shutil.move(str(mounted_cfg.memory_dir), str(backup_dir))

        # Case A: memory_dir missing (`ENOENT`) while index.sqlite caches rows -> ENOTCONN
        for occ_sha in (None, "", written_orig["sha256"]):
            with self.subTest(case="missing_dir", expected_sha256=occ_sha):
                with self.assertRaises(OSError) as err_ctx:
                    atomic_write_memory(
                        mounted_cfg,
                        "topics/existing.md",
                        note,
                        expected_sha256=occ_sha,
                    )
                self.assertNotIsInstance(err_ctx.exception, ConflictError)
                self.assertEqual(err_ctx.exception.errno, errno.ENOTCONN)
                self.assertIn("Refusing to write to unmounted bare memory_dir", str(err_ctx.exception))
        self.assertFalse(mounted_cfg.memory_dir.exists())

        # Case B: empty bare mountpoint directory (no topics/, no projects/, 0 .md files) -> ENOTCONN
        mounted_cfg.memory_dir.mkdir(parents=True)
        for occ_sha in (None, "", written_orig["sha256"]):
            with self.subTest(case="bare_dir", expected_sha256=occ_sha):
                with self.assertRaises(OSError) as bare_ctx:
                    atomic_write_memory(
                        mounted_cfg,
                        "topics/existing.md",
                        note,
                        expected_sha256=occ_sha,
                    )
                self.assertNotIsInstance(bare_ctx.exception, ConflictError)
                self.assertEqual(bare_ctx.exception.errno, errno.ENOTCONN)
        # Zero local subdirectories created inside the bare mountpoint, so cached SQLite rows survive sync_index!
        self.assertEqual(list(mounted_cfg.memory_dir.iterdir()), [])
        verify_conn = open_db(mounted_cfg)
        try:
            self.assertEqual(
                sync_index(verify_conn, mounted_cfg),
                {"total": 1, "updated": 0, "removed": 0},
            )
        finally:
            verify_conn.close()

    def test_internal_dotdot_symlink_escape_blocked_across_store_ops(self) -> None:
        victim_content = "---\ndescription: Protected victim note\n---\n# Victim\n- Must remain intact.\n"
        attacker_content = "---\ndescription: Attacker overwrite payload\n---\n# Overwritten\n- Bad.\n"
        victim_res = atomic_write_memory(self.cfg, "topics/victim.md", victim_content)
        victim_path = Path(victim_res["abs_path"])

        alias_link = self.cfg.memory_dir / "topics" / "alias.md"
        alias_link.symlink_to(victim_path)

        sym_subdir = self.cfg.memory_dir / "topics" / "symdir"
        sym_subdir.symlink_to(self.cfg.memory_dir / "topics")

        bypass_targets: list[str | Path] = [
            "topics/../topics/alias.md",
            "projects/../topics/alias.md",
            self.cfg.memory_dir / "topics" / ".." / "topics" / "alias.md",
            "topics/symdir/victim.md",
            "topics/symdir/../alias.md",
            "topics/symdir/../victim.md",
        ]
        for bad_target in bypass_targets:
            with self.subTest(target=str(bad_target)):
                with self.assertRaises(ValidationError):
                    resolve_memory_rel_path(self.cfg.memory_dir, bad_target)
                with self.assertRaises(ValidationError):
                    atomic_write_memory(self.cfg, bad_target, attacker_content)
                with self.assertRaises(ValidationError):
                    delete_memory(self.cfg, bad_target)
                with self.assertRaises(ValidationError):
                    read_memory(self.cfg, bad_target)

        self.assertTrue(victim_path.is_file())
        self.assertEqual(victim_path.read_text(encoding="utf-8"), victim_content)

    def test_read_regular_file_bytes_propagates_mount_io_oserrors(self) -> None:
        note = "---\ndescription: Mount IO error propagation check\n---\n# IO Note\n- Content.\n"
        written = atomic_write_memory(self.cfg, "topics/io-prop.md", note)

        for io_code in (errno.EIO, errno.ENOTCONN, errno.ESTALE, errno.ETIMEDOUT):
            with self.subTest(io_errno=io_code):
                with mock.patch(
                    "nrem.store.os.open",
                    side_effect=OSError(io_code, "remote transport offline"),
                ):
                    for fn in (
                        lambda: read_memory(self.cfg, "topics/io-prop.md"),
                        lambda: delete_memory(self.cfg, "topics/io-prop.md"),
                        lambda: atomic_write_memory(
                            self.cfg,
                            "topics/io-prop.md",
                            note,
                            expected_sha256=written["sha256"],
                        ),
                    ):
                        with self.assertRaises(OSError) as ctx:
                            fn()
                        self.assertNotIsInstance(ctx.exception, StoreError)
                        self.assertEqual(ctx.exception.errno, io_code)

        # Symlink / special-file open failures (ELOOP, ENXIO) still map to ValidationError
        for validation_code in (errno.ELOOP, errno.ENXIO):
            with self.subTest(validation_errno=validation_code):
                with mock.patch(
                    "nrem.store.os.open",
                    side_effect=OSError(validation_code, "non-regular or symlink open blocked"),
                ):
                    with self.assertRaises(ValidationError):
                        read_memory(self.cfg, "topics/io-prop.md")
                    with self.assertRaises(ValidationError):
                        delete_memory(self.cfg, "topics/io-prop.md")

    def test_synthetic_0777_acl_mount_skips_fchmod_and_strips_exec_preservation(self) -> None:
        acl_mem = self.root / "acl_0777_mount"
        (acl_mem / "topics").mkdir(parents=True)
        os.chmod(acl_mem, 0o0777)
        os.chmod(acl_mem / "topics", 0o0777)

        acl_cfg = NremConfig(
            config_path=self.root / "acl_cfg.json",
            state_dir=self.root / "acl_state",
            memory_dir=acl_mem,
        )
        note_v1 = "---\ndescription: Synthetic 0777 ACL mount v1\n---\n# ACL\n- v1\n"
        note_v2 = "---\ndescription: Synthetic 0777 ACL mount v2\n---\n# ACL\n- v2\n"

        with mock.patch("nrem.store.os.fchmod") as mock_fchmod:
            w1 = atomic_write_memory(acl_cfg, "topics/acl-note.md", note_v1)
            mock_fchmod.assert_not_called()

        note_path = Path(w1["abs_path"])
        os.chmod(note_path, 0o0777)
        self.assertEqual(stat.S_IMODE(note_path.stat().st_mode), 0o0777)

        old_umask = os.umask(0o022)
        try:
            with mock.patch("nrem.store.os.fchmod") as mock_fchmod_overwrite:
                atomic_write_memory(acl_cfg, "topics/acl-note.md", note_v2)
                mock_fchmod_overwrite.assert_not_called()
            new_mode = stat.S_IMODE(note_path.stat().st_mode)
            self.assertEqual(new_mode & 0o111, 0)
        finally:
            os.umask(old_umask)


if __name__ == "__main__":
    unittest.main()
