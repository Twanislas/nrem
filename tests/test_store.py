"""Unit tests for Phase 2.9 store unmounted bare-mountpoint ENOTCONN parity on read/delete."""

from __future__ import annotations

import errno
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from nrem import cli, store
from nrem.config import load_config
from nrem.index import open_db, sync_index
from nrem.store import MemoryNotFoundError, PathTraversalError


def _valid_note(description: str, body: str) -> str:
    return f"---\ndescription: {description}\n---\n\n{body.strip()}\n"


class TestStoreUnmountedMountpointPhase29(unittest.TestCase):
    def _make_cfg(self, root: Path):
        mem_dir = root / "mnt" / "memory"
        state_dir = root / "state"
        cfg_path = root / "config.json"
        cfg_path.write_text(
            json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
            encoding="utf-8",
        )
        return load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)

    def test_fresh_empty_install_raises_memory_not_found_not_enotconn(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            cfg.memory_dir.mkdir(parents=True, exist_ok=True)
            # Zero cached rows in SQLite -> healthy empty directory, NOT an unmounted mountpoint
            with self.assertRaises(MemoryNotFoundError):
                store.read_memory(cfg, "topics/missing.md")
            with self.assertRaises(MemoryNotFoundError):
                store.delete_memory(cfg, "topics/missing.md")

    def test_unmounted_bare_or_missing_mountpoint_raises_enotconn_on_read_delete_and_write(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)

            # Seed corpus and sync local SQLite index so `index.sqlite` has cached rows
            write_res = store.atomic_write_memory(
                cfg,
                "topics/failover.md",
                _valid_note("Failover runbook.", "# Failover\n- Keep warm SQLite cache.\n"),
            )
            conn = open_db(cfg)
            try:
                stats = sync_index(conn, cfg)
                self.assertEqual(stats["total"], 1)
            finally:
                conn.close()

            # Simulate both: (a) empty bare mountpoint dir, and (b) missing mountpoint dir
            for mode in ("empty-bare-dir", "missing-dir"):
                with self.subTest(mount_state=mode):
                    if cfg.memory_dir.exists():
                        shutil.rmtree(cfg.memory_dir)
                    if mode == "empty-bare-dir":
                        cfg.memory_dir.mkdir(parents=True, mode=0o700)

                    # 1. Path traversal validation STILL runs first before mountpoint checks
                    with self.assertRaises(PathTraversalError):
                        store.read_memory(cfg, "../outside.md")
                    with self.assertRaises(PathTraversalError):
                        store.delete_memory(cfg, "../outside.md")

                    # 2. `read_memory` raises OSError(ENOTCONN) instead of misleading MemoryNotFoundError
                    with self.assertRaises(OSError) as read_ctx:
                        store.read_memory(cfg, "topics/failover.md")
                    self.assertEqual(read_ctx.exception.errno, errno.ENOTCONN)
                    self.assertIn("unmounted bare memory_dir", str(read_ctx.exception))

                    # 3. `delete_memory` raises OSError(ENOTCONN) (with or without expected_sha256)
                    for sha in (None, write_res["sha256"]):
                        with self.assertRaises(OSError) as del_ctx:
                            store.delete_memory(cfg, "topics/failover.md", expected_sha256=sha)
                        self.assertEqual(del_ctx.exception.errno, errno.ENOTCONN)
                        self.assertIn("unmounted bare memory_dir", str(del_ctx.exception))

                    # 4. `atomic_write_memory` also raises OSError(ENOTCONN) (consistent behavior)
                    with self.assertRaises(OSError) as write_ctx:
                        store.atomic_write_memory(
                            cfg,
                            "topics/new.md",
                            _valid_note("New note.", "# New\n- Blocked while unmounted.\n"),
                        )
                    self.assertEqual(write_ctx.exception.errno, errno.ENOTCONN)

            # Restore empty bare mountpoint and verify CLI `nrem read` & `nrem delete` exit 1 with OSError
            # AND preserve the cached row in `index.sqlite`!
            cfg.memory_dir.mkdir(parents=True, exist_ok=True)
            for subcmd in (["read", "topics/failover.md", "--json"], ["delete", "topics/failover.md", "--json"]):
                out_buf = io.StringIO()
                err_buf = io.StringIO()
                with (
                    mock.patch.dict("os.environ", {"NREM_CONFIG": str(root / "config.json")}, clear=False),
                    mock.patch("sys.stdout", out_buf),
                    mock.patch("sys.stderr", err_buf),
                ):
                    rc = cli.main(subcmd)
                self.assertEqual(rc, 1, msg=str(subcmd))
                payload = json.loads(out_buf.getvalue())
                self.assertEqual(payload["status"], "error")
                self.assertEqual(payload["error_type"], "OSError")
                self.assertIn("unmounted bare memory_dir", payload["error"])

            conn_check = open_db(cfg)
            try:
                row_count = conn_check.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
                self.assertEqual(row_count, 1)
            finally:
                conn_check.close()


class TestStoreLazySecretsImport(unittest.TestCase):
    """Verify `nrem.store` defers `nrem.secrets` until write/validate while preserving patching."""

    def _run_py_json(self, code: str) -> dict[str, object]:
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env = dict(os.environ)
        env["PYTHONPATH"] = repo_src
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Subprocess failed:\n{proc.stderr}")
        return json.loads(proc.stdout)

    def test_read_and_parse_do_not_import_secrets_while_writes_and_patches_work(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_dir = root / "memory"
            topics_dir = mem_dir / "topics"
            topics_dir.mkdir(parents=True)
            (topics_dir / "note.md").write_text(
                _valid_note("Read-only note.", "# Read Only\n- Safe prose.\n"),
                encoding="utf-8",
            )
            state_dir = root / "state"
            cfg_path = root / "config.json"
            cfg_path.write_text(
                json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
                encoding="utf-8",
            )

            res = self._run_py_json(
                f"""
import json, sys
from pathlib import Path
from unittest import mock
from nrem.config import load_config
import nrem.store as store

after_import = 'nrem.secrets' in sys.modules
meta, body = store.parse_frontmatter('---\\ndescription: Hi\\n---\\n\\n# Title\\nBody\\n')
title = store.extract_title(body, 'topics/note.md')
cfg = load_config(config_path=Path({str(cfg_path)!r}), memory_dir=Path({str(mem_dir)!r}), state_dir=Path({str(state_dir)!r}))
read_res = store.read_memory(cfg, 'topics/note.md')
after_read = 'nrem.secrets' in sys.modules

# Patching nrem.store.assert_no_secrets BEFORE any write works cleanly.
calls = []
with mock.patch('nrem.store.assert_no_secrets', side_effect=calls.append):
    store.validate_memory_content('---\\ndescription: Mocked\\n---\\n\\n# Body\\nOK\\n')
patched_before_write_calls = len(calls)
dict_clean_after_unpatch = 'assert_no_secrets' not in store.__dict__

# Direct import compatibility via module __getattr__.
from nrem.store import assert_no_secrets as imported_fn
import nrem.secrets as secrets_mod
attr_matches = imported_fn is secrets_mod.assert_no_secrets

# Real write still enforces Zero-Secrets via nrem.secrets.
secret_blocked = False
try:
    store.atomic_write_memory(
        cfg,
        'topics/blocked.md',
        '---\\ndescription: Leak\\n---\\n\\n# Leak\\ntoken = ghp_' + ('A1b2C3d4E5' * 4) + '\\n',
    )
except secrets_mod.SecretDetectedError:
    secret_blocked = True

# Patching nrem.store.assert_no_secrets AFTER normal use also works cleanly.
calls2 = []
with mock.patch('nrem.store.assert_no_secrets', side_effect=calls2.append):
    store.atomic_write_memory(
        cfg,
        'topics/patched.md',
        '---\\ndescription: Patched write\\n---\\n\\n# Patched\\nOK\\n',
    )
patched_after_write_calls = len(calls2)

print(json.dumps({{
    'after_import': after_import,
    'after_read': after_read,
    'title': title,
    'read_rel': read_res['rel_path'],
    'patched_before_write_calls': patched_before_write_calls,
    'dict_clean_after_unpatch': dict_clean_after_unpatch,
    'attr_matches': attr_matches,
    'secret_blocked': secret_blocked,
    'patched_after_write_calls': patched_after_write_calls,
}}))
"""
            )
            self.assertFalse(res["after_import"])
            self.assertFalse(res["after_read"])
            self.assertEqual(res["title"], "Title")
            self.assertEqual(res["read_rel"], "topics/note.md")
            self.assertGreaterEqual(res["patched_before_write_calls"], 1)
            self.assertTrue(res["dict_clean_after_unpatch"])
            self.assertTrue(res["attr_matches"])
            self.assertTrue(res["secret_blocked"])
            self.assertGreaterEqual(res["patched_after_write_calls"], 1)


if __name__ == "__main__":
    unittest.main()
