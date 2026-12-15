"""Unit tests for nrem.index and nrem.eval."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import errno
import io
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import unicodedata
import unittest
from unittest import mock

from nrem.config import NremConfig, save_config
from nrem.eval import (
    SYNTHETIC_CASES,
    SYNTHETIC_CORPUS,
    SYNTHETIC_NEGATIVES,
    main as eval_main,
    run_eval,
)
from nrem.index import (
    ANAPHORIC_FOLLOWUP_CUES,
    FOLLOWUP_GENERIC_WORDS,
    FOLLOWUP_WEAK_SIM_MAX,
    INDEX_SCHEMA_VERSION,
    STOPWORDS,
    analyze_followup_tokens,
    apply_idf,
    build_feature_vector,
    build_fts_query,
    build_idf,
    cosine_sim,
    format_ambient_memory_block,
    has_cached_memories,
    hybrid_search,
    is_unmounted_bare_mountpoint,
    list_memories,
    open_db,
    select_ambient,
    sync_index,
)
import nrem.store as nrem_store


def _make_cfg(root: Path, *, memory_dir: Path | None = None, state_dir: Path | None = None) -> NremConfig:
    return NremConfig(
        config_path=root / "config.json",
        state_dir=state_dir or (root / "state"),
        memory_dir=memory_dir or (root / "memory"),
    )


def _write_md(memory_dir: Path, rel_path: str, content: str) -> Path:
    dest = memory_dir / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(content, encoding="utf-8")
    return dest


def _multiprocess_open_sync_worker(args: tuple[str, str, str]) -> tuple[int, int, str]:
    cfg_path_str, state_dir_str, mem_dir_str = args
    cfg = NremConfig(
        config_path=Path(cfg_path_str),
        state_dir=Path(state_dir_str),
        memory_dir=Path(mem_dir_str),
    )
    conn = open_db(cfg)
    try:
        stats = sync_index(conn, cfg)
        hits = hybrid_search(conn, cfg, "PgBouncer transaction pooling", top_k=3, sync=False)
        ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
        top = hits[0]["rel_path"] if hits else ""
        return ver, stats["total"], top
    finally:
        conn.close()


class TestFeatureVectorsAndFts(unittest.TestCase):
    def test_stopwords_include_conversational_acknowledgements_and_audited_french(self) -> None:
        self.assertGreaterEqual(len(STOPWORDS), 200)
        for word in (
            "yep", "yeah", "yes", "ahead", "okay", "ok", "thanks", "thank", "sure", "please",
            "ca", "et", "dans", "mes", "avec", "les", "qui", "pour", "tout", "ce", "du", "oui", "non",
        ):
            self.assertIn(word, STOPWORDS)
        for excluded in ("car", "ses", "mon", "ont", "eu", "sa", "si", "os", "ip", "ai", "fin", "son"):
            self.assertNotIn(excluded, STOPWORDS)

    def test_analyze_followup_tokens_constants_and_bilingual_parity(self) -> None:
        self.assertEqual(FOLLOWUP_WEAK_SIM_MAX, 0.08)
        self.assertIn("apply", FOLLOWUP_GENERIC_WORDS)
        self.assertIn("applique", FOLLOWUP_GENERIC_WORDS)
        self.assertIn("that", ANAPHORIC_FOLLOWUP_CUES)
        self.assertIn("cela", ANAPHORIC_FOLLOWUP_CUES)

        self.assertEqual(analyze_followup_tokens("go ahead"), (True, True, ""))
        self.assertEqual(analyze_followup_tokens("oui, vas-y"), (True, True, ""))
        self.assertEqual(analyze_followup_tokens("c'est bon"), (True, True, ""))
        self.assertEqual(analyze_followup_tokens("redémarré, tout est bon ?"), (True, True, ""))
        self.assertEqual(analyze_followup_tokens("Restarted, are we good now ?"), (True, True, ""))

        all_gen, looks_fu, summary = analyze_followup_tokens(
            "Explique comment configurer PgBouncer avec des transactions et des verrous"
        )
        self.assertFalse(all_gen)
        self.assertFalse(looks_fu)
        self.assertIn("pgbouncer", summary)

    def test_feature_vector_normalization_and_empty_queries(self) -> None:
        self.assertEqual(build_feature_vector(""), {})
        self.assertEqual(build_feature_vector("yep go ahead thanks!"), {})

        vec = build_feature_vector("PostgreSQL PgBouncer transaction pooling")
        self.assertIn("w:pgbouncer", vec)
        self.assertIn("p:pgbou", vec)
        self.assertIn("g:pgbo", vec)
        norm_sq = sum(v * v for v in vec.values())
        self.assertAlmostEqual(norm_sq, 1.0, places=3)

    def test_idf_penalizes_unseen_off_topic_tokens(self) -> None:
        doc_a = build_feature_vector("wireguard pmtu mss clamping pppoe tunnel")
        doc_b = build_feature_vector("redis maxmemory eviction policy allkeys-lru")
        idf = build_idf([doc_a, doc_b])

        focused_q = apply_idf(build_feature_vector("wireguard pmtu clamping"), idf, 2)
        noisy_q = apply_idf(
            build_feature_vector("wireguard cinnamon sourdough frosting baking nutmeg"),
            idf,
            2,
        )
        doc_a_idf = apply_idf(doc_a, idf, 2)

        self.assertGreater(cosine_sim(focused_q, doc_a_idf), cosine_sim(noisy_q, doc_a_idf))

    def test_build_fts_query_deduplicates_filters_stopwords_and_caps_tokens(self) -> None:
        self.assertEqual(build_fts_query("yep, go ahead!"), "")
        q = build_fts_query("PgBouncer AND pgbouncer OR NOT transaction-pooling!")
        self.assertEqual(q, '"pgbouncer" OR "transaction" OR "pooling"')

        many_tokens = " ".join(f"tok_{i}" for i in range(140))
        capped = build_fts_query(many_tokens)
        self.assertEqual(len(capped.split(" OR ")), 100)

    def test_french_diacritics_and_multilingual_tokenization(self) -> None:
        for accented, expected_folded in (
            ("déjà", "deja"),
            ("été", "ete"),
            ("pâté", "pate"),
            ("réseau", "reseau"),
            ("café", "cafe"),
        ):
            with self.subTest(word=accented):
                self.assertEqual(build_fts_query(accented), f'"{expected_folded}"')
                nfd_word = unicodedata.normalize("NFD", accented)
                self.assertEqual(build_fts_query(nfd_word), f'"{expected_folded}"')
                vec = build_feature_vector(accented)
                self.assertIn(f"w:{expected_folded}", vec)

        # Japanese katakana with dakuten + CJK bigrams & Cyrillic tokens
        cjk_fts = build_fts_query("データベース")
        self.assertEqual(cjk_fts, '"データベース"')
        cjk_vec = build_feature_vector("高速なデータベース設計")
        self.assertIn("cjk:デー", cjk_vec)
        self.assertIn("cjk:ベー", cjk_vec)

        cyr_fts = build_fts_query("база данных")
        self.assertEqual(cyr_fts, '"база" OR "данных"')


class TestDatabaseLifecycleAndSync(unittest.TestCase):
    def test_open_db_pragmas_permissions_and_schema_v6(self) -> None:
        self.assertEqual(INDEX_SCHEMA_VERSION, 6)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                self.assertTrue((cfg.memory_dir / "topics").is_dir())
                self.assertTrue((cfg.memory_dir / "projects").is_dir())
                self.assertTrue(cfg.db_path.is_file())
                self.assertEqual(cfg.db_path.stat().st_mode & 0o777, 0o600)

                journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
                self.assertEqual(str(journal).lower(), "wal")
                busy = conn.execute("PRAGMA busy_timeout").fetchone()[0]
                self.assertEqual(int(busy), 5000)
                version = conn.execute("PRAGMA user_version").fetchone()[0]
                self.assertEqual(int(version), INDEX_SCHEMA_VERSION)

                cols = {
                    row[1]
                    for row in conn.execute("PRAGMA table_info(memories)").fetchall()
                }
                self.assertNotIn("abs_path", cols)
                self.assertIn("rel_path", cols)

                tables = {
                    row[0]
                    for row in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                for expected_table in ("memories", "memories_fts"):
                    self.assertIn(expected_table, tables)
                for dead_table in ("stop_hook_state", "pre_invocation_cache"):
                    self.assertNotIn(dead_table, tables)
            finally:
                conn.close()

            # Reopening a fresh v5 DB without dead tables takes the fast path cleanly
            conn_reopen = open_db(cfg)
            try:
                tables_after = {
                    row[0]
                    for row in conn_reopen.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertNotIn("stop_hook_state", tables_after)
                self.assertNotIn("pre_invocation_cache", tables_after)
            finally:
                conn_reopen.close()

    def test_schema_upgrade_from_v4_and_legacy_v5_dbs_with_dead_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. Legacy v4 DB containing `stop_hook_state` + `pre_invocation_cache`:
            #    rebuilds `memories`/`memories_fts` while preserving pre-existing legacy tables cleanly.
            cfg = _make_cfg(root / "v4-with-legacy")
            cfg.state_dir.mkdir(parents=True, exist_ok=True)

            legacy = sqlite3.connect(str(cfg.db_path))
            legacy.executescript(
                """
                PRAGMA user_version = 4;
                CREATE TABLE memories (
                    rel_path TEXT PRIMARY KEY,
                    abs_path TEXT NOT NULL
                );
                INSERT INTO memories VALUES ('topics/stale.md', '/old/path/topics/stale.md');
                CREATE TABLE stop_hook_state (
                    conversation_id TEXT PRIMARY KEY,
                    last_user_step_key TEXT NOT NULL,
                    nudged_at TEXT NOT NULL
                );
                INSERT INTO stop_hook_state VALUES ('conv-1', 'step-abc', '2026-01-01T00:00:00Z');
                CREATE TABLE pre_invocation_cache (
                    conversation_id TEXT PRIMARY KEY,
                    last_user_step_key TEXT NOT NULL,
                    cached_response_json TEXT NOT NULL,
                    cached_at TEXT NOT NULL
                );
                INSERT INTO pre_invocation_cache VALUES ('conv-1', 'step-abc', '{}', '2026-01-01T00:00:00Z');
                """
            )
            legacy.close()

            conn = open_db(cfg)
            try:
                self.assertEqual(
                    int(conn.execute("PRAGMA user_version").fetchone()[0]),
                    INDEX_SCHEMA_VERSION,
                )
                cols = {row[1] for row in conn.execute("PRAGMA table_info(memories)").fetchall()}
                self.assertNotIn("abs_path", cols)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)

                preserved = conn.execute(
                    "SELECT last_user_step_key FROM stop_hook_state WHERE conversation_id = 'conv-1'"
                ).fetchone()
                self.assertIsNotNone(preserved)
                self.assertEqual(preserved[0], "step-abc")
            finally:
                conn.close()

            # 2. Legacy v4 DB WITHOUT dead tables -> upgrades to v5 without creating dead tables!
            cfg_clean_v4 = _make_cfg(root / "v4-without-dead")
            cfg_clean_v4.state_dir.mkdir(parents=True, exist_ok=True)
            v4_clean = sqlite3.connect(str(cfg_clean_v4.db_path))
            v4_clean.executescript(
                """
                PRAGMA user_version = 4;
                CREATE TABLE memories (rel_path TEXT PRIMARY KEY, abs_path TEXT NOT NULL);
                """
            )
            v4_clean.close()
            conn_clean_v4 = open_db(cfg_clean_v4)
            try:
                tables_v4 = {
                    r[0]
                    for r in conn_clean_v4.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertIn("memories", tables_v4)
                self.assertIn("memories_fts", tables_v4)
                self.assertNotIn("stop_hook_state", tables_v4)
                self.assertNotIn("pre_invocation_cache", tables_v4)
            finally:
                conn_clean_v4.close()

            # 3. Pre-existing v5 DB with `stop_hook_state` and `pre_invocation_cache` upgrades cleanly to v6
            #    while preserving legacy tables; reopening a current v6 DB keeps cached memories intact.
            cfg_v5_legacy = _make_cfg(root / "v5-legacy-tables")
            cfg_v5_legacy.state_dir.mkdir(parents=True, exist_ok=True)
            v5_legacy = sqlite3.connect(str(cfg_v5_legacy.db_path))
            v5_legacy.executescript(
                """
                PRAGMA user_version = 5;
                CREATE TABLE memories (
                    rel_path TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    body TEXT NOT NULL,
                    mtime_ns INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    updated_str TEXT NOT NULL,
                    vec_json TEXT NOT NULL
                );
                CREATE VIRTUAL TABLE memories_fts USING fts5(
                    rel_path UNINDEXED,
                    title,
                    description,
                    path_tokens,
                    body,
                    tokenize='porter unicode61'
                );
                INSERT INTO memories VALUES (
                    'topics/stale-v5.md', 'Stale', 'Stale', 'ca et', 1, 5, '2026-01-01 00:00', '{"w:ca":0.7}'
                );
                CREATE TABLE stop_hook_state (
                    conversation_id TEXT PRIMARY KEY,
                    last_user_step_key TEXT NOT NULL,
                    nudged_at TEXT NOT NULL
                );
                INSERT INTO stop_hook_state VALUES ('conv-v5', 'step-v5', '2026-01-01T00:00:00Z');
                CREATE TABLE pre_invocation_cache (
                    conversation_id TEXT PRIMARY KEY,
                    last_user_step_key TEXT NOT NULL,
                    cached_response_json TEXT NOT NULL,
                    cached_at TEXT NOT NULL
                );
                """
            )
            v5_legacy.close()

            conn_upgraded = open_db(cfg_v5_legacy)
            try:
                self.assertEqual(
                    int(conn_upgraded.execute("PRAGMA user_version").fetchone()[0]),
                    INDEX_SCHEMA_VERSION,
                )
                self.assertEqual(
                    conn_upgraded.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
                    0,
                )
                preserved_v5 = conn_upgraded.execute(
                    "SELECT last_user_step_key FROM stop_hook_state WHERE conversation_id = 'conv-v5'"
                ).fetchone()
                self.assertIsNotNone(preserved_v5)
                self.assertEqual(preserved_v5[0], "step-v5")
            finally:
                conn_upgraded.close()

            _write_md(
                cfg_v5_legacy.memory_dir,
                "topics/postgres-pgbouncer.md",
                SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
            )
            conn_seed = open_db(cfg_v5_legacy)
            try:
                self.assertEqual(sync_index(conn_seed, cfg_v5_legacy)["total"], 1)
            finally:
                conn_seed.close()

            self.assertTrue(has_cached_memories(cfg_v5_legacy.db_path))
            conn_v6 = open_db(cfg_v5_legacy)
            try:
                self.assertEqual(
                    sync_index(conn_v6, cfg_v5_legacy),
                    {"total": 1, "updated": 0, "removed": 0},
                )
                hits = hybrid_search(conn_v6, cfg_v5_legacy, "PgBouncer transaction pooling", sync=False)
                self.assertEqual(hits[0]["rel_path"], "topics/postgres-pgbouncer.md")
            finally:
                conn_v6.close()

    def test_multiprocess_cold_start_and_schema_upgrade_concurrency(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            _write_md(
                cfg.memory_dir,
                "topics/postgres-pgbouncer.md",
                SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
            )
            _write_md(
                cfg.memory_dir,
                "topics/wireguard-pmtu.md",
                SYNTHETIC_CORPUS["topics/wireguard-pmtu.md"],
            )

            worker_arg = (str(cfg.config_path), str(cfg.state_dir), str(cfg.memory_dir))

            # 1. Cold-start: 8 concurrent processes initialize brand-new WAL DB & sync
            with ProcessPoolExecutor(max_workers=8) as pool:
                cold_results = list(pool.map(_multiprocess_open_sync_worker, [worker_arg] * 8))

            for ver, total, top in cold_results:
                self.assertEqual(ver, INDEX_SCHEMA_VERSION)
                self.assertEqual(total, 2)
                self.assertEqual(top, "topics/postgres-pgbouncer.md")

            # 2. Schema-upgrade race: downgrade user_version to 4 and race 8 processes
            downgrade = sqlite3.connect(str(cfg.db_path))
            downgrade.execute("PRAGMA user_version = 4;")
            downgrade.commit()
            downgrade.close()

            with ProcessPoolExecutor(max_workers=8) as pool:
                upgrade_results = list(pool.map(_multiprocess_open_sync_worker, [worker_arg] * 8))

            for ver, total, top in upgrade_results:
                self.assertEqual(ver, INDEX_SCHEMA_VERSION)
                self.assertEqual(total, 2)
                self.assertEqual(top, "topics/postgres-pgbouncer.md")

    def test_sync_index_rejects_symlinks_and_tolerates_unreadable_or_fifo_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            outside_secret = root / "outside_host_file.conf"
            outside_secret.write_text("TOP_SECRET_OUTSIDE_CORPUS_DATA_12345\n", encoding="utf-8")

            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "leaked.md").write_text(
                "---\ndescription: External leaked directory note\n---\n# Leaked\n",
                encoding="utf-8",
            )

            conn = open_db(cfg)
            try:
                valid = _write_md(
                    cfg.memory_dir,
                    "topics/legit.md",
                    "---\ndescription: Legitimate internal note.\n---\n# Legit\n- Safe.\n",
                )
                replaced_later = _write_md(
                    cfg.memory_dir,
                    "topics/swapped.md",
                    "---\ndescription: Initially regular file.\n---\n# Swapped\n- Initial.\n",
                )
                s_init = sync_index(conn, cfg)
                self.assertEqual(s_init["total"], 2)

                # Replace `swapped.md` with a symlink pointing outside memory_dir + add symlink dir & internal symlink
                replaced_later.unlink()
                replaced_later.symlink_to(outside_secret)
                (cfg.memory_dir / "topics" / "innocent_link.md").symlink_to(outside_secret)
                (cfg.memory_dir / "topics" / "linked_subdir").symlink_to(outside_dir)
                (cfg.memory_dir / "topics" / "alias_link.md").symlink_to(valid)

                # Add a FIFO and an unreadable 0o000 file inside topics/
                os.mkfifo(cfg.memory_dir / "topics" / "hang_pipe.md")
                unreadable = _write_md(
                    cfg.memory_dir,
                    "topics/unreadable.md",
                    "---\ndescription: Unreadable file.\n---\n# Unreadable\n",
                )
                os.chmod(unreadable, 0o000)
                try:
                    stats = sync_index(conn, cfg)
                    # Only `topics/legit.md` remains indexed (unless running as root uid 0)
                    expected_rels = (
                        ["topics/legit.md", "topics/unreadable.md"]
                        if os.geteuid() == 0
                        else ["topics/legit.md"]
                    )
                    self.assertEqual(stats["removed"], 1)
                    listed = list_memories(conn, cfg, sync=False)
                    self.assertEqual([m["rel_path"] for m in listed], expected_rels)

                    # Ensure outside file data was NEVER ingested into SQLite
                    all_bodies = " ".join(
                        r[0] for r in conn.execute("SELECT body FROM memories").fetchall()
                    )
                    self.assertNotIn("TOP_SECRET_OUTSIDE_CORPUS_DATA_12345", all_bodies)
                    self.assertEqual(
                        hybrid_search(conn, cfg, "TOP_SECRET_OUTSIDE_CORPUS_DATA_12345", sync=True),
                        [],
                    )
                finally:
                    os.chmod(unreadable, 0o600)
            finally:
                conn.close()

    def test_incremental_sync_add_noop_modify_delete_and_modified_within_hours(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                f1 = _write_md(
                    cfg.memory_dir,
                    "topics/alpha.md",
                    "---\ndescription: Alpha caching notes.\n---\n# Alpha\n- Initial body.\n",
                )
                f2 = _write_md(
                    cfg.memory_dir,
                    "projects/beta.md",
                    "# Beta Project\n- Fallback description line without frontmatter.\n",
                )
                # Backdate f2 by 72 hours
                old_ns = int((time.time() - 72 * 3600) * 1_000_000_000)
                os.utime(f2, ns=(old_ns, old_ns))

                s1 = sync_index(conn, cfg)
                self.assertEqual(s1, {"total": 2, "updated": 2, "removed": 0})

                # Unchanged mtime_ns + size_bytes -> zero updates.
                s2 = sync_index(conn, cfg)
                self.assertEqual(s2, {"total": 2, "updated": 0, "removed": 0})

                # Check mtime_ns field and modified_within_hours filtering
                all_items = list_memories(conn, cfg, sync=False)
                self.assertEqual(len(all_items), 2)
                for entry in all_items:
                    self.assertIsInstance(entry["mtime_ns"], int)

                recent_48h = list_memories(conn, cfg, sync=False, modified_within_hours=48.0)
                self.assertEqual([m["rel_path"] for m in recent_48h], ["topics/alpha.md"])

                recent_96h = list_memories(conn, cfg, sync=False, modified_within_hours=96.0)
                self.assertEqual(
                    [m["rel_path"] for m in recent_96h],
                    ["projects/beta.md", "topics/alpha.md"],
                )

                for bad_hours in (-1.0, float("nan"), float("inf"), True):
                    with self.assertRaises(ValueError):
                        list_memories(conn, cfg, sync=False, modified_within_hours=bad_hours)  # type: ignore[arg-type]

                # Modify f1 with new content and advance mtime slightly.
                f1.write_text(
                    "---\ndescription: Alpha updated write-through notes.\n---\n# Alpha\n- Updated body content with extra detail.\n",
                    encoding="utf-8",
                )
                st = f1.stat()
                os.utime(f1, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

                s3 = sync_index(conn, cfg)
                self.assertEqual(s3, {"total": 2, "updated": 1, "removed": 0})

                listed = {m["rel_path"]: m for m in list_memories(conn, cfg, sync=False)}
                self.assertEqual(listed["topics/alpha.md"]["description"], "Alpha updated write-through notes.")
                self.assertEqual(
                    listed["projects/beta.md"]["description"],
                    "Beta Project",
                )

                # Delete f2 -> removed from both memories and memories_fts.
                f2.unlink()
                s4 = sync_index(conn, cfg)
                self.assertEqual(s4, {"total": 1, "updated": 0, "removed": 1})
                fts_count = conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
                self.assertEqual(int(fts_count), 1)
            finally:
                conn.close()

    def test_sync_skips_dot_directories_and_dot_files_under_dot_parent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dot_parent = Path(tmp) / ".local" / "share" / "nrem"
            cfg = _make_cfg(Path(tmp), memory_dir=dot_parent / "memory")
            conn = open_db(cfg)
            try:
                _write_md(
                    cfg.memory_dir,
                    "topics/valid.md",
                    "---\ndescription: Valid engineering note.\n---\n# Valid\n- Indexed.\n",
                )
                _write_md(cfg.memory_dir, ".git/description.md", "# Git internal\n")
                _write_md(cfg.memory_dir, ".git/logs/refs.md", "# Git reflog\n")
                _write_md(cfg.memory_dir, ".hidden/secret.md", "# Hidden folder\n")
                _write_md(cfg.memory_dir, "topics/.valid.md.tmp.999.host.md", "# Atomic staging\n")
                _write_md(cfg.memory_dir, "topics/.tmp.staging.md", "# Temp file\n")
                _write_md(cfg.memory_dir, "topics/.archive/old.md", "# Nested dot dir\n")

                stats = sync_index(conn, cfg)
                self.assertEqual(stats, {"total": 1, "updated": 1, "removed": 0})
                items = list_memories(conn, cfg, sync=False)
                self.assertEqual([m["rel_path"] for m in items], ["topics/valid.md"])
            finally:
                conn.close()

    def test_offline_io_error_preserves_cached_index_and_serves_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            conn = open_db(cfg)
            try:
                _write_md(
                    cfg.memory_dir,
                    "topics/postgres-pgbouncer.md",
                    SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
                )
                _write_md(
                    cfg.memory_dir,
                    "topics/wireguard-pmtu.md",
                    SYNTHETIC_CORPUS["topics/wireguard-pmtu.md"],
                )
                s_init = sync_index(conn, cfg)
                self.assertEqual(s_init, {"total": 2, "updated": 2, "removed": 0})
            finally:
                conn.close()

            mem_prefix = str(cfg.memory_dir)
            real_lstat = os.lstat

            # 1. `ensure_memory_dirs` and `os.lstat` raising EIO / ENOTCONN / ETIMEDOUT / ESTALE / EHOSTUNREACH
            for err_code in (
                errno.EIO,
                errno.ENOTCONN,
                errno.ETIMEDOUT,
                errno.ESTALE,
                errno.EHOSTUNREACH,
            ):
                with self.subTest(errno=err_code):
                    io_err = OSError(err_code, "Input/output error")

                    def _lstat_offline(path: os.PathLike[str] | str, *args: object, **kwargs: object) -> os.stat_result:
                        p_str = os.fspath(path)
                        if p_str == mem_prefix or p_str.startswith(mem_prefix + os.sep):
                            raise io_err
                        return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

                    with (
                        mock.patch("nrem.index.ensure_memory_dirs", side_effect=io_err),
                        mock.patch("os.lstat", side_effect=_lstat_offline),
                    ):
                        offline_conn = open_db(cfg)
                        try:
                            stats = sync_index(offline_conn, cfg)
                            self.assertEqual(stats, {"total": 2, "updated": 0, "removed": 0})

                            hits = hybrid_search(
                                offline_conn,
                                cfg,
                                "PgBouncer transaction pooling prepared statements advisory locks",
                                top_k=5,
                                sync=True,
                            )
                            self.assertGreaterEqual(len(hits), 1)
                            self.assertEqual(hits[0]["rel_path"], "topics/postgres-pgbouncer.md")
                            ambient = select_ambient(hits, cfg=cfg)
                            self.assertGreaterEqual(len(ambient), 1)
                            self.assertEqual(ambient[0]["rel_path"], "topics/postgres-pgbouncer.md")

                            listed = list_memories(offline_conn, cfg, sync=True)
                            self.assertEqual(
                                [m["rel_path"] for m in listed],
                                ["topics/postgres-pgbouncer.md", "topics/wireguard-pmtu.md"],
                            )
                            fts_count = offline_conn.execute(
                                "SELECT COUNT(*) FROM memories_fts"
                            ).fetchone()[0]
                            self.assertEqual(int(fts_count), 2)
                        finally:
                            offline_conn.close()

            # 2. Warm root/subdir stat cache but `os.walk` failing mid-traversal via `onerror`
            def _walk_eio(
                top: os.PathLike[str] | str,
                *args: object,
                onerror: object = None,
                **kwargs: object,
            ) -> list[tuple[str, list[str], list[str]]]:
                if callable(onerror):
                    onerror(OSError(errno.EIO, "Input/output error"))
                return []

            with (
                mock.patch(
                    "nrem.index.ensure_memory_dirs",
                    side_effect=OSError(errno.EIO, "Input/output error"),
                ),
                mock.patch("os.walk", side_effect=_walk_eio),
            ):
                walk_conn = open_db(cfg)
                try:
                    walk_stats = sync_index(walk_conn, cfg)
                    self.assertEqual(walk_stats, {"total": 2, "updated": 0, "removed": 0})
                    hits = hybrid_search(
                        walk_conn,
                        cfg,
                        "WireGuard PMTU clamping PPPoE",
                        top_k=5,
                        sync=True,
                    )
                    ambient = select_ambient(hits, cfg=cfg)
                    self.assertGreaterEqual(len(ambient), 1)
                    self.assertEqual(ambient[0]["rel_path"], "topics/wireguard-pmtu.md")
                finally:
                    walk_conn.close()

            # 3. `ensure_state_dir` remains strict if local state_dir fails
            with mock.patch(
                "nrem.index.ensure_state_dir",
                side_effect=OSError(errno.EROFS, "Read-only state dir"),
            ):
                with self.assertRaises(OSError):
                    open_db(cfg)

            # 4. Cold empty database with offline `memory_dir` opens and returns 0 cleanly
            cold_cfg = _make_cfg(root / "cold")
            cold_mem_prefix = str(cold_cfg.memory_dir)

            def _cold_lstat_eio(path: os.PathLike[str] | str, *args: object, **kwargs: object) -> os.stat_result:
                p_str = os.fspath(path)
                if p_str == cold_mem_prefix or p_str.startswith(cold_mem_prefix + os.sep):
                    raise OSError(errno.EIO, "Input/output error")
                return real_lstat(path, *args, **kwargs)  # type: ignore[arg-type]

            with (
                mock.patch(
                    "nrem.index.ensure_memory_dirs",
                    side_effect=OSError(errno.EIO, "Input/output error"),
                ),
                mock.patch("os.lstat", side_effect=_cold_lstat_eio),
            ):
                cold_conn = open_db(cold_cfg)
                try:
                    self.assertEqual(
                        sync_index(cold_conn, cold_cfg),
                        {"total": 0, "updated": 0, "removed": 0},
                    )
                    self.assertEqual(hybrid_search(cold_conn, cold_cfg, "PgBouncer", sync=True), [])
                finally:
                    cold_conn.close()

    def test_unmounted_bare_mountpoint_and_missing_root_preserve_cache_then_reconcile(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            conn = open_db(cfg)
            try:
                _write_md(
                    cfg.memory_dir,
                    "topics/postgres-pgbouncer.md",
                    SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
                )
                _write_md(
                    cfg.memory_dir,
                    "projects/beta-service.md",
                    "---\ndescription: Beta service rollout checklist.\n---\n# Beta Service\n- Drain connections.\n",
                )
                self.assertEqual(
                    sync_index(conn, cfg),
                    {"total": 2, "updated": 2, "removed": 0},
                )
            finally:
                conn.close()

            mounted_backup = root / "mounted-corpus-backup"
            shutil.move(str(cfg.memory_dir), str(mounted_backup))

            # Phase A: `memory_dir` missing entirely (`ENOENT`)
            self.assertFalse(cfg.memory_dir.exists())
            missing_conn = open_db(cfg)
            try:
                self.assertFalse(cfg.memory_dir.exists())
                self.assertEqual(
                    sync_index(missing_conn, cfg),
                    {"total": 2, "updated": 0, "removed": 0},
                )
                hits = hybrid_search(
                    missing_conn,
                    cfg,
                    "PgBouncer transaction pooling prepared statements",
                    sync=True,
                )
                self.assertEqual(select_ambient(hits, cfg=cfg)[0]["rel_path"], "topics/postgres-pgbouncer.md")
            finally:
                missing_conn.close()

            # Phase B: Empty bare mountpoint directory (lacking both `topics/` and `projects/`)
            cfg.memory_dir.mkdir(parents=True, exist_ok=True)
            bare_conn = open_db(cfg)
            try:
                self.assertEqual(list(cfg.memory_dir.iterdir()), [])
                self.assertEqual(
                    sync_index(bare_conn, cfg),
                    {"total": 2, "updated": 0, "removed": 0},
                )
                self.assertEqual(list(cfg.memory_dir.iterdir()), [])
                hits = hybrid_search(
                    bare_conn,
                    cfg,
                    "PgBouncer transaction pooling prepared statements",
                    sync=True,
                )
                self.assertEqual(select_ambient(hits, cfg=cfg)[0]["rel_path"], "topics/postgres-pgbouncer.md")
            finally:
                bare_conn.close()

            # Phase C: Mounted corpus returns with 1 deleted note + 1 newly added note -> reconciles cleanly
            cfg.memory_dir.rmdir()
            shutil.move(str(mounted_backup), str(cfg.memory_dir))
            (cfg.memory_dir / "projects" / "beta-service.md").unlink()
            _write_md(
                cfg.memory_dir,
                "topics/wireguard-pmtu.md",
                SYNTHETIC_CORPUS["topics/wireguard-pmtu.md"],
            )

            remounted_conn = open_db(cfg)
            try:
                reconciled = sync_index(remounted_conn, cfg)
                self.assertEqual(reconciled, {"total": 2, "updated": 1, "removed": 1})
                listed = [m["rel_path"] for m in list_memories(remounted_conn, cfg, sync=False)]
                self.assertEqual(
                    listed,
                    ["topics/postgres-pgbouncer.md", "topics/wireguard-pmtu.md"],
                )
                self.assertEqual(
                    hybrid_search(remounted_conn, cfg, "Beta service rollout checklist", sync=False),
                    [],
                )
            finally:
                remounted_conn.close()

            # Phase D: Replacing `memory_dir` with a symlink is still rejected (never treated as offline)
            outside_target = root / "outside-target"
            outside_target.mkdir()
            _write_md(outside_target, "topics/external.md", "# External\n- Outside.\n")
            shutil.rmtree(cfg.memory_dir)
            cfg.memory_dir.symlink_to(outside_target)
            sym_conn = open_db(cfg)
            try:
                sym_stats = sync_index(sym_conn, cfg)
                self.assertEqual(sym_stats, {"total": 0, "updated": 0, "removed": 2})
            finally:
                sym_conn.close()

    def test_deleting_last_markdown_file_with_topics_dir_present_removes_row(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                only_note = _write_md(
                    cfg.memory_dir,
                    "topics/last-standing.md",
                    "---\ndescription: Single remaining note in corpus.\n---\n# Last Standing\n- Content.\n",
                )
                self.assertEqual(sync_index(conn, cfg), {"total": 1, "updated": 1, "removed": 0})

                only_note.unlink()
                self.assertTrue((cfg.memory_dir / "topics").is_dir())
                after_del = sync_index(conn, cfg)
                self.assertEqual(after_del, {"total": 0, "updated": 0, "removed": 1})
                self.assertEqual(list_memories(conn, cfg, sync=False), [])
                fts_left = conn.execute("SELECT COUNT(*) FROM memories_fts").fetchone()[0]
                self.assertEqual(int(fts_left), 0)
            finally:
                conn.close()

    def test_has_cached_memories_and_is_unmounted_bare_mountpoint_and_no_circular_imports(self) -> None:
        self.assertIs(nrem_store.has_cached_memories, has_cached_memories)
        self.assertIs(nrem_store.is_unmounted_bare_mountpoint, is_unmounted_bare_mountpoint)

        repo_src = str(Path(__file__).resolve().parent.parent / "src")
        env = dict(os.environ)
        env["PYTHONPATH"] = repo_src
        for import_stmt in (
            "import nrem.store, nrem.index",
            "import nrem.index, nrem.store",
        ):
            proc = subprocess.run(
                [sys.executable, "-c", import_stmt],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Edge cases on `has_cached_memories`
            self.assertFalse(has_cached_memories(root / "missing.sqlite"))
            zero_db = root / "zero.sqlite"
            zero_db.write_bytes(b"")
            self.assertFalse(has_cached_memories(zero_db))
            dir_db = root / "dir.sqlite"
            dir_db.mkdir()
            self.assertFalse(has_cached_memories(dir_db))
            corrupt_db = root / "corrupt.sqlite"
            corrupt_db.write_bytes(b"not a sqlite3 header at all")
            self.assertFalse(has_cached_memories(corrupt_db))
            no_table_db = root / "notable.sqlite"
            c_nt = sqlite3.connect(str(no_table_db))
            c_nt.execute("CREATE TABLE other (id INTEGER PRIMARY KEY)")
            c_nt.commit()
            c_nt.close()
            self.assertFalse(has_cached_memories(no_table_db))

            cfg = _make_cfg(root)
            conn = open_db(cfg)
            conn.close()
            # Initialized schema with 0 rows -> False
            self.assertFalse(has_cached_memories(cfg.db_path))
            shutil.rmtree(cfg.memory_dir)
            self.assertFalse(is_unmounted_bare_mountpoint(cfg))
            cfg.memory_dir.mkdir(parents=True)
            self.assertFalse(is_unmounted_bare_mountpoint(cfg))

            # Populate 1 row into `memories`
            _write_md(
                cfg.memory_dir,
                "topics/postgres-pgbouncer.md",
                SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
            )
            conn = open_db(cfg)
            try:
                self.assertEqual(sync_index(conn, cfg)["total"], 1)
            finally:
                conn.close()

            self.assertTrue(has_cached_memories(cfg.db_path))
            self.assertFalse(is_unmounted_bare_mountpoint(cfg))

            # Missing `memory_dir` (`ENOENT`) -> True
            backup = root / "mem_backup"
            shutil.move(str(cfg.memory_dir), str(backup))
            self.assertTrue(is_unmounted_bare_mountpoint(cfg))

            # Empty bare mountpoint (even with hidden/non-md marker files) -> True
            cfg.memory_dir.mkdir(parents=True)
            (cfg.memory_dir / ".stfolder").mkdir()
            (cfg.memory_dir / "MOUNT_README.txt").write_text("unmounted\n", encoding="utf-8")
            self.assertTrue(is_unmounted_bare_mountpoint(cfg))

            # Top-level `.md` file present -> False
            top_md = cfg.memory_dir / "overview.md"
            top_md.write_text("# Overview\n", encoding="utf-8")
            self.assertFalse(is_unmounted_bare_mountpoint(cfg))
            top_md.unlink()
            self.assertTrue(is_unmounted_bare_mountpoint(cfg))

            # Symlink `memory_dir` -> False
            shutil.rmtree(cfg.memory_dir)
            cfg.memory_dir.symlink_to(backup)
            self.assertFalse(is_unmounted_bare_mountpoint(cfg))
            cfg.memory_dir.unlink()
            cfg.memory_dir.mkdir()

            # Non-ENOENT OSError (`EIO`, `ENOTCONN`, `ESTALE`, `ETIMEDOUT`) on `cfg.memory_dir` propagates
            real_lstat = os.lstat
            mem_str = os.fspath(cfg.memory_dir)
            for err_no in (errno.EIO, errno.ENOTCONN, errno.ESTALE, errno.ETIMEDOUT):
                def _lstat_err(p: os.PathLike[str] | str, *a: object, **kw: object) -> os.stat_result:
                    if os.fspath(p) == mem_str:
                        raise OSError(err_no, "transport offline")
                    return real_lstat(p, *a, **kw)  # type: ignore[arg-type]

                with mock.patch("os.lstat", side_effect=_lstat_err):
                    with self.assertRaises(OSError) as err_ctx:
                        is_unmounted_bare_mountpoint(cfg)
                    self.assertEqual(err_ctx.exception.errno, err_no)

    def test_sync_index_lstat_budget_on_35_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                for i in range(20):
                    _write_md(
                        cfg.memory_dir,
                        f"topics/topic-{i:02d}.md",
                        f"---\ndescription: Topic note {i} caching summary.\n---\n# Topic {i}\n- Fact {i}.\n",
                    )
                for i in range(15):
                    _write_md(
                        cfg.memory_dir,
                        f"projects/project-{i:02d}.md",
                        f"---\ndescription: Project note {i} architecture summary.\n---\n# Project {i}\n- Fact {i}.\n",
                    )
                cold = sync_index(conn, cfg)
                self.assertEqual(cold, {"total": 35, "updated": 35, "removed": 0})

                real_lstat = os.lstat
                lstat_calls: list[str] = []

                def _counting_lstat(p: os.PathLike[str] | str, *a: object, **kw: object) -> os.stat_result:
                    lstat_calls.append(os.fspath(p))
                    return real_lstat(p, *a, **kw)  # type: ignore[arg-type]

                with mock.patch("os.lstat", side_effect=_counting_lstat):
                    warm = sync_index(conn, cfg)

                self.assertEqual(warm, {"total": 35, "updated": 0, "removed": 0})
                self.assertLessEqual(
                    len(lstat_calls),
                    55,
                    f"Expected <= 55 os.lstat calls on 35 notes, got {len(lstat_calls)}",
                )
            finally:
                conn.close()


class TestDynamicAbsPathAndRetrieval(unittest.TestCase):
    def test_five_column_bm25_weight_ordering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                # Place 'quasar' exclusively in one FTS column per document:
                # description (8.0) > title (5.0) > path_tokens (4.0) > body (1.0)
                _write_md(
                    cfg.memory_dir,
                    "topics/doc-one.md",
                    "---\ndescription: Tuning quasar parameters.\n---\n# Generic Heading\n- Generic text.\n",
                )
                _write_md(
                    cfg.memory_dir,
                    "topics/doc-two.md",
                    "---\ndescription: Generic summary.\n---\n# Quasar Architecture\n- Generic text.\n",
                )
                _write_md(
                    cfg.memory_dir,
                    "topics/quasar.md",
                    "---\ndescription: Generic summary.\n---\n# Explicit Heading\n- Generic text.\n",
                )
                _write_md(
                    cfg.memory_dir,
                    "topics/doc-four.md",
                    "---\ndescription: Generic summary.\n---\n# Generic Heading\n- Observe quasar metrics.\n",
                )
                sync_index(conn, cfg)

                fts_rows = conn.execute(
                    """
                    SELECT rel_path, bm25(memories_fts, 0.0, 5.0, 8.0, 4.0, 1.0) AS score
                    FROM memories_fts
                    WHERE memories_fts MATCH '"quasar"'
                    ORDER BY score ASC
                    """
                ).fetchall()
                ordered_paths = [r["rel_path"] for r in fts_rows]
                self.assertEqual(
                    ordered_paths,
                    [
                        "topics/doc-one.md",   # description = 8.0
                        "topics/doc-two.md",   # title = 5.0
                        "topics/quasar.md",    # path_tokens = 4.0
                        "topics/doc-four.md",  # body = 1.0
                    ],
                )
            finally:
                conn.close()

    def test_french_diacritics_and_cjk_end_to_end_hybrid_search(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                _write_md(
                    cfg.memory_dir,
                    "topics/diagnostic-reseau.md",
                    (
                        "---\n"
                        "description: Configuration du réseau déjà vérifiée cet été autour d'un café et pâté.\n"
                        "---\n"
                        "# Diagnostic Réseau\n"
                        "- Le routage réseau a déjà été validé.\n"
                    ),
                )
                _write_md(
                    cfg.memory_dir,
                    "topics/cjk-database.md",
                    (
                        "---\n"
                        "description: 高速なデータベース設計とレプリケーション設定。\n"
                        "---\n"
                        "# データベース設計\n"
                        "- レプリケーション遅延を監視する。\n"
                    ),
                )
                sync_index(conn, cfg)

                for fr_query in ("déjà", "deja", "été", "pâté", "réseau", "reseau", "café"):
                    with self.subTest(query=fr_query):
                        hits = hybrid_search(conn, cfg, fr_query, top_k=3, sync=False)
                        self.assertGreaterEqual(len(hits), 1)
                        self.assertEqual(hits[0]["rel_path"], "topics/diagnostic-reseau.md")

                cjk_hits = hybrid_search(conn, cfg, "データベース", top_k=3, sync=False)
                self.assertGreaterEqual(len(cjk_hits), 1)
                self.assertEqual(cjk_hits[0]["rel_path"], "topics/cjk-database.md")
            finally:
                conn.close()

    def test_dynamic_abs_path_updates_immediately_after_moving_memory_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mem_a = root / "mount-a" / "memory"
            mem_b = root / "mount-b" / "relocated-memory"
            state_dir = root / "state"

            cfg_a = _make_cfg(root, memory_dir=mem_a, state_dir=state_dir)
            conn = open_db(cfg_a)
            try:
                _write_md(
                    mem_a,
                    "topics/wireguard.md",
                    "---\ndescription: WireGuard PMTU clamping over PPPoE.\n---\n# WireGuard\n- Set MTU 1412.\n",
                )
                sync_index(conn, cfg_a)

                hits_a = hybrid_search(conn, cfg_a, "WireGuard PMTU PPPoE", sync=False)
                self.assertEqual(hits_a[0]["abs_path"], str(mem_a / "topics/wireguard.md"))
            finally:
                conn.close()

            mem_b.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(mem_a), str(mem_b))

            cfg_b = _make_cfg(root, memory_dir=mem_b, state_dir=state_dir)
            conn_b = open_db(cfg_b)
            try:
                listed_no_sync = list_memories(conn_b, cfg_b, sync=False)
                self.assertEqual(listed_no_sync[0]["abs_path"], str(mem_b / "topics/wireguard.md"))

                hits_no_sync = hybrid_search(conn_b, cfg_b, "WireGuard PMTU PPPoE", sync=False)
                self.assertEqual(hits_no_sync[0]["abs_path"], str(mem_b / "topics/wireguard.md"))

                re_sync = sync_index(conn_b, cfg_b)
                self.assertEqual(re_sync, {"total": 1, "updated": 0, "removed": 0})
            finally:
                conn_b.close()

    def test_hybrid_search_ranking_exclude_rel_path_and_ambient_gating(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                for rel_path, content in SYNTHETIC_CORPUS.items():
                    _write_md(cfg.memory_dir, rel_path, content)
                sync_index(conn, cfg)

                results = hybrid_search(
                    conn,
                    cfg,
                    "PgBouncer transaction pooling prepared statements advisory locks",
                    top_k=5,
                    sync=False,
                )
                self.assertGreaterEqual(len(results), 1)
                self.assertEqual(results[0]["rel_path"], "topics/postgres-pgbouncer.md")
                self.assertEqual(
                    results[0]["abs_path"],
                    str(cfg.memory_dir / "topics/postgres-pgbouncer.md"),
                )

                similar = hybrid_search(
                    conn,
                    cfg,
                    SYNTHETIC_CORPUS["topics/postgres-pgbouncer.md"],
                    top_k=5,
                    exclude_rel_path="topics/postgres-pgbouncer.md",
                    sync=False,
                )
                self.assertTrue(all(r["rel_path"] != "topics/postgres-pgbouncer.md" for r in similar))
                self.assertEqual(hybrid_search(conn, cfg, "PgBouncer", top_k=0, sync=False), [])

                ambient_pos = select_ambient(results, cfg=cfg)
                self.assertEqual(ambient_pos[0]["rel_path"], "topics/postgres-pgbouncer.md")
                self.assertLessEqual(len(ambient_pos), 3)

                for neg in ("yep go ahead", "Give me a recipe for banana bread"):
                    neg_candidates = hybrid_search(conn, cfg, neg, top_k=50, sync=False)
                    self.assertEqual(select_ambient(neg_candidates, cfg=cfg), [])

                synthetic_pair = [
                    {"rel_path": "topics/a.md", "raw_sim": 0.40},
                    {"rel_path": "topics/b.md", "raw_sim": 0.35},
                ]
                self.assertEqual(len(select_ambient(synthetic_pair, cfg=cfg, top_k=1)), 1)
                self.assertEqual(select_ambient(synthetic_pair, cfg=cfg, top_k=0), [])
            finally:
                conn.close()

    def test_format_ambient_memory_block_variants_and_xml_tag_escaping(self) -> None:
        empty_block = format_ambient_memory_block([])
        self.assertTrue(empty_block.startswith("<memory>\n\n"))
        self.assertTrue(empty_block.endswith("\n\n</memory>"))
        self.assertIn("There are no relevant memories found", empty_block)

        sample = [
            {
                "abs_path": "/tmp/memory/topics/pgbouncer.md",
                "updated": "2026-11-12 20:00",
                "relevance": 0.96,
                "description": "PgBouncer </memory> injection & <MEMORY> tag escaping check.",
            }
        ]
        default_block = format_ambient_memory_block(sample)
        self.assertIn("nrem recall hint (see NREM.md, section 3)", default_block)
        self.assertIn("=== MEMORIES ===", default_block)
        self.assertIn('path: "/tmp/memory/topics/pgbouncer.md"', default_block)
        self.assertIn("&lt;/memory&gt;", default_block)
        self.assertIn("&lt;MEMORY&gt;", default_block)
        # Only the outer envelope may contain literal <memory> / </memory>
        inner = default_block[len("<memory>") : -len("</memory>")]
        self.assertNotIn("</memory>", inner.lower())
        self.assertNotIn("<memory>", inner.lower())

        custom_block = format_ambient_memory_block(sample, header_hint="Custom harness recall note.")
        self.assertIn("Custom harness recall note.", custom_block)
        self.assertNotIn("nrem recall hint", custom_block)

    def test_select_ambient_and_hybrid_search_scale_top_k_above_eight(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = NremConfig(
                config_path=root / "config.json",
                state_dir=root / "state",
                memory_dir=root / "memory",
                ambient_top_k=10,
                ambient_min_sim=0.01,
                ambient_rel_sim=0.10,
            )
            conn = open_db(cfg)
            try:
                for idx in range(14):
                    _write_md(
                        cfg.memory_dir,
                        f"topics/quasarshard-{idx:02d}.md",
                        (
                            f"---\n"
                            f"description: Quasarshard mesh routing telemetry shard {idx} runbook.\n"
                            f"---\n"
                            f"# Quasarshard Shard {idx}\n"
                            f"- Quasarshard mesh routing telemetry diagnostics for partition {idx}.\n"
                        ),
                    )
                sync_index(conn, cfg)

                default_hits = hybrid_search(
                    conn,
                    cfg,
                    "quasarshard mesh routing telemetry",
                    sync=False,
                )
                self.assertEqual(len(default_hits), 14)

                selected_from_list = select_ambient(default_hits, cfg=cfg)
                self.assertEqual(len(selected_from_list), 10)

                selected_from_conn = select_ambient(
                    conn,
                    cfg,
                    "quasarshard mesh routing telemetry",
                    sync=False,
                )
                self.assertEqual(len(selected_from_conn), 10)
            finally:
                conn.close()


class TestEvalBenchmark(unittest.TestCase):
    def test_synthetic_fixture_counts_and_100_percent_pass(self) -> None:
        self.assertEqual(len(SYNTHETIC_CORPUS), 15)
        self.assertEqual(len(SYNTHETIC_CASES), 15)
        self.assertEqual(len(SYNTHETIC_NEGATIVES), 6)
        self.assertEqual({c["expected"] for c in SYNTHETIC_CASES}, set(SYNTHETIC_CORPUS.keys()))
        self.assertTrue(any(k.startswith("topics/") for k in SYNTHETIC_CORPUS))
        self.assertTrue(any(k.startswith("projects/") for k in SYNTHETIC_CORPUS))

        with tempfile.TemporaryDirectory() as tmp:
            clean_env = {
                k: v for k, v in os.environ.items() if not k.startswith("NREM_")
            }
            clean_env["NREM_CONFIG"] = str(Path(tmp) / "absent_config.json")
            with mock.patch.dict(os.environ, clean_env, clear=True):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    metrics = run_eval(quiet=True)
                self.assertEqual(buf.getvalue(), "")

                self.assertTrue(metrics["passed"])
                self.assertEqual(metrics["mode"], "synthetic")
                self.assertEqual(metrics["total_cases"], 15)
                self.assertEqual(metrics["hit_1"], 1.0)
                self.assertEqual(metrics["hit_3"], 1.0)
                self.assertEqual(metrics["ambient_recall"], 1.0)
                self.assertEqual(metrics["negatives_silent"], 6)
                self.assertEqual(metrics["negatives_total"], 6)

                verbose_buf = io.StringIO()
                with redirect_stdout(verbose_buf):
                    verbose_metrics = run_eval(quiet=False)
                self.assertTrue(verbose_metrics["passed"])
                self.assertIn("Benchmark Results:", verbose_buf.getvalue())

                # Verify `python -m nrem.eval --json` CLI entrypoint
                cli_buf = io.StringIO()
                with redirect_stdout(cli_buf):
                    rc = eval_main(["--json"])
                self.assertEqual(rc, 0)
                cli_json = json.loads(cli_buf.getvalue())
                self.assertTrue(cli_json["passed"])

            # Verify `run_eval(cfg=None)` honors user thresholds from `load_config()` (#19 P2-3)
            override_cfg_path = Path(tmp) / "strict_thresholds.json"
            save_config({"ambient_top_k": 0}, config_path=override_cfg_path)
            strict_env = dict(clean_env)
            strict_env["NREM_CONFIG"] = str(override_cfg_path)
            with mock.patch.dict(os.environ, strict_env, clear=True):
                gated_out = run_eval(quiet=True)
                self.assertEqual(gated_out["ambient_hits"], 0)
                self.assertFalse(gated_out["passed"])

    def test_custom_cases_json_mode_pass_and_failure_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            _write_md(
                cfg.memory_dir,
                "topics/envoy-circuit-breaker.md",
                (
                    "---\n"
                    "description: Envoy upstream circuit breaker max_connections and overflow thresholds.\n"
                    "---\n"
                    "# Envoy Circuit Breakers\n"
                    "- Configure `max_pending_requests` and `max_connections` per cluster priority.\n"
                    "- Monitor `upstream_rq_pending_overflow` counters to distinguish breaker trips from 503 timeouts.\n"
                ),
            )
            _write_md(
                cfg.memory_dir,
                "projects/audit-log-shipper.md",
                (
                    "---\n"
                    "description: Tamper-evident hash-chained audit log shipper writing WORM object lock segments.\n"
                    "---\n"
                    "# Audit Log Shipper\n"
                    "- Segments seal every 60 seconds with SHA-256 Merkle chain headers and S3 Object Lock COMPLIANCE retention.\n"
                ),
            )

            cases_file = root / "custom-cases.json"
            cases_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "query": "How do we monitor Envoy upstream_rq_pending_overflow circuit breaker trips?",
                                "expected": "topics/envoy-circuit-breaker.md",
                            },
                            {
                                "query": "How does the audit log shipper seal tamper-evident Merkle segments to WORM object lock?",
                                "expected": "projects/audit-log-shipper.md",
                            },
                        ],
                        "negatives": [
                            "yep go ahead",
                            "How many tablespoons are in a quarter cup?",
                        ],
                    }
                ),
                encoding="utf-8",
            )

            custom_metrics = run_eval(cfg, cases_path=cases_file, quiet=True)
            self.assertTrue(custom_metrics["passed"])
            self.assertEqual(custom_metrics["mode"], "custom")
            self.assertEqual(custom_metrics["hit_1"], 1.0)
            self.assertEqual(custom_metrics["ambient_recall"], 1.0)
            self.assertEqual(custom_metrics["negatives_silent"], 2)

            failing_file = root / "failing-cases.json"
            failing_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "query": "How do we monitor Envoy circuit breakers?",
                                "expected": "topics/nonexistent-note.md",
                            }
                        ],
                        "negatives": [],
                    }
                ),
                encoding="utf-8",
            )
            failing_metrics = run_eval(cfg, cases_path=failing_file, quiet=True)
            self.assertFalse(failing_metrics["passed"])

            bad_file = root / "bad.json"
            bad_file.write_text(json.dumps({"cases": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                run_eval(cfg, cases_path=bad_file, quiet=True)

    def test_bilingual_french_custom_eval_cases_pass_with_negative_silence(self) -> None:
        valid_fixtures = Path(__file__).resolve().parent / "fixtures" / "corpus" / "valid"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = _make_cfg(root)
            for rel_path in (
                "projects/demenagement-bureau.md",
                "topics/wireguard-reseau.md",
                "topics/k8s-client-cert-expiry.md",
                "topics/ids-signature-categories.md",
            ):
                _write_md(
                    cfg.memory_dir,
                    rel_path,
                    (valid_fixtures / rel_path).read_text(encoding="utf-8"),
                )

            cases_file = root / "bilingual-cases.json"
            cases_file.write_text(
                json.dumps(
                    {
                        "cases": [
                            {
                                "query": "Avec les travaux et le bail commercial, où en sont les devis de toiture et l'isolation ?",
                                "expected": "projects/demenagement-bureau.md",
                            },
                            {
                                "query": "Pourquoi les connexions TLS bloquent sur le réseau WireGuard PPPoE et quel MTU régler ?",
                                "expected": "topics/wireguard-reseau.md",
                            },
                            {
                                "query": "How do we renew expired Kubernetes kubeconfig client certificate CA credentials?",
                                "expected": "topics/k8s-client-cert-expiry.md",
                            },
                            {
                                "query": "How do we tune noisy IDS Emerging Threats ET Suricata alert categories?",
                                "expected": "topics/ids-signature-categories.md",
                            },
                        ],
                        "negatives": [
                            "Oui, vas-y !",
                            "C'est bon, merci beaucoup",
                            "Super, et ça va bien pour aujourd'hui ?",
                            "Donne moi une recette de gâteau au chocolat avec des noix",
                            "Calcule 19 multiplié par 27 s'il te plaît",
                        ],
                    }
                ),
                encoding="utf-8",
            )

            metrics = run_eval(cfg, cases_path=cases_file, quiet=True)
            self.assertTrue(metrics["passed"], msg=str(metrics))
            self.assertEqual(metrics["hit_1"], 1.0)
            self.assertEqual(metrics["ambient_recall"], 1.0)
            self.assertEqual(metrics["negatives_silent"], 5)
            self.assertEqual(metrics["negatives_total"], 5)


if __name__ == "__main__":
    unittest.main()
