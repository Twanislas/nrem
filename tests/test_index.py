"""Unit tests for Phase 2.9 sync_index() Pass-2 mount-offline ROLLBACK atomicity."""

from __future__ import annotations

import errno
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest import mock

import nrem.index as index_mod
from nrem import store
from nrem.config import load_config
from nrem.index import (
    _MOUNT_OFFLINE_ERRNOS,
    ANAPHORIC_FOLLOWUP_CUES,
    FOLLOWUP_GENERIC_WORDS,
    FOLLOWUP_WEAK_SIM_MAX,
    INDEX_SCHEMA_VERSION,
    STOPWORDS,
    analyze_followup_tokens,
    build_feature_vector,
    build_fts_query,
    hybrid_search,
    open_db,
    select_ambient,
    sync_index,
)


VALID_CORPUS_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "corpus" / "valid"


def _load_valid_fixture(rel_path: str) -> str:
    return (VALID_CORPUS_FIXTURES / rel_path).read_text(encoding="utf-8")


def _valid_note(description: str, body: str) -> str:
    return f"---\ndescription: {description}\n---\n\n{body.strip()}\n"


class TestIndexPass2RollbackPhase29(unittest.TestCase):
    def _make_cfg(self, root: Path):
        mem_dir = root / "memory"
        state_dir = root / "state"
        cfg_path = root / "config.json"
        cfg_path.write_text(
            json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
            encoding="utf-8",
        )
        return load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)

    def test_pass2_mount_offline_errnos_rollback_entire_transaction_preserving_all_cached_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)

            # Seed 3 notes into corpus and sync into SQLite:
            # - `topics/a-first.md`: modified before Pass 2 so Pass 2 updates it BEFORE failing on `b-second.md`
            # - `topics/b-second.md`: triggers simulated mid-sync mount disconnect OSError in Pass 2
            # - `topics/c-vanished.md`: deleted on disk before sync so `sync_index()` executes `DELETE` before Pass 2!
            store.atomic_write_memory(
                cfg,
                "topics/a-first.md",
                _valid_note("Original alpha note.", "# Alpha Original\n- Original alpha token.\n"),
            )
            store.atomic_write_memory(
                cfg,
                "topics/b-second.md",
                _valid_note("Original bravo note.", "# Bravo Original\n- Original bravo token.\n"),
            )
            store.atomic_write_memory(
                cfg,
                "topics/c-vanished.md",
                _valid_note("Original charlie note.", "# Charlie Cached\n- Preserved charlie token.\n"),
            )

            conn = open_db(cfg)
            try:
                initial_stats = sync_index(conn, cfg)
                self.assertEqual(initial_stats, {"total": 3, "updated": 3, "removed": 0})

                # Mutate disk state so a single `sync_index` transaction queues:
                # 1) DELETE of `topics/c-vanished.md`
                # 2) UPDATE of `topics/a-first.md` (succeeds in Pass 2)
                # 3) Read of `topics/b-second.md` -> raises mount-offline OSError!
                (cfg.memory_dir / "topics" / "c-vanished.md").unlink()
                store.atomic_write_memory(
                    cfg,
                    "topics/a-first.md",
                    _valid_note("Mutated alpha note.", "# Alpha Mutated\n- Uncommitted partial update.\n"),
                )
                store.atomic_write_memory(
                    cfg,
                    "topics/b-second.md",
                    _valid_note("Mutated bravo note.", "# Bravo Mutated\n- Triggers ENOTCONN.\n"),
                )

                orig_read = index_mod._read_regular_markdown_text
                self.assertTrue(len(_MOUNT_OFFLINE_ERRNOS) >= 4)

                for off_errno in sorted(_MOUNT_OFFLINE_ERRNOS):
                    err_name = errno.errorcode.get(off_errno, str(off_errno))
                    with self.subTest(errno_name=err_name):
                        def _flaky_read(md_path: Path, _eno: int = off_errno):
                            if md_path.name == "b-second.md":
                                raise OSError(_eno, f"Simulated mid-sync mount drop ({err_name})")
                            return orig_read(md_path)

                        with mock.patch.object(index_mod, "_read_regular_markdown_text", side_effect=_flaky_read):
                            stats = sync_index(conn, cfg)

                        self.assertFalse(conn.in_transaction)
                        self.assertEqual(stats, {"total": 3, "updated": 0, "removed": 0})

                        # Verify ROLLBACK undid BOTH the `c-vanished.md` DELETE and the `a-first.md` UPDATE
                        # in `memories` AND `memories_fts`!
                        rows = {
                            r["rel_path"]: r["description"]
                            for r in conn.execute("SELECT rel_path, description FROM memories")
                        }
                        self.assertEqual(
                            rows,
                            {
                                "topics/a-first.md": "Original alpha note.",
                                "topics/b-second.md": "Original bravo note.",
                                "topics/c-vanished.md": "Original charlie note.",
                            },
                        )
                        fts_rows = {
                            r["rel_path"]: r["description"]
                            for r in conn.execute("SELECT rel_path, description FROM memories_fts")
                        }
                        self.assertEqual(fts_rows, rows)

                        # Warm FTS/hybrid search still recalls `c-vanished.md` first with original description intact
                        hits = hybrid_search(conn, cfg, "Preserved charlie token", sync=False)
                        self.assertGreaterEqual(len(hits), 1)
                        self.assertEqual(hits[0]["rel_path"], "topics/c-vanished.md")
                        self.assertEqual(hits[0]["description"], "Original charlie note.")
            finally:
                conn.close()

    def test_pass2_non_mount_enoent_race_skips_single_file_and_commits_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = self._make_cfg(root)

            store.atomic_write_memory(
                cfg,
                "topics/keep.md",
                _valid_note("Kept note.", "# Keep\n- Stays indexed.\n"),
            )
            store.atomic_write_memory(
                cfg,
                "topics/ephemeral.md",
                _valid_note("Ephemeral note.", "# Ephemeral\n- Unlinked mid-sync.\n"),
            )

            orig_read = index_mod._read_regular_markdown_text

            def _vanish_on_open(md_path: Path):
                if md_path.name == "ephemeral.md":
                    raise FileNotFoundError(errno.ENOENT, "File vanished between Pass 1 and Pass 2")
                return orig_read(md_path)

            conn = open_db(cfg)
            try:
                with mock.patch.object(index_mod, "_read_regular_markdown_text", side_effect=_vanish_on_open):
                    stats = sync_index(conn, cfg)
                self.assertFalse(conn.in_transaction)
                self.assertEqual(stats["updated"], 1)
                indexed = [r["rel_path"] for r in conn.execute("SELECT rel_path FROM memories")]
                self.assertEqual(indexed, ["topics/keep.md"])
            finally:
                conn.close()

    def test_immediate_post_write_sync_visibility_and_no_dead_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            conn = open_db(cfg)
            try:
                tables = {
                    r[0]
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                self.assertNotIn("stop_hook_state", tables)
                self.assertNotIn("pre_invocation_cache", tables)

                store.atomic_write_memory(
                    cfg,
                    "topics/live-visibility.md",
                    _valid_note("First revision note.", "# Live\n- Revision alpha.\n"),
                )
                self.assertEqual(sync_index(conn, cfg), {"total": 1, "updated": 1, "removed": 0})

                # Immediate sub-millisecond overwrite with different byte length is indexed without TTL lag
                store.atomic_write_memory(
                    cfg,
                    "topics/live-visibility.md",
                    _valid_note("Second revision note with extra context.", "# Live\n- Revision bravo.\n"),
                )
                self.assertEqual(sync_index(conn, cfg), {"total": 1, "updated": 1, "removed": 0})
                hits = hybrid_search(conn, cfg, "Revision bravo", sync=False)
                self.assertEqual(len(hits), 1)
                self.assertEqual(hits[0]["description"], "Second revision note with extra context.")
            finally:
                conn.close()


class TestBilingualIndexAndFollowupPhase32(unittest.TestCase):
    def _make_cfg(self, root: Path):
        mem_dir = root / "memory"
        state_dir = root / "state"
        cfg_path = root / "config.json"
        cfg_path.write_text(
            json.dumps({"memory_dir": str(mem_dir), "state_dir": str(state_dir)}) + "\n",
            encoding="utf-8",
        )
        return load_config(config_path=cfg_path, memory_dir=mem_dir, state_dir=state_dir)

    def test_schema_version_6_and_v5_upgrade_rebuilds_stopword_vectors(self) -> None:
        self.assertEqual(INDEX_SCHEMA_VERSION, 6)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            cfg.state_dir.mkdir(parents=True, exist_ok=True)
            for rel_path in (
                "topics/k8s-client-cert-expiry.md",
                "topics/ids-signature-categories.md",
            ):
                store.atomic_write_memory(cfg, rel_path, _load_valid_fixture(rel_path))

            # Seed an older v5 SQLite cache whose vec_json still retained `w:ca` / `w:et`.
            legacy = sqlite3.connect(str(cfg.db_path))
            legacy.executescript(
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
                    'topics/k8s-client-cert-expiry.md',
                    'Kubernetes CA',
                    'Kubernetes CA',
                    'CA and et',
                    1,
                    10,
                    '2026-11-20 00:00',
                    '{"w:ca":0.7,"w:et":0.7}'
                );
                """
            )
            legacy.close()

            conn = open_db(cfg)
            try:
                self.assertEqual(int(conn.execute("PRAGMA user_version").fetchone()[0]), 6)
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 0)

                stats = sync_index(conn, cfg)
                self.assertEqual(stats, {"total": 2, "updated": 2, "removed": 0})
                row = conn.execute(
                    "SELECT vec_json FROM memories WHERE rel_path = 'topics/k8s-client-cert-expiry.md'"
                ).fetchone()
                self.assertIsNotNone(row)
                rebuilt_vec = json.loads(row["vec_json"])
                self.assertNotIn("w:ca", rebuilt_vec)
                self.assertNotIn("w:et", rebuilt_vec)
                self.assertIn("w:kubernetes", rebuilt_vec)

                ids_row = conn.execute(
                    "SELECT vec_json FROM memories WHERE rel_path = 'topics/ids-signature-categories.md'"
                ).fetchone()
                self.assertIsNotNone(ids_row)
                ids_vec = json.loads(ids_row["vec_json"])
                self.assertNotIn("w:et", ids_vec)
                self.assertIn("w:suricata", ids_vec)
            finally:
                conn.close()

    def test_french_stopwords_inclusion_and_strict_collision_exclusions(self) -> None:
        required_included = (
            "ca", "et", "dans", "mes", "avec", "les", "qui", "pour", "tout", "ce", "du",
            "des", "une", "sur", "est", "pas", "oui", "non", "merci", "vas-y", "cet", "since",
        )
        for tok in required_included:
            with self.subTest(included=tok):
                self.assertIn(tok, STOPWORDS)

        strictly_excluded = (
            "car", "ses", "mon", "ont", "eu", "sa", "si", "os", "ip", "ai", "fin", "son",
            "ci", "su", "es", "font", "comment", "vue", "ton", "tel", "dos",
        )
        for tok in strictly_excluded:
            with self.subTest(excluded=tok):
                self.assertNotIn(tok, STOPWORDS)

        self.assertEqual(build_fts_query("Ça, et puis voilà !"), "")
        self.assertEqual(build_feature_vector("Ça et puis voilà"), {})

        # High-signal domain/English/tech short tokens survive intact
        preserved_query = build_fts_query("car SES mon ONT EU SA SI OS IP AI FIN son")
        for tok in ("car", "ses", "mon", "ont", "eu", "sa", "si", "os", "ip", "ai", "fin", "son"):
            self.assertIn(f'"{tok}"', preserved_query)

    def test_french_recall_avoids_ca_et_cet_collisions_and_preserves_tech_short_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self._make_cfg(Path(tmp))
            for rel_path in (
                "topics/k8s-client-cert-expiry.md",
                "topics/ids-signature-categories.md",
                "topics/scheduled-backups.md",
                "projects/demenagement-bureau.md",
                "topics/cloud-infra-short-tokens.md",
            ):
                store.atomic_write_memory(cfg, rel_path, _load_valid_fixture(rel_path))

            conn = open_db(cfg)
            try:
                sync_index(conn, cfg)

                # Confirm bilingual stopword & collision fixes:
                # 1) "ça" does NOT leak Kubernetes CA; "et" does NOT leak IDS ET
                q_drafts = "Super, envoie ça dans mes brouillons s'il te plaît"
                hits_drafts = select_ambient(
                    hybrid_search(conn, cfg, q_drafts, top_k=50, sync=False),
                    cfg=cfg,
                )
                draft_paths = [r["rel_path"] for r in hits_drafts]
                self.assertNotIn("topics/k8s-client-cert-expiry.md", draft_paths)
                self.assertNotIn("topics/ids-signature-categories.md", draft_paths)
                if draft_paths:
                    self.assertEqual(draft_paths[0], "projects/demenagement-bureau.md")

                # 2) French query with many function words still recalls demenagement-bureau cleanly at #1
                q_reno = "Avec les travaux et le bail commercial pour les bureaux, où en sont les devis toiture ?"
                reno_candidates = hybrid_search(conn, cfg, q_reno, top_k=50, sync=False)
                reno_selected = select_ambient(reno_candidates, cfg=cfg)
                self.assertGreaterEqual(len(reno_selected), 1)
                self.assertEqual(reno_selected[0]["rel_path"], "projects/demenagement-bureau.md")
                self.assertNotIn(
                    "topics/ids-signature-categories.md",
                    [r["rel_path"] for r in reno_selected],
                )

                # 3) "cet" does NOT falsely inject `04:30 CET` scheduled-backups note
                q_cet = "Vérifie cet aspect pour le chauffage des bureaux"
                cet_selected = select_ambient(
                    hybrid_search(conn, cfg, q_cet, top_k=50, sync=False),
                    cfg=cfg,
                )
                self.assertNotIn(
                    "topics/scheduled-backups.md",
                    [r["rel_path"] for r in cet_selected],
                )

                # 4) Excluded short domain tokens recall cleanly
                tech_hits = hybrid_search(conn, cfg, "AWS SES EU OS IP AI FIN", top_k=5, sync=False)
                self.assertGreaterEqual(len(tech_hits), 1)
                self.assertEqual(tech_hits[0]["rel_path"], "topics/cloud-infra-short-tokens.md")
            finally:
                conn.close()

    def test_analyze_followup_tokens_bilingual_edge_cases(self) -> None:
        self.assertEqual(FOLLOWUP_WEAK_SIM_MAX, 0.08)
        self.assertIn("applique", FOLLOWUP_GENERIC_WORDS)
        self.assertIn("redemarre", FOLLOWUP_GENERIC_WORDS)
        self.assertIn("restarted", FOLLOWUP_GENERIC_WORDS)
        self.assertIn("cela", ANAPHORIC_FOLLOWUP_CUES)
        self.assertIn("ca", ANAPHORIC_FOLLOWUP_CUES)
        self.assertIn("vas-y", ANAPHORIC_FOLLOWUP_CUES)

        # Empty / whitespace / punctuation / non-str
        for blank in ("", "   \n\t ", "--- !!! ...", None):
            with self.subTest(blank=blank):
                self.assertEqual(analyze_followup_tokens(blank), (True, True, ""))  # type: ignore[arg-type]

        # Short generic confirmations & follow-ups in EN & FR
        generic_prompts = (
            "Go ahead",
            "Apply",
            "Do it",
            "Yes",
            "OK",
            "yes please",
            "Restarted, are we good now ?",
            "Record how it went in a detailed summary status report",
            "Vas-y",
            "Oui, vas-y",
            "Applique",
            "C'est bon",
            "Oui, c'est bon",
            "Redémarré, tout est bon ?",
            "Rede\u0301marre\u0301, c'est bon ?",
            "Super, merci beaucoup !",
            "D'accord, fais-le maintenant",
            "Idem, pareil, merci",
            "Étape 12",
        )
        for prompt in generic_prompts:
            with self.subTest(generic=prompt):
                all_gen, looks_fu, summary = analyze_followup_tokens(prompt)
                self.assertTrue(all_gen, msg=f"{prompt!r} -> {summary!r}")
                self.assertTrue(looks_fu, msg=f"{prompt!r}")
                self.assertEqual(summary, "", msg=f"{prompt!r}")

        # Short French follow-up with 1 domain noun preserves summary and marks looks_followup=True
        all_gen, looks_fu, summary = analyze_followup_tokens(
            "Super, envoie ça dans mes brouillons s'il te plaît"
        )
        self.assertFalse(all_gen)
        self.assertTrue(looks_fu)
        self.assertEqual(summary, "brouillons")

        # 4-digit ports are retained while <=2-digit numbers are filtered
        self.assertEqual(analyze_followup_tokens("port 6432"), (False, True, "port 6432"))

        # Substantive EN & FR queries (>= 5 specific tokens, no anaphora) are NOT follow-ups
        for substantive in (
            "Explain PgBouncer transaction pooling prepared statements advisory locks and port 6432",
            "Explique comment configurer le pare-feu nftables avec des règles VLAN IPS et WireGuard",
        ):
            with self.subTest(substantive=substantive):
                all_gen, looks_fu, summary = analyze_followup_tokens(substantive)
                self.assertFalse(all_gen)
                self.assertFalse(looks_fu)
                self.assertGreaterEqual(len(summary.split()), 5)

        # Long substantive query containing anaphoric cue (`cela` / `that`) marks looks_followup=True
        all_gen_ana, looks_fu_ana, summary_ana = analyze_followup_tokens(
            "Applique cela pour configurer PostgreSQL PgBouncer transaction pooling advisory locks"
        )
        self.assertFalse(all_gen_ana)
        self.assertTrue(looks_fu_ana)
        self.assertIn("pgbouncer", summary_ana)


if __name__ == "__main__":
    unittest.main()
