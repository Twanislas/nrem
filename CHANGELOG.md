# Changelog

All notable changes to `nrem` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-12-11

Initial public release of `nrem` — a harness-agnostic Markdown + SQLite hybrid memory engine for AI agents with zero third-party runtime dependencies (`Python >= 3.11`).

### Core Engine

- **Plain Markdown source of truth + disposable local SQLite index:** Stores curated, human-auditable UTF-8 Markdown notes under `topics/*.md` and `projects/*.md` with required single-line YAML `description` frontmatter and a configurable `max_lines` (`150`) cap.
- **Hybrid BM25 + TF-IDF Reciprocal Rank Fusion (`RRF`) retrieval:** Combines column-weighted SQLite FTS5 (`porter unicode61`) with smoothed-IDF word, 5-character prefix, character 4-gram, and CJK bigram cosine similarity, bilingual English/French stopword filtering, short follow-up query expansion, and a dual absolute/relative ambient relevance gate (`15/15` Hit@1, `1.00` MRR, `6/6` off-topic silence on the built-in benchmark).
- **3-tier XDG architecture:** Separates per-host configuration (`~/.config/nrem/config.json`, `0600`), strictly local disposable SQLite WAL state and rotated hook logs (`~/.local/state/nrem/`, `0700`), and the portable Markdown corpus (`~/.local/share/nrem/memory/`).
- **Multi-host shared corpus resilience:** Supports shared SSHFS/NFS/CephFS mounts with SFTP v3 atomic-rename fallback, resilient `fsync` handling, automatic group-shared (`02775`/`0664`) and synthetic `0777` mount permissions, cross-UID `git -c safe.directory=...`, offline cached-SQLite read fallback, and fail-closed `ENOTCONN` protection on unmounted bare mountpoints.
- **Atomic storage, OCC, & provenance:** Implements temp-file + `fsync` + `os.replace` writes, SHA-256 optimistic concurrency (`expected_sha256`), and inline provenance tags (`#direct`, `#time:YYYY-MM-DD`, `#conv:<harness>:<id>`, `#workspace:<name>`).

### Antigravity Plugin

- **`SessionStart` health diagnostic hook:** Once-per-session fail-open check preserving lazy imports; returns silent `{}` when healthy and emits a `systemMessage` + `user_markdown` warning badge if `memory_dir` is unmounted/unreachable, local `index.sqlite` fails `PRAGMA quick_check(1)`, or `.dream.lock` is stale, expired, or corrupt.
- **`PreInvocation` ambient recall hook:** Incrementally syncs `index.sqlite` and injects a descriptions-only `<memory>` step once per turn with cross-turn deduplication, post-compaction re-injection, `@[Quote]` context extraction, short follow-up carry-over, subagent/swarm brief extraction, and a toggleable user-only `user_markdown` recall badge (`recall_indicator` / `NREM_RECALL_INDICATOR`).
- **`PreToolUse` enforcement hook:** Guards file-mutation tools, `run_command` shell invocations, and `run_workflow` Python scripts (`Script`, `ScriptPath`, `Args`, including top-level `await`) with lazy imports and hard `"deny"` decisions for schema violations, secrets, direct `memory_dir` shell/script mutations, `nrem write --no-validate`, and unauthorized plugin or global-rules edits.
- **`Stop` synthesis nudge hook:** Scores substantive tool activity in primary interactive sessions and emits a single loop-safe synthesis reminder when a turn completes without writing a memory note, automatically suppressed for subagents, swarm workers, maintenance workflows, excluded prompt patterns, and offline mounts.
- **Static rule, CLI shim, & workflow prompts:** Ships always-on `rules/NREM.md`, lexical path-preserving `./bin/nrem` CLI shim, and `suggestedPrompts` for `DREAM_PROMPT.md`, `MEMORY_BOOTSTRAP.md`, and `MEMORY_STUDY.md`.

### Hermes Plugin

- **Native `MemoryProvider` (`requires_hermes: ">=0.23.0"`, verified on `v1.0.x`):** Registers `NremMemoryProvider` with the `🧠` recall glyph, static prefix-cache-safe `system_prompt_block()`, synchronous `< 50 ms` `prefetch()`, `on_turn_start` cold carry-over across restarts and `/resume`, and negative-cached `ctx.turn_origin()` background-turn filtering.
- **Full `plugins.isolation: host` compatibility:** Declares all 6 tools in `plugin.yaml` `provides_tools` (`memory_search`, `memory_similar`, `memory_read`, `memory_write`, `memory_patch`, `memory_delete`), passes `hermes plugins validate` with verdict `host` (`host_ready: true`), and emits structured `AgentNotice` offline storage alerts via `notice_callback`.
- **Safe write tools & non-primary read-only mode:** Provides atomic `memory_patch` (`old_text`/`new_text` or `append`) with SHA-256 OCC, automatic `#conv:hermes:current` session expansion, `_redact_for_provider` egress-mask corruption protection (`RedactedContentError`), and strict read-only tool exposure in `subagent`/`cron`/`flush` contexts.
- **UI configuration, backup, & compaction compatibility:** Ships declarative `config_schema.py` for Hermes Webapp/Desktop settings, multi-profile `HERMES_HOME` isolation, `hermes backup` integration via `backup_paths()`, v1 non-checkpointing operation (`compression.checkpoint_required: false`), and compatibility with Hermes idle background compaction.

### CLI & Operations

- **14 JSON-capable CLI subcommands:** `config`, `search`, `similar`, `sync`, `list`, `read`, `write`, `delete`, `dream`, `doctor`, `eval`, `install`, `uninstall`, and `bundle`.
- **Nightly consolidation (`nrem dream`):** Acquires an atomic corpus lease lock (`.dream.lock`) and dispatches consolidation via Antigravity Hub (`ConversationService/CreateConversation` with `tags: ["nrem-dream"]`, `GetConversation` polling, opt-in `dream_auto_archive_clean` via `UpdateConversation`, graceful CLI/transcript/standalone fallbacks), Hermes, or a custom shell runner, followed by a Zero-Secrets-gated `.git` snapshot.
- **Installer, standalone bundles, & timers:** Idempotent `nrem install` / `--upgrade` / `--editable` / `uninstall`, zero-`uv` stdlib launcher fallback (`~/.local/bin/nrem`), standalone vendored plugin bundling (`nrem bundle` / `make dist`), staged `systemd --user` nightly timer units (`Persistent=false`), and maintenance workflow prompts (`DREAM_PROMPT.md`, `MEMORY_BOOTSTRAP.md`, `MEMORY_STUDY.md`).

### Security

- **38-rule deterministic + scoped-entropy Zero-Secrets scanner:** Lazy-compiled possessive regex engine (`< 1 ms`/note, `< 20 ms` linear time on 100 KB inputs, immune to $O(N^2)$ ReDoS) enforced across `store.py`, Antigravity `PreToolUse`, Hermes `memory_write`/`memory_patch`, `nrem doctor`, and `nrem dream` Git staging.
- **Hardened filesystem & loopback RPC boundaries:** Strict path containment, symlink rejection, `O_NOFOLLOW`/`S_ISREG` TOCTOU protections, isolated `PreToolUse` deny smoke probes in `nrem doctor`, and loopback-only Hub RPCs with proxies/redirects disabled and zero CSRF token logging.
