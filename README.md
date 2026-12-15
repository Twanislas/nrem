<div align="center">
  <img src="./assets/logo.svg" alt="nrem logo" width="96" />
  <h1>nrem</h1>
  <p><strong>Harness-agnostic Markdown + SQLite hybrid memory engine for AI agents</strong></p>
  <p>
    <a href="https://github.com/Twanislas/nrem/actions/workflows/ci.yml">
      <img src="https://github.com/Twanislas/nrem/actions/workflows/ci.yml/badge.svg" alt="CI" />
    </a>
  </p>
  <p>
    <code>Python 3.11&ndash;3.14</code> &middot;
    <strong>Zero third-party runtime dependencies</strong> &middot;
    <code>Apache-2.0</code> &middot;
    Native <strong>Antigravity</strong> &amp; <strong>Hermes</strong> plugins
  </p>
  <p>
    <a href="https://twanislas.github.io/nrem/">Interactive Showcase</a> &middot;
    <a href="CHANGELOG.md">Changelog</a> &middot;
    <a href="CONTRIBUTING.md">Contributing</a> &middot;
    <a href="SECURITY.md">Security</a>
  </p>
</div>

**`nrem`** takes its name from **Non-REM slow-wave sleep**—the biological sleep phase that consolidates short-term episodic traces from the hippocampus into durable, structured neocortical storage without noisy replay. `nrem` brings the same two-stage discipline to AI coding and operations agents:

1. **Inline synthesis & sub-10 ms ambient recall:** Active sessions persist verified technical facts directly into plain, human-auditable Markdown notes (`topics/*.md`, `projects/*.md`), while a disposable local SQLite FTS5 (`BM25`) + TF-IDF hybrid index injects lightweight, descriptions-only recall hints on relevant turns with zero external daemons or LLM extraction calls.
2. **Nightly slow-wave consolidation (`nrem dream`):** A scheduled consolidation pass inspects recently modified notes under a corpus-level lease lock, splits oversized topics (`< 150` lines), merges redundant neighbors, enforces a 38-rule deterministic Zero-Secrets gate, and snapshots clean changes to Git.

---

## Quickstart & Installation

### 1. Unified Install (`uv tool install` or Local Checkout)

Install the `nrem` CLI directly from GitHub or a local repository clone:

```bash
uv tool install git+https://github.com/Twanislas/nrem.git

# Or from a local checkout:
git clone https://github.com/Twanislas/nrem.git
cd nrem
uv tool install .
```

Provision your XDG configuration, `0700` local SQLite state directory, workflow prompts, staged `systemd` user units, and vendored harness plugins in one idempotent command:

```bash
# Install for both Antigravity and Hermes (default when no targets are specified):
nrem install antigravity hermes

# Or point both harnesses at a custom or shared multi-host corpus directory:
nrem install antigravity hermes --memory-dir /path/to/memory
```

**Zero-`uv` stdlib fallback:** On hosts with only `python3 >= 3.11` and no `uv`/`pip` environment, run the installer directly from a source checkout—it writes a self-contained stdlib launcher to `~/.local/bin/nrem`:

```bash
PYTHONPATH=src python3 -m nrem.cli install antigravity hermes
```

#### Activate in Your Harness(es)

- **Antigravity (`agy`):**
  ```bash
  agy plugin enable nrem
  ```
  `nrem install antigravity` installs the vendored plugin into `~/.gemini/config/plugins/nrem` and provisions the `💤 nrem Dreams` Antigravity project at `~/.gemini/config/projects/nrem-memory.json` (`"id": "nrem-memory"`) with scoped `read_file`/`write_file` access to `memory_dir` for headless consolidation runs.

- **Hermes (`>= 0.23.0`):**
  ```bash
  hermes config set memory.provider nrem && \
  hermes config set memory.memory_enabled false && \
  hermes config set memory.user_profile_enabled true
  ```
  - **Gateway daemon reload:** If you run `hermes-gateway.service` in the background, restart it once so the in-process `MemoryProvider` instance reloads:
    ```bash
    systemctl --user restart hermes-gateway.service
    ```
  - **Multi-profile isolation (`~/.hermes/profiles/<name>`):** Prefix commands with `HERMES_HOME=~/.hermes/profiles/<name>` when running `nrem install hermes` to install into `<HERMES_HOME>/plugins/nrem`. Non-default Hermes profiles automatically isolate their derived SQLite state under `<HERMES_HOME>/state/nrem` and honor optional per-profile overrides in `<HERMES_HOME>/nrem.json` or `memory.nrem.{memory_dir,state_dir,config_path}` inside `<HERMES_HOME>/config.yaml`.
  - **Archive integration (`hermes backup`):** `NremMemoryProvider.backup_paths()` registers `memory_dir` and `config_path` with Hermes; when those paths live outside `HERMES_HOME` (and inside `$HOME`), `hermes backup` automatically archives them under `_external/`.

### 2. Standalone Vendored Plugin Bundles (`make dist`)

To distribute or install self-contained plugin directories without installing the `nrem` Python package or creating a virtual environment, run `make dist` (alias for `nrem bundle`):

```bash
make dist
agy plugin install ./plugins/antigravity
```

`nrem bundle` copies `src/nrem` and `prompts/*.md` as regular files (zero symlinks) into `plugins/antigravity/vendor/` and `plugins/hermes/vendor/` and syncs `assets/logo.svg` into `plugins/antigravity/assets/logo.svg`.

### 3. Upgrading, Editable Dev Mode, & Uninstalling

```bash
# Refresh vendored plugin code, prompts, and systemd units without overwriting config.json, state_dir, or memory_dir:
nrem install --upgrade

# Symlink harness plugin directories directly to plugins/{antigravity,hermes} in a source checkout:
nrem install --editable
# (Pass --repo-root /path/to/nrem if invoking an installed wheel binary outside the checkout)

# Remove installed harness plugin directories while strictly preserving config.json, state_dir, and memory_dir:
nrem uninstall
```

---

## 3-Tier XDG Architecture

`nrem` cleanly decouples **per-host configuration**, **disposable per-host SQLite state**, and the **portable plain-Markdown corpus** across standard XDG Base Directories:

```mermaid
flowchart LR
    subgraph HostA["Host A (Workstation or Agent VM)"]
        AgyA["Antigravity (hooks + CLI)"]
        HerA["Hermes (MemoryProvider)"]
        CfgA["Tier 1: Config (~/.config/nrem/config.json, 0600)"]
        StateA["Tier 2: Local State (~/.local/state/nrem/index.sqlite + hooks.log, 0700)"]
        AgyA --> CfgA
        HerA --> CfgA
        AgyA <--> StateA
        HerA <--> StateA
    end

    subgraph Corpus["Tier 3: Shared or Local Markdown Corpus (memory_dir)"]
        Topics["topics/*.md"]
        Projects["projects/*.md"]
        Lock[".dream.lock + optional .git/"]
    end

    subgraph HostB["Host B (Optional Second Host)"]
        HerB["Antigravity / Hermes"]
        StateB["Tier 2: Local State (~/.local/state/nrem/index.sqlite, 0700)"]
        HerB <--> StateB
    end

    AgyA <--> Corpus
    HerA <--> Corpus
    StateA -. "incremental mtime + size sync" .-> Corpus
    HerB <--> Corpus
    StateB -. "incremental mtime + size sync" .-> Corpus
```

| Tier | Default Path | Override Precedence (`CLI` &rarr; `Env` &rarr; `Config` &rarr; `XDG`) | Permissions & Storage Contract |
| :--- | :--- | :--- | :--- |
| **1. Config** | `~/.config/nrem/config.json` | `--config` &rarr; `$NREM_CONFIG` &rarr; `$XDG_CONFIG_HOME/nrem/config.json` | `0700` dir, `0600` atomic JSON file. Thresholds, runner settings, and resolved paths. |
| **2. Local State** | `~/.local/state/nrem/` | `--state-dir` &rarr; `$NREM_STATE_DIR` &rarr; `state_dir` in `config.json` &rarr; `$XDG_STATE_HOME/nrem` | `0700` dir, `0600` `index.sqlite` (`WAL`, `synchronous=NORMAL`, `busy_timeout=5000`), `hooks.log` (locked 2 MB rotation), turn caches. **Strictly local POSIX disk per host—never place on NFS/SMB/SSHFS.** |
| **3. Markdown Corpus** | `~/.local/share/nrem/memory/` | `--memory-dir` &rarr; `$NREM_MEMORY_DIR` &rarr; `memory_dir` in `config.json` &rarr; `$XDG_DATA_HOME/nrem/memory` | Plain UTF-8 Markdown under `topics/<slug>.md` and `projects/<slug>.md`, plus `.dream.lock` and optional `.git/`. Safe on local disks or shared multi-host mounts. |

### Multi-Host Shared Corpus Guidance (SSHFS / NFS / CephFS)

When multiple machines share a single `memory_dir` over SSHFS, NFS, or CephFS while keeping each host's `state_dir` (`index.sqlite`) on local disk:

- **Recommended SSHFS mount flags:**
  ```text
  -o idmap=user,workaround=rename,attr_timeout=2,entry_timeout=2,reconnect,ConnectTimeout=3,ConnectionAttempts=1,ServerAliveInterval=15,ServerAliveCountMax=3
  ```
  `idmap=user` maps remote UID/GID ownership cleanly; `workaround=rename` enables atomic overwrite-renames on SFTP servers without `posix-rename@openssh.com` (`store.py` also includes an automatic `.bak` staging fallback on `EPERM`/`EEXIST` and tolerates `EINVAL`/`ENOSYS`/`EOPNOTSUPP` on `fsync`); `attr_timeout=2,entry_timeout=2` bound attribute staleness to 2 seconds; and `ConnectTimeout=3,ConnectionAttempts=1,ServerAliveInterval=15,ServerAliveCountMax=3` fail fast instead of stalling agent turns when a link drops.
- **Offline cached-SQLite recall & bare-mountpoint protection:** If a network mount goes offline (`EIO`, `ENOTCONN`, `ESTALE`, `ETIMEDOUT`) or unmounts to an empty bare mountpoint directory (`topics/` and `projects/` absent with `0` `.md` files while local `index.sqlite` caches existing rows), `sync_index()` preserves the cached SQLite rows (rolling back if a mount drops mid-sync) so ambient recall and `nrem search` keep working offline. Meanwhile, `atomic_write_memory()`, `read_memory()`, `delete_memory()`, `nrem dream`, `nrem install`, and the Antigravity `Stop` hook fail closed (`ENOTCONN`) so an unmounted mountpoint is never poisoned and cached indices are never wiped.
- **Group-shared permissions & synthetic ACL mounts:** Under `2775` (`setgid`) or `0775` group-shared directories, `nrem` automatically applies `02775` to created subdirectories, `0664` to written notes, and `--shared=group` on `git init`—while skipping `chmod` on synthetic `0777` FUSE/NAS ACL mounts.
- **Cross-UID Git `safe.directory`:** `nrem dream` automatically passes `git -c safe.directory=<memory_dir> -C <memory_dir>` for every Git operation so cross-UID shared mounts never fail ownership checks. For manual `git log`/`git diff` inspection on a shared mount, add it once to your user Git config:
  ```bash
  git config --global --add safe.directory ~/.local/share/nrem/memory
  ```
- **SFTP v3 `mtime` granularity:** SFTP v3 reports 1-second `mtime` timestamps rather than nanosecond POSIX timestamps. `sync_index()` tracks `(mtime_ns, size_bytes)` per note; keep `attr_timeout=2,entry_timeout=2` so cross-host updates re-index immediately.

---

## How Harness Lifecycle Integration Works

### Antigravity (`plugins/antigravity/`)

| Component | Lifecycle / Role | Operational Behavior |
| :--- | :--- | :--- |
| **`SessionStart`** | `./bin/nrem-hook session-start` (`5s` timeout) | Once-per-session fail-open health diagnostic preserving lazy imports. Returns silent `{}` when healthy; injects a `systemMessage` + `user_markdown` badge (`⚠️ nrem — ...`, suppressed to `""` when `recall_indicator` is `false`) if `memory_dir` is an unmounted bare FUSE mountpoint or unreachable, local `index.sqlite` fails `PRAGMA quick_check(1)` / header validation, or `<memory_dir>/.dream.lock` is stale, expired, or corrupt. |
| **`PreInvocation`** | `./bin/nrem-hook pre-invocation` (`5s` timeout) | Incrementally syncs `index.sqlite`, runs hybrid BM25 + TF-IDF search on the user prompt (extracting bounded `@[Quote]` metadata context, previous-prompt fallback on short follow-ups `<= followup_max_words`, `lastUserInput` fallback when `> 8 MB` transcripts omit the turn in the tail window, and step-0 `<SYSTEM_MESSAGE>` brief extraction for subagents and swarm workers), applies the ambient relevance gate, and emits a persistent `<memory>` `systemMessage` step once per turn (`{"injectSteps": [{"systemMessage": {"systemMessage": "<memory>...", "metadata": {"user_markdown": "🧠 nrem — recalled <N> memory|memories"}}}]}`; `user_markdown` is hidden from model context and toggleable via `recall_indicator` / `NREM_RECALL_INDICATOR`), skipping mid-turn step replay and deduplicating identical cross-turn recalls (compact single-key `pre_invocation_cache.json` capped at `200` conversations) while automatically re-injecting after context compaction. |
| **`PreToolUse`** | `./bin/nrem-hook pre-tool-use` (`5s` timeout) | Intercepts file-mutation tools (`write_file`, `edit_file` — both single-edit and multi-edit `Edits` payloads, `write_to_file`, `replace_file_content`, `multi_replace_file_content`, `notebook_edit`, `sed_file`), `run_command`, and `run_workflow` with lazy-loaded imports, deferred `nrem.secrets` import in `store.py`, lazy per-rule regex compilation in `secrets.py`, and `latency_ms` telemetry in `hooks.log`. Hard-denies writes outside `<memory_dir>/{topics,projects}/*.md`, missing single-line YAML `description` frontmatter, notes exceeding `max_lines` (`150`), any match across the 38-rule Zero-Secrets scanner, raw shell mutations (`cp`, `mv`, `rm`, `sed -i`, redirects, inline `python`) targeting `memory_dir`, and any agent mutation of installed plugin files or global user rules (failing closed on child conversations via `rootConversationId != conversationId`). For `run_workflow`, fast-allows scripts unrelated to protected paths without loading `nrem.secrets` or invoking AST parsing, while AST-inspecting inline `Script` and `O_NOFOLLOW`/`S_ISREG`-bounded `ScriptPath` (with top-level `await` support) plus `Args` to deny secrets, direct `memory_dir` mutations, `nrem write --no-validate`, unsafe `subprocess`/`os.exec*`/`shutil`/`open`/`call_tool` bypasses, and unauthorized plugin or global-rules edits. |
| **`Stop`** | `./bin/nrem-hook stop` (`5s` timeout) | Scores tool activity in the current turn (`2` pts for file mutations and `run_command`, `1` pt for read/search tools, `0` pts for UI/orchestration meta-tools such as `update_focus`, `update_steps`, `ask_question`, `exit_plan_mode`, and swarm/task coordination). When a primary interactive turn scores `>= 6` without having written a memory note, injects a single loop-safe synthesis nudge (recorded in `stop_hook_state.json`) instructing a brief non-empty close-out (`"Done."` / `"All set."` — never an empty response). Automatically suppressed for subagents and swarm workers (natively via `rootConversationId != conversationId` with step-0/brief fallbacks), `DREAM_PROMPT` / `MEMORY_BOOTSTRAP` / `MEMORY_STUDY` runs, prompts matching `stop_exclude_patterns`, offline mounts, or when `NREM_STOP_HOOK=0`. |
| **`rules/NREM.md`** | `trigger: always_on` static rule | Concise operating manual defining the `<memory>` trust anchor, `nrem similar` pre-write deduplication, provenance tags, Zero-Secrets discipline, and silent execution (zero meta-commentary). |
| **`./bin/nrem`** | Plugin `PATH` CLI shim | Lexical path-preserving wrapper exposing `nrem` to `run_command` subshells without requiring global `$PATH` edits. |

### Hermes (`plugins/hermes/`, `requires_hermes: ">=0.23.0"`, verified on `v1.0.x`)

- **Native `MemoryProvider` (`🧠` recall glyph) & `plugins.isolation: host` compatibility:** Registers `NremMemoryProvider` via `ctx.register_memory_provider(...)`, declares all 6 tools in `plugin.yaml` `provides_tools`, passes `hermes plugins validate` with verdict `host` (`host_ready: true`, zero private imports or tool collisions), and surfaces `RecallStatus(provider_label="nrem", count=N, glyph="🧠")` whenever ambient memories clear the relevance floor.
- **Prefix-cache-safe `system_prompt_block()`:** Emits a 100% static, session-invariant instruction block so upstream LLM prompt-prefix caches never invalidate across turns (automatically switching to a dedicated read-only prompt in non-primary contexts).
- **Synchronous `< 50 ms` `prefetch(query)` + `on_turn_start` cold carry-over + negative-cached `turn_origin()` guard:** Runs incremental SQLite sync + hybrid search + ambient filtering synchronously before turn generation, returning metadata-only one-line descriptions for `<memory-context>` while skipping trivial acknowledgements/slash commands (`is_trivial_prompt()`), workflow prompt runs, active consolidation passes (`NREM_DREAM_ACTIVE=1`), and Hermes `v1.0.x` background/system wakeups detected via duck-typed `ctx.turn_origin()`. Missing `turn_origin` attributes (`AttributeError` / host-isolation `PluginHostError`) are negative-cached per `ctx` so host-isolated turns avoid repeated failing RPC round-trips while keeping full backwards compatibility with `v0.23.x`. Overrides `on_turn_start(..., previous_message=...)` to cold-seed prior query context from persisted history so bilingual follow-up expansion survives `hermes-gateway.service` restarts and `/resume`.
- **Degraded-Storage `AgentNotice` Alerts (`notice_callback`):** Captures `notice_callback` in `initialize()` (rebindable via `on_session_switch()`, never firing during init) and emits a structured `AgentNotice` (`level="warn"`, `kind="sticky"`, `key="nrem.storage_offline"`, compatible with both `plugins.isolation: host` wire reconstruction and in-process `agent.credits_tracker.AgentNotice`) once per mount outage when `memory_dir` goes offline during `prefetch()` (cached-SQLite fallback) or mutating tool calls (`memory_write`, `memory_patch`, `memory_delete`), automatically resetting once storage recovers online.
- **v1 Non-Checkpointing Design & Idle Compaction Compatibility:** `nrem` intentionally stays on Hermes's v1 non-checkpointing `MemoryProvider` API (keep `compression.checkpoint_required: false` in Hermes config) to honor the zero-LLM-extraction ADR and keep notes `< 150` lines rather than dumping raw transcript checkpoints. Hermes idle background compaction (`compression.idle_compact_after_seconds`, `prepare_ahead`, and prompt-cache-edge compaction) works seamlessly alongside `nrem` (`in_place: true` preserves `session_id`; `in_place: false` calls `on_session_switch()`).
- **Plugin Doctor Note under `plugins.isolation: host`:** `hermes plugins doctor` runs import/registration checks only in-process and refuses third-party plugins when `plugins.isolation: host` is active. To run `doctor` without relaxing your main profile, invoke it from a separate development profile configured with `plugins.isolation: in_process`: `hermes -p <dev-profile> plugins doctor <path>` (expect 6 benign `provides_tools` warnings on memory providers because `plugin_dev.py` inspects `ctx.register_tool` rather than merging `MemoryProvider.get_tool_schemas()`, unlike `hermes plugins validate`).
- **Native Dashboard / Desktop Config Panel (`config_schema.py`):** Ships a pure declarative `plugins/hermes/config_schema.py` (`STORAGE_PROVIDER`) paired with uninitialized-safe `read_config_fields()` / `write_config_fields()` so `memory_dir`, `state_dir`, and `config_path` can be configured directly in the Hermes Webapp/Desktop UI with per-profile isolation and dynamic placeholders (in addition to CLI `hermes memory setup`).
- **6 Native Function-Calling Tools:** `memory_search`, `memory_similar`, `memory_read`, `memory_write`, `memory_patch`, and `memory_delete`—including atomic incremental patching (`memory_patch` exact `old_text`/`new_text` replacement with ambiguity detection or clean `append`), SHA-256 optimistic concurrency (`expected_sha256` from `memory_read`), and automatic expansion of `#conv:hermes:current` to `#conv:hermes:<session_id>` (rejecting unresolved `:current` placeholders when no session is bound).
- **Read-Only Non-Primary Contexts (`subagent` / `cron` / `flush`):** Whenever `agent_context != "primary"`, `get_tool_schemas()` exposes only the 3 read-only tools (`memory_search`, `memory_similar`, `memory_read`) and `handle_tool_call()` rejects `memory_write`, `memory_patch`, and `memory_delete` with `ReadOnlyContextError`.
- **Hermes `_redact_for_provider` Corruption Guard:** Hermes scrubs outbound secret-like substrings in tool arguments into `[redacted]`, `***`, or `head6...tail4` masks before dispatching tool calls. `memory_write` and `memory_patch` run both the 38-rule Zero-Secrets scanner and an egress-mask detector (`RedactedContentError`), failing closed so scrubbed credentials or mangled config snippets never overwrite notes. For harmless documentation examples, wrap placeholders in `<angle_brackets>` or `${VAR}` (e.g. `secretKey: "<placeholder>"`, `--token=${API_TOKEN}`, `redis://:<password>@host:6379/0`).

---

## Nightly Dream Consolidation & Workflows (`prompts/` + `systemd/`)

### Automated Consolidation (`nrem dream` + `prompts/DREAM_PROMPT.md`)

`nrem dream` runs periodic slow-wave consolidation across `memory_dir`:

1. **Corpus lease lock (`<memory_dir>/.dream.lock`):** Acquired atomically (`O_CREAT | O_EXCL`, `0644`) with `{host, pid, acquired_at, expires_at}` (default TTL `3600s` via `dream_lock_ttl_seconds`). Reclaims expired or dead-local-PID leases automatically and releases cleanly on `SIGINT`/`SIGTERM`.
2. **Harness runner dispatch (`--runner {antigravity,hermes,custom}`, optional `--model MODEL`, default timeout `900s`):**
   - **`antigravity` (default):** Detects an active `antigravity-cli-daemon.service` Hub process matching `$HOME` (bypass with `NREM_DISABLE_AGY_HUB=1`) and creates the run via loopback `ConversationService/CreateConversation` with `projectId`, `title`, `tags: ["nrem-dream"]`, optional `model`, and `prompt`—gracefully falling back to `agy agentapi new-conversation [--model=<model>]` plus best-effort `nrem-dream` tagging via `UpdateConversation` when `CreateConversation` is unavailable or unauthorized. Completion is polled via `ConversationService/GetConversation` `state.runState` over loopback HTTP (proxies/redirects disabled, zero CSRF leaks, startup-race guard, terminal transcript error checks) with seamless `transcript.jsonl` quiescence fallback, and falls back automatically to standalone `agy -p --dangerously-skip-permissions [--model <model>] [--project nrem-memory]` when no Hub daemon is active. When opt-in `dream_auto_archive_clean` (`NREM_DREAM_AUTO_ARCHIVE_CLEAN`) is enabled, clean no-op runs (`git.status == "clean"`) are archived via `ConversationService/UpdateConversation`.
   - **`hermes`:** Executes `hermes chat -Q --yolo --source tool [--model <model>] -q "<prompt_instruction>"` with `NREM_DREAM_ACTIVE=1` exported so recursive ambient recall is suppressed during consolidation.
   - **`custom`:** Executes `/bin/sh -c "<cmd>"` (via `--cmd` or `dream_custom_cmd` in `config.json`) with `NREM_DREAM_ACTIVE=1`, `NREM_DREAM_PROMPT`, `NREM_DREAM_PROMPT_PATH`, and (when set) `NREM_DREAM_MODEL` exported.
3. **Corpus grooming & index sync:** Inspects recently modified notes (e.g., `nrem list --modified-within-hours 48`), enforces frontmatter and `< 150`-line size limits, merges overlapping peers found via `nrem similar`, audits inline `#time` / `#direct` / `#conv` / `#workspace` provenance and Zero-Secrets hygiene, and refreshes the local index (`nrem sync`).
4. **Zero-Secrets gated `.git` snapshot:** When `<memory_dir>/.git` exists, `nrem dream` scans every corpus file *and* every staged Git index blob through the 38-rule Zero-Secrets scanner before committing `dream: YYYY-MM-DD` (unstaging all changes and aborting on any violation).

To enable optional Git version history inside your memory corpus:

```bash
git -C ~/.local/share/nrem/memory init
printf '.*\n.dream.lock\n' >> ~/.local/share/nrem/memory/.gitignore
```

### Enabling the Nightly Systemd User Timer

`nrem install` stages `nrem-dream.service` (`Type=oneshot`, `TimeoutStartSec=15m`, `ExecStart=/usr/bin/env nrem dream`) and `nrem-dream.timer` (`OnCalendar=*-*-* 04:00:00`, `Persistent=false`, `RandomizedDelaySec=5m` — disabling catch-up bursts after reboots or schedule edits so consolidation waits for the next nightly window) into `~/.config/systemd/user/`. Enable the timer with:

```bash
systemctl --user daemon-reload && systemctl --user enable --now nrem-dream.timer

# Optional: keep user timers active when logged out on headless Linux hosts:
loginctl enable-linger "$USER"
```

> [!WARNING]
> **Shared Multi-Host Corpus Rule:** When `memory_dir` is mounted across multiple hosts (SSHFS/NFS/CephFS), enable `nrem-dream.timer` **on a single host only**. While `.dream.lock` prevents concurrent corruption, running nightly consolidation timers on every client host wastes LLM quota on redundant passes.

### On-Demand Workflows (`prompts/`)

 Installed into `~/.local/share/nrem/prompts/` (and surfaced as `suggestedPrompts` in Antigravity):

- **`MEMORY_BOOTSTRAP.md` (One-Shot Corpus Bootstrap):** Statelessly seeds an empty or newly initialized `nrem` corpus from bounded local workspaces, project documentation, or recent Antigravity/Hermes session history—deduplicating against baseline user rules and populating `topics/` and `projects/` without writing tracking state files.
- **`MEMORY_STUDY.md` (On-Demand Deep Study):** Guides an agent to systematically research a target repository, architecture, or technical domain from primary sources, check existing corpus coverage, and synthesize concise (`< 150`-line), cross-linked notes under `topics/` and `projects/` with inline provenance and Zero-Secrets compliance.

---

## CLI, Config & Provenance Reference

### `nrem` CLI Subcommands (All 14 Commands)

Global flags `--version`, `--config PATH`, `--memory-dir DIR`, and `--state-dir DIR` are accepted before or after any subcommand; every subcommand supports `--json` for machine-readable output.

| Subcommand | Signature & Key Flags | Purpose |
| :--- | :--- | :--- |
| **`config`** | `nrem config [--json]` | Print resolved XDG paths (`config_path`, `state_dir`, `memory_dir`, `db_path`, `hook_log_path`) and active thresholds. |
| **`search`** | `nrem search <query> [--limit 8] [--json]` | Run hybrid SQLite FTS5 (`BM25`) + TF-IDF cosine Reciprocal Rank Fusion search. |
| **`similar`** | `nrem similar <path_or_topic> [--limit 5] [--json]` | Find nearest existing notes to a file path or draft topic (excludes self when given a corpus file). |
| **`sync`** | `nrem sync [--json]` | Incrementally synchronize `<memory_dir>/**/*.md` (`mtime_ns`, `size_bytes`) into local `index.sqlite`. |
| **`list`** | `nrem list [--modified-within-hours H] [--json]` | List all indexed memories ordered by relative path, optionally filtered to the last `H` hours. |
| **`read`** | `nrem read <target> [--json]` | Read a memory file inside `memory_dir` (returns parsed frontmatter, line count, and `sha256` with `--json`). |
| **`write`** | `nrem write <target> [--content TEXT] [--expected-sha256 HEX] [--no-validate] [--json]` | Atomically validate (Zero-Secrets, UTF-8, single-line YAML `description`, `<= max_lines`) and write under `topics/` or `projects/` (reads `stdin` when `--content` is omitted). |
| **`delete`** | `nrem delete <target> [--expected-sha256 HEX] [--json]` | Containment-checked deletion under `topics/` or `projects/` with optional SHA-256 concurrency check and index sync. |
| **`dream`** | `nrem dream [--runner {antigravity,hermes,custom}] [--model MODEL] [--cmd CMD] [--timeout 900] [--dry-run] [--json]` | Run corpus consolidation under `<memory_dir>/.dream.lock` followed by Zero-Secrets gated `.git` snapshot. |
| **`doctor`** | `nrem doctor [--transcript PATH] [--json]` | Read-only audit of config, `0700` `state_dir`, SQLite integrity, frontmatter/line caps, 38-rule secret scan across corpus, installed Antigravity `PreToolUse` deny smoke probe (isolated temp sandbox), and optional `transcript.jsonl` schema check. |
| **`eval`** | `nrem eval [--cases PATH] [--json]` | Run synthetic (`15` positive + `6` negative) or custom live-corpus Hit@1 / MRR / ambient silence benchmark. |
| **`install`** | `nrem install [targets ...] [--upgrade] [-e\|--editable] [--home DIR] [--repo-root DIR] [--json]` | Idempotently provision config, `0700` state dir, `~/.local/bin/nrem` launcher, prompts, systemd units, and `antigravity` / `hermes` plugins. |
| **`uninstall`** | `nrem uninstall [targets ...] [--home DIR] [--repo-root DIR] [--json]` | Remove installed harness plugin directories while preserving `config.json`, `state_dir`, and `memory_dir`. |
| **`bundle`** | `nrem bundle [--repo-root DIR] [--json]` | Vendor `src/nrem` and `prompts/*.md` into `plugins/*/vendor/` for standalone distribution (`make dist`). |

### `config.json` Keys & Environment Variables

| `config.json` Key | Type | Default | Constraints & Description |
| :--- | :---: | :--- | :--- |
| `memory_dir` | `str` | `~/.local/share/nrem/memory` | Markdown corpus directory (`topics/` & `projects/`). Overridden by `--memory-dir` or `$NREM_MEMORY_DIR`. |
| `state_dir` | `str` | `~/.local/state/nrem` | Per-host local SQLite & log state directory (`0700`). Overridden by `--state-dir` or `$NREM_STATE_DIR`. |
| `ambient_min_sim` | `float` | `0.03` | `>= 0.0`. Absolute TF-IDF cosine floor required for ambient recall injection. |
| `ambient_rel_sim` | `float` | `0.4` | `>= 0.0`. Relative floor (`ambient_rel_sim * best_sim`) pruning weak tail matches on focused queries. |
| `ambient_top_k` | `int` | `6` | `>= 0`. Maximum number of memory descriptions injected into an ambient `<memory>` block. |
| `followup_max_words` | `int` | `18` | `>= 0`. Word-count threshold enabling previous-prompt query expansion / carry-over on terse follow-ups. |
| `max_lines` | `int` | `150` | `>= 4`. Maximum line count enforced per Markdown note on validated writes and `nrem doctor`. |
| `dream_runner` | `str` | `"antigravity"` | Consolidation runner backend: `"antigravity"`, `"hermes"`, or `"custom"` (defaults to `"hermes"` on Hermes-only `nrem install hermes`). |
| `dream_model` | `str` | `""` | Optional model ID or tier passed to `nrem dream` (`--model` / `$NREM_DREAM_MODEL` override; `""` uses runner default). |
| `dream_custom_cmd` | `str` | `""` | Shell command executed by `/bin/sh -c` when `dream_runner` (or `--runner`) is `"custom"`. |
| `dream_lock_ttl_seconds` | `int` | `3600` | `> 0`. Lease TTL in seconds written to `<memory_dir>/.dream.lock` before a lock is considered stale. |
| `stop_exclude_patterns` | `list[str]` | `[]` | Non-empty regex patterns suppressing the Antigravity `Stop` nudge when matched against session/turn prompts. |
| `recall_indicator` | `bool` | `true` | Emit compact user-only `metadata.user_markdown` recall badge (`🧠 nrem — recalled <N> memory\|memories`) on Antigravity `PreInvocation` (and degraded warning badge on `SessionStart`). Overridden by `$NREM_RECALL_INDICATOR`. |
| `dream_auto_archive_clean` | `bool` | `false` | Opt-in: archive clean no-op Antigravity Hub dream conversations (`git.status == "clean"`) via `ConversationService/UpdateConversation`. Overridden by `$NREM_DREAM_AUTO_ARCHIVE_CLEAN`. |

| Environment Variable | Scope & Effect |
| :--- | :--- |
| `NREM_CONFIG` | Overrides path to `config.json` (default `$XDG_CONFIG_HOME/nrem/config.json` or `~/.config/nrem/config.json`). |
| `NREM_MEMORY_DIR` | Overrides `memory_dir` from `config.json` and `$XDG_DATA_HOME/nrem/memory`. |
| `NREM_STATE_DIR` | Overrides `state_dir` from `config.json` and `$XDG_STATE_HOME/nrem`. |
| `NREM_DREAM_MODEL` | Overrides `dream_model` from `config.json` for `nrem dream` (overridden by CLI `--model`). |
| `NREM_RECALL_INDICATOR` | Overrides `recall_indicator` from `config.json` (`true`/`false`/`1`/`0`/`yes`/`no`/`on`/`off`) for Antigravity `PreInvocation` / `SessionStart` `user_markdown` badges. |
| `NREM_DREAM_AUTO_ARCHIVE_CLEAN` | Overrides `dream_auto_archive_clean` from `config.json` (`true`/`false`/`1`/`0`/`yes`/`no`/`on`/`off`) to auto-archive clean no-op Antigravity Hub dream runs. |
| `NREM_STOP_HOOK` | Set to `0`, `false`, `no`, or `off` to disable the Antigravity `Stop` synthesis nudge. |
| `NREM_DREAM_ACTIVE` | Set to `1` automatically by `nrem dream` to suppress recursive ambient recall during consolidation. |
| `NREM_DREAM_PROMPT_PATH` | Explicit file path override for `DREAM_PROMPT.md` resolution during `nrem dream`. |
| `NREM_DISABLE_AGY_HUB` | Set to `1` to bypass `antigravity-cli-daemon.service` Hub detection and force standalone `agy -p`. |
| `NREM_AGY_PROJECT_ID` | Overrides the Antigravity project ID (`nrem-memory`) passed during `nrem dream`. |
| `HERMES_HOME` | Selects target Hermes home/profile directory (`~/.hermes` or `~/.hermes/profiles/<name>`) for plugin install & runtime isolation. |
| `NREM_REPO_ROOT` / `NREM_FORCE_VENDOR` | Overrides source checkout discovery (`NREM_REPO_ROOT`) or forces plugin `vendor/` imports inside a repo (`NREM_FORCE_VENDOR=1`). |

### Inline Provenance Tags

Anchor memory bullets with inline provenance tags at the end of the line so future turns can audit recency, authority, and origin:

- **`#direct`** — Fact, constraint, or preference **explicitly stated by the user** (never agent-inferred).
- **`#time:YYYY-MM-DD`** — Date when the behavior, root cause, or decision was verified (`#time:2026-11-14`).
- **`#conv:<harness>:<id>`** — Session origin (`#conv:agy:a1b2c3d4`, `#conv:hermes:s-8f92a1`, or `#conv:<id>`; `#conv:hermes:current` auto-expands in Hermes `memory_write` and `memory_patch`).
- **`#workspace:<name>`** — Scopes an observation to one repository or project workspace (`#workspace:checkout-api`).

---

## Why We Built It This Way (7 Architectural Decision Records)

### 1. Plain Markdown as Source of Truth + Disposable Local SQLite Index (vs. Vector DB Daemons)
Vector database servers (Qdrant, Chroma, Milvus) introduce background processes, schema migrations, port conflicts, and opaque binary storage for corpora that rarely exceed a few hundred curated engineering notes. In `nrem`, plain UTF-8 Markdown files under `topics/` and `projects/` are the **only** source of truth: you can `grep`, edit in `$EDITOR`, sync via `rsync`/SSHFS, or review every change with `git diff`. `index.sqlite` is 100% disposable—delete it anytime and `nrem sync` rebuilds it from disk in milliseconds.

### 2. `$0` Extra LLM Extraction Calls on Recall & Write (Curated Synthesis vs. Noisy Transcript Chunking)
Pipelines that pipe raw chat transcripts through background "memory extractor" LLM calls on every turn pay a per-turn API tax, break flat-rate CLI subscriptions that lack separate API keys, and pollute storage with mid-debugging dead ends. In `nrem`, the primary agent synthesizes verified conclusions inline at the end of substantive work using reasoning context it already holds, while recall is pure deterministic local math (`$0` API cost, zero network latency).

### 3. Descriptions-Only `<memory>` Ambient Index (vs. Dumping Full Notes into Context)
Auto-injecting full Markdown note bodies into every prompt wastes thousands of tokens per turn, degrades attention with tangential runbooks, and busts upstream prompt caches. `nrem` requires a single-sentence YAML `description` at the top of every file and injects **only** `path`, `updated`, `relevance`, and `description` (`~30` tokens per match). The agent reads the full Markdown body on demand (`nrem read` / `memory_read`) only when the task actually needs it.

### 4. 3-Tier XDG Separation (vs. Storing `index.sqlite` Inside `PLUGIN_DATA` or on Network Mounts)
Burying SQLite indices inside a harness's private plugin directory prevents Antigravity and Hermes from sharing memory and risks wiping state during plugin upgrades. Conversely, placing SQLite `WAL` files (`mmap`-backed `-shm` + `-wal`) on NFS, SMB, or FUSE/SSHFS mounts triggers `SQLITE_CORRUPT` and `fcntl` lock hangs. Splitting `~/.config/nrem` (config), `~/.local/state/nrem` (strictly local per-host SQLite WAL), and `~/.local/share/nrem/memory` (shareable Markdown corpus) gives multi-harness and multi-host setups POSIX local speed with zero lock contention.

### 5. Hybrid SQLite FTS5 (`BM25`) + Character/Word TF-IDF Cosine RRF + Relevance Gate (vs. Heavy ML Dependencies)
Dense neural embeddings require hundreds of megabytes of `torch`/`onnxruntime` wheels and model downloads yet routinely miss exact technical tokens (`ENOSPC`, `CooperativeStickyAssignor`, MTU `1412`, CLI flags). `nrem` fuses column-weighted SQLite FTS5 `porter unicode61` `BM25` (`description=8.0, title=5.0, path_tokens=4.0, body=1.0`) with smoothed-IDF word, 5-char prefix, character 4-gram, and CJK bigram cosine similarity via Reciprocal Rank Fusion (`k=20`). Assigning maximum IDF to unseen query terms and gating ambient recall with `max(ambient_min_sim, ambient_rel_sim * best)` delivers **`15/15` (`100%`) Hit@1**, **`1.00` MRR**, **`6/6` (`100%`) off-topic silence**, and **`< 5 ms` query latency** on `nrem eval` with **`0` third-party dependencies**.

### 6. Deterministic Pre-Write Zero-Secrets Gate (`< 1 ms/note`) + `< 150`-Line Topic Decomposition
Prompt-level "please don't save secrets" rules eventually fail under long debugging sessions. `nrem` enforces a 38-rule deterministic scanner combining possessive regular expressions (`< 1 ms` per note, `< 20 ms` linear time on 100 KB inputs—immune to $O(N^2)$ ReDoS) and scoped Shannon entropy checks, carefully tuned to allow DevOps/Kubernetes kebab-case resource identifiers (`secret: ingress-mtls-ca`) while hard-blocking API keys, tokens, PEM/Age private keys, and credentialed DSNs across `store.py`, `PreToolUse`, Hermes `memory_write`/`memory_patch`, and `nrem dream` Git staging. `store.py` defers importing `nrem.secrets` until write-time validation and `secrets.py` compiles its 38 rules lazily on demand (with tier-factored keyword-assignment patterns), keeping read-only hooks and `import nrem.index` free of regex compilation overhead. Pairing this with a strict `< 150`-line limit forces broad topics to decompose into crisp, high-precision notes.

### 7. Keeping Maintenance Workflows in `prompts/` Instead of Always-On Skills/Rules (`0` Per-Turn Token Tax)
Corpus consolidation (`DREAM_PROMPT.md`), historical transcript backfill (`MEMORY_BOOTSTRAP.md`), and deep repository study (`MEMORY_STUDY.md`) are comprehensive multi-step playbooks invoked only on a nightly timer or explicit user request. Shipping them in `prompts/` rather than always-on `rules/` or skill registries keeps routine interactive turns lean—paying **`0` extra system-prompt tokens** until a maintenance workflow is explicitly executed.

---

## Development & Verification

```bash
make test     # Run the full stdlib unittest suite
make eval     # Run the 15-positive + 6-negative hybrid retrieval & ambient silence benchmark
make doctor   # Audit local config, permissions, SQLite integrity, and corpus hygiene
make dist     # Populate standalone vendored plugin trees under plugins/*/vendor/
make clean    # Clean build/, dist/, egg-info, and plugins/*/vendor/
```

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for local fixture usage, mirrored file checks, and harness plugin validation commands, [`CHANGELOG.md`](CHANGELOG.md) for release notes, [`SECURITY.md`](SECURITY.md) for our threat model and vulnerability reporting process, and the [interactive showcase](https://twanislas.github.io/nrem/) for a side-by-side recall walkthrough.

## License

Licensed under the [Apache License, Version 2.0](LICENSE) (`NOTICE` included).

## Disclaimer

> [!NOTE]
> Disclaimer: This is a personal project. The views, code, and opinions expressed here are my own and do not represent those of my current or past employers.
