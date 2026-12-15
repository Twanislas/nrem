# Cold-Start Corpus Bootstrap

You are executing a standalone, one-shot bootstrap pass to seed an empty or newly initialized `nrem` long-term memory corpus from existing local context (workspaces, project documentation, configuration files, or bounded recent conversation history).

Follow this runbook end to end without modifying any source code, plugin files, or user rule files.

## 1. Operational Model & Stateless Contract

`nrem` divides memory maintenance into three distinct lifecycles:

- **One-shot seeding (`prompts/MEMORY_BOOTSTRAP.md`)**: This run. Populates a cold or sparse corpus from pre-existing local material.
- **Continuous inline capture (`NREM.md` / Hermes memory protocol)**: Normal day-to-day recording of newly verified insights during active sessions.
- **Periodic consolidation (`prompts/DREAM_PROMPT.md` via `nrem dream`)**: Scheduled or on-demand offline pruning, merging, and hygiene verification.

**Strictly stateless execution:**

- Create **no** cursor files, sync watermarks, checkpoint JSONs, skip lists, blacklists, or run logs anywhere — not inside `<memory_dir>`, not inside `<state_dir>`, and not inside user workspaces.
- Idempotency comes exclusively from inspecting the live corpus before writing. If a user runs bootstrap again later, existing notes prevent duplication through neighbor lookup rather than external tracking state.

## 2. Filesystem Boundaries & Harness Tooling

### Writable Surface vs. Read-Only Zones

- **Writable ONLY**: Markdown notes at `<memory_dir>/topics/<slug>.md` and `<memory_dir>/projects/<slug>.md`. Never write top-level files in `<memory_dir>`, hidden/dotfile paths, symlinks, or manual `_index.md` catalog pages.
- **Strictly read-only (never create, edit, move, or delete)**:
  - Installed plugin bundles and package code: `~/.gemini/config/plugins/nrem/`, `~/.hermes/plugins/nrem/`, `site-packages/nrem`, and any `nrem` source checkout.
  - Global user rules and profile files: `~/.gemini/config/rules/`, `~/.gemini/config/AGENTS.md`, `~/.hermes/SOUL.md`, and `~/.hermes/memories/USER.md`.
  - User repositories, project configs, documentation trees, and conversation transcripts being mined.
- **Never duplicate standing rules**: Inspect global rule and profile files read-only solely to see what is already loaded into every session. Skip any preference, identity fact, or policy already covered there.

### Tooling by Harness

| Action | Antigravity | Hermes (primary session only) |
| --- | --- | --- |
| Inspect paths & config | `nrem config --json` | `hermes memory status` (or `nrem config --json` if CLI is present) |
| Survey existing notes | `nrem list` / `nrem search "<q>"` | `memory_search` (plus read-only directory scan of `<memory_dir>` if shell read access is available) |
| Check duplicates first | `nrem similar "<path_or_topic>"` | `memory_similar` |
| Read an existing note | `nrem read "<target>"` or native `read_file` | `memory_read` |
| Create or update a note | `nrem write "<target>"` (stdin or `--content`, optional `--expected-sha256`) or native `write_file` / `edit_file` | `memory_write` (new note / full rewrite) or `memory_patch` (incremental edit/append) with optional `expected_sha256` |
| Remove an obsolete note | `nrem delete "<target>"` | `memory_delete` |
| Refresh & verify index | `nrem sync` then `nrem doctor` | Automatic on `memory_write` / `memory_patch` / `memory_delete`; verify retrieval with `memory_search` (and `nrem doctor` if CLI is installed) |

**Harness-specific constraints:**

- **Antigravity**: Never mutate `<memory_dir>` with raw shell commands (`>`, `>>`, `tee`, `rm`, `mv`, `cp`, `sed -i`, or inline Python file writes) and never pass `--no-validate` to `nrem write`; `PreToolUse` blocks them.
- **Hermes**: Bootstrap must run in a `primary` session (subagent, cron, and flush contexts are read-only). Persist corpus notes through `memory_write` / `memory_patch` rather than Hermes's built-in `memory` (`MEMORY.md`) tool or direct terminal edits, so validation, Zero-Secrets checks, and SQLite indexing run atomically.

## 3. Seeding Workflow

### Step 1 — Baseline Corpus & Rule Survey

1. Resolve the active `nrem` layout (`config_path`, `state_dir`, `memory_dir`, and `max_lines`, default `150`) via `nrem config --json` (or `hermes memory status` in Hermes). Defaults follow XDG paths (`~/.config/nrem/config.json`, `~/.local/state/nrem`, `~/.local/share/nrem/memory`) unless overridden by config or environment variables.
2. Survey existing notes in `<memory_dir>/topics/` and `<memory_dir>/projects/` using `nrem list` (or `memory_search` / a read-only listing of `<memory_dir>` in Hermes). Record existing slugs so later steps extend them instead of creating parallel files.
3. Read standing user rule files read-only (if present) to establish an exclusion baseline so you do not mirror permanent rule content into the corpus.
4. Establish source scope:
   - If the user named specific repositories, folders, or time windows, stay strictly within that scope.
   - Otherwise, seed from the active workspace(s) plus a bounded recent slice of local conversation history when accessible.

### Step 2 — Bounded Source Collection

Harvest high-signal sources while enforcing strict context budgets so large logs never drown out durable facts:

- **Workspace & repository documentation**: Prioritize `README.md`, architecture notes, ADRs, runbooks, build/task files (`Makefile`, `justfile`, `Taskfile.yml`), CI workflows, deployment manifests, and top-level project manifests (`pyproject.toml`, `package.json`, `Cargo.toml`, `go.mod`, `compose.yaml`).
- **Skip low-signal noise**: Ignore dependency directories (`node_modules/`, `.venv/`, `vendor/`), lockfiles, generated build artifacts, minified bundles, binary files, and raw test fixtures.
- **Bounded recent session history** (when available): Inspect only a tight recent window (for example, the most recent 5–15 substantive sessions or last couple of weeks). Prefer compact structured logs (such as Antigravity `transcript.jsonl` files) over verbose raw tool dumps, and skip empty, aborted, or trivial sessions.
- **Stop at diminishing returns**: A small, high-trust starter corpus beats an exhaustive dump of fragile notes.

### Step 3 — Signal Triage & Fact Verification

Filter every candidate finding before drafting a note:

- **Seed (high durability)**:
  - Verified architecture invariants, service boundaries, data flows, and non-obvious design decisions.
  - Reproducible build, test, toolchain, or environment quirks (and their exact working commands/flags).
  - Operational runbooks, deployment workflows, and validated recovery procedures.
  - Explicit user preferences, conventions, and workflow directives stated directly by the user (if not already in standing user rules).
- **Drop (noise or risk)**:
  - Transient debugging steps, temporary workarounds, one-off stack traces, or stale WIP plans.
  - Unverified guesses, inferred habits not stated by the user, or claims you could not verify against current files/transcripts.
  - Raw source code listings or config dumps that belong in the repository itself.
  - Anything already recorded in global user rules or profile files.
- **Resolve conflicts toward ground truth**: When a recent workspace file contradicts an older conversation transcript, trust the verified current file and discard the outdated claim.

### Step 4 — Deduplication & Note Authoring

Route each verified cluster of facts to a clear, kebab-case slug:

- `topics/<slug>.md` — cross-project technologies, reusable runbooks, tooling gotchas, and user workflow preferences.
- `projects/<slug>.md` — repository-specific architecture, build/release pipelines, deployment topology, and project conventions.

Before creating any note:

1. **Check neighbors first**: Run `nrem similar "<proposed topic and summary>"` (or `memory_similar`) and `nrem search` (or `memory_search`). If an overlapping note already exists, read it first (`nrem read` / `memory_read`) and update it in place — superseding stale facts rather than appending contradictions — with optimistic concurrency (`expected_sha256` where supported) instead of creating a duplicate slug.
2. **Enforce frontmatter and length limits**:
   - Begin every file with YAML frontmatter containing a single-line, keyword-rich `description:` (never use block scalars like `|` or `>` or multi-line indented YAML).
   - Keep every note strictly under 150 lines (`<= max_lines`). When a subject grows broad, split it into focused sibling notes and connect them with relative Markdown links (`[sibling.md](./sibling.md)` or `[related.md](../topics/related.md)`).
3. **Enforce Zero-Secrets strictly**:
   - Never write passwords, API keys, bearer/session tokens, private key blocks, JWTs, credential-bearing URLs (`user:pass@host`), inline CLI password flags, or masked/redacted tokens (`[redacted]`, `***`, `prefix...suffix`).
   - Record only environment variable names (`${VAR_NAME}`) or secret file paths (e.g., `/run/secrets/registry_auth`). In syntax examples, use `<placeholder>` or `${ENV_VAR}` placeholders.
4. **Apply accurate provenance tags**:
   - `#direct` — **strictly** for explicit statements, rules, or preferences directly spoken/written by the user. Never tag repo documentation, inferred patterns, or agent discoveries as `#direct`.
   - `#time:YYYY-MM-DD` — date the fact was verified or originally stated.
   - `#conv:<harness>:<id>` — include only when the insight comes from a conversation transcript or session, using the source conversation/session ID (6–64 `[A-Za-z0-9_-]` characters). Use canonical lowercase harness prefixes (`#conv:agy:<id>` for Antigravity — never `#conv:antigravity:<id>`; `#conv:hermes:<id>` for Hermes — or `#conv:hermes:current` strictly for the active Hermes session, never leaving literal `:current` on disk).
   - `#workspace:<name>` — repository or workspace identifier where the knowledge applies.

#### Reference Note Skeleton

```markdown
---
description: Multi-arch container build cache layout, Buildx builder flags, and registry auth env vars for ledger-worker CI and local builds.
---

# Docker Buildx Cache & Multi-Arch Builds

- Local builds use a dedicated `docker-container` builder (`multiarch-cache`) so `type=gha` and `type=registry` cache exporters work consistently across `linux/amd64` and `linux/arm64`. #time:2026-04-12 #workspace:ledger-worker
- Registry push credentials come exclusively from `${OCI_REGISTRY_TOKEN}` (or `/run/secrets/oci_registry_token` in CI runners); authenticate via `docker login --password-stdin` rather than inline flags. #time:2026-04-12 #workspace:ledger-worker
- Always pin `--provenance=false` when building scratch images for the embedded release target to avoid OCI index mismatch on older runtimes. #direct #time:2026-04-10 #conv:agy:a91c4e20-7f12-4b3e-9a01-123456789abc #workspace:ledger-worker

## Related

- Deployment pipeline and release tags: [ledger-worker.md](../projects/ledger-worker.md)
```

### Step 5 — Index Synchronization, Hygiene Audit, & Report

1. **Refresh and verify the index**:
   - **Antigravity**: Run `nrem sync` to synchronize `index.sqlite` with all seeded Markdown files, then run `nrem doctor` to verify frontmatter validity, line limits, Zero-Secrets cleanliness, and `#conv:` tag hygiene. Resolve any reported issue before finishing.
   - **Hermes**: Each `memory_write` / `memory_patch` call already updates `index.sqlite`. Run one or two representative `memory_search` queries (and `nrem doctor` if the CLI is available) to confirm seeded notes are discoverable and clean.
2. **Present a concise bootstrap summary** containing:
   - **Sources surveyed**: workspaces, documentation paths, and any bounded session window inspected (plus notable exclusions).
   - **Seeded corpus changes**: list of created and updated relative paths under `topics/` and `projects/` with one-line scopes.
   - **Verification status**: result of `nrem sync` + `nrem doctor` (or Hermes `memory_search` checks).
   - **Unseeded gaps**: any ambiguous or unverified topics intentionally omitted rather than guessed.
