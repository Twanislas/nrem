# nrem Corpus Consolidation Prompt

Execute an offline maintenance pass ("dream") over the active `nrem` Markdown memory corpus (`<memory_dir>`). This runbook works identically whether invoked automatically by `nrem dream` or triggered manually by a user. Treat `NREM.md` as the standing rule contract for memory layout, authoring standards, recall verification, provenance, and safety; when an automated runner supplies resolved paths in its launch prompt, honor those exact paths.

---

## Contract & Operating Boundaries

### Governing Spec & Three-Tier Storage Model

`nrem` separates configuration, disposable search state, and durable Markdown knowledge across three XDG-aligned tiers:

1. **Configuration**: `$NREM_CONFIG` -> `$XDG_CONFIG_HOME/nrem/config.json` -> `~/.config/nrem/config.json` (plus optional Hermes profile overrides in `<hermes_home>/config.yaml` or `<hermes_home>/nrem.json`).
2. **Local Index & Runtime State**: `$NREM_STATE_DIR` -> `config.json` `state_dir` -> `$XDG_STATE_HOME/nrem` -> `~/.local/state/nrem` (holds disposable `index.sqlite` FTS5/TF-IDF tables and `hooks.log`). Never edit `index.sqlite` directly; use `nrem sync`.
3. **Markdown Corpus (`<memory_dir>`)**: `$NREM_MEMORY_DIR` -> `config.json` `memory_dir` -> `$XDG_DATA_HOME/nrem/memory` -> `~/.local/share/nrem/memory`.

Only `<memory_dir>/topics/` and `<memory_dir>/projects/` are writable:
- `topics/<slug>.md`: reusable technical domains, architecture patterns, debugging playbooks, tooling behavior, and explicit user preferences.
- `projects/<slug>.md`: repository-specific notes, active services, migrations, and scoped project decisions.

### Off-Limits Locations

Never read, search, inspect, or modify any of the following paths during a consolidation pass:
- Installed plugin directories: `~/.gemini/config/plugins/nrem/` and `~/.hermes/plugins/nrem/`
- Installed Python package trees: any `site-packages/nrem` directory
- Any `nrem` source repository checkout on disk
- Global user rules and persona files: `~/.gemini/config/rules/`, `~/.hermes/SOUL.md`, `~/.hermes/memories/USER.md`, and `~/.hermes/memories/MEMORY.md`

### Prohibited Mutations

- **Strict write containment**: Mutate Markdown notes strictly inside `<memory_dir>/topics/` and `<memory_dir>/projects/`.
- **No raw shell file edits**: Never use `rm`, `mv`, `cp`, `tee`, `sed -i`, shell output redirections (`>`/`>>`), or inline scripts (`python -c`, `perl`) to alter files under `<memory_dir>`. Antigravity `PreToolUse` hooks and Hermes provider policies reject raw shell mutations.
- **No validation bypass**: Never invoke `nrem write --no-validate`.
- **No auxiliary or hidden files**: Never create `_index.md` tables of contents, cursor/bookmark files, scratch logs, dotfiles, or symlinks inside `<memory_dir>`.
- **Leave lock and VCS files alone**: Never edit or remove `<memory_dir>/.dream.lock`, `.gitignore`, or `.git/`. Do not run `git commit` inside `<memory_dir>`—when Git snapshotting is enabled, `nrem dream` runs a final Zero-Secrets check and commits `dream: YYYY-MM-DD` automatically after this session finishes.

---

## Harness Tool Matrix

Select the tool surface available in the active runtime:

| Operation | Antigravity (`nrem` CLI or native file tools) | Hermes (`memory_*` provider tools when active) |
| --- | --- | --- |
| Resolve config & thresholds | `nrem config --json` | `nrem config --json` (if terminal available) or launch prompt paths |
| List corpus / recent churn | `nrem list --json`, `nrem list --modified-within-hours <N> --json` | `memory_search` / `nrem list --json` |
| Search & overlap check | `nrem search <query> --json`, `nrem similar <path_or_topic> --json` | `memory_search`, `memory_similar` |
| Read full note + SHA-256 | `nrem read <rel_path> --json` or `read_file` | `memory_read` |
| Create or rewrite note | `nrem write <rel_path> [--content <md> \| stdin] [--expected-sha256 <sha>]` or `write_file` | `memory_write` (pass `expected_sha256` on updates) |
| Targeted edit | `edit_file` or `nrem write` | `memory_patch` (`old_text`+`new_text` or `append`, with `expected_sha256`) |
| Remove obsolete note | `nrem delete <rel_path> [--expected-sha256 <sha>]` | `memory_delete` (with `expected_sha256`) |
| Re-sync index & audit | `nrem sync --json`, `nrem doctor --json` | Automatic index sync on writes/deletes; run `nrem doctor --json` if CLI is available |

*Note on automated Hermes runs*: When `nrem dream --runner hermes` exports `NREM_DREAM_ACTIVE=1`, Hermes disables ambient `nrem` provider registration to prevent self-injection; in that mode, execute all corpus operations through the `nrem` CLI subcommands listed in the Antigravity column. During manual runs under Hermes with `memory_*` provider tools active, stick exclusively to those tools rather than invoking shell commands.

---

## Execution Workflow

Work through these five stages in order. Pass `expected_sha256` (from `nrem read --json` or `memory_read`) whenever rewriting, patching, or deleting an existing note so concurrent sessions are never silently overwritten; on a `ConflictError`, re-read the file, reconcile changes, and retry.

### Stage 1: Resolve Runtime Paths & Baseline Inventory

1. Run `nrem config --json` (when CLI is available) to confirm `memory_dir`, `state_dir`, `config_path`, and `max_lines` (default `150`). If `<memory_dir>` is unreachable or reported as an unmounted bare mountpoint while cached index rows exist, abort immediately without writing and report the storage outage.
2. Run `nrem doctor --json` to collect baseline health signals: `secret_matches`, `missing_description`, `stray_files`, `over_max_lines`, `unresolved_conv_tags`, and `conv_tag_drift`.
3. Enumerate the corpus with `nrem list --json` and inspect recent activity with `nrem list --modified-within-hours 48 --json` (widen the window, e.g., `168`, if the corpus has light churn or has not been consolidated recently).
4. If recent conversation transcripts were explicitly provided in the prompt or are directly accessible without violating off-limits paths, scan them in memory for durable fixes, architectural choices, or explicit user preferences that were never persisted. Never create state, cursor, or watermark files to track which transcripts were reviewed.

### Stage 2: Security Scrub & Structural Hygiene

Address security and schema defects before merging notes so faulty content never propagates across files:

1. **Zero-Secrets Remediation (Highest Priority)**:
   - Inspect every file listed in `secret_matches` and watch for credentials, API keys, passwords, bearer/session/refresh tokens, private key headers, credential-bearing DSNs, or egress-scrubbed mask artifacts (`[redacted]`, `***`, `prefix...suffix`).
   - Scrub leaked material immediately: replace raw secrets with the environment variable name, secret manager key, or secret file path (e.g., `${API_TOKEN}`, `${DATABASE_URL}`, `/etc/service/credentials.env`, or `<token-placeholder>` in syntax examples). If a file contains multiple secrets, rewrite the clean note atomically in one pass so post-edit validation succeeds.
   - Never print or quote discovered secret values in your consolidation report.
2. **YAML Frontmatter Compliance**:
   - Every note must start on line 1 with `---`, define a non-empty **single-line** `description:` summarizing scope and retrieval cues, close with `---`, and contain a non-empty Markdown body.
   - Flatten any multi-line YAML scalars (`|`, `>`, `|-`, `>-`, `|+`, `>+`) or indented continuations into one concise, keyword-rich sentence.
3. **Line-Cap Enforcement (`< 150` lines)**:
   - Keep every file under `150` lines (respecting `max_lines` while leaving headroom for future incremental updates).
   - Split oversized or multi-topic files along coherent boundaries into focused sibling slugs (e.g., splitting a broad `topics/networking.md` into `topics/tls-certificates.md` and `topics/dns-routing.md`). Give each resulting note its own single-line `description:` and add relative Markdown cross-links between related files.
4. **Stray Files & Broken Relative Links**:
   - Check `stray_files` reported outside `topics/` and `projects/`. You may read a stray `.md` file inside `<memory_dir>` and fold its durable content into a valid slug under `topics/` or `projects/`, then list the stray path in your final report for manual cleanup (do not attempt raw `rm` outside writable subdirectories).
   - Verify relative Markdown links (`[label](sibling.md)`, `[label](../projects/slug.md)`) across touched notes; repair moved targets or strip links to nonexistent files.

### Stage 3: Provenance Verification

Audit provenance tags on recently changed notes and every item flagged by `nrem doctor` (`unresolved_conv_tags`, `conv_tag_drift`):

- **`#direct`**: Strictly reserved for explicit user statements, preferences, constraints, or corrections. Never invent `#direct` or promote agent observations, terminal output, or code inspection findings to `#direct`. Strip `#direct` wherever it was misapplied to agent-inferred bullets; keep it intact on genuine user directives.
- **`#time:YYYY-MM-DD`**: Ensure time-sensitive facts and decisions carry valid ISO dates; refresh the date when a claim is re-verified or replaced.
- **`#conv:<harness>:<id>`**: Normalize malformed conversation tags—replace non-canonical `#conv:antigravity:<id>` with `#conv:agy:<id>`, lowercase uppercase harness names, ensure IDs are 6–64 `[A-Za-z0-9_-]` characters with no trailing punctuation inside the tag, and resolve or remove any leftover `#conv:current` or `#conv:<harness>:current` placeholders.
- **`#workspace:<name>`**: Retain or standardize workspace scope tags when a fact is specific to a single repository or environment (for example, `#direct #time:2026-04-12 #conv:agy:8f3a1c92 #workspace:telemetry-pipeline`).

### Stage 4: Merge Overlaps & Supersede Stale Facts

1. Run `nrem similar <rel_path> --json` (or `memory_similar`) on recently modified notes and any suspected duplicate clusters.
2. When two or more notes cover the same subject, merge their distinct durable facts into one canonical slug (`topics/<slug>.md` or `projects/<slug>.md`) with a crisp, unified `description:`.
3. Update any inbound relative Markdown links across the corpus that pointed to the retired path, then delete the redundant note via `nrem delete <rel_path> --expected-sha256 <sha>` or `memory_delete`.
4. **Supersede in place**: When verified newer facts contradict older statements, overwrite the stale bullet directly and update its `#time:YYYY-MM-DD` (and `#conv:` tag) instead of appending conflicting claims below obsolete ones.
5. Distill transient noise (one-off debug traces, resolved temporary workarounds, completed scratch checklists) so retained bullets represent durable, actionable knowledge.

### Stage 5: Re-Sync Index & Run Health Verification

1. Run `nrem sync --json` to reconcile `index.sqlite` with disk so every addition, edit, and deletion is indexed with zero stale entries.
2. Run `nrem doctor --json` and verify a clean corpus state:
   - `secret_matches`: empty
   - `missing_description`: empty
   - `over_max_lines`: empty
   - `unresolved_conv_tags` and `conv_tag_drift`: empty
   - `healthy`: `true` (or note any pre-existing non-corpus system warnings separately)
3. Re-check relative Markdown links across all files modified during this run so zero broken links remain.

---

## Consolidation Discipline

- **Autonomous execution**: Run straight through from discovery to final summary without soliciting operator approval or invoking interactive planning/prompt tools (`enter_plan_mode`, `exit_plan_mode`, `ask_question`). Scheduled `nrem dream` jobs execute unattended; even when no corpus files need edits, output the final report directly instead of pausing for sign-off.
- **Net knowledge gain only**: Every file mutation must improve factual accuracy, resolve duplication, enforce hygiene/security, or materially improve conciseness. Never rewrite intact, healthy notes purely for stylistic rephrasing.
- **No-op runs are healthy**: If the corpus already passes all hygiene, provenance, deduplication, and security checks, make zero file edits and report a clean pass.
- **Preserve durable specifics**: When condensing or merging, keep exact error messages, config keys, CLI flags, file paths, and root causes; trim filler prose rather than technical precision.

---

## Final Report Format

Finish with a concise, factual summary (no narration of routine tool calls, and never echo redacted secrets):

```markdown
## Consolidation Summary (<YYYY-MM-DD>)
- **Corpus**: <total notes> notes inspected (<N> recently modified)
- **Consolidated**: <merged / split / deleted slugs, or "None">
- **Hygiene & Provenance**: <frontmatter, line-cap, link, or tag fixes, or "None">
- **Secrets Scrubbed**: <count and affected slugs only, or "None">
- **Verification**: `nrem sync` (<total> indexed, <updated> updated, <removed> removed); `nrem doctor` (<HEALTHY / remaining issues>)
- **Manual Follow-up**: <stray root files or external issues, or "None">
```
