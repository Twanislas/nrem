# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` | Yes |

## Reporting a Vulnerability

Report suspected security vulnerabilities **exclusively** through GitHub Private Vulnerability Reporting (Security Advisories):

- **Report privately:** <https://github.com/Twanislas/nrem/security/advisories/new>

Please do **not** open public GitHub issues, pull requests, or discussions for unpatched security vulnerabilities. Include reproduction steps, affected component (`src/nrem/`, `plugins/antigravity/`, or `plugins/hermes/`), Python version, and any relevant minimal proof-of-concept input using synthetic placeholder values (never real credentials or private memory files).

---

## Security Architecture & Threat Model

`nrem` is designed for local and shared engineering memory corpora where agents routinely inspect credentials, production configs, and sensitive transcripts. Its controls follow a layered, fail-closed design.

### 1. Deterministic 38-Rule Zero-Secrets Scanner

`src/nrem/secrets.py` implements a 38-rule deterministic scanner pairing possessive regular expressions with scoped Shannon entropy checks (`< 1 ms` per note and `< 20 ms` linear time on 100 KB inputs — immune to catastrophic $O(N^2)$ backtracking / ReDoS). Rules are compiled lazily on demand so read-only indexing and search hooks pay zero regex compilation overhead.

The scanner is enforced at every write and publication boundary:

- **Core storage writes (`store.py`):** `atomic_write_memory()` runs the Zero-Secrets scanner unconditionally before normalizing and again before writing, even when `--no-validate` is passed.
- **Hermes patches & writes (`plugins/hermes/`):** `memory_write` and `memory_patch` run both the 38-rule scanner and an egress-redaction corruption guard (`RedactedContentError`) so redacted placeholders never silently corrupt notes.
- **Antigravity tool guards (`plugins/antigravity/`):** `PreToolUse` scans file writes, edits, shell commands, and `run_workflow` scripts/arguments targeting protected paths.
- **Nightly Git snapshots (`nrem dream`):** Before committing `dream: YYYY-MM-DD`, `nrem dream` scans both working-tree corpus files and every staged Git index blob; on any match it unstages all changes and aborts without creating a commit.
- **Read-only audits (`nrem doctor`):** Audits the entire corpus against the 38-rule scanner and runs an isolated temporary-directory smoke probe verifying that the installed Antigravity `PreToolUse` hook denies secret writes.
- **Deletion integrity (`delete_memory`):** Deletes enforce strict path containment under `topics/` or `projects/`, `O_NOFOLLOW`/`S_ISREG` regular-file verification, unmounted bare-mountpoint refusal (`ENOTCONN`), and optional SHA-256 optimistic concurrency (`expected_sha256`).

### 2. Path Containment & TOCTOU Hardening

- **Canonical containment:** All reads, writes, patches, and deletes reject null bytes, path traversal escaping `memory_dir`, hidden dotfile segments, and symlinks anywhere along the path under `memory_dir`. Writes and deletes are further restricted to `topics/*.md` and `projects/*.md`.
- **`O_NOFOLLOW` + `S_ISREG` checks:** Regular-file reads (`store.py`), `run_workflow` `ScriptPath` reads (capped at `1 MiB`), and `SessionStart` SQLite / `.dream.lock` probes use `lstat`, `os.open(..., O_NOFOLLOW | O_NONBLOCK)`, and `fstat` `S_ISREG` verification to prevent symlink traversal and FIFO/device blocking hangs.
- **Atomic writes & permissions:** Config (`0600`) and local SQLite state (`0700` dir, `0600` DB) stay strictly on local POSIX storage. Notes are written via sibling temp files + `fsync` + atomic `os.replace`, and unmounted bare FUSE mountpoints fail closed with `ENOTCONN` rather than poisoning an empty directory or wiping cached SQLite rows.

### 3. Loopback-Only Antigravity Hub RPCs

`nrem dream` communicates with the local Antigravity Hub (`product.v1.ConversationService/{CreateConversation,GetConversation,UpdateConversation}`) strictly over `http://localhost:<port>`:

- Uses a dedicated `urllib.request` opener configured with `ProxyHandler({})` (ignoring `HTTP_PROXY`/`HTTPS_PROXY` environment variables) and a custom `_NoRedirectHandler` (refusing HTTP redirects).
- Strictly validates ASCII numeric ports (`1..65535`), alphanumeric RPC method names, and path-safe conversation IDs, and bounds response body reads.
- Never logs, returns, or propagates `x-antigravity-csrf-token` in error codes, JSON output, or raised exceptions.

### 4. Antigravity `PreToolUse` AST, Shell, & `run_workflow` Guards

`plugins/antigravity/bin/nrem-hook` intercepts file-mutation tools, `run_command`, and `run_workflow`:

- Blocks out-of-bounds paths, missing single-line YAML `description` frontmatter, notes exceeding `max_lines`, Zero-Secrets violations, raw shell mutations targeting `memory_dir`, and agent tampering with installed plugin files or global user rules (failing closed on child/subagent conversations where `rootConversationId != conversationId`).
- Inspects `run_workflow` inline `Script`, `Cwd`-resolved `ScriptPath`, and `Args` via Python AST analysis (with `PyCF_ALLOW_TOP_LEVEL_AWAIT`), denying direct `memory_dir` file mutations, `nrem write --no-validate`, unsafe `subprocess`/`os.exec*`/`os.spawn*`/`shutil`/`open`/`call_tool` bypasses, dynamic/aliased mutation hazards, and unparseable scripts referencing protected surfaces.

### 5. Why `PreToolUse` Uses Hard `"deny"` Instead of Silent `overwrite` / `overwriteResult`

`nrem` deliberately returns a hard `"deny"` decision with an explicit diagnostic rather than silently mutating tool inputs or outputs via `overwrite` or `overwriteResult`:

- **No silent corpus corruption:** Auto-redacting or rewriting note bodies in flight can mangle valid Markdown structure, config snippets, or YAML frontmatter while leaving the agent believing its original text was saved.
- **Auditable policy enforcement:** Hard denials surface immediately in the turn and in `hooks.log` so violations are visible rather than masked.
- **Correct remediation:** Denying the call forces the agent to retry cleanly using environment variable names, secret file paths, or validated `nrem write` / `nrem delete` calls.

### 6. Explicit Scope Boundaries

- **Defense-in-depth, not an OS sandbox:** Harness hooks (`PreToolUse`, `SessionStart`, `Stop`) mediate agent tool calls; they cannot stop an arbitrary local process or shell outside the harness from writing directly to `memory_dir`. For out-of-band edits, `nrem write`, `nrem doctor`, and `nrem dream`'s pre-commit Git scanner provide secondary detection.
- **Deterministic scanner limits:** Pattern and scoped-entropy detection is tuned to avoid false positives on benign DevOps identifiers (such as lowercase kebab-case Kubernetes resource names) and cannot guarantee detection of arbitrary unstructured secrets (for example, short plain-English passwords without assignment or structural markers). Never treat an AI memory corpus as a secrets manager.
- **Confidentiality at rest and in transit:** Notes are stored as plain UTF-8 Markdown files. Protect them with full-disk encryption, appropriate filesystem permissions, and encrypted network mounts (such as SSHFS or WireGuard-backed NFS) when sharing `memory_dir` across hosts.
