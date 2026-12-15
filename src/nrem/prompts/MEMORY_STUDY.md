# Technical Study Runbook (`nrem`)

Run an on-demand technical investigation of a designated repository, codebase, architecture, or engineering domain and distill verified, durable knowledge into the `nrem` Markdown corpus. All memory operations during this session remain bound by the standing contract in `NREM.md`.

## 1. Hard Boundaries

### Writable Perimeter

Write or modify files **only** inside:

- `<memory_dir>/topics/<slug>.md` — reusable domain concepts, technology internals, cross-project conventions, operational runbooks, and explicit user mandates.
- `<memory_dir>/projects/<slug>.md` — repository-specific architectures, service topologies, build/deploy mechanics, and verified codebase decisions.

### Untouchable Surfaces

Never edit, delete, or generate files in any of the following locations during a study:

- **Studied target:** treat the target repository, its source code, manifests, tests, and local docs as strictly read-only.
- **Installed plugin directories:** `~/.gemini/config/plugins/nrem/` and `~/.hermes/plugins/nrem/`.
- **Global user rules and persona files:** `~/.gemini/config/rules/`, `~/.hermes/SOUL.md`, and `~/.hermes/memories/USER.md`. On Hermes, do not route study knowledge into the built-in `memory` tool (`MEMORY.md`).
- **Disallowed storage paths and write bypasses:** never place files at `<memory_dir>` root, inside dotfile/hidden directories, as symlinks, with non-`.md` extensions, or as manual `_index.md` catalog pages. Never mutate `<memory_dir>` via raw shell writers (`>`, `>>`, `tee`, `sed -i`, `mv`, `cp`, `rm`, inline `python -c`), and never invoke `nrem write --no-validate`.

## 2. Storage Layout & Harness Interfaces

`nrem` separates configuration, local index state, and portable Markdown notes across three XDG tiers (precedence: CLI flags `--config` / `--memory-dir` / `--state-dir` > env vars `NREM_CONFIG` / `NREM_MEMORY_DIR` / `NREM_STATE_DIR` > `config.json` > XDG defaults):

- **Config file:** `~/.config/nrem/config.json` (`$XDG_CONFIG_HOME/nrem/config.json`)
- **Local state & disposable index:** `~/.local/state/nrem/` (`$XDG_STATE_HOME/nrem/`, holding `index.sqlite` and `hooks.log`)
- **Portable memory corpus (`<memory_dir>`):** `~/.local/share/nrem/memory/` (`$XDG_DATA_HOME/nrem/memory/`)

Use the interface that matches your active agent harness:

| Operation | Antigravity (`nrem` CLI & file tools) | Hermes (`memory_*` provider tools) |
| :--- | :--- | :--- |
| Resolve paths & limits | `nrem config --json` | Managed by `NremMemoryProvider` (active `session_id` returned in tool responses) |
| Survey corpus | `nrem list [--json]` | `memory_search` / `memory_similar` |
| Hybrid search | `nrem search "<query>" [--limit N] [--json]` | `memory_search(query, limit=8)` |
| Overlap check | `nrem similar "<path_or_topic>" [--limit N] [--json]` | `memory_similar(path_or_topic, limit=5)` |
| Read note + SHA-256 | `nrem read <target> [--json]` | `memory_read(target)` |
| Create or replace note | `nrem write <target> [--expected-sha256 <sha>]` (stdin or `--content`), or `write_file` | `memory_write(target, content, expected_sha256=...)` |
| Incremental edit | `edit_file` (or `nrem write --expected-sha256 <sha>`) | `memory_patch(target, old_text=..., new_text=..., expected_sha256=...)` or `memory_patch(target, append=..., expected_sha256=...)` |
| Remove obsolete note | `nrem delete <target> [--expected-sha256 <sha>]` | `memory_delete(target, expected_sha256=...)` |
| Refresh SQLite index | `nrem sync [--json]` | Automatic on every `memory_write`, `memory_patch`, and `memory_delete` |

> **Hermes context restriction:** Mutating `memory_*` tools are enabled only in `primary` sessions. Non-primary contexts (`subagent`, `cron`, `flush`) expose read-only search/read tools and reject writes with `ReadOnlyContextError`.

## 3. Study Workflow

### Stage A — Frame Scope & Audit Existing Coverage

1. **Pin the target:** clarify what is being studied (repository root, service boundary, library internals, or architectural domain) and which questions matter most.
2. **Resolve runtime configuration:** on Antigravity, run `nrem config --json` to confirm the live `memory_dir` path and `max_lines` cap (default `150`).
3. **Check prior coverage before investigating deeply:** run `nrem search` / `memory_search` and `nrem similar` / `memory_similar` using the repository name, primary technologies, and subsystem keywords. On Antigravity, `nrem list` helps spot naming conventions across `topics/` and `projects/`.
4. **Load existing candidates:** call `nrem read --json` / `memory_read` on every overlapping note. Capture each file's `sha256` digest so subsequent updates pass `--expected-sha256` / `expected_sha256` for optimistic concurrency control, refining existing coverage instead of duplicating it.

### Stage B — Investigate Primary Sources

Inspect authoritative artifacts directly rather than guessing from filenames or prose summaries:

- **Entrypoints and architecture:** service bootstraps, request/event pipelines, module boundaries, state machines, and public interfaces.
- **Data contracts and storage:** schemas, migrations, serialization formats, cache keys, lock semantics, and persistence layouts.
- **Configuration and runtime surface:** config parsers, environment variable names, non-obvious defaults, ports, timeouts, and deployment manifests.
- **Verification and edge cases:** unit/integration tests (especially regression assertions), error handling paths, and operational runbooks.

Apply a strict signal filter while taking notes:

- **Record:** verified architectural topology, non-obvious invariants, failure modes, configuration precedence, build/test commands, and confirmed gotchas — citing exact file paths or symbols where helpful.
- **Omit:** unverified speculation, verbatim source-code dumps, redundant directory listings, and ephemeral WIP or branch status. If a behavior could not be verified from primary sources, either leave it out or label it explicitly as unverified.

### Stage C — Author & Structure Notes

Every created or updated file must satisfy all `nrem` validation and craft standards:

1. **Single-line YAML `description:` frontmatter:** start on line 1 with `---`, include a non-empty single-line `description:` value, and close with `---`. Never use YAML block scalars (`|`, `>`), indented continuations, or control characters. Pack concrete keywords, protocols, and scope boundaries into the description: the FTS5 ranker weights `description` highest (`8.0` vs. `5.0` title, `4.0` path tokens, `1.0` body), and ambient recall surfaces only that summary line.
2. **Under-150-line budget & modular splits:** keep every note under `150` lines (enforced by `max_lines`, default `150`; target `<= 130` lines so later edits have headroom). When a deep study spans multiple substantial concerns, split into focused sibling notes and connect them with relative Markdown links (such as `./subtopic.md` or `../projects/service.md`).
3. **Zero-Secrets discipline:** never record literal passwords, API keys, bearer/session tokens, private key blocks, Age keys, JWTs, credentials inside connection URLs, or redaction artifacts (`[redacted]`, `***`, `prefix...suffix`). Document only environment variable names (`${ENV_VAR}`), secret-manager paths, Kubernetes Secret names, or key file paths. Wrap illustrative config/CLI placeholders in `<angle_brackets>` or `${ENV_VAR}`.
4. **Provenance tags:** anchor verified entries with inline provenance:
   - `#time:YYYY-MM-DD` — date verified against primary sources.
   - `#conv:<harness>:<id>` — active session identifier (`#conv:agy:<id>` on Antigravity — never `#conv:antigravity:<id>`, which `nrem doctor` flags as tag drift — or `#conv:hermes:<id>` on Hermes, where `<id>` is 6–64 `[A-Za-z0-9_-]` chars and `#conv:hermes:current` expands automatically during `memory_write` / `memory_patch`).
   - `#workspace:<name>` — studied repository or workspace name.
   - `#direct` — reserved **exclusively** for explicit preferences, rules, or decisions stated directly by the user. Never attach `#direct` to facts inferred from source code, configs, or documentation.
5. **Deduplicated, safe writes:** run `nrem similar` / `memory_similar` before creating any brand-new slug. Prefer incremental `edit_file` / `memory_patch` when refining an existing note; use `nrem write` / `write_file` / `memory_write` for new files or full restructures (pass `expected_sha256=""` in Hermes `memory_write` to assert fresh creation).

### Stage D — Synchronize Index & Return Handoff

1. **Refresh the search index:** on Antigravity, run `nrem sync` once all writes and splits finish so `index.sqlite` indexes every updated file and prunes removed paths. (Hermes mutating tools run index synchronization automatically.)
2. **Spot-check retrieval:** run 1–2 realistic queries via `nrem search` / `memory_search` to confirm the new or refined descriptions surface cleanly for expected keywords.
3. **Deliver a concise summary:** report only:
   - Created, updated, split, or deleted notes (relative paths and line counts).
   - Core verified architectural findings and any sub-areas intentionally left out of scope.
   - Index sync counts (`total`, `updated`, `removed`).

## 4. Reference Note Specimen

Use this structure and density as a quality benchmark for a completed study note (fictional generic example):

```markdown
---
description: OpenTelemetry Collector ingestion pipeline topology, processor ordering invariants, OTLP port defaults, auth env vars, and backpressure gotchas for telemetry-gateway.
---

# OpenTelemetry Collector Ingestion Pipeline

Companion sampling rules live in [otel-collector-sampling.md](./otel-collector-sampling.md); deployment manifests live in [telemetry-gateway.md](../projects/telemetry-gateway.md).

## Topology & Endpoints

- **Receivers (`deploy/collector.yaml`):** exposes OTLP gRPC on `:4317` and OTLP HTTP on `:4318`; health probe listens on `:13133` (`/healthz`). #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway
- **Auth & TLS coordinates:** bearer verification reads `${OTLP_INGEST_TOKEN}` via the `bearertokenauth` extension; server TLS loads `/run/secrets/otlp-tls.crt` and `/run/secrets/otlp-tls.key`. Client header example: `Authorization: "Bearer ${OTLP_INGEST_TOKEN}"`. #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway

## Load-Bearing Invariants

- **Processor ordering (`cmd/gateway/config_validate.go`):** `memory_limiter` must precede `batch` in every trace and metric pipeline; reversing them allows queued batches to bypass soft-limit rejection and OOM-kill the collector pod. #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway
- **Memory ballast replacement:** uses `GOMEMLIMIT` (`80%` of container memory limit) rather than the deprecated `memory_ballast` extension; `memory_limiter` sets `check_interval: 1s`, `limit_percentage: 75`, `spike_limit_percentage: 20`. #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway
- **Retention mandate (explicit user directive):** keep raw trace export disabled in staging unless explicitly requested for load testing. #direct #time:2026-08-14 #conv:agy:a1b2c3d4

## Operational Gotchas

- **Silent attribute drops (`processors/redact.go`):** regex redaction runs before `routing`, so renaming a tenant attribute inside `redact` breaks downstream `routing` table matches without emitting startup errors (verified in `tests/pipeline_routing_test.go`). #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway
- **Retry queue exhaustion:** `sending_queue.queue_size: 2048` is in-memory only (`storage` extension unset); exporter restarts drop buffered spans during upstream outages. #time:2026-08-14 #conv:agy:a1b2c3d4 #workspace:telemetry-gateway
```
