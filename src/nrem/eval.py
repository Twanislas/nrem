"""Public-safe retrieval & ambient-gate evaluation benchmark for nrem."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from nrem.config import DEFAULT_FOLLOWUP_MAX_WORDS, NremConfig, load_config
from nrem.index import hybrid_search, open_db, select_ambient, sync_index

SYNTHETIC_CORPUS: dict[str, str] = {
    "topics/postgres-pgbouncer.md": """---
description: PostgreSQL PgBouncer transaction pooling pitfalls with prepared statements, session GUCs, and advisory locks.
---
# PostgreSQL PgBouncer Transaction Pooling

- In `pool_mode = transaction`, server connections return to the pool after every `COMMIT` or `ROLLBACK`.
- Unnamed or protocol-level prepared statements fail with `prepared statement does not exist` unless `max_prepared_statements = 200` (PgBouncer >= 1.21) is enabled or the driver disables statement caching.
- Session-scoped `SET` commands leak across tenants or vanish between statements; always scope overrides inside a transaction via `SET LOCAL statement_timeout = '5s'`.
- `LISTEN` / `NOTIFY` and session-level `pg_advisory_lock()` cannot use a transaction-pooled port; route them to a dedicated `pool_mode = session` pool or use `pg_advisory_xact_lock()`.
""",
    "topics/wireguard-pmtu.md": """---
description: Fixing WireGuard tunnel PMTU blackholes and stalled TLS handshakes over PPPoE links using MSS clamping.
---
# WireGuard PMTU Blackholes and MSS Clamping

- Standard Ethernet (`1500` MTU) minus IPv6/UDP/WireGuard overhead (`80` bytes) yields a default `wg0` interface MTU of `1420`.
- Over PPPoE uplinks (`1492` byte carrier MTU), `1420` exceeds path capacity; set `MTU = 1412` on both peers to avoid packet drops.
- When intermediate firewalls drop ICMP `Fragmentation Needed` / `Packet Too Big`, small `ping` packets succeed while large TLS `ServerHello` certificates hang indefinitely.
- Apply bidirectional TCP MSS clamping on the WireGuard gateway with `nftables`: `tcp flags syn tcp option maxseg size set rt mtu`.
""",
    "topics/systemd-timers.md": """---
description: Configuring systemd timers with RandomizedDelaySec jitter, Persistent catch-up runs, and headless lingering.
---
# systemd Timer Scheduling and Jitter

- Set `RandomizedDelaySec=15m` alongside `OnCalendar=` in `.timer` units so fleets of hosts do not hammer upstream APIs at the exact top of the hour.
- Combine `Persistent=true` with `OnCalendar=` when missed maintenance jobs during laptop sleep or host reboot must run immediately upon next boot.
- systemd coalesces timer wakeups within `AccuracySec=1m` by default; add `AccuracySec=1s` only when sub-minute precision is genuinely required.
- User-level units (`~/.config/systemd/user/`) stop on SSH logout unless lingering is enabled via `loginctl enable-linger $USER`.
""",
    "topics/git-recovery-rerere.md": """---
description: Recovering unreachable commits via git reflog after botched rebases and automating conflict replay with rerere.
---
# Git Reflog Recovery and Rerere Conflict Replay

- Before any destructive history rewrite, note that `ORIG_HEAD` and `git reflog` retain local branch tip movements for 90 days (`gc.reflogExpire`).
- Recover an accidentally dropped commit or botched interactive rebase by locating the pre-rebase SHA in `git reflog` and running `git reset --hard <sha>` on a rescue branch.
- Enable `git config --global rerere.enabled true` and `rerere.autoupdate true` so Git records manual conflict resolutions in `.git/rr-cache/`.
- When rebasing long-lived stacked branches repeatedly, `rerere` replays recorded hunks automatically; inspect staged results with `git rerere diff` before continuing.
""",
    "topics/oauth2-pkce-refresh.md": """---
description: Preventing OAuth2 PKCE refresh rotation race conditions and invalid_grant logout storms across browser tabs.
---
# OAuth2 PKCE and Refresh Rotation Concurrency

- Public SPAs and CLI tools must pair Authorization Code flow with PKCE (`code_challenge_method=S256`) rather than embedding client credentials.
- Strict single-use refresh rotation invalidates the predecessor grant immediately; if two browser tabs expire simultaneously and both call `/oauth/token`, the loser triggers `invalid_grant` and reuse detection revokes the entire session family.
- Coordinate client-side refreshes through a `BroadcastChannel` + Web Locks API single-flight mutex so only one tab exchanges the refresh grant and broadcasts new credentials.
- On the authorization server, allow a short idempotent grace window (e.g. 10 seconds) for rotated grants retried over flaky mobile networks.
""",
    "topics/redis-eviction-policy.md": """---
description: Choosing Redis maxmemory eviction policies and avoiding OOM command errors when keys lack TTLs under volatile-lru.
---
# Redis Memory Eviction Policies and Lazy Freeing

- Under `maxmemory-policy volatile-lru`, Redis only evicts keys that carry an explicit `EXPIRE` TTL; once untimed keys fill `maxmemory`, every mutating `SET` or `HSET` fails with `OOM command not allowed when used memory > 'maxmemory'`.
- Pure cache clusters should run `allkeys-lru` or `allkeys-lfu` so any cold key can be reclaimed regardless of TTL discipline.
- Keep durable queues and rate-limit state in a separate `noeviction` instance rather than mixing ephemeral caches and state in one keyspace.
- Enable `lazyfree-lazy-eviction yes` and `lazyfree-lazy-expire yes` so reclaiming large hashes or sorted sets happens on background bio threads without stalling the main event loop.
""",
    "topics/sqlite-wal-network-fs.md": """---
description: Why SQLite WAL mode corrupts databases over NFS or SMB network mounts due to incoherent shared-memory mmap locks.
---
# SQLite WAL Hazards on Network Filesystems

- `PRAGMA journal_mode=WAL` coordinates concurrent readers and writers through an `mmap`-backed `-shm` shared-memory index alongside the `-wal` write-ahead log.
- Network filesystems (NFS, SMB/CIFS, and non-local FUSE mounts) do not provide coherent cross-host `mmap` visibility or reliable POSIX `fcntl` byte-range locking, leading to `SQLITE_CORRUPT` (`database disk image is malformed`) or `SQLITE_PROTOCOL` errors.
- Always place disposable SQLite index files on local POSIX storage (`$XDG_STATE_HOME`, e.g. `~/.local/state/`) while keeping synced plain-text documents in the shared folder.
- If a single-writer SQLite file must reside on a network share, avoid WAL and fall back to `PRAGMA journal_mode=DELETE` or `TRUNCATE` with strict host-level mutual exclusion.
""",
    "topics/tls-ocsp-stapling.md": """---
description: Hardening Nginx and Envoy TLS OCSP stapling against cold-cache misses, missing DNS resolvers, and responder outages.
---
# TLS OCSP Stapling Operational Caveats

- Enabling `ssl_stapling on` and `ssl_stapling_verify on` in Nginx requires an explicit `resolver` directive plus `ssl_trusted_certificate` holding the full issuer chain, otherwise stapling silently fails.
- Nginx fetches OCSP responses lazily on the first client `ClientHello`, meaning the very first handshake per worker after reload receives no staple unless primed via `ssl_stapling_file` or a warmup probe.
- Avoid X.509 `must-staple` (`id-pe-tlsfeature = status_request`) unless automated external pre-fetching writes verified DER staples to disk before CA responder outages can brick renewals.
- Verify live staple delivery with `openssl s_client -connect example.com:443 -status -servername example.com`.
""",
    "topics/linux-inotify-limits.md": """---
description: Diagnosing spurious ENOSPC No space left on device errors caused by exhausted Linux fs.inotify.max_user_watches.
---
# Linux inotify Watch Exhaustion (ENOSPC)

- When `inotify_add_watch()` hits `fs.inotify.max_user_watches` or `inotify_init1()` hits `fs.inotify.max_user_instances`, the kernel returns `ENOSPC` (`No space left on device`) even when `df -h` and `df -i` show ample disk space and free inodes.
- Count active inotify watches per process by scanning `/proc/*/fdinfo/*` for `inotify` lines to pinpoint runaway IDE indexers, `kubectl` logs, or hot-reload watchers scanning `node_modules`.
- Persist raised kernel limits in `/etc/sysctl.d/90-inotify.conf` (`fs.inotify.max_user_watches = 524288`, `fs.inotify.max_user_instances = 1024`) and apply with `sysctl --system`.
- Each allocated watch pins roughly 1 KiB of unswappable kernel slab memory on 64-bit Linux.
""",
    "topics/kafka-consumer-rebalance.md": """---
description: Stopping Kafka consumer group rebalance storms with CooperativeStickyAssignor, static membership, and poll tuning.
---
# Kafka Consumer Rebalance Storm Mitigation

- Classic eager assignment revokes all partitions across the consumer group whenever a member misses heartbeats (`session.timeout.ms`) or exceeds `max.poll.interval.ms` during slow downstream batch I/O.
- Switch consumers to `partition.assignment.strategy=org.apache.kafka.clients.consumer.CooperativeStickyAssignor` so rolling restarts migrate only affected partitions incrementally without stop-the-world pauses.
- Lower `max.poll.records` (e.g. `100` instead of `500`) or bound per-record RPC timeouts so a single `poll()` loop always finishes well below `max.poll.interval.ms`.
- Assign stable `group.instance.id` values on stateful Kubernetes StatefulSet pods to enable static membership across brief container restarts.
""",
    "topics/ebpf-ringbuf-drop-debugging.md": """---
description: Sizing Linux eBPF BPF_MAP_TYPE_RINGBUF maps and tracking dropped telemetry events under kernel burst load.
---
# eBPF Ring Buffer Sizing and Drop Diagnostics

- Prefer `BPF_MAP_TYPE_RINGBUF` over legacy `BPF_MAP_TYPE_PERF_EVENT_ARRAY`: a single shared ring buffer preserves strict cross-CPU event ordering and avoids per-CPU memory waste.
- `max_entries` on a ringbuf map specifies total byte capacity and must be a power-of-two multiple of the host page size (`4096`), such as `16 * 1024 * 1024` (16 MiB).
- When `bpf_ringbuf_reserve()` returns `NULL` under burst load, increment a dedicated `BPF_MAP_TYPE_PERCPU_ARRAY` drop counter so user space can alert on ring saturation.
- Least-privilege telemetry daemons on Linux >= 5.8 require `CAP_BPF` and `CAP_PERFMON` rather than full `CAP_SYS_ADMIN`.
""",
    "projects/billing-ledger-service.md": """---
description: Architecture of the double-entry billing ledger service using integer minor units, idempotency keys, and transactional outbox.
---
# Billing Ledger Service Architecture

- Every mutation on `POST /v1/entries` requires a caller-supplied `Idempotency-Key` persisted in a unique `(tenant_id, idempotency_key)` constraint alongside the canonical request hash.
- Monetary amounts are stored strictly as signed 64-bit integer minor units (cents/micros) paired with ISO-4217 currency codes; IEEE-754 floating-point types are banned across API schemas and SQL columns.
- Each journal transaction enforces `SUM(debit_minor) == SUM(credit_minor)` before commit under `SERIALIZABLE` isolation.
- Payment provider webhook reconciliation writes domain events into a local `ledger_outbox` table drained via `SELECT ... FOR UPDATE SKIP LOCKED` workers.
""",
    "projects/search-indexer-pipeline.md": """---
description: Search indexer pipeline design with blue-green alias swaps, dead-letter queue replay, and CI retrieval regression gates.
---
# Search Indexer Pipeline

- Breaking analyzer or schema changes build into a versioned shadow index (`docs_v42`) from the change-data-capture stream before atomically swapping the read alias.
- Documents failing UTF-8 normalization or schema checks route to `search-ingest-dlq` with parser version metadata so fixed workers can replay poison records idempotently.
- Query serving fuses lexical BM25 scores and sparse character n-gram vectors via Reciprocal Rank Fusion (`rrf_k = 20`).
- Every pull request touching tokenization or ranking weights runs an offline golden-query benchmark requiring 100% Hit@3 before merge.
""",
    "projects/edge-cdn-image-proxy.md": """---
description: Edge image resizing proxy security using HMAC-signed transformation URLs, libvips memory limits, and origin shielding.
---
# Edge CDN Image Proxy

- Public `/img/<sig>/<params>/<source>` endpoints verify URL-safe Base64 HMAC-SHA256 signatures before fetching or decoding bytes, blocking arbitrary-dimension resize denial-of-service attacks.
- Containerized `libvips` workers set `VIPS_DISC_THRESHOLD` and cap `vips_cache_set_max_mem()` to 256 MiB with `MALLOC_ARENA_MAX=2` to prevent glibc arena fragmentation under cgroup limits.
- Decoders reject decompression bombs exceeding `64` megapixels via header inspection prior to full pixel allocation.
- Transformed WebP and AVIF derivatives emit `Cache-Control: public, max-age=31536000, immutable` behind a regional origin shield.
""",
    "projects/ci-flake-quarantine.md": """---
description: Automated CI flaky test detection from JUnit XML reports with sliding-window quarantine and deterministic seed capture.
---
# CI Flake Tracker and Quarantine Automation

- Post-merge CI uploads JUnit XML artifacts to the flake collector, grouping test cases by suite, test identifier, and target platform.
- Any test exceeding a 2% retry-pass rate across a 100-run sliding window opens an automated tracking issue and applies the `@quarantine` marker in non-blocking mode.
- Test runners inject and print a deterministic `TEST_RANDOM_SEED` header on every invocation so order-dependent failures reproduce locally with a single command.
- Quarantined tests that stay green for 200 consecutive main-branch runs are automatically promoted back to gating status.
""",
}

SYNTHETIC_CASES: list[dict[str, str]] = [
    {
        "query": "Why are prepared statements and advisory locks failing behind PgBouncer transaction pooling?",
        "expected": "topics/postgres-pgbouncer.md",
    },
    {
        "query": "How do we fix stalled TLS handshakes caused by WireGuard PMTU blackholes over PPPoE?",
        "expected": "topics/wireguard-pmtu.md",
    },
    {
        "query": "How do systemd timers handle missed runs after reboot and add jitter with RandomizedDelaySec?",
        "expected": "topics/systemd-timers.md",
    },
    {
        "query": "How can I recover lost commits via git reflog after a bad rebase and replay conflict resolutions with rerere?",
        "expected": "topics/git-recovery-rerere.md",
    },
    {
        "query": "Why are concurrent browser tabs triggering invalid_grant logouts during OAuth2 PKCE refresh rotation?",
        "expected": "topics/oauth2-pkce-refresh.md",
    },
    {
        "query": "Why is Redis returning OOM errors under volatile-lru when maxmemory fills up with keys lacking TTLs?",
        "expected": "topics/redis-eviction-policy.md",
    },
    {
        "query": "Why does SQLite WAL mode corrupt databases when stored on an NFS or SMB network filesystem?",
        "expected": "topics/sqlite-wal-network-fs.md",
    },
    {
        "query": "How do we configure Nginx TLS OCSP stapling so cold caches and missing resolvers do not break handshakes?",
        "expected": "topics/tls-ocsp-stapling.md",
    },
    {
        "query": "Why do file watchers fail with ENOSPC No space left on device when Linux inotify watches run out?",
        "expected": "topics/linux-inotify-limits.md",
    },
    {
        "query": "How do we stop Kafka consumer group rebalance storms using CooperativeStickyAssignor and poll tuning?",
        "expected": "topics/kafka-consumer-rebalance.md",
    },
    {
        "query": "How do we diagnose dropped telemetry events in a Linux eBPF ringbuf map and size max_entries?",
        "expected": "topics/ebpf-ringbuf-drop-debugging.md",
    },
    {
        "query": "How does the billing ledger service enforce idempotent double-entry writes in minor units and outbox webhooks?",
        "expected": "projects/billing-ledger-service.md",
    },
    {
        "query": "How does the search indexer pipeline perform blue-green schema swaps and replay dead-letter documents?",
        "expected": "projects/search-indexer-pipeline.md",
    },
    {
        "query": "How does the edge CDN image proxy block resize DoS attacks with HMAC URLs and bound libvips memory?",
        "expected": "projects/edge-cdn-image-proxy.md",
    },
    {
        "query": "How does the CI flake quarantine automation detect flaky tests from JUnit XML reports and log random seeds?",
        "expected": "projects/ci-flake-quarantine.md",
    },
]

SYNTHETIC_NEGATIVES: list[str] = [
    "Give me a recipe for moist banana bread with walnuts",
    "What is 17 multiplied by 23?",
    "Write me a haiku about autumn leaves falling on a quiet pond",
    "yep go ahead",
    "Summarize the plot of Pride and Prejudice in three sentences",
    "Thanks, sounds great!",
]


def _load_cases_file(cases_path: Path | str) -> tuple[list[dict[str, str]], list[str]]:
    path = Path(cases_path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list) or not raw["cases"]:
        raise ValueError(f"Invalid eval cases JSON at {path}: expected non-empty 'cases' list.")

    cases: list[dict[str, str]] = []
    for idx, entry in enumerate(raw["cases"]):
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("query"), str)
            or not isinstance(entry.get("expected"), str)
        ):
            raise ValueError(f"Invalid case at index {idx} in {path}: expected 'query' and 'expected' strings.")
        cases.append({"query": entry["query"], "expected": entry["expected"]})

    raw_negatives = raw.get("negatives") or []
    if not isinstance(raw_negatives, list):
        raise ValueError(f"Invalid 'negatives' in {path}: expected a list of prompt strings.")
    negatives: list[str] = []
    for item in raw_negatives:
        if isinstance(item, str):
            negatives.append(item)
        elif isinstance(item, dict) and isinstance(item.get("query"), str):
            negatives.append(item["query"])
        else:
            raise ValueError(f"Invalid negative prompt entry in {path}: {item!r}")

    return cases, negatives


def _evaluate_corpus(
    cfg: NremConfig,
    cases: list[dict[str, str]],
    negatives: list[str],
    *,
    mode: str,
    quiet: bool,
) -> dict[str, Any]:
    conn = open_db(cfg)
    try:
        sync_index(conn, cfg)

        if not quiet:
            print(f"\nRunning nrem Retrieval Benchmark ({len(cases)} Ground-Truth Queries, mode={mode})\n")
            print(
                f"{'#':<3} | {'Status':<6} | {'Rank':<5} | {'Score':<5} | "
                f"{'Latency':<8} | {'Expected Slug':<38} | {'Top-1 Retrieved'}"
            )
            print("-" * 118)

        hit_1_count = 0
        hit_3_count = 0
        hit_5_count = 0
        reciprocal_ranks: list[float] = []
        latencies: list[float] = []
        case_results: list[dict[str, Any]] = []

        for idx, case in enumerate(cases, start=1):
            query = case["query"]
            expected = case["expected"]

            t0 = time.perf_counter()
            results = hybrid_search(conn, cfg, query=query, top_k=5, sync=False)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(lat_ms)

            rank: int | None = None
            top_slug = results[0]["rel_path"] if results else "NONE"
            top_score = float(results[0]["relevance"]) if results else 0.0

            for r_idx, item in enumerate(results, start=1):
                if item["rel_path"] == expected:
                    rank = r_idx
                    break

            if rank == 1:
                hit_1_count += 1
                hit_3_count += 1
                hit_5_count += 1
                status = "PASS"
                rr = 1.0
            elif rank is not None and rank <= 3:
                hit_3_count += 1
                hit_5_count += 1
                status = "HIT@3"
                rr = 1.0 / rank
            elif rank is not None and rank <= 5:
                hit_5_count += 1
                status = "HIT@5"
                rr = 1.0 / rank
            else:
                status = "MISS"
                rr = 0.0

            reciprocal_ranks.append(rr)
            case_results.append(
                {
                    "query": query,
                    "expected": expected,
                    "rank": rank,
                    "top_retrieved": None if top_slug == "NONE" else top_slug,
                    "top_score": top_score,
                    "latency_ms": round(lat_ms, 3),
                }
            )

            if not quiet:
                rank_str = f"#{rank}" if rank is not None else "None"
                print(
                    f"{idx:<3} | {status:<6} | {rank_str:<5} | {top_score:<5.2f} | "
                    f"{lat_ms:<6.2f}ms | {expected:<38} | {top_slug}"
                )

        n = len(cases)
        hit_1 = hit_1_count / n
        hit_3 = hit_3_count / n
        hit_5 = hit_5_count / n
        mrr = sum(reciprocal_ranks) / n
        avg_latency_ms = sum(latencies) / n

        if not quiet:
            print("-" * 118)
            print("\nBenchmark Results:")
            print(f"  - Total Queries:   {n}")
            print(f"  - Hit@1 Precision: {hit_1_count}/{n} ({hit_1 * 100:.1f}%)")
            print(f"  - Hit@3 Recall:    {hit_3_count}/{n} ({hit_3 * 100:.1f}%)")
            print(f"  - Hit@5 Recall:    {hit_5_count}/{n} ({hit_5 * 100:.1f}%)")
            print(f"  - MRR (Ranking):   {mrr:.3f}")
            print(f"  - Avg Latency:     {avg_latency_ms:.2f} ms")
            print("\nAmbient Injection Gate (select_ambient):")

        ambient_hits = 0
        injected_total = 0
        for case in cases:
            candidates = hybrid_search(conn, cfg, query=case["query"], top_k=50, sync=False)
            selected = select_ambient(candidates, cfg=cfg)
            injected_total += len(selected)
            matched = case["expected"] in [r["rel_path"] for r in selected]
            if matched:
                ambient_hits += 1
            elif not quiet:
                print(f"  MISS: {case['expected']} not injected for: {case['query'][:60]}")

        negatives_silent = 0
        negatives_total = len(negatives)
        for neg_query in negatives:
            candidates = hybrid_search(conn, cfg, query=neg_query, top_k=50, sync=False)
            selected = select_ambient(candidates, cfg=cfg)
            if not selected:
                negatives_silent += 1
            elif not quiet:
                leaked = [r["rel_path"] for r in selected]
                print(f"  NOISE: {neg_query[:45]!r} -> {leaked}")

        ambient_recall = ambient_hits / n
        avg_injected = injected_total / n
        negatives_silence_rate = (
            negatives_silent / negatives_total if negatives_total > 0 else 1.0
        )

        if not quiet:
            print(
                f"  - Labelled memory injected: {ambient_hits}/{n} ({ambient_recall * 100:.1f}%)"
            )
            print(f"  - Avg memories injected per query: {avg_injected:.2f}")
            print(
                f"  - Off-topic prompts silent: {negatives_silent}/{negatives_total} "
                f"({negatives_silence_rate * 100:.1f}%)\n"
            )

        passed = (
            n > 0
            and hit_3_count == n
            and hit_1_count * 10 >= 9 * n
            and ambient_hits == n
            and negatives_silent == negatives_total
        )

        return {
            "passed": passed,
            "mode": mode,
            "total_cases": n,
            "hit_1": round(hit_1, 4),
            "hit_3": round(hit_3, 4),
            "hit_5": round(hit_5, 4),
            "hit_1_count": hit_1_count,
            "hit_3_count": hit_3_count,
            "hit_5_count": hit_5_count,
            "mrr": round(mrr, 4),
            "avg_latency_ms": round(avg_latency_ms, 3),
            "ambient_recall": round(ambient_recall, 4),
            "ambient_hits": ambient_hits,
            "avg_injected": round(avg_injected, 3),
            "negatives_silent": negatives_silent,
            "negatives_total": negatives_total,
            "negatives_silence_rate": round(negatives_silence_rate, 4),
            "cases": case_results,
        }
    finally:
        conn.close()


def run_eval(
    cfg: NremConfig | None = None,
    *,
    cases_path: Path | str | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run either the built-in synthetic retrieval benchmark or a custom cases JSON against `cfg`."""
    active_cfg = cfg if cfg is not None else load_config()

    if cases_path is None:
        with tempfile.TemporaryDirectory(prefix="nrem-eval-") as tmp_str:
            tmp_root = Path(tmp_str)
            mem_dir = tmp_root / "memory"
            state_dir = tmp_root / "state"
            for rel_path, content in SYNTHETIC_CORPUS.items():
                dest = mem_dir / rel_path
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content.rstrip() + "\n", encoding="utf-8")

            synth_cfg = NremConfig(
                config_path=tmp_root / "config.json",
                state_dir=state_dir,
                memory_dir=mem_dir,
                ambient_min_sim=active_cfg.ambient_min_sim,
                ambient_rel_sim=active_cfg.ambient_rel_sim,
                ambient_top_k=active_cfg.ambient_top_k,
                followup_max_words=getattr(
                    active_cfg, "followup_max_words", DEFAULT_FOLLOWUP_MAX_WORDS
                ),
                max_lines=active_cfg.max_lines,
            )
            return _evaluate_corpus(
                synth_cfg,
                SYNTHETIC_CASES,
                SYNTHETIC_NEGATIVES,
                mode="synthetic",
                quiet=quiet,
            )

    cases, negatives = _load_cases_file(cases_path)
    return _evaluate_corpus(
        active_cfg,
        cases,
        negatives,
        mode="custom",
        quiet=quiet,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nrem.eval",
        description="Run the nrem retrieval and ambient-gate benchmark.",
    )
    parser.add_argument("--config", default=None, help="Optional path to config.json")
    parser.add_argument("--memory-dir", default=None, help="Optional memory_dir override")
    parser.add_argument("--state-dir", default=None, help="Optional state_dir override")
    parser.add_argument("--cases", default=None, help="Optional custom JSON evaluation cases file")
    parser.add_argument("--json", action="store_true", help="Emit JSON metrics")
    parser.add_argument("--quiet", action="store_true", help="Suppress human-readable output")
    args = parser.parse_args(argv)

    try:
        cfg = load_config(
            config_path=args.config,
            memory_dir=args.memory_dir,
            state_dir=args.state_dir,
        )
        metrics = run_eval(cfg, cases_path=args.cases, quiet=bool(args.quiet or args.json))
        if args.json:
            print(json.dumps(metrics, indent=2))
        sys.stdout.flush()
    except BrokenPipeError:
        try:
            sys.stdout.close()
        except OSError:
            pass
        return 0
    return 0 if metrics.get("passed", False) else 1


if __name__ == "__main__":
    raise SystemExit(main())
