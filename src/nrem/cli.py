"""Command-line interface (`nrem`) for search, corpus I/O, consolidation, diagnostics, and setup."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
from typing import Any

from nrem import store
from nrem.config import DEFAULT_FOLLOWUP_MAX_WORDS, NremConfig, load_config
from nrem.doctor import run_doctor
from nrem.dream import SUPPORTED_RUNNERS, run_dream
from nrem.eval import run_eval
from nrem.index import hybrid_search, list_memories, open_db, sync_index
from nrem.installer import (
    _SYSTEMD_ACTIVATION_HINT,
    bundle_standalone,
    install_targets,
    uninstall_targets,
)
from nrem.secrets import SecretDetectedError
from nrem.store import (
    ConflictError,
    PathTraversalError,
    StoreError,
    ValidationError,
    atomic_write_memory,
    read_memory,
)

try:
    from nrem import __version__
except ImportError:
    __version__ = "0.1.0"


def _cfg_from_args(args: argparse.Namespace) -> NremConfig:
    return load_config(
        config_path=getattr(args, "config", None),
        memory_dir=getattr(args, "memory_dir", None),
        state_dir=getattr(args, "state_dir", None),
    )


def _safe_doctor_path(candidate: Path | str | None, fallback: Path, safe_home: Path) -> Path:
    _ = safe_home
    if candidate is None:
        return fallback
    raw_str = str(candidate).strip()
    if not raw_str or "\x00" in raw_str:
        return fallback
    expanded = os.path.expandvars(raw_str)
    if not expanded.strip() or "$" in expanded:
        return fallback
    user_expanded = os.path.expanduser(expanded)
    if user_expanded.startswith("~"):
        return fallback
    try:
        return Path(user_expanded).resolve()
    except OSError:
        return Path(os.path.abspath(user_expanded))
    except ValueError:
        return fallback


def _build_offline_safe_doctor_cfg(
    *,
    config_path: Path,
    state_dir: Path,
    memory_dir: Path,
) -> NremConfig:
    try:
        return NremConfig(config_path=config_path, state_dir=state_dir, memory_dir=memory_dir)
    except OSError:
        cfg = object.__new__(NremConfig)
        cfg.config_path = config_path
        cfg.state_dir = state_dir
        cfg.memory_dir = memory_dir
        cfg.ambient_min_sim = 0.03
        cfg.ambient_rel_sim = 0.4
        cfg.ambient_top_k = 6
        cfg.followup_max_words = DEFAULT_FOLLOWUP_MAX_WORDS
        cfg.max_lines = 150
        cfg.dream_runner = "antigravity"
        cfg.dream_model = ""
        cfg.dream_custom_cmd = ""
        cfg.dream_lock_ttl_seconds = 3600
        cfg.stop_exclude_patterns = ()
        cfg.recall_indicator = True
        cfg.dream_auto_archive_clean = False
        return cfg


def _fallback_cfg_for_doctor(args: argparse.Namespace) -> NremConfig:
    try:
        safe_home = Path.home().resolve()
    except (RuntimeError, OSError):
        safe_home = Path("/tmp")
    if "$" in str(safe_home) or str(safe_home).startswith("~") or "\x00" in str(safe_home):
        safe_home = Path("/tmp")

    default_cfg_path = safe_home / ".config" / "nrem" / "config.json"
    default_state_dir = safe_home / ".local" / "state" / "nrem"
    default_mem_dir = safe_home / ".local" / "share" / "nrem" / "memory"

    xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_cfg:
        default_cfg_path = _safe_doctor_path(
            Path(xdg_cfg) / "nrem" / "config.json",
            default_cfg_path,
            safe_home,
        )
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    if xdg_state:
        default_state_dir = _safe_doctor_path(
            Path(xdg_state) / "nrem",
            default_state_dir,
            safe_home,
        )
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        default_mem_dir = _safe_doctor_path(
            Path(xdg_data) / "nrem" / "memory",
            default_mem_dir,
            safe_home,
        )

    raw_cfg = getattr(args, "config", None) or os.environ.get("NREM_CONFIG", "").strip()
    cfg_path = _safe_doctor_path(raw_cfg, default_cfg_path, safe_home) if raw_cfg else default_cfg_path

    parsed_dict: dict[str, Any] = {}
    try:
        if cfg_path.is_file():
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                parsed_dict = loaded
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        parsed_dict = {}

    raw_mem = getattr(args, "memory_dir", None) or os.environ.get("NREM_MEMORY_DIR", "").strip()
    if raw_mem:
        mem_dir = _safe_doctor_path(raw_mem, default_mem_dir, safe_home)
    elif isinstance(parsed_dict.get("memory_dir"), str) and parsed_dict["memory_dir"].strip():
        mem_dir = _safe_doctor_path(parsed_dict["memory_dir"].strip(), default_mem_dir, safe_home)
    else:
        mem_dir = default_mem_dir

    raw_state = getattr(args, "state_dir", None) or os.environ.get("NREM_STATE_DIR", "").strip()
    if raw_state:
        state_dir = _safe_doctor_path(raw_state, default_state_dir, safe_home)
    elif isinstance(parsed_dict.get("state_dir"), str) and parsed_dict["state_dir"].strip():
        state_dir = _safe_doctor_path(parsed_dict["state_dir"].strip(), default_state_dir, safe_home)
    else:
        state_dir = default_state_dir

    return _build_offline_safe_doctor_cfg(
        config_path=cfg_path,
        state_dir=state_dir,
        memory_dir=mem_dir,
    )


def _emit_error(exc: Exception, *, as_json: bool) -> int:
    if as_json:
        print(
            json.dumps(
                {
                    "status": "error",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                },
                indent=2,
            )
        )
    else:
        print(f"nrem error ({type(exc).__name__}): {exc}", file=sys.stderr)
    return 1


def _safe_existing_file(raw_value: str, base_dir: Path | None = None) -> Path | None:
    if "\x00" in raw_value:
        return None
    try:
        candidate = (
            (base_dir / raw_value)
            if base_dir is not None
            else Path(os.path.expandvars(raw_value)).expanduser()
        )
        if candidate.is_file():
            return candidate.resolve()
    except (OSError, ValueError):
        return None
    return None


def _cmd_config(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    payload: dict[str, Any] = {
        "config_path": str(cfg.config_path),
        "config_exists": cfg.config_path.is_file(),
        "state_dir": str(cfg.state_dir),
        "memory_dir": str(cfg.memory_dir),
        "db_path": str(cfg.db_path),
        "hook_log_path": str(cfg.hook_log_path),
        "ambient_min_sim": cfg.ambient_min_sim,
        "ambient_rel_sim": cfg.ambient_rel_sim,
        "ambient_top_k": cfg.ambient_top_k,
        "followup_max_words": cfg.followup_max_words,
        "max_lines": cfg.max_lines,
        "dream_runner": cfg.dream_runner,
        "dream_model": cfg.dream_model,
        "dream_custom_cmd": cfg.dream_custom_cmd,
        "dream_lock_ttl_seconds": cfg.dream_lock_ttl_seconds,
        "stop_exclude_patterns": list(cfg.stop_exclude_patterns),
        "recall_indicator": cfg.recall_indicator,
        "dream_auto_archive_clean": cfg.dream_auto_archive_clean,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    for key, val in payload.items():
        print(f"{key}: {val}")
    return 0


def _cmd_search(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    conn = open_db(cfg)
    try:
        results = hybrid_search(conn, cfg, args.query, top_k=args.limit)
    finally:
        conn.close()

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    if not results:
        print("No matching memories found.")
        return 0

    for item in results:
        print(
            f'path: "{item["abs_path"]}" updated: "{item["updated"]}" '
            f'relevance: "{item["relevance"]:.2f}"\n'
            f'{item["description"]}\n'
        )
    return 0


def _cmd_similar(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    raw_arg = args.path_or_topic

    resolved_file = _safe_existing_file(raw_arg, base_dir=cfg.memory_dir)
    if resolved_file is None:
        resolved_file = _safe_existing_file(raw_arg)

    exclude_rel: str | None = None
    if resolved_file is not None:
        query_text = resolved_file.read_text(encoding="utf-8", errors="replace")
        try:
            exclude_rel = resolved_file.relative_to(cfg.memory_dir.resolve()).as_posix()
        except ValueError:
            exclude_rel = None
    else:
        query_text = raw_arg

    conn = open_db(cfg)
    try:
        results = hybrid_search(
            conn,
            cfg,
            query_text,
            top_k=args.limit,
            exclude_rel_path=exclude_rel,
        )
    finally:
        conn.close()

    if args.json:
        print(json.dumps(results, indent=2))
        return 0

    if not results:
        print("No similar memories found.")
        return 0

    for item in results:
        print(
            f'path: "{item["abs_path"]}" updated: "{item["updated"]}" '
            f'similarity: "{item["relevance"]:.2f}"\n'
            f'{item["description"]}\n'
        )
    return 0


def _cmd_sync(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    conn = open_db(cfg)
    try:
        stats = sync_index(conn, cfg)
    finally:
        conn.close()

    if args.json:
        print(json.dumps(stats, indent=2))
        return 0

    print(
        f"Synced {stats['total']} memories "
        f"(updated: {stats['updated']}, removed: {stats['removed']})."
    )
    return 0


def _cmd_list(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    hours = getattr(args, "modified_within_hours", None)
    if hours is not None:
        if math.isnan(hours) or math.isinf(hours) or hours < 0:
            raise ValueError("--modified-within-hours must be a finite number >= 0.")

    conn = open_db(cfg)
    try:
        if hours is not None:
            items = list_memories(
                conn,
                cfg,
                sync=True,
                modified_within_hours=hours,
            )
        else:
            items = list_memories(conn, cfg, sync=True)
    finally:
        conn.close()

    if args.json:
        print(json.dumps(items, indent=2))
        return 0

    if not items:
        print(f"No memory files in {cfg.memory_dir}")
        return 0

    for item in items:
        print(f"- {item['rel_path']} (updated {item['updated']}): {item['description']}")
    return 0


def _cmd_read(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    doc = read_memory(cfg, args.target)

    if args.json:
        print(json.dumps(doc, indent=2))
        return 0

    content = str(doc["content"])
    sys.stdout.write(content if content.endswith("\n") else content + "\n")
    return 0


def _read_stdin_utf8() -> str:
    buf = getattr(sys.stdin, "buffer", None)
    if buf is not None:
        raw_bytes = buf.read()
        try:
            return raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid UTF-8 byte sequence on stdin: {exc}") from exc

    text = sys.stdin.read()
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"Invalid UTF-8 text on stdin: {exc}") from exc
    return text


def _cmd_write(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    if args.content is not None:
        content = args.content
        try:
            content.encode("utf-8")
        except UnicodeEncodeError as exc:
            return _emit_error(
                ValueError(f"Invalid UTF-8 text in --content: {exc}"),
                as_json=args.json,
            )
    else:
        if sys.stdin.isatty():
            return _emit_error(
                ValueError("Provide --content or pipe Markdown content via stdin."),
                as_json=args.json,
            )
        content = _read_stdin_utf8()

    if not content or not content.strip():
        return _emit_error(
            ValidationError("Memory content cannot be empty."),
            as_json=args.json,
        )

    try:
        result = atomic_write_memory(
            cfg,
            args.target,
            content,
            expected_sha256=args.expected_sha256,
            validate=not args.no_validate,
        )
    except (
        SecretDetectedError,
        ConflictError,
        PathTraversalError,
        ValidationError,
        StoreError,
        UnicodeError,
        ValueError,
        OSError,
    ) as exc:
        return _emit_error(exc, as_json=args.json)

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(
        f"Wrote {result['rel_path']} "
        f"({result['lines']} lines, sha256={result['sha256'][:12]})."
    )
    return 0


def _cmd_delete(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    if not hasattr(store, "delete_memory"):
        raise RuntimeError("nrem.store.delete_memory is unavailable in this installation.")

    deleted_info = store.delete_memory(
        cfg,
        args.target,
        expected_sha256=args.expected_sha256,
    )
    conn = open_db(cfg)
    try:
        sync_stats = sync_index(conn, cfg)
    finally:
        conn.close()

    payload = dict(deleted_info)
    payload["index"] = sync_stats

    if args.json:
        print(json.dumps(payload, indent=2))
        return 0

    print(f"Deleted {payload['rel_path']} (sha256={str(payload['sha256'])[:12]}).")
    return 0


def _cmd_dream(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    try:
        result = run_dream(
            cfg,
            runner=args.runner,
            model=args.model,
            custom_cmd=args.cmd,
            dry_run=args.dry_run,
            timeout=args.timeout,
        )
    except (
        SecretDetectedError,
        FileNotFoundError,
        subprocess.SubprocessError,
        RuntimeError,
        ValueError,
        OSError,
    ) as exc:
        return _emit_error(exc, as_json=args.json)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        status = result.get("status")
        model_tag = f", model={result['model']}" if result.get("model") else ""
        if status == "locked":
            holder = result.get("holder") or {}
            print(
                f"Dream consolidation skipped: locked by {holder.get('host')}:{holder.get('pid')} "
                f"until {holder.get('expires_at')}."
            )
        elif status == "dry-run":
            print(
                f"Dream dry-run ({result.get('runner')}{model_tag}): "
                f"command={' '.join(result.get('command') or [])}"
            )
        elif status == "ok":
            git_info = result.get("git") or {}
            archived_tag = ", archived=True" if result.get("archived") else ""
            print(
                f"Dream consolidation completed ({result.get('runner')}{model_tag}, "
                f"git={git_info.get('status', 'none')}{archived_tag})."
            )
        elif status == "timeout":
            print(
                f"Dream consolidation timed out ({result.get('runner')}{model_tag}, "
                f"timeout={result.get('timeout_seconds')}s).",
                file=sys.stderr,
            )
        else:
            print(
                f"Dream consolidation failed ({result.get('runner')}{model_tag}, "
                f"returncode={result.get('returncode')}).",
                file=sys.stderr,
            )

    return 0 if result.get("status") in ("ok", "dry-run", "locked") else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    cfg_err: str | None = None
    try:
        cfg = _cfg_from_args(args)
    except ValueError as exc:
        cfg_err = str(exc)
        cfg = _fallback_cfg_for_doctor(args)
    except OSError:
        cfg = _fallback_cfg_for_doctor(args)
    report = run_doctor(cfg, transcript_path=args.transcript, config_error=cfg_err)

    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if report["healthy"] else 1

    state = report["checks"]["state_dir"]
    corpus = report["checks"]["corpus"]
    status_word = "HEALTHY" if report["healthy"] else "ISSUES DETECTED"
    print(f"nrem doctor: {status_word}")
    print(f"  config_path : {report['config_path']} (exists={report['checks']['config']['exists']})")
    print(f"  state_dir   : {report['state_dir']} (mode={state['mode']}, db={state['db_integrity']})")
    print(
        f"  memory_dir  : {report['memory_dir']} "
        f"(files={corpus['total_files']}, git={corpus['git_enabled']})"
    )
    agy_probe = report["checks"].get("antigravity_pre_tool_use")
    if isinstance(agy_probe, dict) and agy_probe.get("installed"):
        latency = agy_probe.get("latency_ms")
        if agy_probe.get("status") == "ok":
            lat_suffix = f" in {latency:.1f} ms" if isinstance(latency, (int, float)) else ""
            print(f"  Antigravity PreToolUse probe: OK (deny verified{lat_suffix})")
        else:
            detail = agy_probe.get("summary") or agy_probe.get("status") or "failed"
            print(f"  Antigravity PreToolUse probe: FAILED ({detail})")
    if "transcript" in report:
        tr = report["transcript"]
        print(
            f"  transcript  : {tr['path']} (valid={tr['valid']}, "
            f"steps={tr['steps_checked']}, user_inputs={tr['user_inputs']}, "
            f"planner_responses={tr['planner_responses']})"
        )
    if report["issues"]:
        print("  issues:")
        for issue in report["issues"]:
            print(f"    - {issue}")
    return 0 if report["healthy"] else 1


def _cmd_eval(args: argparse.Namespace) -> int:
    cfg = _cfg_from_args(args)
    metrics = run_eval(cfg, cases_path=args.cases, quiet=bool(args.json))

    if args.json:
        print(json.dumps(metrics, indent=2))

    return 0 if metrics.get("passed", True) else 1


def _cmd_install(args: argparse.Namespace) -> int:
    result = install_targets(
        args.targets,
        memory_dir=getattr(args, "memory_dir", None),
        upgrade=args.upgrade,
        editable=args.editable,
        repo_root=getattr(args, "repo_root", None),
        home_dir=getattr(args, "home", None),
        config_path=getattr(args, "config", None),
        state_dir=getattr(args, "state_dir", None),
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    print(f"nrem install ({result['config_action']} config at {result['config_path']})")
    print(f"  memory_dir : {result['memory_dir']}")
    print(f"  state_dir  : {result['state_dir']}")
    print(f"  launcher   : {result['launcher']['path']} ({result['launcher']['action']})")
    for name, info in result["targets"].items():
        print(f"  target[{name}]: {info['status']} -> {info['dest']}")
    systemd_info = result.get("systemd") or {}
    hint = systemd_info.get("activation_hint") or _SYSTEMD_ACTIVATION_HINT
    print(f"  systemd    : {hint}")
    return 0


def _cmd_uninstall(args: argparse.Namespace) -> int:
    result = uninstall_targets(
        args.targets,
        repo_root=getattr(args, "repo_root", None),
        home_dir=getattr(args, "home", None),
        config_path=getattr(args, "config", None),
        state_dir=getattr(args, "state_dir", None),
        memory_dir=getattr(args, "memory_dir", None),
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    for name, info in result["targets"].items():
        print(f"nrem uninstall [{name}]: {info['status']} ({info['dest']})")
    print(f"  preserved corpus: {result['preserved']['memory_dir']}")
    return 0


def _cmd_bundle(args: argparse.Namespace) -> int:
    result = bundle_standalone(repo_root=getattr(args, "repo_root", None))

    if args.json:
        print(json.dumps(result, indent=2))
        return 0

    if not result["bundled"]:
        print(f"nrem bundle: no plugin directories present under {result['repo_root']}/plugins")
        return 0

    for entry in result["bundled"]:
        print(f"nrem bundle [{entry['harness']}]: {entry['vendor_dir']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--config",
        default=argparse.SUPPRESS,
        help="Path to config.json (overrides NREM_CONFIG / XDG default)",
    )
    common.add_argument(
        "--memory-dir",
        default=argparse.SUPPRESS,
        help="Path to Markdown memory corpus directory",
    )
    common.add_argument(
        "--state-dir",
        default=argparse.SUPPRESS,
        help="Path to local SQLite/log state directory",
    )

    parser = argparse.ArgumentParser(
        prog="nrem",
        description="Harness-agnostic Markdown + SQLite memory engine for AI agents.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", default=None, help="Path to config.json")
    parser.add_argument("--memory-dir", default=None, help="Path to Markdown memory corpus directory")
    parser.add_argument("--state-dir", default=None, help="Path to local SQLite/log state directory")

    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_config = sub.add_parser("config", parents=[common], help="Display resolved configuration paths and thresholds")
    p_config.add_argument("--json", action="store_true", help="Emit JSON output")
    p_config.set_defaults(func=_cmd_config)

    p_search = sub.add_parser("search", parents=[common], help="Hybrid BM25 + TF-IDF search")
    p_search.add_argument("query", help="Natural-language or keyword query")
    p_search.add_argument("--limit", type=int, default=8, help="Max results (default: 8)")
    p_search.add_argument("--json", action="store_true", help="Emit JSON output")
    p_search.set_defaults(func=_cmd_search)

    p_similar = sub.add_parser("similar", parents=[common], help="Find memories similar to a file or topic")
    p_similar.add_argument("path_or_topic", help="Memory file path or topic text")
    p_similar.add_argument("--limit", type=int, default=5, help="Max results (default: 5)")
    p_similar.add_argument("--json", action="store_true", help="Emit JSON output")
    p_similar.set_defaults(func=_cmd_similar)

    p_sync = sub.add_parser("sync", parents=[common], help="Synchronize local SQLite index with memory_dir")
    p_sync.add_argument("--json", action="store_true", help="Emit JSON output")
    p_sync.set_defaults(func=_cmd_sync)

    p_list = sub.add_parser("list", parents=[common], help="List all indexed memories")
    p_list.add_argument(
        "--modified-within-hours",
        type=float,
        default=None,
        help="Filter memories modified within the last N hours",
    )
    p_list.add_argument("--json", action="store_true", help="Emit JSON output")
    p_list.set_defaults(func=_cmd_list)

    p_read = sub.add_parser("read", parents=[common], help="Read a memory file from memory_dir")
    p_read.add_argument("target", help="Relative path (e.g. topics/foo.md) or absolute path inside memory_dir")
    p_read.add_argument("--json", action="store_true", help="Emit JSON output")
    p_read.set_defaults(func=_cmd_read)

    p_write = sub.add_parser("write", parents=[common], help="Atomically write a validated memory file")
    p_write.add_argument("target", help="Target path inside topics/ or projects/ (e.g. topics/foo.md)")
    p_write.add_argument("--content", default=None, help="Markdown content (reads stdin if omitted)")
    p_write.add_argument("--expected-sha256", default=None, help="Optimistic concurrency SHA-256 check")
    p_write.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip frontmatter/line-count checks (secrets and non-empty checks still run)",
    )
    p_write.add_argument("--json", action="store_true", help="Emit JSON output")
    p_write.set_defaults(func=_cmd_write)

    p_delete = sub.add_parser("delete", parents=[common], help="Delete a memory file inside topics/ or projects/")
    p_delete.add_argument("target", help="Target path inside topics/ or projects/ (e.g. topics/foo.md)")
    p_delete.add_argument("--expected-sha256", default=None, help="Optimistic concurrency SHA-256 check")
    p_delete.add_argument("--json", action="store_true", help="Emit JSON output")
    p_delete.set_defaults(func=_cmd_delete)

    p_dream = sub.add_parser("dream", parents=[common], help="Run corpus consolidation under .dream.lock")
    p_dream.add_argument("--runner", choices=list(SUPPORTED_RUNNERS), default=None, help="Consolidation runner")
    p_dream.add_argument(
        "--model",
        default=None,
        help="Model ID or tier for consolidation runner (overrides NREM_DREAM_MODEL / dream_model)",
    )
    p_dream.add_argument("--cmd", default=None, help="Shell command for --runner custom")
    p_dream.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Maximum execution time in seconds for consolidation runner (default: 900)",
    )
    p_dream.add_argument("--dry-run", action="store_true", help="Validate lock, prompt, and git state without invoking runner")
    p_dream.add_argument("--json", action="store_true", help="Emit JSON output")
    p_dream.set_defaults(func=_cmd_dream)

    p_doctor = sub.add_parser("doctor", parents=[common], help="Check config, permissions, SQLite DB, corpus, and transcripts")
    p_doctor.add_argument("--transcript", default=None, help="Validate an Antigravity transcript.jsonl file")
    p_doctor.add_argument("--json", action="store_true", help="Emit JSON output")
    p_doctor.set_defaults(func=_cmd_doctor)

    p_eval = sub.add_parser("eval", parents=[common], help="Run retrieval and ambient recall benchmark")
    p_eval.add_argument("--cases", default=None, help="Optional JSON evaluation cases file against live corpus")
    p_eval.add_argument("--json", action="store_true", help="Emit JSON output")
    p_eval.set_defaults(func=_cmd_eval)

    p_install = sub.add_parser("install", parents=[common], help="Install or upgrade nrem config, launcher, and harness plugins")
    p_install.add_argument("targets", nargs="*", help="Targets to install (antigravity, hermes; defaults to all)")
    p_install.add_argument("--upgrade", action="store_true", help="Upgrade plugin code without overwriting config.json or memory_dir")
    p_install.add_argument(
        "-e",
        "--editable",
        action="store_true",
        help="Symlink harness plugin directories to source checkout instead of copying",
    )
    p_install.add_argument("--home", default=None, help="Override target user home directory")
    p_install.add_argument("--repo-root", default=None, help="Override nrem source repository root")
    p_install.add_argument("--json", action="store_true", help="Emit JSON output")
    p_install.set_defaults(func=_cmd_install)

    p_uninstall = sub.add_parser("uninstall", parents=[common], help="Remove installed harness plugin directories")
    p_uninstall.add_argument("targets", nargs="*", help="Targets to uninstall (antigravity, hermes; defaults to all)")
    p_uninstall.add_argument("--home", default=None, help="Override target user home directory")
    p_uninstall.add_argument("--repo-root", default=None, help="Override nrem source repository root")
    p_uninstall.add_argument("--json", action="store_true", help="Emit JSON output")
    p_uninstall.set_defaults(func=_cmd_uninstall)

    p_bundle = sub.add_parser("bundle", parents=[common], help="Vendor src/nrem and prompts/ into plugins/*/vendor/")
    p_bundle.add_argument("--repo-root", default=None, help="Override nrem source repository root")
    p_bundle.add_argument("--json", action="store_true", help="Emit JSON output")
    p_bundle.set_defaults(func=_cmd_bundle)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    handler: Any = args.func
    try:
        return int(handler(args))
    except BrokenPipeError:
        try:
            devnull = os.open(os.devnull, os.O_WRONLY)
            try:
                os.dup2(devnull, sys.stdout.fileno())
            finally:
                os.close(devnull)
        except (OSError, ValueError, AttributeError):
            pass
        return 0
    except (
        SecretDetectedError,
        StoreError,
        FileNotFoundError,
        sqlite3.Error,
        subprocess.SubprocessError,
        RuntimeError,
        UnicodeError,
        ValueError,
        OSError,
    ) as exc:
        return _emit_error(exc, as_json=as_json)


if __name__ == "__main__":
    sys.exit(main())
