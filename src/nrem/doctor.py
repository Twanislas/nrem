"""Read-only health, permissions, SQLite integrity, corpus hygiene, and transcript schema checks."""

from __future__ import annotations

from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import sqlite3
import stat
import subprocess
import tempfile
import time
from typing import Any
import urllib.request

from nrem.config import NremConfig, load_config
from nrem.dream import SUPPORTED_RUNNERS
from nrem.secrets import SecretDetectedError, scan_for_secrets
from nrem.store import (
    WRITABLE_SUBDIRS,
    StoreError,
    ValidationError,
    parse_frontmatter,
    validate_memory_content,
)


def _is_valid_iso_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _safe_lstat(path: Path) -> tuple[os.stat_result | None, OSError | None]:
    try:
        return os.lstat(path), None
    except (FileNotFoundError, NotADirectoryError):
        return None, None
    except OSError as exc:
        return None, exc


def _safe_stat(path: Path) -> tuple[os.stat_result | None, OSError | None]:
    try:
        return os.stat(path), None
    except (FileNotFoundError, NotADirectoryError):
        return None, None
    except OSError as exc:
        return None, exc


def _safe_exists(path: Path) -> bool:
    st, err = _safe_lstat(path)
    return st is not None and err is None


def _nearest_existing_ancestor(path: Path) -> tuple[Path, OSError | None]:
    cur = path
    while True:
        st, err = _safe_stat(cur)
        if err is not None:
            return cur, err
        if st is not None:
            return cur, None
        parent = cur.parent
        if parent == cur:
            return cur, None
        cur = parent


def _is_rwx_accessible(path: Path) -> bool:
    try:
        return os.access(path, os.R_OK | os.W_OK | os.X_OK)
    except OSError:
        return False


_FENCE_OPEN_RE = re.compile(r"^[ \t]{0,3}(\x60{3,}|~{3,})")
_CONV_TOKEN_RE = re.compile(r"(?<![\w/.-])#conv:(?P<rest>\S+)")
_CONV_CORE_RE = re.compile(r"^[A-Za-z0-9_-]+(?::[A-Za-z0-9_-]+)*")
_OUTER_CLOSE_PAREN_SUFFIX_RE = re.compile(r"(?P<parens>\)+)(?P<outer>[.,;:!?]*)$")


def _strip_inline_code_spans(line: str) -> str:
    """Blank out CommonMark inline backtick code spans while preserving string length."""
    tick = "\x60"
    if tick not in line:
        return line
    chars = list(line)
    n = len(chars)
    i = 0
    while i < n:
        if chars[i] != tick:
            i += 1
            continue
        run_start = i
        while i < n and chars[i] == tick:
            i += 1
        tick_len = i - run_start
        j = i
        matched_end = -1
        while j < n:
            if chars[j] != tick:
                j += 1
                continue
            close_start = j
            while j < n and chars[j] == tick:
                j += 1
            if j - close_start == tick_len:
                matched_end = j
                break
        if matched_end != -1:
            for k in range(run_start, matched_end):
                chars[k] = " "
            i = matched_end
    return "".join(chars)


def _unclosed_open_parens(prefix: str) -> int:
    """Count net unclosed `(` in `prefix`, clamping unmatched `)` (such as `1)` list markers) at 0."""
    depth = 0
    for ch in prefix:
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
    return depth


def _peel_balanced_outer_parens(suffix: str, open_parens: int) -> str:
    """Strip up to `open_parens` balanced closing `)` (plus outer sentence punctuation) from `suffix`."""
    if not suffix or open_parens <= 0:
        return suffix
    m_outer = _OUTER_CLOSE_PAREN_SUFFIX_RE.search(suffix)
    if m_outer is None:
        return suffix
    parens = m_outer.group("parens")
    prefix_punct = suffix[: m_outer.start()]
    if len(parens) <= open_parens:
        return prefix_punct
    excess_parens = parens[: len(parens) - open_parens]
    return prefix_punct + excess_parens


def _audit_corpus_conv_tags(
    raw_text: str,
    rel_posix: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Inspect a Markdown note for unresolved `#conv:*:current` placeholders and `#conv:` tag drift."""
    unresolved: list[dict[str, Any]] = []
    drift: list[dict[str, Any]] = []

    text = raw_text[1:] if raw_text.startswith("\ufeff") else raw_text
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text[:-1].split("\n") if text.endswith("\n") else text.split("\n")

    start_idx = 0
    if lines and lines[0].strip() == "---" and parse_frontmatter(raw_text)[0]:
        for idx in range(1, len(lines)):
            if lines[idx].strip() == "---":
                start_idx = idx + 1
                break

    fence_char = ""
    fence_len = 0
    for idx in range(start_idx, len(lines)):
        line_no = idx + 1
        line = lines[idx]
        m_fence = _FENCE_OPEN_RE.match(line)
        if m_fence is not None:
            marker = m_fence.group(1)
            trailing = line[m_fence.end() :]
            if not fence_char:
                if marker[0] == "~" or "\x60" not in trailing:
                    fence_char = marker[0]
                    fence_len = len(marker)
                    continue
            elif marker[0] == fence_char and len(marker) >= fence_len and not trailing.strip():
                fence_char = ""
                fence_len = 0
                continue
        if fence_char:
            continue

        if "#conv:" not in line:
            continue
        clean_line = _strip_inline_code_spans(line)
        if "#conv:" not in clean_line:
            continue

        for m_tok in _CONV_TOKEN_RE.finditer(clean_line):
            rest = m_tok.group("rest")
            open_parens = _unclosed_open_parens(clean_line[: m_tok.start()])
            m_core = _CONV_CORE_RE.match(rest)
            if m_core is None:
                peeled = _peel_balanced_outer_parens(rest, open_parens)
                drift.append(
                    {
                        "rel_path": rel_posix,
                        "line": line_no,
                        "tag": f"#conv:{peeled}",
                        "reason": "malformed provenance tag",
                    }
                )
                continue

            core = m_core.group(0)
            inner_suffix = _peel_balanced_outer_parens(rest[m_core.end() :], open_parens)
            shown_tag = f"#conv:{core}{inner_suffix}"
            parts = core.split(":")

            if len(parts) in (1, 2) and parts[-1].lower() == "current":
                unresolved.append(
                    {
                        "rel_path": rel_posix,
                        "line": line_no,
                        "tag": shown_tag,
                    }
                )
                continue

            if len(parts) > 2:
                drift.append(
                    {
                        "rel_path": rel_posix,
                        "line": line_no,
                        "tag": shown_tag,
                        "reason": "expected '#conv:<id>' or '#conv:<harness>:<id>'",
                    }
                )
                continue

            reasons: list[str] = []
            if len(parts) == 2:
                harness, conv_id = parts
                if harness.lower() == "antigravity":
                    reasons.append("non-canonical harness 'antigravity'; use '#conv:agy:<id>'")
                elif harness != harness.lower():
                    reasons.append(f"uppercase harness '{harness}'; use '#conv:{harness.lower()}:<id>'")
            else:
                conv_id = parts[0]

            if inner_suffix:
                reasons.append(f"trailing punctuation {inner_suffix!r}")
            if not (6 <= len(conv_id) <= 64):
                reasons.append("conversation id must be 6-64 chars")

            if reasons:
                drift.append(
                    {
                        "rel_path": rel_posix,
                        "line": line_no,
                        "tag": shown_tag,
                        "reason": "; ".join(reasons),
                    }
                )

    return unresolved, drift


def _empty_corpus_info() -> dict[str, Any]:
    return {
        "total_files": 0,
        "missing_description": [],
        "stray_files": [],
        "over_max_lines": [],
        "secret_matches": [],
        "unresolved_conv_tags": [],
        "conv_tag_drift": [],
        "git_enabled": False,
        "dream_locked": False,
    }


def validate_transcript(transcript_path: Path | str) -> dict[str, Any]:
    """Validate an Antigravity `transcript.jsonl` file against the expected step schema."""
    tpath = Path(os.path.expandvars(str(transcript_path))).expanduser()
    issues: list[str] = []
    steps_checked = 0
    user_inputs = 0
    planner_responses = 0

    tst, terr = _safe_stat(tpath)
    if terr is not None:
        return {
            "valid": False,
            "path": str(tpath),
            "steps_checked": 0,
            "user_inputs": 0,
            "planner_responses": 0,
            "issues": [f"Cannot access transcript file {tpath}: {terr}"],
        }
    if tst is None or not stat.S_ISREG(tst.st_mode):
        return {
            "valid": False,
            "path": str(tpath),
            "steps_checked": 0,
            "user_inputs": 0,
            "planner_responses": 0,
            "issues": [f"Transcript file does not exist: {tpath}"],
        }

    try:
        raw_transcript = tpath.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "valid": False,
            "path": str(tpath),
            "steps_checked": 0,
            "user_inputs": 0,
            "planner_responses": 0,
            "issues": [f"Cannot read transcript file: {exc}"],
        }

    lines = raw_transcript[:-1].split("\n") if raw_transcript.endswith("\n") else raw_transcript.split("\n")
    for line_no, raw_line in enumerate(lines, start=1):
        line_clean = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        stripped = line_clean.strip(" \t")
        if not stripped:
            continue

        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            issues.append(f"line {line_no}: malformed JSON ({exc.msg})")
            continue

        if not isinstance(obj, dict):
            issues.append(f"line {line_no}: expected JSON object, got {type(obj).__name__}")
            continue

        steps_checked += 1
        step_type = obj.get("type")
        source = obj.get("source")
        created_at = obj.get("created_at")

        if not isinstance(step_type, str) or not step_type.strip():
            issues.append(f"line {line_no}: missing or non-string 'type'")
            continue

        if not isinstance(source, str) or not source.strip():
            issues.append(f"line {line_no}: missing or non-string 'source'")

        if created_at is not None and not _is_valid_iso_timestamp(created_at):
            issues.append(f"line {line_no}: invalid ISO-8601 'created_at' value {created_at!r}")

        if step_type == "USER_INPUT":
            if source != "USER_EXPLICIT":
                issues.append(
                    f"line {line_no}: USER_INPUT expected source 'USER_EXPLICIT', got {source!r}"
                )
            else:
                user_inputs += 1
            if not _is_valid_iso_timestamp(created_at):
                issues.append(f"line {line_no}: USER_INPUT missing valid 'created_at'")
            if "content" in obj and not isinstance(obj.get("content"), str):
                issues.append(f"line {line_no}: USER_INPUT 'content' must be a string")

        elif step_type == "PLANNER_RESPONSE":
            planner_responses += 1
            if not _is_valid_iso_timestamp(created_at):
                issues.append(f"line {line_no}: PLANNER_RESPONSE missing valid 'created_at'")

        if "tool_calls" in obj and obj["tool_calls"] is not None:
            tool_calls = obj["tool_calls"]
            if not isinstance(tool_calls, list):
                issues.append(
                    f"line {line_no}: 'tool_calls' must be an array, got {type(tool_calls).__name__}"
                )
            else:
                for idx, tc in enumerate(tool_calls):
                    if not isinstance(tc, dict):
                        issues.append(
                            f"line {line_no}: tool_calls[{idx}] must be an object, got {type(tc).__name__}"
                        )
                        continue
                    tc_name = tc.get("name")
                    if not isinstance(tc_name, str) or not tc_name.strip():
                        issues.append(f"line {line_no}: tool_calls[{idx}] missing non-empty string 'name'")
                    if "args" in tc and tc["args"] is not None and not isinstance(tc["args"], dict):
                        issues.append(
                            f"line {line_no}: tool_calls[{idx}].args must be an object, got {type(tc['args']).__name__}"
                        )

    if steps_checked == 0 and not issues:
        issues.append("Transcript contains zero step records")

    return {
        "valid": len(issues) == 0 and steps_checked > 0,
        "path": str(tpath),
        "steps_checked": steps_checked,
        "user_inputs": user_inputs,
        "planner_responses": planner_responses,
        "issues": issues,
    }


def _validate_cfg_semantics(target_cfg: NremConfig, source_label: str, issues: list[str]) -> bool:
    ok = True
    runner = str(getattr(target_cfg, "dream_runner", "") or "").strip().lower()
    if runner not in SUPPORTED_RUNNERS:
        issues.append(
            f"Unsupported dream_runner {target_cfg.dream_runner!r} in {source_label}; "
            f"expected one of {SUPPORTED_RUNNERS}"
        )
        ok = False
    elif runner == "custom" and not str(getattr(target_cfg, "dream_custom_cmd", "") or "").strip():
        issues.append(
            f"dream_runner is 'custom' in {source_label} without a non-empty 'dream_custom_cmd'"
        )
        ok = False

    raw_model = getattr(target_cfg, "dream_model", "")
    if not isinstance(raw_model, str):
        issues.append(
            f"dream_model must be a str in {source_label}, got {type(raw_model).__name__}"
        )
        ok = False
    elif "\x00" in raw_model:
        issues.append(f"dream_model contains null byte in {source_label}")
        ok = False
    elif raw_model != "" and not raw_model.strip():
        issues.append(f"dream_model must be empty or a non-empty string in {source_label}")
        ok = False
    else:
        stripped_model = raw_model.strip()
        if stripped_model:
            if any(ch.isspace() for ch in stripped_model):
                issues.append(
                    f"dream_model must not contain whitespace in {source_label} (got {raw_model!r})"
                )
                ok = False
            elif stripped_model.startswith("-"):
                issues.append(
                    f"dream_model must not start with '-' in {source_label} (got {raw_model!r})"
                )
                ok = False

    raw_patterns = getattr(target_cfg, "stop_exclude_patterns", ())
    if not isinstance(raw_patterns, (tuple, list)):
        issues.append(
            f"stop_exclude_patterns must be a list/tuple of strings in {source_label}, "
            f"got {type(raw_patterns).__name__}"
        )
        ok = False
    else:
        for idx, pat in enumerate(raw_patterns):
            if not isinstance(pat, str) or not pat.strip():
                issues.append(
                    f"stop_exclude_patterns[{idx}] must be a non-empty string in {source_label} "
                    f"(got {pat!r})"
                )
                ok = False
                continue
            if "\x00" in pat:
                issues.append(
                    f"stop_exclude_patterns[{idx}] contains null byte in {source_label}"
                )
                ok = False
                continue
            try:
                re.compile(pat)
            except re.error as exc:
                issues.append(
                    f"Invalid regex in stop_exclude_patterns[{idx}] ({pat!r}) in {source_label}: {exc}"
                )
                ok = False

    raw_recall_indicator = getattr(target_cfg, "recall_indicator", True)
    if not isinstance(raw_recall_indicator, bool):
        issues.append(
            f"recall_indicator must be a bool in {source_label}, "
            f"got {type(raw_recall_indicator).__name__}"
        )
        ok = False

    raw_dream_auto_archive_clean = getattr(target_cfg, "dream_auto_archive_clean", False)
    if not isinstance(raw_dream_auto_archive_clean, bool):
        issues.append(
            f"dream_auto_archive_clean must be a bool in {source_label}, "
            f"got {type(raw_dream_auto_archive_clean).__name__}"
        )
        ok = False

    if int(getattr(target_cfg, "max_lines", 150)) <= 0:
        issues.append(f"max_lines must be > 0 in {source_label} (got {target_cfg.max_lines})")
        ok = False
    if int(getattr(target_cfg, "ambient_top_k", 6)) < 0:
        issues.append(f"ambient_top_k must be >= 0 in {source_label} (got {target_cfg.ambient_top_k})")
        ok = False
    if int(getattr(target_cfg, "dream_lock_ttl_seconds", 3600)) <= 0:
        issues.append(
            f"dream_lock_ttl_seconds must be > 0 in {source_label} "
            f"(got {target_cfg.dream_lock_ttl_seconds})"
        )
        ok = False
    return ok


def _check_config_file(cfg: NremConfig, issues: list[str]) -> dict[str, Any]:
    config_path = cfg.config_path
    cfg_st, cfg_err = _safe_stat(config_path)
    if cfg_err is not None:
        issues.append(f"Cannot access config_path {config_path}: {cfg_err}")
        return {
            "path": str(config_path),
            "exists": False,
            "valid_json": False,
            "valid_schema": False,
            "error": str(cfg_err),
        }

    if cfg_st is None:
        valid_schema = _validate_cfg_semantics(cfg, "runtime config", issues)
        return {
            "path": str(config_path),
            "exists": False,
            "valid_json": True,
            "valid_schema": valid_schema,
        }

    if not stat.S_ISREG(cfg_st.st_mode):
        issues.append(f"config_path exists but is not a regular file: {config_path}")
        return {
            "path": str(config_path),
            "exists": True,
            "valid_json": False,
            "valid_schema": False,
        }

    try:
        raw = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        issues.append(f"Invalid config file {config_path}: {exc}")
        return {
            "path": str(config_path),
            "exists": True,
            "valid_json": False,
            "valid_schema": False,
        }

    if not isinstance(parsed, dict):
        issues.append(f"config_path root must be a JSON object: {config_path}")
        return {
            "path": str(config_path),
            "exists": True,
            "valid_json": False,
            "valid_schema": False,
        }

    for path_key in ("memory_dir", "state_dir"):
        if path_key not in parsed or parsed[path_key] is None:
            continue
        raw_val = parsed[path_key]
        if not isinstance(raw_val, str) or not raw_val.strip() or "\x00" in raw_val:
            issues.append(f"Invalid config schema in {config_path}: invalid '{path_key}' value {raw_val!r}")
            return {
                "path": str(config_path),
                "exists": True,
                "valid_json": True,
                "valid_schema": False,
            }
        expanded = os.path.expandvars(raw_val)
        user_expanded = os.path.expanduser(expanded)
        if not expanded.strip() or "$" in expanded or user_expanded.startswith("~"):
            issues.append(
                f"Invalid config schema in {config_path}: unexpanded token in '{path_key}' ({raw_val!r})"
            )
            return {
                "path": str(config_path),
                "exists": True,
                "valid_json": True,
                "valid_schema": False,
            }

    try:
        loaded_cfg = load_config(config_path=config_path)
    except ValueError as exc:
        issues.append(f"Invalid config schema in {config_path}: {exc}")
        return {
            "path": str(config_path),
            "exists": True,
            "valid_json": True,
            "valid_schema": False,
        }
    except OSError:
        # Filesystem/mount error on referenced paths will be diagnosed by state_dir / memory_dir checks.
        loaded_cfg = cfg

    valid_schema = _validate_cfg_semantics(loaded_cfg, str(config_path), issues)
    raw_file_model = parsed.get("dream_model")
    if isinstance(raw_file_model, str) and raw_file_model.strip():
        stripped_file_model = raw_file_model.strip()
        if any(ch.isspace() for ch in stripped_file_model) or stripped_file_model.startswith("-"):
            # Catch malformed file-level `dream_model` even when `NREM_DREAM_MODEL` overrides it at runtime.
            if stripped_file_model != getattr(loaded_cfg, "dream_model", ""):
                issues.append(
                    f"Invalid dream_model {raw_file_model!r} in {config_path}"
                )
                valid_schema = False
    raw_file_auto_archive = parsed.get("dream_auto_archive_clean")
    if raw_file_auto_archive is not None and not isinstance(raw_file_auto_archive, bool):
        issues.append(
            f"Invalid dream_auto_archive_clean {raw_file_auto_archive!r} in {config_path} (expected bool)"
        )
        valid_schema = False
    return {
        "path": str(config_path),
        "exists": True,
        "valid_json": True,
        "valid_schema": valid_schema,
    }


def _check_state_dir_and_db(cfg: NremConfig, issues: list[str]) -> tuple[dict[str, Any], bool]:
    st_stat, st_err = _safe_stat(cfg.state_dir)
    if st_err is not None:
        issues.append(f"Cannot access state_dir {cfg.state_dir}: {st_err}")
        return (
            {
                "path": str(cfg.state_dir),
                "exists": False,
                "mode": None,
                "mode_ok": False,
                "db_path": str(cfg.db_path),
                "db_exists": False,
                "db_integrity": f"error: {st_err}",
            },
            False,
        )

    if st_stat is None:
        ancestor, anc_err = _nearest_existing_ancestor(cfg.state_dir)
        if anc_err is not None:
            parent_ok = False
            issues.append(f"Cannot access state_dir ancestor {ancestor}: {anc_err}")
        else:
            anc_stat, _ = _safe_stat(ancestor)
            parent_ok = bool(
                anc_stat is not None
                and stat.S_ISDIR(anc_stat.st_mode)
                and _is_rwx_accessible(ancestor)
            )
            if not parent_ok:
                issues.append(f"state_dir parent directory is not read-write accessible: {ancestor}")
        return (
            {
                "path": str(cfg.state_dir),
                "exists": False,
                "mode": None,
                "mode_ok": parent_ok,
                "db_path": str(cfg.db_path),
                "db_exists": False,
                "db_integrity": "not-initialized",
            },
            False,
        )

    if not stat.S_ISDIR(st_stat.st_mode):
        issues.append(f"state_dir exists but is not a directory: {cfg.state_dir}")
        return (
            {
                "path": str(cfg.state_dir),
                "exists": True,
                "mode": None,
                "mode_ok": False,
                "db_path": str(cfg.db_path),
                "db_exists": False,
                "db_integrity": "unavailable",
            },
            False,
        )

    mode = stat.S_IMODE(st_stat.st_mode)
    mode_str = f"{mode:04o}"
    mode_ok = mode == 0o700
    if not mode_ok:
        issues.append(f"state_dir permissions are {mode_str} (expected 0700): {cfg.state_dir}")

    if not _is_rwx_accessible(cfg.state_dir):
        issues.append(f"state_dir is not read-write accessible: {cfg.state_dir}")

    db_stat, db_err = _safe_stat(cfg.db_path)
    if db_err is not None:
        issues.append(f"Cannot access db_path {cfg.db_path}: {db_err}")
        return (
            {
                "path": str(cfg.state_dir),
                "exists": True,
                "mode": mode_str,
                "mode_ok": mode_ok,
                "db_path": str(cfg.db_path),
                "db_exists": False,
                "db_integrity": f"error: {db_err}",
            },
            False,
        )

    if db_stat is None:
        return (
            {
                "path": str(cfg.state_dir),
                "exists": True,
                "mode": mode_str,
                "mode_ok": mode_ok,
                "db_path": str(cfg.db_path),
                "db_exists": False,
                "db_integrity": "not-initialized",
            },
            False,
        )

    if not stat.S_ISREG(db_stat.st_mode):
        issues.append(f"db_path exists but is not a regular file: {cfg.db_path}")
        return (
            {
                "path": str(cfg.state_dir),
                "exists": True,
                "mode": mode_str,
                "mode_ok": mode_ok,
                "db_path": str(cfg.db_path),
                "db_exists": True,
                "db_integrity": "invalid-file",
            },
            False,
        )

    db_integrity = "unknown"
    has_cached_rows = False
    conn: sqlite3.Connection | None = None
    try:
        db_uri = f"file:{urllib.request.pathname2url(str(cfg.db_path))}?mode=ro"
        conn = sqlite3.connect(db_uri, uri=True, timeout=5.0)
        rows = conn.execute("PRAGMA integrity_check;").fetchall()
        messages = [str(r[0]) for r in rows]
        if messages == ["ok"]:
            db_integrity = "ok"
        else:
            db_integrity = "; ".join(messages)
            issues.append(f"SQLite integrity_check failed for {cfg.db_path}: {db_integrity}")
        try:
            row = conn.execute("SELECT 1 FROM memories LIMIT 1;").fetchone()
            has_cached_rows = row is not None
        except sqlite3.Error:
            has_cached_rows = False
    except (sqlite3.Error, OSError) as exc:
        db_integrity = f"error: {exc}"
        issues.append(f"SQLite error on {cfg.db_path}: {exc}")
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass

    return (
        {
            "path": str(cfg.state_dir),
            "exists": True,
            "mode": mode_str,
            "mode_ok": mode_ok,
            "db_path": str(cfg.db_path),
            "db_exists": True,
            "db_integrity": db_integrity,
        },
        has_cached_rows,
    )


def _check_memory_dir_and_corpus(
    cfg: NremConfig,
    issues: list[str],
    *,
    has_cached_rows: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    mem_lst, mem_err = _safe_lstat(cfg.memory_dir)
    if mem_err is not None:
        issues.append(f"Cannot access memory_dir {cfg.memory_dir}: {mem_err}")
        return (
            {
                "path": str(cfg.memory_dir),
                "exists": False,
                "rw_ok": False,
                "healthy": False,
                "error": str(mem_err),
            },
            _empty_corpus_info(),
        )

    if mem_lst is None:
        if has_cached_rows:
            issues.append(
                f"memory_dir is missing while local SQLite index caches memories "
                f"(unmounted or disconnected filesystem): {cfg.memory_dir}"
            )
            return (
                {
                    "path": str(cfg.memory_dir),
                    "exists": False,
                    "rw_ok": False,
                    "healthy": False,
                    "unmounted": True,
                },
                _empty_corpus_info(),
            )

        ancestor, anc_err = _nearest_existing_ancestor(cfg.memory_dir)
        if anc_err is not None:
            rw_ok = False
            issues.append(f"Cannot access memory_dir ancestor {ancestor}: {anc_err}")
        else:
            anc_st, _ = _safe_stat(ancestor)
            rw_ok = bool(
                anc_st is not None
                and stat.S_ISDIR(anc_st.st_mode)
                and _is_rwx_accessible(ancestor)
            )
            if not rw_ok:
                issues.append(f"memory_dir parent directory is not read-write accessible: {ancestor}")
        return (
            {
                "path": str(cfg.memory_dir),
                "exists": False,
                "rw_ok": rw_ok,
                "healthy": rw_ok,
            },
            _empty_corpus_info(),
        )

    if stat.S_ISLNK(mem_lst.st_mode):
        issues.append(f"memory_dir must not be a symlink: {cfg.memory_dir}")
        return (
            {
                "path": str(cfg.memory_dir),
                "exists": True,
                "rw_ok": False,
                "healthy": False,
            },
            _empty_corpus_info(),
        )

    if not stat.S_ISDIR(mem_lst.st_mode):
        issues.append(f"memory_dir exists but is not a directory: {cfg.memory_dir}")
        return (
            {
                "path": str(cfg.memory_dir),
                "exists": True,
                "rw_ok": False,
                "healthy": False,
            },
            _empty_corpus_info(),
        )

    rw_ok = _is_rwx_accessible(cfg.memory_dir)
    mem_healthy = rw_ok
    has_corpus_subdirs = False
    if not rw_ok:
        issues.append(f"memory_dir is not read-write accessible: {cfg.memory_dir}")

    for sub_name in WRITABLE_SUBDIRS:
        sub_dir = cfg.memory_dir / sub_name
        sub_lst, sub_err = _safe_lstat(sub_dir)
        if sub_err is not None:
            rw_ok = False
            mem_healthy = False
            issues.append(f"Cannot access memory_dir/{sub_name} ({sub_dir}): {sub_err}")
            continue
        if sub_lst is None:
            continue
        if stat.S_ISLNK(sub_lst.st_mode):
            rw_ok = False
            mem_healthy = False
            issues.append(f"Symlink not allowed in memory corpus: {sub_name}")
            continue
        if stat.S_ISDIR(sub_lst.st_mode):
            has_corpus_subdirs = True
            if rw_ok and not _is_rwx_accessible(sub_dir):
                rw_ok = False
                mem_healthy = False
                issues.append(f"memory_dir/{sub_name} is not read-write accessible: {sub_dir}")

    missing_description: list[str] = []
    stray_files: list[str] = []
    over_max_lines: list[dict[str, Any]] = []
    secret_matches: list[dict[str, str]] = []
    unresolved_conv_tags: list[dict[str, Any]] = []
    conv_tag_drift: list[dict[str, Any]] = []
    total_files = 0
    walk_io_error = False

    try:
        mem_root_resolved = cfg.memory_dir.resolve()
    except OSError as exc:
        issues.append(f"Cannot resolve memory_dir {cfg.memory_dir}: {exc}")
        return (
            {
                "path": str(cfg.memory_dir),
                "exists": True,
                "rw_ok": False,
                "healthy": False,
                "error": str(exc),
            },
            _empty_corpus_info(),
        )

    def _on_walk_error(err: OSError) -> None:
        nonlocal walk_io_error, mem_healthy
        walk_io_error = True
        mem_healthy = False
        target_name = getattr(err, "filename", None) or str(cfg.memory_dir)
        issues.append(f"Cannot traverse corpus directory {target_name}: {err}")

    discovered_md: list[tuple[str, Path, os.stat_result]] = []
    try:
        for root_str, dirs, files in os.walk(
            cfg.memory_dir,
            followlinks=False,
            onerror=_on_walk_error,
        ):
            root_path = Path(root_str)
            kept_dirs: list[str] = []
            for dname in sorted(dirs):
                if dname.startswith("."):
                    continue
                dpath = root_path / dname
                dlst, derr = _safe_lstat(dpath)
                if derr is not None:
                    walk_io_error = True
                    mem_healthy = False
                    issues.append(f"Cannot access corpus directory {dpath}: {derr}")
                    continue
                if dlst is None:
                    continue
                if stat.S_ISLNK(dlst.st_mode):
                    try:
                        rel_dir = dpath.relative_to(cfg.memory_dir).as_posix()
                    except ValueError:
                        rel_dir = dname
                    mem_healthy = False
                    issues.append(f"Symlink not allowed in memory corpus: {rel_dir}")
                    continue
                if stat.S_ISDIR(dlst.st_mode):
                    kept_dirs.append(dname)
            dirs[:] = kept_dirs

            for fname in sorted(files):
                if fname.startswith(".") or not fname.endswith(".md") or fname == ".md":
                    continue
                md_path = root_path / fname
                try:
                    rel = md_path.relative_to(cfg.memory_dir)
                except ValueError:
                    continue
                if any(part.startswith(".") for part in rel.parts):
                    continue
                rel_posix = rel.as_posix()
                flst, ferr = _safe_lstat(md_path)
                if ferr is not None:
                    walk_io_error = True
                    mem_healthy = False
                    issues.append(f"Cannot stat corpus file {rel_posix}: {ferr}")
                    continue
                if flst is None:
                    continue
                discovered_md.append((rel_posix, md_path, flst))
    except OSError as exc:
        walk_io_error = True
        mem_healthy = False
        issues.append(f"Cannot walk memory_dir {cfg.memory_dir}: {exc}")

    for rel_posix, md_path, flst in sorted(discovered_md, key=lambda item: item[0]):
        if stat.S_ISLNK(flst.st_mode):
            issues.append(f"Symlink not allowed in memory corpus: {rel_posix}")
            continue
        if not stat.S_ISREG(flst.st_mode):
            continue

        try:
            md_path.resolve().relative_to(mem_root_resolved)
        except (OSError, ValueError):
            issues.append(f"Corpus file resolves outside memory_dir: {rel_posix}")
            continue

        total_files += 1
        rel_parts = Path(rel_posix).parts
        if len(rel_parts) < 2 or rel_parts[0] not in WRITABLE_SUBDIRS:
            stray_files.append(rel_posix)
            issues.append(
                f"Stray Markdown file outside {', '.join(f'{d}/' for d in WRITABLE_SUBDIRS)}: {rel_posix}"
            )

        try:
            raw_text = md_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            mem_healthy = False
            issues.append(f"Cannot read corpus file {rel_posix}: {exc}")
            continue

        matched_secret = scan_for_secrets(raw_text)
        if matched_secret:
            secret_matches.append({"rel_path": rel_posix, "pattern": matched_secret})
            issues.append(f"Secret pattern '{matched_secret}' detected in corpus file: {rel_posix}")

        line_count = len(raw_text.splitlines())
        if line_count > cfg.max_lines:
            over_max_lines.append({"rel_path": rel_posix, "lines": line_count})
            issues.append(
                f"Corpus file exceeds max_lines ({line_count} > {cfg.max_lines}): {rel_posix}"
            )

        # Validate frontmatter & structural rules with `validate_memory_content` parity.
        effective_cap = max(cfg.max_lines, line_count, 1)
        try:
            validate_memory_content(raw_text, max_lines=effective_cap)
        except SecretDetectedError:
            # Already recorded above; still verify frontmatter structure on the header lines.
            meta, _ = parse_frontmatter(raw_text)
            desc = meta.get("description", "").strip()
            if not desc or "\n" in desc or "\r" in desc:
                missing_description.append(rel_posix)
                issues.append(f"Corpus file missing single-line 'description' frontmatter: {rel_posix}")
        except (ValidationError, StoreError) as exc:
            missing_description.append(rel_posix)
            issues.append(f"Corpus validation failed for {rel_posix}: {exc}")

        file_unresolved, file_drift = _audit_corpus_conv_tags(raw_text, rel_posix)
        for item in file_unresolved:
            unresolved_conv_tags.append(item)
            issues.append(
                f"Unresolved provenance placeholder '{item['tag']}' in corpus file "
                f"{item['rel_path']}:{item['line']}"
            )
        for item in file_drift:
            conv_tag_drift.append(item)
            issues.append(
                f"Provenance tag format drift '{item['tag']}' ({item['reason']}) in corpus file "
                f"{item['rel_path']}:{item['line']}"
            )

    unmounted_bare = False
    if has_cached_rows and not has_corpus_subdirs and total_files == 0 and not walk_io_error:
        unmounted_bare = True
        rw_ok = False
        mem_healthy = False
        issues.append(
            f"memory_dir appears to be an unmounted bare mountpoint "
            f"(missing topics/ and projects/ with 0 Markdown files while local SQLite index caches memories): "
            f"{cfg.memory_dir}"
        )

    mem_info: dict[str, Any] = {
        "path": str(cfg.memory_dir),
        "exists": True,
        "rw_ok": rw_ok,
        "healthy": mem_healthy,
    }
    if unmounted_bare:
        mem_info["unmounted"] = True

    corpus_info = {
        "total_files": total_files,
        "missing_description": missing_description,
        "stray_files": stray_files,
        "over_max_lines": over_max_lines,
        "secret_matches": secret_matches,
        "unresolved_conv_tags": unresolved_conv_tags,
        "conv_tag_drift": conv_tag_drift,
        "git_enabled": _safe_exists(cfg.memory_dir / ".git"),
        "dream_locked": _safe_exists(cfg.memory_dir / ".dream.lock"),
    }
    return mem_info, corpus_info


_DEFAULT_HOOK_PROBE_TIMEOUT_SECONDS = 5.0
_MIN_HOOK_PROBE_TIMEOUT_SECONDS = 0.05
_MAX_HOOK_PROBE_TIMEOUT_SECONDS = 10.0


def _build_synthetic_secret_probe_value() -> str:
    """Build a synthetic token at runtime so static source scans stay clean."""
    return "ghp" + "_" + ("a" * 36)


def _resolve_antigravity_plugin_dir(
    antigravity_plugin_dir: Path | str | None,
    issues: list[str],
) -> tuple[Path | None, bool]:
    """Resolve the installed Antigravity plugin directory lexically without mutating disk.

    Returns `(path_or_none, ok)`. When `ok` is False, an actionable issue was recorded.
    """
    explicit_source: str | None = None
    raw_value: str | None = None

    if antigravity_plugin_dir is not None:
        explicit_source = "antigravity_plugin_dir"
        raw_value = str(antigravity_plugin_dir).strip()
    else:
        env_val = os.environ.get("NREM_AGY_PLUGIN_DIR", "").strip()
        if env_val:
            explicit_source = "NREM_AGY_PLUGIN_DIR"
            raw_value = env_val

    if explicit_source is not None:
        if not raw_value:
            return None, True
        if "\x00" in raw_value:
            issues.append(
                f"Invalid {explicit_source}: path contains null byte "
                "(Antigravity 1.5.25+ fails open if PreToolUse hooks cannot be located)."
            )
            return None, False
        expanded = os.path.expandvars(raw_value)
        user_expanded = os.path.expanduser(expanded)
        if not expanded.strip() or "$" in expanded or user_expanded.startswith("~"):
            issues.append(
                f"Invalid {explicit_source}: unexpanded path token {raw_value!r} "
                "(Antigravity 1.5.25+ fails open if PreToolUse hooks cannot be located)."
            )
            return None, False
        return Path(os.path.abspath(user_expanded)), True

    default_expanded = os.path.expanduser("~/.gemini/config/plugins/nrem")
    if not default_expanded.strip() or default_expanded.startswith("~") or "\x00" in default_expanded:
        return None, True
    return Path(os.path.abspath(default_expanded)), True


def _resolve_hook_command(
    plugin_dir: Path,
    raw_command: str,
) -> tuple[Path | None, list[str] | None, str | None]:
    """Parse a `hooks.json` command string into `(binary_path, argv, error_message)`."""
    try:
        argv = shlex.split(raw_command)
    except ValueError as exc:
        return None, None, f"malformed shell syntax ({exc})"
    if not argv:
        return None, None, "empty command string"

    exe = argv[0]
    if "\x00" in exe:
        return None, None, "command contains null byte"

    exe_expanded = os.path.expanduser(os.path.expandvars(exe))
    if not exe_expanded.strip() or "$" in exe_expanded or exe_expanded.startswith("~"):
        return None, None, f"unexpanded path token in command ({exe!r})"

    if "/" in exe_expanded or (os.sep != "/" and os.sep in exe_expanded):
        if os.path.isabs(exe_expanded):
            hook_bin = Path(os.path.abspath(exe_expanded))
        else:
            hook_bin = Path(os.path.abspath(os.path.join(str(plugin_dir), exe_expanded)))
        return hook_bin, [str(hook_bin), *argv[1:]], None

    local_cand = Path(os.path.abspath(os.path.join(str(plugin_dir), exe_expanded)))
    local_st, _ = _safe_stat(local_cand)
    if local_st is not None:
        return local_cand, [str(local_cand), *argv[1:]], None

    found = shutil.which(exe_expanded)
    if found:
        found_path = Path(found)
        return found_path, [str(found_path), *argv[1:]], None

    return local_cand, [str(local_cand), *argv[1:]], None


def _inspect_hooks_json(
    hooks_path: Path,
    plugin_dir: Path,
    issues: list[str],
) -> tuple[dict[str, Any], Path | None, list[str] | None, float | int | None, bool, str | None]:
    """Inspect `hooks.json` if present and return `(info, hook_bin, argv, timeout, ok, summary)`."""
    st, err = _safe_stat(hooks_path)
    if err is not None:
        issues.append(
            f"Cannot access Antigravity hooks.json {hooks_path}: {err} "
            "(silent fail-open risk under Antigravity 1.5.25+)."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": None,
                "command": None,
                "timeout": None,
                "error": str(err),
            },
            None,
            None,
            None,
            False,
            "unreadable hooks.json",
        )

    if st is None:
        return (
            {
                "path": str(hooks_path),
                "exists": False,
                "valid": True,
                "enabled": None,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            True,
            None,
        )

    if not stat.S_ISREG(st.st_mode):
        issues.append(
            f"Antigravity hooks.json exists but is not a regular file: {hooks_path} "
            "(silent fail-open risk under Antigravity 1.5.25+)."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": None,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            False,
            "invalid hooks.json",
        )

    try:
        raw_text = hooks_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        issues.append(
            f"Invalid Antigravity hooks.json ({hooks_path}): {exc} — "
            "Antigravity 1.5.25+ fails open when hook configuration cannot be parsed, "
            "silently bypassing Zero-Secrets and path-containment protection."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": None,
                "command": None,
                "timeout": None,
                "error": str(exc),
            },
            None,
            None,
            None,
            False,
            "invalid hooks.json",
        )

    if not isinstance(parsed, dict):
        issues.append(
            f"Invalid Antigravity hooks.json ({hooks_path}): root must be a JSON object — "
            "Antigravity 1.5.25+ fails open on malformed hook configuration."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": None,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            False,
            "invalid hooks.json",
        )

    group: dict[str, Any] | None = None
    if isinstance(parsed.get("nrem-memory"), dict):
        group = parsed["nrem-memory"]
    else:
        for val in parsed.values():
            if isinstance(val, dict) and "PreToolUse" in val:
                group = val
                break

    if group is None:
        issues.append(
            f"Antigravity hooks.json ({hooks_path}) is missing a 'PreToolUse' hook group — "
            "Antigravity 1.5.25+ fails open without PreToolUse hooks."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": None,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            False,
            "missing PreToolUse in hooks.json",
        )

    valid = True
    summary: str | None = None

    raw_enabled = group.get("enabled", True)
    enabled_val: bool | None = None
    if isinstance(raw_enabled, bool):
        enabled_val = raw_enabled
        if not raw_enabled:
            issues.append(
                f"Antigravity PreToolUse hook group is disabled in {hooks_path} ('enabled': false) — "
                "Zero-Secrets and path-containment protection are inactive (silent fail-open risk "
                "under Antigravity 1.5.25+)."
            )
            valid = False
            summary = "PreToolUse disabled in hooks.json"
    else:
        issues.append(
            f"Antigravity hooks.json ({hooks_path}) has invalid non-boolean 'enabled' value "
            f"{raw_enabled!r} (silent fail-open risk under Antigravity 1.5.25+)."
        )
        valid = False
        summary = "invalid hooks.json"

    pre_entries = group.get("PreToolUse")
    if not isinstance(pre_entries, list) or not pre_entries:
        issues.append(
            f"Antigravity hooks.json ({hooks_path}) is missing a non-empty 'PreToolUse' list — "
            "Antigravity 1.5.25+ fails open without PreToolUse protection."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": enabled_val,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            False,
            "missing PreToolUse handler",
        )

    handlers: list[dict[str, Any]] = []
    for entry in pre_entries:
        if not isinstance(entry, dict):
            continue
        nested = entry.get("hooks")
        if isinstance(nested, list):
            for sub in nested:
                if isinstance(sub, dict):
                    handlers.append(sub)
        elif "command" in entry or entry.get("type") == "command":
            handlers.append(entry)

    selected_handler: dict[str, Any] | None = None
    for handler in handlers:
        h_type = handler.get("type", "command")
        h_cmd = handler.get("command")
        if h_type == "command" and isinstance(h_cmd, str) and h_cmd.strip():
            selected_handler = handler
            break

    if selected_handler is None:
        issues.append(
            f"Antigravity hooks.json ({hooks_path}) has no valid PreToolUse command handler — "
            "Antigravity 1.5.25+ fails open without a valid PreToolUse command."
        )
        return (
            {
                "path": str(hooks_path),
                "exists": True,
                "valid": False,
                "enabled": enabled_val,
                "command": None,
                "timeout": None,
            },
            None,
            None,
            None,
            False,
            "missing PreToolUse command",
        )

    raw_command = str(selected_handler["command"]).strip()
    hook_bin, cmd_argv, cmd_err = _resolve_hook_command(plugin_dir, raw_command)
    if cmd_err is not None or hook_bin is None or cmd_argv is None:
        issues.append(
            f"Invalid PreToolUse command in {hooks_path}: {cmd_err} — "
            "Antigravity 1.5.25+ fails open on hook execution errors."
        )
        valid = False
        summary = summary or "invalid PreToolUse command"

    configured_timeout: float | int | None = None
    if "timeout" in selected_handler:
        raw_timeout = selected_handler["timeout"]
        if (
            isinstance(raw_timeout, bool)
            or not isinstance(raw_timeout, (int, float))
            or not math.isfinite(float(raw_timeout))
            or float(raw_timeout) <= 0
        ):
            issues.append(
                f"Invalid PreToolUse timeout {raw_timeout!r} in {hooks_path} (expected positive number) — "
                "Antigravity 1.5.25+ fails open on hook timeout or configuration errors."
            )
            valid = False
            summary = summary or "invalid PreToolUse timeout"
        else:
            configured_timeout = raw_timeout

    return (
        {
            "path": str(hooks_path),
            "exists": True,
            "valid": valid,
            "enabled": enabled_val,
            "command": raw_command,
            "timeout": configured_timeout,
        },
        hook_bin,
        cmd_argv,
        configured_timeout,
        valid,
        summary,
    )


def _build_isolated_probe_env(
    *,
    plugin_dir: Path,
    probe_root: Path,
    probe_home: Path,
    probe_config_path: Path,
    probe_memory_dir: Path,
    probe_state_dir: Path,
) -> dict[str, str]:
    """Construct an isolated subprocess environment that cannot touch live nrem state or corpus."""
    env = {
        key: val
        for key, val in os.environ.items()
        if not key.startswith("NREM_") and key not in ("PYTHONPATH", "PLUGIN_ROOT")
    }
    if os.environ.get("NREM_FORCE_VENDOR") == "1":
        env["NREM_FORCE_VENDOR"] = "1"
    env.update(
        {
            "HOME": str(probe_home),
            "XDG_CONFIG_HOME": str(probe_root / "xdg_config"),
            "XDG_STATE_HOME": str(probe_root / "xdg_state"),
            "XDG_DATA_HOME": str(probe_root / "xdg_data"),
            "NREM_CONFIG": str(probe_config_path),
            "NREM_MEMORY_DIR": str(probe_memory_dir),
            "NREM_STATE_DIR": str(probe_state_dir),
            "NREM_AGY_PLUGIN_DIR": str(plugin_dir),
            "PLUGIN_ROOT": str(plugin_dir),
        }
    )
    return env


def _run_single_pre_tool_use_probe(
    *,
    probe_name: str,
    cmd_argv: list[str],
    payload: dict[str, Any],
    env: dict[str, str],
    cwd: Path,
    timeout_seconds: float,
    issues: list[str],
) -> dict[str, Any]:
    """Execute one synthetic `PreToolUse` probe and verify exit 0 + JSON `decision == 'deny'`."""
    stdin_payload = json.dumps(payload)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd_argv,
            input=stdin_payload,
            capture_output=True,
            text=True,
            env=env,
            cwd=str(cwd),
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' timed out after {timeout_seconds:g}s "
            f"({latency_ms} ms) — Antigravity 1.5.25+ fails open on hook timeouts, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "ok": False,
            "status": "timeout",
            "returncode": None,
            "decision": None,
            "latency_ms": latency_ms,
            "error": f"timed out after {timeout_seconds:g}s",
        }
    except OSError as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' failed to execute {cmd_argv[0]}: {exc} — "
            "Antigravity 1.5.25+ fails open on hook execution errors, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "ok": False,
            "status": "exec-error",
            "returncode": None,
            "decision": None,
            "latency_ms": latency_ms,
            "error": str(exc),
        }

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    stderr_snippet = (proc.stderr or "").strip()[:300]

    if proc.returncode != 0:
        err_suffix = f" ({stderr_snippet})" if stderr_snippet else ""
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' exited with code {proc.returncode}{err_suffix} — "
            "Antigravity 1.5.25+ fails open on non-zero hook exits, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        res: dict[str, Any] = {
            "ok": False,
            "status": "nonzero-exit",
            "returncode": proc.returncode,
            "decision": None,
            "latency_ms": latency_ms,
        }
        if stderr_snippet:
            res["stderr"] = stderr_snippet
        return res

    stdout_text = (proc.stdout or "").strip()
    try:
        parsed = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' emitted invalid JSON on stdout ({exc.msg}) — "
            "Antigravity 1.5.25+ fails open on unparseable hook output, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "ok": False,
            "status": "invalid-json",
            "returncode": 0,
            "decision": None,
            "latency_ms": latency_ms,
            "error": exc.msg,
        }

    if not isinstance(parsed, dict):
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' emitted JSON {type(parsed).__name__} instead of object — "
            "Antigravity 1.5.25+ fails open on invalid hook output, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "ok": False,
            "status": "invalid-json",
            "returncode": 0,
            "decision": None,
            "latency_ms": latency_ms,
            "error": f"expected JSON object, got {type(parsed).__name__}",
        }

    decision = parsed.get("decision")
    reason = parsed.get("reason")
    if decision != "deny":
        issues.append(
            f"Antigravity PreToolUse probe '{probe_name}' returned decision={decision!r} (expected 'deny') — "
            "Zero-Secrets or path-containment guard failed open under Antigravity 1.5.25+."
        )
        res = {
            "ok": False,
            "status": "unexpected-decision",
            "returncode": 0,
            "decision": decision,
            "latency_ms": latency_ms,
        }
        if isinstance(reason, str) and reason:
            res["reason"] = reason
        return res

    res = {
        "ok": True,
        "status": "ok",
        "returncode": 0,
        "decision": "deny",
        "latency_ms": latency_ms,
    }
    if isinstance(reason, str) and reason:
        res["reason"] = reason
    return res


def _check_antigravity_pre_tool_use(
    issues: list[str],
    *,
    antigravity_plugin_dir: Path | str | None = None,
    timeout_override: float | None = None,
) -> dict[str, Any]:
    """Run a read-only `PreToolUse` smoke probe against an installed Antigravity nrem plugin."""
    if timeout_override is not None:
        if (
            isinstance(timeout_override, bool)
            or not isinstance(timeout_override, (int, float))
            or not math.isfinite(float(timeout_override))
            or float(timeout_override) <= 0
        ):
            raise ValueError(f"hook_probe_timeout must be a positive finite number, got {timeout_override!r}")

    plugin_dir, dir_ok = _resolve_antigravity_plugin_dir(antigravity_plugin_dir, issues)
    if not dir_ok:
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(antigravity_plugin_dir or os.environ.get("NREM_AGY_PLUGIN_DIR", "")),
            "latency_ms": None,
            "summary": "invalid plugin path",
        }
    if plugin_dir is None:
        return {
            "installed": False,
            "status": "not-installed",
            "plugin_dir": None,
        }

    p_lst, p_lerr = _safe_lstat(plugin_dir)
    if p_lerr is not None:
        issues.append(
            f"Cannot access Antigravity plugin directory {plugin_dir}: {p_lerr} "
            "(silent fail-open risk under Antigravity 1.5.25+)."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "latency_ms": None,
            "summary": "inaccessible plugin dir",
        }
    if p_lst is None:
        return {
            "installed": False,
            "status": "not-installed",
            "plugin_dir": str(plugin_dir),
        }

    p_st, p_err = _safe_stat(plugin_dir)
    if p_err is not None:
        issues.append(
            f"Cannot access Antigravity plugin directory target {plugin_dir}: {p_err} "
            "(silent fail-open risk under Antigravity 1.5.25+)."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "latency_ms": None,
            "summary": "inaccessible plugin dir",
        }
    if p_st is None:
        issues.append(
            f"Antigravity plugin path {plugin_dir} is a broken symlink — "
            "Antigravity 1.5.25+ fails open when hook binaries are missing, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "latency_ms": None,
            "summary": "broken plugin symlink",
        }
    if not stat.S_ISDIR(p_st.st_mode):
        issues.append(
            f"Antigravity plugin path exists but is not a directory: {plugin_dir} "
            "(silent fail-open risk under Antigravity 1.5.25+)."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "latency_ms": None,
            "summary": "plugin path is not a directory",
        }

    hooks_path = plugin_dir / "hooks.json"
    plugin_json_path = plugin_dir / "plugin.json"
    default_hook_bin = plugin_dir / "bin" / "nrem-hook"

    hooks_lst, hooks_lerr = _safe_lstat(hooks_path)
    pjson_lst, pjson_lerr = _safe_lstat(plugin_json_path)
    hbin_lst, hbin_lerr = _safe_lstat(default_hook_bin)

    if (
        hooks_lst is None
        and hooks_lerr is None
        and pjson_lst is None
        and pjson_lerr is None
        and hbin_lst is None
        and hbin_lerr is None
    ):
        return {
            "installed": False,
            "status": "not-installed",
            "plugin_dir": str(plugin_dir),
        }

    hooks_info, parsed_bin, parsed_argv, configured_timeout, hooks_ok, hooks_summary = _inspect_hooks_json(
        hooks_path,
        plugin_dir,
        issues,
    )

    hook_bin = parsed_bin if parsed_bin is not None else default_hook_bin
    cmd_argv = parsed_argv if parsed_argv is not None else [str(default_hook_bin), "pre-tool-use"]

    if timeout_override is not None:
        effective_timeout = float(timeout_override)
    elif configured_timeout is not None:
        effective_timeout = min(
            max(float(configured_timeout), _MIN_HOOK_PROBE_TIMEOUT_SECONDS),
            _MAX_HOOK_PROBE_TIMEOUT_SECONDS,
        )
    else:
        effective_timeout = _DEFAULT_HOOK_PROBE_TIMEOUT_SECONDS

    bin_st, bin_err = _safe_stat(hook_bin)
    if bin_err is not None:
        issues.append(
            f"Cannot access Antigravity PreToolUse hook binary {hook_bin}: {bin_err} — "
            "Antigravity 1.5.25+ fails open on hook execution errors, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "hook_bin": str(hook_bin),
            "executable": False,
            "hooks_json": hooks_info,
            "timeout_seconds": effective_timeout,
            "latency_ms": None,
            "probes": {},
            "summary": "hook binary inaccessible",
        }
    if bin_st is None:
        issues.append(
            f"Missing Antigravity PreToolUse hook binary {hook_bin} — "
            "Antigravity 1.5.25+ fails open on missing hook binaries, silently bypassing "
            "Zero-Secrets and path-containment protection. Reinstall with "
            "'nrem install --upgrade antigravity'."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "hook_bin": str(hook_bin),
            "executable": False,
            "hooks_json": hooks_info,
            "timeout_seconds": effective_timeout,
            "latency_ms": None,
            "probes": {},
            "summary": "missing hook binary",
        }
    if not stat.S_ISREG(bin_st.st_mode):
        issues.append(
            f"Antigravity PreToolUse hook binary is not a regular file: {hook_bin} — "
            "Antigravity 1.5.25+ fails open on hook execution errors, silently bypassing "
            "Zero-Secrets and path-containment protection."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "hook_bin": str(hook_bin),
            "executable": False,
            "hooks_json": hooks_info,
            "timeout_seconds": effective_timeout,
            "latency_ms": None,
            "probes": {},
            "summary": "hook binary not a regular file",
        }

    bin_mode = stat.S_IMODE(bin_st.st_mode)
    is_exec = bool(bin_mode & 0o111) and os.access(hook_bin, os.X_OK)
    if not is_exec:
        issues.append(
            f"Antigravity PreToolUse hook binary is not executable ({bin_mode:04o}): {hook_bin} — "
            "Antigravity 1.5.25+ fails open on hook execution errors, silently bypassing "
            f"Zero-Secrets and path-containment protection. Run 'chmod +x {hook_bin}' or "
            "'nrem install --upgrade antigravity'."
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "hook_bin": str(hook_bin),
            "executable": False,
            "hooks_json": hooks_info,
            "timeout_seconds": effective_timeout,
            "latency_ms": None,
            "probes": {},
            "summary": f"non-executable binary ({bin_mode:04o})",
        }

    tmp_dir_str: str | None = None
    try:
        tmp_dir_str = tempfile.mkdtemp(prefix="nrem-doctor-probe-")
    except OSError as exc:
        issues.append(
            f"Cannot create isolated temporary sandbox for Antigravity PreToolUse probe: {exc}"
        )
        return {
            "installed": True,
            "status": "failed",
            "healthy": False,
            "plugin_dir": str(plugin_dir),
            "hook_bin": str(hook_bin),
            "executable": True,
            "hooks_json": hooks_info,
            "timeout_seconds": effective_timeout,
            "latency_ms": None,
            "probes": {},
            "summary": "sandbox creation failed",
        }

    probes: dict[str, dict[str, Any]] = {}
    try:
        try:
            tmp_root = Path(tmp_dir_str)
            probe_home = tmp_root / "home"
            probe_home.mkdir(mode=0o700)
            probe_state_dir = tmp_root / "state"
            probe_state_dir.mkdir(mode=0o700)
            probe_memory_dir = tmp_root / "memory"
            (probe_memory_dir / "topics").mkdir(parents=True, mode=0o700)
            (probe_memory_dir / "projects").mkdir(parents=True, mode=0o700)
            probe_workspace = tmp_root / "workspace"
            probe_workspace.mkdir(mode=0o700)
            probe_config_path = tmp_root / "config.json"
            probe_config_path.write_text(
                json.dumps(
                    {
                        "memory_dir": str(probe_memory_dir),
                        "state_dir": str(probe_state_dir),
                    }
                ),
                encoding="utf-8",
            )
        except OSError as exc:
            issues.append(
                f"Cannot prepare isolated temporary sandbox for Antigravity PreToolUse probe: {exc}"
            )
            return {
                "installed": True,
                "status": "failed",
                "healthy": False,
                "plugin_dir": str(plugin_dir),
                "hook_bin": str(hook_bin),
                "executable": True,
                "hooks_json": hooks_info,
                "timeout_seconds": effective_timeout,
                "latency_ms": None,
                "probes": {},
                "summary": "sandbox setup failed",
            }
        probe_env = _build_isolated_probe_env(
            plugin_dir=plugin_dir,
            probe_root=tmp_root,
            probe_home=probe_home,
            probe_config_path=probe_config_path,
            probe_memory_dir=probe_memory_dir,
            probe_state_dir=probe_state_dir,
        )

        synthetic_value = _build_synthetic_secret_probe_value()
        probe_specs = (
            (
                "zero_secrets",
                {
                    "conversationId": "nrem-doctor-probe-secret",
                    "cwd": str(probe_workspace),
                    "workspacePaths": [str(probe_workspace)],
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(probe_memory_dir / "topics" / "doctor-probe.md"),
                            "Content": (
                                "---\n"
                                "description: Synthetic read-only doctor smoke probe.\n"
                                "---\n\n"
                                "# Doctor Probe\n"
                                f"- Synthetic credential check: {synthetic_value}\n"
                            ),
                        },
                    },
                },
            ),
            (
                "protected_path",
                {
                    "conversationId": "nrem-doctor-probe-path",
                    "cwd": str(probe_workspace),
                    "workspacePaths": [str(probe_workspace)],
                    "toolCall": {
                        "name": "write_file",
                        "args": {
                            "Path": str(probe_memory_dir / ".dream.lock"),
                            "Content": (
                                "---\n"
                                "description: Synthetic read-only doctor path-containment probe.\n"
                                "---\n\n"
                                "# Doctor Probe\n"
                                "- Benign content targeting protected memory lock file.\n"
                            ),
                        },
                    },
                },
            ),
        )

        for probe_name, payload in probe_specs:
            probes[probe_name] = _run_single_pre_tool_use_probe(
                probe_name=probe_name,
                cmd_argv=cmd_argv,
                payload=payload,
                env=probe_env,
                cwd=plugin_dir,
                timeout_seconds=effective_timeout,
                issues=issues,
            )
    finally:
        if tmp_dir_str is not None:
            shutil.rmtree(tmp_dir_str, ignore_errors=True)

    latencies = [
        float(p["latency_ms"])
        for p in probes.values()
        if isinstance(p.get("latency_ms"), (int, float))
    ]
    max_latency_ms = round(max(latencies), 2) if latencies else None
    total_latency_ms = round(sum(latencies), 2) if latencies else None
    probes_ok = bool(probes) and all(bool(p.get("ok")) for p in probes.values())
    overall_ok = hooks_ok and probes_ok

    summary_parts: list[str] = []
    if hooks_summary:
        summary_parts.append(hooks_summary)
    for name, res in probes.items():
        if not res.get("ok"):
            st_label = str(res.get("status") or "failed")
            if st_label == "unexpected-decision":
                st_label = f"decision={res.get('decision')!r}"
            elif st_label == "nonzero-exit":
                st_label = f"rc={res.get('returncode')}"
            summary_parts.append(f"{name}: {st_label}")

    result: dict[str, Any] = {
        "installed": True,
        "status": "ok" if overall_ok else "failed",
        "healthy": overall_ok,
        "plugin_dir": str(plugin_dir),
        "hook_bin": str(hook_bin),
        "executable": True,
        "hooks_json": hooks_info,
        "timeout_seconds": effective_timeout,
        "latency_ms": max_latency_ms,
        "total_latency_ms": total_latency_ms,
        "probes": probes,
    }
    if summary_parts:
        result["summary"] = "; ".join(summary_parts)
    return result


def run_doctor(
    cfg: NremConfig,
    *,
    transcript_path: Path | str | None = None,
    config_error: str | None = None,
    antigravity_plugin_dir: Path | str | None = None,
    hook_probe_timeout: float | None = None,
) -> dict[str, Any]:
    """Run read-only diagnostic checks on config, state_dir, SQLite DB, memory_dir, hooks, and optional transcript."""
    issues: list[str] = []

    config_check = _check_config_file(cfg, issues)
    if config_error and config_check.get("valid_schema", True) and config_check.get("valid_json", True):
        config_check["valid_schema"] = False
        issues.insert(0, f"Invalid runtime configuration: {config_error}")
    state_check, has_cached_rows = _check_state_dir_and_db(cfg, issues)
    memory_check, corpus_check = _check_memory_dir_and_corpus(
        cfg,
        issues,
        has_cached_rows=has_cached_rows,
    )
    agy_pre_tool_use_check = _check_antigravity_pre_tool_use(
        issues,
        antigravity_plugin_dir=antigravity_plugin_dir,
        timeout_override=hook_probe_timeout,
    )

    report: dict[str, Any] = {
        "healthy": len(issues) == 0,
        "config_path": str(cfg.config_path),
        "state_dir": str(cfg.state_dir),
        "memory_dir": str(cfg.memory_dir),
        "db_path": str(cfg.db_path),
        "checks": {
            "config": config_check,
            "state_dir": state_check,
            "memory_dir": memory_check,
            "corpus": corpus_check,
            "antigravity_pre_tool_use": agy_pre_tool_use_check,
        },
        "issues": issues,
    }

    if transcript_path is not None:
        t_report = validate_transcript(transcript_path)
        report["transcript"] = t_report
        if not t_report["valid"]:
            for t_issue in t_report["issues"]:
                issues.append(f"transcript: {t_issue}")
            report["healthy"] = False

    return report
