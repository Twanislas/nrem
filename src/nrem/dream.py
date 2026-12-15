"""Dream consolidation runner with corpus-level lease locking and optional Git snapshots."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import errno
import http.client
import importlib.resources
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from nrem.config import NremConfig, ensure_memory_dirs
from nrem.secrets import SecretDetectedError, assert_no_secrets

LOCK_FILENAME = ".dream.lock"
LOCK_MODE = 0o644
DEFAULT_RUNNER_TIMEOUT_SECONDS = 900.0
DEFAULT_HUB_POLL_INTERVAL_SECONDS = 2.0
DEFAULT_HUB_QUIESCE_SECONDS = 6.0
DEFAULT_HUB_MIN_CONSECUTIVE_DONE = 3
DEFAULT_HUB_IDLE_CONFIRM_POLLS = 2
DEFAULT_HUB_RPC_TIMEOUT_SECONDS = 5.0
DEFAULT_HUB_CREATE_TIMEOUT_SECONDS = 30.0
DEFAULT_HUB_PORT = "5387"
DREAM_CONVERSATION_TAG = "nrem-dream"
_HUB_ACTIVE_RUN_STATES = frozenset({"RUN_STATE_RUNNING", "RUN_STATE_CANCELLING"})
_HUB_PERMANENT_RPC_ERRORS = frozenset({"unimplemented", "unauthorized", "invalid_hub_info"})
_HUB_CREATE_FALLBACK_ERRORS = frozenset(
    {
        "unimplemented",
        "unauthorized",
        "http_403",
        "http_404",
        "http_405",
        "http_501",
    }
)
_HUB_RPC_MAX_RESPONSE_BYTES = 1_048_576
_SAFE_CONV_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
SUPPORTED_RUNNERS = ("antigravity", "hermes", "custom")
CORPUS_SUBDIRS = ("topics", "projects")

_UUID_RE = re.compile(
    r"\b([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b"
)


@dataclass(frozen=True)
class HubDaemonInfo:
    """Active Antigravity Hub daemon connection parameters (`csrf_token` is omitted from `repr`)."""

    pid: int
    csrf_token: str = field(repr=False)
    hub_port: str = DEFAULT_HUB_PORT


class _DreamInterrupted(BaseException):
    """Internal signal exception ensuring `finally: release_dream_lock(cfg)` executes on SIGTERM/SIGINT."""

    def __init__(self, signum: int) -> None:
        super().__init__(f"Dream consolidation interrupted by signal {signum}")
        self.signum = signum


def _git_cmd(memory_dir: Path, *args: str) -> list[str]:
    mem_str = str(memory_dir)
    return ["git", "-c", f"safe.directory={mem_str}", "-C", mem_str, *args]


def _iso_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _parse_iso_utc(value: str) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _pid_exists(pid: int) -> bool:
    """Return True if a local process with `pid` currently exists."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _has_cached_memories_ro(db_path: Path) -> bool:
    try:
        lst = os.lstat(db_path)
    except OSError:
        return False
    if not stat.S_ISREG(lst.st_mode):
        return False

    conn: sqlite3.Connection | None = None
    try:
        uri = f"file:{urllib.request.pathname2url(str(db_path))}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        row = conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
        return row is not None
    except (sqlite3.Error, OSError):
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error:
                pass


def _is_unmounted_bare_mountpoint(cfg: NremConfig) -> bool:
    db_path = Path(getattr(cfg, "db_path", Path(cfg.state_dir) / "index.sqlite"))
    if not _has_cached_memories_ro(db_path):
        return False

    mem_dir = Path(cfg.memory_dir).expanduser()
    try:
        root_lst = os.lstat(mem_dir)
    except FileNotFoundError:
        return True
    except OSError:
        return False

    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        return False

    for sub_name in CORPUS_SUBDIRS:
        try:
            sub_lst = os.lstat(mem_dir / sub_name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if stat.S_ISDIR(sub_lst.st_mode) and not stat.S_ISLNK(sub_lst.st_mode):
            return False

    try:
        with os.scandir(mem_dir) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.name.endswith(".md") or entry.name == ".md":
                    continue
                if entry.is_file(follow_symlinks=False):
                    return False
    except FileNotFoundError:
        return True

    return True


def _is_lock_stale(
    holder: dict[str, Any],
    *,
    lock_path: Path,
    current_host: str,
    now: datetime,
    ttl_seconds: int,
) -> bool:
    if holder.get("_unreadable"):
        try:
            st = lock_path.stat()
        except FileNotFoundError:
            return True
        except OSError:
            return False
        age_seconds = now.timestamp() - st.st_mtime
        return age_seconds > ttl_seconds

    expires_at = _parse_iso_utc(str(holder.get("expires_at") or ""))
    if expires_at is None or now > expires_at:
        return True
    holder_host = holder.get("host")
    holder_pid = holder.get("pid")
    if holder_host == current_host:
        if isinstance(holder_pid, bool) or not isinstance(holder_pid, int) or not _pid_exists(holder_pid):
            return True
    return False


def _write_lock_atomic(lock_path: Path, payload: dict[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    fd: int | None = None
    created = False
    closed = False
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, LOCK_MODE)
        created = True
        try:
            os.fchmod(fd, LOCK_MODE)
        except OSError:
            pass
        os.write(fd, raw)
        try:
            os.fsync(fd)
        except OSError:
            pass
    except BaseException:
        if fd is not None and not closed:
            try:
                os.close(fd)
                closed = True
            except OSError:
                pass
        if created:
            try:
                lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        if fd is not None and not closed:
            try:
                os.close(fd)
            except OSError:
                pass


def _read_lock_holder(lock_path: Path) -> dict[str, Any] | None:
    try:
        raw = lock_path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except PermissionError:
        return {"_unreadable": True, "error": "permission-denied"}
    except OSError:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def acquire_dream_lock(
    cfg: NremConfig,
    *,
    host: str | None = None,
    pid: int | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Atomically acquire `<memory_dir>/.dream.lock` (`0o644`), reclaiming expired or dead-PID leases."""
    if _is_unmounted_bare_mountpoint(cfg):
        raise OSError(
            errno.ENOTCONN,
            f"Refusing to run dream on unmounted bare memory_dir '{cfg.memory_dir}'",
        )

    ensure_memory_dirs(cfg)
    cfg.memory_dir.mkdir(parents=True, exist_ok=True)
    lock_path = cfg.memory_dir / LOCK_FILENAME

    current_host = host if host is not None else socket.gethostname()
    current_pid = pid if pid is not None else os.getpid()
    now_dt = now if now is not None else datetime.now(timezone.utc)
    ttl_seconds = max(1, int(getattr(cfg, "dream_lock_ttl_seconds", 3600) or 3600))

    payload: dict[str, Any] = {
        "host": current_host,
        "pid": current_pid,
        "acquired_at": _iso_utc(now_dt),
        "expires_at": _iso_utc(now_dt + timedelta(seconds=ttl_seconds)),
    }

    try:
        _write_lock_atomic(lock_path, payload)
        return {
            "acquired": True,
            "reclaimed": False,
            "lock_path": str(lock_path),
            "holder": payload,
        }
    except FileExistsError:
        pass

    existing = _read_lock_holder(lock_path)
    if existing is None:
        # Lock vanished right before reading; retry once.
        try:
            _write_lock_atomic(lock_path, payload)
            return {
                "acquired": True,
                "reclaimed": False,
                "lock_path": str(lock_path),
                "holder": payload,
            }
        except FileExistsError:
            existing = _read_lock_holder(lock_path) or {}

    if _is_lock_stale(
        existing,
        lock_path=lock_path,
        current_host=current_host,
        now=now_dt,
        ttl_seconds=ttl_seconds,
    ):
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            return {
                "acquired": False,
                "status": "locked",
                "lock_path": str(lock_path),
                "holder": existing,
            }
        try:
            _write_lock_atomic(lock_path, payload)
            return {
                "acquired": True,
                "reclaimed": True,
                "previous_holder": existing,
                "lock_path": str(lock_path),
                "holder": payload,
            }
        except FileExistsError:
            contended = _read_lock_holder(lock_path) or {}
            return {
                "acquired": False,
                "status": "locked",
                "lock_path": str(lock_path),
                "holder": contended,
            }

    return {
        "acquired": False,
        "status": "locked",
        "lock_path": str(lock_path),
        "holder": existing,
    }


def release_dream_lock(
    cfg: NremConfig,
    *,
    host: str | None = None,
    pid: int | None = None,
) -> bool:
    """Release `<memory_dir>/.dream.lock` only if still owned by `(host, pid)`."""
    lock_path = cfg.memory_dir / LOCK_FILENAME
    current_host = host if host is not None else socket.gethostname()
    current_pid = pid if pid is not None else os.getpid()

    holder = _read_lock_holder(lock_path)
    if not holder or holder.get("_unreadable"):
        return False
    if holder.get("host") == current_host and holder.get("pid") == current_pid:
        try:
            lock_path.unlink(missing_ok=True)
            return True
        except OSError:
            return False
    return False


def resolve_dream_prompt_path() -> Path:
    """Locate `DREAM_PROMPT.md` from env override, packaged wheel resources, repo layout, or installed paths."""
    env_override = os.environ.get("NREM_DREAM_PROMPT_PATH", "").strip()
    if env_override:
        candidate = Path(os.path.expandvars(env_override)).expanduser().resolve()
        if candidate.is_file():
            return candidate

    try:
        pkg_res = importlib.resources.files("nrem").joinpath("prompts/DREAM_PROMPT.md")
        pkg_candidate = Path(str(pkg_res))
        if pkg_candidate.is_file():
            return pkg_candidate.resolve()
    except (ImportError, TypeError, FileNotFoundError, OSError):
        pass

    here = Path(__file__).resolve()
    candidates: list[Path] = [here.parent / "prompts" / "DREAM_PROMPT.md"]
    for parent in here.parents[:4]:
        candidates.append(parent / "prompts" / "DREAM_PROMPT.md")
        candidates.append(parent / "vendor" / "prompts" / "DREAM_PROMPT.md")

    home = Path.home()
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        candidates.append(
            Path(os.path.expandvars(xdg_data)).expanduser() / "nrem" / "prompts" / "DREAM_PROMPT.md"
        )
    candidates.extend([
        home / ".local" / "share" / "nrem" / "prompts" / "DREAM_PROMPT.md",
        home / ".gemini" / "config" / "plugins" / "nrem" / "prompts" / "DREAM_PROMPT.md",
        home / ".gemini" / "config" / "plugins" / "nrem" / "vendor" / "prompts" / "DREAM_PROMPT.md",
        home / ".hermes" / "plugins" / "nrem" / "prompts" / "DREAM_PROMPT.md",
        home / ".hermes" / "plugins" / "nrem" / "vendor" / "prompts" / "DREAM_PROMPT.md",
    ])

    for path in candidates:
        if path.is_file():
            return path.resolve()

    raise FileNotFoundError(
        "Could not locate prompts/DREAM_PROMPT.md in packaged resources, repository, or installed plugin paths."
    )


def _is_group_shared_dir(directory: Path) -> bool:
    for target in (directory, directory.parent):
        try:
            mode = target.stat().st_mode
        except OSError:
            continue
        if bool(mode & stat.S_ISGID) or (
            bool(mode & stat.S_IWGRP) and not bool(mode & stat.S_IWOTH)
        ):
            return True
    return False


def _ensure_git_exclude_rules(memory_dir: Path, *, write_gitignore: bool = False) -> None:
    required_patterns = (".*", LOCK_FILENAME)
    targets: list[Path] = []
    if write_gitignore:
        targets.append(memory_dir / ".gitignore")
    info_exclude = memory_dir / ".git" / "info" / "exclude"
    if info_exclude.parent.is_dir():
        targets.append(info_exclude)

    for target in targets:
        try:
            existing = target.read_text(encoding="utf-8", errors="replace") if target.is_file() else ""
            existing_lines = {ln.strip() for ln in existing.splitlines()}
            missing = [pat for pat in required_patterns if pat not in existing_lines]
            if missing:
                prefix = existing if (not existing or existing.endswith("\n")) else (existing + "\n")
                target.write_text(prefix + "\n".join(missing) + "\n", encoding="utf-8")
        except OSError:
            pass


def init_corpus_git_repo(memory_dir: Path) -> dict[str, Any]:
    """Initialize `<memory_dir>/.git` (with `--shared=group` on group-writable/setgid dirs) and ignore `.*`."""
    mem_path = Path(memory_dir).expanduser().resolve()
    mem_path.mkdir(parents=True, exist_ok=True)
    shared = _is_group_shared_dir(mem_path)
    init_args = ["init", "--shared=group"] if shared else ["init"]
    subprocess.run(_git_cmd(mem_path, *init_args), capture_output=True, text=True, check=True)
    _ensure_git_exclude_rules(mem_path, write_gitignore=True)
    return {"memory_dir": str(mem_path), "shared_group": shared}


def _is_valid_corpus_md_rel_path(memory_dir: Path, rel_posix: str) -> bool:
    if not rel_posix:
        return False
    parts = Path(rel_posix).parts
    if len(parts) < 2 or parts[0] not in CORPUS_SUBDIRS:
        return False
    if any(part.startswith(".") for part in parts):
        return False
    filename = parts[-1]
    if not filename.endswith(".md") or filename == ".md":
        return False
    disk_candidate = memory_dir / Path(*parts)
    try:
        if disk_candidate.is_symlink():
            return False
    except OSError:
        return False
    return True


def _iter_corpus_markdown_files(memory_dir: Path) -> list[Path]:
    if not memory_dir.exists():
        return []
    files: list[Path] = []
    for subdir_name in CORPUS_SUBDIRS:
        subdir = memory_dir / subdir_name
        if not subdir.is_dir() or subdir.is_symlink():
            continue
        for md_path in sorted(subdir.rglob("*.md")):
            try:
                if md_path.is_symlink() or not md_path.is_file():
                    continue
                rel = md_path.relative_to(memory_dir)
            except (OSError, ValueError):
                continue
            if _is_valid_corpus_md_rel_path(memory_dir, rel.as_posix()):
                files.append(md_path)
    return files


def _scan_corpus_before_git(memory_dir: Path) -> int:
    files = _iter_corpus_markdown_files(memory_dir)
    for md_path in files:
        try:
            content = md_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        assert_no_secrets(content)
    return len(files)


def _active_corpus_subdirs_for_git(memory_dir: Path) -> list[str]:
    active: list[str] = []
    for subdir in CORPUS_SUBDIRS:
        p = memory_dir / subdir
        if p.is_dir() and not p.is_symlink():
            active.append(subdir)

    missing = [s for s in CORPUS_SUBDIRS if s not in active]
    if missing:
        ls_proc = subprocess.run(
            _git_cmd(memory_dir, "ls-files", "-z", "--", *missing),
            capture_output=True,
            text=True,
            check=False,
        )
        if ls_proc.returncode == 0 and ls_proc.stdout:
            tracked_entries = [e for e in ls_proc.stdout.split("\0") if e]
            for subdir in missing:
                if any(entry == subdir or entry.startswith(f"{subdir}/") for entry in tracked_entries):
                    active.append(subdir)
    return active


def _parse_porcelain_z_corpus_paths(memory_dir: Path, raw_z: str) -> list[str]:
    tokens = raw_z.split("\0")
    matched: list[str] = []
    idx = 0
    while idx < len(tokens):
        entry = tokens[idx]
        idx += 1
        if len(entry) < 4:
            continue
        xy = entry[:2]
        path_str = entry[3:]
        if _is_valid_corpus_md_rel_path(memory_dir, path_str) and path_str not in matched:
            matched.append(path_str)
        if xy[0] in ("R", "C") and idx < len(tokens):
            orig_str = tokens[idx]
            idx += 1
            if _is_valid_corpus_md_rel_path(memory_dir, orig_str) and orig_str not in matched:
                matched.append(orig_str)
    return matched


def _unstage_all(memory_dir: Path) -> None:
    reset_proc = subprocess.run(
        _git_cmd(memory_dir, "reset", "-q"),
        capture_output=True,
        text=True,
        check=False,
    )
    if reset_proc.returncode != 0:
        subprocess.run(
            _git_cmd(memory_dir, "rm", "-r", "--cached", "-q", "--ignore-unmatch", "--", "."),
            capture_output=True,
            text=True,
            check=False,
        )


def _unstage_paths(memory_dir: Path, rel_paths: list[str]) -> None:
    if not rel_paths:
        return
    reset_proc = subprocess.run(
        _git_cmd(memory_dir, "reset", "-q", "--", *rel_paths),
        capture_output=True,
        text=True,
        check=False,
    )
    if reset_proc.returncode != 0:
        subprocess.run(
            _git_cmd(memory_dir, "rm", "-r", "--cached", "-q", "--ignore-unmatch", "--", *rel_paths),
            capture_output=True,
            text=True,
            check=False,
        )


def _inspect_git_state(memory_dir: Path) -> dict[str, Any]:
    git_dir = memory_dir / ".git"
    if not git_dir.exists():
        return {"enabled": False, "dirty": False, "changed_entries": 0}

    active_subdirs = _active_corpus_subdirs_for_git(memory_dir)
    if not active_subdirs:
        return {"enabled": True, "dirty": False, "changed_entries": 0}

    proc = subprocess.run(
        _git_cmd(
            memory_dir,
            "status",
            "--porcelain",
            "-z",
            "-uall",
            "--",
            *active_subdirs,
            ":(exclude,glob)**/.*",
            ":(exclude,glob)**/.*/**",
        ),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "enabled": True,
            "dirty": False,
            "changed_entries": 0,
            "error": proc.stderr.strip() or "git status failed",
        }
    paths = _parse_porcelain_z_corpus_paths(memory_dir, proc.stdout)
    return {"enabled": True, "dirty": bool(paths), "changed_entries": len(paths)}


def commit_corpus_git_snapshot(cfg: NremConfig, date_str: str | None = None) -> dict[str, Any]:
    """Snapshot `<memory_dir>/{topics,projects}/**/*.md` into `.git` after Zero-Secrets gates."""
    git_dir = cfg.memory_dir / ".git"
    if not git_dir.exists():
        return {"status": "no-git", "committed": False, "memory_dir": str(cfg.memory_dir)}

    _ensure_git_exclude_rules(cfg.memory_dir, write_gitignore=False)

    # Mandatory Zero-Secrets pre-scan BEFORE staging anything into Git history.
    scanned_files = _scan_corpus_before_git(cfg.memory_dir)

    active_subdirs = _active_corpus_subdirs_for_git(cfg.memory_dir)
    dirty_md_paths: list[str] = []
    if active_subdirs:
        status_proc = subprocess.run(
            _git_cmd(
                cfg.memory_dir,
                "status",
                "--porcelain",
                "-z",
                "-uall",
                "--",
                *active_subdirs,
                ":(exclude,glob)**/.*",
                ":(exclude,glob)**/.*/**",
            ),
            capture_output=True,
            text=True,
            check=True,
        )
        dirty_md_paths = _parse_porcelain_z_corpus_paths(cfg.memory_dir, status_proc.stdout)

    if dirty_md_paths:
        subprocess.run(
            _git_cmd(
                cfg.memory_dir,
                "add",
                "-A",
                "--",
                *dirty_md_paths,
            ),
            capture_output=True,
            text=True,
            check=True,
        )

    # Post-staging Zero-Secrets & path containment gate across EVERY staged index entry.
    staged_acm_proc = subprocess.run(
        _git_cmd(cfg.memory_dir, "diff", "--cached", "-z", "--name-only", "--diff-filter=ACM"),
        capture_output=True,
        text=True,
        check=True,
    )
    staged_acm_paths = [p for p in staged_acm_proc.stdout.split("\0") if p]
    disallowed_staged: list[str] = []
    try:
        for staged_rel in staged_acm_paths:
            blob_proc = subprocess.run(
                _git_cmd(cfg.memory_dir, "show", f":{staged_rel}"),
                capture_output=True,
                check=False,
            )
            if blob_proc.returncode == 0:
                blob_text = blob_proc.stdout.decode("utf-8", errors="replace")
            else:
                disk_file = cfg.memory_dir / staged_rel
                blob_text = (
                    disk_file.read_text(encoding="utf-8", errors="replace")
                    if disk_file.is_file()
                    else ""
                )
            assert_no_secrets(blob_text)
            if not _is_valid_corpus_md_rel_path(cfg.memory_dir, staged_rel):
                disallowed_staged.append(staged_rel)
    except SecretDetectedError:
        _unstage_all(cfg.memory_dir)
        raise

    if disallowed_staged:
        _unstage_paths(cfg.memory_dir, disallowed_staged)

    diff_proc = subprocess.run(
        _git_cmd(cfg.memory_dir, "diff", "--cached", "--quiet"),
        capture_output=True,
        text=True,
        check=False,
    )
    if diff_proc.returncode == 0:
        return {
            "status": "clean",
            "committed": False,
            "scanned_files": scanned_files,
            "memory_dir": str(cfg.memory_dir),
        }

    effective_date = date_str or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    commit_msg = f"dream: {effective_date}"

    name_check = subprocess.run(
        _git_cmd(cfg.memory_dir, "config", "user.name"),
        capture_output=True,
        text=True,
        check=False,
    )
    email_check = subprocess.run(
        _git_cmd(cfg.memory_dir, "config", "user.email"),
        capture_output=True,
        text=True,
        check=False,
    )

    commit_extra: list[str] = ["-c", "commit.gpgsign=false"]
    if not name_check.stdout.strip():
        commit_extra.extend(["-c", "user.name=nrem"])
    if not email_check.stdout.strip():
        commit_extra.extend(["-c", "user.email=nrem@localhost"])
    commit_extra.extend(["commit", "--no-verify", "-m", commit_msg])

    subprocess.run(_git_cmd(cfg.memory_dir, *commit_extra), capture_output=True, text=True, check=True)
    rev_proc = subprocess.run(
        _git_cmd(cfg.memory_dir, "rev-parse", "HEAD"),
        capture_output=True,
        text=True,
        check=True,
    )
    return {
        "status": "committed",
        "committed": True,
        "commit": rev_proc.stdout.strip(),
        "message": commit_msg,
        "scanned_files": scanned_files,
        "memory_dir": str(cfg.memory_dir),
    }


def _read_proc_cmdline(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    tokens = [part.decode("utf-8", errors="replace") for part in raw.split(b"\x00") if part]
    return tokens or None


def _proc_matches_current_home(pid: int) -> bool:
    """Ensure a host daemon is not bound across mismatched sandboxed `HOME` directories."""
    try:
        raw = Path(f"/proc/{pid}/environ").read_bytes()
    except OSError:
        return True
    for entry in raw.split(b"\x00"):
        if entry.startswith(b"HOME="):
            daemon_home = entry[5:].decode("utf-8", errors="replace").strip()
            if not daemon_home:
                return True
            try:
                return Path(daemon_home).expanduser().resolve() == Path.home().resolve()
            except OSError:
                return False
    return True


def _parse_hub_args(tokens: list[str]) -> tuple[str, str] | None:
    csrf_token = ""
    hub_port = DEFAULT_HUB_PORT
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok.startswith("--csrf_token="):
            csrf_token = tok.split("=", 1)[1].strip()
        elif tok.startswith("--csrf-token="):
            csrf_token = tok.split("=", 1)[1].strip()
        elif tok in ("--csrf_token", "--csrf-token") and idx + 1 < len(tokens):
            csrf_token = tokens[idx + 1].strip()
            idx += 1
        elif tok.startswith("--hub-port="):
            cand_port = tok.split("=", 1)[1].strip()
            if cand_port.isdigit() and 1 <= int(cand_port) <= 65535:
                hub_port = cand_port
        elif tok.startswith("--hub_port="):
            cand_port = tok.split("=", 1)[1].strip()
            if cand_port.isdigit() and 1 <= int(cand_port) <= 65535:
                hub_port = cand_port
        elif tok in ("--hub-port", "--hub_port") and idx + 1 < len(tokens):
            cand_port = tokens[idx + 1].strip()
            if cand_port.isdigit() and 1 <= int(cand_port) <= 65535:
                hub_port = cand_port
            idx += 1
        idx += 1

    if not csrf_token:
        return None
    return csrf_token, hub_port


def detect_antigravity_hub() -> HubDaemonInfo | None:
    """Detect an active `antigravity-cli-daemon.service` Hub process without leaking its CSRF token."""
    if os.environ.get("NREM_DISABLE_AGY_HUB", "").strip() == "1":
        return None

    try:
        show_proc = subprocess.run(
            [
                "systemctl",
                "--user",
                "show",
                "-p",
                "MainPID",
                "--value",
                "antigravity-cli-daemon.service",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if show_proc.returncode != 0:
        return None
    try:
        main_pid = int(show_proc.stdout.strip())
    except ValueError:
        return None
    if main_pid <= 0:
        return None

    if not _proc_matches_current_home(main_pid):
        return None

    tokens = _read_proc_cmdline(main_pid)
    parsed = _parse_hub_args(tokens) if tokens else None
    if parsed is None:
        try:
            ps_proc = subprocess.run(
                ["ps", "-o", "args=", "-p", str(main_pid)],
                capture_output=True,
                text=True,
                check=False,
                timeout=5.0,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if ps_proc.returncode == 0 and ps_proc.stdout.strip():
            raw_args = ps_proc.stdout.strip()
            try:
                ps_tokens = shlex.split(raw_args)
            except ValueError:
                ps_tokens = raw_args.split()
            parsed = _parse_hub_args(ps_tokens)

    if parsed is None:
        return None
    csrf_token, hub_port = parsed
    return HubDaemonInfo(pid=main_pid, csrf_token=csrf_token, hub_port=hub_port)


def _coerce_hub_info(raw: HubDaemonInfo | Mapping[str, Any] | None) -> HubDaemonInfo | None:
    if raw is None:
        return None
    if isinstance(raw, HubDaemonInfo):
        return raw if raw.csrf_token else None
    if isinstance(raw, Mapping):
        tok = str(raw.get("csrf_token") or "").strip()
        if not tok:
            return None
        port = str(raw.get("hub_port") or DEFAULT_HUB_PORT).strip() or DEFAULT_HUB_PORT
        pid = int(raw.get("pid") or 0)
        return HubDaemonInfo(pid=pid, csrf_token=tok, hub_port=port)
    return None


def _parse_conversation_uuid(stdout_text: str) -> str:
    stripped = (stdout_text or "").strip()
    if stripped:
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            candidates: list[Any] = [
                parsed.get("conversationId"),
                parsed.get("conversation_id"),
                parsed.get("id"),
            ]
            resp = parsed.get("response")
            if isinstance(resp, dict):
                candidates.extend([resp.get("conversationId"), resp.get("conversation_id")])
                new_conv = resp.get("newConversation")
                if isinstance(new_conv, dict):
                    candidates.extend([new_conv.get("conversationId"), new_conv.get("conversation_id")])
            for cand in candidates:
                if isinstance(cand, str) and _UUID_RE.fullmatch(cand.strip()):
                    return cand.strip().lower()

    match = _UUID_RE.search(stripped)
    if match:
        return match.group(1).lower()
    raise RuntimeError(
        "Failed to parse conversation UUID from 'agy agentapi new-conversation' stdout."
    )


def _extract_trailing_error_message(steps_after: list[dict[str, Any]]) -> str | None:
    """Return the most recent trailing `ERROR_MESSAGE` text after `USER_INPUT`, if still active."""
    for step in reversed(steps_after):
        step_type = str(step.get("type") or "")
        if step_type == "ERROR_MESSAGE":
            for field in ("error", "content", "message"):
                raw_val = step.get(field)
                if isinstance(raw_val, str) and raw_val.strip():
                    compact = " ".join(raw_val.split())
                    return compact[:500]
                if isinstance(raw_val, (dict, list)) and raw_val:
                    compact = " ".join(json.dumps(raw_val).split())
                    return compact[:500]
            return f"step_index={step.get('step_index')} type='ERROR_MESSAGE'"
        if step_type == "GENERIC":
            continue
        return None
    return None


def _has_nonempty_planner_content(step: Mapping[str, Any]) -> bool:
    """Return True if a `PLANNER_RESPONSE` step carries non-whitespace assistant text."""
    content = step.get("content")
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        for part in content:
            if isinstance(part, str) and part.strip():
                return True
            if isinstance(part, Mapping):
                txt = part.get("text") or part.get("content")
                if isinstance(txt, str) and txt.strip():
                    return True
    return False


@dataclass(frozen=True)
class _TranscriptInspection:
    state: str
    sig: tuple[int, Any, Any, int] | None
    error_detail: str | None
    step_count: int
    has_post_user_step: bool
    partial_tail: bool
    raw_len: int = 0


def _inspect_hub_transcript_details(transcript_path: Path) -> _TranscriptInspection:
    """Parse `transcript.jsonl` into structured completion/error metadata."""
    if not transcript_path.is_file():
        return _TranscriptInspection("pending", None, None, 0, False, False, 0)

    try:
        raw_text = transcript_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return _TranscriptInspection("pending", None, None, 0, False, False, 0)

    if not raw_text:
        return _TranscriptInspection("pending", None, None, 0, False, False, 0)

    raw_len = len(raw_text)
    had_trailing_newline = raw_text.endswith("\n")
    raw_lines = raw_text[:-1].split("\n") if had_trailing_newline else raw_text.split("\n")

    steps: list[dict[str, Any]] = []
    partial_tail = False
    for idx, raw_line in enumerate(raw_lines):
        cleaned = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        stripped = cleaned.strip(" \t")
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            if idx == len(raw_lines) - 1 and not had_trailing_newline:
                partial_tail = True
                break
            continue
        if isinstance(obj, dict):
            steps.append(obj)

    if not steps:
        return _TranscriptInspection("pending", None, None, 0, False, partial_tail, raw_len)

    last_user_idx = -1
    for idx, step in enumerate(steps):
        if step.get("type") == "USER_INPUT":
            last_user_idx = idx
    if last_user_idx < 0 or last_user_idx + 1 >= len(steps):
        return _TranscriptInspection("pending", None, None, len(steps), False, partial_tail, raw_len)

    steps_after = steps[last_user_idx + 1 :]
    trailing_err_msg = _extract_trailing_error_message(steps_after)
    if partial_tail:
        return _TranscriptInspection("pending", None, trailing_err_msg, len(steps), True, True, raw_len)

    last_meaningful: dict[str, Any] | None = None
    for step in reversed(steps_after):
        if str(step.get("type") or "") != "GENERIC":
            last_meaningful = step
            break

    if last_meaningful is not None:
        meaningful_type = str(last_meaningful.get("type") or "")
        meaningful_status = str(last_meaningful.get("status") or "").upper()
        if meaningful_status == "ERROR":
            err_detail = (
                f"step_index={last_meaningful.get('step_index')} "
                f"type={meaningful_type!r} status=ERROR"
            )
            if meaningful_type == "ERROR_MESSAGE" and trailing_err_msg:
                err_detail = f"{err_detail} ({trailing_err_msg})"
            return _TranscriptInspection(
                "error",
                None,
                err_detail,
                len(steps),
                True,
                False,
                raw_len,
            )

    latest = steps_after[-1]
    latest_type = str(latest.get("type") or "")
    latest_status = str(latest.get("status") or "").upper()

    if latest_type == "PLANNER_RESPONSE" and latest_status == "DONE":
        tool_calls = latest.get("tool_calls")
        if not tool_calls and _has_nonempty_planner_content(latest):
            sig = (len(steps), latest.get("step_index"), latest.get("created_at"), raw_len)
            return _TranscriptInspection("done", sig, None, len(steps), True, False, raw_len)

    return _TranscriptInspection("pending", None, trailing_err_msg, len(steps), True, False, raw_len)


def _inspect_hub_transcript_state(
    transcript_path: Path,
) -> tuple[str, tuple[int, Any, Any, int] | None, str | None]:
    """Inspect `transcript.jsonl` and return `('pending'|'done'|'error', signature, error_detail)`."""
    info = _inspect_hub_transcript_details(transcript_path)
    return info.state, info.sig, info.error_detail


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP 3xx redirects so Hub CSRF tokens are never forwarded off-loopback."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        return None


_HUB_LOOPBACK_OPENER = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    _NoRedirectHandler(),
)


def _call_hub_conversation_rpc(
    hub_info: HubDaemonInfo | Mapping[str, Any] | None,
    method: str,
    payload: Mapping[str, Any],
    *,
    timeout: float = DEFAULT_HUB_RPC_TIMEOUT_SECONDS,
) -> tuple[Mapping[str, Any] | None, str | None]:
    """Invoke a `product.v1.ConversationService` JSON RPC over loopback without proxies, redirects, or CSRF leaks."""
    coerced = _coerce_hub_info(hub_info)
    if coerced is None:
        return None, "invalid_hub_info"
    port = str(coerced.hub_port or "").strip()
    token = str(coerced.csrf_token or "").strip()
    if not token or not port.isascii() or not port.isdigit() or not (1 <= int(port) <= 65535):
        return None, "invalid_hub_info"
    rpc_method = str(method or "").strip()
    if not rpc_method or not rpc_method.isascii() or not rpc_method.isalnum():
        return None, "invalid_method"

    url = f"http://localhost:{port}/product.v1.ConversationService/{rpc_method}"
    try:
        body = json.dumps(dict(payload)).encode("utf-8")
    except (TypeError, ValueError):
        return None, "invalid_payload"
    req = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Connect-Protocol-Version": "1",
            "x-antigravity-csrf-token": token,
        },
    )
    req_timeout = max(0.01, float(timeout))
    try:
        with _HUB_LOOPBACK_OPENER.open(req, timeout=req_timeout) as resp:
            raw = resp.read(_HUB_RPC_MAX_RESPONSE_BYTES)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            if exc.fp is not None:
                err_body = exc.read(4096).decode("utf-8", errors="replace")
        except (OSError, AttributeError, ValueError):
            err_body = ""
        finally:
            try:
                if exc.fp is not None:
                    exc.close()
            except (OSError, AttributeError):
                pass

        connect_code = ""
        if err_body:
            try:
                err_payload = json.loads(err_body)
                if isinstance(err_payload, Mapping):
                    raw_code = err_payload.get("code")
                    if isinstance(raw_code, str):
                        connect_code = raw_code.strip().lower()
            except (json.JSONDecodeError, ValueError):
                pass

        if connect_code == "unimplemented" or exc.code in (405, 501):
            return None, "unimplemented"
        if exc.code == 404:
            if connect_code == "not_found":
                return None, "not_found"
            return None, "unimplemented"
        if exc.code in (401, 403) or connect_code in ("unauthenticated", "permission_denied"):
            return None, "unauthorized"
        return None, f"http_{exc.code}"
    except TimeoutError:
        return None, "timeout"
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            return None, "timeout"
        return None, "url_error"
    except (http.client.HTTPException, OSError, ValueError):
        return None, "request_error"

    try:
        data = json.loads(raw.decode("utf-8", errors="replace"))
    except (json.JSONDecodeError, ValueError):
        return None, "invalid_json"

    if not isinstance(data, Mapping):
        return None, "invalid_response"
    return data, None


def _get_hub_conversation_state(
    hub_info: HubDaemonInfo,
    conv_id: str,
    *,
    timeout: float = DEFAULT_HUB_RPC_TIMEOUT_SECONDS,
) -> tuple[str | None, str | None]:
    """Query `ConversationService/GetConversation` and return `(run_state, error_code)`.

    Uses a dedicated loopback `urllib.request` opener (no env proxies, no redirects)
    with zero external dependencies and never includes `hub_info.csrf_token` in
    returned error strings or raised exceptions.
    """
    coerced = _coerce_hub_info(hub_info)
    if coerced is None:
        return None, "invalid_hub_info"
    port = str(coerced.hub_port or "").strip()
    token = str(coerced.csrf_token or "").strip()
    if not token or not port.isascii() or not port.isdigit() or not (1 <= int(port) <= 65535):
        return None, "invalid_hub_info"
    cid = str(conv_id or "").strip()
    if not cid:
        return None, "invalid_conv_id"

    data, err = _call_hub_conversation_rpc(
        coerced,
        "GetConversation",
        {"conversationId": cid},
        timeout=timeout,
    )
    if err is not None or data is None:
        return None, err or "invalid_response"

    conv_obj: Any = data.get("conversation") if isinstance(data.get("conversation"), Mapping) else data
    state_obj = conv_obj.get("state") if isinstance(conv_obj, Mapping) else None
    if not isinstance(state_obj, Mapping):
        return None, "invalid_response"

    raw_run_state = state_obj.get("runState")
    if not isinstance(raw_run_state, str) or not raw_run_state.strip():
        raw_run_state = state_obj.get("run_state")
    if not isinstance(raw_run_state, str) or not raw_run_state.strip():
        return None, "missing_run_state"

    run_state = raw_run_state.strip().upper()
    if run_state == "RUN_STATE_UNSPECIFIED":
        return None, "unspecified_run_state"
    return run_state, None


def _create_hub_conversation(
    hub_info: HubDaemonInfo,
    *,
    project_id: str,
    title: str,
    prompt_text: str,
    tags: tuple[str, ...] | list[str] = (DREAM_CONVERSATION_TAG,),
    model: str = "",
    timeout: float = DEFAULT_HUB_CREATE_TIMEOUT_SECONDS,
) -> tuple[str | None, str | None]:
    """Create a Hub conversation via `ConversationService/CreateConversation` and return `(conv_id, error_code)`.

    Never includes `hub_info.csrf_token` in returned error strings or raised exceptions.
    """
    payload: dict[str, Any] = {}
    clean_project = str(project_id or "").strip()
    if clean_project:
        payload["projectId"] = clean_project
    clean_title = str(title or "").strip()
    if clean_title:
        payload["title"] = clean_title
    clean_tags = [str(tag).strip() for tag in tags if isinstance(tag, str) and tag.strip()]
    if clean_tags:
        payload["tags"] = clean_tags
    clean_model = str(model or "").strip()
    if clean_model:
        payload["model"] = clean_model
    if isinstance(prompt_text, str) and prompt_text.strip():
        payload["prompt"] = [{"text": prompt_text}]

    data, err = _call_hub_conversation_rpc(
        hub_info,
        "CreateConversation",
        payload,
        timeout=timeout,
    )
    if err is not None or data is None:
        return None, err or "invalid_response"

    if "conversation" in data:
        conv_obj = data.get("conversation")
        if not isinstance(conv_obj, Mapping):
            return None, "invalid_response"
    else:
        conv_obj = data

    raw_id: Any = conv_obj.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raw_id = conv_obj.get("conversationId")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raw_id = conv_obj.get("conversation_id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        return None, "missing_conversation_id"

    conv_id = raw_id.strip()
    if not _SAFE_CONV_ID_RE.fullmatch(conv_id):
        return None, "invalid_conversation_id"
    return conv_id, None


def _update_hub_conversation_annotations(
    hub_info: HubDaemonInfo,
    conv_id: str,
    annotations: Mapping[str, Any],
    *,
    timeout: float = DEFAULT_HUB_RPC_TIMEOUT_SECONDS,
) -> tuple[bool, str | None]:
    """Update annotations via `ConversationService/UpdateConversation` and return `(ok, error_code)`.

    Never includes `hub_info.csrf_token` in returned error strings or raised exceptions.
    """
    coerced = _coerce_hub_info(hub_info)
    if coerced is None:
        return False, "invalid_hub_info"
    port = str(coerced.hub_port or "").strip()
    token = str(coerced.csrf_token or "").strip()
    if not token or not port.isascii() or not port.isdigit() or not (1 <= int(port) <= 65535):
        return False, "invalid_hub_info"

    cid = str(conv_id or "").strip()
    if not cid or not _SAFE_CONV_ID_RE.fullmatch(cid):
        return False, "invalid_conv_id"
    if not isinstance(annotations, Mapping) or not annotations:
        return False, "invalid_annotations"

    _, err = _call_hub_conversation_rpc(
        coerced,
        "UpdateConversation",
        {
            "conversationId": cid,
            "annotations": dict(annotations),
        },
        timeout=timeout,
    )
    if err is not None:
        return False, err
    return True, None


def poll_hub_conversation_completion(
    transcript_path: Path,
    *,
    conv_id: str,
    timeout_seconds: float,
    poll_interval: float = DEFAULT_HUB_POLL_INTERVAL_SECONDS,
    quiesce_seconds: float | None = None,
    hub_info: HubDaemonInfo | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Poll Antigravity Hub conversation completion via `ConversationService/GetConversation` with transcript fallback."""
    interval = max(0.005, float(poll_interval))
    required_quiesce = (
        max(0.0, float(quiesce_seconds))
        if quiesce_seconds is not None
        else min(DEFAULT_HUB_QUIESCE_SECONDS, interval * 3.0)
    )
    min_consecutive = 1 if required_quiesce <= 0.0 else DEFAULT_HUB_MIN_CONSECUTIVE_DONE
    idle_confirm_polls = 1 if required_quiesce <= 0.0 else DEFAULT_HUB_IDLE_CONFIRM_POLLS
    coerced_hub = _coerce_hub_info(hub_info)
    rpc_disabled = coerced_hub is None

    deadline = time.monotonic() + max(0.01, float(timeout_seconds))
    consecutive_done = 0
    first_done_at: float | None = None
    last_done_sig: tuple[int, Any, Any, int] | None = None
    last_trailing_error: str | None = None
    saw_running = False
    consecutive_idle = 0
    last_idle_sig: tuple[int, str, tuple[int, Any, Any, int] | None, int] | None = None
    polls = 0

    def _timeout_error() -> RuntimeError:
        err_suffix = (
            f" Last Hub ERROR_MESSAGE: {last_trailing_error}"
            if last_trailing_error
            else ""
        )
        return RuntimeError(
            f"Timed out after {timeout_seconds}s waiting for Hub dream conversation "
            f"{conv_id} to complete ({transcript_path}).{err_suffix}"
        )

    while True:
        polls += 1
        run_state: str | None = None
        if not rpc_disabled and coerced_hub is not None:
            remaining_before_rpc = deadline - time.monotonic()
            if remaining_before_rpc <= 0:
                raise _timeout_error()
            rpc_timeout = min(DEFAULT_HUB_RPC_TIMEOUT_SECONDS, max(0.01, remaining_before_rpc))
            run_state, rpc_err = _get_hub_conversation_state(
                coerced_hub,
                conv_id,
                timeout=rpc_timeout,
            )
            if run_state is None and rpc_err in _HUB_PERMANENT_RPC_ERRORS:
                rpc_disabled = True

        info = _inspect_hub_transcript_details(transcript_path)
        now = time.monotonic()
        used_fallback = False

        if run_state in _HUB_ACTIVE_RUN_STATES:
            saw_running = True
            consecutive_idle = 0
            last_idle_sig = None
            consecutive_done = 0
            first_done_at = None
            last_done_sig = None
            last_trailing_error = info.error_detail
        elif run_state == "RUN_STATE_IDLE":
            consecutive_done = 0
            first_done_at = None
            last_done_sig = None
            if info.partial_tail:
                consecutive_idle = 0
                last_idle_sig = None
                last_trailing_error = info.error_detail
            elif info.state == "error":
                raise RuntimeError(
                    f"Antigravity Hub dream conversation {conv_id} failed ({info.error_detail})."
                )
            elif info.error_detail is not None:
                raise RuntimeError(
                    f"Antigravity Hub dream conversation {conv_id} failed "
                    f"(ERROR_MESSAGE: {info.error_detail})."
                )
            elif not saw_running and not info.has_post_user_step:
                # Guard post-creation startup race before agent begins executing.
                consecutive_idle = 0
                last_idle_sig = None
                last_trailing_error = None
            else:
                last_trailing_error = None
                if saw_running and info.state == "done":
                    return {
                        "conversation_id": conv_id,
                        "transcript_path": str(transcript_path),
                        "polls": polls,
                        "steps": info.step_count,
                        "completion_source": "conversation_service",
                    }
                idle_sig = (info.step_count, info.state, info.sig, info.raw_len)
                if idle_sig == last_idle_sig:
                    consecutive_idle += 1
                else:
                    last_idle_sig = idle_sig
                    consecutive_idle = 1
                if consecutive_idle >= idle_confirm_polls:
                    return {
                        "conversation_id": conv_id,
                        "transcript_path": str(transcript_path),
                        "polls": polls,
                        "steps": info.step_count,
                        "completion_source": "conversation_service",
                    }
        else:
            # Transcript-quiescence fallback (no Hub RPC, permanent RPC unavailability,
            # transient RPC failure, or unrecognized runState).
            used_fallback = True
            consecutive_idle = 0
            last_idle_sig = None
            if info.state == "error":
                raise RuntimeError(
                    f"Antigravity Hub dream conversation {conv_id} failed ({info.error_detail})."
                )
            if info.state == "done" and info.sig is not None:
                last_trailing_error = None
                if info.sig == last_done_sig:
                    consecutive_done += 1
                else:
                    last_done_sig = info.sig
                    consecutive_done = 1
                    first_done_at = now
                if (
                    consecutive_done >= min_consecutive
                    and first_done_at is not None
                    and (now - first_done_at) >= required_quiesce
                ):
                    return {
                        "conversation_id": conv_id,
                        "transcript_path": str(transcript_path),
                        "polls": polls,
                        "steps": info.sig[0],
                        "completion_source": "transcript_fallback",
                    }
            else:
                consecutive_done = 0
                first_done_at = None
                last_done_sig = None
                last_trailing_error = info.error_detail

        remaining = deadline - now
        if remaining <= 0:
            raise _timeout_error()

        if run_state == "RUN_STATE_IDLE" and consecutive_idle > 0 and consecutive_idle < idle_confirm_polls:
            if remaining < interval:
                sleep_for = min(remaining, max(0.005, remaining * 0.5))
            else:
                sleep_for = min(interval, remaining)
        elif used_fallback and info.state == "done" and first_done_at is not None:
            time_until_quiesce = max(0.0, required_quiesce - (now - first_done_at))
            if time_until_quiesce > 0 and time_until_quiesce < interval:
                sleep_for = min(remaining, max(0.005, time_until_quiesce))
            elif consecutive_done < min_consecutive and remaining < interval:
                sleep_for = min(remaining, max(0.005, remaining * 0.5))
            else:
                sleep_for = min(interval, remaining)
        else:
            sleep_for = min(interval, remaining)
        time.sleep(sleep_for)


def _resolve_runner_binary(binary: str) -> str:
    if shutil.which(binary):
        return binary
    home = Path.home()
    if binary == "agy":
        candidates: tuple[Path, ...] = (
            home / ".local" / "bin" / "agy",
            home / ".gemini" / "bin" / "agy",
            home / ".gemini" / "antigravity-cli" / "bin" / "agy",
        )
    elif binary == "hermes":
        hermes_roots: list[Path] = []
        hermes_home_env = os.environ.get("HERMES_HOME", "").strip()
        if hermes_home_env:
            hermes_roots.append(Path(os.path.expandvars(hermes_home_env)).expanduser())
        hermes_roots.append(home / ".hermes")
        cand_list: list[Path] = [home / ".local" / "bin" / "hermes"]
        for hroot in hermes_roots:
            cand_list.extend([
                hroot / "hermes-agent" / ".hermes" / "bin" / "hermes",
                hroot / "hermes-agent" / ".venv" / "bin" / "hermes",
                hroot / "hermes-agent" / "venv" / "bin" / "hermes",
            ])
        candidates = tuple(cand_list)
    else:
        candidates = ()

    for cand in candidates:
        try:
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand)
        except OSError:
            continue
    return binary


def _build_child_path(base_path: str | None = None) -> str:
    raw_base = os.environ.get("PATH", "") if base_path is None else base_path
    home = Path.home()
    prepend_dirs: list[str] = []
    if sys.argv and sys.argv[0]:
        try:
            argv0_dir = str(Path(sys.argv[0]).resolve().parent)
            if argv0_dir:
                prepend_dirs.append(argv0_dir)
        except OSError:
            pass
    prepend_dirs.extend([
        str(home / ".local" / "bin"),
        str(home / ".gemini" / "bin"),
    ])
    hermes_bin = home / ".hermes" / "hermes-agent" / ".hermes" / "bin"
    if hermes_bin.is_dir():
        prepend_dirs.append(str(hermes_bin))

    parts: list[str] = []
    for entry in [*prepend_dirs, *(raw_base.split(os.pathsep) if raw_base else [])]:
        if entry and entry not in parts:
            parts.append(entry)
    return os.pathsep.join(parts)


def _prepare_child_env(
    base_env: Mapping[str, str],
    env_updates: Mapping[str, str],
    *,
    runner: str,
) -> dict[str, str]:
    """Build subprocess environment, stripping inherited `ANTIGRAVITY_*` vars for `agy` invocations."""
    full_env = dict(base_env)
    if runner == "antigravity":
        for key in [k for k in list(full_env.keys()) if k.startswith("ANTIGRAVITY_")]:
            full_env.pop(key, None)
    full_env.update(env_updates)
    full_env["PATH"] = _build_child_path(full_env.get("PATH", ""))
    return full_env


def _resolve_dream_model(cfg: NremConfig, model: str | None = None) -> str:
    """Resolve effective consolidation model (`CLI --model` > `NREM_DREAM_MODEL` > `cfg.dream_model`)."""
    if model is not None:
        if not isinstance(model, str):
            raise ValueError(f"Dream model must be a str, got {type(model).__name__}")
        if "\x00" in model:
            raise ValueError("Dream model cannot contain null bytes.")
        raw = model.strip()
        if not raw:
            raise ValueError("Dream model cannot be empty when explicitly specified.")
    else:
        env_model = os.environ.get("NREM_DREAM_MODEL", "")
        if "\x00" in env_model:
            raise ValueError("NREM_DREAM_MODEL cannot contain null bytes.")
        if env_model != "" and not env_model.strip():
            raise ValueError("NREM_DREAM_MODEL cannot be whitespace-only.")
        raw = env_model.strip() or str(getattr(cfg, "dream_model", "") or "").strip()

    if not raw:
        return ""
    if "\x00" in raw or any(ch.isspace() for ch in raw) or raw.startswith("-"):
        raise ValueError(f"Invalid dream model {raw!r}.")
    return raw


def _build_dream_prompt_instruction(cfg: NremConfig, prompt_path: Path) -> str:
    return (
        f"Read and execute {prompt_path} now. "
        f"Resolved nrem paths for this consolidation run: "
        f"memory_dir={cfg.memory_dir}, state_dir={cfg.state_dir}, config_path={cfg.config_path}."
    )


def _resolve_hub_project_id() -> str:
    return os.environ.get("NREM_AGY_PROJECT_ID", "").strip() or "nrem-memory"


def _dream_conversation_title(date_str: str) -> str:
    return f"Nightly Memory Consolidation ({date_str})"


def _build_runner_invocation(
    cfg: NremConfig,
    *,
    runner: str,
    prompt_path: Path,
    date_str: str,
    custom_cmd: str | None,
    model: str | None = None,
    hub_info: HubDaemonInfo | None = None,
) -> tuple[list[str], dict[str, str]]:
    effective_model = _resolve_dream_model(cfg, model)
    prompt_instruction = _build_dream_prompt_instruction(cfg, prompt_path)
    env_updates: dict[str, str] = {
        "NREM_MEMORY_DIR": str(cfg.memory_dir),
        "NREM_STATE_DIR": str(cfg.state_dir),
        "NREM_CONFIG": str(cfg.config_path),
        "NREM_DREAM_ACTIVE": "1",
        "NREM_DREAM_PROMPT": prompt_instruction,
        "NREM_DREAM_PROMPT_PATH": str(prompt_path),
    }
    if effective_model:
        env_updates["NREM_DREAM_MODEL"] = effective_model

    if runner == "antigravity":
        agy_bin = _resolve_runner_binary("agy")
        explicit_project = os.environ.get("NREM_AGY_PROJECT_ID", "").strip()
        if hub_info is not None:
            project_id = _resolve_hub_project_id()
            title = _dream_conversation_title(date_str)
            env_updates.update({
                "ANTIGRAVITY_CSRF_TOKEN": hub_info.csrf_token,
                "ANTIGRAVITY_LS_ADDRESS": f"localhost:{hub_info.hub_port}",
                "ANTIGRAVITY_PROJECT_ID": project_id,
                "ANTIGRAVITY_CONVERSATION_ID": "",
                "ANTIGRAVITY_SOURCE_METADATA": "",
            })
            cmd = [agy_bin, "agentapi", "new-conversation"]
            if effective_model:
                cmd.append(f"--model={effective_model}")
            cmd.extend([f"--title={title}", prompt_instruction])
            return cmd, env_updates

        cmd = [agy_bin, "-p", "--dangerously-skip-permissions"]
        if effective_model:
            cmd.extend(["--model", effective_model])
        default_project_file = Path.home() / ".gemini" / "config" / "projects" / "nrem-memory.json"
        if explicit_project:
            cmd.extend(["--project", explicit_project])
        elif default_project_file.is_file():
            cmd.extend(["--project", "nrem-memory"])
        cmd.append(prompt_instruction)
        return cmd, env_updates

    if runner == "hermes":
        cmd = [
            _resolve_runner_binary("hermes"),
            "chat",
            "-Q",
            "--yolo",
            "--source",
            "tool",
        ]
        if effective_model:
            cmd.extend(["--model", effective_model])
        cmd.extend(["-q", prompt_instruction])
        return cmd, env_updates

    if runner == "custom":
        effective_cmd = (custom_cmd if custom_cmd is not None else cfg.dream_custom_cmd).strip()
        if not effective_cmd:
            raise ValueError("Custom runner requires --cmd or 'dream_custom_cmd' in config.json.")
        return ["/bin/sh", "-c", effective_cmd], env_updates

    raise ValueError(f"Unsupported dream runner {runner!r}; expected one of {SUPPORTED_RUNNERS}.")


def _redact_env(env_updates: Mapping[str, str]) -> dict[str, str]:
    redacted = dict(env_updates)
    for key in list(redacted.keys()):
        upper = key.upper()
        if any(tok in upper for tok in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "CSRF")):
            redacted[key] = "<redacted>"
    return redacted


def _terminate_child_process(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
        return
    except subprocess.TimeoutExpired:
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        pass


def _resolve_runner_timeout(cfg: NremConfig, timeout: float | None) -> float:
    if timeout is not None:
        val = float(timeout)
        if val <= 0:
            raise ValueError("Dream runner timeout must be > 0 seconds.")
        return val
    ttl = float(getattr(cfg, "dream_lock_ttl_seconds", 3600) or 3600)
    if ttl <= 0:
        return DEFAULT_RUNNER_TIMEOUT_SECONDS
    return min(ttl, DEFAULT_RUNNER_TIMEOUT_SECONDS)


def run_dream(
    cfg: NremConfig,
    *,
    runner: str | None = None,
    model: str | None = None,
    custom_cmd: str | None = None,
    dry_run: bool = False,
    timeout: float | None = None,
    poll_interval: float | None = None,
) -> dict[str, Any]:
    """Execute or dry-run a corpus consolidation pass under `<memory_dir>/.dream.lock`."""
    effective_runner = (runner or getattr(cfg, "dream_runner", "antigravity") or "antigravity").strip().lower()
    if effective_runner not in SUPPORTED_RUNNERS:
        raise ValueError(f"Unsupported dream runner {effective_runner!r}; expected one of {SUPPORTED_RUNNERS}.")
    effective_model = _resolve_dream_model(cfg, model)
    effective_timeout = _resolve_runner_timeout(cfg, timeout)
    effective_poll_interval = (
        DEFAULT_HUB_POLL_INTERVAL_SECONDS
        if poll_interval is None
        else max(0.005, float(poll_interval))
    )

    active_proc: subprocess.Popen[str] | None = None
    in_main_thread = threading.current_thread() is threading.main_thread()
    old_sigterm: Any = None
    old_sigint: Any = None
    cleaning_up = False

    def _on_termination_signal(signum: int, _frame: Any) -> None:
        if active_proc is not None and active_proc.poll() is None:
            try:
                os.killpg(active_proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                try:
                    active_proc.terminate()
                except OSError:
                    pass
        if cleaning_up:
            return
        raise _DreamInterrupted(signum)

    if in_main_thread:
        old_sigterm = signal.getsignal(signal.SIGTERM)
        old_sigint = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGTERM, _on_termination_signal)
        signal.signal(signal.SIGINT, _on_termination_signal)

    try:
        lock_info = acquire_dream_lock(cfg)
        if not lock_info["acquired"]:
            return {
                "status": "locked",
                "runner": effective_runner,
                "lock_path": lock_info["lock_path"],
                "holder": lock_info["holder"],
            }

        prompt_path = resolve_dream_prompt_path()
        prompt_text = prompt_path.read_text(encoding="utf-8")
        if not prompt_text.strip():
            raise ValueError(f"Dream prompt file is empty: {prompt_path}")

        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        hub_info = (
            _coerce_hub_info(detect_antigravity_hub())
            if effective_runner == "antigravity"
            else None
        )
        prompt_instruction = _build_dream_prompt_instruction(cfg, prompt_path)
        hub_project_id = _resolve_hub_project_id()
        hub_title = _dream_conversation_title(date_str)
        cmd, env_updates = _build_runner_invocation(
            cfg,
            runner=effective_runner,
            prompt_path=prompt_path,
            date_str=date_str,
            custom_cmd=custom_cmd,
            model=effective_model or None,
            hub_info=hub_info,
        )

        if dry_run:
            _scan_corpus_before_git(cfg.memory_dir)
            git_state = _inspect_git_state(cfg.memory_dir)
            dry_result: dict[str, Any] = {
                "status": "dry-run",
                "runner": effective_runner,
                "model": effective_model,
                "prompt_path": str(prompt_path),
                "memory_dir": str(cfg.memory_dir),
                "lock_path": lock_info["lock_path"],
                "reclaimed_lock": bool(lock_info.get("reclaimed")),
                "timeout_seconds": effective_timeout,
                "command": cmd,
                "env": _redact_env(env_updates),
                "git": git_state,
            }
            if effective_runner == "antigravity":
                dry_result["mode"] = "hub" if hub_info is not None else "standalone"
                if hub_info is not None:
                    dry_result["tags"] = [DREAM_CONVERSATION_TAG]
                    dry_result["auto_archive_clean"] = bool(
                        getattr(cfg, "dream_auto_archive_clean", False)
                    )
            return dry_result

        started_monotonic = time.monotonic()
        stdout_text = ""
        stderr_text = ""
        hub_conv_id: str | None = None
        creation_source: str | None = None
        hub_tagged = False
        hub_tag_error: str | None = None

        run_subprocess = True
        if effective_runner == "antigravity" and hub_info is not None:
            create_timeout = min(DEFAULT_HUB_CREATE_TIMEOUT_SECONDS, effective_timeout)
            created_id, create_err = _create_hub_conversation(
                hub_info,
                project_id=hub_project_id,
                title=hub_title,
                prompt_text=prompt_instruction,
                tags=(DREAM_CONVERSATION_TAG,),
                model=effective_model,
                timeout=create_timeout,
            )
            if created_id is not None:
                hub_conv_id = created_id
                creation_source = "conversation_service"
                hub_tagged = True
                run_subprocess = False
            elif create_err in _HUB_CREATE_FALLBACK_ERRORS:
                creation_source = "agentapi_fallback"
                run_subprocess = True
            else:
                raise RuntimeError(
                    f"Antigravity Hub CreateConversation failed ({create_err})."
                )

        if run_subprocess:
            remaining_subproc_timeout = effective_timeout - (time.monotonic() - started_monotonic)
            if remaining_subproc_timeout <= 0:
                return {
                    "status": "timeout",
                    "runner": effective_runner,
                    "model": effective_model,
                    "returncode": -1,
                    "timeout_seconds": effective_timeout,
                    "stdout": "",
                    "stderr": f"Dream runner timed out after {effective_timeout}s.",
                    "memory_dir": str(cfg.memory_dir),
                }
            full_env = _prepare_child_env(os.environ, env_updates, runner=effective_runner)
            child_cwd = str(cfg.memory_dir) if cfg.memory_dir.is_dir() else None
            active_proc = subprocess.Popen(
                cmd,
                cwd=child_cwd,
                env=full_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout_text, stderr_text = active_proc.communicate(
                    timeout=remaining_subproc_timeout
                )
            except subprocess.TimeoutExpired:
                _terminate_child_process(active_proc)
                out_tail, err_tail = active_proc.communicate()
                return {
                    "status": "timeout",
                    "runner": effective_runner,
                    "model": effective_model,
                    "returncode": -1,
                    "timeout_seconds": effective_timeout,
                    "stdout": out_tail or "",
                    "stderr": err_tail or f"Dream runner timed out after {effective_timeout}s.",
                    "memory_dir": str(cfg.memory_dir),
                }

            returncode = active_proc.returncode if active_proc.returncode is not None else 1
            if returncode != 0:
                return {
                    "status": "failed",
                    "runner": effective_runner,
                    "model": effective_model,
                    "returncode": returncode,
                    "stdout": stdout_text,
                    "stderr": stderr_text,
                    "memory_dir": str(cfg.memory_dir),
                }

        hub_completion: dict[str, Any] | None = None
        if effective_runner == "antigravity" and hub_info is not None:
            conv_id = hub_conv_id if hub_conv_id is not None else _parse_conversation_uuid(stdout_text)
            if creation_source == "agentapi_fallback":
                remaining_before_tag = effective_timeout - (time.monotonic() - started_monotonic)
                if remaining_before_tag > 0:
                    tag_timeout = min(
                        DEFAULT_HUB_RPC_TIMEOUT_SECONDS,
                        max(0.01, remaining_before_tag),
                    )
                    hub_tagged, hub_tag_error = _update_hub_conversation_annotations(
                        hub_info,
                        conv_id,
                        {"tags": [DREAM_CONVERSATION_TAG]},
                        timeout=tag_timeout,
                    )
            transcript_path = (
                Path.home()
                / ".gemini"
                / "antigravity-cli"
                / "brain"
                / conv_id
                / ".system_generated"
                / "logs"
                / "transcript.jsonl"
            )
            elapsed = time.monotonic() - started_monotonic
            remaining_timeout = effective_timeout - elapsed
            if remaining_timeout <= 0:
                raise RuntimeError(
                    f"Timed out after {effective_timeout}s waiting for Hub dream conversation "
                    f"{conv_id} to complete ({transcript_path})."
                )
            hub_completion = poll_hub_conversation_completion(
                transcript_path,
                conv_id=conv_id,
                timeout_seconds=remaining_timeout,
                poll_interval=effective_poll_interval,
                hub_info=hub_info,
            )

        git_snapshot = commit_corpus_git_snapshot(cfg, date_str=date_str)
        hub_archived = False
        hub_archive_error: str | None = None
        if (
            effective_runner == "antigravity"
            and hub_info is not None
            and hub_completion is not None
            and bool(getattr(cfg, "dream_auto_archive_clean", False))
            and git_snapshot.get("status") == "clean"
        ):
            archive_timeout = min(DEFAULT_HUB_RPC_TIMEOUT_SECONDS, max(0.01, effective_timeout))
            hub_archived, hub_archive_error = _update_hub_conversation_annotations(
                hub_info,
                hub_completion["conversation_id"],
                {"archived": True},
                timeout=archive_timeout,
            )

        ok_result: dict[str, Any] = {
            "status": "ok",
            "runner": effective_runner,
            "model": effective_model,
            "returncode": 0,
            "stdout": stdout_text,
            "stderr": stderr_text,
            "memory_dir": str(cfg.memory_dir),
            "git": git_snapshot,
        }
        if hub_completion is not None:
            ok_result["mode"] = "hub"
            ok_result["conversation_id"] = hub_completion["conversation_id"]
            ok_result["transcript_path"] = hub_completion["transcript_path"]
            if "completion_source" in hub_completion:
                ok_result["completion_source"] = hub_completion["completion_source"]
            if creation_source is not None:
                ok_result["creation_source"] = creation_source
            ok_result["tags"] = [DREAM_CONVERSATION_TAG] if hub_tagged else []
            if hub_tag_error is not None:
                ok_result["tag_error"] = hub_tag_error
            ok_result["archived"] = hub_archived
            if hub_archive_error is not None:
                ok_result["archive_error"] = hub_archive_error
        elif effective_runner == "antigravity":
            ok_result["mode"] = "standalone"
        return ok_result
    except _DreamInterrupted as sig_exc:
        if active_proc is not None:
            _terminate_child_process(active_proc)
            if active_proc.stdout is not None:
                active_proc.stdout.close()
            if active_proc.stderr is not None:
                active_proc.stderr.close()
        if sig_exc.signum == signal.SIGINT:
            raise KeyboardInterrupt from None
        raise SystemExit(128 + sig_exc.signum) from None
    finally:
        cleaning_up = True
        try:
            release_dream_lock(cfg)
        finally:
            if in_main_thread:
                if old_sigterm is not None:
                    signal.signal(signal.SIGTERM, old_sigterm)
                if old_sigint is not None:
                    signal.signal(signal.SIGINT, old_sigint)
