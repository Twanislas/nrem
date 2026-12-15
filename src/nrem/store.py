"""Atomic Markdown storage, frontmatter validation, and provenance tags for nrem."""

from __future__ import annotations

import errno
import hashlib
import os
from pathlib import Path
import re
import socket
import stat
import threading
from typing import Any

from nrem.config import NremConfig, is_group_shared_dir, mkdir_shared_aware


def _assert_no_secrets(text: str) -> None:
    """Lazily import and call `nrem.secrets.assert_no_secrets` on write/validation paths."""
    fn = globals().get("assert_no_secrets")
    if fn is None:
        from nrem.secrets import assert_no_secrets as fn
    fn(text)


def __getattr__(name: str) -> Any:
    if name == "assert_no_secrets":
        from nrem.secrets import assert_no_secrets as _fn

        return _fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

WRITABLE_SUBDIRS = ("topics", "projects")

CONV_TAG_RE = re.compile(
    r"#conv:(?:(?P<harness>[a-z0-9_-]+):)?(?P<id>[A-Za-z0-9_-]{6,64})\b"
)

_FRONTMATTER_KEY_RE = re.compile(r"^[A-Za-z0-9_-]+$")
_BLOCK_SCALAR_MARKERS = frozenset({"|", ">", "|-", ">-", "|+", ">+"})
_FORBIDDEN_LINE_SEP_CHARS = ("\u2028", "\u2029", "\x85", "\v", "\f", "\x00")


class StoreError(Exception):
    """Base exception for nrem Markdown store operations."""


class ValidationError(StoreError):
    """Raised when memory path structure, frontmatter, or line limits fail validation."""


class ConflictError(StoreError):
    """Raised on SHA-256 optimistic concurrency mismatch during atomic write."""

    def __init__(
        self,
        message: str,
        *,
        expected_sha256: str | None = None,
        actual_sha256: str | None = None,
    ) -> None:
        super().__init__(message)
        self.expected_sha256 = expected_sha256
        self.actual_sha256 = actual_sha256


class PathTraversalError(StoreError):
    """Raised when a target path attempts to escape `memory_dir`."""


class MemoryNotFoundError(StoreError, FileNotFoundError):
    """Raised when reading or deleting a memory file that does not exist."""


def _safe_hostname() -> str:
    raw = socket.gethostname() or "localhost"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)


_UNSUPPORTED_FSYNC_ERRNOS = frozenset(
    {
        errno.EINVAL,
        errno.ENOSYS,
        errno.EOPNOTSUPP,
        getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
    }
)
_SFTP_RENAME_EXISTING_ERRNOS = frozenset({errno.EPERM, errno.EEXIST})
_MOUNT_IO_ERRNOS = frozenset(
    {
        errno.EIO,
        errno.ENOTCONN,
        errno.ESTALE,
        errno.ETIMEDOUT,
        errno.EHOSTUNREACH,
        errno.EHOSTDOWN,
        errno.ENETUNREACH,
        errno.ENETDOWN,
    }
)


def _fsync_file_resilient(fd: int) -> None:
    """Sync `fd` to storage, tolerating SSHFS/FUSE mounts lacking `fsync` support."""
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED_FSYNC_ERRNOS:
            raise


def _replace_file_resilient(tmp_path: Path, abs_path: Path, *, suffix: str) -> None:
    """Atomically replace `abs_path` with `tmp_path`, with SFTP v3 rename fallback.

    Always attempts POSIX `os.replace` first. On older SFTP/FUSE mounts lacking
    `posix-rename@openssh.com` (and mounted without `-o workaround=rename`),
    renaming onto an existing regular file raises `EPERM` or `EEXIST`; in that
    narrow case only, stage `abs_path` aside to a sibling `.bak.` path, promote
    `tmp_path` into place (rolling back if promotion fails), and unlink the backup.
    """
    try:
        os.replace(tmp_path, abs_path)
        return
    except OSError as exc:
        if exc.errno not in _SFTP_RENAME_EXISTING_ERRNOS:
            raise
        try:
            st = os.lstat(abs_path)
        except OSError:
            raise exc
        if not stat.S_ISREG(st.st_mode):
            raise

        bak_path = abs_path.parent / f".{abs_path.name}.bak.{suffix}"
        try:
            os.replace(abs_path, bak_path)
        except OSError:
            raise exc

        try:
            os.replace(tmp_path, abs_path)
        except BaseException:
            try:
                os.replace(bak_path, abs_path)
            except OSError:
                pass
            raise

        try:
            os.unlink(bak_path)
        except OSError:
            pass


def _fsync_dir_best_effort(directory: Path) -> None:
    dir_fd = -1
    try:
        dir_fd = os.open(str(directory), os.O_RDONLY)
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass


def _normalize_text(raw_text: str) -> str:
    """Strip leading UTF-8 BOM and normalize `\\r\\n` and bare `\\r` to `\\n`."""
    text = raw_text[1:] if raw_text.startswith("\ufeff") else raw_text
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _split_lf_lines(text: str) -> list[str]:
    """Split strictly on `\\n` (never splitting on Unicode line separators like U+2028)."""
    if not text:
        return []
    if text.endswith("\n"):
        return text[:-1].split("\n")
    return text.split("\n")


def parse_frontmatter(raw_text: str) -> tuple[dict[str, str], str]:
    """Parse simple YAML frontmatter (`--- ... ---`) into `(meta, body)`."""
    normalized = _normalize_text(raw_text)
    if not normalized.startswith("---"):
        return {}, raw_text
    lines = _split_lf_lines(normalized)
    if not lines or lines[0].strip() != "---":
        return {}, raw_text
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw_text

    meta: dict[str, str] = {}
    for line in lines[1:end_idx]:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line[0].isspace() or ":" not in stripped:
            return {}, raw_text
        key, val = stripped.split(":", 1)
        key_clean = key.strip().lower()
        if not _FRONTMATTER_KEY_RE.fullmatch(key_clean):
            return {}, raw_text
        val = val.strip()
        if len(val) >= 2 and (
            (val.startswith('"') and val.endswith('"'))
            or (val.startswith("'") and val.endswith("'"))
        ):
            val = val[1:-1]
        meta[key_clean] = val

    if not meta:
        return {}, raw_text

    body = "\n".join(lines[end_idx + 1 :]).lstrip("\n")
    return meta, body


def extract_title(body: str, rel_path: str) -> str:
    """Extract first Markdown H1 heading or fallback to file stem."""
    for line in _split_lf_lines(_normalize_text(body)):
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return Path(rel_path).stem


from nrem.index import has_cached_memories, is_unmounted_bare_mountpoint  # noqa: E402


def format_conv_tag(conv_id: str, harness: str | None = None) -> str:
    """Format a provenance tag as `#conv:<id>` or `#conv:<harness>:<id>`."""
    clean_id = conv_id.strip()
    if not re.fullmatch(r"[A-Za-z0-9_-]{6,64}", clean_id):
        raise ValidationError(
            f"Invalid conversation id '{conv_id}': expected 6-64 alphanumeric/dash/underscore chars"
        )
    if harness is None or harness.strip() == "":
        return f"#conv:{clean_id}"
    clean_harness = harness.strip().lower()
    if not re.fullmatch(r"[a-z0-9_-]+", clean_harness):
        raise ValidationError(
            f"Invalid harness identifier '{harness}': expected lowercase [a-z0-9_-]+"
        )
    return f"#conv:{clean_harness}:{clean_id}"


def extract_conv_tags(text: str) -> list[tuple[str | None, str]]:
    """Extract unique `(harness, conv_id)` provenance tags in appearance order."""
    seen: list[tuple[str | None, str]] = []
    for match in CONV_TAG_RE.finditer(text):
        item = (match.group("harness"), match.group("id"))
        if item not in seen:
            seen.append(item)
    return seen


def validate_memory_content(content: str, max_lines: int = 150) -> dict[str, str]:
    """Validate secrets, UTF-8 encoding, YAML frontmatter single-line `description`, body, and line limit."""
    _assert_no_secrets(content)
    normalized = _normalize_text(content)
    _assert_no_secrets(normalized)

    try:
        normalized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError(f"Memory content is not valid UTF-8: {exc}") from exc

    if not normalized or not normalized.strip():
        raise ValidationError("Memory content cannot be empty.")

    lines = _split_lf_lines(normalized)
    if len(lines) > max_lines:
        raise ValidationError(
            f"Memory content exceeds maximum length ({len(lines)} lines > {max_lines} max)."
        )

    if not normalized.startswith("---") or lines[0].strip() != "---":
        raise ValidationError(
            "Missing YAML frontmatter: memory files must begin with '---' and include a single-line 'description'."
        )

    end_idx: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValidationError("Unclosed YAML frontmatter block ('---' closing delimiter not found).")

    saw_description_line = False
    for idx in range(1, end_idx):
        raw_line = lines[idx]
        if any(ch in raw_line for ch in _FORBIDDEN_LINE_SEP_CHARS):
            raise ValidationError(
                f"YAML frontmatter line {idx + 1} contains forbidden control or Unicode line separator characters."
            )
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw_line[0].isspace():
            raise ValidationError(
                "Multi-line indented YAML values are not supported in memory frontmatter; keep 'description' on a single line."
            )
        if ":" not in stripped:
            raise ValidationError(
                f"Malformed YAML frontmatter line {idx + 1}: expected 'key: value'."
            )
        key, _ = stripped.split(":", 1)
        key_clean = key.strip().lower()
        if not _FRONTMATTER_KEY_RE.fullmatch(key_clean):
            raise ValidationError(
                f"Invalid YAML frontmatter key '{key.strip()}' on line {idx + 1}."
            )
        if key_clean == "description":
            saw_description_line = True

    meta, body = parse_frontmatter(normalized)
    description = meta.get("description", "").strip()
    if not saw_description_line or not description:
        raise ValidationError(
            "YAML frontmatter must contain a non-empty single-line 'description' field."
        )
    if (
        description in _BLOCK_SCALAR_MARKERS
        or "\n" in description
        or "\r" in description
        or any(ch in description for ch in _FORBIDDEN_LINE_SEP_CHARS)
    ):
        raise ValidationError(
            "YAML frontmatter 'description' must be a single-line string, not a block scalar."
        )

    if not body or not body.strip():
        raise ValidationError("Memory body cannot be empty.")

    return meta


def _check_no_symlinks_under_root(mem_root: Path, lexical_target: Path) -> None:
    """Reject any symlink segment between `mem_root` and `lexical_target`."""
    try:
        rel_parts = lexical_target.relative_to(mem_root).parts
    except ValueError:
        return
    curr = mem_root
    for part in rel_parts:
        curr = curr / part
        if curr.is_symlink():
            raise ValidationError(
                f"Symlinks are not allowed in memory store: '{'/'.join(rel_parts)}'."
            )


def _resolve_inside_memory_dir(
    memory_dir: Path,
    target: str | Path,
    *,
    require_writable_subdir: bool,
) -> tuple[str, Path]:
    raw_str = str(target)
    if "\x00" in raw_str:
        raise ValidationError("Invalid null byte in memory target path.")
    if not raw_str.strip():
        raise ValidationError("Memory target path cannot be empty.")

    try:
        mem_expanded = Path(memory_dir).expanduser()
        mem_input = Path(os.path.normpath(str(mem_expanded)))
        mem_root = mem_expanded.resolve()
        raw_path = Path(raw_str).expanduser()
        lexical = raw_path if raw_path.is_absolute() else (mem_root / raw_path)
        normalized_lexical = Path(os.path.normpath(str(lexical)))
        candidate = lexical.resolve()
    except (RuntimeError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno in _MOUNT_IO_ERRNOS:
            raise
        raise ValidationError(f"Cannot resolve memory path '{target}': {exc}") from exc

    try:
        rel_parts = candidate.relative_to(mem_root).parts
    except ValueError as exc:
        raise PathTraversalError(
            f"Target path '{target}' escapes memory_dir '{mem_root}'."
        ) from exc

    if raw_path.is_absolute():
        try:
            normalized_lexical.relative_to(mem_root)
        except ValueError:
            try:
                rel_from_input = normalized_lexical.relative_to(mem_input)
            except ValueError as exc:
                raise PathTraversalError(
                    f"Target path '{target}' escapes memory_dir '{mem_root}'."
                ) from exc
            normalized_lexical = Path(os.path.normpath(str(mem_root / rel_from_input)))

    try:
        normalized_lexical.relative_to(mem_root)
    except ValueError as exc:
        raise PathTraversalError(
            f"Target path '{target}' escapes memory_dir '{mem_root}'."
        ) from exc

    # Unconditionally block internal symlinks even when `..` segments are present.
    _check_no_symlinks_under_root(mem_root, normalized_lexical)
    if candidate != normalized_lexical:
        raise ValidationError(
            f"Symlinks are not allowed in memory store: '{target}'."
        )

    if not rel_parts:
        raise ValidationError("Target path points to memory_dir root rather than a Markdown file.")

    for part in rel_parts:
        if part.startswith("."):
            raise ValidationError(
                f"Hidden/dotfile path segments are not allowed in memory store: '{'/'.join(rel_parts)}'."
            )

    if require_writable_subdir:
        if len(rel_parts) < 2 or rel_parts[0] not in WRITABLE_SUBDIRS:
            allowed = ", ".join(f"{d}/" for d in WRITABLE_SUBDIRS)
            raise ValidationError(
                f"Memory writes must target {allowed} (got '{'/'.join(rel_parts)}')."
            )

    filename = rel_parts[-1]
    if not filename.endswith(".md") or filename == ".md":
        raise ValidationError(
            f"Memory file path must end with '.md' (got '{'/'.join(rel_parts)}')."
        )

    rel_posix = "/".join(rel_parts)
    return rel_posix, candidate


def resolve_memory_rel_path(memory_dir: Path, target: str | Path) -> tuple[str, Path]:
    """Resolve a writable memory path (`topics/*.md` or `projects/*.md`) inside `memory_dir`."""
    return _resolve_inside_memory_dir(
        memory_dir,
        target,
        require_writable_subdir=True,
    )


def _read_regular_file_bytes(abs_path: Path, rel_posix: str) -> tuple[bytes, int]:
    """Read `abs_path` safely without following symlinks or blocking on FIFOs.

    Returns `(raw_bytes, st_mode_imode)`. Raises `MemoryNotFoundError` if missing,
    or `ValidationError` if `abs_path` is a symlink, directory, FIFO, socket, or device.
    """
    try:
        lst = os.lstat(abs_path)
    except FileNotFoundError as exc:
        raise MemoryNotFoundError(
            f"Memory file not found: '{rel_posix}' ({abs_path})"
        ) from exc

    if not stat.S_ISREG(lst.st_mode):
        raise ValidationError(
            f"Target path '{rel_posix}' is not a regular file."
        )

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        fd = os.open(str(abs_path), flags)
    except FileNotFoundError as exc:
        raise MemoryNotFoundError(
            f"Memory file not found: '{rel_posix}' ({abs_path})"
        ) from exc
    except OSError as exc:
        if exc.errno in _MOUNT_IO_ERRNOS:
            raise
        raise ValidationError(
            f"Cannot safely open regular file '{rel_posix}': {exc}"
        ) from exc

    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise ValidationError(
                f"Target path '{rel_posix}' is not a regular file."
            )
        imode = stat.S_IMODE(fst.st_mode)
        with os.fdopen(fd, "rb") as f:
            fd = -1
            data = f.read()
        return data, imode
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def atomic_write_memory(
    cfg: NremConfig,
    target: str | Path,
    content: str,
    *,
    expected_sha256: str | None = None,
    validate: bool = True,
) -> dict[str, Any]:
    """Atomically validate and write a Markdown memory file with optional SHA-256 OCC."""
    # Always enforce Zero-Secrets even when `validate=False`.
    _assert_no_secrets(content)

    normalized = _normalize_text(content)
    if normalized and not normalized.endswith("\n"):
        normalized += "\n"
    _assert_no_secrets(normalized)

    if not normalized or not normalized.strip():
        raise ValidationError("Memory content cannot be empty.")

    try:
        payload = normalized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError(f"Memory content is not valid UTF-8: {exc}") from exc

    if validate:
        validate_memory_content(normalized, max_lines=cfg.max_lines)

    rel_posix, abs_path = resolve_memory_rel_path(cfg.memory_dir, target)

    if is_unmounted_bare_mountpoint(cfg):
        raise OSError(
            errno.ENOTCONN,
            f"Refusing to write to unmounted bare memory_dir '{cfg.memory_dir}' "
            "while local SQLite index caches existing memories.",
        )

    existing_mode: int | None = None
    try:
        lst = os.lstat(abs_path)
    except FileNotFoundError:
        lst = None

    if lst is not None:
        if not stat.S_ISREG(lst.st_mode):
            raise ValidationError(
                f"Target path '{rel_posix}' exists and is not a regular file."
            )
        existing_mode = stat.S_IMODE(lst.st_mode)

    if expected_sha256 is not None:
        expected_norm = expected_sha256.strip().lower()
        if lst is not None:
            existing_bytes, existing_mode = _read_regular_file_bytes(abs_path, rel_posix)
            current_sha256 = hashlib.sha256(existing_bytes).hexdigest()
        else:
            current_sha256 = ""
        if current_sha256 != expected_norm:
            raise ConflictError(
                f"Optimistic concurrency conflict on '{rel_posix}': "
                f"expected sha256 '{expected_norm}', found '{current_sha256}'.",
                expected_sha256=expected_norm,
                actual_sha256=current_sha256,
            )

    mkdir_shared_aware(abs_path.parent)

    target_mode: int | None = None if existing_mode == 0o777 else existing_mode
    if target_mode is None and is_group_shared_dir(abs_path.parent):
        target_mode = 0o664

    sha256_hex = hashlib.sha256(payload).hexdigest()
    line_count = len(_split_lf_lines(normalized))
    byte_count = len(payload)

    nonce = os.urandom(4).hex()
    tid = threading.get_native_id()
    tmp_suffix = f"{os.getpid()}.{tid}.{nonce}.{_safe_hostname()}"
    tmp_path = abs_path.parent / f".{abs_path.name}.tmp.{tmp_suffix}"
    try:
        fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o666,
        )
        if target_mode is not None:
            try:
                os.fchmod(fd, target_mode)
            except OSError:
                pass
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            _fsync_file_resilient(f.fileno())
        _replace_file_resilient(tmp_path, abs_path, suffix=tmp_suffix)
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    _fsync_dir_best_effort(abs_path.parent)

    return {
        "rel_path": rel_posix,
        "abs_path": str(abs_path),
        "sha256": sha256_hex,
        "lines": line_count,
        "bytes": byte_count,
    }


def delete_memory(
    cfg: NremConfig,
    target: str | Path,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Delete a memory file under `topics/` or `projects/` with optional SHA-256 OCC."""
    rel_posix, abs_path = resolve_memory_rel_path(cfg.memory_dir, target)
    if is_unmounted_bare_mountpoint(cfg):
        raise OSError(
            errno.ENOTCONN,
            f"Refusing to delete '{rel_posix}' from unmounted bare memory_dir '{cfg.memory_dir}' "
            "while local SQLite index caches existing memories.",
        )
    raw_bytes, _ = _read_regular_file_bytes(abs_path, rel_posix)
    old_sha256 = hashlib.sha256(raw_bytes).hexdigest()

    if expected_sha256 is not None:
        expected_norm = expected_sha256.strip().lower()
        if old_sha256 != expected_norm:
            raise ConflictError(
                f"Optimistic concurrency conflict deleting '{rel_posix}': "
                f"expected sha256 '{expected_norm}', found '{old_sha256}'.",
                expected_sha256=expected_norm,
                actual_sha256=old_sha256,
            )

    try:
        abs_path.unlink()
    except FileNotFoundError as exc:
        raise MemoryNotFoundError(
            f"Memory file not found: '{rel_posix}' ({abs_path})"
        ) from exc

    _fsync_dir_best_effort(abs_path.parent)
    return {
        "rel_path": rel_posix,
        "abs_path": str(abs_path),
        "deleted": True,
        "sha256": old_sha256,
    }


def read_memory(cfg: NremConfig, target: str | Path) -> dict[str, Any]:
    """Read any Markdown file inside `cfg.memory_dir` and return parsed metadata + SHA-256."""
    rel_posix, abs_path = _resolve_inside_memory_dir(
        cfg.memory_dir,
        target,
        require_writable_subdir=False,
    )
    if is_unmounted_bare_mountpoint(cfg):
        raise OSError(
            errno.ENOTCONN,
            f"Cannot read '{rel_posix}' from unmounted bare memory_dir '{cfg.memory_dir}' "
            "while local SQLite index caches existing memories.",
        )
    raw_bytes, _ = _read_regular_file_bytes(abs_path, rel_posix)
    sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
    content = raw_bytes.decode("utf-8", errors="replace")
    meta, body = parse_frontmatter(content)

    return {
        "rel_path": rel_posix,
        "abs_path": str(abs_path),
        "content": content,
        "sha256": sha256_hex,
        "meta": meta,
        "body": body,
        "lines": len(_split_lf_lines(_normalize_text(content))),
    }
