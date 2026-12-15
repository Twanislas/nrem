"""XDG-compliant configuration management for nrem."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import socket
import stat
import threading
from typing import Any


def _safe_hostname() -> str:
    raw = socket.gethostname() or "localhost"
    return re.sub(r"[^A-Za-z0-9_.-]", "_", raw)


def _resolve_path(value: Path | str) -> Path:
    """Expand environment variables, user home (`~`), validate, and canonicalize path."""
    if not isinstance(value, (Path, str)):
        raise ValueError(f"Expected path string or Path, got {type(value).__name__}")
    raw_str = str(value)
    if not raw_str.strip():
        raise ValueError("Configuration path cannot be empty")
    if "\x00" in raw_str:
        raise ValueError("Configuration path cannot contain null bytes")

    expanded = os.path.expandvars(raw_str)
    if not expanded.strip():
        raise ValueError(f"Configuration path expanded to empty string: {value!r}")
    if "$" in expanded:
        raise ValueError(f"Unexpanded environment variable token in path: {value!r}")

    user_expanded = os.path.expanduser(expanded)
    if user_expanded.startswith("~"):
        raise ValueError(f"Unexpanded home directory token in path: {value!r}")

    return Path(user_expanded).resolve()


def _default_config_path() -> Path:
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        return _resolve_path(Path(xdg_config) / "nrem" / "config.json")
    return _resolve_path("~/.config/nrem/config.json")


def _default_state_dir() -> Path:
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    if xdg_state:
        return _resolve_path(Path(xdg_state) / "nrem")
    return _resolve_path("~/.local/state/nrem")


def _default_memory_dir() -> Path:
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return _resolve_path(Path(xdg_data) / "nrem" / "memory")
    return _resolve_path("~/.local/share/nrem/memory")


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


def is_group_shared_dir(directory: Path) -> bool:
    """Return True if `directory` has setgid (`S_ISGID`) or group-only write (`S_IWGRP` without `S_IWOTH`)."""
    try:
        st = directory.stat()
    except OSError:
        return False
    mode = st.st_mode
    return bool(mode & stat.S_ISGID) or (
        bool(mode & stat.S_IWGRP) and not bool(mode & stat.S_IWOTH)
    )


def mkdir_shared_aware(target_dir: Path) -> None:
    """Create `target_dir` and parents; apply `0o2775` to created subdirs under group-shared roots."""
    missing: list[Path] = []
    curr = target_dir
    while not curr.exists():
        missing.append(curr)
        parent = curr.parent
        if parent == curr:
            break
        curr = parent

    if not missing:
        return

    shared_group = is_group_shared_dir(curr)
    for directory in reversed(missing):
        directory.mkdir(exist_ok=True)
        if shared_group:
            try:
                os.chmod(directory, 0o2775)
            except OSError:
                try:
                    os.chmod(directory, 0o775)
                except OSError:
                    pass


def _coerce_float(
    data: dict[str, Any],
    key: str,
    default: float,
    *,
    min_value: float | None = None,
) -> float:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"Config key '{key}' expects float, got bool")
    try:
        out = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Config key '{key}' expects float, got {type(val).__name__}"
        ) from exc
    if not math.isfinite(out):
        raise ValueError(f"Config key '{key}' must be a finite float, got {val!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"Config key '{key}' must be >= {min_value}, got {out}")
    return out


def _coerce_int(
    data: dict[str, Any],
    key: str,
    default: int,
    *,
    min_value: int | None = None,
) -> int:
    val = data.get(key)
    if val is None:
        return default
    if isinstance(val, bool):
        raise ValueError(f"Config key '{key}' expects int, got bool")
    if isinstance(val, int):
        out = val
    elif isinstance(val, float):
        if not math.isfinite(val) or not val.is_integer():
            raise ValueError(f"Config key '{key}' expects integer, got {val!r}")
        out = int(val)
    elif isinstance(val, str):
        stripped = val.strip()
        if not stripped or not re.fullmatch(r"[+-]?[0-9]+", stripped):
            raise ValueError(f"Config key '{key}' expects int, got {val!r}")
        out = int(stripped)
    else:
        raise ValueError(
            f"Config key '{key}' expects int, got {type(val).__name__}"
        )
    if min_value is not None and out < min_value:
        raise ValueError(f"Config key '{key}' must be >= {min_value}, got {out}")
    return out


def _coerce_str(data: dict[str, Any], key: str, default: str) -> str:
    val = data.get(key)
    if val is None:
        return default
    if not isinstance(val, str):
        raise ValueError(f"Config key '{key}' expects str, got {type(val).__name__}")
    return val


def _coerce_bool(data: dict[str, Any], key: str, default: bool) -> bool:
    val = data.get(key)
    if val is None:
        return default
    if not isinstance(val, bool):
        raise ValueError(f"Config key '{key}' expects bool, got {type(val).__name__}")
    return val


def _parse_env_bool(env_name: str, default: bool) -> bool:
    raw = os.environ.get(env_name)
    if raw is None:
        return default
    if "\x00" in raw:
        raise ValueError(f"Environment variable '{env_name}' cannot contain null bytes")
    stripped = raw.strip().lower()
    if not stripped:
        return default
    if stripped in ("1", "true", "yes", "on"):
        return True
    if stripped in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"Environment variable '{env_name}' expects boolean (true/false/1/0/yes/no/on/off), "
        f"got {raw!r}"
    )


def _coerce_str_tuple(
    data: dict[str, Any],
    key: str,
    default: tuple[str, ...] = (),
) -> tuple[str, ...]:
    val = data.get(key)
    if val is None:
        return default
    if not isinstance(val, (list, tuple)):
        raise ValueError(
            f"Config key '{key}' expects list of non-empty strings, got {type(val).__name__}"
        )
    items: list[str] = []
    for idx, item in enumerate(val):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"Config key '{key}[{idx}]' expects non-empty str, got {item!r}"
            )
        if "\x00" in item:
            raise ValueError(f"Config key '{key}[{idx}]' cannot contain null bytes")
        items.append(item)
    return tuple(items)


DEFAULT_FOLLOWUP_MAX_WORDS = 18


@dataclass(slots=True)
class NremConfig:
    """Resolved runtime configuration for nrem."""

    config_path: Path = field(default_factory=_default_config_path)
    state_dir: Path = field(default_factory=_default_state_dir)
    memory_dir: Path = field(default_factory=_default_memory_dir)
    ambient_min_sim: float = 0.03
    ambient_rel_sim: float = 0.4
    ambient_top_k: int = 6
    followup_max_words: int = DEFAULT_FOLLOWUP_MAX_WORDS
    max_lines: int = 150
    dream_runner: str = "antigravity"
    dream_model: str = ""
    dream_custom_cmd: str = ""
    dream_lock_ttl_seconds: int = 3600
    stop_exclude_patterns: tuple[str, ...] = ()
    recall_indicator: bool = True
    dream_auto_archive_clean: bool = False

    def __post_init__(self) -> None:
        self.config_path = _resolve_path(self.config_path)
        self.state_dir = _resolve_path(self.state_dir)
        self.memory_dir = _resolve_path(self.memory_dir)

        if (
            isinstance(self.ambient_min_sim, bool)
            or not isinstance(self.ambient_min_sim, (int, float))
            or not math.isfinite(self.ambient_min_sim)
            or self.ambient_min_sim < 0.0
        ):
            raise ValueError(
                f"ambient_min_sim must be a finite float >= 0.0, got {self.ambient_min_sim!r}"
            )
        self.ambient_min_sim = float(self.ambient_min_sim)

        if (
            isinstance(self.ambient_rel_sim, bool)
            or not isinstance(self.ambient_rel_sim, (int, float))
            or not math.isfinite(self.ambient_rel_sim)
            or self.ambient_rel_sim < 0.0
        ):
            raise ValueError(
                f"ambient_rel_sim must be a finite float >= 0.0, got {self.ambient_rel_sim!r}"
            )
        self.ambient_rel_sim = float(self.ambient_rel_sim)

        if (
            isinstance(self.ambient_top_k, bool)
            or not isinstance(self.ambient_top_k, int)
            or self.ambient_top_k < 0
        ):
            raise ValueError(
                f"ambient_top_k must be an int >= 0, got {self.ambient_top_k!r}"
            )

        if (
            isinstance(self.followup_max_words, bool)
            or not isinstance(self.followup_max_words, int)
            or self.followup_max_words < 0
        ):
            raise ValueError(
                f"followup_max_words must be an int >= 0, got {self.followup_max_words!r}"
            )

        if (
            isinstance(self.max_lines, bool)
            or not isinstance(self.max_lines, int)
            or self.max_lines < 4
        ):
            raise ValueError(
                f"max_lines must be an int >= 4, got {self.max_lines!r}"
            )

        if not isinstance(self.dream_runner, str):
            raise ValueError(
                f"dream_runner must be a str, got {type(self.dream_runner).__name__}"
            )
        if not isinstance(self.dream_model, str):
            raise ValueError(
                f"dream_model must be a str, got {type(self.dream_model).__name__}"
            )
        if "\x00" in self.dream_model:
            raise ValueError("dream_model cannot contain null bytes")
        if self.dream_model != "" and not self.dream_model.strip():
            raise ValueError("dream_model must be empty or a non-empty string")
        self.dream_model = self.dream_model.strip()

        if not isinstance(self.dream_custom_cmd, str):
            raise ValueError(
                f"dream_custom_cmd must be a str, got {type(self.dream_custom_cmd).__name__}"
            )

        if (
            isinstance(self.dream_lock_ttl_seconds, bool)
            or not isinstance(self.dream_lock_ttl_seconds, int)
            or self.dream_lock_ttl_seconds <= 0
        ):
            raise ValueError(
                f"dream_lock_ttl_seconds must be an int > 0, got {self.dream_lock_ttl_seconds!r}"
            )

        if not isinstance(self.stop_exclude_patterns, (list, tuple)):
            raise ValueError(
                "stop_exclude_patterns must be a tuple or list of non-empty strings, "
                f"got {type(self.stop_exclude_patterns).__name__}"
            )
        normalized_patterns: list[str] = []
        for idx, pat in enumerate(self.stop_exclude_patterns):
            if not isinstance(pat, str) or not pat.strip():
                raise ValueError(
                    f"stop_exclude_patterns[{idx}] must be a non-empty string, got {pat!r}"
                )
            if "\x00" in pat:
                raise ValueError(f"stop_exclude_patterns[{idx}] cannot contain null bytes")
            normalized_patterns.append(pat)
        self.stop_exclude_patterns = tuple(normalized_patterns)

        if not isinstance(self.recall_indicator, bool):
            raise ValueError(
                f"recall_indicator must be a bool, got {type(self.recall_indicator).__name__}"
            )

        if not isinstance(self.dream_auto_archive_clean, bool):
            raise ValueError(
                "dream_auto_archive_clean must be a bool, "
                f"got {type(self.dream_auto_archive_clean).__name__}"
            )

    @property
    def db_path(self) -> Path:
        return self.state_dir / "index.sqlite"

    @property
    def hook_log_path(self) -> Path:
        return self.state_dir / "hooks.log"


def _resolve_config_target(config_path: Path | str | None = None) -> Path:
    if config_path is not None:
        if not isinstance(config_path, (Path, str)):
            raise ValueError(
                f"config_path expects Path or str, got {type(config_path).__name__}"
            )
        if str(config_path).strip() != "":
            return _resolve_path(config_path)
    env_cfg = os.environ.get("NREM_CONFIG", "").strip()
    if env_cfg:
        return _resolve_path(env_cfg)
    return _default_config_path()


def load_config(
    config_path: Path | str | None = None,
    memory_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
) -> NremConfig:
    """Load configuration with 3-tier XDG precedence.

    Precedence:
      1. Explicit function arguments (`config_path`, `memory_dir`, `state_dir`)
      2. Environment variables (`NREM_CONFIG`, `NREM_MEMORY_DIR`, `NREM_STATE_DIR`,
         `NREM_DREAM_MODEL`, `NREM_RECALL_INDICATOR`, `NREM_DREAM_AUTO_ARCHIVE_CLEAN`)
      3. JSON keys in `config.json`
      4. XDG base directory defaults (`~/.config/nrem/config.json`,
         `~/.local/state/nrem`, `~/.local/share/nrem/memory`)
    """
    resolved_cfg_path = _resolve_config_target(config_path)

    raw_data: dict[str, Any] = {}
    if resolved_cfg_path.exists():
        try:
            loaded = json.loads(resolved_cfg_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in config file {resolved_cfg_path}: {exc}"
            ) from exc
        if not isinstance(loaded, dict):
            raise ValueError(
                f"Config file {resolved_cfg_path} must contain a JSON object"
            )
        raw_data = loaded

    raw_mem = raw_data.get("memory_dir")
    if raw_mem is not None and not isinstance(raw_mem, str):
        raise ValueError(
            f"Config key 'memory_dir' expects str, got {type(raw_mem).__name__}"
        )

    raw_state = raw_data.get("state_dir")
    if raw_state is not None and not isinstance(raw_state, str):
        raise ValueError(
            f"Config key 'state_dir' expects str, got {type(raw_state).__name__}"
        )

    if memory_dir is not None and str(memory_dir).strip() != "":
        resolved_memory_dir = _resolve_path(memory_dir)
    elif os.environ.get("NREM_MEMORY_DIR", "").strip():
        resolved_memory_dir = _resolve_path(os.environ["NREM_MEMORY_DIR"].strip())
    elif isinstance(raw_mem, str) and raw_mem.strip():
        resolved_memory_dir = _resolve_path(raw_mem.strip())
    else:
        resolved_memory_dir = _default_memory_dir()

    if state_dir is not None and str(state_dir).strip() != "":
        resolved_state_dir = _resolve_path(state_dir)
    elif os.environ.get("NREM_STATE_DIR", "").strip():
        resolved_state_dir = _resolve_path(os.environ["NREM_STATE_DIR"].strip())
    elif isinstance(raw_state, str) and raw_state.strip():
        resolved_state_dir = _resolve_path(raw_state.strip())
    else:
        resolved_state_dir = _default_state_dir()

    raw_dream_model = _coerce_str(raw_data, "dream_model", "")
    if "\x00" in raw_dream_model:
        raise ValueError("Config key 'dream_model' cannot contain null bytes")
    if raw_dream_model != "" and not raw_dream_model.strip():
        raise ValueError("Config key 'dream_model' must be empty or a non-empty string")
    env_dream_model = os.environ.get("NREM_DREAM_MODEL", "")
    if "\x00" in env_dream_model:
        raise ValueError("Environment variable 'NREM_DREAM_MODEL' cannot contain null bytes")
    if env_dream_model != "" and not env_dream_model.strip():
        raise ValueError("Environment variable 'NREM_DREAM_MODEL' must not be whitespace-only")
    resolved_dream_model = (
        env_dream_model.strip() if env_dream_model.strip() else raw_dream_model.strip()
    )

    file_recall_indicator = _coerce_bool(raw_data, "recall_indicator", True)
    resolved_recall_indicator = _parse_env_bool(
        "NREM_RECALL_INDICATOR", file_recall_indicator
    )

    file_dream_auto_archive_clean = _coerce_bool(
        raw_data, "dream_auto_archive_clean", False
    )
    resolved_dream_auto_archive_clean = _parse_env_bool(
        "NREM_DREAM_AUTO_ARCHIVE_CLEAN", file_dream_auto_archive_clean
    )

    return NremConfig(
        config_path=resolved_cfg_path,
        state_dir=resolved_state_dir,
        memory_dir=resolved_memory_dir,
        ambient_min_sim=_coerce_float(raw_data, "ambient_min_sim", 0.03, min_value=0.0),
        ambient_rel_sim=_coerce_float(raw_data, "ambient_rel_sim", 0.4, min_value=0.0),
        ambient_top_k=_coerce_int(raw_data, "ambient_top_k", 6, min_value=0),
        followup_max_words=_coerce_int(
            raw_data, "followup_max_words", DEFAULT_FOLLOWUP_MAX_WORDS, min_value=0
        ),
        max_lines=_coerce_int(raw_data, "max_lines", 150, min_value=4),
        dream_runner=_coerce_str(raw_data, "dream_runner", "antigravity"),
        dream_model=resolved_dream_model,
        dream_custom_cmd=_coerce_str(raw_data, "dream_custom_cmd", ""),
        dream_lock_ttl_seconds=_coerce_int(raw_data, "dream_lock_ttl_seconds", 3600, min_value=1),
        stop_exclude_patterns=_coerce_str_tuple(raw_data, "stop_exclude_patterns", ()),
        recall_indicator=resolved_recall_indicator,
        dream_auto_archive_clean=resolved_dream_auto_archive_clean,
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def save_config(
    data: dict[str, Any],
    config_path: Path | str | None = None,
) -> Path:
    """Atomically write or merge JSON configuration (`0o700` dir, `0o600` file)."""
    if not isinstance(data, dict):
        raise TypeError("save_config expects a dict")

    target_path = _resolve_config_target(config_path)
    parent_dir = target_path.parent
    parent_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        parent_dir.chmod(0o700)
    except OSError:
        pass

    merged: dict[str, Any] = {}
    if target_path.exists():
        try:
            existing = json.loads(target_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Malformed JSON in config file {target_path}: {exc}"
            ) from exc
        if not isinstance(existing, dict):
            raise ValueError(
                f"Config file {target_path} must contain a JSON object"
            )
        merged.update(existing)

    merged.update(_json_safe(data))
    payload = (json.dumps(merged, indent=2, sort_keys=True) + "\n").encode("utf-8")

    nonce = os.urandom(4).hex()
    tid = threading.get_native_id()
    tmp_path = (
        parent_dir
        / f".{target_path.name}.tmp.{os.getpid()}.{tid}.{nonce}.{_safe_hostname()}"
    )
    try:
        fd = os.open(
            str(tmp_path),
            os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
            0o600,
        )
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        try:
            target_path.chmod(0o600)
        except OSError:
            pass
    except BaseException:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        raise

    _fsync_dir_best_effort(parent_dir)
    return target_path


def ensure_state_dir(cfg: NremConfig) -> Path:
    """Create `cfg.state_dir` and enforce `0o700` permissions best-effort."""
    cfg.state_dir.mkdir(parents=True, mode=0o700, exist_ok=True)
    try:
        cfg.state_dir.chmod(0o700)
    except OSError:
        pass
    return cfg.state_dir


def ensure_memory_dirs(cfg: NremConfig) -> Path:
    """Create standard writable `topics/` and `projects/` directories under `cfg.memory_dir`."""
    mkdir_shared_aware(cfg.memory_dir / "topics")
    mkdir_shared_aware(cfg.memory_dir / "projects")
    return cfg.memory_dir
