"""Hermes MemoryProvider adapter for nrem (Markdown + SQLite FTS5/TF-IDF memory engine).

Exposes exclusive MemoryProvider discovery (`register_memory_provider`) with synchronous
ambient recall (`prefetch` + `recall_status`) and corpus tools (`memory_search`,
`memory_similar`, `memory_read`, `memory_write`, `memory_patch`, `memory_delete`).
"""

from abc import ABC, abstractmethod
import copy
from dataclasses import dataclass
import errno
import importlib.machinery
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import sys
import threading
from types import SimpleNamespace
from typing import Any
import unicodedata

try:
    from hermes_constants import get_hermes_home
except ImportError:
    get_hermes_home = None  # type: ignore[assignment]

try:
    from agent.memory_provider import (
        INDICATOR_GLYPH,
        MemoryProvider,
        RecallStatus,
        is_trivial_prompt,
    )
except ImportError:
    INDICATOR_GLYPH = "🧠"

    @dataclass(frozen=True)
    class RecallStatus:
        """Fallback RecallStatus matching Hermes agent.memory_provider."""

        provider_label: str
        count: int
        glyph: str = INDICATOR_GLYPH

    _FALLBACK_TRIVIAL_PROMPT_RE = re.compile(
        r"^(yes|no|ok|okay|sure|thanks|thank you|y|n|yep|nope|yeah|nah|"
        r"hi|hey|hello|yo|sup|"
        r"continue|go ahead|do it|proceed|got it|cool|nice|great|done|next|lgtm|k)"
        r"[\s!?.:;,\"'~\u2018\u2019\u201c\u201d\u2014\u2013\u2026()\[\]{}<>*&^%$#@!+=`\u00a0]*$",
        re.IGNORECASE,
    )

    def is_trivial_prompt(text: str | None) -> bool:
        """Return True for empty input, slash commands, and bare acknowledgements."""
        stripped = (text or "").strip()
        if not stripped or stripped.startswith("/"):
            return True
        return bool(_FALLBACK_TRIVIAL_PROMPT_RE.match(stripped))

    class MemoryProvider(ABC):
        """Fallback MemoryProvider ABC matching Hermes agent.memory_provider."""

        pre_compress_checkpoint_api_version = 1

        @property
        @abstractmethod
        def name(self) -> str:
            """Short identifier for this provider."""

        @abstractmethod
        def is_available(self) -> bool:
            """Return True if configured and ready."""

        @abstractmethod
        def initialize(self, session_id: str, **kwargs: Any) -> None:
            """Initialize provider state for a session."""

        def system_prompt_block(self) -> str:
            return ""

        def prefetch(self, query: str, *, session_id: str = "", **kwargs: Any) -> str:
            return ""

        def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
            return None

        def recall_status(self) -> RecallStatus | None:
            return None

        def sync_turn(
            self,
            user_content: str,
            assistant_content: str,
            *,
            session_id: str = "",
            messages: list[dict[str, Any]] | None = None,
            turn_author: dict[str, Any] | None = None,
        ) -> None:
            return None

        @abstractmethod
        def get_tool_schemas(self) -> list[dict[str, Any]]:
            """Return OpenAI function-calling tool schemas."""

        def handle_tool_call(
            self, tool_name: str, args: dict[str, Any], **kwargs: Any
        ) -> str:
            raise NotImplementedError(
                f"Provider {self.name} does not handle tool {tool_name}"
            )

        def shutdown(self) -> None:
            return None

        def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
            return None

        def on_session_switch(
            self,
            new_session_id: str,
            *,
            parent_session_id: str = "",
            reset: bool = False,
            rewound: bool = False,
            **kwargs: Any,
        ) -> None:
            return None

        def get_config_schema(self) -> list[dict[str, Any]]:
            return []

        def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
            return None

        def backup_paths(self) -> list[str]:
            return []

        def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
            return {"values": {}, "placeholders": {}}

        def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
            raise NotImplementedError(
                f"memory provider {self.name} declares storage=provider but cannot write it"
            )


_PLUGIN_DIR = Path(__file__).resolve().parent
_BOOTSTRAP_LOCK = threading.RLock()
_BOOTSTRAP_INJECTED_PATHS: set[str] = set()
_CORE_CACHE: dict[Path, SimpleNamespace] = {}


def register(ctx: Any) -> None:
    """Register a fresh NremMemoryProvider instance per session/profile."""
    ctx.register_memory_provider(NremMemoryProvider(plugin_ctx=ctx))


def _resolve_nrem_candidates(plugin_dir: Path | str | None = None) -> tuple[Path, list[Path]]:
    """Resolve candidate `nrem` import roots for `plugin_dir`.

    Prefers `<repo_root>/src` over `<plugin_dir>/vendor` when `<repo_root>/pyproject.toml`
    exists and `NREM_FORCE_VENDOR != "1"`; otherwise prefers `<plugin_dir>/vendor`.
    """
    base = Path(plugin_dir).resolve() if plugin_dir is not None else _PLUGIN_DIR
    vendor_dir = base / "vendor"
    repo_root = base.parents[1] if len(base.parents) >= 2 else None
    repo_src_dir = repo_root / "src" if repo_root is not None else None

    has_vendor = (
        not vendor_dir.is_symlink()
        and (vendor_dir / "nrem" / "__init__.py").is_file()
        and not (vendor_dir / "nrem").is_symlink()
    )
    has_repo_src = (
        repo_src_dir is not None
        and not repo_src_dir.is_symlink()
        and (repo_src_dir / "nrem" / "__init__.py").is_file()
        and not (repo_src_dir / "nrem").is_symlink()
    )
    prefer_repo_src = (
        repo_root is not None
        and not (repo_root / "pyproject.toml").is_symlink()
        and (repo_root / "pyproject.toml").is_file()
        and os.environ.get("NREM_FORCE_VENDOR", "").strip() != "1"
    )

    candidates: list[Path] = []
    if prefer_repo_src:
        if has_repo_src and repo_src_dir is not None:
            candidates.append(repo_src_dir)
        if has_vendor:
            candidates.append(vendor_dir)
    else:
        if has_vendor:
            candidates.append(vendor_dir)
        if has_repo_src and repo_src_dir is not None:
            candidates.append(repo_src_dir)
    return base, candidates


def _is_foreign_vendor_entry(entry: str, current_vendor_dir: Path) -> bool:
    """Return True when a `sys.path` entry points to another plugin's `vendor` directory."""
    if not entry:
        return False
    try:
        resolved = Path(entry).resolve()
    except OSError:
        return False
    if resolved == current_vendor_dir:
        return False
    return resolved.name == "vendor" and (resolved / "nrem" / "__init__.py").is_file()


def _bootstrap_nrem_path(plugin_dir: Path | str | None = None) -> Path | None:
    """Configure `sys.path` with repo-first priority in-tree and vendor-first when installed."""
    with _BOOTSTRAP_LOCK:
        base, candidates = _resolve_nrem_candidates(plugin_dir)
        current_vendor = (base / "vendor").resolve()

        cleaned_sys_path: list[str] = []
        for existing in sys.path:
            if existing in _BOOTSTRAP_INJECTED_PATHS:
                continue
            if _is_foreign_vendor_entry(existing, current_vendor):
                continue
            cleaned_sys_path.append(existing)

        _BOOTSTRAP_INJECTED_PATHS.clear()
        sys.path[:] = cleaned_sys_path

        for candidate in reversed(candidates):
            cand_str = str(candidate)
            while cand_str in sys.path:
                sys.path.remove(cand_str)
            sys.path.insert(0, cand_str)
            _BOOTSTRAP_INJECTED_PATHS.add(cand_str)

        return candidates[0] if candidates else None


def _load_nrem_core(plugin_dir: Path | str | None = None) -> SimpleNamespace:
    """Import `nrem` core modules isolated per `plugin_dir` without cross-profile poisoning."""
    with _BOOTSTRAP_LOCK:
        base, candidates = _resolve_nrem_candidates(plugin_dir)
        current_vendor = (base / "vendor").resolve()
        ambient_sys_path = [
            entry
            for entry in sys.path
            if entry not in _BOOTSTRAP_INJECTED_PATHS
            and not _is_foreign_vendor_entry(entry, current_vendor)
        ]

        if candidates:
            expected_init = (candidates[0] / "nrem" / "__init__.py").resolve()
        else:
            spec = importlib.machinery.PathFinder.find_spec("nrem", ambient_sys_path)
            if spec is None or not spec.origin:
                raise ModuleNotFoundError(
                    f"No module named 'nrem' (plugin at {base} has no bundled vendor/nrem)"
                )
            expected_init = Path(spec.origin).resolve()

        cached = _CORE_CACHE.get(expected_init)
        if cached is not None:
            return cached

        loaded_pkg = sys.modules.get("nrem")
        if loaded_pkg is not None:
            loaded_file = getattr(loaded_pkg, "__file__", None)
            same_origin = False
            if loaded_file:
                try:
                    same_origin = Path(loaded_file).resolve() == expected_init
                except OSError:
                    same_origin = False
            if not same_origin:
                for mod_name in [
                    key for key in list(sys.modules) if key == "nrem" or key.startswith("nrem.")
                ]:
                    sys.modules.pop(mod_name, None)

        saved_sys_path = list(sys.path)
        try:
            search_paths = [str(c) for c in candidates]
            sys.path[:] = search_paths + [p for p in ambient_sys_path if p not in search_paths]
            from nrem import config, index, secrets, store
        finally:
            sys.path[:] = saved_sys_path

        core_ns = SimpleNamespace(
            config=config,
            index=index,
            secrets=secrets,
            store=store,
        )
        _CORE_CACHE[expected_init] = core_ns
        return core_ns


def _strip_yaml_scalar(raw_val: str) -> str:
    """Unquote or strip inline YAML comments from a scalar value."""
    val = raw_val.strip()
    if not val:
        return ""
    if val[0] == '"':
        buf: list[str] = []
        idx = 1
        while idx < len(val):
            ch = val[idx]
            if ch == "\\" and idx + 1 < len(val):
                buf.append(val[idx + 1])
                idx += 2
                continue
            if ch == '"':
                return "".join(buf)
            buf.append(ch)
            idx += 1
        return val[1:]
    if val[0] == "'":
        buf = []
        idx = 1
        while idx < len(val):
            ch = val[idx]
            if ch == "'" and idx + 1 < len(val) and val[idx + 1] == "'":
                buf.append("'")
                idx += 2
                continue
            if ch == "'":
                return "".join(buf)
            buf.append(ch)
            idx += 1
        return val[1:]
    # Strip unquoted `# comment` preceded by whitespace
    comment_match = re.search(r"\s+#", val)
    if comment_match is not None:
        val = val[: comment_match.start()].rstrip()
    if val.lower() in ("null", "~"):
        return ""
    return val


def _parse_nested_yaml_memory_nrem(raw_text: str) -> dict[str, str]:
    """Stdlib indentation parser extracting `memory.nrem.{memory_dir,state_dir,config_path}`."""
    extracted: dict[str, str] = {}
    in_memory = False
    memory_indent = 0
    in_nrem = False
    nrem_indent = 0

    for raw_line in raw_text.splitlines():
        expanded_tabs = raw_line.expandtabs(2)
        stripped = expanded_tabs.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(expanded_tabs) - len(expanded_tabs.lstrip(" "))

        if in_memory and indent <= memory_indent:
            in_memory = False
            in_nrem = False

        if in_nrem and indent <= nrem_indent:
            in_nrem = False

        if not in_memory:
            if indent == 0 and ":" in stripped:
                top_key, top_rest = stripped.split(":", 1)
                if top_key.strip() == "memory" and not _strip_yaml_scalar(top_rest):
                    in_memory = True
                    memory_indent = indent
                    in_nrem = False
            continue

        if not in_nrem:
            if ":" in stripped:
                sub_key, sub_rest = stripped.split(":", 1)
                clean_rest = _strip_yaml_scalar(sub_rest)
                if sub_key.strip() == "nrem" and clean_rest in ("", "{}"):
                    in_nrem = True
                    nrem_indent = indent
            continue

        if ":" not in stripped:
            continue
        leaf_key, leaf_val = stripped.split(":", 1)
        clean_key = leaf_key.strip()
        clean_val = _strip_yaml_scalar(leaf_val)
        if clean_key in ("memory_dir", "state_dir", "config_path") and clean_val:
            extracted[clean_key] = clean_val

    return extracted


def _read_hermes_nrem_yaml_config(hermes_home: Path | str | None) -> dict[str, str]:
    """Read optional `memory.nrem` overrides from `<hermes_home>/config.yaml`."""
    if hermes_home is None or not str(hermes_home).strip():
        return {}
    try:
        cfg_yaml = Path(os.path.expanduser(os.path.expandvars(str(hermes_home).strip()))) / "config.yaml"
        if not cfg_yaml.is_file():
            return {}
        raw_text = cfg_yaml.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}

    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        yaml = None

    if yaml is not None:
        try:
            loaded = yaml.safe_load(raw_text)
        except Exception:
            loaded = None
        if isinstance(loaded, dict):
            mem_block = loaded.get("memory")
            if isinstance(mem_block, dict):
                nrem_block = mem_block.get("nrem")
                if isinstance(nrem_block, dict):
                    out: dict[str, str] = {}
                    for key in ("memory_dir", "state_dir", "config_path"):
                        val = nrem_block.get(key)
                        if isinstance(val, (str, Path)) and str(val).strip():
                            out[key] = str(val).strip()
                    return out
            return {}

    return _parse_nested_yaml_memory_nrem(raw_text)


def _active_hermes_home(bound_home: Path | str | None = None) -> str | None:
    """Resolve active `HERMES_HOME`: bound instance home -> `hermes_constants.get_hermes_home()` -> env."""
    if bound_home is not None and str(bound_home).strip():
        return str(bound_home).strip()
    hc_mod = sys.modules.get("hermes_constants")
    getter = getattr(hc_mod, "get_hermes_home", None) if hc_mod is not None else None
    if getter is None:
        getter = get_hermes_home
    if callable(getter):
        try:
            ctx_val = getter()
        except Exception:
            ctx_val = None
        if ctx_val is not None and str(ctx_val).strip():
            return str(ctx_val).strip()
    env_home = os.environ.get("HERMES_HOME", "").strip()
    return env_home or None


def _resolve_hermes_home_info(hermes_home: Path | str | None) -> tuple[Path | None, bool]:
    """Return `(resolved_hermes_home, is_non_default_profile)`."""
    if hermes_home is None or not str(hermes_home).strip():
        return None, False
    raw = os.path.expanduser(os.path.expandvars(str(hermes_home).strip()))
    resolved_home = Path(raw).resolve()
    default_home = (Path.home() / ".hermes").resolve()
    return resolved_home, (resolved_home != default_home)


_CONFIG_FIELD_KEYS = frozenset({"memory_dir", "state_dir", "config_path"})


def _validate_config_path_value(value: Any, field_name: str) -> tuple[str, Path]:
    """Validate a config path field value, returning `(stripped_raw, resolved_path)`."""
    if isinstance(value, bool) or not isinstance(value, (str, Path)):
        raise ValueError(
            f"Field '{field_name}' must be a string path or None, got {type(value).__name__}."
        )
    raw_str = str(value)
    if "\x00" in raw_str:
        raise ValueError(f"Field '{field_name}' cannot contain null bytes.")
    if "\n" in raw_str or "\r" in raw_str:
        raise ValueError(f"Field '{field_name}' cannot contain newline characters.")
    cleaned = raw_str.strip()
    if not cleaned:
        raise ValueError(f"Field '{field_name}' cannot be empty.")

    expanded = os.path.expandvars(cleaned)
    if not expanded.strip():
        raise ValueError(f"Field '{field_name}' expanded to empty string: {value!r}")
    if "$" in expanded:
        raise ValueError(
            f"Unexpanded environment variable token in '{field_name}': {value!r}"
        )

    user_expanded = os.path.expanduser(expanded)
    if user_expanded.startswith("~"):
        raise ValueError(
            f"Unexpanded home directory token in '{field_name}': {value!r}"
        )

    return cleaned, Path(user_expanded).resolve()


def _xdg_default_config_path() -> Path:
    env_cfg = os.environ.get("NREM_CONFIG", "").strip()
    if env_cfg:
        return _validate_config_path_value(env_cfg, "config_path")[1]
    xdg_config = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg_config:
        return _validate_config_path_value(
            Path(xdg_config) / "nrem" / "config.json", "config_path"
        )[1]
    return _validate_config_path_value("~/.config/nrem/config.json", "config_path")[1]


def _xdg_default_state_dir() -> Path:
    env_state = os.environ.get("NREM_STATE_DIR", "").strip()
    if env_state:
        return _validate_config_path_value(env_state, "state_dir")[1]
    xdg_state = os.environ.get("XDG_STATE_HOME", "").strip()
    if xdg_state:
        return _validate_config_path_value(Path(xdg_state) / "nrem", "state_dir")[1]
    return _validate_config_path_value("~/.local/state/nrem", "state_dir")[1]


def _xdg_default_memory_dir() -> Path:
    env_mem = os.environ.get("NREM_MEMORY_DIR", "").strip()
    if env_mem:
        return _validate_config_path_value(env_mem, "memory_dir")[1]
    xdg_data = os.environ.get("XDG_DATA_HOME", "").strip()
    if xdg_data:
        return _validate_config_path_value(
            Path(xdg_data) / "nrem" / "memory", "memory_dir"
        )[1]
    return _validate_config_path_value("~/.local/share/nrem/memory", "memory_dir")[1]


def _read_json_object_strict(path: Path) -> dict[str, Any]:
    """Read a JSON object from `path`; return `{}` if absent, raise `ValueError` if corrupt/non-dict."""
    if not path.exists():
        return {}
    if path.is_dir():
        raise ValueError(f"Config path '{path}' is a directory, expected a JSON file.")
    raw_text = path.read_text(encoding="utf-8")
    loaded = json.loads(raw_text)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file '{path}' must contain a JSON object.")
    return loaded


def _write_json_object_atomic(target_path: Path, data: dict[str, Any]) -> Path:
    """Atomically write a JSON object to `target_path` (`0o700` for newly created dirs, `0o600` file, fsync)."""
    parent_dir = target_path.parent
    missing_dirs: list[Path] = []
    cur = parent_dir
    while not cur.exists():
        missing_dirs.append(cur)
        if cur.parent == cur:
            break
        cur = cur.parent
    for directory in reversed(missing_dirs):
        directory.mkdir(mode=0o700, exist_ok=True)
        try:
            directory.chmod(0o700)
        except OSError:
            pass

    payload = (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
    nonce = os.urandom(4).hex()
    tid = threading.get_native_id()
    tmp_path = parent_dir / f".{target_path.name}.tmp.{os.getpid()}.{tid}.{nonce}"
    try:
        fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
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

    dir_fd = -1
    try:
        dir_fd = os.open(str(parent_dir), os.O_RDONLY)
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        if dir_fd >= 0:
            try:
                os.close(dir_fd)
            except OSError:
                pass
    return target_path


def _read_profile_config_path_pointer(resolved_hhome: Path | None) -> str:
    """Return optional explicit `config_path` stored in `<hermes_home>/nrem.json`, else `""`."""
    if resolved_hhome is None:
        return ""
    profile_json = resolved_hhome / "nrem.json"
    try:
        if not profile_json.is_file():
            return ""
        loaded = json.loads(profile_json.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return ""
    if not isinstance(loaded, dict):
        return ""
    val = loaded.get("config_path")
    return val.strip() if isinstance(val, str) and val.strip() else ""


def _profile_nrem_json_has_state_dir(profile_cfg_path: Path) -> bool:
    """Return True if `<hermes_home>/nrem.json` explicitly sets a non-empty `state_dir`."""
    try:
        loaded = json.loads(profile_cfg_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(loaded, dict):
        return False
    val = loaded.get("state_dir")
    return isinstance(val, str) and bool(val.strip())


def _resolve_provider_config(
    core: SimpleNamespace,
    *,
    hermes_home: Path | str | None = None,
    config_path: Path | str | None = None,
    memory_dir: Path | str | None = None,
    state_dir: Path | str | None = None,
    extra_yaml_overrides: dict[str, Any] | None = None,
) -> Any:
    """Resolve `NremConfig` honoring explicit kwargs, `<hermes_home>/config.yaml`, and profile isolation."""
    yaml_cfg = _read_hermes_nrem_yaml_config(hermes_home)
    if isinstance(extra_yaml_overrides, dict):
        for key in ("memory_dir", "state_dir", "config_path"):
            val = extra_yaml_overrides.get(key)
            if isinstance(val, (str, Path)) and str(val).strip():
                yaml_cfg[key] = str(val).strip()

    resolved_hhome, is_non_default = _resolve_hermes_home_info(hermes_home)
    profile_cfg_pointer = _read_profile_config_path_pointer(resolved_hhome)
    has_explicit_cfg = (
        (config_path is not None and str(config_path).strip() != "")
        or bool(yaml_cfg.get("config_path"))
        or bool(profile_cfg_pointer)
        or bool(os.environ.get("NREM_CONFIG", "").strip())
    )

    eff_config_path: Path | str | None
    if config_path is not None and str(config_path).strip() != "":
        eff_config_path = config_path
    elif profile_cfg_pointer:
        eff_config_path = profile_cfg_pointer
    elif yaml_cfg.get("config_path"):
        eff_config_path = yaml_cfg["config_path"]
    elif os.environ.get("NREM_CONFIG", "").strip():
        eff_config_path = None
    elif is_non_default and resolved_hhome is not None and (resolved_hhome / "nrem.json").is_file():
        eff_config_path = resolved_hhome / "nrem.json"
    else:
        eff_config_path = None

    eff_memory_dir: Path | str | None
    if memory_dir is not None and str(memory_dir).strip() != "":
        eff_memory_dir = memory_dir
    elif yaml_cfg.get("memory_dir"):
        eff_memory_dir = yaml_cfg["memory_dir"]
    else:
        eff_memory_dir = None

    eff_state_dir: Path | str | None
    if state_dir is not None and str(state_dir).strip() != "":
        eff_state_dir = state_dir
    elif yaml_cfg.get("state_dir"):
        eff_state_dir = yaml_cfg["state_dir"]
    elif os.environ.get("NREM_STATE_DIR", "").strip():
        eff_state_dir = None
    elif is_non_default and resolved_hhome is not None and not has_explicit_cfg:
        profile_json = resolved_hhome / "nrem.json"
        if profile_json.is_file() and _profile_nrem_json_has_state_dir(profile_json):
            eff_state_dir = None
        else:
            eff_state_dir = resolved_hhome / "state" / "nrem"
    elif (
        is_non_default
        and resolved_hhome is not None
        and profile_cfg_pointer
        and not (config_path is not None and str(config_path).strip() != "")
    ):
        try:
            _, pointed_cfg = _validate_config_path_value(profile_cfg_pointer, "config_path")
        except ValueError:
            pointed_cfg = None
        if (
            pointed_cfg is not None
            and pointed_cfg.is_file()
            and _profile_nrem_json_has_state_dir(pointed_cfg)
        ):
            eff_state_dir = None
        else:
            eff_state_dir = resolved_hhome / "state" / "nrem"
    else:
        eff_state_dir = None

    return core.config.load_config(
        config_path=eff_config_path,
        memory_dir=eff_memory_dir,
        state_dir=eff_state_dir,
    )


_HERMES_AMBIENT_HEADER = (
    "nrem recall index (metadata-only one-line descriptions, NOT full file contents — "
    "call memory_read for full file contents before relying on a note, unless the user asked you not to)."
)

_SYSTEM_PROMPT_RUN_RE = re.compile(
    r"^\s*(?:@\S*|(?:read\s+and\s+execute|read\s+and\s+run|execute|run|follow|read)\s+\S*)"
    r"(?:DREAM_PROMPT|MEMORY_BOOTSTRAP|MEMORY_STUDY)\.md\b",
    re.IGNORECASE,
)

# Catches literal `[redacted]` (any case) and Hermes `_redact_for_provider` egress scrub
# residues (`[REDACTED PRIVATE KEY]`, `«redacted...»`, `DB_PASSWORD=***`, `--password=RealPr...d99x`,
# `postgresql://user:***@db`, `123456789:***`, `github...fXYZ`, `gsk_ab...3456`, etc.)
# so scrubbed credentials or mangled placeholders fail closed with actionable guidance.
_REDACTED_LITERAL_RE = re.compile(
    r"(?i)\[redacted(?:\b|[:\s_-][^\]]*)?\]"
    r"|«redacted[^»]*»"
    r"|\[redaction-unavailable\]"
)
_SCRUBBED_VENDOR_MASK_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:"
    r"github(?:_pat_)?"
    r"|gh[pousr]_"
    r"|gl(?:pat-|oas-|dt-|rt-|rtr-|cbt-|ptt-|ft-|imt-|agen|soat|ffct|wt-)"
    r"|GR1348"
    r"|gsk_"
    r"|pplx-"
    r"|xai-"
    r"|ctx7sk"
    r"|sk[-_]"
    r"|rk_liv"
    r"|pk-lf-"
    r"|hf_"
    r"|tskey-"
    r"|ntn_"
    r"|lin_ap"
    r"|dckr_p"
    r"|npm_"
    r"|pypi-"
    r"|hv[sbr]\."
    r"|SG\."
    r"|xox[baprse]-"
    r"|xapp-\d"
    r"|eyJ[A-Za-z0-9_-]{3}"
    r"|A[KS]IA[0-9A-Z]{2}"
    r"|AIza[0-9A-Za-z_-]{2}"
    r"|whsec_"
    r"|do[po]_v1"
    r"|bb_liv"
    r"|am_(?:org_)?"
    r"|tvly-"
    r"|fal_"
    r"|fc-"
    r"|r8_"
    r"|exa_"
    r"|syt_"
    r"|hsk-"
    r"|mem0_"
    r"|brv_"
    r"|fw[-_]"
    r"|fpk_"
    r"|gAAAA"
    r"|AGE-SE"
    r"|LS0tLS"
    r")[A-Za-z0-9_.-]{0,12}\.\.\.[A-Za-z0-9_+=-]{2,8}"
    r"|retain(?:db_[A-Za-z0-9]{0,10})?\.\.\.[A-Za-z0-9]{4}"
    r")(?![A-Za-z0-9_-])"
)
_CRED_BOUNDED_WORD = (
    r"(?:"
    r"(?<![A-Za-z0-9])(?i:"
    r"password|passwd|passphrase|passcode|passkey|pass|pwd|pw|pgpassword|mysql_pwd|sshpass"
    r"|apikey|secretkey|accesskey|privatekey|signingkey|encryptionkey|encryptkey"
    r"|masterkey|hmackey|symmetric_key|accountkey|sharedaccesskey|sharedaccesssignature"
    r"|authkey|(?:client[_.-]?)?key[_.-]?(?:data|material)|clientsecret|key"
    r"|secret[_.-]?(?:value|input|data|text)|rawsecret|secret"
    r"|authtoken|accesstoken|refreshtoken|sessiontoken|idtoken|bearertoken|apitoken|bottoken|csrftoken|hermes-session|token"
    r"|userpass|userinfo|basicauth|proxyauth|auth|bearer|credential"
    r"|jwt|session|signature|x-amz-signature|x-goog-signature|sig"
    r"|(?:auth|oauth|pass|otp|totp|mfa|2fa|pin|recovery|backup|verify|verification|security|invite|access|client|one[_.-]?time)[_.-]?code"
    r")"
    r"|(?<=[a-z0-9])(?:"
    r"Pass(?:word|wd|phrase|code|key)?|Pwd|Pw|Key(?:Data|Material)?|Secret(?:Value|Input|Data|Text)?|Token|Auth|Bearer|Credential|Jwt|Session|Signature|Sig"
    r"|(?:Auth|Oauth|OAuth|Otp|Totp|Mfa|Pin|Recovery|Backup|Verify|Verification|Security|Invite|Access|Client)Code"
    r")"
    r")(?i:s)?(?i:(?:[_.-]?(?:v?\d+|prod|production|stag|staging|dev|test|local|ro|rw|live|primary|secondary|backup|old|new|raw|b64|hex|pem))?)"
    r"|(?<![A-Za-z0-9_.-])(?i:codes?)"
)
_SCRUBBED_ASSIGNMENT_MASK_RE = re.compile(
    r"(?:"
    + _CRED_BOUNDED_WORD
    + r")['\"]?[ \t]*[:=][ \t]*['\"]?"
    r"(?:\*{3,}(?![A-Za-z0-9_*])|[A-Za-z0-9._~-]+:\*{3,}(?![A-Za-z0-9_*])|[^\s'\":=*]{3,10}\.\.\.[^\s'\"*]{2,8})"
)
_SCRUBBED_CLI_FLAG_MASK_RE = re.compile(
    r"(?i)(?<![\w-])(?:"
    r"--?(?:[A-Za-z0-9]+[-_])*(?:password|passwd|passphrase|pass|pwd|pw|secret|key|token|bearer|credential|apikey|clientsecret)s?[=\s]+['\"]?(?:\*{3,}(?![A-Za-z0-9_*])|[^\s'\"*]{3,10}\.\.\.[^\s'\"*]{2,8})"
    r"|(?:docker|podman|nerdctl)\s+login\b[^\n;|&]*?\s-p\s*['\"]?(?:\*{3,}(?![A-Za-z0-9_*])|[^\s'\"*]{3,10}\.\.\.[^\s'\"*]{2,8})"
    r")"
)
_SCRUBBED_URL_MASK_RE = re.compile(
    r"(?:[a-zA-Z][a-zA-Z0-9+.-]*://(?:[^/\s:@\"']*:)?|(?<![:\w])//[^/\s:@\"']+:)"
    r"(?:\*{3,}|[^\s/@:\"'<>]{3,10}\.\.\.[^\s/@:\"'<>]{2,8})@"
)
_SCRUBBED_HEADER_MASK_RE = re.compile(
    r"(?i)(?:"
    r"(?:Proxy-)?Authorization[ \t]*:[ \t]*(?:[A-Za-z][A-Za-z0-9.+-]*[ \t]+)?(?:\*{3,}(?![A-Za-z0-9_*])|\[redacted\]|[^\s\"'*]{3,10}\.\.\.[^\s\"'*]{2,8})"
    r"|(?:x-api-key|x-goog-api-key|api-key|apikey|x-api-token|x-auth-token|x-access-token)[ \t]*:[ \t]*(?:\*{3,}(?![A-Za-z0-9_*])|\[redacted\]|[^\s\"'*]{3,10}\.\.\.[^\s\"'*]{2,8})"
    r")"
)
_SCRUBBED_TELEGRAM_MASK_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:bot)?\d{6,15}:\*{3,}(?![A-Za-z0-9_*])",
    re.IGNORECASE,
)

_REDACTED_ERROR_GUIDANCE = (
    "Refusing to write memory containing '[redacted]' or egress-scrubbed credential masks "
    "('***' or 'head...tail'): (a) real secrets, API keys, tokens, and passwords are strictly "
    "forbidden by the Zero-Secrets policy — record only environment variable names or secret "
    "file paths; (b) if Hermes's egress redactor scrubbed a harmless documentation placeholder, "
    "wrap placeholders in <angle_brackets> or ${ENV_VAR} (e.g. secretKey: \"<placeholder>\", "
    "Authorization: \"Basic <base64>\", --token=${API_TOKEN}, redis://:<password>@host:6379/0, "
    "or ${DATABASE_URL}) and avoid bare 'Bearer <20+_char_identifier>', user:pass@ DB DSNs, or "
    "unquoted dummy strings after secretKey: / --token / --password."
)

_CURRENT_CONV_TAG_RE = re.compile(r"#conv:(?:hermes:)?current(?![A-Za-z0-9_-])", re.IGNORECASE)
_ANY_CURRENT_CONV_TAG_RE = re.compile(
    r"#conv:(?:[A-Za-z0-9_-]+:)?current(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
_MUTATING_TOOLS = frozenset({"memory_write", "memory_patch", "memory_delete"})
_BARE_WRITABLE_REL_RE = re.compile(r"^(?:\./)?(?:topics|projects)/[^\x00/]+$")
_BARE_WRITABLE_ABS_RE = re.compile(r"/(?:topics|projects)/[^\x00/]+$")
_NON_MARKDOWN_EXT_RE = re.compile(
    r"\.(?:json|ya?ml|toml|ini|cfg|conf|txt|py|sh|sql|sqlite3?|db|xml|html?|csv|tsv|log|lock)$",
    re.IGNORECASE,
)


def _contains_redacted_marker(text: str) -> str | None:
    """Return an actionable diagnostic if `text` contains `[redacted]` or egress-scrubbed masks."""
    if not text:
        return None
    if (
        _REDACTED_LITERAL_RE.search(text)
        or _SCRUBBED_VENDOR_MASK_RE.search(text)
        or _SCRUBBED_ASSIGNMENT_MASK_RE.search(text)
        or _SCRUBBED_CLI_FLAG_MASK_RE.search(text)
        or _SCRUBBED_URL_MASK_RE.search(text)
        or _SCRUBBED_HEADER_MASK_RE.search(text)
        or _SCRUBBED_TELEGRAM_MASK_RE.search(text)
    ):
        return _REDACTED_ERROR_GUIDANCE
    return None


def _normalize_memory_target(raw_target: str) -> str:
    """Append `.md` to bare `topics/<slug>` or `projects/<slug>` paths when omitted."""
    cleaned = raw_target.strip()
    if not cleaned or cleaned.endswith("/") or cleaned.lower().endswith(".md"):
        return cleaned
    if ".." in cleaned.split("/"):
        return cleaned
    tail = cleaned.rsplit("/", 1)[-1]
    if tail in ("", ".", "..") or tail.startswith(".") or _NON_MARKDOWN_EXT_RE.search(tail):
        return cleaned
    if _BARE_WRITABLE_REL_RE.match(cleaned) or (
        cleaned.startswith("/") and _BARE_WRITABLE_ABS_RE.search(cleaned)
    ):
        return f"{cleaned}.md"
    return cleaned


_FENCE_OPEN_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")


def _transform_line_outside_inline_code(line: str, fn: Any) -> str:
    """Apply `fn(prose_segment)` only to portions of `line` outside inline backtick code spans."""
    if "`" not in line:
        return str(fn(line))

    body = line
    ending = ""
    if body.endswith("\r\n"):
        body, ending = body[:-2], "\r\n"
    elif body.endswith(("\n", "\r")):
        body, ending = body[:-1], body[-1:]

    out: list[str] = []
    prose_start = 0
    idx = 0
    n = len(body)

    while idx < n:
        if body[idx] != "`":
            idx += 1
            continue

        tick_end = idx
        while tick_end < n and body[tick_end] == "`":
            tick_end += 1
        tick_len = tick_end - idx

        search_pos = tick_end
        close_start = -1
        while search_pos < n:
            candidate = body.find("`", search_pos)
            if candidate == -1:
                break
            cand_end = candidate
            while cand_end < n and body[cand_end] == "`":
                cand_end += 1
            if cand_end - candidate == tick_len:
                close_start = candidate
                break
            search_pos = cand_end

        if close_start != -1:
            if idx > prose_start:
                out.append(str(fn(body[prose_start:idx])))
            out.append(body[idx : close_start + tick_len])
            idx = close_start + tick_len
            prose_start = idx
        else:
            idx = tick_end

    if prose_start < n:
        out.append(str(fn(body[prose_start:])))

    return "".join(out) + ending


def _expand_current_session_tag(content: str, session_id: str) -> str:
    """Expand unquoted `#conv:hermes:current` (or `#conv:current`) to `#conv:hermes:<session_id>`.

    Preserves inline backtick spans and fenced code blocks untouched so documentation examples
    like `` `#conv:hermes:current` `` are neither mangled nor false-rejected. Raises `ValueError`
    if an unquoted `:current` conversation placeholder is present when `session_id` is empty or
    unusable, or targets another harness prefix, ensuring literal `:current` never lands on disk.
    """
    if not content or "current" not in content.lower():
        return content

    clean_sid = re.sub(r"[^A-Za-z0-9_-]", "-", (session_id or "").strip()).strip("-")[:64]
    has_valid_sid = bool(clean_sid) and clean_sid.lower() != "current"

    def _expand_prose_segment(segment: str) -> str:
        if "current" not in segment.lower():
            return segment
        if _CURRENT_CONV_TAG_RE.search(segment) is not None:
            if not has_valid_sid:
                raise ValueError(
                    "Cannot expand '#conv:hermes:current' because active session_id is empty or "
                    "unknown; omit '#conv:hermes:current' or specify an explicit '#conv:hermes:<id>' tag."
                )
            segment = _CURRENT_CONV_TAG_RE.sub(f"#conv:hermes:{clean_sid}", segment)
        unresolved = _ANY_CURRENT_CONV_TAG_RE.search(segment)
        if unresolved is not None:
            raise ValueError(
                f"Unresolved conversation placeholder '{unresolved.group(0)}' is not permitted; "
                "use '#conv:hermes:current' with an active session_id or an explicit '#conv:<harness>:<id>' tag."
            )
        return segment

    out_lines: list[str] = []
    in_fence = False
    fence_char = ""
    fence_len = 0

    for raw_line in content.splitlines(keepends=True):
        stripped_eol = raw_line.rstrip("\r\n")
        if in_fence:
            out_lines.append(raw_line)
            if re.fullmatch(
                rf"[ \t]*{re.escape(fence_char)}{{{fence_len},}}[ \t]*",
                stripped_eol,
            ):
                in_fence = False
            continue

        m_open = _FENCE_OPEN_RE.match(stripped_eol)
        if m_open is not None:
            marker, info = m_open.group(1), m_open.group(2)
            if marker[0] == "~" or "`" not in info:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                out_lines.append(raw_line)
                continue

        out_lines.append(_transform_line_outside_inline_code(raw_line, _expand_prose_segment))

    return "".join(out_lines)


def _strip_outer_memory_tags(block: str) -> str:
    """Strip outer `<memory>...</memory>` wrapper tags for Hermes `<memory-context>` embedding."""
    stripped = block.strip()
    if stripped.startswith("<memory>"):
        stripped = stripped[len("<memory>") :].lstrip()
    if stripped.endswith("</memory>"):
        stripped = stripped[: -len("</memory>")].rstrip()
    return stripped


def _format_ambient_compat(index_mod: Any, kept: list[dict[str, Any]], header: str) -> str:
    """Call `format_ambient_memory_block` compatibly across positional or keyword header signatures."""
    fmt = index_mod.format_ambient_memory_block
    try:
        return str(fmt(kept, header))
    except TypeError:
        return str(fmt(kept, header=header))


_FALLBACK_FOLLOWUP_WEAK_SIM_MAX = 0.08
_FOLLOWUP_WORD_RE = re.compile(r"[\w./:-]{2,}")

# Aligned 1:1 with bilingual EN+FR sets in `nrem.index` (includes `ca` & `et`; strictly excludes
# technical/domain collisions such as `car`, `ses`, `mon`, `ont`, `eu`, `sa`, `si`, `os`, `ip`, `ai`, `fin`, `son`).
_FALLBACK_STOPWORDS = frozenset({
    # English
    "a", "about", "above", "after", "again", "against", "ahead", "all", "also", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "can", "could", "did", "do", "does", "doing",
    "down", "during", "each", "few", "for", "from", "further", "go", "going", "good", "great",
    "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
    "i", "if", "in", "into", "is", "it", "its", "itself", "just", "let", "lets", "me", "more",
    "most", "my", "myself", "no", "nor", "not", "now", "of", "off", "ok", "okay", "on", "once",
    "only", "or", "other", "our", "ours", "ourselves", "out", "over", "own", "phase", "please", "same",
    "she", "should", "since", "so", "some", "such", "sure", "than", "thank", "thanks", "that", "the",
    "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through",
    "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would", "yeah", "yep", "yes", "you",
    "your", "yours", "yourself", "yourselves",
    # French (folded; excludes collisions like car, ses, mon, ont, eu, sa, si, os, ip, ai, fin, son)
    "afin", "ailleurs", "ainsi", "ait", "aller", "allez", "allez-y", "allons", "allons-y", "alors",
    "apres", "assez", "au", "aucun", "aucune", "aujourd", "auparavant", "aupres", "aura", "aurai",
    "auraient", "aurais", "aurait", "auras", "aurez", "auriez", "aurions", "aurons", "auront", "aussi",
    "autant", "autre", "autres", "aux", "avaient", "avais", "avait", "avant", "avec", "avez", "aviez",
    "avions", "avoir", "avons", "ayant", "ayez", "ayons", "beaucoup", "bien", "bon", "bonne", "ca", "ce",
    "ceci", "cela", "celle", "celle-ci", "celle-la", "celles", "celles-ci", "celles-la", "celui",
    "celui-ci", "celui-la", "cependant", "ces", "cet", "cette", "ceux", "ceux-ci", "ceux-la", "chacun",
    "chacune", "chaque", "chez", "ci-dessous", "ci-dessus", "comme", "contre", "dans", "de", "dedans",
    "dehors", "depuis", "derriere", "des", "dessous", "dessus", "devant", "devez", "devoir", "devons",
    "devra", "devraient", "devrait", "dois", "doit", "doivent", "donc", "dont", "du", "durant", "elle",
    "elle-meme", "elles", "elles-memes", "en", "encore", "enfin", "entre", "envers", "environ", "est",
    "est-ce", "et", "etaient", "etais", "etait", "etant", "etes", "etre", "eurent", "eut", "eux",
    "eux-memes", "faire", "fais", "fais-la", "fais-le", "fais-les", "faisaient", "faisais", "faisait",
    "faisant", "faisons", "fait", "faites", "faites-le", "fallait", "faudra", "faudrait", "faut",
    "fois", "furent", "fut", "guere", "hormis", "hui", "ici", "il", "ils", "jamais", "je", "jusqu",
    "jusque", "la", "la-dessous", "la-dessus", "laquelle", "le", "lequel", "les", "lesquelles",
    "lesquels", "leur", "leurs", "lors", "lorsqu", "lorsque", "lui", "lui-meme", "ma", "maintenant",
    "mais", "malgre", "meme", "memes", "merci", "mes", "mien", "mienne", "miennes", "miens", "moi",
    "moi-meme", "moins", "ne", "neanmoins", "ni", "non", "nos", "notre", "notres", "nous", "nous-memes",
    "ou", "oui", "par", "parce", "parmi", "partout", "pas", "pendant", "peu", "peut", "peut-etre",
    "peuvent", "peux", "plupart", "plus", "plusieurs", "plutot", "pour", "pourquoi", "pourra", "pourrai",
    "pourraient", "pourrais", "pourrait", "pourrez", "pourrons", "pourront", "pourtant", "pouvez",
    "pouvoir", "pouvons", "pres", "presque", "pu", "puis", "puisqu", "puisque", "qu", "quand", "que",
    "quel", "quelle", "quelles", "quels", "quelqu", "quelque", "quelques", "qui", "quoi", "quoique",
    "rien", "sans", "sauf", "se", "selon", "sera", "serai", "seraient", "serais", "serait", "seras",
    "serez", "seriez", "serions", "serons", "seront", "seulement", "sien", "sienne", "siennes", "siens",
    "sinon", "soi", "soi-meme", "soient", "sois", "soit", "sommes", "sont", "sous", "souvent", "soyez",
    "soyons", "suis", "sur", "ta", "tandis", "tant", "te", "telle", "telles", "tellement", "tels",
    "tes", "tien", "tienne", "tiennes", "tiens", "toi", "toi-meme", "toujours", "tous", "tout", "toute",
    "toutes", "tres", "trop", "tu", "un", "une", "va", "vais", "vas", "vas-y", "vers", "voici", "voila",
    "vont", "vos", "votre", "votres", "voudrais", "voudrait", "voulais", "voulait", "voulez", "vouloir",
    "voulons", "vous", "vous-memes", "vraiment", "vu",
})

_FALLBACK_FOLLOWUP_GENERIC_WORDS = frozenset({
    # English
    "actual", "actually", "add", "already", "anything", "applied", "applies", "apply", "applying",
    "approach", "awesome", "begin", "brief", "change", "changes", "check", "checks",
    "clean", "cleanly", "complete", "confirm", "confirmed", "confirming", "context", "continue",
    "continued", "continuing", "correct", "create", "current", "delete", "describe", "detail",
    "detailed", "details", "doc", "docs", "document", "documentation",
    "done", "everything", "exact", "exactly", "execute", "explain", "fine",
    "finish", "first", "fix", "fixes", "full", "fully", "give", "great",
    "hello", "hey", "hi", "implement", "info", "information", "issue", "issues", "item", "items",
    "keep", "last", "latest", "lgtm", "list", "log", "logs", "look", "looking",
    "looks", "make", "next", "nice", "no", "nope", "note", "notes", "nothing", "ok", "okay", "option",
    "options", "output", "outputs", "part", "parts", "perfect", "plan",
    "plans", "previous", "proceed", "quick", "quickly", "ready", "really",
    "record", "records", "remove", "report", "reports", "restart", "restarted", "restarting",
    "restarts", "result", "results", "review", "right", "run", "save", "second", "seem", "seems",
    "show", "something", "sorry", "sound", "sounds", "start", "status", "statuses", "step",
    "steps", "still", "summaries", "summarize", "summary", "task", "tasks",
    "tell", "test", "tests", "thank", "thanks", "thing", "things", "third", "today", "try",
    "update", "updates", "use", "verify", "version", "wait", "way", "went", "work",
    "working", "works", "write", "yep", "yes",
    # French
    "accord", "affiche", "afficher", "affichez", "ajoute", "ajouter", "ajoutez", "allez-y",
    "allons-y", "applique", "appliquee", "appliquer", "appliques", "appliquez", "bon", "bonjour",
    "bonne", "bref", "changement", "changements", "changer", "changez", "chose", "choses",
    "chouette", "commence", "commencer", "commencez", "complet", "complete", "completement",
    "comprends", "compris", "confirme", "confirmer", "confirmez", "contexte", "continuer",
    "continuez", "cool", "corrige", "corriger", "corriges", "corrigez", "coucou", "cree",
    "creer", "creez", "decris", "decrire", "decrivez", "deja", "demarre", "demarrer", "demarrez",
    "dernier", "derniere", "dernieres", "derniers", "detaille", "detaillee", "detailles",
    "detaillees", "dis", "dis-moi", "dit", "dites", "dites-moi", "donne", "donne-moi", "donner",
    "donnez", "ecris", "ecrire", "ecrivez", "enleve", "enlever", "enlevez", "enregistre",
    "enregistrer", "enregistrez", "entendu", "envoie", "envoie-moi", "envoyer", "envoyez", "es",
    "essaie", "essaye", "essayer", "essayez", "etape", "etapes", "etat", "exactement", "executer",
    "executez", "explique", "expliquer", "expliquez", "facon", "fais", "fais-la", "fais-le",
    "fais-les", "fait", "faites", "faites-le", "fini", "finir", "finis", "finit", "garde", "garder",
    "gardez", "genial", "impeccable", "implemente", "implementer", "implementez", "infos", "lance",
    "lancer", "lancez", "liste", "lister", "listez", "merci", "mets", "mettez", "mettre", "modifie",
    "modifier", "modifiez", "montre", "montre-moi", "montrer", "montrez", "nettoie", "nettoyer",
    "nettoyez", "nickel", "non", "noter", "notes", "notez", "nouveau", "nouveaux", "nouvelle",
    "nouvelles", "oui", "parfait", "parfaite", "partie", "parties", "plait", "premier", "premiere",
    "pret", "prete", "probleme", "problemes", "prochain", "prochaine", "propre", "proprement",
    "rapide", "rapidement", "rapport", "rapports", "redemarre", "redemarree", "redemarrer",
    "redemarres", "redemarrez", "regarde", "regarder", "regardez", "relance", "relancee",
    "relancer", "relances", "relancez", "resume", "resumer", "resumes", "resumez", "resultat",
    "resultats", "retire", "retirer", "retirez", "revoir", "revois", "revoyez", "revue", "salut",
    "sauvegarde", "sauvegarder", "sauvegardez", "semble", "semblent", "sortie", "sorties", "statut",
    "suivant", "suivante", "suivantes", "suivants", "super", "supprime", "supprimer", "supprimez",
    "tache", "taches", "termine", "terminee", "terminer", "termines", "terminez", "teste", "tester",
    "testez", "truc", "trucs", "utilise", "utiliser", "utilisez", "valide", "valider", "validez",
    "vas-y", "verifie", "verifier", "verifiez",
})

_FALLBACK_ANAPHORIC_FOLLOWUP_CUES = frozenset({
    # English
    "above", "again", "also", "both", "either", "instead", "it", "its",
    "neither", "prior", "same", "still", "that", "their", "them",
    "there", "these", "this", "those", "too",
    # French
    "allons-y", "allez-y", "aussi", "ca", "ceci", "cela", "celle", "celle-ci", "celle-la",
    "celles", "celles-ci", "celles-la", "celui", "celui-ci", "celui-la",
    "ceux", "ceux-ci", "ceux-la", "ci-dessous", "ci-dessus", "dessous", "dessus",
    "egalement", "encore", "eux", "fais-la", "fais-le", "fais-les", "faites-le",
    "idem", "la-dessous", "la-dessus", "meme", "memes", "pareil", "pareille",
    "pareilles", "pareils", "plutot", "precedent", "precedente", "precedentes",
    "precedents", "sinon", "toujours", "vas-y",
})

_FALLBACK_FOLLOWUP_PHRASE_RE = re.compile(
    r"(?<!\w)(?:"
    r"go\s+ahead|do\s+it|are\s+we\s+good|c\s*'?\s*est\s+bon|on\s+est\s+bon|vas[\s-]+y|fais[\s-]+le"
    r")(?!\w)"
)

_TELEGRAM_REPLY_QUOTED_RE = re.compile(
    r'^\s*\[\s*Replying\s+to(?:\s+[^:\]\n]{1,64})?:\s*'
    r'(?:"((?:\\.|[^"\\])*)"|\'((?:\\.|[^\'\\])*)\')\s*\]\s*',
    re.IGNORECASE | re.DOTALL,
)
_TELEGRAM_REPLY_LOOSE_RE = re.compile(
    r'^\s*\[\s*Replying\s+to(?:\s+[^:\]\n]{1,64})?:\s*"(.*?)"\s*\]\s*',
    re.IGNORECASE | re.DOTALL,
)
_TELEGRAM_REPLY_UNQUOTED_RE = re.compile(
    r"^\s*\[\s*Replying\s+to(?:\s+[^:\]\n]{1,64})?:\s*([^\n\]]*?)\s*\]\s*",
    re.IGNORECASE,
)


def _fold_unicode_text(text: str) -> str:
    """Lowercase, NFC-normalize, and strip combining diacritics on Latin letters."""
    if not text:
        return ""
    if text.isascii():
        return text.lower()
    nfc = unicodedata.normalize("NFC", text).lower()
    out: list[str] = []
    for ch in nfc:
        code = ord(ch)
        if code < 0x80:
            out.append(ch)
            continue
        if 0x00C0 <= code <= 0x024F or 0x1E00 <= code <= 0x1EFF:
            for sub in unicodedata.normalize("NFKD", ch):
                if unicodedata.category(sub) != "Mn":
                    out.append(sub)
        elif unicodedata.category(ch) == "Mn" and out and "a" <= out[-1] <= "z":
            continue
        else:
            out.append(ch)
    return "".join(out)


def _unescape_reply_quote(raw_quote: str) -> str:
    """Unescape backslash-escaped quotes/backslashes extracted from Telegram reply headers."""
    if "\\" not in raw_quote:
        return raw_quote
    return re.sub(r'\\(["\'\\])', r"\1", raw_quote)


def _unwrap_telegram_reply(text: str) -> tuple[str, str, str]:
    """Strip leading Telegram `[Replying to: "..."]` reply-header prefixes while keeping quoted context.

    Returns `(combined_query, reply_body, quoted_context)`. Non-prefix `[Replying to: ...]`
    mentions inside message prose are left untouched.
    """
    stripped = text.strip()
    if not stripped:
        return "", "", ""

    quoted_parts: list[str] = []
    rest = stripped
    for _ in range(3):
        if not rest.lstrip().startswith("["):
            break
        match = _TELEGRAM_REPLY_QUOTED_RE.match(rest)
        if match is not None:
            raw_q = match.group(1) if match.group(1) is not None else (match.group(2) or "")
            cleaned_q = _unescape_reply_quote(raw_q).strip()
            if cleaned_q:
                quoted_parts.append(cleaned_q)
            rest = rest[match.end() :].strip()
            continue

        loose = _TELEGRAM_REPLY_LOOSE_RE.match(rest)
        if loose is not None:
            cleaned_q = (loose.group(1) or "").strip()
            if cleaned_q:
                quoted_parts.append(cleaned_q)
            rest = rest[loose.end() :].strip()
            continue

        unquoted = _TELEGRAM_REPLY_UNQUOTED_RE.match(rest)
        if unquoted is not None:
            cleaned_q = (unquoted.group(1) or "").strip()
            if cleaned_q:
                quoted_parts.append(cleaned_q)
            rest = rest[unquoted.end() :].strip()
            continue

        break

    quoted_context = "\n".join(quoted_parts).strip()
    reply_body = rest.strip()
    if reply_body and quoted_context:
        combined = f"{reply_body}\n{quoted_context}"
    elif reply_body:
        combined = reply_body
    else:
        combined = quoted_context
    return combined, reply_body, quoted_context


def _fallback_analyze_followup_tokens(text: str) -> tuple[bool, bool, str]:
    """Bilingual EN+FR fallback matching `nrem.index.analyze_followup_tokens`."""
    if not isinstance(text, str):
        return True, True, ""
    folded = _fold_unicode_text(text)
    if not folded:
        return True, True, ""
    words = _FOLLOWUP_WORD_RE.findall(folded)
    has_anaphora = any(w in _FALLBACK_ANAPHORIC_FOLLOWUP_CUES for w in words)
    specific: list[str] = []
    for w in words:
        if w in _FALLBACK_STOPWORDS or not any(ch.isalnum() for ch in w):
            continue
        if w in _FALLBACK_FOLLOWUP_GENERIC_WORDS or (w.isdigit() and len(w) <= 2):
            continue
        specific.append(w)
    looks_like_followup = len(specific) < 5 or has_anaphora
    return len(specific) == 0, looks_like_followup, " ".join(specific)


def _analyze_followup_tokens(index_mod: Any, text: str) -> tuple[bool, bool, str]:
    """Delegate to `nrem.index.analyze_followup_tokens` when present, else use EN+FR fallback."""
    index_fn = getattr(index_mod, "analyze_followup_tokens", None)
    if callable(index_fn):
        all_generic, raw_flag, specific_str = index_fn(text)
        clean_specific = str(specific_str or "").strip()
        looks_like_followup = bool(raw_flag) or (len(clean_specific.split()) < 5)
        return bool(all_generic), looks_like_followup, clean_specific
    return _fallback_analyze_followup_tokens(text)


def _get_followup_weak_sim_max(index_mod: Any) -> float:
    """Read `nrem.index.FOLLOWUP_WEAK_SIM_MAX` when present, defaulting to `0.08`."""
    raw_val = getattr(index_mod, "FOLLOWUP_WEAK_SIM_MAX", _FALLBACK_FOLLOWUP_WEAK_SIM_MAX)
    try:
        return float(raw_val)
    except (TypeError, ValueError):
        return _FALLBACK_FOLLOWUP_WEAK_SIM_MAX


def _has_anaphoric_cue(index_mod: Any, text: str) -> bool:
    """Return True if `text` contains an EN or FR anaphoric follow-up word or phrase."""
    folded = _fold_unicode_text(text)
    if not folded:
        return False
    if _FALLBACK_FOLLOWUP_PHRASE_RE.search(folded):
        return True
    cues = getattr(index_mod, "ANAPHORIC_FOLLOWUP_CUES", None)
    cue_set = _FALLBACK_ANAPHORIC_FOLLOWUP_CUES if not isinstance(cues, (frozenset, set)) else (_FALLBACK_ANAPHORIC_FOLLOWUP_CUES | cues)
    return any(w in cue_set for w in _FOLLOWUP_WORD_RE.findall(folded))


def _json_error(error_type: str, message: str, **extra: Any) -> str:
    payload: dict[str, Any] = {
        "ok": False,
        "error_type": error_type,
        "error": message,
    }
    payload.update(extra)
    return json.dumps(payload)


def _coerce_limit(raw_limit: Any, default: int, *, max_limit: int = 50) -> int:
    if raw_limit is None:
        return default
    if isinstance(raw_limit, bool):
        raise ValueError("'limit' must be an integer, got bool.")
    try:
        parsed = int(raw_limit)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"'limit' must be an integer, got {raw_limit!r}.") from exc
    return max(1, min(parsed, max_limit))


_MOUNT_OFFLINE_ERRNOS = frozenset(
    code
    for name in (
        "EIO",
        "ENOTCONN",
        "ETIMEDOUT",
        "ESTALE",
        "EHOSTUNREACH",
        "EHOSTDOWN",
        "ENETUNREACH",
        "ENETDOWN",
    )
    if (code := getattr(errno, name, None)) is not None
)

_OFFLINE_PREFETCH_NOTICE = (
    "nrem memory storage is offline; serving cached recall "
    "(writes paused until storage reconnects)."
)
_OFFLINE_WRITE_NOTICE = (
    "nrem memory storage is offline; memory writes are paused "
    "until storage reconnects (cached recall remains available)."
)
_OFFLINE_NOTICE_KEY = "nrem.storage_offline"


@dataclass(frozen=True)
class _OfflineAgentNotice:
    """AgentNotice-shaped dataclass compatible with `agent.credits_tracker.AgentNotice`.

    Under `plugins.isolation: host`, `plugin_host_wire.encode` serializes any dataclass
    as a `__record__`, which `plugin_host._serve_host_invoke` restores into a genuine
    `agent.credits_tracker.AgentNotice` via `agent._emit_notice`'s parameter annotation.
    In-process, Hermes CLI/Gateway/TUI sinks read `.text`, `.level`, `.kind`, `.ttl_ms`,
    `.key`, and `.id`.
    """

    text: str
    level: str = "warn"
    kind: str = "sticky"
    ttl_ms: int | None = None
    key: str | None = None
    id: str | None = None


def _build_offline_notice(message: str) -> Any:
    """Build a Hermes `AgentNotice` (or dataclass twin when `agent.credits_tracker` is absent)."""
    ct_mod = sys.modules.get("agent.credits_tracker")
    notice_cls = getattr(ct_mod, "AgentNotice", None) if ct_mod is not None else None
    if isinstance(notice_cls, type):
        try:
            return notice_cls(
                text=message,
                level="warn",
                kind="sticky",
                ttl_ms=None,
                key=_OFFLINE_NOTICE_KEY,
                id=_OFFLINE_NOTICE_KEY,
            )
        except Exception:
            pass
    return _OfflineAgentNotice(
        text=message,
        level="warn",
        kind="sticky",
        ttl_ms=None,
        key=_OFFLINE_NOTICE_KEY,
        id=_OFFLINE_NOTICE_KEY,
    )

_BACKGROUND_TURN_ORIGINS = frozenset({
    "process_notification",
    "background",
    "system",
    "cron",
    "notification",
    "internal",
})
_BACKGROUND_TURN_ORIGIN_PREFIXES = (
    "process_notification",
    "background_",
    "system_",
    "cron_",
    "internal_",
)


def _normalize_turn_origin_value(raw: Any) -> str:
    """Normalize a raw turn-origin value (`str`, `Enum`, or callable) to lowercase text."""
    if raw is None:
        return ""
    if callable(raw):
        try:
            raw = raw()
        except Exception:
            return ""
    if isinstance(raw, str):
        return raw.strip().lower()
    enum_val = getattr(raw, "value", None)
    if isinstance(enum_val, str):
        return enum_val.strip().lower()
    return ""


def _is_missing_attr_error(exc: BaseException) -> bool:
    """Return True for `AttributeError` or a Hermes plugin-host remote `AttributeError`."""
    if isinstance(exc, AttributeError):
        return True
    return getattr(exc, "type_name", None) == "AttributeError"


def _query_ctx_turn_origin(ctx: Any) -> tuple[str, bool]:
    """Safely query `ctx.turn_origin()` / `ctx.turn_origin`, returning `(origin, unsupported)`."""
    if ctx is None:
        return "", False
    try:
        origin_attr = getattr(ctx, "turn_origin")
    except AttributeError:
        return "", True
    except Exception:
        return "", False
    if origin_attr is None:
        return "", False
    if callable(origin_attr):
        try:
            raw = origin_attr()
        except Exception as exc:
            return "", _is_missing_attr_error(exc)
        return _normalize_turn_origin_value(raw), False
    return _normalize_turn_origin_value(origin_attr), False


def _extract_turn_origin_from_ctx(ctx: Any) -> str:
    """Safely query `ctx.turn_origin()` / `ctx.turn_origin` via duck typing."""
    origin, _unsupported = _query_ctx_turn_origin(ctx)
    return origin


def _is_background_turn_origin(origin: str) -> bool:
    """Return True only for conservative non-user background wakeup origins."""
    if not origin:
        return False
    norm = origin.strip().lower().replace("-", "_")
    if not norm or norm == "user" or norm.startswith("user_") or norm == "interactive":
        return False
    if norm in _BACKGROUND_TURN_ORIGINS:
        return True
    if norm.startswith(_BACKGROUND_TURN_ORIGIN_PREFIXES):
        return True
    if norm.endswith("_notification"):
        return True
    return False


def _is_mount_offline_oserror(exc: BaseException | None) -> bool:
    """Return True when `exc` is an `OSError` indicating an offline/stale/unmounted mount."""
    if not isinstance(exc, OSError):
        return False
    return exc.errno in _MOUNT_OFFLINE_ERRNOS


def _has_cached_sqlite_rows(cfg: Any) -> bool:
    """Return True when local `index.sqlite` exists and holds at least one indexed note."""
    db_path = Path(getattr(cfg, "db_path", Path(cfg.state_dir) / "index.sqlite"))
    try:
        if not db_path.is_file():
            return False
    except OSError:
        return False
    try:
        conn = sqlite3.connect(str(db_path), timeout=5.0)
        try:
            return conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone() is not None
        finally:
            conn.close()
    except sqlite3.Error:
        return False


def _has_top_level_markdown(mem_raw: Path) -> bool:
    """Return True if `mem_raw` contains at least one regular top-level `.md` file."""
    try:
        with os.scandir(mem_raw) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(".md") or name == ".md":
                    continue
                try:
                    est = entry.stat(follow_symlinks=False)
                except OSError:
                    continue
                if stat.S_ISREG(est.st_mode):
                    return True
    except OSError:
        return False
    return False


def _should_ensure_memory_dirs(mem_raw: Path, *, has_cached_rows: bool) -> bool:
    """Avoid creating subdirectories inside an unmounted bare mountpoint when cached rows exist."""
    if not has_cached_rows:
        return True
    try:
        root_lst = os.lstat(mem_raw)
    except OSError:
        return False
    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        return False
    for sub_name in ("topics", "projects"):
        try:
            sub_lst = os.lstat(mem_raw / sub_name)
        except FileNotFoundError:
            continue
        except OSError:
            return False
        if stat.S_ISDIR(sub_lst.st_mode):
            return True
    return _has_top_level_markdown(mem_raw)


def _is_unmounted_or_missing_corpus(mem_raw: Path, *, has_cached_rows: bool) -> bool:
    """Return True when `index.sqlite` has cached rows and `mem_raw` is missing or a bare mountpoint."""
    if not has_cached_rows:
        return False
    try:
        root_lst = os.lstat(mem_raw)
    except OSError:
        return True
    if stat.S_ISLNK(root_lst.st_mode):
        try:
            dir_st = os.stat(mem_raw)
        except OSError:
            return True
        if not stat.S_ISDIR(dir_st.st_mode):
            return True
    return not _should_ensure_memory_dirs(mem_raw, has_cached_rows=True)


def _check_corpus_writable_online(
    cfg: Any, *, has_cached_rows: bool | None = None
) -> OSError | None:
    """Verify `cfg.memory_dir` is reachable and not an unmounted bare mountpoint before write/delete."""
    mem_raw = Path(cfg.memory_dir).expanduser()
    has_cached = (
        _has_cached_sqlite_rows(cfg)
        if has_cached_rows is None
        else bool(has_cached_rows)
    )

    try:
        root_lst = os.lstat(mem_raw)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            if has_cached:
                return OSError(
                    errno.ENOTCONN,
                    f"Memory directory '{mem_raw}' is missing while local SQLite index has cached "
                    "memories (mount offline); refusing to create local directories or wipe cached index.",
                )
            for ancestor in mem_raw.parents:
                try:
                    anc_lst = os.lstat(ancestor)
                except OSError as anc_exc:
                    if anc_exc.errno == errno.ENOENT:
                        continue
                    return anc_exc
                if stat.S_ISLNK(anc_lst.st_mode):
                    try:
                        os.stat(ancestor)
                    except OSError as anc_exc:
                        if anc_exc.errno == errno.ENOENT:
                            continue
                        return anc_exc
                break
            return None
        return exc

    if stat.S_ISLNK(root_lst.st_mode):
        try:
            dir_st = os.stat(mem_raw)
        except OSError as exc:
            return exc
    else:
        dir_st = root_lst

    if not stat.S_ISDIR(dir_st.st_mode):
        return OSError(errno.ENOTDIR, f"Memory path '{mem_raw}' is not a directory.")

    has_top_md = False
    try:
        with os.scandir(mem_raw) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(".md") or name == ".md":
                    continue
                try:
                    est = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    if exc.errno == errno.ENOENT:
                        continue
                    return exc
                if stat.S_ISREG(est.st_mode):
                    has_top_md = True
    except OSError as exc:
        return exc

    has_writable_subdir = False
    for sub_name in ("topics", "projects"):
        sub_path = mem_raw / sub_name
        try:
            sub_lst = os.lstat(sub_path)
        except OSError as exc:
            if exc.errno == errno.ENOENT:
                continue
            return exc
        if stat.S_ISLNK(sub_lst.st_mode):
            try:
                sub_st = os.stat(sub_path)
            except OSError as exc:
                if exc.errno == errno.ENOENT:
                    continue
                return exc
        else:
            sub_st = sub_lst
        if stat.S_ISDIR(sub_st.st_mode):
            has_writable_subdir = True
            try:
                with os.scandir(sub_path) as sub_it:
                    next(sub_it, None)
            except OSError as exc:
                return exc

    if has_cached and not has_writable_subdir and not has_top_md:
        return OSError(
            errno.ENOTCONN,
            f"Memory directory '{mem_raw}' is an unmounted bare mountpoint (local SQLite index has "
            "cached memories, but 'topics/' and 'projects/' are absent with 0 Markdown files); "
            "refusing to write locally or wipe cached memories.",
        )

    return None


def _ensure_memory_dirs_safe(core: SimpleNamespace, cfg: Any) -> None:
    """Create `topics/` and `projects/` unless `memory_dir` is an unmounted bare mountpoint."""
    mem_raw = Path(cfg.memory_dir).expanduser()
    if not _should_ensure_memory_dirs(
        mem_raw,
        has_cached_rows=_has_cached_sqlite_rows(cfg),
    ):
        return
    try:
        core.config.ensure_memory_dirs(cfg)
    except OSError:
        pass


def _open_existing_sqlite_readonly_safe(core: SimpleNamespace, cfg: Any) -> sqlite3.Connection:
    core.config.ensure_state_dir(cfg)
    db_path = Path(getattr(cfg, "db_path", Path(cfg.state_dir) / "index.sqlite"))
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite index does not exist: {db_path}")
    conn = sqlite3.connect(str(db_path), timeout=5.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=5000;")
    return conn


def _open_db_for_read(core: SimpleNamespace, cfg: Any) -> sqlite3.Connection:
    """Open local `index.sqlite` for recall/search without dirtying an unmounted bare mountpoint."""
    mem_raw = Path(cfg.memory_dir).expanduser()
    if _is_unmounted_or_missing_corpus(mem_raw, has_cached_rows=_has_cached_sqlite_rows(cfg)):
        return _open_existing_sqlite_readonly_safe(core, cfg)
    try:
        return core.index.open_db(cfg)
    except OSError:
        return _open_existing_sqlite_readonly_safe(core, cfg)


def _detect_mount_offline_error(cfg: Any, *, has_cached_rows: bool) -> OSError | None:
    """Return the mount-offline `OSError` if `cfg.memory_dir` is offline/unmounted, else `None`."""
    probe_exc = _check_corpus_writable_online(cfg, has_cached_rows=has_cached_rows)
    if probe_exc is not None and _is_mount_offline_oserror(probe_exc):
        return probe_exc
    return None


def _hybrid_search_for_read_status(
    core: SimpleNamespace,
    conn: sqlite3.Connection,
    cfg: Any,
    query: str,
    *,
    top_k: int,
    exclude_rel_path: str | None = None,
    sync: bool = True,
) -> tuple[list[dict[str, Any]], bool]:
    """Run `hybrid_search`, returning `(results, used_offline_fallback)`."""
    if not sync:
        return (
            list(
                core.index.hybrid_search(
                    conn,
                    cfg,
                    query,
                    top_k=top_k,
                    exclude_rel_path=exclude_rel_path,
                    sync=False,
                )
            ),
            False,
        )

    has_rows = conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone() is not None
    mem_raw = Path(cfg.memory_dir).expanduser()
    offline_err = _detect_mount_offline_error(cfg, has_cached_rows=has_rows)
    if offline_err is not None or _is_unmounted_or_missing_corpus(
        mem_raw, has_cached_rows=has_rows
    ):
        return (
            list(
                core.index.hybrid_search(
                    conn,
                    cfg,
                    query,
                    top_k=top_k,
                    exclude_rel_path=exclude_rel_path,
                    sync=False,
                )
            ),
            offline_err is not None,
        )
    try:
        return (
            list(
                core.index.hybrid_search(
                    conn,
                    cfg,
                    query,
                    top_k=top_k,
                    exclude_rel_path=exclude_rel_path,
                )
            ),
            False,
        )
    except OSError as exc:
        return (
            list(
                core.index.hybrid_search(
                    conn,
                    cfg,
                    query,
                    top_k=top_k,
                    exclude_rel_path=exclude_rel_path,
                    sync=False,
                )
            ),
            _is_mount_offline_oserror(exc),
        )


def _hybrid_search_for_read(
    core: SimpleNamespace,
    conn: sqlite3.Connection,
    cfg: Any,
    query: str,
    *,
    top_k: int,
    exclude_rel_path: str | None = None,
    sync: bool = True,
) -> list[dict[str, Any]]:
    """Run `hybrid_search`, falling back to cached SQLite rows (`sync=False`) when mount is offline."""
    results, _used_offline = _hybrid_search_for_read_status(
        core,
        conn,
        cfg,
        query,
        top_k=top_k,
        exclude_rel_path=exclude_rel_path,
        sync=sync,
    )
    return results


class NremMemoryProvider(MemoryProvider):
    """Session-scoped Hermes MemoryProvider backed by nrem Markdown + SQLite FTS5/TF-IDF."""

    name = "nrem"

    def __init__(
        self,
        *,
        plugin_dir: Path | str | None = None,
        plugin_ctx: Any = None,
        ctx: Any = None,
    ) -> None:
        self._plugin_dir: Path = Path(plugin_dir).resolve() if plugin_dir is not None else _PLUGIN_DIR
        self._plugin_ctx: Any = plugin_ctx if plugin_ctx is not None else ctx
        self._unsupported_turn_origin_ctx: Any = None
        self._pending_turn_origin: tuple[str, str] | None = None
        self._notice_callback: Any = None
        self._offline_notice_sent: bool = False
        self._session_id: str = ""
        self._hermes_home: str | None = None
        self._agent_context: str = "primary"
        self._initialized: bool = False
        self._core: SimpleNamespace | None = None
        self._cfg: Any = None
        self._last_recall_count: int = 0
        self._last_substantive_query: str = ""
        self._last_prefetch_block: str = ""
        self._last_prefetch_count: int = 0
        self._last_carried_over: bool = False

    def _resolve_stored_ctx(self) -> Any:
        if self._plugin_ctx is not None:
            return self._plugin_ctx
        return getattr(self, "_ctx", None)

    def _read_stored_ctx_turn_origin(self) -> str:
        ctx = self._resolve_stored_ctx()
        if ctx is None or ctx is self._unsupported_turn_origin_ctx:
            return ""
        origin, unsupported = _query_ctx_turn_origin(ctx)
        if unsupported:
            self._unsupported_turn_origin_ctx = ctx
        return origin

    def _consume_turn_origin(self, query: Any, kwargs: dict[str, Any]) -> str:
        pending = self._pending_turn_origin
        self._pending_turn_origin = None

        if "turn_origin" in kwargs and kwargs["turn_origin"] is not None:
            return _normalize_turn_origin_value(kwargs["turn_origin"])

        call_ctx = kwargs.get("ctx") if kwargs.get("ctx") is not None else kwargs.get("plugin_ctx")
        if call_ctx is not None:
            return _extract_turn_origin_from_ctx(call_ctx)

        if pending is not None:
            pending_origin, pending_msg = pending
            query_norm = query.strip() if isinstance(query, str) else ""
            if not pending_msg or pending_msg == query_norm:
                return pending_origin

        return self._read_stored_ctx_turn_origin()

    def _notify_storage_offline(self, *, context: str = "prefetch") -> None:
        """Emit a one-time-per-outage `AgentNotice` via Hermes `notice_callback` (never raises)."""
        if self._offline_notice_sent or not callable(self._notice_callback):
            return
        message = (
            _OFFLINE_WRITE_NOTICE
            if context == "write"
            else _OFFLINE_PREFETCH_NOTICE
        )
        notice = _build_offline_notice(message)
        self._offline_notice_sent = True
        try:
            self._notice_callback(notice)
        except Exception:
            pass

    def _mark_storage_online(self) -> None:
        """Reset per-outage notice deduplication once storage succeeds again."""
        self._offline_notice_sent = False

    def _reset_followup_state(self) -> None:
        """Clear per-session follow-up carry-over state and latest recall counter."""
        self._last_recall_count = 0
        self._last_substantive_query = ""
        self._last_prefetch_block = ""
        self._last_prefetch_count = 0
        self._last_carried_over = False

    def _effective_plugin_dir(self, hermes_home: Path | str | None = None) -> Path:
        hhome = (
            hermes_home
            if hermes_home is not None
            else _active_hermes_home(self._hermes_home)
        )
        if hhome:
            try:
                cand = Path(os.path.expanduser(os.path.expandvars(str(hhome).strip()))) / "plugins" / "nrem"
                if (cand / "__init__.py").is_file():
                    return cand.resolve()
            except OSError:
                pass
        return self._plugin_dir

    def _load_core(self, hermes_home: Path | str | None = None) -> SimpleNamespace:
        eff_home = (
            str(hermes_home).strip()
            if hermes_home is not None and str(hermes_home).strip()
            else _active_hermes_home(self._hermes_home)
        )
        if self._core is not None and self._hermes_home is not None and eff_home == self._hermes_home:
            return self._core
        core = _load_nrem_core(self._effective_plugin_dir(eff_home))
        if self._hermes_home is not None and eff_home == self._hermes_home:
            self._core = core
        return core

    def is_available(self) -> bool:
        """Verify `nrem` core is importable and config/paths are valid without mutating disk."""
        if os.environ.get("NREM_DREAM_ACTIVE", "").strip() == "1":
            return False

        active_home = _active_hermes_home(self._hermes_home)
        try:
            core = self._load_core(active_home)
            cfg = _resolve_provider_config(core, hermes_home=active_home)
        except (ImportError, ValueError, OSError):
            return False

        try:
            state_st = os.stat(cfg.state_dir)
        except FileNotFoundError:
            pass
        except OSError:
            return False
        else:
            if not stat.S_ISDIR(state_st.st_mode):
                return False

        try:
            mem_st = os.stat(cfg.memory_dir)
        except OSError:
            pass
        else:
            if not stat.S_ISDIR(mem_st.st_mode):
                return False

        return True

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        """Bind session/profile state, load `NremConfig`, and ensure `state_dir` (+ best-effort `memory_dir`)."""
        self._session_id = str(session_id or "")
        raw_home = kwargs.get("hermes_home")
        if raw_home is not None and str(raw_home).strip():
            self._hermes_home = str(raw_home).strip()
        else:
            self._hermes_home = _active_hermes_home(None)

        self._agent_context = str(kwargs.get("agent_context") or "primary").strip().lower() or "primary"
        init_ctx = kwargs.get("ctx") if kwargs.get("ctx") is not None else kwargs.get("plugin_ctx")
        if init_ctx is not None:
            self._plugin_ctx = init_ctx
            self._unsupported_turn_origin_ctx = None
        raw_notice_cb = kwargs.get("notice_callback")
        self._notice_callback = raw_notice_cb if callable(raw_notice_cb) else None
        self._offline_notice_sent = False
        self._pending_turn_origin = None
        self._reset_followup_state()
        self._core = None

        core = self._load_core(self._hermes_home)
        cfg = _resolve_provider_config(
            core,
            hermes_home=self._hermes_home,
            config_path=kwargs.get("config_path"),
            memory_dir=kwargs.get("memory_dir"),
            state_dir=kwargs.get("state_dir"),
        )
        core.config.ensure_state_dir(cfg)
        _ensure_memory_dirs_safe(core, cfg)
        self._cfg = cfg
        self._initialized = True

    def get_config_schema(self) -> list[dict[str, Any]]:
        """Return setup schema fields for `hermes memory setup` and `hermes memory status`."""
        return [
            {
                "key": "memory_dir",
                "description": "Markdown memory corpus directory (topics/ and projects/)",
                "type": "text",
                "required": False,
                "default": "~/.local/share/nrem/memory",
            },
            {
                "key": "state_dir",
                "description": "Local SQLite FTS5/TF-IDF index and runtime state directory",
                "type": "text",
                "required": False,
                "default": "~/.local/state/nrem",
            },
            {
                "key": "config_path",
                "description": "Optional path to nrem JSON configuration file",
                "type": "text",
                "required": False,
                "default": "~/.config/nrem/config.json",
            },
        ]

    def save_config(self, values: dict[str, Any], hermes_home: str) -> None:
        """Persist non-secret setup `values` to the profile's native `nrem` JSON config."""
        if not isinstance(values, dict) or not values:
            return
        core = self._load_core(hermes_home)
        clean_data: dict[str, str] = {}
        for key in ("memory_dir", "state_dir"):
            raw_val = values.get(key)
            if isinstance(raw_val, (str, Path)) and str(raw_val).strip():
                clean_data[key] = str(raw_val).strip()

        raw_cfg_path = values.get("config_path")
        target_cfg_path: Path | str | None = None
        if isinstance(raw_cfg_path, (str, Path)) and str(raw_cfg_path).strip():
            target_cfg_path = str(raw_cfg_path).strip()
        else:
            resolved_hhome, is_non_default = _resolve_hermes_home_info(hermes_home)
            if is_non_default and resolved_hhome is not None:
                target_cfg_path = resolved_hhome / "nrem.json"

        if clean_data or target_cfg_path is not None:
            core.config.save_config(clean_data, config_path=target_cfg_path)

    def read_config_fields(self, hermes_home: str) -> dict[str, Any]:
        """Return `{"values": ..., "placeholders": ...}` for Hermes Dashboard `STORAGE_PROVIDER`.

        Works on an uninitialized instance without mutating disk or instance state. Raises
        `ValueError` / `json.JSONDecodeError` when an existing config file cannot be parsed
        so Hermes Dashboard surfaces HTTP 400.
        """
        if hermes_home is not None and not isinstance(hermes_home, (str, Path)):
            raise ValueError(
                f"hermes_home must be a string or Path, got {type(hermes_home).__name__}."
            )
        if isinstance(hermes_home, (str, Path)) and "\x00" in str(hermes_home):
            raise ValueError("hermes_home cannot contain null bytes.")

        eff_home = (
            str(hermes_home).strip()
            if isinstance(hermes_home, (str, Path)) and str(hermes_home).strip()
            else _active_hermes_home(self._hermes_home)
        )
        resolved_hhome, is_non_default = _resolve_hermes_home_info(eff_home)
        yaml_cfg = _read_hermes_nrem_yaml_config(eff_home)

        profile_json_path: Path | None = (
            (resolved_hhome / "nrem.json") if resolved_hhome is not None else None
        )
        default_target_path = (
            profile_json_path
            if (is_non_default and profile_json_path is not None)
            else _xdg_default_config_path()
        )

        profile_json_data: dict[str, Any] = {}
        if profile_json_path is not None and profile_json_path.exists():
            profile_json_data = _read_json_object_strict(profile_json_path)

        raw_pointer = profile_json_data.get("config_path")
        if raw_pointer is not None and not isinstance(raw_pointer, str):
            raise ValueError(
                f"Config key 'config_path' in '{profile_json_path}' expects str, "
                f"got {type(raw_pointer).__name__}."
            )
        pointer_cfg_str = (
            raw_pointer.strip() if isinstance(raw_pointer, str) and raw_pointer.strip() else ""
        )
        yaml_cfg_str = yaml_cfg.get("config_path", "").strip()

        explicit_cfg_str = pointer_cfg_str or yaml_cfg_str
        if explicit_cfg_str:
            _, active_cfg_path = _validate_config_path_value(explicit_cfg_str, "config_path")
        else:
            active_cfg_path = default_target_path

        if profile_json_path is not None and active_cfg_path == profile_json_path.resolve():
            active_json_data = profile_json_data
        else:
            active_json_data = _read_json_object_strict(active_cfg_path)

        values: dict[str, str] = {}
        for key in ("memory_dir", "state_dir"):
            raw_val = active_json_data.get(key)
            if raw_val is not None and not isinstance(raw_val, str):
                raise ValueError(
                    f"Config key '{key}' in '{active_cfg_path}' expects str, "
                    f"got {type(raw_val).__name__}."
                )
            if isinstance(raw_val, str) and raw_val.strip():
                values[key] = raw_val.strip()
            elif yaml_cfg.get(key):
                values[key] = yaml_cfg[key]

        if explicit_cfg_str:
            values["config_path"] = explicit_cfg_str

        # Compute effective placeholders showing what each blank field resolves to.
        default_mem_placeholder = _xdg_default_memory_dir()
        if (
            is_non_default
            and not explicit_cfg_str
            and (profile_json_path is None or not profile_json_path.exists())
            and not os.environ.get("NREM_MEMORY_DIR", "").strip()
        ):
            try:
                global_cfg = _xdg_default_config_path()
                if global_cfg.is_file():
                    gdata = json.loads(global_cfg.read_text(encoding="utf-8"))
                    if (
                        isinstance(gdata, dict)
                        and isinstance(gdata.get("memory_dir"), str)
                        and gdata["memory_dir"].strip()
                    ):
                        _, default_mem_placeholder = _validate_config_path_value(
                            gdata["memory_dir"], "memory_dir"
                        )
            except (OSError, ValueError):
                pass

        if os.environ.get("NREM_STATE_DIR", "").strip():
            default_state_placeholder = _xdg_default_state_dir()
        elif is_non_default and resolved_hhome is not None:
            default_state_placeholder = (resolved_hhome / "state" / "nrem").resolve()
        else:
            default_state_placeholder = _xdg_default_state_dir()

        placeholders: dict[str, str] = {
            "memory_dir": str(default_mem_placeholder),
            "state_dir": str(default_state_placeholder),
            "config_path": str(default_target_path),
        }
        return {"values": values, "placeholders": placeholders}

    def write_config_fields(self, values: dict[str, Any], hermes_home: str) -> None:
        """Validate and atomically persist Hermes Dashboard config fields, preserving unrelated keys.

        Receives only submitted keys; `None` or blank string (`""`) clears a key so defaults/env
        apply again. Validates all inputs and parses existing JSON before writing anything so
        failures leave disk untouched and raise `ValueError` (HTTP 400 in Hermes Dashboard).
        """
        if not isinstance(values, dict):
            raise ValueError(
                f"Configuration values must be a JSON object, got {type(values).__name__}."
            )
        if hermes_home is not None and not isinstance(hermes_home, (str, Path)):
            raise ValueError(
                f"hermes_home must be a string or Path, got {type(hermes_home).__name__}."
            )
        if isinstance(hermes_home, (str, Path)) and "\x00" in str(hermes_home):
            raise ValueError("hermes_home cannot contain null bytes.")

        unknown_keys = [k for k in values if k not in _CONFIG_FIELD_KEYS]
        if unknown_keys:
            raise ValueError(
                f"Unknown configuration field(s): {', '.join(sorted(str(k) for k in unknown_keys))}."
            )

        parsed_updates: dict[str, tuple[str, Path] | None] = {}
        for key, raw_val in values.items():
            if raw_val is None:
                parsed_updates[key] = None
                continue
            if isinstance(raw_val, bool) or not isinstance(raw_val, (str, Path)):
                raise ValueError(
                    f"Field '{key}' must be a string path or None, got {type(raw_val).__name__}."
                )
            raw_str = str(raw_val)
            if "\x00" in raw_str:
                raise ValueError(f"Field '{key}' cannot contain null bytes.")
            if "\n" in raw_str or "\r" in raw_str:
                raise ValueError(f"Field '{key}' cannot contain newline characters.")
            if not raw_str.strip():
                parsed_updates[key] = None
                continue
            cleaned, resolved_path = _validate_config_path_value(raw_str, key)
            if key == "config_path":
                if resolved_path.exists() and resolved_path.is_dir():
                    raise ValueError(
                        f"Field 'config_path' must point to a JSON file, not a directory: {cleaned!r}"
                    )
            else:
                if resolved_path.exists() and not resolved_path.is_dir():
                    raise ValueError(
                        f"Field '{key}' must point to a directory, not an existing file: {cleaned!r}"
                    )
            parsed_updates[key] = (cleaned, resolved_path)

        if not parsed_updates:
            return

        eff_home = (
            str(hermes_home).strip()
            if isinstance(hermes_home, (str, Path)) and str(hermes_home).strip()
            else _active_hermes_home(self._hermes_home)
        )
        resolved_hhome, is_non_default = _resolve_hermes_home_info(eff_home)
        yaml_cfg = _read_hermes_nrem_yaml_config(eff_home)

        profile_json_path: Path | None = (
            (resolved_hhome / "nrem.json") if resolved_hhome is not None else None
        )
        default_target_path = (
            profile_json_path
            if (is_non_default and profile_json_path is not None)
            else _xdg_default_config_path()
        )

        # Read and validate existing JSON files strictly before mutating anything on disk.
        profile_json_existed = bool(profile_json_path is not None and profile_json_path.exists())
        profile_json_data: dict[str, Any] = (
            _read_json_object_strict(profile_json_path)
            if (profile_json_path is not None and profile_json_existed)
            else {}
        )
        existing_pointer_raw = profile_json_data.get("config_path")
        if existing_pointer_raw is not None and not isinstance(existing_pointer_raw, str):
            raise ValueError(
                f"Config key 'config_path' in '{profile_json_path}' expects str, "
                f"got {type(existing_pointer_raw).__name__}."
            )
        existing_pointer = (
            existing_pointer_raw.strip()
            if isinstance(existing_pointer_raw, str) and existing_pointer_raw.strip()
            else ""
        )

        cfg_path_submitted = "config_path" in parsed_updates
        if cfg_path_submitted:
            cfg_entry = parsed_updates["config_path"]
            if cfg_entry is None:
                yaml_cfg_str = yaml_cfg.get("config_path", "").strip()
                if yaml_cfg_str:
                    _, target_cfg_path = _validate_config_path_value(yaml_cfg_str, "config_path")
                else:
                    target_cfg_path = default_target_path
                new_pointer: str | None = None
            else:
                new_pointer, target_cfg_path = cfg_entry
        else:
            effective_explicit = existing_pointer or yaml_cfg.get("config_path", "").strip()
            if effective_explicit:
                _, target_cfg_path = _validate_config_path_value(effective_explicit, "config_path")
            else:
                target_cfg_path = default_target_path
            new_pointer = existing_pointer or None

        target_is_profile_json = bool(
            profile_json_path is not None
            and target_cfg_path.resolve() == profile_json_path.resolve()
        )

        target_existed = target_cfg_path.exists()
        if target_is_profile_json:
            target_data = dict(profile_json_data)
        else:
            target_data = _read_json_object_strict(target_cfg_path)

        field_updates = {
            k: parsed_updates[k]
            for k in ("memory_dir", "state_dir")
            if k in parsed_updates
        }
        target_changed = False
        for key, entry in field_updates.items():
            if entry is None:
                if key in target_data:
                    target_data.pop(key, None)
                    target_changed = True
            else:
                cleaned_val, _ = entry
                if target_data.get(key) != cleaned_val:
                    target_data[key] = cleaned_val
                    target_changed = True

        if target_is_profile_json:
            if cfg_path_submitted:
                if new_pointer is None:
                    if "config_path" in target_data:
                        target_data.pop("config_path", None)
                        target_changed = True
                elif target_data.get("config_path") != new_pointer:
                    target_data["config_path"] = new_pointer
                    target_changed = True
            if target_changed or (not target_existed and bool(target_data)):
                _write_json_object_atomic(target_cfg_path, target_data)
            return

        if target_changed or (not target_existed and bool(target_data)):
            _write_json_object_atomic(target_cfg_path, target_data)

        if cfg_path_submitted and profile_json_path is not None:
            updated_profile = dict(profile_json_data)
            if new_pointer is None:
                if "config_path" in updated_profile:
                    updated_profile.pop("config_path", None)
                    if not updated_profile and not is_non_default:
                        try:
                            profile_json_path.unlink(missing_ok=True)
                        except OSError:
                            _write_json_object_atomic(profile_json_path, updated_profile)
                    else:
                        _write_json_object_atomic(profile_json_path, updated_profile)
            elif updated_profile.get("config_path") != new_pointer:
                updated_profile["config_path"] = new_pointer
                _write_json_object_atomic(profile_json_path, updated_profile)

    def get_status_config(
        self, provider_config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Return effective resolved `nrem` paths for `hermes memory status`."""
        active_home = _active_hermes_home(self._hermes_home)
        try:
            core = self._load_core(active_home)
            cfg = _resolve_provider_config(
                core,
                hermes_home=active_home,
                extra_yaml_overrides=provider_config if isinstance(provider_config, dict) else None,
            )
            return {
                "memory_dir": str(cfg.memory_dir),
                "state_dir": str(cfg.state_dir),
                "config_path": str(cfg.config_path),
            }
        except (ImportError, ValueError, OSError) as exc:
            return {"error": str(exc)}

    def backup_paths(self) -> list[str]:
        """Return existing provider paths outside `HERMES_HOME` without requiring `initialize()`."""
        active_home = _active_hermes_home(self._hermes_home)
        try:
            core = self._load_core(active_home)
            cfg = _resolve_provider_config(core, hermes_home=active_home)
        except (ImportError, ValueError, OSError):
            return []

        resolved_hhome, _ = _resolve_hermes_home_info(active_home)
        paths: list[str] = []
        for candidate in (cfg.memory_dir, cfg.config_path):
            try:
                if not candidate.exists():
                    continue
                if resolved_hhome is not None and candidate.is_relative_to(resolved_hhome):
                    continue
                paths.append(str(candidate))
            except OSError:
                continue
        return paths

    def on_session_switch(
        self,
        new_session_id: str,
        *,
        parent_session_id: str = "",
        reset: bool = False,
        rewound: bool = False,
        **kwargs: Any,
    ) -> None:
        """Update bound `session_id` (and `agent_context` if passed) and reset per-session recall state."""
        _ = (parent_session_id, reset, rewound)
        self._session_id = str(new_session_id or "")
        if kwargs.get("agent_context"):
            self._agent_context = str(kwargs["agent_context"]).strip().lower() or self._agent_context
        switch_ctx = kwargs.get("ctx") if kwargs.get("ctx") is not None else kwargs.get("plugin_ctx")
        if switch_ctx is not None:
            self._plugin_ctx = switch_ctx
            self._unsupported_turn_origin_ctx = None
        if "notice_callback" in kwargs:
            raw_notice_cb = kwargs.get("notice_callback")
            self._notice_callback = raw_notice_cb if callable(raw_notice_cb) else None
        self._offline_notice_sent = False
        self._pending_turn_origin = None
        self._reset_followup_state()

    def shutdown(self) -> None:
        """Reset transient session recall state."""
        self._offline_notice_sent = False
        self._pending_turn_origin = None
        self._reset_followup_state()

    def system_prompt_block(self) -> str:
        """Return a 100% static, prefix-cache-safe instruction block scoped to `agent_context`."""
        if self._agent_context != "primary":
            return _READONLY_SYSTEM_PROMPT
        return _PRIMARY_SYSTEM_PROMPT

    def _ensure_runtime(self) -> tuple[SimpleNamespace, Any]:
        active_home = _active_hermes_home(self._hermes_home)
        core = self._load_core(active_home)
        if self._cfg is None:
            cfg = _resolve_provider_config(core, hermes_home=active_home)
            core.config.ensure_state_dir(cfg)
            _ensure_memory_dirs_safe(core, cfg)
            self._cfg = cfg
        return core, self._cfg

    def _format_ambient_block(
        self,
        core: SimpleNamespace,
        kept: list[dict[str, Any]],
        *,
        session_id: str = "",
    ) -> str:
        effective_sid = str(session_id or self._session_id or "").strip()
        header = _HERMES_AMBIENT_HEADER
        if effective_sid:
            safe_sid = re.sub(r"[\r\n<>]", "", effective_sid)
            if safe_sid:
                header = f"{_HERMES_AMBIENT_HEADER} (session: {safe_sid})"
        raw_block = _format_ambient_compat(core.index, kept, header)
        return _strip_outer_memory_tags(raw_block)

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        """Seed cold follow-up context from Hermes's persisted `previous_message` after restarts/`/resume`."""
        _ = turn_number
        msg_norm = message.strip() if isinstance(message, str) else ""
        raw_origin = kwargs.get("turn_origin")
        call_ctx = kwargs.get("ctx") if kwargs.get("ctx") is not None else kwargs.get("plugin_ctx")
        if raw_origin is not None:
            effective_origin = _normalize_turn_origin_value(raw_origin)
            self._pending_turn_origin = (effective_origin, msg_norm)
        elif call_ctx is not None:
            effective_origin = _extract_turn_origin_from_ctx(call_ctx)
            self._pending_turn_origin = (effective_origin, msg_norm)
        else:
            self._pending_turn_origin = None
            effective_origin = self._read_stored_ctx_turn_origin()

        if _is_background_turn_origin(effective_origin):
            return
        if os.environ.get("NREM_DREAM_ACTIVE", "").strip() == "1":
            return
        if self._last_substantive_query.strip():
            return

        raw_prev = kwargs.get("previous_message")
        if not isinstance(raw_prev, str) or not raw_prev.strip():
            return

        unwrapped_prev, reply_body, _quoted_context = _unwrap_telegram_reply(raw_prev)
        if not unwrapped_prev:
            return
        if reply_body.startswith("/") or (not reply_body and unwrapped_prev.startswith("/")):
            return
        if (
            _SYSTEM_PROMPT_RUN_RE.search(reply_body) is not None
            or _SYSTEM_PROMPT_RUN_RE.search(unwrapped_prev) is not None
        ):
            return
        if is_trivial_prompt(unwrapped_prev):
            return

        index_mod: Any = None
        if self._core is not None:
            index_mod = self._core.index
        else:
            try:
                index_mod = self._load_core().index
            except (ImportError, OSError, ValueError):
                index_mod = None

        prev_all_generic, _prev_looks_followup, _prev_specific = _analyze_followup_tokens(
            index_mod, unwrapped_prev
        )
        if prev_all_generic:
            return

        self._last_substantive_query = unwrapped_prev

    def prefetch(self, query: str, *, session_id: str = "", **kwargs: Any) -> str:
        """Run synchronous hybrid search + ambient filtering (`< 50 ms`) with follow-up carry-over."""
        self._last_recall_count = 0
        self._last_carried_over = False
        if _is_background_turn_origin(self._consume_turn_origin(query, kwargs)):
            return ""
        if (
            os.environ.get("NREM_DREAM_ACTIVE", "").strip() == "1"
            or not query
            or not isinstance(query, str)
        ):
            return ""

        unwrapped_query, reply_body, quoted_context = _unwrap_telegram_reply(query)
        if not unwrapped_query:
            return ""

        # Slash commands stay silent without wiping substantive context (e.g. `/status` mid-session;
        # `/new` resets via `on_session_switch`).
        if reply_body.startswith("/") or (not reply_body and unwrapped_query.startswith("/")):
            return ""

        if (
            _SYSTEM_PROMPT_RUN_RE.search(reply_body) is not None
            or _SYSTEM_PROMPT_RUN_RE.search(unwrapped_query) is not None
        ):
            self._reset_followup_state()
            return ""

        # Decouple query-expansion context (`has_prior_query`, which may be seeded cold by
        # `on_turn_start(..., previous_message=...)`) from cached-block carry-over (`has_prior_block`).
        has_prior_query = bool(self._last_substantive_query.strip())
        has_prior_block = bool(self._last_prefetch_block)

        # Bare trivial prompt (no substantive quoted Telegram context): silent on cold start,
        # carries over cached block when warm; if seeded only with a prior query via `on_turn_start`,
        # refresh against `_last_substantive_query`.
        is_trivial = is_trivial_prompt(unwrapped_query)
        if is_trivial:
            if has_prior_block:
                self._last_recall_count = self._last_prefetch_count
                self._last_carried_over = True
                return self._last_prefetch_block
            if not has_prior_query:
                return ""

        try:
            core, cfg = self._ensure_runtime()
        except OSError as exc:
            if _is_mount_offline_oserror(exc):
                self._notify_storage_offline(context="prefetch")
            self._last_recall_count = 0
            return ""
        except (sqlite3.Error, ValueError, ImportError):
            self._last_recall_count = 0
            return ""

        if is_trivial:
            curr_all_generic, curr_looks_followup, curr_specific = True, True, ""
        else:
            curr_all_generic, curr_looks_followup, curr_specific = _analyze_followup_tokens(
                core.index, unwrapped_query
            )
        weak_sim_max = _get_followup_weak_sim_max(core.index)
        followup_max_words = int(getattr(cfg, "followup_max_words", 18))
        word_count = len(unwrapped_query.split())
        is_short_followup = word_count <= followup_max_words and curr_looks_followup

        # If a Telegram reply quotes non-matching conversational chatter but the user's reply itself
        # is a trivial/generic follow-up (e.g. `[Replying to: "Restarted container..."]\nGo ahead`),
        # allow follow-up carry-over within the word budget.
        reply_is_followup = False
        if quoted_context and reply_body:
            if is_trivial_prompt(reply_body):
                reply_is_followup = True
            else:
                r_all_generic, r_looks_followup, _ = _analyze_followup_tokens(
                    core.index, reply_body
                )
                reply_is_followup = r_all_generic or (
                    r_looks_followup and len(reply_body.split()) <= followup_max_words
                )
        if not is_short_followup and reply_is_followup and word_count <= followup_max_words:
            is_short_followup = True

        # Cold-start or over-budget generic-only confirmations/replies (including FR e.g.
        # "Oui, vas-y", "Apply") must remain silent instead of matching stray words.
        if curr_all_generic and (not has_prior_query or not is_short_followup):
            self._last_recall_count = 0
            return ""

        top_k = max(8, int(getattr(cfg, "ambient_top_k", 6)))
        kept: list[dict[str, Any]] = []
        used_expansion = False
        used_offline_fallback = False

        try:
            conn = _open_db_for_read(core, cfg)
            try:
                if curr_all_generic and has_prior_query and is_short_followup:
                    # Generic confirmations ("Oui, vas-y", "Apply", "Restarted, are we good now ?")
                    # after a substantive query (live or seeded via `on_turn_start`) skip noisy
                    # direct lookup and refresh against `_last_substantive_query`, rejecting weak
                    # (< weak_sim_max) hits so `_last_prefetch_block` carry-over triggers cleanly
                    # when warm or returns "" cleanly when cold.
                    exp_candidates, used_offline_fallback = _hybrid_search_for_read_status(
                        core, conn, cfg, self._last_substantive_query, top_k=top_k
                    )
                    exp_kept = core.index.select_ambient(exp_candidates, cfg)
                    exp_best = max(
                        (float(r.get("raw_sim", 0.0)) for r in exp_kept), default=0.0
                    )
                    kept = exp_kept if (exp_kept and exp_best >= weak_sim_max) else []
                    used_expansion = True
                else:
                    candidates, used_offline_fallback = _hybrid_search_for_read_status(
                        core, conn, cfg, unwrapped_query, top_k=top_k
                    )
                    kept = core.index.select_ambient(candidates, cfg)
                    direct_best = max(
                        (float(r.get("raw_sim", 0.0)) for r in kept), default=0.0
                    )

                    if not has_prior_query:
                        if (
                            kept
                            and is_short_followup
                            and direct_best < weak_sim_max
                            and _has_anaphoric_cue(core.index, unwrapped_query)
                        ):
                            kept = []
                    elif is_short_followup:
                        generic_noise = bool(kept and curr_all_generic)
                        weak_hit = bool(
                            kept and not curr_all_generic and direct_best < weak_sim_max
                        )
                        if not kept or generic_noise or weak_hit:
                            exp_query = (
                                f"{curr_specific}\n{self._last_substantive_query}"
                                if curr_specific
                                else self._last_substantive_query
                            )
                            exp_candidates = _hybrid_search_for_read(
                                core, conn, cfg, exp_query, top_k=top_k, sync=False
                            )
                            exp_kept = core.index.select_ambient(exp_candidates, cfg)
                            exp_best = max(
                                (float(r.get("raw_sim", 0.0)) for r in exp_kept),
                                default=0.0,
                            )
                            if not kept or generic_noise:
                                kept = (
                                    exp_kept
                                    if (exp_kept and exp_best >= weak_sim_max)
                                    else []
                                )
                                used_expansion = True
                            else:
                                if exp_kept and (
                                    exp_best >= weak_sim_max
                                    or exp_best > direct_best * 1.5
                                ):
                                    kept = exp_kept
                                    used_expansion = True
                                elif direct_best < weak_sim_max:
                                    kept = []
                                    used_expansion = True
            finally:
                conn.close()
        except OSError as exc:
            if _is_mount_offline_oserror(exc):
                self._notify_storage_offline(context="prefetch")
            self._last_recall_count = 0
            return ""
        except (sqlite3.Error, ValueError, ImportError):
            self._last_recall_count = 0
            return ""

        if used_offline_fallback:
            self._notify_storage_offline(context="prefetch")
        else:
            self._mark_storage_online()

        if kept:
            block = self._format_ambient_block(core, kept, session_id=session_id)
            self._last_recall_count = len(kept)
            self._last_prefetch_block = block
            self._last_prefetch_count = len(kept)
            if not used_expansion and not curr_all_generic:
                self._last_substantive_query = unwrapped_query
            return block

        if is_short_followup and has_prior_block:
            self._last_recall_count = self._last_prefetch_count
            self._last_carried_over = True
            return self._last_prefetch_block

        # Substantive (non-generic, non-followup) off-topic miss clears stale topic state.
        if not curr_all_generic and not is_short_followup:
            self._reset_followup_state()
        else:
            self._last_recall_count = 0
        return ""

    def recall_status(self) -> RecallStatus | None:
        """Return deterministic recall indicator status (`glyph="🧠"`) for the latest `prefetch()`."""
        if self._last_recall_count > 0:
            return RecallStatus(
                provider_label="nrem",
                count=self._last_recall_count,
                glyph=INDICATOR_GLYPH,
            )
        return None

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """Return OpenAI tool schemas (all 6 pre-init/primary; 3 read-only in non-primary contexts)."""
        if self._initialized and self._agent_context != "primary":
            return copy.deepcopy(_READONLY_TOOL_SCHEMAS)
        return copy.deepcopy(_TOOL_SCHEMAS)

    def handle_tool_call(
        self, tool_name: str, args: dict[str, Any], **kwargs: Any
    ) -> str:
        """Dispatch `memory_search`, `memory_similar`, `memory_read`, `memory_write`, `memory_patch`, `memory_delete`."""
        if args is None:
            call_args: dict[str, Any] = {}
        elif isinstance(args, dict):
            call_args = args
        else:
            return _json_error("ValidationError", "Tool arguments must be a JSON object.")

        if tool_name in _MUTATING_TOOLS and self._agent_context != "primary":
            return _json_error(
                "ReadOnlyContextError",
                f"Tool '{tool_name}' is not permitted in non-primary agent_context "
                f"'{self._agent_context}' (read-only mode).",
            )

        try:
            core, cfg = self._ensure_runtime()
        except (ImportError, ValueError) as exc:
            return _json_error(type(exc).__name__, str(exc))
        except OSError as exc:
            if tool_name in _MUTATING_TOOLS:
                if _is_mount_offline_oserror(exc):
                    self._notify_storage_offline(context="write")
                return _json_error("OSError", str(exc), offline=True)
            return _json_error(type(exc).__name__, str(exc))

        raw_kwarg_sid = kwargs.get("session_id")
        effective_sid = (
            str(raw_kwarg_sid).strip()
            if isinstance(raw_kwarg_sid, str) and raw_kwarg_sid.strip()
            else self._session_id
        )

        if tool_name == "memory_search":
            return self._tool_search(core, cfg, call_args, effective_session_id=effective_sid)
        if tool_name == "memory_similar":
            return self._tool_similar(core, cfg, call_args, effective_session_id=effective_sid)
        if tool_name == "memory_read":
            return self._tool_read(core, cfg, call_args, effective_session_id=effective_sid)
        if tool_name == "memory_write":
            return self._tool_write(core, cfg, call_args, effective_session_id=effective_sid)
        if tool_name == "memory_patch":
            return self._tool_patch(core, cfg, call_args, effective_session_id=effective_sid)
        if tool_name == "memory_delete":
            return self._tool_delete(core, cfg, call_args)

        return _json_error("UnknownToolError", f"Unknown memory tool: '{tool_name}'.")

    def _tool_search(
        self,
        core: SimpleNamespace,
        cfg: Any,
        args: dict[str, Any],
        *,
        effective_session_id: str | None = None,
    ) -> str:
        sid = self._session_id if effective_session_id is None else effective_session_id
        query = args.get("query")
        if not isinstance(query, str) or not query.strip():
            return _json_error("ValidationError", "'query' must be a non-empty string.")
        try:
            limit = _coerce_limit(args.get("limit"), 8)
            conn = _open_db_for_read(core, cfg)
            try:
                results, used_offline = _hybrid_search_for_read_status(
                    core, conn, cfg, query.strip(), top_k=limit
                )
            finally:
                conn.close()
        except (ValueError, sqlite3.Error, OSError) as exc:
            return _json_error(type(exc).__name__, str(exc))

        if not used_offline:
            self._mark_storage_online()

        return json.dumps(
            {
                "ok": True,
                "count": len(results),
                "results": results,
                "session_id": sid,
            }
        )

    def _tool_similar(
        self,
        core: SimpleNamespace,
        cfg: Any,
        args: dict[str, Any],
        *,
        effective_session_id: str | None = None,
    ) -> str:
        sid = self._session_id if effective_session_id is None else effective_session_id
        raw_input = (
            args.get("path_or_topic")
            if args.get("path_or_topic") is not None
            else (
                args.get("topic")
                if args.get("topic") is not None
                else (
                    args.get("query")
                    if args.get("query") is not None
                    else args.get("target", args.get("path"))
                )
            )
        )
        if not isinstance(raw_input, str) or not raw_input.strip():
            return _json_error(
                "ValidationError", "'path_or_topic' must be a non-empty string."
            )

        try:
            limit = _coerce_limit(args.get("limit"), 5)
        except ValueError as exc:
            return _json_error("ValidationError", str(exc))

        query_text = raw_input.strip()
        exclude_rel: str | None = None
        try:
            doc = core.store.read_memory(cfg, _normalize_memory_target(query_text))
            query_text = str(doc["content"])
            exclude_rel = str(doc["rel_path"])
        except (core.store.StoreError, FileNotFoundError, ValueError, OSError):
            exclude_rel = None

        try:
            conn = _open_db_for_read(core, cfg)
            try:
                results, used_offline = _hybrid_search_for_read_status(
                    core,
                    conn,
                    cfg,
                    query_text,
                    top_k=limit,
                    exclude_rel_path=exclude_rel,
                )
            finally:
                conn.close()
        except (sqlite3.Error, OSError) as exc:
            return _json_error(type(exc).__name__, str(exc))

        if not used_offline:
            self._mark_storage_online()

        return json.dumps(
            {
                "ok": True,
                "count": len(results),
                "excluded": exclude_rel,
                "results": results,
                "session_id": sid,
            }
        )

    def _tool_read(
        self,
        core: SimpleNamespace,
        cfg: Any,
        args: dict[str, Any],
        *,
        effective_session_id: str | None = None,
    ) -> str:
        sid = self._session_id if effective_session_id is None else effective_session_id
        target = (
            args.get("target")
            if args.get("target") is not None
            else (args.get("path") if args.get("path") is not None else args.get("rel_path"))
        )
        if not isinstance(target, str) or not target.strip():
            return _json_error("ValidationError", "'target' must be a non-empty string.")

        normalized_target = _normalize_memory_target(target)
        try:
            doc = core.store.read_memory(cfg, normalized_target)
        except (core.store.StoreError, FileNotFoundError, ValueError, OSError) as exc:
            return _json_error(type(exc).__name__, str(exc))

        self._mark_storage_online()
        return json.dumps({"ok": True, **doc, "session_id": sid})

    @staticmethod
    def _sync_index_after_write(
        core: SimpleNamespace, cfg: Any, written: dict[str, Any]
    ) -> dict[str, int]:
        """Synchronize `index.sqlite` after an atomic write/patch, forcing re-index on same-size edits."""
        conn = core.index.open_db(cfg)
        try:
            rel_path = written.get("rel_path")
            byte_count = written.get("bytes")
            if isinstance(rel_path, str) and isinstance(byte_count, int):
                cur = conn.execute(
                    "UPDATE memories SET mtime_ns = -1 WHERE rel_path = ? AND size_bytes = ?",
                    (rel_path, byte_count),
                )
                if conn.in_transaction:
                    if cur.rowcount:
                        conn.commit()
                    else:
                        conn.rollback()
            return dict(core.index.sync_index(conn, cfg))
        finally:
            conn.close()

    def _tool_write(
        self,
        core: SimpleNamespace,
        cfg: Any,
        args: dict[str, Any],
        *,
        effective_session_id: str | None = None,
    ) -> str:
        sid = self._session_id if effective_session_id is None else effective_session_id
        target = (
            args.get("target")
            if args.get("target") is not None
            else (args.get("path") if args.get("path") is not None else args.get("rel_path"))
        )
        content = args.get("content")
        expected_sha256 = args.get("expected_sha256")

        if not isinstance(target, str) or not target.strip():
            return _json_error("ValidationError", "'target' must be a non-empty string.")
        if not isinstance(content, str) or not content.strip():
            return _json_error("ValidationError", "'content' must be a non-empty string.")
        if expected_sha256 is not None and not isinstance(expected_sha256, str):
            return _json_error(
                "ValidationError", "'expected_sha256' must be a string when provided."
            )

        normalized_target = _normalize_memory_target(target)
        redacted_err = _contains_redacted_marker(normalized_target) or _contains_redacted_marker(
            content
        )
        if redacted_err is not None:
            return _json_error("RedactedContentError", redacted_err)

        try:
            expanded_content = _expand_current_session_tag(content, sid)
        except ValueError as exc:
            return _json_error("ValidationError", str(exc))

        matched_secret = core.secrets.scan_for_secrets(expanded_content)
        if matched_secret is not None:
            err = core.secrets.SecretDetectedError(matched_secret)
            return _json_error("SecretDetectedError", str(err), pattern=matched_secret)

        offline_exc = _check_corpus_writable_online(cfg)
        if offline_exc is not None:
            if _is_mount_offline_oserror(offline_exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(offline_exc), offline=True)

        write_fn = getattr(core.store, "write_memory", core.store.atomic_write_memory)
        try:
            written = write_fn(
                cfg,
                normalized_target,
                expanded_content,
                expected_sha256=expected_sha256,
                validate=True,
            )
            sync_stats = self._sync_index_after_write(core, cfg, written)
        except core.secrets.SecretDetectedError as exc:
            return _json_error(
                "SecretDetectedError",
                str(exc),
                pattern=getattr(exc, "pattern_name", ""),
            )
        except core.store.ConflictError as exc:
            return _json_error(
                "ConflictError",
                str(exc),
                expected_sha256=getattr(exc, "expected_sha256", None),
                actual_sha256=getattr(exc, "actual_sha256", None),
            )
        except (
            core.store.StoreError,
            sqlite3.Error,
            UnicodeError,
            ValueError,
        ) as exc:
            return _json_error(type(exc).__name__, str(exc))
        except OSError as exc:
            if _is_mount_offline_oserror(exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(exc), offline=True)

        self._mark_storage_online()
        payload: dict[str, Any] = {
            "ok": True,
            **written,
            "index": sync_stats,
            "session_id": sid,
        }
        return json.dumps(payload)

    def _tool_patch(
        self,
        core: SimpleNamespace,
        cfg: Any,
        args: dict[str, Any],
        *,
        effective_session_id: str | None = None,
    ) -> str:
        sid = self._session_id if effective_session_id is None else effective_session_id
        target = (
            args.get("target")
            if args.get("target") is not None
            else (args.get("path") if args.get("path") is not None else args.get("rel_path"))
        )
        old_text = args.get("old_text")
        new_text = args.get("new_text")
        replace_all = args.get("replace_all")
        append_val = args.get("append")
        append_text_alias = args.get("append_text")
        expected_sha256 = args.get("expected_sha256")

        if not isinstance(target, str) or not target.strip():
            return _json_error("ValidationError", "'target' must be a non-empty string.")
        if expected_sha256 is not None and not isinstance(expected_sha256, str):
            return _json_error(
                "ValidationError", "'expected_sha256' must be a string when provided."
            )
        if replace_all is not None and not isinstance(replace_all, bool):
            return _json_error(
                "ValidationError", "'replace_all' must be a boolean when provided."
            )
        if append_val is not None and append_text_alias is not None:
            return _json_error(
                "ValidationError",
                "Provide 'append' (not both 'append' and 'append_text').",
            )

        raw_append = append_val if append_val is not None else append_text_alias
        has_replace = old_text is not None or new_text is not None
        has_append = raw_append is not None

        if has_replace and has_append:
            return _json_error(
                "ValidationError",
                "Modes are mutually exclusive: provide either ('old_text' and 'new_text') "
                "or 'append', not both.",
            )
        if not has_replace and not has_append:
            return _json_error(
                "ValidationError",
                "Provide either ('old_text' and 'new_text') for exact replacement "
                "or 'append' to append text.",
            )

        if has_replace:
            if not isinstance(old_text, str) or not old_text:
                return _json_error(
                    "ValidationError", "'old_text' must be a non-empty string."
                )
            if not isinstance(new_text, str):
                return _json_error(
                    "ValidationError",
                    "'new_text' must be a string (pass '' to delete 'old_text').",
                )
            mode = "replace"
            incoming_text = new_text
        else:
            if replace_all is True:
                return _json_error(
                    "ValidationError",
                    "'replace_all' cannot be combined with 'append'.",
                )
            if not isinstance(raw_append, str) or not raw_append.strip():
                return _json_error(
                    "ValidationError",
                    "'append' must be a non-empty, non-whitespace string.",
                )
            mode = "append"
            incoming_text = raw_append

        normalized_target = _normalize_memory_target(target)
        redacted_err = _contains_redacted_marker(
            normalized_target
        ) or _contains_redacted_marker(incoming_text)
        if redacted_err is not None:
            return _json_error("RedactedContentError", redacted_err)

        try:
            expanded_incoming = _expand_current_session_tag(incoming_text, sid)
        except ValueError as exc:
            return _json_error("ValidationError", str(exc))

        matched_secret = core.secrets.scan_for_secrets(expanded_incoming)
        if matched_secret is not None:
            err = core.secrets.SecretDetectedError(matched_secret)
            return _json_error("SecretDetectedError", str(err), pattern=matched_secret)

        offline_exc = _check_corpus_writable_online(cfg)
        if offline_exc is not None:
            if _is_mount_offline_oserror(offline_exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(offline_exc), offline=True)

        write_fn = getattr(core.store, "write_memory", core.store.atomic_write_memory)
        try:
            core.store.resolve_memory_rel_path(cfg.memory_dir, normalized_target)
            doc = core.store.read_memory(cfg, normalized_target)
            current_sha256 = str(doc["sha256"])
            rel_path = str(doc["rel_path"])

            if expected_sha256 is not None:
                expected_norm = expected_sha256.strip().lower()
                if current_sha256 != expected_norm:
                    raise core.store.ConflictError(
                        f"Optimistic concurrency conflict on '{rel_path}': "
                        f"expected sha256 '{expected_norm}', found '{current_sha256}'.",
                        expected_sha256=expected_norm,
                        actual_sha256=current_sha256,
                    )

            existing_content = str(doc["content"])
            if existing_content.startswith("\ufeff"):
                existing_content = existing_content[1:]
            if "\r" in existing_content:
                existing_content = existing_content.replace("\r\n", "\n").replace("\r", "\n")

            if mode == "replace":
                assert isinstance(old_text, str)
                old_norm = (
                    old_text.replace("\r\n", "\n").replace("\r", "\n")
                    if "\r" in old_text
                    else old_text
                )
                new_norm = (
                    expanded_incoming.replace("\r\n", "\n").replace("\r", "\n")
                    if "\r" in expanded_incoming
                    else expanded_incoming
                )
                match_count = existing_content.count(old_norm)
                if match_count == 0:
                    return _json_error(
                        "PatchNotFoundError",
                        f"'old_text' was not found in '{rel_path}'. "
                        "Call memory_read to inspect the exact current text.",
                        rel_path=rel_path,
                        match_count=0,
                        sha256=current_sha256,
                    )
                if match_count > 1 and not bool(replace_all):
                    return _json_error(
                        "AmbiguousPatchError",
                        f"'old_text' matched {match_count} locations in '{rel_path}'; "
                        "include more surrounding context in 'old_text' to disambiguate, "
                        "or set replace_all=true.",
                        rel_path=rel_path,
                        match_count=match_count,
                        sha256=current_sha256,
                    )
                if bool(replace_all):
                    patched_content = existing_content.replace(old_norm, new_norm)
                    replacements = match_count
                else:
                    patched_content = existing_content.replace(old_norm, new_norm, 1)
                    replacements = 1
            else:
                append_norm = (
                    expanded_incoming.replace("\r\n", "\n").replace("\r", "\n")
                    if "\r" in expanded_incoming
                    else expanded_incoming
                )
                append_clean = append_norm.rstrip("\n")
                sep = (
                    ""
                    if (
                        not existing_content
                        or existing_content.endswith("\n")
                        or append_clean.startswith("\n")
                    )
                    else "\n"
                )
                patched_content = f"{existing_content}{sep}{append_clean}\n"
                replacements = 0

            written = write_fn(
                cfg,
                normalized_target,
                patched_content,
                expected_sha256=current_sha256,
                validate=True,
            )
            sync_stats = self._sync_index_after_write(core, cfg, written)
        except core.secrets.SecretDetectedError as exc:
            return _json_error(
                "SecretDetectedError",
                str(exc),
                pattern=getattr(exc, "pattern_name", ""),
            )
        except core.store.ConflictError as exc:
            return _json_error(
                "ConflictError",
                str(exc),
                expected_sha256=getattr(exc, "expected_sha256", None),
                actual_sha256=getattr(exc, "actual_sha256", None),
            )
        except (
            core.store.StoreError,
            FileNotFoundError,
            sqlite3.Error,
            UnicodeError,
            ValueError,
        ) as exc:
            return _json_error(type(exc).__name__, str(exc))
        except OSError as exc:
            if _is_mount_offline_oserror(exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(exc), offline=True)

        self._mark_storage_online()
        payload: dict[str, Any] = {
            "ok": True,
            "status": "patched",
            **written,
            "line_count": written["lines"],
            "mode": mode,
            "replacements": replacements,
            "previous_sha256": current_sha256,
            "index": sync_stats,
            "session_id": sid,
        }
        return json.dumps(payload)

    def _tool_delete(
        self, core: SimpleNamespace, cfg: Any, args: dict[str, Any]
    ) -> str:
        target = (
            args.get("target")
            if args.get("target") is not None
            else (args.get("path") if args.get("path") is not None else args.get("rel_path"))
        )
        expected_sha256 = args.get("expected_sha256")

        if not isinstance(target, str) or not target.strip():
            return _json_error("ValidationError", "'target' must be a non-empty string.")
        if expected_sha256 is not None and not isinstance(expected_sha256, str):
            return _json_error(
                "ValidationError", "'expected_sha256' must be a string when provided."
            )

        normalized_target = _normalize_memory_target(target)
        offline_exc = _check_corpus_writable_online(cfg)
        if offline_exc is not None:
            if _is_mount_offline_oserror(offline_exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(offline_exc), offline=True)

        try:
            deleted = core.store.delete_memory(
                cfg,
                normalized_target,
                expected_sha256=expected_sha256,
            )
            conn = core.index.open_db(cfg)
            try:
                sync_stats = core.index.sync_index(conn, cfg)
            finally:
                conn.close()
        except core.store.ConflictError as exc:
            return _json_error(
                "ConflictError",
                str(exc),
                expected_sha256=getattr(exc, "expected_sha256", None),
                actual_sha256=getattr(exc, "actual_sha256", None),
            )
        except (
            core.store.StoreError,
            FileNotFoundError,
            sqlite3.Error,
            ValueError,
        ) as exc:
            return _json_error(type(exc).__name__, str(exc))
        except OSError as exc:
            if _is_mount_offline_oserror(exc):
                self._notify_storage_offline(context="write")
            return _json_error("OSError", str(exc), offline=True)

        self._mark_storage_online()
        return json.dumps({"ok": True, **deleted, "index": sync_stats})


_PRIMARY_SYSTEM_PROMPT = """# nrem Persistent Memory Protocol

You have access to a shared Markdown + SQLite FTS5/TF-IDF memory corpus managed by `nrem`.

## 1. Corpus Layout, Routing, & File Rules
- **`topics/<slug>.md`**: Reusable technical domains, system architectures, debugging runbooks, operational gotchas, and explicit user preferences.
- **`projects/<slug>.md`**: Specific codebases, deployments, ongoing migrations, architectural decisions, and active workstreams.
- **`nrem` vs. Built-in `memory` Tool**: Persist ALL durable technical, project, architectural, debugging, and topic knowledge via `memory_patch` or `memory_write` (`nrem`) rather than Hermes's built-in `memory` (`MEMORY.md`) tool. Leave `USER.md` (`memory` with `target="user"`, if enabled) strictly for core user persona/profile attributes.
- **No Direct Shell / Terminal Edits**: NEVER create, edit, append to, overwrite, or delete files inside `memory_dir` via `terminal`, shell redirections, `sed`, or inline Python scripts. Always use `memory_patch`, `memory_write`, and `memory_delete` so Zero-Secrets scanning, `<150`-line bounds, `#conv:hermes:<id>` provenance expansion, atomic writes, and SQLite index synchronization are enforced.
- **Frontmatter (Mandatory)**: Every memory file MUST begin with YAML frontmatter containing a single-sentence `description`:
  ```markdown
  ---
  description: <One concise, keyword-rich sentence summarizing exact scope and when to load this file>
  ---
  ```
- **Size Cap (`<150` Lines)**: Keep every memory file under 150 lines. Split broad subjects into focused, cross-linked files; never create manual `_index.md` files.

## 2. Recall & Write Workflow
1. **Verify Before Relying**: Ambient `<memory-context>` recall hints contain **metadata-only one-line descriptions**, NOT full file contents. Always call `memory_read` on a candidate file before relying on its details (unless the user asked you not to).
2. **Search & Deduplicate First**: Use `memory_search` to locate existing notes. Always call `memory_similar` **before creating any new file** so you update an existing note instead of creating duplicates.
3. **Incremental Patch vs. Full Write**: Prefer `memory_patch` (`old_text`/`new_text` exact replacement or `append`) when adding bullets or editing lines in an existing note; use `memory_write` when creating a new note or performing a full-file rewrite.
4. **Optimistic Concurrency**: When modifying an existing file via `memory_patch` or `memory_write`, or removing an obsolete note via `memory_delete`, pass the `expected_sha256` returned by `memory_read` when available.
5. **Proactive Synthesis**: At the end of substantive turns that uncover durable root causes, architectural decisions, verified configurations, or explicit user instructions, update `topics/<slug>.md` or `projects/<slug>.md` via `memory_patch` (or `memory_write` for new notes) without waiting to be asked.

## 3. Provenance, Zero-Secrets, & Silent Execution
- **Provenance Tags**: Tag anchored bullets with `#direct` (explicit user statement/preference), `#time:YYYY-MM-DD`, and `#conv:hermes:<id>` (using the `session_id` surfaced in recall headers and tool responses, or `#conv:hermes:current` to auto-expand to the active session ID).
- **Strict Zero-Secrets Policy & Safe Placeholders**: NEVER persist real credentials, API keys, passwords, bearer/session tokens, private keys, `[redacted]`, or `***` / `head...tail` masks. Record **only environment variable names or secret file paths**. When documenting config/CLI/header syntax examples, wrap dummy placeholders in `<angle_brackets>` or `${ENV_VAR}` (e.g. `secretKey: "<placeholder>"`, `Authorization: "Basic <base64>"`, `--token=${API_TOKEN}`, `redis://:<password>@host:6379/0`, or `${DATABASE_URL}`) and avoid bare `Bearer <20+_char_identifier>`, `user:pass@` DB DSNs, or unquoted dummy values after `secretKey:` / `--token` so Hermes's egress redactor preserves them untouched.
- **Silent Execution**: Recall and maintain memories seamlessly as part of normal work. Do not narrate routine memory lookups or writes unless the user explicitly asks about memory."""

_READONLY_SYSTEM_PROMPT = """# nrem Persistent Memory Protocol (Read-Only Context)

You are running in a non-primary execution context (`subagent`, `cron`, or `flush`) with read-only posture over the `nrem` Markdown memory corpus (`topics/<slug>.md` and `projects/<slug>.md`).

- **Verify Before Relying**: Ambient `<memory-context>` recall hints contain metadata-only one-line descriptions, NOT full file contents. Call `memory_read` before relying on any candidate file (unless instructed otherwise).
- **Targeted Lookup**: Use `memory_search` and `memory_similar` to locate relevant technical runbooks, architecture notes, and project context.
- **Read-Only Operating Mode**: Do NOT perform autonomous or end-of-turn memory synthesis, file creation, modification, or deletion from this non-primary worker context.
- **Zero-Secrets & Silent Execution**: Never echo credentials or secret values, and use memory lookups silently without narrating tool mechanics."""

_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "memory_search",
        "description": (
            "Hybrid BM25 (FTS5) + TF-IDF search over the nrem Markdown memory corpus "
            "(topics/ and projects/). Returns ranked paths, titles, and descriptions."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural-language question, keywords, or code identifiers to search.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of results to return (default: 8, max: 50).",
                    "default": 8,
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_similar",
        "description": (
            "Find existing memory files similar to an existing note path or proposed topic/draft "
            "summary. Call before creating a new memory file to prevent duplicates."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path_or_topic": {
                    "type": "string",
                    "description": "Relative memory path (e.g. 'topics/foo.md') or proposed topic/summary text.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of similar notes to return (default: 5, max: 50).",
                    "default": 5,
                },
            },
            "required": ["path_or_topic"],
        },
    },
    {
        "name": "memory_read",
        "description": (
            "Read a Markdown memory file inside the nrem corpus and return its full content, "
            "parsed frontmatter metadata, line count, and SHA-256 digest."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Relative path inside memory_dir (e.g. 'topics/foo.md' or 'projects/bar.md') or absolute path within memory_dir.",
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "memory_write",
        "description": (
            "Atomically validate and write a Markdown memory file under 'topics/<slug>.md' or "
            "'projects/<slug>.md' (enforcing Zero-Secrets, single-line YAML description frontmatter, "
            "<=150 lines, optional expected_sha256 OCC) and synchronize the SQLite search index."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Target relative path inside 'topics/' or 'projects/' (e.g. 'topics/pgbouncer.md').",
                },
                "content": {
                    "type": "string",
                    "description": "Complete Markdown content starting with YAML frontmatter ('---\\ndescription: ...\\n---') and body (<150 lines, zero secrets).",
                },
                "expected_sha256": {
                    "type": "string",
                    "description": "Optional SHA-256 digest from memory_read for optimistic concurrency control (pass '' when asserting new file creation).",
                },
            },
            "required": ["target", "content"],
        },
    },
    {
        "name": "memory_patch",
        "description": (
            "Atomically patch an existing Markdown memory file under 'topics/<slug>.md' or "
            "'projects/<slug>.md' via either exact substring replacement ('old_text' + 'new_text', "
            "optional 'replace_all') or end-of-file 'append' (enforcing Zero-Secrets, single-line "
            "YAML description frontmatter, <=150 lines, and SHA-256 OCC) and sync the SQLite index."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Target relative path of an existing note inside 'topics/' or 'projects/' (e.g. 'topics/pgbouncer.md').",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text to replace (non-empty string; use with 'new_text', mutually exclusive with 'append').",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text for 'old_text' (pass '' to delete 'old_text'; mutually exclusive with 'append').",
                },
                "replace_all": {
                    "type": "boolean",
                    "description": "When true, replace every occurrence of 'old_text'; when false (default), reject ambiguous multi-matches.",
                    "default": False,
                },
                "append": {
                    "type": "string",
                    "description": "Markdown text (e.g. new bullet(s) or section) to append cleanly at the end of the existing note (mutually exclusive with 'old_text'/'new_text').",
                },
                "expected_sha256": {
                    "type": "string",
                    "description": "Optional SHA-256 digest from memory_read for optimistic concurrency verification.",
                },
            },
            "required": ["target"],
        },
    },
    {
        "name": "memory_delete",
        "description": (
            "Delete an obsolete Markdown memory file under 'topics/' or 'projects/' with optional "
            "SHA-256 optimistic concurrency verification and synchronize the SQLite search index."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Relative path inside 'topics/' or 'projects/' to delete (e.g. 'topics/old-note.md').",
                },
                "expected_sha256": {
                    "type": "string",
                    "description": "Optional SHA-256 digest from memory_read to verify before unlinking.",
                },
            },
            "required": ["target"],
        },
    },
]

_READONLY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    schema
    for schema in _TOOL_SCHEMAS
    if schema["name"] in ("memory_search", "memory_similar", "memory_read")
]

__all__ = [
    "INDICATOR_GLYPH",
    "MemoryProvider",
    "NremMemoryProvider",
    "RecallStatus",
    "is_trivial_prompt",
    "register",
]
