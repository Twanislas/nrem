"""Unified multi-harness installer, uninstaller, and standalone plugin bundler."""

from __future__ import annotations

import importlib.resources
import json
import os
import shutil
import sqlite3
import stat
import urllib.request
from pathlib import Path
from typing import Any

import nrem.config as nrem_config
from nrem.config import load_config, save_config

SUPPORTED_TARGETS = ("antigravity", "hermes")
_TARGET_ALIASES = {
    "agy": "antigravity",
    "antigravity": "antigravity",
    "hermes": "hermes",
}
_LAUNCHER_MARKER = "# nrem-stdlib-launcher"
_PROMPT_FILENAMES = ("DREAM_PROMPT.md", "MEMORY_BOOTSTRAP.md", "MEMORY_STUDY.md")
_SYSTEMD_FILENAMES = ("nrem-dream.service", "nrem-dream.timer")
DEFAULT_AGY_PROJECT_NAME = "💤 nrem Dreams"
_LEGACY_AGY_PROJECT_NAMES = ("nrem-memory",)
_HERMES_ACTIVATION_HINT = (
    "hermes config set memory.provider nrem && "
    "hermes config set memory.memory_enabled false && "
    "hermes config set memory.user_profile_enabled true && "
    "systemctl --user restart hermes-gateway.service"
)
_SYSTEMD_ACTIVATION_HINT = (
    "systemctl --user daemon-reload && systemctl --user enable --now nrem-dream.timer"
)
_BUNDLED_ROOT = Path(__file__).resolve().parent / "_bundled"


def _expand_path(value: Path | str) -> Path:
    return Path(os.path.expandvars(str(value))).expanduser().resolve()


def _is_nrem_repo_checkout(candidate: Path) -> bool:
    return (candidate / "src" / "nrem" / "__init__.py").is_file() and (
        (candidate / "plugins" / "antigravity").is_dir()
        or (candidate / "plugins" / "hermes").is_dir()
    )


def _default_repo_root(*, prefer_bundled: bool = True) -> Path:
    env_repo = os.environ.get("NREM_REPO_ROOT", "").strip()
    if env_repo:
        return _expand_path(env_repo)
    if prefer_bundled and (_BUNDLED_ROOT / "plugins").is_dir():
        return _BUNDLED_ROOT
    pkg_root = Path(__file__).resolve().parents[2]
    if (pkg_root / "src" / "nrem" / "__init__.py").is_file() and (
        (pkg_root / "plugins").is_dir() or (pkg_root / "src" / "nrem").is_dir()
    ):
        return pkg_root
    try:
        cwd = Path.cwd().resolve()
        for candidate in (cwd, *cwd.parents):
            if _is_nrem_repo_checkout(candidate):
                return candidate
    except OSError:
        pass
    return pkg_root


def _normalize_targets(targets: list[str] | None) -> list[str]:
    if not targets:
        return list(SUPPORTED_TARGETS)
    normalized: list[str] = []
    for raw in targets:
        key = raw.strip().lower()
        if not key:
            continue
        if key == "all":
            for t in SUPPORTED_TARGETS:
                if t not in normalized:
                    normalized.append(t)
            continue
        mapped = _TARGET_ALIASES.get(key)
        if mapped is None:
            raise ValueError(
                f"Unknown harness target {raw!r}; expected one of {SUPPORTED_TARGETS} (or 'all')."
            )
        if mapped not in normalized:
            normalized.append(mapped)
    return normalized or list(SUPPORTED_TARGETS)


def _resolve_paths(
    *,
    home_dir: Path | str | None,
    config_path: Path | str | None,
    state_dir: Path | str | None,
    memory_dir: Path | str | None,
) -> tuple[Path, Path, Path, Path, Path, Path, Path]:
    if home_dir is not None:
        home = _expand_path(home_dir)
        xdg_config = home / ".config"
        cfg_path = (
            _expand_path(config_path)
            if config_path is not None
            else (xdg_config / "nrem" / "config.json")
        )
        st_dir = (
            _expand_path(state_dir)
            if state_dir is not None
            else (home / ".local" / "state" / "nrem")
        )
        data_dir = home / ".local" / "share" / "nrem"
        mem_dir = (
            _expand_path(memory_dir)
            if memory_dir is not None
            else (data_dir / "memory")
        )
        bin_dir = home / ".local" / "bin"
        user_systemd_dir = xdg_config / "systemd" / "user"
        return home, cfg_path, st_dir, mem_dir, bin_dir, data_dir, user_systemd_dir

    home = _expand_path(Path.home())
    xdg_config = (
        _expand_path(os.environ["XDG_CONFIG_HOME"])
        if os.environ.get("XDG_CONFIG_HOME", "").strip()
        else (home / ".config")
    )
    xdg_state = (
        _expand_path(os.environ["XDG_STATE_HOME"])
        if os.environ.get("XDG_STATE_HOME", "").strip()
        else (home / ".local" / "state")
    )
    xdg_data = (
        _expand_path(os.environ["XDG_DATA_HOME"])
        if os.environ.get("XDG_DATA_HOME", "").strip()
        else (home / ".local" / "share")
    )
    data_dir = xdg_data / "nrem"

    raw_cfg = config_path if config_path is not None else os.environ.get("NREM_CONFIG", "").strip()
    cfg_path = (
        _expand_path(raw_cfg)
        if raw_cfg
        else (xdg_config / "nrem" / "config.json").resolve()
    )

    raw_state = state_dir if state_dir is not None else os.environ.get("NREM_STATE_DIR", "").strip()
    st_dir = (
        _expand_path(raw_state)
        if raw_state
        else (xdg_state / "nrem").resolve()
    )

    raw_mem = memory_dir if memory_dir is not None else os.environ.get("NREM_MEMORY_DIR", "").strip()
    mem_dir = (
        _expand_path(raw_mem)
        if raw_mem
        else (data_dir / "memory").resolve()
    )

    bin_dir = home / ".local" / "bin"
    user_systemd_dir = (xdg_config / "systemd" / "user").resolve()
    return home, cfg_path, st_dir, mem_dir, bin_dir, data_dir, user_systemd_dir


def _target_plugin_dest(home: Path, target: str, *, explicit_home: bool = False) -> Path:
    if target == "antigravity":
        return home / ".gemini" / "config" / "plugins" / "nrem"
    if target == "hermes":
        if not explicit_home:
            hermes_home = os.environ.get("HERMES_HOME", "").strip()
            if hermes_home:
                return _expand_path(hermes_home) / "plugins" / "nrem"
        return home / ".hermes" / "plugins" / "nrem"
    raise ValueError(f"Unsupported target: {target}")


def _write_text_atomic(dest: Path, text: str, *, mode: int | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".{dest.name}.tmp.{os.getpid()}"
    try:
        tmp.write_text(text, encoding="utf-8")
        if mode is not None:
            tmp.chmod(mode)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


def _has_cached_memories(db_path: Path) -> bool:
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


def _is_unmounted_bare_memory_dir(active_mem: Path, active_state: Path) -> bool:
    """Return True when `index.sqlite` caches >= 1 row while `active_mem` lacks `topics/` & `projects/` (`0` `.md`)."""
    db_path = active_state / "index.sqlite"
    if not _has_cached_memories(db_path):
        return False

    try:
        root_lst = os.lstat(active_mem)
    except FileNotFoundError:
        return True
    except OSError:
        return True

    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        return True

    for sub_name in ("topics", "projects"):
        try:
            sub_lst = os.lstat(active_mem / sub_name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            return True
        if stat.S_ISDIR(sub_lst.st_mode) and not stat.S_ISLNK(sub_lst.st_mode):
            return False

    try:
        with os.scandir(active_mem) as it:
            for entry in it:
                if entry.name.startswith(".") or not entry.name.endswith(".md") or entry.name == ".md":
                    continue
                if entry.is_file(follow_symlinks=False):
                    return False
    except OSError:
        return True

    return True


def _resolve_target_sources(
    selected: list[str],
    effective_repo: Path,
    *,
    editable: bool,
    explicit_repo: bool,
) -> dict[str, Path]:
    sources: dict[str, Path] = {}
    if editable:
        plugins_dir = effective_repo / "plugins"
        if not plugins_dir.is_dir():
            if not explicit_repo:
                raise ValueError(
                    "Editable install (--editable) requires a source repository checkout; "
                    "pass --repo-root <path> when running from an installed wheel."
                )
            raise ValueError(
                f"Editable install (--editable) requires a valid nrem source checkout with plugins/ "
                f"(missing {plugins_dir})."
            )
        for target in selected:
            cand = plugins_dir / target
            if not cand.is_dir():
                raise FileNotFoundError(
                    f"Plugin source directory for target {target!r} not found: {cand}"
                )
            sources[target] = cand
        return sources

    for target in selected:
        repo_cand = effective_repo / "plugins" / target
        repo_bundled_cand = effective_repo / "src" / "nrem" / "_bundled" / "plugins" / target
        pkg_bundled_cand = _BUNDLED_ROOT / "plugins" / target
        if not explicit_repo and pkg_bundled_cand.is_dir():
            sources[target] = pkg_bundled_cand
        elif repo_cand.is_dir():
            sources[target] = repo_cand
        elif repo_bundled_cand.is_dir():
            sources[target] = repo_bundled_cand
        else:
            raise FileNotFoundError(
                f"Plugin source directory for target {target!r} not found: {repo_cand}"
            )
    return sources


def _ensure_cli_launcher(bin_dir: Path, src_dir: Path, *, upgrade: bool = False) -> dict[str, Any]:
    launcher = bin_dir / "nrem"
    src_literal = repr(str(_expand_path(src_dir)))
    script = (
        "#!/usr/bin/env python3\n"
        f"{_LAUNCHER_MARKER}\n"
        "import os\n"
        "import sys\n\n"
        f"_SRC_DIR = {src_literal}\n"
        "if _SRC_DIR and os.path.isdir(_SRC_DIR) and _SRC_DIR not in sys.path:\n"
        "    sys.path.insert(0, _SRC_DIR)\n\n"
        "try:\n"
        "    from nrem.cli import main\n"
        "except ModuleNotFoundError:\n"
        "    for _mod in [k for k in list(sys.modules) if k == 'nrem' or k.startswith('nrem.')]:\n"
        "        sys.modules.pop(_mod, None)\n"
        "    _home = os.path.expanduser('~')\n"
        "    _hermes_home = os.environ.get('HERMES_HOME', '').strip()\n"
        "    _vendor_fallbacks = [\n"
        "        os.path.join(_home, '.gemini', 'config', 'plugins', 'nrem', 'vendor'),\n"
        "    ]\n"
        "    if _hermes_home:\n"
        "        _vendor_fallbacks.append(\n"
        "            os.path.join(os.path.expanduser(os.path.expandvars(_hermes_home)), 'plugins', 'nrem', 'vendor')\n"
        "        )\n"
        "    _vendor_fallbacks.append(os.path.join(_home, '.hermes', 'plugins', 'nrem', 'vendor'))\n"
        "    for _vdir in _vendor_fallbacks:\n"
        "        if os.path.isdir(_vdir) and _vdir not in sys.path:\n"
        "            sys.path.append(_vdir)\n"
        "    from nrem.cli import main\n\n"
        'if __name__ == "__main__":\n'
        "    raise SystemExit(main())\n"
    )

    if launcher.exists():
        is_nrem_launcher = False
        try:
            existing_text = launcher.read_text(encoding="utf-8", errors="replace")
            is_nrem_launcher = _LAUNCHER_MARKER in existing_text
        except OSError:
            is_nrem_launcher = False

        if upgrade and is_nrem_launcher:
            _write_text_atomic(launcher, script, mode=0o755)
            return {"path": str(launcher), "action": "updated"}
        return {"path": str(launcher), "action": "preserved"}

    _write_text_atomic(launcher, script, mode=0o755)
    return {"path": str(launcher), "action": "created"}


def _install_packaged_prompts(effective_repo: Path, data_dir: Path) -> dict[str, Any]:
    prompts_dest = data_dir / "prompts"
    prompts_dest.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    source_dirs = [
        effective_repo / "prompts",
        effective_repo / "src" / "nrem" / "prompts",
    ]
    found_dir = next((d for d in source_dirs if d.is_dir()), None)
    if found_dir is not None:
        for md_file in sorted(found_dir.glob("*.md")):
            if not md_file.is_file():
                continue
            _write_text_atomic(prompts_dest / md_file.name, md_file.read_text(encoding="utf-8"))
            copied.append(md_file.name)
    else:
        try:
            pkg_prompts = importlib.resources.files("nrem").joinpath("prompts")
            for name in _PROMPT_FILENAMES:
                entry = pkg_prompts.joinpath(name)
                try:
                    raw_text = entry.read_text(encoding="utf-8")
                except (FileNotFoundError, OSError):
                    continue
                _write_text_atomic(prompts_dest / name, raw_text)
                copied.append(name)
        except (ImportError, TypeError, FileNotFoundError, OSError):
            pass

    return {"dest": str(prompts_dest), "files": copied}


def _install_packaged_systemd(
    effective_repo: Path,
    data_dir: Path,
    user_systemd_dir: Path,
) -> dict[str, Any]:
    systemd_dest = data_dir / "systemd"
    systemd_dest.mkdir(parents=True, exist_ok=True)
    user_systemd_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []

    source_dirs = [
        effective_repo / "systemd",
        effective_repo / "src" / "nrem" / "systemd",
    ]
    found_dir = next((d for d in source_dirs if d.is_dir()), None)
    if found_dir is not None:
        for unit_name in _SYSTEMD_FILENAMES:
            unit_file = found_dir / unit_name
            if not unit_file.is_file():
                continue
            raw_text = unit_file.read_text(encoding="utf-8")
            _write_text_atomic(systemd_dest / unit_name, raw_text)
            _write_text_atomic(user_systemd_dir / unit_name, raw_text)
            copied.append(unit_name)
    else:
        try:
            pkg_systemd = importlib.resources.files("nrem").joinpath("systemd")
            for name in _SYSTEMD_FILENAMES:
                entry = pkg_systemd.joinpath(name)
                try:
                    raw_text = entry.read_text(encoding="utf-8")
                except (FileNotFoundError, OSError):
                    continue
                _write_text_atomic(systemd_dest / name, raw_text)
                _write_text_atomic(user_systemd_dir / name, raw_text)
                copied.append(name)
        except (ImportError, TypeError, FileNotFoundError, OSError):
            pass

    user_units = [str(user_systemd_dir / name) for name in copied]
    data_units = [str(systemd_dest / name) for name in copied]
    return {
        "dest": str(systemd_dest),
        "user_unit_dir": str(user_systemd_dir),
        "files": copied,
        "user_units": user_units,
        "staged_paths": [*data_units, *user_units],
        "activation_hint": _SYSTEMD_ACTIVATION_HINT,
    }


def _provision_antigravity_project(home: Path, active_mem: Path, *, force: bool) -> dict[str, Any]:
    project_file = home / ".gemini" / "config" / "projects" / "nrem-memory.json"
    existed = project_file.exists()
    existing_obj: dict[str, Any] = {}
    if existed:
        try:
            parsed = json.loads(project_file.read_text(encoding="utf-8"))
            if isinstance(parsed, dict):
                existing_obj = parsed
        except (OSError, json.JSONDecodeError):
            existing_obj = {}

    if existed and not force:
        return {"path": str(project_file), "action": "preserved"}

    mem_str = str(active_mem)
    mem_trailing = mem_str if mem_str.endswith("/") else f"{mem_str}/"
    desired_uri = f"file://{mem_str}"
    desired_allow = [
        f"read_file({mem_trailing})",
        f"write_file({mem_trailing})",
    ]
    existing_name = existing_obj.get("name")
    if (
        isinstance(existing_name, str)
        and existing_name.strip()
        and existing_name not in _LEGACY_AGY_PROJECT_NAMES
    ):
        project_name = existing_name
    else:
        project_name = DEFAULT_AGY_PROJECT_NAME

    if existing_obj:
        try:
            cur_uri = existing_obj["projectResources"]["resources"][0]["gitFolder"]["folderUri"]
            cur_allow = existing_obj["permissionGrants"]["permissionGrants"]["allow"]
            cur_v2 = existing_obj["permissionGrants"].get("v2Migrated") is True
        except (KeyError, IndexError, TypeError):
            cur_uri, cur_allow, cur_v2 = None, None, False
        if (
            cur_uri == desired_uri
            and cur_allow == desired_allow
            and cur_v2
            and existing_obj.get("name") == project_name
        ):
            return {"path": str(project_file), "action": "preserved"}

    payload = dict(existing_obj) if existing_obj else {}
    payload["id"] = "nrem-memory"
    payload["name"] = project_name
    payload["projectResources"] = {
        "resources": [
            {
                "gitFolder": {
                    "folderUri": desired_uri,
                }
            }
        ]
    }
    payload["permissionGrants"] = {
        "permissionGrants": {
            "allow": desired_allow,
        },
        "v2Migrated": True,
    }
    payload.setdefault(
        "settings",
        {
            "fileAccessPolicy": "AGENT_SETTING_POLICY_ALLOW",
            "sandboxMode": False,
            "autoExecutionPolicy": "CASCADE_COMMANDS_AUTO_EXECUTION_EAGER",
            "permissionPreset": "AGENT_PERMISSION_PRESET_TURBO",
        },
    )
    payload.setdefault("isWorkspaceOnly", False)
    _write_text_atomic(project_file, json.dumps(payload, indent=2) + "\n")
    return {"path": str(project_file), "action": "updated" if existed else "created"}


def _copy_antigravity_logo_if_present(
    effective_repo: Path,
    plugin_dir: Path,
    *,
    allow_bundled_fallback: bool = True,
) -> bool:
    candidates: list[Path] = [
        effective_repo / "assets" / "logo.svg",
        effective_repo / "src" / "nrem" / "_bundled" / "assets" / "logo.svg",
        plugin_dir / "assets" / "logo.svg",
    ]
    if allow_bundled_fallback:
        candidates.append(_BUNDLED_ROOT / "assets" / "logo.svg")

    logo_src = next((cand for cand in candidates if cand.is_file()), None)
    if logo_src is None:
        return False

    logo_dest = plugin_dir / "assets" / "logo.svg"
    logo_dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        if logo_dest.exists() and logo_src.resolve() == logo_dest.resolve():
            return True
    except OSError:
        pass
    shutil.copy2(logo_src, logo_dest)
    return True


def _ensure_dir_mode_0700(path: Path) -> None:
    existed = path.exists()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        try:
            path.chmod(0o700)
        except OSError:
            pass


def _mkdir_shared_aware(target_dir: Path) -> None:
    core_fn = getattr(nrem_config, "mkdir_shared_aware", None)
    if callable(core_fn):
        core_fn(target_dir)
        return

    missing: list[Path] = []
    cur = target_dir
    while not cur.exists():
        missing.append(cur)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent

    if not missing:
        return

    is_shared = False
    try:
        if cur.exists():
            mode = cur.stat().st_mode
            if bool(mode & stat.S_ISGID) or (
                bool(mode & stat.S_IWGRP) and not bool(mode & stat.S_IWOTH)
            ):
                is_shared = True
    except OSError:
        is_shared = False

    for to_create in reversed(missing):
        to_create.mkdir(exist_ok=True)
        if is_shared:
            try:
                to_create.chmod(0o2775)
            except OSError:
                try:
                    to_create.chmod(0o775)
                except OSError:
                    pass


def _copy_plugin_tree(src_dir: Path, dest_dir: Path) -> None:
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = dest_dir.parent / f".{dest_dir.name}.staging.{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        shutil.copytree(
            src_dir,
            staging,
            symlinks=False,
            copy_function=shutil.copy2,
            ignore=shutil.ignore_patterns("vendor", "__pycache__", "*.pyc", "*.pyo", ".DS_Store"),
        )
        if dest_dir.is_symlink() or dest_dir.is_file():
            dest_dir.unlink()
            os.replace(staging, dest_dir)
        elif dest_dir.exists():
            backup = dest_dir.parent / f".{dest_dir.name}.old.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(dest_dir, backup)
            try:
                os.replace(staging, dest_dir)
            finally:
                if backup.exists():
                    shutil.rmtree(backup)
        else:
            os.replace(staging, dest_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _symlink_plugin_tree(src_dir: Path, dest_dir: Path) -> None:
    dest_dir.parent.mkdir(parents=True, exist_ok=True)
    resolved_src = src_dir.resolve()
    tmp_link = dest_dir.parent / f".{dest_dir.name}.link.{os.getpid()}"
    tmp_link.unlink(missing_ok=True)
    try:
        tmp_link.symlink_to(resolved_src)
        if dest_dir.is_symlink() or dest_dir.is_file():
            os.replace(tmp_link, dest_dir)
        elif dest_dir.exists():
            backup = dest_dir.parent / f".{dest_dir.name}.old.{os.getpid()}"
            if backup.exists():
                shutil.rmtree(backup)
            os.replace(dest_dir, backup)
            try:
                os.replace(tmp_link, dest_dir)
            finally:
                if backup.exists():
                    shutil.rmtree(backup)
        else:
            os.replace(tmp_link, dest_dir)
    finally:
        if tmp_link.is_symlink() or tmp_link.exists():
            tmp_link.unlink(missing_ok=True)


def _copy_traversable_pkg(
    traversable: Any,
    dest_dir: Path,
    *,
    in_prompts: bool = False,
    in_systemd: bool = False,
) -> None:
    try:
        children = list(traversable.iterdir())
    except (AttributeError, NotImplementedError, FileNotFoundError, OSError):
        return

    for child in sorted(children, key=lambda entry: getattr(entry, "name", "")):
        name = getattr(child, "name", "")
        if (
            not name
            or name in ("__pycache__", ".DS_Store", "_bundled")
            or name.endswith((".pyc", ".pyo"))
        ):
            continue
        try:
            is_dir = bool(child.is_dir())
        except OSError:
            is_dir = False
        if is_dir:
            _copy_traversable_pkg(
                child,
                dest_dir / name,
                in_prompts=(in_prompts or name == "prompts"),
                in_systemd=(in_systemd or name == "systemd"),
            )
            continue
        try:
            is_file = bool(child.is_file())
        except OSError:
            is_file = False
        if not is_file:
            continue
        if (
            name.endswith(".py")
            or (in_prompts and name.endswith(".md"))
            or (in_systemd and name.endswith((".service", ".timer")))
        ):
            dest_dir.mkdir(parents=True, exist_ok=True)
            (dest_dir / name).write_bytes(child.read_bytes())


def _enforce_bin_executable(plugin_dir: Path) -> None:
    plugin_bin_dir = plugin_dir / "bin"
    if plugin_bin_dir.is_dir():
        for bin_entry in plugin_bin_dir.iterdir():
            if bin_entry.is_file() and not bin_entry.is_symlink():
                try:
                    bin_entry.chmod(0o755)
                except OSError:
                    pass


def _populate_plugin_vendor(effective_repo: Path, plugin_dest: Path) -> dict[str, Any]:
    """Vendor `nrem` + `prompts/*.md` into `<plugin_dest>/vendor/` as regular files (zero symlinks)."""
    vendor_dir = plugin_dest / "vendor"
    if vendor_dir.is_symlink() or vendor_dir.is_file():
        vendor_dir.unlink()
    elif vendor_dir.exists():
        shutil.rmtree(vendor_dir)

    dest_pkg = vendor_dir / "nrem"
    dest_vendor_prompts = vendor_dir / "prompts"
    ignore_fn = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "_bundled")
    src_pkg = effective_repo / "src" / "nrem"

    if src_pkg.is_dir():
        source_kind = "repo_src"
        shutil.copytree(src_pkg, dest_pkg, symlinks=False, ignore=ignore_fn)
        repo_prompts = effective_repo / "prompts"
        prompts_src = repo_prompts if repo_prompts.is_dir() else (dest_pkg / "prompts")
        if prompts_src.is_dir():
            dest_vendor_prompts.mkdir(parents=True, exist_ok=True)
            (dest_pkg / "prompts").mkdir(parents=True, exist_ok=True)
            for md_file in sorted(prompts_src.glob("*.md")):
                if not md_file.is_file():
                    continue
                raw = md_file.read_bytes()
                (dest_vendor_prompts / md_file.name).write_bytes(raw)
                pkg_md = dest_pkg / "prompts" / md_file.name
                if not pkg_md.is_file():
                    pkg_md.write_bytes(raw)
    else:
        source_kind = "package_resources"
        dest_pkg.mkdir(parents=True, exist_ok=True)
        pkg_res = importlib.resources.files("nrem")
        _copy_traversable_pkg(pkg_res, dest_pkg)

        pkg_prompts_dir = dest_pkg / "prompts"
        pkg_prompts_dir.mkdir(parents=True, exist_ok=True)
        dest_vendor_prompts.mkdir(parents=True, exist_ok=True)
        try:
            res_prompts = pkg_res.joinpath("prompts")
            for pname in _PROMPT_FILENAMES:
                dest_md = pkg_prompts_dir / pname
                if not dest_md.is_file():
                    try:
                        dest_md.write_bytes(res_prompts.joinpath(pname).read_bytes())
                    except (FileNotFoundError, OSError):
                        continue
        except (AttributeError, FileNotFoundError, OSError):
            pass

        for md_file in sorted(pkg_prompts_dir.glob("*.md")):
            if md_file.is_file():
                (dest_vendor_prompts / md_file.name).write_bytes(md_file.read_bytes())

    init_file = dest_pkg / "__init__.py"
    if not init_file.is_file():
        init_file.write_text('__version__ = "0.1.0"\n', encoding="utf-8")

    _enforce_bin_executable(plugin_dest)

    return {
        "vendor_dir": str(vendor_dir),
        "package_dir": str(dest_pkg),
        "source": source_kind,
    }


def install_targets(
    targets: list[str] | None = None,
    *,
    memory_dir: Path | str | None = None,
    upgrade: bool = False,
    editable: bool = False,
    repo_root: Path | str | None = None,
    home_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    state_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Idempotently install or upgrade `nrem` config, CLI launcher, prompts, systemd units, and harness plugins."""
    selected = _normalize_targets(targets)
    explicit_repo = repo_root is not None or bool(os.environ.get("NREM_REPO_ROOT", "").strip())
    effective_repo = (
        _expand_path(repo_root)
        if repo_root is not None
        else _default_repo_root(prefer_bundled=not editable)
    )

    # Validate all requested target plugin sources upfront before mutating disk state.
    target_sources = _resolve_target_sources(
        selected,
        effective_repo,
        editable=editable,
        explicit_repo=explicit_repo,
    )

    home, cfg_file, default_state, default_mem, bin_dir, data_dir, user_systemd_dir = _resolve_paths(
        home_dir=home_dir,
        config_path=config_path,
        state_dir=state_dir,
        memory_dir=memory_dir,
    )

    existing_cfg: dict[str, Any] = {}
    cfg_existed = cfg_file.exists()
    if cfg_existed:
        try:
            loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing_cfg = loaded
        except (OSError, json.JSONDecodeError):
            existing_cfg = {}

    if cfg_existed and upgrade:
        # `--upgrade` NEVER overwrites existing `config.json`, `state_dir`, or `memory_dir`.
        config_action = "preserved"
        active_mem = _expand_path(existing_cfg.get("memory_dir") or default_mem)
        active_state = _expand_path(existing_cfg.get("state_dir") or default_state)
    elif not cfg_existed:
        active_mem = default_mem
        active_state = default_state
        initial_data = {
            "memory_dir": str(active_mem),
            "state_dir": str(active_state),
            "dream_runner": "hermes" if selected == ["hermes"] else "antigravity",
        }
        save_config(initial_data, config_path=cfg_file)
        config_action = "created"
    elif memory_dir is not None:
        active_mem = _expand_path(memory_dir)
        active_state = _expand_path(existing_cfg.get("state_dir") or default_state)
        updated_data = dict(existing_cfg)
        updated_data["memory_dir"] = str(active_mem)
        updated_data.setdefault("state_dir", str(active_state))
        save_config(updated_data, config_path=cfg_file)
        config_action = "updated"
    else:
        config_action = "preserved"
        active_mem = _expand_path(existing_cfg.get("memory_dir") or default_mem)
        active_state = _expand_path(existing_cfg.get("state_dir") or default_state)

    # Ensure state & memory subdirs exist without poisoning an unmounted FUSE mountpoint.
    _ensure_dir_mode_0700(active_state)
    if not _is_unmounted_bare_memory_dir(active_mem, active_state):
        _mkdir_shared_aware(active_mem / "topics")
        _mkdir_shared_aware(active_mem / "projects")

    prompts_info = _install_packaged_prompts(effective_repo, data_dir)
    systemd_info = _install_packaged_systemd(effective_repo, data_dir, user_systemd_dir)

    src_dir = effective_repo / "src"
    if not src_dir.is_dir():
        src_dir = Path(__file__).resolve().parents[1]
    launcher_info = _ensure_cli_launcher(bin_dir, src_dir, upgrade=upgrade)

    agy_project_info: dict[str, Any] | None = None
    if "antigravity" in selected:
        agy_project_info = _provision_antigravity_project(
            home,
            active_mem,
            force=bool(upgrade or memory_dir is not None),
        )

    explicit_home = home_dir is not None
    target_results: dict[str, dict[str, Any]] = {}
    for target in selected:
        plugin_src = target_sources[target]
        plugin_dest = _target_plugin_dest(home, target, explicit_home=explicit_home)
        dest_existed = plugin_dest.exists() or plugin_dest.is_symlink()

        if editable:
            if target == "antigravity":
                _copy_antigravity_logo_if_present(
                    effective_repo,
                    plugin_src,
                    allow_bundled_fallback=not explicit_repo,
                )
            _enforce_bin_executable(plugin_src)
            _symlink_plugin_tree(plugin_src, plugin_dest)
            entry: dict[str, Any] = {
                "status": "installed",
                "action": "upgraded" if (upgrade and dest_existed) else "installed",
                "editable": True,
                "source": str(plugin_src),
                "dest": str(plugin_dest),
            }
        else:
            _copy_plugin_tree(plugin_src, plugin_dest)
            vendor_info = _populate_plugin_vendor(effective_repo, plugin_dest)
            if target == "antigravity":
                _copy_antigravity_logo_if_present(
                    effective_repo,
                    plugin_dest,
                    allow_bundled_fallback=not explicit_repo,
                )
            entry = {
                "status": "installed",
                "action": "upgraded" if (upgrade and dest_existed) else "installed",
                "editable": False,
                "source": str(plugin_src),
                "dest": str(plugin_dest),
                "vendor_dir": vendor_info["vendor_dir"],
                "vendor_source": vendor_info["source"],
            }

        if target == "antigravity" and agy_project_info is not None:
            entry["project_config"] = agy_project_info
        if target == "hermes":
            entry["activation_hint"] = _HERMES_ACTIVATION_HINT
        target_results[target] = entry

    result: dict[str, Any] = {
        "status": "ok",
        "upgrade": upgrade,
        "editable": editable,
        "config_path": str(cfg_file),
        "config_action": config_action,
        "memory_dir": str(active_mem),
        "state_dir": str(active_state),
        "prompts": prompts_info,
        "systemd": systemd_info,
        "launcher": launcher_info,
        "targets": target_results,
    }
    if agy_project_info is not None:
        result["antigravity_project"] = agy_project_info
    return result


def uninstall_targets(
    targets: list[str] | None = None,
    *,
    repo_root: Path | str | None = None,
    home_dir: Path | str | None = None,
    config_path: Path | str | None = None,
    state_dir: Path | str | None = None,
    memory_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Remove installed harness plugin directories while preserving `config.json` and `memory_dir`."""
    _ = repo_root  # accepted for symmetrical call signature
    selected = _normalize_targets(targets)
    home, fallback_cfg, fallback_state, fallback_mem, bin_dir, data_dir, user_systemd_dir = _resolve_paths(
        home_dir=home_dir,
        config_path=config_path,
        state_dir=state_dir,
        memory_dir=memory_dir,
    )

    resolved_cfg_path = fallback_cfg
    resolved_mem_dir = fallback_mem
    resolved_state_dir = fallback_state
    try:
        if home_dir is not None:
            if fallback_cfg.is_file():
                raw_obj = json.loads(fallback_cfg.read_text(encoding="utf-8"))
                if isinstance(raw_obj, dict):
                    loaded = load_config(
                        config_path=fallback_cfg,
                        memory_dir=memory_dir or raw_obj.get("memory_dir") or fallback_mem,
                        state_dir=state_dir or raw_obj.get("state_dir") or fallback_state,
                    )
                    resolved_cfg_path = loaded.config_path
                    resolved_mem_dir = loaded.memory_dir
                    resolved_state_dir = loaded.state_dir
        else:
            loaded = load_config(
                config_path=config_path,
                memory_dir=memory_dir,
                state_dir=state_dir,
            )
            resolved_cfg_path = loaded.config_path
            resolved_mem_dir = loaded.memory_dir
            resolved_state_dir = loaded.state_dir
    except (ValueError, OSError, json.JSONDecodeError):
        pass

    explicit_home = home_dir is not None
    removed_targets: dict[str, dict[str, str]] = {}
    for target in selected:
        dest = _target_plugin_dest(home, target, explicit_home=explicit_home)
        if dest.exists() or dest.is_symlink():
            if dest.is_symlink() or dest.is_file():
                dest.unlink()
            else:
                shutil.rmtree(dest)
            removed_targets[target] = {"status": "removed", "dest": str(dest)}
        else:
            removed_targets[target] = {"status": "not-installed", "dest": str(dest)}
        if target == "antigravity":
            project_file = home / ".gemini" / "config" / "projects" / "nrem-memory.json"
            if project_file.exists() or project_file.is_symlink():
                try:
                    project_file.unlink()
                    removed_targets[target]["project_config"] = "removed"
                except OSError:
                    pass

    # Remove the stdlib launcher and staged systemd units only if no harness plugins remain.
    launcher = bin_dir / "nrem"
    launcher_action = "untouched"
    remaining = any(
        _target_plugin_dest(home, t, explicit_home=explicit_home).exists()
        or _target_plugin_dest(home, t, explicit_home=explicit_home).is_symlink()
        for t in SUPPORTED_TARGETS
    )
    removed_systemd: list[str] = []
    if not remaining:
        if launcher.is_file():
            try:
                text = launcher.read_text(encoding="utf-8", errors="replace")
                if _LAUNCHER_MARKER in text:
                    launcher.unlink()
                    launcher_action = "removed"
            except OSError:
                pass

        for systemd_dir in (user_systemd_dir, data_dir / "systemd"):
            for unit_name in _SYSTEMD_FILENAMES:
                unit_path = systemd_dir / unit_name
                if unit_path.exists() or unit_path.is_symlink():
                    try:
                        unit_path.unlink()
                        removed_systemd.append(str(unit_path))
                    except OSError:
                        pass

    return {
        "status": "ok",
        "targets": removed_targets,
        "launcher": {"path": str(launcher), "action": launcher_action},
        "systemd": {
            "user_unit_dir": str(user_systemd_dir),
            "removed": removed_systemd,
        },
        "preserved": {
            "config_path": str(resolved_cfg_path),
            "memory_dir": str(resolved_mem_dir),
            "state_dir": str(resolved_state_dir),
        },
    }


def bundle_standalone(repo_root: Path | str | None = None) -> dict[str, Any]:
    """Vendor `src/nrem` and `prompts/` into every `plugins/<harness>/vendor/` (plus `assets/logo.svg` for Agy)."""
    effective_repo = (
        _expand_path(repo_root) if repo_root else _default_repo_root(prefer_bundled=False)
    )
    src_pkg = effective_repo / "src" / "nrem"
    prompts_src = effective_repo / "prompts"
    if not prompts_src.is_dir():
        prompts_src = src_pkg / "prompts"
    plugins_root = effective_repo / "plugins"

    if not src_pkg.is_dir():
        raise FileNotFoundError(f"Package source directory not found: {src_pkg}")

    if not plugins_root.is_dir():
        return {
            "status": "no-plugin-dirs",
            "repo_root": str(effective_repo),
            "bundled": [],
        }

    ignore_fn = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo", ".DS_Store", "_bundled")
    bundled: list[dict[str, Any]] = []

    for plugin_dir in sorted(plugins_root.iterdir()):
        if not plugin_dir.is_dir() or plugin_dir.name.startswith("."):
            continue
        vendor_dir = plugin_dir / "vendor"
        if vendor_dir.exists():
            shutil.rmtree(vendor_dir)
        vendor_dir.mkdir(parents=True, exist_ok=True)

        dest_pkg = vendor_dir / "nrem"
        shutil.copytree(src_pkg, dest_pkg, symlinks=False, ignore=ignore_fn)
        init_file = dest_pkg / "__init__.py"
        if not init_file.exists():
            init_file.write_text('__version__ = "0.1.0"\n', encoding="utf-8")

        if prompts_src.is_dir():
            shutil.copytree(prompts_src, vendor_dir / "prompts", symlinks=False, ignore=ignore_fn)
            (dest_pkg / "prompts").mkdir(parents=True, exist_ok=True)
            for md_file in sorted(prompts_src.glob("*.md")):
                if md_file.is_file():
                    pkg_md = dest_pkg / "prompts" / md_file.name
                    if not pkg_md.is_file():
                        pkg_md.write_bytes(md_file.read_bytes())

        _enforce_bin_executable(plugin_dir)

        logo_copied = False
        if plugin_dir.name == "antigravity":
            logo_copied = _copy_antigravity_logo_if_present(
                effective_repo,
                plugin_dir,
                allow_bundled_fallback=False,
            )

        entry: dict[str, Any] = {
            "harness": plugin_dir.name,
            "vendor_dir": str(vendor_dir),
        }
        if plugin_dir.name == "antigravity":
            entry["logo_copied"] = logo_copied
        bundled.append(entry)

    return {
        "status": "ok" if bundled else "no-plugin-dirs",
        "repo_root": str(effective_repo),
        "bundled": bundled,
    }
