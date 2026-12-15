"""Unit tests for the Hermes MemoryProvider adapter (`plugins/hermes`)."""

from __future__ import annotations

import ast
import errno
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
HERMES_PLUGIN_DIR = REPO_ROOT / "plugins" / "hermes"
HERMES_INIT_PATH = HERMES_PLUGIN_DIR / "__init__.py"
HERMES_CONFIG_SCHEMA_PATH = HERMES_PLUGIN_DIR / "config_schema.py"
HERMES_MANIFEST_PATH = HERMES_PLUGIN_DIR / "plugin.yaml"

_HERMES_CORE_PACKAGES = frozenset(
    {
        "agent",
        "cli",
        "cron",
        "gateway",
        "hermes_bootstrap",
        "hermes_cli",
        "hermes_constants",
        "hermes_platform",
        "hermes_state",
        "pm",
        "providers",
        "run_agent",
        "tools",
        "toolsets",
        "utils",
    }
)


def _load_hermes_plugin_module(module_name: str = "_test_nrem_hermes_plugin") -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(HERMES_INIT_PATH),
        submodule_search_locations=[str(HERMES_PLUGIN_DIR)],
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _parse_simple_yaml_mapping(raw_text: str) -> dict[str, object]:
    """Minimal stdlib parser for flat `key: value` + simple block-list YAML manifests."""
    result: dict[str, object] = {}
    current_list_key: str | None = None
    for line_no, raw_line in enumerate(raw_text.splitlines(), start=1):
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if raw_line[0].isspace():
            if current_list_key is not None and stripped.startswith("- "):
                item = stripped[2:].strip()
                if len(item) >= 2 and (
                    (item.startswith('"') and item.endswith('"'))
                    or (item.startswith("'") and item.endswith("'"))
                ):
                    item = item[1:-1]
                items = result[current_list_key]
                assert isinstance(items, list)
                items.append(item)
                continue
            raise ValueError(f"Unexpected indentation on line {line_no}: {raw_line!r}")
        if ":" not in stripped:
            raise ValueError(f"Expected 'key: value' on line {line_no}: {raw_line!r}")
        key, val = stripped.split(":", 1)
        clean_key = key.strip()
        clean_val = val.strip()
        if not clean_val:
            result[clean_key] = []
            current_list_key = clean_key
            continue
        current_list_key = None
        if len(clean_val) >= 2 and (
            (clean_val.startswith('"') and clean_val.endswith('"'))
            or (clean_val.startswith("'") and clean_val.endswith("'"))
        ):
            clean_val = clean_val[1:-1]
        result[clean_key] = clean_val
    return result


def _sample_note(description: str, heading: str, bullets: list[str]) -> str:
    body_lines = "\n".join(f"- {b}" for b in bullets)
    return (
        f"---\n"
        f"description: {description}\n"
        f"---\n\n"
        f"# {heading}\n\n"
        f"{body_lines}\n"
    )


class HermesManifestAndStaticAuditTests(unittest.TestCase):
    def test_plugin_yaml_structure_and_declared_tools(self) -> None:
        self.assertTrue(HERMES_MANIFEST_PATH.is_file())
        raw = HERMES_MANIFEST_PATH.read_text(encoding="utf-8")
        manifest = _parse_simple_yaml_mapping(raw)

        self.assertEqual(manifest.get("name"), "nrem")
        self.assertEqual(manifest.get("version"), "0.1.0")
        self.assertEqual(
            manifest.get("description"),
            "Autonomous Markdown + SQLite FTS5/TF-IDF memory provider for AI agents.",
        )
        self.assertEqual(manifest.get("author"), "Twanislas")
        self.assertEqual(manifest.get("license"), "Apache-2.0")
        self.assertEqual(manifest.get("requires_hermes"), ">=0.23.0")

        expected_tools = [
            "memory_search",
            "memory_similar",
            "memory_read",
            "memory_write",
            "memory_patch",
            "memory_delete",
        ]
        self.assertEqual(manifest.get("provides_tools"), expected_tools)

        # Must match uninitialized `NremMemoryProvider.get_tool_schemas()` 1:1 so
        # `hermes plugins validate` passes `declared tools` with zero warnings.
        plugin_mod = _load_hermes_plugin_module("_test_nrem_manifest_tools_parity")
        schema_tool_names = [
            item["name"] for item in plugin_mod.NremMemoryProvider().get_tool_schemas()
        ]
        self.assertEqual(manifest.get("provides_tools"), schema_tool_names)

        for forbidden_key in ("provides_hooks", "hooks"):
            self.assertNotIn(
                forbidden_key,
                manifest,
                f"plugin.yaml must omit {forbidden_key!r} so Hermes validators do not fail",
            )
            self.assertNotRegex(raw, rf"(?m)^\s*{re.escape(forbidden_key)}\s*:")

    def test_discovery_markers_within_first_8kb_and_ast_contract(self) -> None:
        self.assertTrue(HERMES_INIT_PATH.is_file())
        raw_bytes = HERMES_INIT_PATH.read_bytes()
        first_8kb = raw_bytes[:8192].decode("utf-8", errors="replace")

        self.assertIn("MemoryProvider", first_8kb)
        self.assertIn("register_memory_provider", first_8kb)

        tree = ast.parse(HERMES_INIT_PATH.read_text(encoding="utf-8"))
        has_provider_subclass = False
        has_register_call = False
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    base_name = getattr(base, "attr", None) or getattr(base, "id", None)
                    if base_name == "MemoryProvider":
                        has_provider_subclass = True
            if isinstance(node, ast.Call):
                fn_name = getattr(node.func, "attr", None) or getattr(node.func, "id", None)
                if fn_name == "register_memory_provider":
                    has_register_call = True

        self.assertTrue(has_provider_subclass)
        self.assertTrue(has_register_call)

    def test_zero_private_hermes_imports_and_zero_symlinks(self) -> None:
        allowed_public_names = {
            "INDICATOR_GLYPH",
            "MemoryProvider",
            "RecallStatus",
            "is_trivial_prompt",
        }

        for entry in HERMES_PLUGIN_DIR.rglob("*"):
            self.assertFalse(entry.is_symlink(), f"Unexpected symlink in plugin dir: {entry}")

        py_files = sorted(HERMES_PLUGIN_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 1)

        for py_file in py_files:
            if "vendor" in py_file.relative_to(HERMES_PLUGIN_DIR).parts:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            _HERMES_CORE_PACKAGES,
                            f"Forbidden direct Hermes import {alias.name!r} in {py_file}",
                        )
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    if top in _HERMES_CORE_PACKAGES:
                        self.assertIn(
                            node.module,
                            {"agent.memory_provider", "hermes_constants"},
                            f"Private Hermes import from {node.module!r} in {py_file}",
                        )
                        if node.module == "agent.memory_provider":
                            for alias in node.names:
                                self.assertIn(
                                    alias.name,
                                    allowed_public_names,
                                    f"Disallowed symbol {alias.name!r} imported from agent.memory_provider",
                                )
                        elif node.module == "hermes_constants":
                            for alias in node.names:
                                self.assertIn(
                                    alias.name,
                                    {"get_hermes_home"},
                                    f"Disallowed symbol {alias.name!r} imported from hermes_constants",
                                )
                elif (
                    isinstance(node, ast.Attribute)
                    and node.attr.startswith("_")
                    and not node.attr.startswith("__")
                ):
                    # Ensure plugin never calls private `_foo` methods on `ctx` or external core objects.
                    if isinstance(node.value, ast.Name):
                        self.assertIn(
                            node.value.id,
                            {"self", "cls", "core", "store", "index", "config", "secrets"},
                            f"Suspicious private attribute access {node.value.id}.{node.attr} in {py_file}",
                        )

    def test_plugin_guard_patterns_clean(self) -> None:
        source_text = HERMES_INIT_PATH.read_text(encoding="utf-8")
        # Hermes plugin_guard `inline_shell_exec` (!`cmd`) check
        self.assertIsNone(
            re.search(r"!\x60[^\x60\s][^\x60\n]*\x60", source_text),
            "plugins/hermes/__init__.py must not match Hermes plugin_guard inline_shell_exec pattern",
        )
        self.assertNotIn("!\x60", source_text)

        # Ensure zero subprocess/shell/dynamic-exec calls in AST
        tree = ast.parse(source_text)
        forbidden_imports = {"subprocess", "pty", "ctypes", "pickle", "marshal"}
        forbidden_builtin_calls = {"eval", "exec", "compile", "__import__"}
        forbidden_attr_calls = {"system", "popen"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotIn(alias.name.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertNotIn(node.module.split(".")[0], forbidden_imports)
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, forbidden_builtin_calls)
                elif isinstance(node.func, ast.Attribute):
                    self.assertNotIn(node.func.attr, forbidden_attr_calls)

    def test_config_schema_standalone_import_ast_isolation_and_contract(self) -> None:
        from dataclasses import dataclass, field as dataclass_field

        self.assertTrue(HERMES_CONFIG_SCHEMA_PATH.is_file())
        self.assertFalse(HERMES_CONFIG_SCHEMA_PATH.is_symlink())
        source_text = HERMES_CONFIG_SCHEMA_PATH.read_text(encoding="utf-8")
        self.assertNotIn("!\x60", source_text)

        # Strict AST audit: ONLY `from plugins.memory.config_schema import ...` is allowed.
        tree = ast.parse(source_text)
        imported_symbols: set[str] = set()
        for node in ast.walk(tree):
            self.assertFalse(
                isinstance(node, ast.Import),
                f"Forbidden direct import in config_schema.py: {ast.dump(node)}",
            )
            if isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0, "Relative imports are forbidden in config_schema.py")
                self.assertEqual(
                    node.module,
                    "plugins.memory.config_schema",
                    f"config_schema.py may import ONLY plugins.memory.config_schema, got {node.module!r}",
                )
                for alias in node.names:
                    imported_symbols.add(alias.name)
        self.assertTrue(
            {"KIND_TEXT", "STORAGE_PROVIDER", "ProviderConfigSchema", "ProviderField"}.issubset(
                imported_symbols
            )
        )

        # Standalone load by path (exactly like Hermes `get_provider_config_schema`) with
        # mocked `plugins.memory.config_schema` AND `nrem` blocked in `sys.modules`.
        @dataclass(frozen=True)
        class FakeProviderField:
            key: str
            label: str
            kind: str = "text"
            default: str = ""
            description: str = ""
            placeholder: str = ""
            options: tuple[object, ...] = ()
            env_key: str | None = None
            aliases: tuple[str, ...] = ()
            env_fallbacks: tuple[str, ...] = ()
            inline: bool = False
            group: str = ""
            info: str = ""
            scope: str = "host"

        @dataclass(frozen=True)
        class FakeProviderConfigSchema:
            name: str
            label: str
            storage: str = "flat_json"
            docs_url: str = ""
            fields: tuple[FakeProviderField, ...] = dataclass_field(default_factory=tuple)

            def inline_fields(self) -> tuple[FakeProviderField, ...]:
                return tuple(f for f in self.fields if f.inline)

        fake_plugins = types.ModuleType("plugins")
        fake_plugins_memory = types.ModuleType("plugins.memory")
        fake_cs_mod = types.ModuleType("plugins.memory.config_schema")
        fake_cs_mod.KIND_TEXT = "text"  # type: ignore[attr-defined]
        fake_cs_mod.STORAGE_PROVIDER = "provider"  # type: ignore[attr-defined]
        fake_cs_mod.ProviderField = FakeProviderField  # type: ignore[attr-defined]
        fake_cs_mod.ProviderConfigSchema = FakeProviderConfigSchema  # type: ignore[attr-defined]
        fake_plugins.memory = fake_plugins_memory  # type: ignore[attr-defined]
        fake_plugins_memory.config_schema = fake_cs_mod  # type: ignore[attr-defined]

        patched_modules: dict[str, types.ModuleType | None] = {
            "plugins": fake_plugins,
            "plugins.memory": fake_plugins_memory,
            "plugins.memory.config_schema": fake_cs_mod,
            "nrem": None,
            "nrem.config": None,
            "nrem.index": None,
            "nrem.store": None,
            "nrem.secrets": None,
        }
        with mock.patch.dict(sys.modules, patched_modules):
            spec = importlib.util.spec_from_file_location(
                "_hermes_memory_config_schema.nrem",
                str(HERMES_CONFIG_SCHEMA_PATH),
            )
            assert spec is not None and spec.loader is not None
            schema_mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(schema_mod)
            schema = getattr(schema_mod, "CONFIG_SCHEMA", None)

        self.assertIsInstance(schema, FakeProviderConfigSchema)
        assert isinstance(schema, FakeProviderConfigSchema)
        self.assertEqual(schema.name, "nrem")
        self.assertEqual(schema.label, "nrem")
        self.assertEqual(schema.storage, "provider")
        self.assertEqual(schema.docs_url, "https://github.com/Twanislas/nrem")
        self.assertEqual([f.key for f in schema.fields], ["memory_dir", "state_dir", "config_path"])
        self.assertEqual([f.key for f in schema.inline_fields()], ["memory_dir", "state_dir"])

        # Match keys with NremMemoryProvider.get_config_schema() and leave static `placeholder`
        # empty so Hermes's `_declared_provider_payload` applies dynamic `read_config_fields()`
        # placeholders (`if not field.placeholder and placeholders.get(field.key): ...`).
        plugin_mod = _load_hermes_plugin_module("_test_nrem_schema_parity")
        provider_keys = [item["key"] for item in plugin_mod.NremMemoryProvider().get_config_schema()]
        self.assertEqual([f.key for f in schema.fields], provider_keys)
        for field in schema.fields:
            self.assertEqual(field.kind, "text")
            self.assertTrue(field.label.strip())
            self.assertTrue(field.description.strip())
            self.assertEqual(field.placeholder, "")

    def test_installer_and_packaging_bundle_config_schema(self) -> None:
        from nrem.installer import install_targets

        manifest_text = (REPO_ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        self.assertIn("recursive-include plugins/hermes *", manifest_text)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            copy_home = root / "copy_home"
            edit_home = root / "edit_home"
            copy_home.mkdir()
            edit_home.mkdir()

            res_copy = install_targets(
                ["hermes"],
                home_dir=copy_home,
                repo_root=REPO_ROOT,
                editable=False,
            )
            self.assertEqual(res_copy["status"], "ok")
            copied_schema = copy_home / ".hermes" / "plugins" / "nrem" / "config_schema.py"
            self.assertTrue(copied_schema.is_file())
            self.assertFalse(copied_schema.is_symlink())
            self.assertEqual(
                copied_schema.read_text(encoding="utf-8"),
                HERMES_CONFIG_SCHEMA_PATH.read_text(encoding="utf-8"),
            )

            res_edit = install_targets(
                ["hermes"],
                home_dir=edit_home,
                repo_root=REPO_ROOT,
                editable=True,
            )
            self.assertEqual(res_edit["status"], "ok")
            linked_schema = edit_home / ".hermes" / "plugins" / "nrem" / "config_schema.py"
            self.assertTrue(linked_schema.is_file())
            self.assertEqual(linked_schema.resolve(), HERMES_CONFIG_SCHEMA_PATH.resolve())


class VendorBootstrapAndFallbackTests(unittest.TestCase):
    def test_fallback_definitions_when_hermes_not_installed(self) -> None:
        mod = _load_hermes_plugin_module("_test_nrem_hermes_fallback")
        self.assertEqual(mod.INDICATOR_GLYPH, "🧠")
        self.assertNotIn("unavailable_reason", mod.NremMemoryProvider.__dict__)

        status = mod.RecallStatus(provider_label="nrem", count=2)
        self.assertEqual(status.provider_label, "nrem")
        self.assertEqual(status.count, 2)
        self.assertEqual(status.glyph, "🧠")

        for trivial in ("", "   ", "/new", "/help", "yes", "Thanks!", "ok.", "lgtm!!", "hi :)"):
            self.assertTrue(mod.is_trivial_prompt(trivial), f"Expected trivial: {trivial!r}")
        for substantive in ("k8s", "yolo", "note", "PgBouncer pooling", "yes please explain why"):
            self.assertFalse(mod.is_trivial_prompt(substantive), f"Expected non-trivial: {substantive!r}")

        # Verify fallback MemoryProvider ABC stubs for on_turn_start / read_config_fields / write_config_fields
        class MinimalStubProvider(mod.MemoryProvider):
            @property
            def name(self) -> str:
                return "stub"

            def is_available(self) -> bool:
                return True

            def initialize(self, session_id: str, **kwargs: object) -> None:
                return None

            def get_tool_schemas(self) -> list[dict[str, object]]:
                return []

        stub = MinimalStubProvider()
        self.assertIsNone(stub.on_turn_start(1, "hello", previous_message="prior"))
        self.assertEqual(stub.read_config_fields("/tmp/stub-hermes"), {"values": {}, "placeholders": {}})
        with self.assertRaises(NotImplementedError):
            stub.write_config_fields({"memory_dir": "/tmp/m"}, "/tmp/stub-hermes")

    def test_imports_cleanly_against_simulated_hermes_memory_provider_module(self) -> None:
        fake_agent = types.ModuleType("agent")
        fake_mp = types.ModuleType("agent.memory_provider")

        class FakeMemoryProvider:
            pass

        class FakeRecallStatus:
            def __init__(self, provider_label: str, count: int, glyph: str = "🧠") -> None:
                self.provider_label = provider_label
                self.count = count
                self.glyph = glyph

        fake_mp.INDICATOR_GLYPH = "🧠"  # type: ignore[attr-defined]
        fake_mp.MemoryProvider = FakeMemoryProvider  # type: ignore[attr-defined]
        fake_mp.RecallStatus = FakeRecallStatus  # type: ignore[attr-defined]
        fake_mp.is_trivial_prompt = lambda text: not bool((text or "").strip())  # type: ignore[attr-defined]
        fake_agent.memory_provider = fake_mp  # type: ignore[attr-defined]

        with mock.patch.dict(
            sys.modules,
            {"agent": fake_agent, "agent.memory_provider": fake_mp},
        ):
            mod = _load_hermes_plugin_module("_test_nrem_hermes_with_host_abc")
            self.assertTrue(issubclass(mod.NremMemoryProvider, FakeMemoryProvider))
            self.assertIs(mod.RecallStatus, FakeRecallStatus)

    def test_repo_src_first_in_tree_and_vendor_first_when_installed_or_forced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plugin_copy = root / "workspace" / "plugins" / "hermes"
            plugin_copy.mkdir(parents=True)
            shutil.copy2(HERMES_INIT_PATH, plugin_copy / "__init__.py")

            vendor_pkg = plugin_copy / "vendor" / "nrem"
            repo_src_pkg = root / "workspace" / "src" / "nrem"
            env_pkg = root / "ambient_site" / "nrem"

            for pkg_dir, tag in (
                (vendor_pkg, "from-vendor"),
                (repo_src_pkg, "from-repo-src"),
                (env_pkg, "from-sys-path"),
            ):
                pkg_dir.mkdir(parents=True)
                (pkg_dir / "__init__.py").write_text(
                    f'ORIGIN = "{tag}"\n',
                    encoding="utf-8",
                )
                for sub in ("config", "index", "secrets", "store"):
                    (pkg_dir / f"{sub}.py").write_text(f'ORIGIN = "{tag}"\n', encoding="utf-8")

            probe_code = (
                "import importlib.util, sys\n"
                "spec = importlib.util.spec_from_file_location('p', sys.argv[1])\n"
                "mod = importlib.util.module_from_spec(spec)\n"
                "sys.modules['p'] = mod\n"
                "spec.loader.exec_module(mod)\n"
                "mod._bootstrap_nrem_path()\n"
                "import nrem\n"
                "core = mod._load_nrem_core()\n"
                "print(nrem.ORIGIN + '|' + core.config.ORIGIN)\n"
            )
            base_env = {
                k: v
                for k, v in os.environ.items()
                if k not in ("PYTHONPATH", "NREM_FORCE_VENDOR")
            }
            base_env["PYTHONPATH"] = str(root / "ambient_site")

            # 1. With pyproject.toml present (repo checkout), ../../src wins over vendor/
            pyproject_file = root / "workspace" / "pyproject.toml"
            pyproject_file.write_text('[project]\nname = "nrem"\n', encoding="utf-8")
            res_in_repo = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=base_env,
                check=True,
            )
            self.assertEqual(res_in_repo.stdout.strip(), "from-repo-src|from-repo-src")

            # 2. NREM_FORCE_VENDOR=1 forces vendor/ even inside the repo checkout
            forced_env = {**base_env, "NREM_FORCE_VENDOR": "1"}
            res_forced = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=forced_env,
                check=True,
            )
            self.assertEqual(res_forced.stdout.strip(), "from-vendor|from-vendor")

            # 3. Installed standalone plugin (no pyproject.toml): vendor/ wins over ../../src & PYTHONPATH
            pyproject_file.unlink()
            res_vendor = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=base_env,
                check=True,
            )
            self.assertEqual(res_vendor.stdout.strip(), "from-vendor|from-vendor")

            # 4. Without vendor/, ../../src wins over PYTHONPATH
            shutil.rmtree(plugin_copy / "vendor")
            res_src = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=base_env,
                check=True,
            )
            self.assertEqual(res_src.stdout.strip(), "from-repo-src|from-repo-src")

            # 5. Without vendor/ or ../../src, sys.path / PYTHONPATH resolves cleanly
            shutil.rmtree(root / "workspace" / "src")
            res_env = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=base_env,
                check=True,
            )
            self.assertEqual(res_env.stdout.strip(), "from-sys-path|from-sys-path")

            # 6. Symlinked vendor/ directory is ignored for safety
            outside_vendor = root / "outside_vendor"
            (outside_vendor / "nrem").mkdir(parents=True)
            (outside_vendor / "nrem" / "__init__.py").write_text(
                'ORIGIN = "from-symlink"\n',
                encoding="utf-8",
            )
            (plugin_copy / "vendor").symlink_to(outside_vendor)
            res_sym = subprocess.run(
                [sys.executable, "-c", probe_code, str(plugin_copy / "__init__.py")],
                capture_output=True,
                text=True,
                env=base_env,
                check=True,
            )
            self.assertEqual(res_sym.stdout.strip(), "from-sys-path|from-sys-path")

    def test_bundled_profile_does_not_poison_unbundled_profile_in_same_process(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            prof_a_plugin = root / "profile_a" / "plugins" / "nrem"
            prof_b_plugin = root / "profile_b" / "plugins" / "nrem"
            prof_a_plugin.mkdir(parents=True)
            prof_b_plugin.mkdir(parents=True)

            shutil.copy2(HERMES_INIT_PATH, prof_a_plugin / "__init__.py")
            shutil.copy2(HERMES_INIT_PATH, prof_b_plugin / "__init__.py")
            shutil.copytree(REPO_ROOT / "src" / "nrem", prof_a_plugin / "vendor" / "nrem")

            probe = (
                "import importlib.util, os, sys\n"
                "# Strip repo src from sys.path so ambient environment has no nrem\n"
                "sys.path[:] = [p for p in sys.path if 'nrem' not in p]\n"
                "def load_mod(name, path):\n"
                "    s = importlib.util.spec_from_file_location(name, path)\n"
                "    m = importlib.util.module_from_spec(s)\n"
                "    sys.modules[name] = m\n"
                "    s.loader.exec_module(m)\n"
                "    return m\n"
                "ma = load_mod('plug_a', sys.argv[1])\n"
                "pa = ma.NremMemoryProvider()\n"
                "avail_a = pa.is_available()\n"
                "mb = load_mod('plug_b', sys.argv[2])\n"
                "pb = mb.NremMemoryProvider()\n"
                "avail_b = pb.is_available()\n"
                "print(f'{avail_a}|{avail_b}')\n"
            )
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH" and not k.startswith("NREM_")}
            env["HOME"] = str(root)
            res = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    probe,
                    str(prof_a_plugin / "__init__.py"),
                    str(prof_b_plugin / "__init__.py"),
                ],
                capture_output=True,
                text=True,
                env=env,
                check=True,
            )
            self.assertEqual(res.stdout.strip(), "True|False")


class HermesProviderLifecycleAndToolsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve()
        self.home_a = self.root / "home_a"
        self.home_b = self.root / "home_b"
        self.home_a.mkdir(parents=True)
        self.home_b.mkdir(parents=True)
        self.mod = _load_hermes_plugin_module()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _env_for_home(self, home: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("NREM_") and not k.startswith("XDG_") and k != "HERMES_HOME"
        }
        env["HOME"] = str(home)
        if extra:
            env.update(extra)
        return env

    def _init_provider(
        self,
        *,
        session_id: str = "sess-alpha-01",
        agent_context: str = "primary",
        home: Path | None = None,
    ):
        target_home = home or self.home_a
        cfg_path = target_home / ".config" / "nrem" / "config.json"
        state_dir = target_home / ".local" / "state" / "nrem"
        memory_dir = target_home / ".local" / "share" / "nrem" / "memory"
        provider = self.mod.NremMemoryProvider()
        provider.initialize(
            session_id=session_id,
            hermes_home=str(target_home / ".hermes"),
            agent_context=agent_context,
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )
        return provider, cfg_path, state_dir, memory_dir

    def test_register_multiplexing_creates_fresh_independent_instances(self) -> None:
        registered: list[object] = []

        class StubContext:
            def register_memory_provider(self, provider: object) -> None:
                registered.append(provider)

        ctx = StubContext()
        self.mod.register(ctx)
        self.mod.register(ctx)

        self.assertEqual(len(registered), 2)
        p1, p2 = registered[0], registered[1]
        self.assertIsNot(p1, p2)
        self.assertEqual(getattr(p1, "name"), "nrem")
        self.assertEqual(getattr(p2, "name"), "nrem")

        p1.initialize(  # type: ignore[attr-defined]
            session_id="sess-one",
            hermes_home=str(self.home_a / ".hermes"),
            agent_context="primary",
            config_path=self.home_a / "cfg.json",
            state_dir=self.home_a / "state",
            memory_dir=self.home_a / "memory",
        )
        p2.initialize(  # type: ignore[attr-defined]
            session_id="sess-two",
            hermes_home=str(self.home_b / ".hermes"),
            agent_context="subagent",
            config_path=self.home_b / "cfg.json",
            state_dir=self.home_b / "state",
            memory_dir=self.home_b / "memory",
        )

        self.assertNotEqual(p1.system_prompt_block(), p2.system_prompt_block())  # type: ignore[attr-defined]
        write_res = json.loads(
            p1.handle_tool_call(  # type: ignore[attr-defined]
                "memory_write",
                {
                    "target": "topics/isolated-one.md",
                    "content": _sample_note(
                        "Profile A isolated note on connection draining.",
                        "Connection Draining",
                        ["Drain HTTP listeners over 15 seconds before SIGTERM."],
                    ),
                },
            )
        )
        self.assertTrue(write_res["ok"])
        self.assertEqual(write_res["session_id"], "sess-one")

        # Profile B corpus remains completely isolated from Profile A
        read_b = json.loads(
            p2.handle_tool_call("memory_read", {"target": "topics/isolated-one.md"})  # type: ignore[attr-defined]
        )
        self.assertFalse(read_b["ok"])
        self.assertEqual(read_b["error_type"], "MemoryNotFoundError")

    def test_hermes_home_multiplexing_yaml_overrides_and_config_hooks(self) -> None:
        shared_mem = self.home_a / "shared_corpus"
        default_hermes_home = self.home_a / ".hermes"
        ops_hermes_home = self.home_a / ".hermes" / "profiles" / "ops"
        custom_hermes_home = self.home_a / ".hermes" / "profiles" / "custom"
        json_profile_home = self.home_a / ".hermes" / "profiles" / "jsonprof"
        for d in (default_hermes_home, ops_hermes_home, custom_hermes_home, json_profile_home):
            d.mkdir(parents=True, exist_ok=True)

        # Write shared ~/.config/nrem/config.json with both memory_dir and state_dir
        global_cfg_dir = self.home_a / ".config" / "nrem"
        global_cfg_dir.mkdir(parents=True)
        default_state = self.home_a / ".local" / "state" / "nrem"
        (global_cfg_dir / "config.json").write_text(
            json.dumps({"memory_dir": str(shared_mem), "state_dir": str(default_state)}),
            encoding="utf-8",
        )

        # Custom profile overrides memory_dir via <hermes_home>/config.yaml (`memory.nrem`)
        custom_yaml_mem = self.home_a / "yaml_custom_mem"
        (custom_hermes_home / "config.yaml").write_text(
            "model: test-model\n"
            "memory:\n"
            "  memory_enabled: true\n"
            "  provider: nrem\n"
            "  nrem:\n"
            f'    memory_dir: "{custom_yaml_mem}" # inline comment\n'
            "other_section:\n"
            "  enabled: false\n",
            encoding="utf-8",
        )

        # JSON profile overrides memory_dir via <hermes_home>/nrem.json
        json_prof_mem = self.home_a / "json_prof_mem"
        (json_profile_home / "nrem.json").write_text(
            json.dumps({"memory_dir": str(json_prof_mem)}),
            encoding="utf-8",
        )

        with mock.patch.dict(os.environ, self._env_for_home(self.home_a), clear=True):
            # 1. Default profile uses global memory_dir and global state_dir
            p_default = self.mod.NremMemoryProvider()
            p_default.initialize(session_id="s-def", hermes_home=str(default_hermes_home))
            status_def = p_default.get_status_config()
            self.assertEqual(Path(status_def["memory_dir"]), shared_mem.resolve())
            self.assertEqual(Path(status_def["state_dir"]), default_state.resolve())

            # 2. Non-default profile without overrides shares memory_dir but isolates state_dir!
            p_ops = self.mod.NremMemoryProvider()
            p_ops.initialize(session_id="s-ops", hermes_home=str(ops_hermes_home))
            status_ops = p_ops.get_status_config()
            self.assertEqual(Path(status_ops["memory_dir"]), shared_mem.resolve())
            self.assertEqual(
                Path(status_ops["state_dir"]),
                (ops_hermes_home / "state" / "nrem").resolve(),
            )
            self.assertNotEqual(status_def["state_dir"], status_ops["state_dir"])

            # 3. config.yaml `memory.nrem.memory_dir` works under both PyYAML and stdlib fallback
            for force_stdlib_yaml in (False, True):
                ctx_mgr = (
                    mock.patch.dict(sys.modules, {"yaml": None})
                    if force_stdlib_yaml
                    else mock.patch.dict(os.environ, {})
                )
                with ctx_mgr:
                    p_custom = self.mod.NremMemoryProvider()
                    p_custom.initialize(
                        session_id="s-cust", hermes_home=str(custom_hermes_home)
                    )
                    status_cust = p_custom.get_status_config()
                    self.assertEqual(
                        Path(status_cust["memory_dir"]), custom_yaml_mem.resolve()
                    )
                    self.assertEqual(
                        Path(status_cust["state_dir"]),
                        (custom_hermes_home / "state" / "nrem").resolve(),
                    )

            # 4. <hermes_home>/nrem.json overrides memory_dir while still isolating state_dir
            p_json = self.mod.NremMemoryProvider()
            p_json.initialize(session_id="s-json", hermes_home=str(json_profile_home))
            status_json = p_json.get_status_config()
            self.assertEqual(Path(status_json["memory_dir"]), json_prof_mem.resolve())
            self.assertEqual(
                Path(status_json["state_dir"]),
                (json_profile_home / "state" / "nrem").resolve(),
            )

            # 5. get_config_schema, save_config, and backup_paths work without initialize()
            uninit = self.mod.NremMemoryProvider()
            schema = uninit.get_config_schema()
            self.assertEqual(
                [field["key"] for field in schema],
                ["memory_dir", "state_dir", "config_path"],
            )
            self.assertTrue(all(not field.get("secret", False) for field in schema))

            backups = uninit.backup_paths()
            self.assertIn(str(shared_mem.resolve()), backups)
            self.assertIn(str((global_cfg_dir / "config.json").resolve()), backups)

            saved_profile_home = self.home_a / ".hermes" / "profiles" / "saved"
            saved_profile_home.mkdir(parents=True)
            saved_mem = self.home_a / "saved_mem"
            uninit.save_config({"memory_dir": str(saved_mem)}, str(saved_profile_home))
            self.assertTrue((saved_profile_home / "nrem.json").is_file())

            p_saved = self.mod.NremMemoryProvider()
            p_saved.initialize(session_id="s-saved", hermes_home=str(saved_profile_home))
            self.assertEqual(
                Path(p_saved.get_status_config()["memory_dir"]), saved_mem.resolve()
            )

    def test_is_available_dream_guard_and_disk_immutability(self) -> None:
        with mock.patch.dict(os.environ, self._env_for_home(self.home_a), clear=True):
            provider = self.mod.NremMemoryProvider()
            self.assertTrue(provider.is_available())
            self.assertFalse((self.home_a / ".local").exists())
            self.assertFalse((self.home_a / ".config").exists())

        # NREM_DREAM_ACTIVE=1 disables provider availability for clean consolidation runs
        with mock.patch.dict(
            os.environ,
            self._env_for_home(self.home_a, {"NREM_DREAM_ACTIVE": "1"}),
            clear=True,
        ):
            provider = self.mod.NremMemoryProvider()
            self.assertFalse(provider.is_available())

        bad_cfg = self.root / "broken_config.json"
        bad_cfg.write_text("{not-valid-json", encoding="utf-8")
        with mock.patch.dict(
            os.environ,
            self._env_for_home(self.home_a, {"NREM_CONFIG": str(bad_cfg)}),
            clear=True,
        ):
            provider = self.mod.NremMemoryProvider()
            self.assertFalse(provider.is_available())

        file_as_mem_dir = self.root / "not_a_dir"
        file_as_mem_dir.write_text("regular file", encoding="utf-8")
        with mock.patch.dict(
            os.environ,
            self._env_for_home(self.home_a, {"NREM_MEMORY_DIR": str(file_as_mem_dir)}),
            clear=True,
        ):
            provider = self.mod.NremMemoryProvider()
            self.assertFalse(provider.is_available())

    def test_non_primary_agent_context_readonly_schemas_and_hard_reject(self) -> None:
        # Uninitialized provider exposes all 6 schemas so MemoryManager.add_provider indexes ownership
        uninit = self.mod.NremMemoryProvider()
        self.assertEqual(
            [s["name"] for s in uninit.get_tool_schemas()],
            [
                "memory_search",
                "memory_similar",
                "memory_read",
                "memory_write",
                "memory_patch",
                "memory_delete",
            ],
        )

        # Primary initialized provider keeps all 6 schemas and allows writes/patches
        primary, _, _, _ = self._init_provider(
            session_id="sess-primary-rw", agent_context="primary"
        )
        self.assertEqual(len(primary.get_tool_schemas()), 6)
        seed_res = json.loads(
            primary.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/shared-ro-target.md",
                    "content": _sample_note(
                        "Shared note readable by subagents but immutable outside primary context.",
                        "Shared Read-Only Note",
                        ["Subagents can read and search this note safely."],
                    ),
                },
            )
        )
        self.assertTrue(seed_res["ok"])
        original_ro_text = (
            self.home_a
            / ".local"
            / "share"
            / "nrem"
            / "memory"
            / "topics"
            / "shared-ro-target.md"
        ).read_text(encoding="utf-8")

        # Non-primary contexts ('subagent', 'cron', 'flush') expose ONLY 3 read-only schemas
        # AND hard-reject memory_write, memory_patch, and memory_delete in handle_tool_call!
        for ctx_name in ("subagent", "cron", "flush"):
            worker, _, _, mem_dir = self._init_provider(
                session_id=f"sess-{ctx_name}",
                agent_context=ctx_name,
                home=self.home_a,
            )
            exposed_names = [s["name"] for s in worker.get_tool_schemas()]
            self.assertEqual(
                exposed_names,
                ["memory_search", "memory_similar", "memory_read"],
                f"Context {ctx_name!r} leaked write/patch/delete tool schemas: {exposed_names}",
            )

            # Read/search/similar still succeed and include session_id
            read_ok = json.loads(
                worker.handle_tool_call("memory_read", {"target": "topics/shared-ro-target"})
            )
            self.assertTrue(read_ok["ok"])
            self.assertEqual(read_ok["session_id"], f"sess-{ctx_name}")

            search_ok = json.loads(
                worker.handle_tool_call("memory_search", {"query": "Subagents can read"})
            )
            self.assertTrue(search_ok["ok"])
            self.assertEqual(search_ok["session_id"], f"sess-{ctx_name}")

            # Direct calls to memory_write, memory_patch, and memory_delete are hard-rejected
            write_denied = json.loads(
                worker.handle_tool_call(
                    "memory_write",
                    {
                        "target": f"topics/sneaky-{ctx_name}.md",
                        "content": _sample_note("Sneaky write.", "Sneaky", ["Blocked."]),
                    },
                )
            )
            self.assertFalse(write_denied["ok"])
            self.assertEqual(write_denied["error_type"], "ReadOnlyContextError")
            self.assertFalse((mem_dir / "topics" / f"sneaky-{ctx_name}.md").exists())

            patch_denied = json.loads(
                worker.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "topics/shared-ro-target",
                        "append": f"- Sneaky patch from {ctx_name}.",
                    },
                )
            )
            self.assertFalse(patch_denied["ok"])
            self.assertEqual(patch_denied["error_type"], "ReadOnlyContextError")
            self.assertEqual(
                (mem_dir / "topics" / "shared-ro-target.md").read_text(encoding="utf-8"),
                original_ro_text,
            )

            del_denied = json.loads(
                worker.handle_tool_call(
                    "memory_delete", {"target": "topics/shared-ro-target.md"}
                )
            )
            self.assertFalse(del_denied["ok"])
            self.assertEqual(del_denied["error_type"], "ReadOnlyContextError")
            self.assertTrue((mem_dir / "topics" / "shared-ro-target.md").is_file())

    def test_system_prompt_block_primary_vs_non_primary_and_prefix_cache_safety(self) -> None:
        primary, _, state_dir, memory_dir = self._init_provider(
            session_id="sess-primary-1", agent_context="primary"
        )
        self.assertTrue(state_dir.is_dir())
        self.assertTrue((memory_dir / "topics").is_dir())
        self.assertTrue((memory_dir / "projects").is_dir())

        p_block = primary.system_prompt_block()
        self.assertEqual(p_block, primary.system_prompt_block())

        for expected in (
            "topics/<slug>.md",
            "projects/<slug>.md",
            "description:",
            "150",
            "memory_search",
            "memory_similar",
            "memory_read",
            "memory_write",
            "memory_patch",
            "memory_delete",
            "terminal",
            "No Direct Shell / Terminal Edits",
            "USER.md",
            "MEMORY.md",
            "#direct",
            "#time:YYYY-MM-DD",
            "#conv:hermes:<id>",
            "#conv:hermes:current",
            "<angle_brackets>",
            "${ENV_VAR}",
            "Zero-Secrets",
            "Silent Execution",
        ):
            self.assertIn(expected, p_block)

        # Session switch must not alter system_prompt_block (prefix-cache invariant)
        primary.on_session_switch("sess-primary-2", reset=True)
        self.assertEqual(p_block, primary.system_prompt_block())

        for non_primary_ctx in ("subagent", "cron", "flush"):
            worker, _, _, _ = self._init_provider(
                session_id=f"sess-{non_primary_ctx}",
                agent_context=non_primary_ctx,
                home=self.home_b,
            )
            w_block = worker.system_prompt_block()
            self.assertIn("read-only", w_block.lower())
            self.assertIn("memory_search", w_block)
            self.assertIn("memory_similar", w_block)
            self.assertIn("memory_read", w_block)
            self.assertNotIn("memory_write", w_block)
            self.assertNotIn("memory_patch", w_block)
            self.assertNotIn("memory_delete", w_block)

    def test_prefetch_outer_tags_session_header_dream_guards_and_db_resilience(self) -> None:
        provider, _, _, _ = self._init_provider(session_id="sess-recall-01")

        # Seed corpus via memory_write
        for rel_path, desc, title, bullets in (
            (
                "topics/pgbouncer-pooling.md",
                "PgBouncer transaction pooling invariants, max_prepared_statements, and port 6432 routing.",
                "PgBouncer Transaction Pooling",
                [
                    "PgBouncer runs in transaction pool_mode on port 6432 with max_prepared_statements = 200.",
                    "Session-level advisory locks and LISTEN/NOTIFY must connect directly to PostgreSQL port 5432.",
                ],
            ),
            (
                "topics/wireguard-mtu.md",
                "WireGuard tunnel MTU 1412 calculation and TCP MSS clamping over PPPoE WAN links.",
                "WireGuard PPPoE MTU Clamping",
                [
                    "PPPoE reduces WAN MTU to 1492, requiring WireGuard interface MTU 1412 for IPv6 safety.",
                    "Enable nftables tcp flags syn tcp option maxseg size set rt mtu on forward chains.",
                ],
            ),
            (
                "projects/ledger-cutover.md",
                "Zero-downtime dual-write cutover plan for the ledger service using logical replication.",
                "Ledger Dual-Write Cutover",
                [
                    "Logical replication slot lag must stay under 1 MB before flipping read traffic.",
                ],
            ),
        ):
            res = json.loads(
                provider.handle_tool_call(
                    "memory_write",
                    {"target": rel_path, "content": _sample_note(desc, title, bullets)},
                )
            )
            self.assertTrue(res["ok"], res)

        # Warm index once, then measure synchronous prefetch latency (< 50 ms budget)
        t0 = time.perf_counter()
        ambient_block = provider.prefetch(
            "Why are prepared statements failing through PgBouncer port 6432 transaction pooling?"
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        self.assertLess(elapsed_ms, 50.0, f"prefetch exceeded 50 ms budget: {elapsed_ms:.2f} ms")
        # Outer <memory>...</memory> wrapper tags MUST be stripped (Hermes wraps in <memory-context>)
        self.assertFalse(ambient_block.startswith("<memory>"))
        self.assertFalse(ambient_block.endswith("</memory>"))
        self.assertNotIn("<memory>", ambient_block)
        self.assertNotIn("</memory>", ambient_block)
        self.assertIn("metadata-only one-line descriptions", ambient_block)
        self.assertIn("call memory_read for full file contents", ambient_block)
        self.assertIn("(session: sess-recall-01)", ambient_block)
        self.assertIn("=== MEMORIES ===", ambient_block)
        self.assertIn("pgbouncer-pooling.md", ambient_block)

        status = provider.recall_status()
        self.assertIsNotNone(status)
        assert status is not None
        self.assertEqual(status.provider_label, "nrem")
        self.assertEqual(status.glyph, "🧠")
        self.assertGreaterEqual(status.count, 1)

        # Prompts invoking DREAM_PROMPT.md, MEMORY_BOOTSTRAP.md, or MEMORY_STUDY.md skip prefetch
        for system_prompt_invocation in (
            "Read and execute /tmp/prompts/DREAM_PROMPT.md now. PgBouncer port 6432.",
            "@prompts/MEMORY_BOOTSTRAP.md WireGuard PPPoE MTU 1412",
            "Execute MEMORY_STUDY.md on ledger replication",
            "run /opt/nrem/prompts/DREAM_PROMPT.md",
        ):
            self.assertEqual(provider.prefetch(system_prompt_invocation), "")
            self.assertIsNone(provider.recall_status())

        # NREM_DREAM_ACTIVE=1 also suppresses prefetch immediately
        with mock.patch.dict(os.environ, {"NREM_DREAM_ACTIVE": "1"}):
            self.assertEqual(
                provider.prefetch("PgBouncer port 6432 transaction pooling"),
                "",
            )
            self.assertIsNone(provider.recall_status())

        # sqlite3.Error and OSError inside prefetch() fail gracefully returning ""
        core = provider._load_core()
        with mock.patch.object(
            core.index, "open_db", side_effect=sqlite3.OperationalError("simulated lock")
        ):
            self.assertEqual(
                provider.prefetch("PgBouncer port 6432 transaction pooling"),
                "",
            )
            self.assertIsNone(provider.recall_status())

        # Trivial prompt immediately clears recall_status and returns ""
        self.assertEqual(provider.prefetch("thanks!"), "")
        self.assertIsNone(provider.recall_status())

        # Re-trigger hit, then test negative silence on unrelated query
        self.assertNotEqual(provider.prefetch("WireGuard PPPoE MTU 1412 MSS clamping"), "")
        self.assertIsNotNone(provider.recall_status())

        unrelated = provider.prefetch("cinnamon sourdough croissant baking fermentation temperature")
        self.assertEqual(unrelated, "")
        self.assertIsNone(provider.recall_status())

        # Re-trigger hit, then verify on_session_switch updates session_id and resets recall counter
        self.assertNotEqual(provider.prefetch("ledger logical replication cutover"), "")
        self.assertIsNotNone(provider.recall_status())

        provider.on_session_switch("sess-recall-02", parent_session_id="sess-recall-01", reset=True)
        self.assertIsNone(provider.recall_status())

        switched_ambient = provider.prefetch("ledger logical replication cutover")
        self.assertIn("(session: sess-recall-02)", switched_ambient)

        provider.shutdown()
        self.assertIsNone(provider.recall_status())

    def test_redacted_masks_rejected_and_safe_placeholders_permitted(self) -> None:
        provider, _, _, memory_dir = self._init_provider(session_id="sess-redact-01")

        scrubbed_vectors = (
            "Bearer token is [redacted] in production.",
            "Header contained [REDACTED] value.",
            "Key block: [REDACTED PRIVATE KEY]",
            "Vault secret «redacted-vault-secret» injected.",
            "Egress failure [redaction-unavailable] sentinel.",
            # CLI flags (head...tail and ***)
            "mysql -h db.example.internal --password=RealPr...d99!",
            "mysql -h db.example.internal --password=***",
            "mycli --api-key 'abcdef...1234'",
            "runbook: cli --token exampl...lder",
            "docker login registry.example.internal -u deploy -p RealPr...d99!",
            # Bare & prefixed env/YAML/JSON assignments (including <VENDOR>_KEY=***)
            "DB_PASSWORD=***",
            "DB_PASSWORD=MySupe...Long",
            "DB_PW=***",
            "DB_PASS=***",
            "OPENAI_API_KEY=***",
            "OPENAI_KEY=***",
            "PPLX_KEY=***",
            "STRIPE_KEY=***",
            "XAI_KEY=***",
            "LINEAR_KEY=***",
            "MASTER_KEY=***",
            "key: ***",
            "https://storage.example.internal/blob?sv=2024&sig=***",
            "spring.datasource.password=MySupe...Long",
            "secretKey: local-...-key",
            '"apiKey": "my-sup...2345"',
            "BASIC_AUTH=admin:***",
            # URL userinfo masks
            "postgresql://appuser:***@db.example.internal:5432/app",
            "redis://:***@cache.example.internal:6379/0",
            "https://ghp_ab...3456@github.com/org/repo.git",
            "//fileshare:***@nas.example.internal/share",
            # Auth & API-key headers
            "Authorization: Bearer [redacted]",
            "Verify the `Authorization: Basic *** header is stripped",
            "Authorization: Token abcdef...1234",
            "X-API-Key: abcdef...1234",
            # Telegram / numeric bot token masks
            "Telegram bot token 123456789:*** configured.",
            "Telegram bot987654321:*** webhook.",
            # Expanded vendor head...tail masks
            "Fine-grained PAT github...fXYZ",
            "Classic PAT ghp_ab...3456",
            "GitLab PAT glpat-...3456",
            "Groq key gsk_ab...3456",
            "Perplexity key pplx-a...3456",
            "xAI key xai-ab...3456",
            "OpenAI key sk-pro...3456",
            "HuggingFace token hf_abc...3456",
            "Tailscale key tskey-...3456",
            "Notion token ntn_ab...3456",
            "Linear key lin_ap...3456",
            "Docker PAT dckr_p...3456",
            "npm token npm_ab...3456",
            "PyPI token pypi-A...3456",
            "Vault token hvs.CA...3456",
            "SendGrid key SG.abc...3456.rest",
            "Slack token xoxb-1...3456",
            "JWT eyJhbG...3456",
        )

        for payload in scrubbed_vectors:
            res = json.loads(
                provider.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/should-not-exist.md",
                        "content": _sample_note(
                            "Attempted write containing scrubbed secret mask.",
                            "Scrubbed Note",
                            [payload],
                        ),
                    },
                )
            )
            self.assertFalse(res["ok"], f"Expected rejection for: {payload!r}")
            self.assertEqual(res["error_type"], "RedactedContentError")
            self.assertIn("<angle_brackets>", res["error"])
            self.assertIn("${ENV_VAR}", res["error"])
            self.assertFalse((memory_dir / "topics" / "should-not-exist.md").exists())

        # Safe <angle_brackets> and ${ENV_VAR} documentation placeholders MUST succeed cleanly
        safe_doc_note = _sample_note(
            "Safe placeholder formatting rules for authentication headers, DSNs, and CLI flags.",
            "Safe Placeholder Examples",
            [
                'Configure `secretKey: "<placeholder>"` or `PPLX_KEY=${PPLX_KEY}` in the chart values.',
                'Send `Authorization: "Basic <base64>"` or `Authorization: "Bearer <token>"`.',
                "Connect with `mysql -h db.example.internal --password=${DB_PASSWORD}` or `--token=<token>`.",
                "Use DSN `${DATABASE_URL}` or `redis://:<password>@cache.example.internal:6379/0`.",
                "Source repository lives at https://github.com/Twanislas/nrem.",
            ],
        )
        safe_res = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/safe-placeholders.md", "content": safe_doc_note},
            )
        )
        self.assertTrue(safe_res["ok"], safe_res)

    def test_tool_schemas_provenance_md_normalization_and_occ_operations(self) -> None:
        uninit_provider = self.mod.NremMemoryProvider()
        schemas = uninit_provider.get_tool_schemas()
        self.assertEqual(
            [s["name"] for s in schemas],
            [
                "memory_search",
                "memory_similar",
                "memory_read",
                "memory_write",
                "memory_patch",
                "memory_delete",
            ],
        )
        for schema in schemas:
            self.assertIn("description", schema)
            self.assertEqual(schema["parameters"]["type"], "object")
            self.assertIn("properties", schema["parameters"])
            self.assertIn("required", schema["parameters"])

        # Mutating returned schema list must not corrupt internal schemas
        schemas[0]["name"] = "mutated"
        self.assertEqual(uninit_provider.get_tool_schemas()[0]["name"], "memory_search")

        provider, _, _, memory_dir = self._init_provider(session_id="sess-tools-99")

        # Also reject `[redacted]` in target path
        bad_target_redacted = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/[redacted].md",
                    "content": _sample_note("Valid body.", "Valid", ["Clean bullet."]),
                },
            )
        )
        self.assertFalse(bad_target_redacted["ok"])
        self.assertEqual(bad_target_redacted["error_type"], "RedactedContentError")

        # memory_write rejects raw secrets via nrem.secrets
        fake_openai_key = "sk-proj-" + ("A1b2C3d4" * 4)
        bad_secret = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/secret-leak.md",
                    "content": _sample_note(
                        "Attempted secret write.",
                        "Secret Leak",
                        [f"Never store {fake_openai_key} here."],
                    ),
                },
            )
        )
        self.assertFalse(bad_secret["ok"])
        self.assertEqual(bad_secret["error_type"], "SecretDetectedError")
        self.assertFalse((memory_dir / "topics" / "secret-leak.md").exists())

        # memory_write rejects missing frontmatter, >150 lines, and path traversal
        no_frontmatter = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/bad-fm.md", "content": "# Missing YAML frontmatter\nBody.\n"},
            )
        )
        self.assertFalse(no_frontmatter["ok"])
        self.assertEqual(no_frontmatter["error_type"], "ValidationError")

        too_long = "---\ndescription: Oversized note.\n---\n" + "\n".join(
            f"- Line {i}" for i in range(160)
        )
        oversized_res = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/oversized.md", "content": too_long},
            )
        )
        self.assertFalse(oversized_res["ok"])
        self.assertEqual(oversized_res["error_type"], "ValidationError")

        traversal_res = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "../escape",
                    "content": _sample_note("Escape.", "Escape", ["Blocked."]),
                },
            )
        )
        self.assertFalse(traversal_res["ok"])
        self.assertEqual(traversal_res["error_type"], "PathTraversalError")

        # Bare `topics/<slug>` without `.md` auto-normalizes AND `#conv:hermes:current` expands!
        v1_content = _sample_note(
            "Redis 7 eviction policy allkeys-lru and maxmemory sizing rules for cache clusters.",
            "Redis Cache Eviction Policy",
            [
                "Configure maxmemory-policy allkeys-lru on pure cache tiers. #direct #time:2026-11-13 #conv:hermes:current",
                "Reserve 25% headroom for copy-on-write fork buffers during BGSAVE.",
            ],
        )
        write_v1 = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/redis-eviction", "content": v1_content},
            )
        )
        self.assertTrue(write_v1["ok"], write_v1)
        self.assertEqual(write_v1["rel_path"], "topics/redis-eviction.md")
        self.assertEqual(write_v1["session_id"], "sess-tools-99")
        sha_v1 = write_v1["sha256"]

        # Write a sibling project note using bare `projects/<slug>` without `.md`
        sibling_write = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "projects/redis-persistence",
                    "content": _sample_note(
                        "Redis AOF appendfsync everysec tuning and RDB snapshot fork latency mitigations.",
                        "Redis AOF and RDB Persistence",
                        [
                            "Enable transparent hugepage deferral and vm.overcommit_memory = 1 for Redis forks.",
                        ],
                    ),
                },
            )
        )
        self.assertTrue(sibling_write["ok"], sibling_write)
        self.assertEqual(sibling_write["rel_path"], "projects/redis-persistence.md")

        # Bare `memory_read("topics/redis-eviction")` normalizes to `.md`, returns session_id,
        # and verifies `#conv:hermes:current` expanded to `#conv:hermes:sess-tools-99`!
        read_v1 = json.loads(
            provider.handle_tool_call("memory_read", {"target": "topics/redis-eviction"})
        )
        self.assertTrue(read_v1["ok"])
        self.assertEqual(read_v1["sha256"], sha_v1)
        self.assertEqual(read_v1["session_id"], "sess-tools-99")
        self.assertIn("#conv:hermes:sess-tools-99", read_v1["content"])
        self.assertNotIn("#conv:hermes:current", read_v1["content"])

        # Stale expected_sha256 triggers structured ConflictError without clobbering v1
        conflict_write = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/redis-eviction",
                    "content": _sample_note(
                        "Conflicting update.",
                        "Conflict",
                        ["Should not overwrite."],
                    ),
                    "expected_sha256": "0" * 64,
                },
            )
        )
        self.assertFalse(conflict_write["ok"])
        self.assertEqual(conflict_write["error_type"], "ConflictError")
        self.assertEqual(conflict_write["actual_sha256"], sha_v1)

        # Matching expected_sha256 updates cleanly to v2
        v2_content = _sample_note(
            "Redis 7 eviction policy allkeys-lru, lazyfree-lazy-eviction, and maxmemory sizing rules.",
            "Redis Cache Eviction Policy",
            [
                "Configure maxmemory-policy allkeys-lru and lazyfree-lazy-eviction yes.",
                "Reserve 25% memory headroom for replica output buffers and fork COW.",
            ],
        )
        write_v2 = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/redis-eviction.md",
                    "content": v2_content,
                    "expected_sha256": sha_v1,
                },
            )
        )
        self.assertTrue(write_v2["ok"], write_v2)
        sha_v2 = write_v2["sha256"]
        self.assertNotEqual(sha_v1, sha_v2)

        # memory_search & memory_similar include session_id
        search_res = json.loads(
            provider.handle_tool_call(
                "memory_search",
                {"query": "Redis lazyfree-lazy-eviction allkeys-lru", "limit": 5},
            )
        )
        self.assertTrue(search_res["ok"])
        self.assertEqual(search_res["session_id"], "sess-tools-99")
        self.assertGreaterEqual(search_res["count"], 1)
        self.assertEqual(search_res["results"][0]["rel_path"], "topics/redis-eviction.md")

        # memory_similar by bare path without `.md` excludes self and finds sibling note
        sim_by_path = json.loads(
            provider.handle_tool_call(
                "memory_similar",
                {"path_or_topic": "topics/redis-eviction", "limit": 5},
            )
        )
        self.assertTrue(sim_by_path["ok"])
        self.assertEqual(sim_by_path["session_id"], "sess-tools-99")
        self.assertEqual(sim_by_path["excluded"], "topics/redis-eviction.md")
        returned_paths = [r["rel_path"] for r in sim_by_path["results"]]
        self.assertNotIn("topics/redis-eviction.md", returned_paths)
        self.assertIn("projects/redis-persistence.md", returned_paths)

        # memory_similar by topic draft text
        sim_by_topic = json.loads(
            provider.handle_tool_call(
                "memory_similar",
                {"path_or_topic": "Redis maxmemory eviction and fork memory overhead"},
            )
        )
        self.assertTrue(sim_by_topic["ok"])
        self.assertEqual(sim_by_topic["session_id"], "sess-tools-99")
        self.assertIsNone(sim_by_topic["excluded"])
        self.assertGreaterEqual(sim_by_topic["count"], 1)

        # Path outside memory_dir passed to memory_similar is NEVER read as a file
        outside_secret_file = self.root / "outside_note.md"
        outside_secret_file.write_text("unique_outside_token_xyz987", encoding="utf-8")
        sim_outside = json.loads(
            provider.handle_tool_call(
                "memory_similar",
                {"path_or_topic": str(outside_secret_file)},
            )
        )
        self.assertTrue(sim_outside["ok"])
        self.assertIsNone(sim_outside["excluded"])

        # Bare `memory_delete("topics/redis-eviction")` with SHA-256 OCC check + index sync
        del_conflict = json.loads(
            provider.handle_tool_call(
                "memory_delete",
                {"target": "topics/redis-eviction", "expected_sha256": sha_v1},
            )
        )
        self.assertFalse(del_conflict["ok"])
        self.assertEqual(del_conflict["error_type"], "ConflictError")
        self.assertTrue((memory_dir / "topics" / "redis-eviction.md").is_file())

        del_ok = json.loads(
            provider.handle_tool_call(
                "memory_delete",
                {"target": "topics/redis-eviction", "expected_sha256": sha_v2},
            )
        )
        self.assertTrue(del_ok["ok"], del_ok)
        self.assertTrue(del_ok["deleted"])
        self.assertFalse((memory_dir / "topics" / "redis-eviction.md").exists())

        # Deleted file is gone from both memory_read and memory_search
        read_after_del = json.loads(
            provider.handle_tool_call("memory_read", {"target": "topics/redis-eviction"})
        )
        self.assertFalse(read_after_del["ok"])
        self.assertEqual(read_after_del["error_type"], "MemoryNotFoundError")

        search_after_del = json.loads(
            provider.handle_tool_call(
                "memory_search", {"query": "lazyfree-lazy-eviction"}
            )
        )
        self.assertTrue(search_after_del["ok"])
        self.assertNotIn(
            "topics/redis-eviction.md",
            [r["rel_path"] for r in search_after_del["results"]],
        )

        # Unknown tool returns structured error JSON
        unknown_res = json.loads(provider.handle_tool_call("memory_nonexistent", {}))
        self.assertFalse(unknown_res["ok"])
        self.assertEqual(unknown_res["error_type"], "UnknownToolError")

    def test_offline_memory_dir_eio_preserves_availability_and_cached_sqlite_recall(self) -> None:
        provider, cfg_path, state_dir, memory_dir = self._init_provider(session_id="sess-online-01")
        _ = cfg_path
        env = self._env_for_home(self.home_a)
        note_res = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/sshfs-failover",
                    "content": _sample_note(
                        "FUSE network mount reconnect timeouts and local SQLite cached recall continuity.",
                        "Offline Mount Recall Continuity",
                        [
                            "Cap FUSE SSH connect attempts at 3 seconds so blackhole stalls fail fast.",
                            "Serve ambient recall and hybrid search out of local SQLite when corpus I/O returns EIO.",
                        ],
                    ),
                },
            )
        )
        self.assertTrue(note_res["ok"], note_res)

        mem_prefix = str(memory_dir.resolve())
        state_prefix = str(state_dir.resolve())
        orig_stat = os.stat
        orig_lstat = os.lstat
        orig_scandir = os.scandir
        orig_mkdir = os.mkdir
        orig_open = os.open

        def _is_under(path_arg: object, prefix: str) -> bool:
            if isinstance(path_arg, int):
                return False
            try:
                raw = os.fspath(path_arg)  # type: ignore[arg-type]
            except TypeError:
                return False
            text = raw.decode("utf-8", errors="surrogateescape") if isinstance(raw, bytes) else str(raw)
            return text == prefix or text.startswith(prefix + os.sep)

        def _eio_for_prefix(prefix: str):
            def _stat(p, *a, **kw):
                if _is_under(p, prefix):
                    raise OSError(errno.EIO, "Input/output error")
                return orig_stat(p, *a, **kw)

            def _lstat(p, *a, **kw):
                if _is_under(p, prefix):
                    raise OSError(errno.EIO, "Input/output error")
                return orig_lstat(p, *a, **kw)

            def _scandir(p="."):
                if _is_under(p, prefix):
                    raise OSError(errno.EIO, "Input/output error")
                return orig_scandir(p)

            def _mkdir(p, *a, **kw):
                if _is_under(p, prefix):
                    raise OSError(errno.EIO, "Input/output error")
                return orig_mkdir(p, *a, **kw)

            def _open(p, *a, **kw):
                if _is_under(p, prefix):
                    raise OSError(errno.EIO, "Input/output error")
                return orig_open(p, *a, **kw)

            return _stat, _lstat, _scandir, _mkdir, _open

        mem_stat, mem_lstat, mem_scandir, mem_mkdir, mem_open = _eio_for_prefix(mem_prefix)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("os.stat", side_effect=mem_stat),
            mock.patch("os.lstat", side_effect=mem_lstat),
            mock.patch("os.scandir", side_effect=mem_scandir),
            mock.patch("os.mkdir", side_effect=mem_mkdir),
            mock.patch("os.open", side_effect=mem_open),
        ):
            fresh_provider = self.mod.NremMemoryProvider()
            self.assertTrue(fresh_provider.is_available())

            fresh_provider.initialize(
                session_id="sess-offline-02",
                hermes_home=str(self.home_a / ".hermes"),
                agent_context="primary",
            )
            ambient = fresh_provider.prefetch(
                "How does FUSE network mount reconnect preserve local SQLite cached recall?"
            )
            self.assertIn("sshfs-failover.md", ambient)
            self.assertIn("(session: sess-offline-02)", ambient)
            self.assertIsNotNone(fresh_provider.recall_status())

            search_offline = json.loads(
                fresh_provider.handle_tool_call(
                    "memory_search",
                    {"query": "FUSE network mount reconnect SQLite cached recall"},
                )
            )
            self.assertTrue(search_offline["ok"], search_offline)
            self.assertEqual(search_offline["count"], 1)
            self.assertEqual(search_offline["results"][0]["rel_path"], "topics/sshfs-failover.md")

            similar_offline = json.loads(
                fresh_provider.handle_tool_call(
                    "memory_similar",
                    {"path_or_topic": "FUSE reconnect timeout local SQLite recall"},
                )
            )
            self.assertTrue(similar_offline["ok"], similar_offline)
            self.assertEqual(similar_offline["count"], 1)

            write_offline = json.loads(
                fresh_provider.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/offline-write",
                        "content": _sample_note(
                            "Write attempted during network storage outage.",
                            "Offline Write",
                            ["Should fail cleanly with JSON OSError."],
                        ),
                    },
                )
            )
            self.assertFalse(write_offline["ok"])
            self.assertEqual(write_offline["error_type"], "OSError")

        # Conversely, state_dir remains strict: EIO on state_dir returns False from is_available()
        # and raises OSError on initialize().
        st_stat, st_lstat, st_scandir, st_mkdir, st_open = _eio_for_prefix(state_prefix)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch("os.stat", side_effect=st_stat),
            mock.patch("os.lstat", side_effect=st_lstat),
            mock.patch("os.scandir", side_effect=st_scandir),
            mock.patch("os.mkdir", side_effect=st_mkdir),
            mock.patch("os.open", side_effect=st_open),
        ):
            broken_state_provider = self.mod.NremMemoryProvider()
            self.assertFalse(broken_state_provider.is_available())
            with self.assertRaises(OSError):
                broken_state_provider.initialize(
                    session_id="sess-broken-state",
                    hermes_home=str(self.home_a / ".hermes"),
                )

        # Unmounted bare mountpoint (empty writable dir lacking topics/ & projects/, no OSError):
        # initialize(), _ensure_runtime(), prefetch(), and memory_search MUST serve cached recall
        # WITHOUT creating topics/ or projects/ inside the bare mountpoint (keeping it empty for FUSE remount)!
        shutil.rmtree(memory_dir)
        memory_dir.mkdir(mode=0o700)
        self.assertEqual(list(memory_dir.iterdir()), [])

        with mock.patch.dict(os.environ, env, clear=True):
            bare_provider = self.mod.NremMemoryProvider()
            self.assertTrue(bare_provider.is_available())
            bare_provider.initialize(
                session_id="sess-unmounted-03",
                hermes_home=str(self.home_a / ".hermes"),
                agent_context="primary",
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
            )
            self.assertEqual(list(memory_dir.iterdir()), [])

            bare_ambient = bare_provider.prefetch(
                "How does FUSE network mount reconnect preserve local SQLite cached recall?"
            )
            self.assertIn("sshfs-failover.md", bare_ambient)
            self.assertIn("(session: sess-unmounted-03)", bare_ambient)
            self.assertEqual(list(memory_dir.iterdir()), [])

            bare_search = json.loads(
                bare_provider.handle_tool_call(
                    "memory_search",
                    {"query": "FUSE network mount reconnect SQLite cached recall"},
                )
            )
            self.assertTrue(bare_search["ok"], bare_search)
            self.assertEqual(bare_search["count"], 1)
            self.assertEqual(bare_search["results"][0]["rel_path"], "topics/sshfs-failover.md")
            self.assertEqual(list(memory_dir.iterdir()), [])

            # Lazy _ensure_runtime() path (without prior initialize) also keeps bare mountpoint clean
            lazy_provider = self.mod.NremMemoryProvider()
            self.mod.NremMemoryProvider().save_config(
                {"memory_dir": str(memory_dir), "state_dir": str(state_dir)},
                str(self.home_a / ".hermes"),
            )
            lazy_ambient = lazy_provider.prefetch(
                "How does FUSE network mount reconnect preserve local SQLite cached recall?",
                session_id="sess-lazy-04",
            )
            self.assertIn("sshfs-failover.md", lazy_ambient)
            self.assertEqual(list(memory_dir.iterdir()), [])

    def test_prose_false_positives_pass_while_scrubbed_credentials_fail(self) -> None:
        provider, _, _, memory_dir = self._init_provider(session_id="sess-redact-fp-01")

        # Legitimate technical prose that MUST NEVER trigger `RedactedContentError`
        clean_prose_bullets = [
            "HTTP health probe accepts `status_code: 200...299` and retries on `exit_code: 100...199`.",
            "Set `bypass = foo...bar` when routing internal healthchecks around proxy cache.",
            "Rule of thumb — `key: ***never*** hardcode values` in chart templates.",
            "Retention policy transitions `retain_days...forever` for compliance archives.",
            "Signal calibration spans `signal: low...high` across `author = alice...bob` commits.",
            "Encoding benchmark compares `tokenizer: cl100k...200k` and `keyword: alpha...omega`.",
            "SSO supports `auth_method: oidc...saml`, `token_budget: 1000...4000`, and `monkey_patch: old...new`.",
        ]
        prose_note = _sample_note(
            "HTTP status_code ranges, bypass routing, Markdown bold-italic emphasis, and retention rules.",
            "Service Probe & Retention Notes",
            clean_prose_bullets,
        )
        prose_res = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/prose-no-false-positives.md", "content": prose_note},
            )
        )
        self.assertTrue(prose_res["ok"], prose_res)
        self.assertTrue((memory_dir / "topics" / "prose-no-false-positives.md").is_file())

        # Genuine egress-scrubbed masks MUST still be hard-rejected as `RedactedContentError`
        must_reject_vectors = (
            "DB_PASSWORD=***",
            "PPLX_KEY=***",
            "api_key: abcdef...1234",
            "clientSecret: abcdef...1234",
            "password: ***",
            "dbPass: abcdef...1234",
            "webhookSig: abcdef...1234",
            "authCode: abcdef...1234",
            "https://auth.example.internal/callback?code=***",
            "RetainDB token retain...1234 leaked",
            "RetainDB token retaindb_ab...1234 leaked",
        )
        for bad_line in must_reject_vectors:
            bad_res = json.loads(
                provider.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/rejected-mask.md",
                        "content": _sample_note(
                            "Scrubbed credential test.",
                            "Scrubbed Credential",
                            [bad_line],
                        ),
                    },
                )
            )
            self.assertFalse(bad_res["ok"], f"Expected RedactedContentError for: {bad_line!r}")
            self.assertEqual(bad_res["error_type"], "RedactedContentError", bad_line)

    def test_hermes_constants_contextvar_profile_override_on_uninitialized_calls(self) -> None:
        from contextvars import ContextVar

        override_var: ContextVar[Path | None] = ContextVar("test_hermes_home_override", default=None)

        fake_hc = types.ModuleType("hermes_constants")

        def _fake_get_hermes_home() -> Path:
            ov = override_var.get()
            if ov is not None:
                return ov
            env_val = os.environ.get("HERMES_HOME", "").strip()
            if env_val:
                return Path(env_val)
            return Path.home() / ".hermes"

        def _fake_set_override(p: str | Path | None):
            return override_var.set(Path(p) if p is not None else None)

        fake_hc.get_hermes_home = _fake_get_hermes_home  # type: ignore[attr-defined]
        fake_hc.set_hermes_home_override = _fake_set_override  # type: ignore[attr-defined]

        default_hermes_dir = self.home_a / ".hermes"
        default_hermes_dir.mkdir(parents=True, exist_ok=True)

        profile_b = self.home_a / ".hermes-profiles" / "ops-profile"
        profile_b.mkdir(parents=True, exist_ok=True)
        mem_b = self.root / "external-profile-b-memory"
        (mem_b / "topics").mkdir(parents=True, exist_ok=True)
        state_b = profile_b / "state" / "nrem"
        (profile_b / "config.yaml").write_text(
            f"memory:\n  provider: nrem\n  nrem:\n    memory_dir: {mem_b}\n",
            encoding="utf-8",
        )

        # Even when `HERMES_HOME` env points to default `.hermes`, `ContextVar` override wins!
        env = self._env_for_home(self.home_a, extra={"HERMES_HOME": str(default_hermes_dir)})
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.dict(sys.modules, {"hermes_constants": fake_hc}),
        ):
            tok = _fake_set_override(profile_b)
            try:
                uninit = self.mod.NremMemoryProvider()
                self.assertTrue(uninit.is_available())

                status_cfg = uninit.get_status_config()
                self.assertEqual(Path(status_cfg["memory_dir"]), mem_b.resolve())
                self.assertEqual(Path(status_cfg["state_dir"]), state_b.resolve())

                bpaths = [Path(p) for p in uninit.backup_paths()]
                self.assertIn(mem_b.resolve(), bpaths)

                # `initialize()` without explicit `hermes_home` kwarg also binds to `ContextVar` profile!
                init_prov = self.mod.NremMemoryProvider()
                init_prov.initialize(session_id="sess-ctxvar-b")
                w_res = json.loads(
                    init_prov.handle_tool_call(
                        "memory_write",
                        {
                            "target": "topics/ctxvar-profile-note.md",
                            "content": _sample_note(
                                "Profile B isolated recall note via ContextVar override.",
                                "Profile B Recall",
                                ["ContextVar multi-profile isolation verified."],
                            ),
                        },
                    )
                )
                self.assertTrue(w_res["ok"], w_res)
                self.assertTrue((state_b / "index.sqlite").is_file())
                self.assertFalse((self.home_a / ".local" / "state" / "nrem" / "index.sqlite").exists())

                # Uninitialized lazy `prefetch()` also consults `ContextVar`
                lazy_prov = self.mod.NremMemoryProvider()
                recalled = lazy_prov.prefetch(
                    "Profile B isolated recall note via ContextVar override"
                )
                self.assertIn("topics/ctxvar-profile-note.md", recalled)
            finally:
                override_var.reset(tok)

    def test_unmounted_bare_mountpoint_and_oserror_write_and_delete_preserve_cache(self) -> None:
        provider, cfg_path, state_dir, memory_dir = self._init_provider(session_id="sess-unmount-wd-01")

        for slug, title in (
            ("topics/note-alpha.md", "Alpha Cached Note"),
            ("projects/note-beta.md", "Beta Cached Project"),
        ):
            res = json.loads(
                provider.handle_tool_call(
                    "memory_write",
                    {
                        "target": slug,
                        "content": _sample_note(
                            f"{title} persisted before FUSE disconnect.",
                            title,
                            ["Must survive unmounted write and delete calls intact."],
                        ),
                    },
                )
            )
            self.assertTrue(res["ok"], res)

        db_path = state_dir / "index.sqlite"
        with sqlite3.connect(str(db_path)) as conn:
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)

        # 1. Simulate unmounted bare mountpoint: empty directory lacking `topics/` & `projects/`, `0` `.md` files
        shutil.rmtree(memory_dir)
        memory_dir.mkdir(mode=0o700)
        self.assertEqual(list(memory_dir.iterdir()), [])

        env = self._env_for_home(self.home_a)
        with mock.patch.dict(os.environ, env, clear=True):
            bare_prov = self.mod.NremMemoryProvider()
            bare_prov.initialize(
                session_id="sess-unmount-wd-02",
                hermes_home=str(self.home_a / ".hermes"),
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
            )

            w_err = json.loads(
                bare_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/should-not-create-local-dir.md",
                        "content": _sample_note(
                            "Attempted write on unmounted mountpoint.",
                            "Unmounted Write",
                            ["Must not create topics/ or wipe index.sqlite."],
                        ),
                    },
                )
            )
            self.assertFalse(w_err["ok"])
            self.assertEqual(w_err["error_type"], "OSError")
            self.assertTrue(w_err.get("offline"))
            self.assertEqual(list(memory_dir.iterdir()), [])

            p_err = json.loads(
                bare_prov.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "topics/note-alpha",
                        "append": "- Attempted patch on unmounted mountpoint.",
                    },
                )
            )
            self.assertFalse(p_err["ok"])
            self.assertEqual(p_err["error_type"], "OSError")
            self.assertTrue(p_err.get("offline"))
            self.assertEqual(list(memory_dir.iterdir()), [])

            d_err = json.loads(
                bare_prov.handle_tool_call(
                    "memory_delete",
                    {"target": "topics/note-alpha.md"},
                )
            )
            self.assertFalse(d_err["ok"])
            self.assertEqual(d_err["error_type"], "OSError")
            self.assertTrue(d_err.get("offline"))
            self.assertEqual(list(memory_dir.iterdir()), [])

            # Verify ALL cached memories in `index.sqlite` remain 100% intact!
            with sqlite3.connect(str(db_path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)

            s_ok = json.loads(
                bare_prov.handle_tool_call(
                    "memory_search",
                    {"query": "Alpha Cached Note FUSE disconnect"},
                )
            )
            self.assertTrue(s_ok["ok"], s_ok)
            self.assertGreaterEqual(s_ok["count"], 1)

        # 2. Simulate `OSError(ESTALE)` raised directly by `atomic_write_memory` / `delete_memory` mid-operation
        (memory_dir / "topics").mkdir(parents=True, exist_ok=True)
        (memory_dir / "topics" / "note-alpha.md").write_text(
            _sample_note("Alpha Cached Note.", "Alpha Cached Note", ["Seeded for stale test."]),
            encoding="utf-8",
        )
        core = bare_prov._load_core(bare_prov._hermes_home)
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(
                core.store,
                "atomic_write_memory",
                side_effect=OSError(errno.ESTALE, "Stale file handle"),
            ),
            mock.patch.object(
                core.store,
                "delete_memory",
                side_effect=OSError(errno.ESTALE, "Stale file handle"),
            ),
        ):
            stale_w = json.loads(
                bare_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/stale-write.md",
                        "content": _sample_note("Stale write.", "Stale", ["Fails cleanly."]),
                    },
                )
            )
            self.assertFalse(stale_w["ok"])
            self.assertEqual(stale_w["error_type"], "OSError")
            self.assertTrue(stale_w.get("offline"))

            stale_p = json.loads(
                bare_prov.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "topics/note-alpha.md",
                        "append": "- Stale patch fails cleanly.",
                    },
                )
            )
            self.assertFalse(stale_p["ok"])
            self.assertEqual(stale_p["error_type"], "OSError")
            self.assertTrue(stale_p.get("offline"))

            stale_d = json.loads(
                bare_prov.handle_tool_call(
                    "memory_delete",
                    {"target": "topics/note-alpha.md"},
                )
            )
            self.assertFalse(stale_d["ok"])
            self.assertEqual(stale_d["error_type"], "OSError")
            self.assertTrue(stale_d.get("offline"))

            with sqlite3.connect(str(db_path)) as conn:
                self.assertEqual(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0], 2)

    def test_memory_patch_exact_replace_ambiguity_append_and_index_sync(self) -> None:
        provider, _, _, memory_dir = self._init_provider(
            session_id="20260115_120000_00000001"
        )

        # Seed initial note
        seed = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/pgbouncer-ops",
                    "content": _sample_note(
                        "PgBouncer pooling rules, port 5432 upstream, and replica timeouts.",
                        "PgBouncer Operations",
                        [
                            "Primary upstream listens on port 5432 with server_idle_timeout = 600.",
                            "Replica alpha uses pool_size = 20.",
                            "Replica beta uses pool_size = 20.",
                            "Replica gamma uses pool_size = 20.",
                            "Temporary migration flag enabled during soak.",
                        ],
                    ),
                },
            )
        )
        self.assertTrue(seed["ok"], seed)
        sha0 = seed["sha256"]

        # 1. Exact single replacement (same byte length: '5432' -> '6432' tests instant FTS/TF-IDF re-sync!)
        rep1 = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/pgbouncer-ops",
                    "old_text": "Primary upstream listens on port 5432",
                    "new_text": "Primary upstream listens on port 6432",
                },
            )
        )
        self.assertTrue(rep1["ok"], rep1)
        self.assertEqual(rep1["status"], "patched")
        self.assertEqual(rep1["mode"], "replace")
        self.assertEqual(rep1["replacements"], 1)
        self.assertEqual(rep1["rel_path"], "topics/pgbouncer-ops.md")
        self.assertEqual(rep1["previous_sha256"], sha0)
        self.assertNotEqual(rep1["sha256"], sha0)
        self.assertEqual(rep1["line_count"], rep1["lines"])
        self.assertEqual(rep1["session_id"], "20260115_120000_00000001")
        sha1 = rep1["sha256"]

        # Verify SQLite index updated immediately even on identical byte-length replacement!
        s_hit = json.loads(
            provider.handle_tool_call("memory_search", {"query": "port 6432"})
        )
        self.assertTrue(s_hit["ok"])
        self.assertEqual(s_hit["count"], 1)
        self.assertEqual(s_hit["results"][0]["rel_path"], "topics/pgbouncer-ops.md")

        # 2. Ambiguous multi-match rejected by default (`replace_all=False`) with exact match_count
        ambig = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/pgbouncer-ops.md",
                    "old_text": "pool_size = 20",
                    "new_text": "pool_size = 40",
                },
            )
        )
        self.assertFalse(ambig["ok"])
        self.assertEqual(ambig["error_type"], "AmbiguousPatchError")
        self.assertEqual(ambig["match_count"], 3)
        self.assertEqual(ambig["sha256"], sha1)

        # 3. `replace_all=True` replaces all 3 occurrences cleanly (also test `rel_path` alias)
        rep_all = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "rel_path": "topics/pgbouncer-ops",
                    "old_text": "pool_size = 20",
                    "new_text": "pool_size = 40",
                    "replace_all": True,
                },
            )
        )
        self.assertTrue(rep_all["ok"], rep_all)
        self.assertEqual(rep_all["replacements"], 3)
        sha2 = rep_all["sha256"]
        disk_after_all = (memory_dir / "topics" / "pgbouncer-ops.md").read_text(encoding="utf-8")
        self.assertEqual(disk_after_all.count("pool_size = 40"), 3)
        self.assertEqual(disk_after_all.count("pool_size = 20"), 0)

        # 4. Deleting a bullet via `new_text=""`
        del_line = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/pgbouncer-ops.md",
                    "old_text": "- Temporary migration flag enabled during soak.\n",
                    "new_text": "",
                    "expected_sha256": sha2,
                },
            )
        )
        self.assertTrue(del_line["ok"], del_line)
        self.assertNotIn(
            "Temporary migration flag",
            (memory_dir / "topics" / "pgbouncer-ops.md").read_text(encoding="utf-8"),
        )

        # 5. Missing `old_text` fails with `PatchNotFoundError` for both replace_all=False and True
        for rep_flag in (False, True):
            missing = json.loads(
                provider.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "topics/pgbouncer-ops",
                        "old_text": "nonexistent substring xyz",
                        "new_text": "replacement",
                        "replace_all": rep_flag,
                    },
                )
            )
            self.assertFalse(missing["ok"])
            self.assertEqual(missing["error_type"], "PatchNotFoundError")
            self.assertEqual(missing["match_count"], 0)

        # 6. Append mode newline handling (both trailing-\n and missing-trailing-\n on disk)
        note_path = memory_dir / "topics" / "pgbouncer-ops.md"
        # Strip trailing newline manually on disk to simulate external editor without EOF newline
        raw_no_eof_nl = note_path.read_text(encoding="utf-8").rstrip("\n")
        note_path.write_text(raw_no_eof_nl, encoding="utf-8")
        self.assertFalse(note_path.read_text(encoding="utf-8").endswith("\n"))

        app1 = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/pgbouncer-ops",
                    "append": "- Verified cross-host SSHFS propagation in 2.5s. #time:2026-11-15 #conv:hermes:current",
                },
            )
        )
        self.assertTrue(app1["ok"], app1)
        self.assertEqual(app1["status"], "patched")
        self.assertEqual(app1["mode"], "append")
        text_after_app1 = note_path.read_text(encoding="utf-8")
        self.assertTrue(text_after_app1.endswith("\n"))
        self.assertFalse(text_after_app1.endswith("\n\n"))
        self.assertIn(
            "Replica gamma uses pool_size = 40.\n- Verified cross-host SSHFS propagation in 2.5s. "
            "#time:2026-11-15 #conv:hermes:20260115_120000_00000001\n",
            text_after_app1,
        )
        self.assertNotIn("#conv:hermes:current", text_after_app1)

        # Append again when file already ends with `\n` and caller includes trailing `\n\n` via `append_text`
        app2 = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "path": "topics/pgbouncer-ops.md",
                    "append_text": "- Reserve 10 admin connections on port 6432.\n\n",
                },
            )
        )
        self.assertTrue(app2["ok"], app2)
        text_after_app2 = note_path.read_text(encoding="utf-8")
        self.assertTrue(text_after_app2.endswith("port 6432.\n"))
        self.assertFalse(text_after_app2.endswith("\n\n"))
        self.assertEqual(app2["line_count"], len(text_after_app2.splitlines()))

        # Search finds newly appended bullet immediately
        s_app = json.loads(
            provider.handle_tool_call(
                "memory_search", {"query": "Reserve 10 admin connections"}
            )
        )
        self.assertTrue(s_app["ok"])
        self.assertEqual(s_app["count"], 1)

    def test_memory_patch_occ_toctou_validation_secrets_redaction_and_empty_session_guard(
        self,
    ) -> None:
        provider, cfg_path, state_dir, memory_dir = self._init_provider(
            session_id="sess-patch-guard-01"
        )
        seed = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {
                    "target": "projects/nrem-soak.md",
                    "content": _sample_note(
                        "Phase 3.1 soak audit metrics, status_code ranges, and patch invariants.",
                        "nrem Soak Audit",
                        [
                            "Health probe expects `status_code: 200...299` and `bypass = foo...bar`.",
                            "Rule of thumb: `key: ***never*** bypass atomic_write_memory`.",
                            "Initial bullet ready for atomic patch.",
                        ],
                    ),
                },
            )
        )
        self.assertTrue(seed["ok"], seed)
        seed_sha = seed["sha256"]
        target_file = memory_dir / "projects" / "nrem-soak.md"

        # 1. Mode validation errors (mutually exclusive, empty/whitespace, missing target, traversal)
        invalid_calls = [
            {},
            {"target": ""},
            {"target": "projects/nrem-soak.md"},
            {
                "target": "projects/nrem-soak.md",
                "old_text": "Initial",
                "new_text": "Updated",
                "append": "- Conflicting mode",
            },
            {
                "target": "projects/nrem-soak.md",
                "append": "- A",
                "append_text": "- B",
            },
            {"target": "projects/nrem-soak.md", "old_text": "", "new_text": "x"},
            {"target": "projects/nrem-soak.md", "old_text": "Initial"},
            {"target": "projects/nrem-soak.md", "new_text": "Initial"},
            {"target": "projects/nrem-soak.md", "append": ""},
            {"target": "projects/nrem-soak.md", "append": "   \n\t  "},
            {
                "target": "projects/nrem-soak.md",
                "append": "- Valid bullet",
                "replace_all": True,
            },
            {
                "target": "projects/nrem-soak.md",
                "old_text": "Initial",
                "new_text": "Updated",
                "replace_all": "yes",
            },
            {
                "target": "projects/nrem-soak.md",
                "append": "- Valid bullet",
                "expected_sha256": 12345,
            },
            {"target": "root-level.md", "append": "- Outside topics/projects"},
        ]
        for bad_args in invalid_calls:
            res = json.loads(provider.handle_tool_call("memory_patch", bad_args))
            self.assertFalse(res["ok"], f"Expected ValidationError for {bad_args!r}")
            self.assertEqual(res["error_type"], "ValidationError", bad_args)

        not_found = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "topics/does-not-exist", "append": "- Should not create file"},
            )
        )
        self.assertFalse(not_found["ok"])
        self.assertEqual(not_found["error_type"], "MemoryNotFoundError")

        trav = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "../escape.md", "append": "- Escape attempt"},
            )
        )
        self.assertFalse(trav["ok"])
        self.assertEqual(trav["error_type"], "PathTraversalError")

        # 2. Caller `expected_sha256` OCC mismatch
        occ_fail = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "append": "- Stale caller digest.",
                    "expected_sha256": "f" * 64,
                },
            )
        )
        self.assertFalse(occ_fail["ok"])
        self.assertEqual(occ_fail["error_type"], "ConflictError")
        self.assertEqual(occ_fail["actual_sha256"], seed_sha)

        # 3. Concurrent TOCTOU race between read_memory() and atomic_write_memory() WITHOUT caller expected_sha256!
        core = provider._load_core(provider._hermes_home)
        orig_read_memory = core.store.read_memory

        def _racing_read_memory(cfg_arg, target_arg):
            doc = orig_read_memory(cfg_arg, target_arg)
            # Simulate another process modifying the file right after read_memory() returns!
            target_file.write_text(
                doc["content"] + "- Concurrent external write won the race.\n",
                encoding="utf-8",
            )
            return doc

        with mock.patch.object(core.store, "read_memory", side_effect=_racing_read_memory):
            race_res = json.loads(
                provider.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "projects/nrem-soak",
                        "append": "- Late writer must fail atomically instead of clobbering.",
                    },
                )
            )
        self.assertFalse(race_res["ok"])
        self.assertEqual(race_res["error_type"], "ConflictError")
        self.assertEqual(race_res["expected_sha256"], seed_sha)
        self.assertIn(
            "Concurrent external write won the race.",
            target_file.read_text(encoding="utf-8"),
        )
        self.assertNotIn("Late writer", target_file.read_text(encoding="utf-8"))

        # 4. `_redact_for_provider` mask rejection on incoming text (without tripping on existing prose!)
        clean_patch_over_prose = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "append": "- Clean bullet with `secretKey: \"<placeholder>\"` and `${API_KEY}`.",
                },
            )
        )
        self.assertTrue(clean_patch_over_prose["ok"], clean_patch_over_prose)

        for mask_snippet in (
            "- Auth header [redacted] leaked.",
            "- Set DB_PASSWORD=*** in env.",
            "- Token ghp_ab...3456 rotated.",
            "- CLI --password=RealPr...d99! used.",
        ):
            r_replace = json.loads(
                provider.handle_tool_call(
                    "memory_patch",
                    {
                        "target": "projects/nrem-soak",
                        "old_text": "Initial bullet ready for atomic patch.",
                        "new_text": mask_snippet,
                    },
                )
            )
            self.assertFalse(r_replace["ok"])
            self.assertEqual(r_replace["error_type"], "RedactedContentError")
            self.assertIn("<angle_brackets>", r_replace["error"])

            r_append = json.loads(
                provider.handle_tool_call(
                    "memory_patch",
                    {"target": "projects/nrem-soak", "append": mask_snippet},
                )
            )
            self.assertFalse(r_append["ok"])
            self.assertEqual(r_append["error_type"], "RedactedContentError")

        # 5. Zero-Secrets rejection (both standalone secret AND cross-boundary multiline YAML secret!)
        fake_sk = "sk-proj-" + ("Z9y8X7w6" * 4)
        sec_direct = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "projects/nrem-soak", "append": f"- Leaked {fake_sk}"},
            )
        )
        self.assertFalse(sec_direct["ok"])
        self.assertEqual(sec_direct["error_type"], "SecretDetectedError")

        # Cross-boundary split secret: append `password: |` first (harmless alone), then append indented secret!
        split_setup = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "projects/nrem-soak", "append": "password: |"},
            )
        )
        self.assertTrue(split_setup["ok"], split_setup)
        fake_pw = "SuperSecret" + "123!Prod"
        sec_split = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "projects/nrem-soak", "append": f"  {fake_pw}"},
            )
        )
        self.assertFalse(sec_split["ok"])
        self.assertEqual(sec_split["error_type"], "SecretDetectedError")
        self.assertNotIn(fake_pw, target_file.read_text(encoding="utf-8"))

        # Clean up the `password: |` line via exact deletion (`new_text=""`)
        cleanup_res = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "old_text": "password: |\n",
                    "new_text": "",
                },
            )
        )
        self.assertTrue(cleanup_res["ok"], cleanup_res)

        # 6. `> 150` max_lines rejection and YAML frontmatter corruption rejection
        bad_fm_patch = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "old_text": "description: Phase 3.1 soak audit metrics, status_code ranges, and patch invariants.",
                    "new_text": "description:",
                },
            )
        )
        self.assertFalse(bad_fm_patch["ok"])
        self.assertEqual(bad_fm_patch["error_type"], "ValidationError")

        near_cap_note = "---\ndescription: Near-150 line boundary note.\n---\n\n# Cap Test\n\n" + "\n".join(
            f"- Bullet {i}" for i in range(143)
        )
        w_cap = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/cap-boundary.md", "content": near_cap_note},
            )
        )
        self.assertTrue(w_cap["ok"], w_cap)
        self.assertEqual(w_cap["lines"], 149)

        ok_150 = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "topics/cap-boundary", "append": "- Bullet 143 fits at line 150"},
            )
        )
        self.assertTrue(ok_150["ok"], ok_150)
        self.assertEqual(ok_150["line_count"], 150)

        over_150 = json.loads(
            provider.handle_tool_call(
                "memory_patch",
                {"target": "topics/cap-boundary", "append": "- Bullet 144 exceeds 150 lines"},
            )
        )
        self.assertFalse(over_150["ok"])
        self.assertEqual(over_150["error_type"], "ValidationError")
        self.assertEqual(
            len((memory_dir / "topics" / "cap-boundary.md").read_text(encoding="utf-8").splitlines()),
            150,
        )

        # 7. Empty / unknown `session_id` guard on BOTH `memory_write` and `memory_patch`
        for empty_sid in ("", "   ", "---", "current"):
            empty_prov = self.mod.NremMemoryProvider()
            empty_prov.initialize(
                session_id=empty_sid,
                hermes_home=str(self.home_a / ".hermes"),
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
            )

            # Rejects literal `#conv:hermes:current` in memory_write
            w_cur = json.loads(
                empty_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/never-current.md",
                        "content": _sample_note(
                            "Should reject unresolved current tag.",
                            "Unresolved Tag",
                            ["Fact with #conv:hermes:current"],
                        ),
                    },
                )
            )
            self.assertFalse(w_cur["ok"], f"memory_write allowed :current for sid={empty_sid!r}")
            self.assertEqual(w_cur["error_type"], "ValidationError")
            self.assertFalse((memory_dir / "topics" / "never-current.md").exists())

            # Rejects literal `#conv:hermes:current` (and `#conv:agy:current`) in memory_patch
            for bad_tag in ("#conv:hermes:current", "#conv:current", "#conv:agy:current"):
                p_cur = json.loads(
                    empty_prov.handle_tool_call(
                        "memory_patch",
                        {
                            "target": "projects/nrem-soak",
                            "append": f"- Attempted {bad_tag} without session.",
                        },
                    )
                )
                self.assertFalse(p_cur["ok"], f"memory_patch allowed {bad_tag} for sid={empty_sid!r}")
                self.assertEqual(p_cur["error_type"], "ValidationError")
                self.assertNotIn(":current", target_file.read_text(encoding="utf-8"))

        # Empty-session provider STILL succeeds when writing/patching without `:current`,
        # OR when `session_id` is supplied per-call via kwargs!
        empty_ok_prov = self.mod.NremMemoryProvider()
        empty_ok_prov.initialize(
            session_id="",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )
        no_tag_patch = json.loads(
            empty_ok_prov.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "append": "- Clean bullet without session placeholder. #time:2026-11-16",
                },
            )
        )
        self.assertTrue(no_tag_patch["ok"], no_tag_patch)

        kwarg_sid_patch = json.loads(
            empty_ok_prov.handle_tool_call(
                "memory_patch",
                {
                    "target": "projects/nrem-soak",
                    "append": "- Expanded from kwarg session_id. #conv:hermes:current",
                },
                session_id="20261116_kwarg_sid",
            )
        )
        self.assertTrue(kwarg_sid_patch["ok"], kwarg_sid_patch)
        self.assertEqual(kwarg_sid_patch["session_id"], "20261116_kwarg_sid")
        final_soak_text = target_file.read_text(encoding="utf-8")
        self.assertIn("#conv:hermes:20261116_kwarg_sid", final_soak_text)
        self.assertNotIn(":current", final_soak_text)

        # 8. Inline backticks and fenced code blocks quoting `#conv:hermes:current` are preserved
        #    verbatim (never mangled when session_id is active, never false-rejected when empty!)
        active_doc_note = (
            "---\n"
            "description: Phase 3.1 provenance expansion documentation note.\n"
            "---\n\n"
            "# Provenance Tag Expansion\n\n"
            "- Hermes `memory_patch` expands `#conv:hermes:current` to `#conv:hermes:<id>` automatically. "
            "#time:2026-11-16 #conv:hermes:current\n"
            "- Double backticks `` `#conv:hermes:current` `` also stay literal.\n\n"
            "```markdown\n"
            "- Example fenced bullet #conv:hermes:current\n"
            "```\n"
        )
        w_code_active = json.loads(
            provider.handle_tool_call(
                "memory_write",
                {"target": "topics/provenance-docs.md", "content": active_doc_note},
            )
        )
        self.assertTrue(w_code_active["ok"], w_code_active)
        doc_on_disk = (memory_dir / "topics" / "provenance-docs.md").read_text(encoding="utf-8")
        # Backticked and fenced examples stay untouched while unquoted EOL tag expanded!
        self.assertIn("expands `#conv:hermes:current` to `#conv:hermes:<id>`", doc_on_disk)
        self.assertIn("`` `#conv:hermes:current` ``", doc_on_disk)
        self.assertIn("- Example fenced bullet #conv:hermes:current\n", doc_on_disk)
        self.assertIn("#time:2026-11-16 #conv:hermes:sess-patch-guard-01\n", doc_on_disk)

        # Empty-session provider allows backticked/fenced `#conv:hermes:current` documentation,
        # while still rejecting unquoted `#conv:hermes:current` (including unmatched backtick)!
        p_code_empty_ok = json.loads(
            empty_ok_prov.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/provenance-docs",
                    "append": (
                        "- `nrem doctor` flags unquoted `#conv:hermes:current` and `#conv:agy:current`.\n"
                        "~~~text\n"
                        "#conv:hermes:current\n"
                        "~~~"
                    ),
                },
            )
        )
        self.assertTrue(p_code_empty_ok["ok"], p_code_empty_ok)

        p_unmatched_tick = json.loads(
            empty_ok_prov.handle_tool_call(
                "memory_patch",
                {
                    "target": "topics/provenance-docs",
                    "append": "- Unmatched ` backtick does not hide #conv:hermes:current",
                },
            )
        )
        self.assertFalse(p_unmatched_tick["ok"])
        self.assertEqual(p_unmatched_tick["error_type"], "ValidationError")

    def test_telegram_reply_unwrapping_preserves_context_and_legitimate_prose(self) -> None:
        # 1. Standard Telegram `[Replying to: "..."]` prefix + short confirmation
        combined, reply_body, quoted = self.mod._unwrap_telegram_reply(
            '[Replying to: "Check PgBouncer port 6432"]\nGo ahead'
        )
        self.assertEqual(reply_body, "Go ahead")
        self.assertEqual(quoted, "Check PgBouncer port 6432")
        self.assertEqual(combined, "Go ahead\nCheck PgBouncer port 6432")

        # 2. Sender-attributed prefix + escaped quotes + multiline quote
        combined2, body2, quoted2 = self.mod._unwrap_telegram_reply(
            '[Replying to Alex: "Line 1\\nSet \\"pool_mode\\" = transaction [v2]"]\nOui, vas-y'
        )
        self.assertEqual(body2, "Oui, vas-y")
        self.assertEqual(quoted2, 'Line 1\\nSet "pool_mode" = transaction [v2]')
        self.assertIn("Oui, vas-y", combined2)

        # 3. Unescaped inner double quotes, single quotes, unquoted, quote-only, empty-quote
        _, body3, quoted3 = self.mod._unwrap_telegram_reply(
            '[Replying to: "Set "pool_mode" to transaction"]\nApply'
        )
        self.assertEqual(body3, "Apply")
        self.assertEqual(quoted3, 'Set "pool_mode" to transaction')

        _, body4, quoted4 = self.mod._unwrap_telegram_reply(
            "[Replying to: 'WireGuard MTU 1412']\nProceed"
        )
        self.assertEqual(body4, "Proceed")
        self.assertEqual(quoted4, "WireGuard MTU 1412")

        _, body5, quoted5 = self.mod._unwrap_telegram_reply(
            "[Replying to: WireGuard MTU 1412]\nok"
        )
        self.assertEqual(body5, "ok")
        self.assertEqual(quoted5, "WireGuard MTU 1412")

        comb6, body6, quoted6 = self.mod._unwrap_telegram_reply(
            '[Replying to: "PgBouncer port 6432"]'
        )
        self.assertEqual(comb6, "PgBouncer port 6432")
        self.assertEqual(body6, "")
        self.assertEqual(quoted6, "PgBouncer port 6432")

        comb7, body7, quoted7 = self.mod._unwrap_telegram_reply(
            '[Replying to: ""]\nGo ahead'
        )
        self.assertEqual(comb7, "Go ahead")
        self.assertEqual(body7, "Go ahead")
        self.assertEqual(quoted7, "")

        # 4. Mid-sentence legitimate `[Replying to: ...]` and unrelated bracket tags are untouched
        prose = 'How does Telegram [Replying to: "foo"] prefix unwrapping work in Hermes?'
        comb_prose, body_prose, quoted_prose = self.mod._unwrap_telegram_reply(prose)
        self.assertEqual(comb_prose, prose)
        self.assertEqual(body_prose, prose)
        self.assertEqual(quoted_prose, "")

        bracket_tag = "[URGENT] Check PgBouncer port 6432 pooling config"
        self.assertEqual(self.mod._unwrap_telegram_reply(bracket_tag), (bracket_tag, bracket_tag, ""))

        non_colon = "[Replying to a friend] Check PgBouncer port 6432 pooling"
        self.assertEqual(self.mod._unwrap_telegram_reply(non_colon), (non_colon, non_colon, ""))

    def test_followup_bilingual_carryover_telegram_cold_start_offtopic_and_resets(self) -> None:
        provider, _, _, _ = self._init_provider(session_id="sess-followup-01")

        # Seed domain notes + a noise note containing weak/generic EN & FR tokens
        for rel_path, desc, title, bullets in (
            (
                "topics/pgbouncer-pooling.md",
                "PgBouncer transaction pooling invariants, max_prepared_statements, and port 6432 routing.",
                "PgBouncer Transaction Pooling",
                [
                    "PgBouncer runs in transaction pool_mode on port 6432 with max_prepared_statements = 200.",
                    "Session-level advisory locks and LISTEN/NOTIFY must connect directly to PostgreSQL port 5432.",
                ],
            ),
            (
                "topics/wireguard-mtu.md",
                "WireGuard tunnel MTU 1412 calculation and TCP MSS clamping over PPPoE WAN links.",
                "WireGuard PPPoE MTU Clamping",
                [
                    "PPPoE reduces WAN MTU to 1492, requiring WireGuard interface MTU 1412 for IPv6 safety.",
                ],
            ),
            (
                "topics/unrelated-noise.md",
                "Quarterly housekeeping checklist, office supplies inventory, and calendar scheduling.",
                "Quarterly Housekeeping Plan",
                [
                    "Review status report and apply checklist step by step across facility teams.",
                    "Order printer toner cartridges, ergonomic keyboards, monitors, and desk lamps.",
                    "Coordinate quarterly window cleaning, HVAC filter replacement, and fire alarm inspection.",
                    "Archive signed vendor invoices, catering receipts, and courier manifests in accounting.",
                    "Reconcile conference room projector bulbs, HDMI adapters, and whiteboard markers.",
                    "Schedule badge access audits for contractors, interns, and visiting auditors.",
                    "Verify breakroom espresso machine descaling cycle and water filter cartridge dates.",
                    "Document oui, vas-y, ca, et edge phrases in French translation glossary appendix.",
                    "Note that the lobby reception kiosk occasionally restarted once during firmware maintenance.",
                    "Log that the lobby display was redemarre once after summer power testing.",
                ],
            ),
        ):
            res = json.loads(
                provider.handle_tool_call(
                    "memory_write",
                    {"target": rel_path, "content": _sample_note(desc, title, bullets)},
                )
            )
            self.assertTrue(res["ok"], res)

        # 1. Cold-start trivial & generic EN/FR prompts MUST stay completely silent ("")
        for cold_prompt in (
            "",
            "   ",
            "/new",
            "/help",
            "ok",
            "Go ahead",
            "yes",
            "thanks!",
            "Oui, vas-y",
            "Apply",
            "C'est bon",
            "Merci",
            '[Replying to: "Ok, ready when you are"]\nGo ahead',
        ):
            self.assertEqual(
                provider.prefetch(cold_prompt),
                "",
                f"Cold-start prompt should stay silent: {cold_prompt!r}",
            )
            self.assertIsNone(provider.recall_status())
            self.assertEqual(provider._last_substantive_query, "")
            self.assertEqual(provider._last_prefetch_block, "")
            self.assertEqual(provider._last_prefetch_count, 0)

        # 2. Cold-start Telegram reply carrying substantive quoted context recalls without `"replying"` noise
        tg_substantive = provider.prefetch(
            '[Replying to: "Should we tune PgBouncer port 6432 transaction pooling and max_prepared_statements?"]\nGo ahead'
        )
        self.assertIn("topics/pgbouncer-pooling.md", tg_substantive)
        self.assertNotIn("unrelated-noise.md", tg_substantive)
        self.assertEqual(provider._last_prefetch_block, tg_substantive)
        self.assertGreaterEqual(provider._last_prefetch_count, 1)
        self.assertIn("PgBouncer port 6432", provider._last_substantive_query)
        self.assertNotIn("Replying to", provider._last_substantive_query)

        # 3. Reset cleanly, then walk through full EN + FR follow-up chain
        provider.on_session_switch("sess-followup-02", reset=True)
        self.assertEqual(provider._last_substantive_query, "")
        self.assertEqual(provider._last_prefetch_block, "")
        self.assertEqual(provider._last_prefetch_count, 0)
        self.assertIsNone(provider.recall_status())

        # Cold-start trivial stays silent after on_session_switch
        self.assertEqual(provider.prefetch("Go ahead"), "")
        self.assertEqual(provider.prefetch("Oui, vas-y"), "")
        self.assertIsNone(provider.recall_status())

        # Turn 1: Substantive EN query recalls PgBouncer
        substantive_q = (
            "Why are prepared statements failing through PgBouncer port 6432 transaction pooling?"
        )
        b1 = provider.prefetch(substantive_q)
        self.assertIn("topics/pgbouncer-pooling.md", b1)
        self.assertIn("(session: sess-followup-02)", b1)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertEqual(provider._last_prefetch_block, b1)
        self.assertGreaterEqual(provider._last_prefetch_count, 1)
        st1 = provider.recall_status()
        self.assertIsNotNone(st1)
        assert st1 is not None
        self.assertEqual(st1.count, provider._last_prefetch_count)

        # Turn 2: Trivial EN confirmation ("Go ahead") preserves PgBouncer block + recall_status
        b2 = provider.prefetch("Go ahead")
        self.assertEqual(b2, b1)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertIsNotNone(provider.recall_status())

        # Turn 3: Trivial FR confirmation ("Oui, vas-y") ignores noise note & preserves PgBouncer
        b3 = provider.prefetch("Oui, vas-y")
        self.assertIn("topics/pgbouncer-pooling.md", b3)
        self.assertNotIn("unrelated-noise.md", b3)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertIsNotNone(provider.recall_status())

        # Turn 4: 1-word generic action ("Apply") preserves PgBouncer
        b4 = provider.prefetch("Apply")
        self.assertIn("topics/pgbouncer-pooling.md", b4)
        self.assertNotIn("unrelated-noise.md", b4)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertIsNotNone(provider.recall_status())

        # Turn 5: Short anaphoric EN follow-up ("Restarted, are we good now ?") on weak/empty hit
        b5 = provider.prefetch("Restarted, are we good now ?")
        self.assertIn("topics/pgbouncer-pooling.md", b5)
        self.assertNotIn("unrelated-noise.md", b5)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertIsNotNone(provider.recall_status())

        # Turn 6: Short anaphoric FR follow-up ("Redémarré, c'est bon maintenant ?")
        b6 = provider.prefetch("Redémarré, c'est bon maintenant ?")
        self.assertIn("topics/pgbouncer-pooling.md", b6)
        self.assertNotIn("unrelated-noise.md", b6)
        self.assertEqual(provider._last_substantive_query, substantive_q)
        self.assertIsNotNone(provider.recall_status())

        # Turn 7: Telegram reply with generic conversational quote preserves PgBouncer
        b7 = provider.prefetch(
            '[Replying to: "I finished restarting the process right now"]\nGo ahead'
        )
        self.assertIn("topics/pgbouncer-pooling.md", b7)
        self.assertEqual(provider._last_substantive_query, substantive_q)

        # Turn 8a: `curr_all_generic=True` follow-up where expansion gets only weak `< 0.08` hits
        # MUST reject weak noise and carry over `_last_prefetch_block`!
        core = provider._load_core()
        weak_candidate = {
            "rel_path": "topics/unrelated-noise.md",
            "abs_path": "/tmp/topics/unrelated-noise.md",
            "title": "Quarterly Housekeeping Plan",
            "description": "Unrelated weak noise.",
            "updated": "2026-11-21 10:00",
            "relevance": 0.50,
            "raw_sim": 0.065,
        }
        with mock.patch.object(
            core.index,
            "hybrid_search",
            return_value=[weak_candidate],
        ):
            b_weak_generic = provider.prefetch("Restarted, are we good now ?")
        self.assertEqual(b_weak_generic, b1)
        self.assertTrue(provider._last_carried_over)
        self.assertIsNotNone(provider.recall_status())

        # Turn 8b: `curr_all_generic=False, curr_looks_followup=True` weak `< 0.08` direct hit
        # + empty expansion MUST also carry over `_last_prefetch_block`!
        with mock.patch.object(
            core.index,
            "hybrid_search",
            side_effect=[[weak_candidate], []],
        ):
            b_weak_specific = provider.prefetch("Check quarterly schedules")
        self.assertEqual(b_weak_specific, b1)
        self.assertTrue(provider._last_carried_over)
        self.assertIsNotNone(provider.recall_status())

        # Also verify non-generic short follow-up ("Is the espresso cycle done?") recovers PgBouncer
        # via real `_last_substantive_query` expansion when `unrelated-noise.md` is weak `< 0.08` (`0.0668`).
        b_real_weak_specific = provider.prefetch("Is the espresso cycle done?")
        self.assertIn("topics/pgbouncer-pooling.md", b_real_weak_specific)
        self.assertNotIn("unrelated-noise.md", b_real_weak_specific)
        self.assertEqual(provider._last_substantive_query, substantive_q)

        # Turn 9: Genuine short topic switch immediately pivots to WireGuard and updates `_last_substantive_query`
        wg_q = "Check WireGuard PPPoE MTU 1412 MSS clamping"
        b_wg = provider.prefetch(wg_q)
        self.assertIn("topics/wireguard-mtu.md", b_wg)
        self.assertNotIn("pgbouncer-pooling.md", b_wg)
        self.assertEqual(provider._last_substantive_query, wg_q)
        self.assertEqual(provider._last_prefetch_block, b_wg)

        # Confirmation after pivot carries over the NEW WireGuard topic (never stale PgBouncer)
        self.assertEqual(provider.prefetch("Go ahead"), b_wg)

        # Turn 10: Substantive (non-generic, non-followup) off-topic miss clears all three state fields!
        off_topic = provider.prefetch(
            "Explain cinnamon sourdough croissant baking fermentation temperature in French bakeries"
        )
        self.assertEqual(off_topic, "")
        self.assertIsNone(provider.recall_status())
        self.assertEqual(provider._last_substantive_query, "")
        self.assertEqual(provider._last_prefetch_block, "")
        self.assertEqual(provider._last_prefetch_count, 0)

        # Follow-ups after off-topic miss MUST remain silent (zero topic bleed)
        for post_miss in ("Go ahead", "Oui, vas-y", "Apply", "Restarted, are we good now ?"):
            self.assertEqual(provider.prefetch(post_miss), "", post_miss)
            self.assertIsNone(provider.recall_status())

        # Turn 11: Re-populate state and verify `shutdown()` clears all three state fields
        self.assertIn("topics/wireguard-mtu.md", provider.prefetch(wg_q))
        self.assertNotEqual(provider._last_substantive_query, "")
        self.assertNotEqual(provider._last_prefetch_block, "")
        self.assertGreater(provider._last_prefetch_count, 0)

        provider.shutdown()
        self.assertEqual(provider._last_substantive_query, "")
        self.assertEqual(provider._last_prefetch_block, "")
        self.assertEqual(provider._last_prefetch_count, 0)
        self.assertIsNone(provider.recall_status())
        self.assertEqual(provider.prefetch("Go ahead"), "")
        self.assertEqual(provider.prefetch("Oui, vas-y"), "")

    def test_bilingual_followup_analyzer_fallback_and_post_merge_index_delegation(self) -> None:
        # Fallback EN+FR token classification parity with `nrem.index.analyze_followup_tokens`
        for generic_phrase in (
            "Go ahead",
            "ok",
            "Apply",
            "Oui, vas-y",
            "Applique ça",
            "C'est bon",
            "Merci beaucoup",
            "Restarted, are we good now ?",
            "Redémarré, c'est bon maintenant ?",
        ):
            all_gen, looks_fu, spec = self.mod._fallback_analyze_followup_tokens(generic_phrase)
            self.assertTrue(all_gen, f"Expected all_generic for {generic_phrase!r}, got spec={spec!r}")
            self.assertTrue(looks_fu, f"Expected looks_followup for {generic_phrase!r}")
            self.assertEqual(spec, "")

        for anaphoric_short, expected_tokens in (
            ("Super, envoie ça dans mes brouillons", "brouillons"),
            ("Check quarterly schedules", "quarterly schedules"),
            ("Did that break the tunnel?", "break tunnel"),
        ):
            all_gen, looks_fu, spec = self.mod._fallback_analyze_followup_tokens(anaphoric_short)
            self.assertFalse(all_gen, anaphoric_short)
            self.assertTrue(looks_fu, anaphoric_short)
            self.assertEqual(spec, expected_tokens)

        # Audited FR non-stopwords (`car`, `ses`, `mon`, `ont`, `eu`, `sa`, `si`, `os`, `ip`, `ai`, `fin`, `son`)
        # MUST NOT be dropped as stopwords, while `ca` and `et` MUST be filtered.
        _, _, spec_tech = self.mod._fallback_analyze_followup_tokens(
            "Check car ses mon ont eu sa si os ip ai fin son ca et"
        )
        tokens_tech = set(spec_tech.split())
        for kept_tok in ("car", "ses", "mon", "ont", "eu", "sa", "si", "os", "ip", "ai", "fin", "son"):
            self.assertIn(kept_tok, tokens_tech)
        self.assertNotIn("ca", tokens_tech)
        self.assertNotIn("et", tokens_tech)

        # Post-merge `nrem.index.analyze_followup_tokens` and `FOLLOWUP_WEAK_SIM_MAX` delegation
        # including exact `(True, True, "")` return for `"Restarted, are we good now ?"`
        provider, _, _, _ = self._init_provider(session_id="sess-delegation-01")
        provider.handle_tool_call(
            "memory_write",
            {
                "target": "topics/pgbouncer-pooling.md",
                "content": _sample_note(
                    "PgBouncer transaction pooling on port 6432.",
                    "PgBouncer Pooling",
                    ["Set max_prepared_statements = 200 on port 6432."],
                ),
            },
        )
        core = provider._load_core()
        custom_calls: list[tuple[str, tuple[bool, bool, str]]] = []

        def fake_analyze(text: str) -> tuple[bool, bool, str]:
            res = self.mod._fallback_analyze_followup_tokens(text)
            custom_calls.append((text, res))
            return res

        with (
            mock.patch.object(core.index, "analyze_followup_tokens", side_effect=fake_analyze, create=True),
            mock.patch.object(core.index, "FOLLOWUP_WEAK_SIM_MAX", 0.08, create=True),
        ):
            hit = provider.prefetch("Explain PgBouncer transaction pooling on port 6432")
            self.assertIn("topics/pgbouncer-pooling.md", hit)
            follow_fr = provider.prefetch("Oui, vas-y")
            self.assertIn("topics/pgbouncer-pooling.md", follow_fr)
            follow_restarted = provider.prefetch("Restarted, are we good now ?")
            self.assertIn("topics/pgbouncer-pooling.md", follow_restarted)
            self.assertEqual(len(custom_calls), 3)
            self.assertEqual(custom_calls[2], ("Restarted, are we good now ?", (True, True, "")))

    def test_on_turn_start_cold_followup_seeding_and_decoupled_prefetch(self) -> None:
        # Seed a corpus with one primary provider, then simulate cold restarts / `/resume`
        # using fresh `NremMemoryProvider` instances pointing at the same corpus.
        seeder, cfg_path, state_dir, memory_dir = self._init_provider(session_id="sess-seed-01")
        for rel_path, desc, title, bullets in (
            (
                "topics/pgbouncer-pooling.md",
                "PgBouncer transaction pooling invariants, max_prepared_statements, and port 6432 routing.",
                "PgBouncer Transaction Pooling",
                [
                    "PgBouncer runs in transaction pool_mode on port 6432 with max_prepared_statements = 200.",
                    "Session-level advisory locks and LISTEN/NOTIFY must connect directly to PostgreSQL port 5432.",
                ],
            ),
            (
                "topics/wireguard-mtu.md",
                "WireGuard tunnel MTU 1412 calculation and TCP MSS clamping over PPPoE WAN links.",
                "WireGuard PPPoE MTU Clamping",
                [
                    "PPPoE reduces WAN MTU to 1492, requiring WireGuard interface MTU 1412 for IPv6 safety.",
                ],
            ),
            (
                "topics/unrelated-noise.md",
                "Quarterly housekeeping checklist, office supplies inventory, and calendar scheduling.",
                "Quarterly Housekeeping Plan",
                [
                    "Review status report and apply checklist step by step across facility teams.",
                    "Order printer toner cartridges, ergonomic keyboards, monitors, and desk lamps.",
                    "Coordinate quarterly window cleaning, HVAC filter replacement, and fire alarm inspection.",
                    "Archive signed vendor invoices, catering receipts, and courier manifests in accounting.",
                    "Reconcile conference room projector bulbs, HDMI adapters, and whiteboard markers.",
                    "Schedule badge access audits for contractors, interns, and visiting auditors.",
                    "Verify breakroom espresso machine descaling cycle and water filter cartridge dates.",
                    "Document oui, vas-y, ca, et edge phrases in French translation glossary appendix.",
                    "Note that the lobby reception kiosk occasionally restarted once during firmware maintenance.",
                    "Log that the lobby display was redemarre once after summer power testing.",
                ],
            ),
        ):
            res = json.loads(
                seeder.handle_tool_call(
                    "memory_write",
                    {"target": rel_path, "content": _sample_note(desc, title, bullets)},
                )
            )
            self.assertTrue(res["ok"], res)

        def _fresh_cold_provider(session_id: str = "sess-restarted-01"):
            prov = self.mod.NremMemoryProvider()
            prov.initialize(
                session_id=session_id,
                hermes_home=str(self.home_a / ".hermes"),
                agent_context="primary",
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
            )
            return prov

        # 1. Non-substantive / invalid `previous_message` inputs are ignored (provider stays cold)
        cold_prov = _fresh_cold_provider("sess-cold-ignore")
        cold_prov.on_turn_start(1, "Apply")  # missing previous_message kwarg
        self.assertEqual(cold_prov._last_substantive_query, "")

        for ignored_prev in (
            None,
            "",
            "   ",
            12345,
            ["not", "a", "string"],
            "/new",
            "/status",
            '[Replying to: "PgBouncer port 6432"]\n/status',
            "Read and execute /tmp/prompts/DREAM_PROMPT.md now. PgBouncer port 6432.",
            "@prompts/MEMORY_BOOTSTRAP.md WireGuard PPPoE MTU 1412",
            "Execute MEMORY_STUDY.md on PgBouncer",
            "ok",
            "Go ahead",
            "thanks!",
            "Oui, vas-y",
            "Apply",
            "C'est bon",
            "Restarted, are we good now ?",
            "Redémarré, c'est bon maintenant ?",
            '[Replying to: "Ok, ready when you are"]\nGo ahead',
        ):
            cold_prov.on_turn_start(
                2,
                "Apply",
                model="test-model-v1",
                author_id="usr-101",
                author_name="Alice",
                author_is_bot=False,
                previous_message=ignored_prev,
            )
            self.assertEqual(
                cold_prov._last_substantive_query,
                "",
                f"Should ignore previous_message={ignored_prev!r}",
            )

        # NREM_DREAM_ACTIVE=1 also skips seeding cleanly
        with mock.patch.dict(os.environ, {"NREM_DREAM_ACTIVE": "1"}):
            cold_prov.on_turn_start(
                1,
                "Oui, vas-y",
                previous_message="Why are prepared statements failing through PgBouncer port 6432 transaction pooling?",
            )
            self.assertEqual(cold_prov._last_substantive_query, "")

        # 2. Cold restart/resume seeding enables EN + FR + weak-hit follow-up expansion even when
        #    `_last_prefetch_block` is empty (`has_prior_query=True`, `has_prior_block=False`)!
        pgb_prev = "Why are prepared statements failing through PgBouncer port 6432 transaction pooling?"
        for idx, followup_msg in enumerate(
            (
                "Go ahead",
                "Apply",
                "Oui, vas-y",
                "Restarted, are we good now ?",
                "Redémarré, c'est bon maintenant ?",
                "Super, envoie ça dans mes brouillons",
                "Is the espresso cycle done?",
            ),
            start=1,
        ):
            restarted = _fresh_cold_provider(f"sess-restart-fu-{idx}")
            restarted.on_turn_start(
                1,
                followup_msg,
                model="test-model-v1",
                author_id="usr-102",
                author_name="Bob",
                author_is_bot=False,
                previous_message=pgb_prev,
            )
            self.assertEqual(restarted._last_substantive_query, pgb_prev)
            self.assertEqual(restarted._last_prefetch_block, "")

            block = restarted.prefetch(followup_msg)
            self.assertIn(
                "topics/pgbouncer-pooling.md",
                block,
                f"Expected PgBouncer recall after cold seeding for follow-up {followup_msg!r}",
            )
            self.assertNotIn("unrelated-noise.md", block)
            self.assertIn(f"(session: sess-restart-fu-{idx})", block)
            self.assertEqual(restarted._last_substantive_query, pgb_prev)
            self.assertEqual(restarted._last_prefetch_block, block)
            self.assertGreaterEqual(restarted._last_prefetch_count, 1)
            self.assertIsNotNone(restarted.recall_status())

        # 3. Telegram reply prefix unwrapping in `on_turn_start` seeds clean semantic text
        tg_restarted = _fresh_cold_provider("sess-restart-tg")
        tg_restarted.on_turn_start(
            1,
            "Oui, vas-y",
            previous_message=(
                '[Replying to Alice: "Check PgBouncer port 6432 transaction pooling invariants"]\nGo ahead'
            ),
        )
        self.assertIn("PgBouncer port 6432", tg_restarted._last_substantive_query)
        self.assertNotIn("Replying to", tg_restarted._last_substantive_query)
        tg_block = tg_restarted.prefetch("Oui, vas-y")
        self.assertIn("topics/pgbouncer-pooling.md", tg_block)
        self.assertNotIn("unrelated-noise.md", tg_block)

        # 4. Warm `_last_substantive_query` is NEVER clobbered by `on_turn_start`
        warm_prov = _fresh_cold_provider("sess-warm-guard")
        wg_query = "Check WireGuard PPPoE MTU 1412 MSS clamping"
        wg_block = warm_prov.prefetch(wg_query)
        self.assertIn("topics/wireguard-mtu.md", wg_block)
        warm_prov.on_turn_start(
            2,
            "Oui, vas-y",
            previous_message=pgb_prev,
        )
        self.assertEqual(warm_prov._last_substantive_query, wg_query)
        self.assertIn("topics/wireguard-mtu.md", warm_prov.prefetch("Oui, vas-y"))

        # 5. Mid-process `/resume` (`on_session_switch` resets -> `on_turn_start` re-seeds new topic)
        warm_prov.on_session_switch("sess-resumed-pgb", reset=False)
        self.assertEqual(warm_prov._last_substantive_query, "")
        self.assertEqual(warm_prov._last_prefetch_block, "")
        warm_prov.on_turn_start(1, "Oui, vas-y", previous_message=pgb_prev)
        resumed_block = warm_prov.prefetch("Oui, vas-y")
        self.assertIn("topics/pgbouncer-pooling.md", resumed_block)
        self.assertIn("(session: sess-resumed-pgb)", resumed_block)

        # 6. Decoupled `has_prior_query` vs `has_prior_block`: when seeded `previous_message`
        #    has ZERO corpus matches, generic/trivial follow-ups stay silent (no empty carry-over!)
        offtopic_prev = "Explain cinnamon sourdough croissant baking fermentation temperature"
        cold_miss = _fresh_cold_provider("sess-cold-offtopic")
        cold_miss.on_turn_start(1, "Oui, vas-y", previous_message=offtopic_prev)
        self.assertEqual(cold_miss._last_substantive_query, offtopic_prev)
        self.assertEqual(cold_miss._last_prefetch_block, "")
        for follow in ("Oui, vas-y", "Go ahead", "Apply"):
            self.assertEqual(cold_miss.prefetch(follow), "")
            self.assertIsNone(cold_miss.recall_status())
            self.assertFalse(cold_miss._last_carried_over)

        # 7. Cold-seeded topic clears on a long substantive off-topic query and pivots on strong hit
        pivot_prov = _fresh_cold_provider("sess-cold-pivot")
        pivot_prov.on_turn_start(1, wg_query, previous_message=pgb_prev)
        pivoted = pivot_prov.prefetch(wg_query)
        self.assertIn("topics/wireguard-mtu.md", pivoted)
        self.assertEqual(pivot_prov._last_substantive_query, wg_query)

        clear_prov = _fresh_cold_provider("sess-cold-clear")
        clear_prov.on_turn_start(1, "off-topic", previous_message=pgb_prev)
        self.assertEqual(
            clear_prov.prefetch(
                "Explain cinnamon sourdough croissant baking fermentation temperature in artisan bakeries"
            ),
            "",
        )
        self.assertEqual(clear_prov._last_substantive_query, "")
        self.assertEqual(clear_prov.prefetch("Oui, vas-y"), "")

    def test_read_and_write_config_fields_roundtrip_isolation_clearing_and_validation(self) -> None:
        default_hermes = self.home_a / ".hermes"
        ops_hermes = self.home_a / ".hermes" / "profiles" / "ops"
        default_hermes.mkdir(parents=True, exist_ok=True)
        ops_hermes.mkdir(parents=True, exist_ok=True)

        global_cfg_file = self.home_a / ".config" / "nrem" / "config.json"
        default_mem_dir = (self.home_a / ".local" / "share" / "nrem" / "memory").resolve()
        default_state_dir = (self.home_a / ".local" / "state" / "nrem").resolve()

        with mock.patch.dict(os.environ, self._env_for_home(self.home_a), clear=True):
            # 1. Works on an UNINITIALIZED instance without mutating instance state or disk
            uninit = self.mod.NremMemoryProvider()
            initial_default = uninit.read_config_fields(str(default_hermes))
            self.assertFalse(uninit._initialized)
            self.assertIsNone(uninit._hermes_home)
            self.assertEqual(initial_default["values"], {})
            self.assertEqual(
                Path(initial_default["placeholders"]["memory_dir"]),
                default_mem_dir,
            )
            self.assertEqual(
                Path(initial_default["placeholders"]["state_dir"]),
                default_state_dir,
            )
            self.assertEqual(
                Path(initial_default["placeholders"]["config_path"]),
                global_cfg_file.resolve(),
            )
            self.assertFalse(global_cfg_file.exists())

            # 2. Seed unrelated keys in ~/.config/nrem/config.json and verify write_config_fields
            #    merges cleanly, preserves unrelated keys, enforces 0o600, and round-trips!
            global_cfg_file.parent.mkdir(parents=True, exist_ok=True)
            unrelated_keys = {
                "dream_model": "model-dream-v1",
                "dream_runner": "hermes",
                "followup_max_words": 24,
                "stop_exclude_patterns": ["^tmp/", "^scratch/"],
            }
            global_cfg_file.write_text(json.dumps(unrelated_keys, indent=2), encoding="utf-8")

            mem_a = self.root / "corpus_alpha"
            state_a = self.root / "state_alpha"
            uninit.write_config_fields(
                {"memory_dir": str(mem_a), "state_dir": str(state_a)},
                str(default_hermes),
            )
            self.assertFalse((default_hermes / "nrem.json").exists())
            saved_raw = json.loads(global_cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_raw["memory_dir"], str(mem_a))
            self.assertEqual(saved_raw["state_dir"], str(state_a))
            for k, v in unrelated_keys.items():
                self.assertEqual(saved_raw[k], v, f"Unrelated key {k!r} was not preserved")
            self.assertEqual(global_cfg_file.stat().st_mode & 0o777, 0o600)

            read_back = uninit.read_config_fields(str(default_hermes))
            self.assertEqual(
                read_back["values"],
                {"memory_dir": str(mem_a), "state_dir": str(state_a)},
            )

            # 3. Partial write updates one key while keeping the other + unrelated keys intact
            mem_a2 = self.root / "corpus_alpha_v2"
            uninit.write_config_fields({"memory_dir": f"  {mem_a2}  "}, str(default_hermes))
            read_partial = uninit.read_config_fields(str(default_hermes))
            self.assertEqual(
                read_partial["values"],
                {"memory_dir": str(mem_a2), "state_dir": str(state_a)},
            )

            # 4. Clearing via `None`, `""`, and `"   "` removes keys while preserving unrelated keys
            uninit.write_config_fields({"state_dir": None}, str(default_hermes))
            after_clear_none = json.loads(global_cfg_file.read_text(encoding="utf-8"))
            self.assertNotIn("state_dir", after_clear_none)
            self.assertEqual(after_clear_none["memory_dir"], str(mem_a2))
            self.assertEqual(after_clear_none["dream_model"], "model-dream-v1")
            self.assertEqual(
                uninit.read_config_fields(str(default_hermes))["values"],
                {"memory_dir": str(mem_a2)},
            )

            uninit.write_config_fields({"memory_dir": "   "}, str(default_hermes))
            after_clear_blank = json.loads(global_cfg_file.read_text(encoding="utf-8"))
            self.assertNotIn("memory_dir", after_clear_blank)
            self.assertEqual(after_clear_blank["followup_max_words"], 24)
            self.assertEqual(uninit.read_config_fields(str(default_hermes))["values"], {})

            # 5. Explicit `config_path` on default profile writes to custom JSON file, preserves
            #    unrelated keys there, round-trips cleanly, wires into initialize(), and clears cleanly!
            custom_cfg = self.root / "custom_dir" / "custom-nrem.json"
            custom_cfg.parent.mkdir(parents=True, exist_ok=True)
            custom_cfg.write_text(
                json.dumps({"dream_model": "custom-dream-v2"}),
                encoding="utf-8",
            )
            custom_mem = self.root / "custom_mem_corpus"
            uninit.write_config_fields(
                {"config_path": str(custom_cfg), "memory_dir": str(custom_mem)},
                str(default_hermes),
            )
            custom_disk = json.loads(custom_cfg.read_text(encoding="utf-8"))
            self.assertEqual(custom_disk["memory_dir"], str(custom_mem))
            self.assertEqual(custom_disk["dream_model"], "custom-dream-v2")
            # Global config.json was NOT overwritten with custom_mem
            self.assertNotIn(
                "memory_dir",
                json.loads(global_cfg_file.read_text(encoding="utf-8")),
            )

            read_custom = uninit.read_config_fields(str(default_hermes))
            self.assertEqual(
                read_custom["values"],
                {"memory_dir": str(custom_mem), "config_path": str(custom_cfg)},
            )
            init_custom = self.mod.NremMemoryProvider()
            init_custom.initialize(session_id="sess-custom-cfg", hermes_home=str(default_hermes))
            self.assertEqual(
                Path(init_custom.get_status_config()["memory_dir"]),
                custom_mem.resolve(),
            )
            self.assertEqual(
                Path(init_custom.get_status_config()["config_path"]),
                custom_cfg.resolve(),
            )

            # Clear `config_path` -> pointer file removed, reverts to default ~/.config/nrem/config.json
            uninit.write_config_fields({"config_path": ""}, str(default_hermes))
            self.assertFalse((default_hermes / "nrem.json").exists())
            self.assertEqual(uninit.read_config_fields(str(default_hermes))["values"], {})

            # 6. Non-default profile isolation (`<hermes_home>/nrem.json` & `<hermes_home>/state/nrem`)
            global_shared_mem = self.root / "global_shared_mem"
            uninit.write_config_fields({"memory_dir": str(global_shared_mem)}, str(default_hermes))

            ops_initial = uninit.read_config_fields(str(ops_hermes))
            self.assertEqual(ops_initial["values"], {})
            self.assertEqual(
                Path(ops_initial["placeholders"]["memory_dir"]),
                global_shared_mem.resolve(),
            )
            self.assertEqual(
                Path(ops_initial["placeholders"]["state_dir"]),
                (ops_hermes / "state" / "nrem").resolve(),
            )
            self.assertEqual(
                Path(ops_initial["placeholders"]["config_path"]),
                (ops_hermes / "nrem.json").resolve(),
            )

            # Pre-seed unrelated key in ops/nrem.json and write profile-isolated override
            (ops_hermes / "nrem.json").write_text(
                json.dumps({"dream_model": "ops-model"}),
                encoding="utf-8",
            )
            ops_mem = self.root / "ops_isolated_mem"
            ops_state = self.root / "ops_isolated_state"
            uninit.write_config_fields(
                {"memory_dir": str(ops_mem), "state_dir": str(ops_state)},
                str(ops_hermes),
            )
            ops_disk = json.loads((ops_hermes / "nrem.json").read_text(encoding="utf-8"))
            self.assertEqual(ops_disk["memory_dir"], str(ops_mem))
            self.assertEqual(ops_disk["state_dir"], str(ops_state))
            self.assertEqual(ops_disk["dream_model"], "ops-model")
            # Default profile's global config.json remained completely isolated
            self.assertEqual(
                json.loads(global_cfg_file.read_text(encoding="utf-8"))["memory_dir"],
                str(global_shared_mem),
            )

            ops_read = uninit.read_config_fields(str(ops_hermes))
            self.assertEqual(
                ops_read["values"],
                {"memory_dir": str(ops_mem), "state_dir": str(ops_state)},
            )
            ops_init = self.mod.NremMemoryProvider()
            ops_init.initialize(session_id="sess-ops-cfg", hermes_home=str(ops_hermes))
            self.assertEqual(Path(ops_init.get_status_config()["memory_dir"]), ops_mem.resolve())
            self.assertEqual(Path(ops_init.get_status_config()["state_dir"]), ops_state.resolve())

            # Clear ops state_dir -> falls back to profile-isolated `<ops>/state/nrem`
            uninit.write_config_fields({"state_dir": None}, str(ops_hermes))
            self.assertNotIn("state_dir", json.loads((ops_hermes / "nrem.json").read_text(encoding="utf-8")))
            self.assertEqual(
                uninit.read_config_fields(str(ops_hermes))["values"],
                {"memory_dir": str(ops_mem)},
            )
            ops_init2 = self.mod.NremMemoryProvider()
            ops_init2.initialize(session_id="sess-ops-cfg-2", hermes_home=str(ops_hermes))
            self.assertEqual(
                Path(ops_init2.get_status_config()["state_dir"]),
                (ops_hermes / "state" / "nrem").resolve(),
            )

            # 7. `<hermes_home>/config.yaml` `memory.nrem` overrides surface in read_config_fields,
            #    AND Dashboard `config_path` overrides take precedence over `config.yaml` at runtime
            #    (falling back to `config.yaml` when cleared) while preserving profile `state_dir` isolation!
            yaml_hermes = self.home_a / ".hermes" / "profiles" / "yamlprof"
            yaml_hermes.mkdir(parents=True, exist_ok=True)
            yaml_mem = self.root / "yaml_override_mem"
            (yaml_hermes / "config.yaml").write_text(
                f"memory:\n  provider: nrem\n  nrem:\n    memory_dir: {yaml_mem}\n",
                encoding="utf-8",
            )
            self.assertEqual(
                uninit.read_config_fields(str(yaml_hermes))["values"],
                {"memory_dir": str(yaml_mem)},
            )

            yaml_cfg_prof = self.home_a / ".hermes" / "profiles" / "yamlcfgprof"
            yaml_cfg_prof.mkdir(parents=True, exist_ok=True)
            yaml_cfg_file = self.root / "yaml_cfg" / "from-yaml.json"
            yaml_cfg_file.parent.mkdir(parents=True, exist_ok=True)
            yaml_cfg_mem = self.root / "yaml_cfg_mem"
            yaml_cfg_file.write_text(
                json.dumps({"memory_dir": str(yaml_cfg_mem)}),
                encoding="utf-8",
            )
            (yaml_cfg_prof / "config.yaml").write_text(
                f"memory:\n  provider: nrem\n  nrem:\n    config_path: {yaml_cfg_file}\n",
                encoding="utf-8",
            )

            # Before Dashboard write: config.yaml `config_path` is active everywhere
            self.assertEqual(
                uninit.read_config_fields(str(yaml_cfg_prof))["values"],
                {"memory_dir": str(yaml_cfg_mem), "config_path": str(yaml_cfg_file)},
            )
            p_yaml_before = self.mod.NremMemoryProvider()
            p_yaml_before.initialize(session_id="sess-yaml-before", hermes_home=str(yaml_cfg_prof))
            self.assertEqual(
                Path(p_yaml_before.get_status_config()["config_path"]),
                yaml_cfg_file.resolve(),
            )
            self.assertEqual(
                Path(p_yaml_before.get_status_config()["memory_dir"]),
                yaml_cfg_mem.resolve(),
            )

            # Dashboard updates `config_path` -> wins over config.yaml in BOTH read_config_fields and initialize()
            dash_cfg_file = self.root / "dash_cfg" / "from-dashboard.json"
            dash_cfg_mem = self.root / "dash_cfg_mem"
            uninit.write_config_fields(
                {"config_path": str(dash_cfg_file), "memory_dir": str(dash_cfg_mem)},
                str(yaml_cfg_prof),
            )
            self.assertEqual(
                uninit.read_config_fields(str(yaml_cfg_prof))["values"],
                {"memory_dir": str(dash_cfg_mem), "config_path": str(dash_cfg_file)},
            )
            p_dash_active = self.mod.NremMemoryProvider()
            p_dash_active.initialize(session_id="sess-dash-active", hermes_home=str(yaml_cfg_prof))
            dash_status = p_dash_active.get_status_config()
            self.assertEqual(Path(dash_status["config_path"]), dash_cfg_file.resolve())
            self.assertEqual(Path(dash_status["memory_dir"]), dash_cfg_mem.resolve())
            self.assertEqual(
                Path(dash_status["state_dir"]),
                (yaml_cfg_prof / "state" / "nrem").resolve(),
            )

            # Clearing Dashboard `config_path` falls back cleanly to config.yaml's `config_path`
            uninit.write_config_fields({"config_path": None}, str(yaml_cfg_prof))
            self.assertEqual(
                uninit.read_config_fields(str(yaml_cfg_prof))["values"],
                {"memory_dir": str(yaml_cfg_mem), "config_path": str(yaml_cfg_file)},
            )
            p_yaml_after = self.mod.NremMemoryProvider()
            p_yaml_after.initialize(session_id="sess-yaml-after", hermes_home=str(yaml_cfg_prof))
            self.assertEqual(
                Path(p_yaml_after.get_status_config()["config_path"]),
                yaml_cfg_file.resolve(),
            )
            self.assertEqual(
                Path(p_yaml_after.get_status_config()["memory_dir"]),
                yaml_cfg_mem.resolve(),
            )

            # 7b. Pre-existing parent directories preserve their permissions (never narrowed to 0o700),
            #     while newly created parent directories receive 0o700 and JSON files remain 0o600!
            perm_hermes = self.home_a / ".hermes" / "profiles" / "permprof"
            perm_hermes.mkdir(parents=True, exist_ok=True)
            perm_hermes.chmod(0o755)
            existing_parent = self.root / "shared_existing_dir"
            existing_parent.mkdir(parents=True, exist_ok=True)
            existing_parent.chmod(0o755)

            existing_parent_cfg = existing_parent / "custom.json"
            uninit.write_config_fields(
                {
                    "config_path": str(existing_parent_cfg),
                    "memory_dir": str(self.root / "perm_mem"),
                },
                str(perm_hermes),
            )
            self.assertEqual(perm_hermes.stat().st_mode & 0o777, 0o755)
            self.assertEqual(existing_parent.stat().st_mode & 0o777, 0o755)
            self.assertEqual(existing_parent_cfg.stat().st_mode & 0o777, 0o600)
            self.assertEqual((perm_hermes / "nrem.json").stat().st_mode & 0o777, 0o600)

            fresh_nested_cfg = existing_parent / "newly_created_a" / "newly_created_b" / "fresh.json"
            uninit.write_config_fields(
                {
                    "config_path": str(fresh_nested_cfg),
                    "memory_dir": str(self.root / "perm_mem_2"),
                },
                str(perm_hermes),
            )
            self.assertEqual(existing_parent.stat().st_mode & 0o777, 0o755)
            self.assertEqual((existing_parent / "newly_created_a").stat().st_mode & 0o777, 0o700)
            self.assertEqual(fresh_nested_cfg.parent.stat().st_mode & 0o777, 0o700)
            self.assertEqual(fresh_nested_cfg.stat().st_mode & 0o777, 0o600)

            # 8. Strict validation: invalid inputs raise ValueError and NEVER mutate disk!
            before_bytes = global_cfg_file.read_bytes()
            existing_file = self.root / "regular_file.txt"
            existing_file.write_text("not a directory", encoding="utf-8")
            existing_dir = self.root / "existing_dir"
            existing_dir.mkdir()

            invalid_payloads: list[object] = [
                "not-a-dict",
                ["memory_dir"],
                {"unknown_field": "/tmp/x"},
                {"memory_dir": 12345},
                {"memory_dir": True},
                {"state_dir": ["/tmp/s"]},
                {"memory_dir": "/tmp/bad\x00path"},
                {"memory_dir": " \x00 "},
                {"memory_dir": "/tmp/bad\nline"},
                {"memory_dir": "$DEFINITELY_UNSET_NREM_TEST_VAR_999/memory"},
                {"state_dir": "~nonexistent_nrem_user_999/state"},
                {"config_path": str(existing_dir)},
                {"memory_dir": str(existing_file)},
                {"state_dir": str(existing_file)},
                # Mixed valid + invalid batch must fail atomically without writing the valid field!
                {"memory_dir": str(self.root / "should_not_be_written"), "state_dir": "$UNSET_VAR_999/s"},
            ]
            for bad_payload in invalid_payloads:
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_payload!r}"):
                    uninit.write_config_fields(bad_payload, str(default_hermes))  # type: ignore[arg-type]
                self.assertEqual(
                    global_cfg_file.read_bytes(),
                    before_bytes,
                    f"Config file mutated on invalid payload {bad_payload!r}",
                )

            # 9. Corrupt existing JSON (syntax error or non-object) raises ValueError on BOTH
            #    read_config_fields and write_config_fields, leaving the corrupt file untouched!
            corrupt_hermes = self.home_a / ".hermes" / "profiles" / "corrupt"
            corrupt_hermes.mkdir(parents=True, exist_ok=True)
            corrupt_json = corrupt_hermes / "nrem.json"
            for bad_contents in ("{not valid json", "[1, 2, 3]", '"just-a-string"'):
                corrupt_json.write_text(bad_contents, encoding="utf-8")
                with self.assertRaises(ValueError):
                    uninit.read_config_fields(str(corrupt_hermes))
                with self.assertRaises(ValueError):
                    uninit.write_config_fields(
                        {"memory_dir": str(self.root / "never_written")},
                        str(corrupt_hermes),
                    )
                self.assertEqual(corrupt_json.read_text(encoding="utf-8"), bad_contents)

    def test_turn_origin_background_wakeup_guard_and_cache_preservation(self) -> None:
        from enum import Enum

        class FakeOriginEnum(Enum):
            USER = "user"
            PROCESS_NOTIFICATION = "process_notification"

        class LiveTurnOriginContext:
            def __init__(self, initial_origin: object = "user") -> None:
                self.current_origin: object = initial_origin
                self.registered: list[object] = []

            def register_memory_provider(self, provider: object) -> None:
                self.registered.append(provider)

            def turn_origin(self) -> object:
                return self.current_origin

        cfg_path = self.home_a / ".config" / "nrem" / "config.json"
        state_dir = self.home_a / ".local" / "state" / "nrem"
        memory_dir = self.home_a / ".local" / "share" / "nrem" / "memory"

        ctx = LiveTurnOriginContext("user")
        self.mod.register(ctx)
        self.assertEqual(len(ctx.registered), 1)
        provider = ctx.registered[0]

        # `initialize()` without explicit `ctx` preserves `ctx` captured in `register(ctx)`.
        provider.initialize(  # type: ignore[attr-defined]
            session_id="sess-origin-01",
            hermes_home=str(self.home_a / ".hermes"),
            agent_context="primary",
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )

        # Seed two distinct domain notes
        for rel_path, desc, title, bullets in (
            (
                "topics/pgbouncer-pooling.md",
                "PgBouncer transaction pooling invariants, max_prepared_statements, and port 6432 routing.",
                "PgBouncer Transaction Pooling",
                [
                    "PgBouncer runs in transaction pool_mode on port 6432 with max_prepared_statements = 200.",
                ],
            ),
            (
                "topics/wireguard-mtu.md",
                "WireGuard tunnel MTU 1412 calculation and TCP MSS clamping over PPPoE WAN links.",
                "WireGuard PPPoE MTU Clamping",
                [
                    "PPPoE reduces WAN MTU to 1492, requiring WireGuard interface MTU 1412 for IPv6 safety.",
                ],
            ),
        ):
            res = json.loads(
                provider.handle_tool_call(  # type: ignore[attr-defined]
                    "memory_write",
                    {"target": rel_path, "content": _sample_note(desc, title, bullets)},
                )
            )
            self.assertTrue(res["ok"], res)

        # 1. Turn 1: Normal user turn recalls PgBouncer and populates follow-up cache
        pgb_query = "Why are prepared statements failing through PgBouncer port 6432 transaction pooling?"
        b1 = provider.prefetch(pgb_query)  # type: ignore[attr-defined]
        self.assertIn("topics/pgbouncer-pooling.md", b1)
        self.assertEqual(provider._last_substantive_query, pgb_query)  # type: ignore[attr-defined]
        self.assertEqual(provider._last_prefetch_block, b1)  # type: ignore[attr-defined]
        saved_prefetch_count = provider._last_prefetch_count  # type: ignore[attr-defined]
        self.assertGreaterEqual(saved_prefetch_count, 1)
        self.assertIsNotNone(provider.recall_status())  # type: ignore[attr-defined]

        # 2. Turn 2: Background wakeups short-circuit `prefetch()` with ZERO DB access, clear
        #    recall_status() for that turn, and preserve `_last_substantive_query` / `_last_prefetch_block`!
        bg_origins: tuple[object, ...] = (
            "process_notification",
            "PROCESS_NOTIFICATION",
            "process-notification",
            "background",
            "background_wakeup",
            "background_task",
            "system",
            "system_notification",
            "cron",
            "cron_job",
            "notification",
            "subagent_notification",
            "internal",
            "internal_timer",
            FakeOriginEnum.PROCESS_NOTIFICATION,
        )
        with mock.patch.object(self.mod, "_open_db_for_read", side_effect=AssertionError("DB touched on bg wakeup")):
            for bg_origin in bg_origins:
                ctx.current_origin = bg_origin
                # Even a matching topic query OR a long off-topic notification must NOT touch DB
                # or clobber cached PgBouncer follow-up state!
                self.assertEqual(
                    provider.prefetch("Check WireGuard PPPoE MTU 1412 MSS clamping"),  # type: ignore[attr-defined]
                    "",
                    f"Expected background origin {bg_origin!r} to skip prefetch",
                )
                self.assertIsNone(provider.recall_status())  # type: ignore[attr-defined]
                self.assertFalse(provider._last_carried_over)  # type: ignore[attr-defined]
                self.assertEqual(provider._last_substantive_query, pgb_query)  # type: ignore[attr-defined]
                self.assertEqual(provider._last_prefetch_block, b1)  # type: ignore[attr-defined]
                self.assertEqual(provider._last_prefetch_count, saved_prefetch_count)  # type: ignore[attr-defined]

                self.assertEqual(
                    provider.prefetch(  # type: ignore[attr-defined]
                        "Background process #42 exited cleanly after compiling cinnamon sourdough "
                        "croissant fermentation schedules across artisan bakeries"
                    ),
                    "",
                )
                self.assertEqual(provider._last_substantive_query, pgb_query)  # type: ignore[attr-defined]
                self.assertEqual(provider._last_prefetch_block, b1)  # type: ignore[attr-defined]

        # 3. Turn 3: Next real user turn ("Go ahead") seamlessly carries over preserved PgBouncer block!
        ctx.current_origin = "user"
        b3 = provider.prefetch("Go ahead")  # type: ignore[attr-defined]
        self.assertEqual(b3, b1)
        self.assertTrue(provider._last_carried_over)  # type: ignore[attr-defined]
        self.assertIsNotNone(provider.recall_status())  # type: ignore[attr-defined]

        # 4. Conservative allow-list: ALL real user/platform/unknown/empty origins MUST NEVER be skipped
        allowed_origins: tuple[object, ...] = (
            None,
            "",
            "   ",
            "user",
            "USER",
            "user_message",
            "user_input",
            "interactive",
            "telegram",
            "telegram_dm",
            "cli",
            "webapp",
            "desktop",
            "discord",
            "slack",
            "api",
            "custom_client",
            FakeOriginEnum.USER,
        )
        for ok_origin in allowed_origins:
            ctx.current_origin = ok_origin
            hit = provider.prefetch("Check WireGuard PPPoE MTU 1412 MSS clamping")  # type: ignore[attr-defined]
            self.assertIn(
                "topics/wireguard-mtu.md",
                hit,
                f"Normal user/platform origin {ok_origin!r} must never skip prefetch",
            )
            self.assertIsNotNone(provider.recall_status())  # type: ignore[attr-defined]

        # 5. Per-call `turn_origin` kwarg & per-call `ctx` (callable AND string property) + override semantics
        ctx.current_origin = "user"
        self.assertEqual(
            provider.prefetch("Check PgBouncer port 6432", turn_origin="process_notification"),  # type: ignore[attr-defined]
            "",
        )
        self.assertIsNone(provider.recall_status())  # type: ignore[attr-defined]

        ctx.current_origin = "process_notification"
        # Explicit `turn_origin="user"` overrides stored background `ctx`
        override_hit = provider.prefetch(  # type: ignore[attr-defined]
            "Check PgBouncer port 6432 transaction pooling", turn_origin="user"
        )
        self.assertIn("topics/pgbouncer-pooling.md", override_hit)

        class AttrOriginCtx:
            turn_origin = "background_notification"

        ctx.current_origin = "user"
        self.assertEqual(
            provider.prefetch("Check PgBouncer port 6432", ctx=AttrOriginCtx()),  # type: ignore[attr-defined]
            "",
        )

        # 6. `initialize(..., ctx=...)` and direct `_ctx` assignment + failing `turn_origin()` resilience
        class ExplodingOriginCtx:
            def turn_origin(self) -> str:
                raise RuntimeError("no active turn context")

        exploding_prov = self.mod.NremMemoryProvider()
        exploding_prov.initialize(
            session_id="sess-origin-explode",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
            ctx=ExplodingOriginCtx(),
        )
        self.assertIn(
            "topics/pgbouncer-pooling.md",
            exploding_prov.prefetch("Check PgBouncer port 6432 transaction pooling"),
        )

        attr_prov = self.mod.NremMemoryProvider()
        attr_prov.initialize(
            session_id="sess-origin-attr",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )
        attr_prov._ctx = AttrOriginCtx()  # type: ignore[attr-defined]
        self.assertEqual(attr_prov.prefetch("Check PgBouncer port 6432 transaction pooling"), "")

        # 7. `on_turn_start(..., turn_origin="process_notification")` skips cold seeding AND gates
        #    the matching `prefetch()` without leaking to a later unrelated user query if skipped!
        cold_bg = self.mod.NremMemoryProvider()
        cold_bg.initialize(
            session_id="sess-origin-cold",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )
        bg_msg = "[Process #9 exited with code 0]"
        cold_bg.on_turn_start(
            1,
            bg_msg,
            previous_message=pgb_query,
            turn_origin="process_notification",
        )
        self.assertEqual(cold_bg._last_substantive_query, "")
        self.assertEqual(cold_bg.prefetch(bg_msg), "")

        # If `prefetch()` was NOT called after a background `on_turn_start`, a later different user
        # query MUST NOT inherit the stale background origin!
        cold_bg.on_turn_start(2, "[Cron tick]", turn_origin="cron")
        user_hit_after_skipped = cold_bg.prefetch("Check WireGuard PPPoE MTU 1412 MSS clamping")
        self.assertIn("topics/wireguard-mtu.md", user_hit_after_skipped)

        # 8. Hermes v0.23.x backwards compatibility: context lacking `turn_origin` & no kwargs
        class LegacyV023Context:
            def __init__(self) -> None:
                self.providers: list[object] = []

            def register_memory_provider(self, prov: object) -> None:
                self.providers.append(prov)

        legacy_ctx = LegacyV023Context()
        self.mod.register(legacy_ctx)
        legacy_prov = legacy_ctx.providers[0]
        legacy_prov.initialize(  # type: ignore[attr-defined]
            session_id="sess-v023-compat",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
        )
        self.assertIn(
            "topics/pgbouncer-pooling.md",
            legacy_prov.prefetch("Check PgBouncer port 6432 transaction pooling"),  # type: ignore[attr-defined]
        )

    def test_notice_callback_offline_alerts_dedup_recovery_and_resilience(self) -> None:
        # Seed a real corpus + SQLite cache while online
        seeder, cfg_path, state_dir, memory_dir = self._init_provider(session_id="sess-notice-seed")
        seeded_notes = (
            (
                "topics/sshfs-failover.md",
                "SSHFS FUSE network mount reconnect timeouts and local SQLite cached recall.",
                "SSHFS Failover",
                [
                    "Serve cached SQLite recall when memory_dir is unmounted or returns ENOTCONN.",
                ],
            ),
            (
                "topics/pgbouncer-pooling.md",
                "PgBouncer transaction pooling invariants and port 6432 routing.",
                "PgBouncer Transaction Pooling",
                [
                    "PgBouncer runs in transaction pool_mode on port 6432.",
                ],
            ),
        )
        for rel_path, desc, title, bullets in seeded_notes:
            res = json.loads(
                seeder.handle_tool_call(
                    "memory_write",
                    {"target": rel_path, "content": _sample_note(desc, title, bullets)},
                )
            )
            self.assertTrue(res["ok"], res)

        def _restore_online_corpus() -> None:
            for rel_path, desc, title, bullets in seeded_notes:
                target = memory_dir / rel_path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(_sample_note(desc, title, bullets), encoding="utf-8")

        def _unmount_to_bare_mountpoint() -> None:
            shutil.rmtree(memory_dir)
            memory_dir.mkdir(mode=0o700)

        # 1. Unmount to bare mountpoint BEFORE `initialize()` -> `initialize()` MUST NOT emit any notice!
        import dataclasses

        _unmount_to_bare_mountpoint()
        notices: list[object] = []
        prov = self.mod.NremMemoryProvider()
        prov.initialize(
            session_id="sess-notice-01",
            hermes_home=str(self.home_a / ".hermes"),
            agent_context="primary",
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
            notice_callback=notices.append,
        )
        self.assertEqual(notices, [], "notice_callback MUST NEVER fire inside initialize()")
        self.assertFalse(prov._offline_notice_sent)

        # 1b. Background wakeup while offline does NOT fire `notice_callback`
        self.assertEqual(
            prov.prefetch(
                "SSHFS FUSE network mount reconnect cached recall",
                turn_origin="process_notification",
            ),
            "",
        )
        self.assertEqual(notices, [])
        self.assertFalse(prov._offline_notice_sent)

        # 2. First real `prefetch()` on offline bare mountpoint emits ONE structured AgentNotice dataclass
        b1 = prov.prefetch("SSHFS FUSE network mount reconnect cached recall")
        self.assertIn("topics/sshfs-failover.md", b1)
        self.assertIsNotNone(prov.recall_status())
        self.assertEqual(len(notices), 1)
        n0 = notices[0]
        self.assertTrue(dataclasses.is_dataclass(n0))
        self.assertIn("offline", getattr(n0, "text", "").lower())
        self.assertIn("cached recall", getattr(n0, "text", "").lower())
        self.assertEqual(getattr(n0, "level", None), "warn")
        self.assertEqual(getattr(n0, "kind", None), "sticky")
        self.assertIsNone(getattr(n0, "ttl_ms", "missing"))
        self.assertEqual(getattr(n0, "key", None), "nrem.storage_offline")
        self.assertEqual(getattr(n0, "id", None), "nrem.storage_offline")
        self.assertTrue(prov._offline_notice_sent)

        # 3. Subsequent offline `prefetch()`, off-topic miss, and mutating tool calls do NOT spam
        b2 = prov.prefetch("PgBouncer transaction pooling port 6432")
        self.assertIn("topics/pgbouncer-pooling.md", b2)
        self.assertEqual(len(notices), 1)

        # Substantive off-topic miss calls `_reset_followup_state()` — MUST NOT reset `_offline_notice_sent`!
        self.assertEqual(
            prov.prefetch(
                "Explain cinnamon sourdough croissant baking fermentation temperature in artisan bakeries"
            ),
            "",
        )
        self.assertEqual(len(notices), 1)
        self.assertTrue(prov._offline_notice_sent)

        # Follow-up offline prefetch & offline writes remain deduplicated during same outage
        self.assertIn("topics/sshfs-failover.md", prov.prefetch("SSHFS FUSE mount reconnect"))
        w_dup = json.loads(
            prov.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/offline-dup.md",
                    "content": _sample_note("Offline write.", "Offline", ["Paused while unmounted."]),
                },
            )
        )
        self.assertFalse(w_dup["ok"])
        self.assertTrue(w_dup.get("offline"))
        self.assertEqual(len(notices), 1)

        # 4. `on_session_switch()` resets `_offline_notice_sent` while keeping `notice_callback` intact
        prov.on_session_switch("sess-notice-02", reset=True)
        self.assertFalse(prov._offline_notice_sent)
        self.assertEqual(len(notices), 1)
        b_sess2 = prov.prefetch("SSHFS FUSE network mount reconnect cached recall")
        self.assertIn("topics/sshfs-failover.md", b_sess2)
        self.assertEqual(len(notices), 2)

        # `on_session_switch(..., notice_callback=...)` can also rebind the sink cleanly
        notices_rebound: list[object] = []
        prov.on_session_switch("sess-notice-03", notice_callback=notices_rebound.append)
        self.assertFalse(prov._offline_notice_sent)
        prov.prefetch("SSHFS FUSE network mount reconnect cached recall")
        self.assertEqual(len(notices), 2)
        self.assertEqual(len(notices_rebound), 1)

        # 5. Storage recovers -> online `prefetch()` resets `_offline_notice_sent`, enabling a future
        #    outage to notify ONCE again!
        _restore_online_corpus()
        b_recovered = prov.prefetch("SSHFS FUSE network mount reconnect cached recall")
        self.assertIn("topics/sshfs-failover.md", b_recovered)
        self.assertFalse(prov._offline_notice_sent)
        self.assertEqual(len(notices_rebound), 1)

        # Second outage via real `OSError(ENOTCONN)` on `memory_dir`
        mem_prefix = str(memory_dir.resolve())
        orig_lstat = os.lstat

        def _enotconn_lstat(p: object, *a: object, **kw: object):
            try:
                ps = os.fspath(p)  # type: ignore[arg-type]
                if ps == mem_prefix or ps.startswith(mem_prefix + os.sep):
                    raise OSError(errno.ENOTCONN, "Transport endpoint is not connected")
            except TypeError:
                pass
            return orig_lstat(p, *a, **kw)  # type: ignore[arg-type]

        with mock.patch("os.lstat", side_effect=_enotconn_lstat):
            b_outage2 = prov.prefetch("PgBouncer transaction pooling port 6432")
            self.assertIn("topics/pgbouncer-pooling.md", b_outage2)
            self.assertEqual(len(notices_rebound), 2)
            # No duplicate on second turn of outage #2
            prov.prefetch("SSHFS FUSE network mount reconnect")
            self.assertEqual(len(notices_rebound), 2)

        # Also test `hybrid_search` raising `OSError(ESTALE)` mid-sync during `prefetch()`
        prov.prefetch("SSHFS FUSE network mount reconnect")  # online -> resets flag
        self.assertFalse(prov._offline_notice_sent)
        core = prov._load_core(prov._hermes_home)
        orig_hybrid = core.index.hybrid_search

        def _stale_on_sync(conn_arg, cfg_arg, query_arg, **kw):
            if kw.get("sync", True):
                raise OSError(errno.ESTALE, "Stale file handle")
            return orig_hybrid(conn_arg, cfg_arg, query_arg, **kw)

        with mock.patch.object(core.index, "hybrid_search", side_effect=_stale_on_sync):
            b_estale = prov.prefetch("PgBouncer transaction pooling port 6432")
            self.assertIn("topics/pgbouncer-pooling.md", b_estale)
            self.assertEqual(len(notices_rebound), 3)
            prov.prefetch("SSHFS FUSE network mount reconnect")
            self.assertEqual(len(notices_rebound), 3)

        # 6. Each mutating tool (`memory_write`, `memory_patch`, `memory_delete`) emits ONE offline
        #    write notice when it is the first operation to hit an outage, and resets on recovery!
        for tool_name, tool_args in (
            (
                "memory_write",
                {
                    "target": "topics/offline-new.md",
                    "content": _sample_note("Offline write test.", "Offline Write", ["Paused."]),
                },
            ),
            (
                "memory_patch",
                {
                    "target": "topics/pgbouncer-pooling.md",
                    "append": "- Offline patch attempt.",
                },
            ),
            (
                "memory_delete",
                {
                    "target": "topics/pgbouncer-pooling.md",
                },
            ),
        ):
            _unmount_to_bare_mountpoint()
            tool_notices: list[object] = []
            t_prov = self.mod.NremMemoryProvider()
            t_prov.initialize(
                session_id=f"sess-mut-{tool_name}",
                hermes_home=str(self.home_a / ".hermes"),
                agent_context="primary",
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
                notice_callback=tool_notices.append,
            )
            self.assertEqual(tool_notices, [])

            res1 = json.loads(t_prov.handle_tool_call(tool_name, tool_args))
            self.assertFalse(res1["ok"])
            self.assertEqual(res1["error_type"], "OSError")
            self.assertTrue(res1.get("offline"))
            self.assertEqual(len(tool_notices), 1, f"Expected 1 notice for offline {tool_name}")
            self.assertTrue(dataclasses.is_dataclass(tool_notices[0]))
            self.assertIn("offline", getattr(tool_notices[0], "text", "").lower())
            self.assertEqual(getattr(tool_notices[0], "level", None), "warn")
            self.assertEqual(getattr(tool_notices[0], "key", None), "nrem.storage_offline")

            # Second offline call & offline prefetch stay deduplicated
            res2 = json.loads(t_prov.handle_tool_call(tool_name, tool_args))
            self.assertFalse(res2["ok"])
            t_prov.prefetch("SSHFS FUSE network mount reconnect")
            self.assertEqual(len(tool_notices), 1)

            # Online recovery via `memory_read` resets `_offline_notice_sent`
            _restore_online_corpus()
            read_ok = json.loads(
                t_prov.handle_tool_call("memory_read", {"target": "topics/sshfs-failover.md"})
            )
            self.assertTrue(read_ok["ok"], read_ok)
            self.assertFalse(t_prov._offline_notice_sent)

        # 6b. Mid-operation `OSError(ESTALE)` from `atomic_write_memory` / `delete_memory` also notifies
        _restore_online_corpus()
        stale_notices: list[object] = []
        stale_prov = self.mod.NremMemoryProvider()
        stale_prov.initialize(
            session_id="sess-stale-mut",
            hermes_home=str(self.home_a / ".hermes"),
            agent_context="primary",
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
            notice_callback=stale_notices.append,
        )
        stale_core = stale_prov._load_core(stale_prov._hermes_home)
        with mock.patch.object(
            stale_core.store,
            "atomic_write_memory",
            side_effect=OSError(errno.ESTALE, "Stale file handle"),
        ):
            r_stale_w = json.loads(
                stale_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/stale-note.md",
                        "content": _sample_note("Stale test.", "Stale", ["ESTALE mid-write."]),
                    },
                )
            )
            self.assertFalse(r_stale_w["ok"])
            self.assertTrue(r_stale_w.get("offline"))
            self.assertEqual(len(stale_notices), 1)

        # Online write succeeds and resets `_offline_notice_sent`
        r_online_w = json.loads(
            stale_prov.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/recovered-note.md",
                    "content": _sample_note("Recovered write.", "Recovered", ["Mount is back."]),
                },
            )
        )
        self.assertTrue(r_online_w["ok"], r_online_w)
        self.assertFalse(stale_prov._offline_notice_sent)

        # Non-offline errors (PermissionError EACCES, ValidationError, MemoryNotFoundError) MUST NOT notify
        with mock.patch.object(
            stale_core.store,
            "atomic_write_memory",
            side_effect=PermissionError(errno.EACCES, "Permission denied"),
        ):
            r_eacces = json.loads(
                stale_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/perm-denied.md",
                        "content": _sample_note("Perm test.", "Perm", ["Not an outage."]),
                    },
                )
            )
            self.assertFalse(r_eacces["ok"])
            self.assertEqual(len(stale_notices), 1)

        # 7. Exception & invalid-callback resilience: broken/mismatched sinks NEVER crash recall or tools
        _unmount_to_bare_mountpoint()
        for bad_cb in (
            "not-callable",
            123,
            None,
            lambda: None,  # wrong arity -> TypeError
            lambda _a, _b: None,  # wrong arity -> TypeError
            mock.Mock(side_effect=RuntimeError("gateway sink disconnected")),
        ):
            resilient_prov = self.mod.NremMemoryProvider()
            resilient_prov.initialize(
                session_id="sess-bad-cb",
                hermes_home=str(self.home_a / ".hermes"),
                agent_context="primary",
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
                notice_callback=bad_cb,
            )
            recalled = resilient_prov.prefetch("SSHFS FUSE network mount reconnect cached recall")
            self.assertIn("topics/sshfs-failover.md", recalled)
            w_res = json.loads(
                resilient_prov.handle_tool_call(
                    "memory_write",
                    {
                        "target": "topics/offline-bad-cb.md",
                        "content": _sample_note("Bad cb write.", "Bad CB", ["Must not crash."]),
                    },
                )
            )
            self.assertFalse(w_res["ok"])
            self.assertEqual(w_res["error_type"], "OSError")
            self.assertTrue(w_res.get("offline"))

        # 8. `shutdown()` also resets `_offline_notice_sent`
        shut_notices: list[object] = []
        shut_prov = self.mod.NremMemoryProvider()
        shut_prov.initialize(
            session_id="sess-shut",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
            notice_callback=shut_notices.append,
        )
        shut_prov.prefetch("SSHFS FUSE network mount reconnect")
        self.assertEqual(len(shut_notices), 1)
        shut_prov.shutdown()
        self.assertFalse(shut_prov._offline_notice_sent)

        # 9. In-process fast-path: when `agent.credits_tracker.AgentNotice` is already loaded in
        #    `sys.modules`, `_build_offline_notice` constructs it directly without static private imports.
        @dataclasses.dataclass
        class FakeHostAgentNotice:
            text: str
            level: str = "info"
            kind: str = "sticky"
            ttl_ms: int | None = None
            key: str | None = None
            id: str | None = None

        fake_ct = types.ModuleType("agent.credits_tracker")
        fake_ct.AgentNotice = FakeHostAgentNotice  # type: ignore[attr-defined]
        host_notices: list[object] = []
        with mock.patch.dict(sys.modules, {"agent.credits_tracker": fake_ct}):
            inproc_prov = self.mod.NremMemoryProvider()
            inproc_prov.initialize(
                session_id="sess-inproc-notice",
                hermes_home=str(self.home_a / ".hermes"),
                config_path=cfg_path,
                state_dir=state_dir,
                memory_dir=memory_dir,
                notice_callback=host_notices.append,
            )
            inproc_prov.prefetch("SSHFS FUSE network mount reconnect")
        self.assertEqual(len(host_notices), 1)
        self.assertIsInstance(host_notices[0], FakeHostAgentNotice)
        assert isinstance(host_notices[0], FakeHostAgentNotice)
        self.assertIn("offline", host_notices[0].text.lower())
        self.assertEqual(host_notices[0].level, "warn")
        self.assertEqual(host_notices[0].kind, "sticky")
        self.assertEqual(host_notices[0].key, "nrem.storage_offline")
        self.assertEqual(host_notices[0].id, "nrem.storage_offline")

    def test_host_isolation_turn_origin_attribute_error_negative_cache(self) -> None:
        """Under `plugins.isolation: host`, `_ProviderCollector` raises remote `AttributeError`
        for `ctx.turn_origin()`. Cache that per-ctx refusal after 1 probe while keeping transient
        `RuntimeError` retryable and clearing on ctx rebind."""

        class RemoteAttrError(RuntimeError):
            def __init__(self, msg: str) -> None:
                super().__init__(f"AttributeError: {msg}")
                self.type_name = "AttributeError"

        class HostCollectorProxyCtx:
            def __init__(self) -> None:
                self.calls = 0

            def turn_origin(self) -> str:
                self.calls += 1
                raise RemoteAttrError("turn_origin")

        class TransientErrorCtx:
            def __init__(self) -> None:
                self.calls = 0

            def turn_origin(self) -> str:
                self.calls += 1
                raise RuntimeError("transient rpc error")

        prov, cfg_path, state_dir, memory_dir = self._init_provider(session_id="sess-host-ctx")
        w_res = json.loads(
            prov.handle_tool_call(
                "memory_write",
                {
                    "target": "topics/pgbouncer-pooling.md",
                    "content": _sample_note(
                        "PgBouncer transaction pooling on port 6432.",
                        "PgBouncer",
                        ["Use port 6432 transaction pooling."],
                    ),
                },
            )
        )
        self.assertTrue(w_res["ok"])

        host_ctx = HostCollectorProxyCtx()
        prov.initialize(
            session_id="sess-host-ctx-1",
            hermes_home=str(self.home_a / ".hermes"),
            config_path=cfg_path,
            state_dir=state_dir,
            memory_dir=memory_dir,
            ctx=host_ctx,
        )
        prov.on_turn_start(1, "PgBouncer port 6432")
        hit1 = prov.prefetch("PgBouncer port 6432 transaction pooling")
        prov.on_turn_start(2, "PgBouncer port 6432")
        hit2 = prov.prefetch("PgBouncer port 6432 transaction pooling")
        self.assertIn("topics/pgbouncer-pooling.md", hit1)
        self.assertIn("topics/pgbouncer-pooling.md", hit2)
        self.assertEqual(
            host_ctx.calls,
            1,
            "Remote AttributeError on ctx.turn_origin() must be negative-cached after 1 probe",
        )

        # Transient RuntimeError must NOT be permanently negative-cached
        transient_ctx = TransientErrorCtx()
        prov.on_session_switch("sess-host-ctx-2", ctx=transient_ctx)
        prov.on_turn_start(1, "PgBouncer port 6432")
        prov.prefetch("PgBouncer port 6432 transaction pooling")
        self.assertEqual(transient_ctx.calls, 2)

        # Rebinding to a live working ctx immediately honors turn_origin()
        class WorkingCtx:
            def turn_origin(self) -> str:
                return "process_notification"

        prov.on_session_switch("sess-host-ctx-3", ctx=WorkingCtx())
        self.assertEqual(prov.prefetch("PgBouncer port 6432 transaction pooling"), "")


if __name__ == "__main__":
    unittest.main()
