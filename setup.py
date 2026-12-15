"""Custom setuptools build hook bundling harness plugins and logo assets into wheels."""

from __future__ import annotations

from pathlib import Path
import shutil
import stat

from setuptools import setup
from setuptools.command.build_py import build_py as _build_py

_BUNDLED_PLUGINS = ("antigravity", "hermes")
_IGNORE_PATTERNS = ("vendor", "__pycache__", "*.pyc", "*.pyo", ".DS_Store")


class build_py(_build_py):
    """Copy `plugins/{antigravity,hermes}` and `assets/logo.svg` into `nrem/_bundled` during wheel builds."""

    def run(self) -> None:
        super().run()
        if getattr(self, "editable_mode", False) or not getattr(self, "build_lib", None):
            return

        repo_root = Path(__file__).resolve().parent
        src_root = (repo_root / "src").resolve()
        build_lib = Path(self.build_lib).resolve()
        if build_lib == src_root or src_root in build_lib.parents:
            return

        bundled_root = build_lib / "nrem" / "_bundled"
        if bundled_root.exists():
            shutil.rmtree(bundled_root)

        ignore_fn = shutil.ignore_patterns(*_IGNORE_PATTERNS)
        for plugin_name in _BUNDLED_PLUGINS:
            plugin_src = repo_root / "plugins" / plugin_name
            if not plugin_src.is_dir():
                continue
            plugin_dest = bundled_root / "plugins" / plugin_name
            plugin_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                plugin_src,
                plugin_dest,
                symlinks=False,
                copy_function=shutil.copy2,
                ignore=ignore_fn,
            )
            bin_dir = plugin_dest / "bin"
            if bin_dir.is_dir():
                for bin_entry in bin_dir.iterdir():
                    if bin_entry.is_file() and not bin_entry.is_symlink():
                        mode = stat.S_IMODE(bin_entry.stat().st_mode)
                        bin_entry.chmod(mode | 0o755)

        logo_src = repo_root / "assets" / "logo.svg"
        if logo_src.is_file():
            logo_dest = bundled_root / "assets" / "logo.svg"
            logo_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(logo_src, logo_dest)
            agy_plugin_dest = bundled_root / "plugins" / "antigravity"
            if agy_plugin_dest.is_dir():
                agy_logo_dest = agy_plugin_dest / "assets" / "logo.svg"
                agy_logo_dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(logo_src, agy_logo_dest)


setup(cmdclass={"build_py": build_py})
