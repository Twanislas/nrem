"""Declarative Hermes Dashboard / Desktop config schema for the nrem memory provider.

Loaded directly by file path (`importlib.util.spec_from_file_location`) without importing
the nrem runtime. Static `placeholder` strings are intentionally omitted so Hermes's
dashboard router applies the dynamic, profile-aware resolved placeholders returned by
`NremMemoryProvider.read_config_fields(hermes_home)`.
"""

from plugins.memory.config_schema import (
    KIND_TEXT,
    STORAGE_PROVIDER,
    ProviderConfigSchema,
    ProviderField,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="nrem",
    label="nrem",
    storage=STORAGE_PROVIDER,
    docs_url="https://github.com/Twanislas/nrem",
    fields=(
        ProviderField(
            key="memory_dir",
            label="Memory Directory",
            kind=KIND_TEXT,
            description=(
                "Markdown memory corpus directory containing topics/ and projects/ "
                "(default: ~/.local/share/nrem/memory)."
            ),
            inline=True,
        ),
        ProviderField(
            key="state_dir",
            label="State Directory",
            kind=KIND_TEXT,
            description=(
                "Local SQLite FTS5/TF-IDF index and runtime state directory "
                "(default: ~/.local/state/nrem, or <hermes_home>/state/nrem for non-default profiles)."
            ),
            inline=True,
        ),
        ProviderField(
            key="config_path",
            label="Config File Path",
            kind=KIND_TEXT,
            description=(
                "Optional path to the nrem JSON configuration file "
                "(default: ~/.config/nrem/config.json, or <hermes_home>/nrem.json for non-default profiles)."
            ),
            inline=False,
        ),
    ),
)
