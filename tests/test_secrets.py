"""Regression and performance tests for the Phase 2.9 Zero-Secrets scanner (`nrem.secrets`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from nrem.secrets import (  # noqa: E402
    SECRET_PATTERNS,
    SecretDetectedError,
    _SECRET_RULES,
    _ascii_lower,
    _collect_assignment_offsets,
    assert_no_secrets,
    scan_for_secrets,
)


class Phase29SecretScannerTests(unittest.TestCase):
    """Surgical regression coverage for P0-1..P0-4, P1 false positives, and 100 KB < 20 ms budget."""

    def setUp(self) -> None:
        self.pw = "SuperSecret" + "123!Prod"
        self.hex32 = "9f86d081884c7d65" + "9a2feaa0c55ad015"

    def _assert_blocked(self, text: str, expected_rule: str | None = None) -> None:
        matched = scan_for_secrets(text)
        self.assertIsNotNone(matched, f"Expected secret to be blocked, got None for:\n{text!r}")
        if expected_rule is not None:
            self.assertEqual(matched, expected_rule)
        with self.assertRaises(SecretDetectedError) as ctx:
            assert_no_secrets(text)
        self.assertEqual(ctx.exception.pattern_name, matched)

    def _assert_clean(self, text: str) -> None:
        matched = scan_for_secrets(text)
        self.assertIsNone(matched, f"Unexpected false positive ({matched}) on:\n{text!r}")
        assert_no_secrets(text)

    def test_p0_1_multiline_unquoted_colon_assignments_and_block_scalars(self) -> None:
        md_unquoted_lf = (
            "---\n"
            "description: Database runbook\n"
            "---\n\n"
            "# Primary Cluster\n"
            f"password: {self.pw}\n"
            "- port: 5432\n"
            "- tls:verify-full\n"
        )
        md_unquoted_crlf = md_unquoted_lf.replace("\n", "\r\n")
        md_bold_colon = (
            "---\n"
            "description: Service credentials\n"
            "---\n\n"
            f"- **password**: {self.pw}\n"
            "- **host**: db.example.internal\n"
        )
        md_inline_comment = (
            "---\n"
            "description: Webhook configuration\n"
            "---\n\n"
            f"webhook_secret: {self.hex32}  # rotated quarterly\n"
            "timeout_seconds: 10\n"
        )
        yaml_block_mid_file = (
            f"password: |\n"
            f"  {self.pw}\n"
            "other_key: 1\n"
        )
        yaml_folded_crlf = (
            f"api_key: >-\r\n"
            f"  live_{self.hex32}\r\n"
            "region: eu-west-1\r\n"
        )

        for sample in (
            md_unquoted_lf,
            md_unquoted_crlf,
            md_bold_colon,
            md_inline_comment,
            yaml_block_mid_file,
            yaml_folded_crlf,
        ):
            with self.subTest(sample=sample[:48]):
                self._assert_blocked(sample, "Hardcoded Secret/Password Assignment")

    def test_p0_2_yaml_multiline_block_scalar_below_frontmatter_and_line_4_plus(self) -> None:
        note_quoted_block = (
            "---\n"
            "description: Application deployment settings\n"
            "---\n\n"
            "# Configuration\n"
            "password: |\n"
            f'  "{self.pw}"\n'
            "replicas: 3\n"
        )
        note_unquoted_block = (
            "---\n"
            "description: Ingress auth\n"
            "---\n\n"
            "# Secrets\n"
            "service:\n"
            "  db_password: |+\n"
            "    # injected secret\n"
            f"    {self.pw}\n"
            "  port: 5432\n"
        )
        note_list_item_block = (
            "---\n"
            "description: Worker pool\n"
            "---\n\n"
            "workers:\n"
            "  - api_key: >\n"
            f"      live_{self.hex32}\n"
            "    concurrency: 4\n"
        )
        placeholder_then_real = (
            "password: |\n"
            "  <placeholder>\n"
            "password: |\n"
            f"  {self.pw}\n"
        )

        for sample in (
            note_quoted_block,
            note_unquoted_block,
            note_list_item_block,
            placeholder_then_real,
        ):
            with self.subTest(sample=sample[:48]):
                self._assert_blocked(sample, "Hardcoded Secret/Password Assignment")

        # Prose heading ending with `password:` followed by indented line on line 5+ stays clean.
        prose_heading = (
            "---\n"
            "description: Security guide\n"
            "---\n\n"
            "Prose heading about password:\n"
            f"  {self.pw}\n"
        )
        self._assert_clean(prose_heading)

    def test_p0_3_unicode_turkish_capital_i_dot_and_multibyte_offset_alignment(self) -> None:
        # Exhaustive 1:1 length invariant on tricky Unicode case-folding characters & astral emojis.
        tricky_unicode = (
            "# \u0130stanbul & \u0130zmir \u212a\u017f \u00df\u1e9e "
            "caf\u00e9 e\u0301 \U0001f9e0\U0001f4a4 \u6771\u4eac\n"
        )
        self.assertEqual(len(_ascii_lower(tricky_unicode)), len(tricky_unicode))
        long_unicode = tricky_unicode * 200
        self.assertEqual(len(_ascii_lower(long_unicode)), len(long_unicode))

        istanbul_eq = f'# \u0130stanbul datacenter\npassword = "{self.pw}"'
        istanbul_colon_multiline = (
            "---\n"
            "description: \u0130stanbul & \u0130zmir edge POPs\n"
            "---\n\n"
            "# \u0130Psec & Database\n"
            f"password: {self.pw}\n"
            "- region: tr-west\n"
        )
        istanbul_yaml_block = (
            "---\n"
            "description: \u0130stanbul failover\n"
            "---\n\n"
            "password: |\n"
            f"  {self.pw}\n"
        )
        heavy_drift_near_eof = ("\u0130" * 80) + f"\napi_key={self.hex32}"

        for sample in (
            istanbul_eq,
            istanbul_colon_multiline,
            istanbul_yaml_block,
            heavy_drift_near_eof,
        ):
            with self.subTest(sample=sample[:44]):
                self._assert_blocked(sample, "Hardcoded Secret/Password Assignment")

        self._assert_clean("# \u0130stanbul datacenter\npassword = '<placeholder>'\n")
        self._assert_clean(("\u0130" * 120) + "\napi_key: <placeholder>\n")

    def test_p0_4_curl_and_mysql_backslash_continuations_and_colon_only_offsets(self) -> None:
        curl_cont_lf = (
            "curl -sS https://api.example.com/v1 \\\n"
            f"  -u release_bot:{self.pw}"
        )
        curl_cont_crlf = (
            "curl \\\r\n"
            "  -X POST \\\r\n"
            f'  --user="admin:{self.pw}" \\\r\n'
            "  https://api.example.com/v1"
        )
        curl_flag_split = (
            "curl https://api.example.com/v1 -u \\\n"
            f"  admin:{self.pw}"
        )
        curl_triple_bs = (
            "curl https://api.example.com/v1 \\\\\\\n"
            f"  -u admin:{self.pw}"
        )
        for sample in (curl_cont_lf, curl_cont_crlf, curl_flag_split, curl_triple_bs):
            with self.subTest(curl_sample=sample[:44]):
                self._assert_blocked(sample, "cURL Inline Credentials")

        # Even number of trailing backslashes (`\\`) is an escaped literal backslash, not continuation.
        self._assert_clean(
            "echo curl \\\\\n"
            f"other_tool -u admin:{self.pw}\n"
        )

        mysql_cont = (
            "mysqldump -h db.example.internal -u backup \\\n"
            f"  -p{self.pw} app_db"
        )
        mariadb_cont = (
            "mariadb-dump -h db.example.internal \\\n"
            "  -u backup \\\n"
            f"  -p'{self.pw}' app_db"
        )
        mysql_port_and_pw = f"mysql -h db.example.internal -P3306 -u root -p{self.pw}"
        for sample in (mysql_cont, mariadb_cont, mysql_port_and_pw):
            with self.subTest(mysql_sample=sample[:44]):
                self._assert_blocked(sample, "MySQL CLI Inline Password")

        # Uppercase `-P3306` is `--port` in MySQL/MariaDB, never `--password`.
        self._assert_clean("mysql -h db.example.internal -P3306 -u readonly -p\n")

        # Verify Rule #33 receives strictly colon-based multiline offsets, never `=` offsets.
        inline_offs, colon_offs = _collect_assignment_offsets(
            _ascii_lower(f'api_key = "{self.hex32}"\npassword=abcdefghij\n')
        )
        self.assertEqual(len(inline_offs), 2)
        self.assertEqual(colon_offs, [])

        inline_offs2, colon_offs2 = _collect_assignment_offsets(
            _ascii_lower(f"password: |\n  {self.pw}\n")
        )
        self.assertEqual(inline_offs2, [])
        self.assertEqual(colon_offs2, [0])

    def test_p1_cross_backtick_spans_bold_key_identifiers_and_nested_mappings(self) -> None:
        safe_markdown_and_yaml = [
            # Cross-backtick-span prose (closing ` of span 1 must never pair with opening ` of span 2)
            "- Close Slack webhook, `mysql -p`, presigned URL, and `.netrc` bypasses in scanner.",
            "- Run `mysql -p` interactively or store credentials in `~/.my.cnf`.",
            "- Never pass `password=` directly when invoking `psql`.",
            "- Avoid `--token=` flags inside `systemd` unit files.",
            "- In `.netrc`, set `machine api login user password` to match `production`.",
            # Bold-key & inline-code technical identifiers / algorithms / headers
            "- **password**: `argon2id` hashed in users table",
            "- **password**: `argon2id`",
            "- **password**: `pbkdf2_sha256` with 600000 iterations",
            "- **password**: `bcrypt` cost factor 12",
            "- `api_key`: `X-API-Key` HTTP request header",
            "- **api_key**: `X-API-Key`",
            "- **csrf_token**: `X-CSRF-Token` request header",
            "- **auth_token**: `Authorization` Bearer header",
            "- **password**: `config.db_password`",
            "- **token**: `--auth-token` CLI flag",
            "- **secret**: `kubernetes.io/tls`",
            "secret: kubernetes.io/service-account-token",
            "- **secret**: `ExternalSecret` custom resource synced from Vault",
            # 2-line nested JSON / YAML mapping keys (must not match as multiline scalar values)
            'password:\n  "minLength": 16',
            'secret:\n  "secretName": "my-tls-cert"',
            "secret:\n  type: Opaque",
            "password:\n  'min_length': 12",
            'password:\n  "validationRules":\n    "minLength": 16',
            "password:\n  **minLength**: 16",
        ]
        for snippet in safe_markdown_and_yaml:
            with self.subTest(safe=snippet[:52]):
                self._assert_clean(snippet)

        must_still_block = [
            (f"- **password**: `{self.pw}`", "Hardcoded Secret/Password Assignment"),
            (f"- **password**: `{self.pw}` in staging", "Hardcoded Secret/Password Assignment"),
            (f'`password = "{self.pw}"`', "Hardcoded Secret/Password Assignment"),
            (f"- `api_key`: `{self.hex32}`", "Hardcoded Secret/Password Assignment"),
            (f"- **api_key**: `x-{self.hex32}`", "Hardcoded Secret/Password Assignment"),
            ("- **password**: `correct horse battery staple`", "Hardcoded Secret/Password Assignment"),
            (
                f'- Never pass `password=` in `psql`; bad: `password = "{self.pw}"`',
                "Hardcoded Secret/Password Assignment",
            ),
            (
                f"- Never use `--token=` with --token={self.pw} inside `prod`",
                "CLI Secret Flag",
            ),
            (
                f"- Never use `--token=` with --token {self.pw} inside `prod`",
                "CLI Secret Flag",
            ),
            (
                f"- Avoid `mysql -p` like `mysql -u root -p{self.pw}`",
                "MySQL CLI Inline Password",
            ),
            (
                'password:\n  "Pr0d:Secret!9988"',
                "Hardcoded Secret/Password Assignment",
            ),
        ]
        for sample, expected_rule in must_still_block:
            with self.subTest(block=sample[:52]):
                self._assert_blocked(sample, expected_rule)

    def test_redos_100kb_all_rules_under_20ms(self) -> None:
        self.assertGreaterEqual(len(_SECRET_RULES), 38)
        self.assertEqual(len(SECRET_PATTERNS), len(_SECRET_RULES))

        n = 100_000
        jwt_demo = (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9."
            "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ."
            "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
        )

        def pad100k(unit: str) -> str:
            reps = max(1, n // len(unit))
            return (unit * reps)[:n]

        def best_scan_ms(
            payload: str, *, budget_ms: float = 20.0, max_runs: int = 5
        ) -> float:
            # Per-vector warmup compiles any lazily compiled rule regex and warms caches
            # before measuring pure scan time against the strict ReDoS budget.
            scan_for_secrets(payload)
            best = float("inf")
            for attempt in range(max_runs):
                t0 = time.perf_counter()
                scan_for_secrets(payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                if elapsed_ms < best:
                    best = elapsed_ms
                if best < budget_ms:
                    return best
                if attempt + 1 < max_runs:
                    time.sleep(0.005)
            return best

        vectors = {
            "pem_words": "-----BEGIN " + ("RSA " * (n // 4)),
            "pem_putty": pad100k("PuTTY-User-Key-File-9: foo\n"),
            "age_placeholder": pad100k("AGE-SECRET-KEY-1YOUR_PLACEHOLDER "),
            "wireguard_placeholder": pad100k("PrivateKey = <wireguard-private-key>\n"),
            "aws_zero": pad100k("AKIA0000000000000000 "),
            "aws_bedrock_zero": pad100k("ABSK" + ("0" * 84) + " "),
            "gcp_zero": pad100k("AIza" + ("0" * 35) + " "),
            "azure_acct_low_ent": pad100k("AccountKey=" + ("A" * 44) + ";"),
            "azure_sig_hex": pad100k("?sig=" + ("a" * 32) + "&"),
            "azure_sig_long": "?sig=" + ("a" * n) + "!",
            "azure_ad_low_ent": pad100k("abc1Q~" + ("A" * 32) + " "),
            "presigned_low_ent": pad100k("?X-Amz-Signature=" + ("A" * 36) + "&"),
            "cloudflare_ca": "v1.0-" + ("0" * 24) + "-" + ("a" * n),
            "tailscale_slug": pad100k("tskey-auth-my-k8s-slug "),
            "do_zero": pad100k("dop_v1_" + ("0" * 64) + " "),
            "vault_placeholder": pad100k("hvs.YOUR_VAULT_TOKEN_HERE "),
            "proxmox_zero_uuid": pad100k("bot@pam!tok=00000000-0000-0000-0000-000000000000 "),
            "github_placeholder": pad100k("ghp_YOUR_GITHUB_TOKEN_VALUE_12345 "),
            "gitlab_short": pad100k("glpat-SHORT123 "),
            "gitlab_slug": pad100k("glpat-token-rotation-policy "),
            "anthropic_slug": pad100k("sk-ant-k8s-secret-slug-name "),
            "openai_low_ent": pad100k("sk-" + ("A" * 24) + " "),
            "hf_placeholder": pad100k("hf_YOUR_HUGGINGFACE_TOKEN_123 "),
            "ai_fw_low_ent": pad100k("fw_1" + ("A" * 24) + " "),
            "pkg_pypi_slug": pad100k("pypi-package-release-workflow "),
            "slack_redacted": pad100k("https://hooks.slack.com/services/T1234/B1234/REDACTED "),
            "telegram_conv_ref": pad100k("#conv:123456789:AA" + ("a" * 33) + " "),
            "discord_wh_redacted": pad100k("https://discord.com/api/webhooks/12345/REDACTED "),
            "discord_bot_low_ent": pad100k("M" + ("1" * 23) + ".111111." + ("A" * 28) + " "),
            "jwt_demo": pad100k(jwt_demo + " "),
            "stripe_redacted": pad100k("sk_live_REDACTED_STRIPE_KEY "),
            "saas_secret_low_ent": pad100k("secret_" + ("A" * 20) + ("a" * 20) + "111 "),
            "obs_datadog_redacted": pad100k("datadog_api_key: REDACTED\n"),
            "uri_colon_100k": "https://" + ("a:" * (n // 2)) + "@host",
            "uri_redacted": pad100k("postgres://user:REDACTED@db.internal:5432/app "),
            "uri_tcp_100k": ("a:" * (n // 2)) + "@tcp(host:3306)",
            "uri_tcp_comma_100k": "user:" + ("a" * n) + ",@tcp(host:3306)",
            "auth_hdr_redacted": pad100k("Authorization: Bearer REDACTED\n"),
            "assign_api_key_eq_x": "api_key=x " * 10000,
            "assign_api_key_eq_x_col_nl": ("api_key=x " * 9999) + ":\n",
            "assign_aws_eq_x": "aws_secret_access_key=x " * 4166,
            "assign_aws_eq_x_col_nl": ("aws_secret_access_key=x " * 4165) + ":\n",
            "assign_api_key_8low": pad100k("api_key=abcdefgh "),
            "assign_placeholder": pad100k("api_key=<placeholder> "),
            "assign_unquoted_bad_end": "password=" + ("a" * n) + "(",
            "assign_slug_100k": "secret: " + ("abc-" * (n // 4)) + "!",
            "assign_odd_backticks": pad100k("`password=`12345678 "),
            "assign_bold_argon2id": pad100k("- **password**: `argon2id` hashed\n"),
            "yaml_colon_x_nl": pad100k("api_key: x\n"),
            "yaml_multiline_short": ("  " + ("a_" * 20) + "password:\n  short\n") * (n // 60),
            "yaml_nested_json_key": pad100k('password:\n  "minLength": 16\n'),
            "cli_flag_prefix_100k": "--" + ("a-" * (n // 2)) + "password=foo",
            "cli_many_password_eq_a": "mysqldump " + ("--password=a " * 7690),
            "cli_odd_backticks": pad100k("`--token=`12345678 "),
            "curl_u_elsewhere": (f"cmd -u admin:{self.pw} " * 3448) + "\ncurl https://ok",
            "curl_many_u_same_line": "curl " + ("-u a " * 19999),
            "curl_many_user_eq_a": "curl " + ("--user=a " * 11110),
            "curl_many_curls_u": "curl " + ("curl -u a " * 9999),
            "curl_u_pass_exempt": "curl " + ("-u user:pass " * 7690),
            "curl_continuation_100k": "curl \\\n" + ("  -H x \\\n" * 11000) + "  https://ok",
            "mysql_p_elsewhere": (f"cmd -p{self.pw} " * 4545) + "\nmysql -h localhost",
            "mysql_many_p_same_line": "mysql " + ("-p a " * 19999),
            "mysql_many_mysqls_p": "mysql " + ("mysql -p a " * 9999),
            "mysql_p_pass_exempt": "mysql " + ("-ppass " * 14280),
            "mysql_continuation_100k": "mysqldump \\\n" + ("  --quick \\\n" * 8300) + "  db",
            "netrc_100k": "machine host " + ("login user " * (n // 11)),
            "unicode_istanbul_100k": pad100k("# \u0130stanbul gateway config password: <placeholder>\n"),
        }

        for name, payload in vectors.items():
            with self.subTest(vector=name):
                best_ms = best_scan_ms(payload)
                self.assertLess(
                    best_ms,
                    20.0,
                    f"100 KB budget exceeded on {name}: {best_ms:.2f} ms >= 20 ms",
                )

    def test_repo_markdown_docs_zero_false_positives(self) -> None:
        doc_paths = [
            REPO_ROOT / "README.md",
            *sorted((REPO_ROOT / "prompts").glob("*.md")),
            *sorted((REPO_ROOT / "plugins").rglob("*.md")),
            *sorted((REPO_ROOT / "tests" / "fixtures").rglob("*.md")),
        ]
        checked = 0
        for path in doc_paths:
            if not path.is_file():
                continue
            checked += 1
            with self.subTest(doc=str(path.relative_to(REPO_ROOT))):
                self._assert_clean(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(checked, 4)

    def test_plugin_guard_inline_shell_exec_clean(self) -> None:
        source_text = (REPO_ROOT / "src" / "nrem" / "secrets.py").read_text(encoding="utf-8")
        self.assertIsNone(
            re.search(r"!\x60[^\x60\s][^\x60\n]*\x60", source_text),
            "secrets.py must not match Hermes plugin_guard inline_shell_exec pattern",
        )
        self.assertNotIn("!\x60", source_text)

    def _run_py_json(self, code: str) -> dict[str, object]:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"Subprocess failed:\n{proc.stderr}")
        return json.loads(proc.stdout)

    def test_import_index_and_store_do_not_load_secrets(self) -> None:
        for stmt in ("import nrem.index", "import nrem.store"):
            with self.subTest(stmt=stmt):
                res = self._run_py_json(
                    f"import json, sys; {stmt}; "
                    "print(json.dumps({'secrets_loaded': 'nrem.secrets' in sys.modules, "
                    "'store_loaded': 'nrem.store' in sys.modules}))"
                )
                self.assertFalse(res["secrets_loaded"])
                self.assertTrue(res["store_loaded"])

    def test_lazy_rule_compilation_and_secret_patterns_contract(self) -> None:
        # 1. Importing nrem.secrets and querying len/repr(SECRET_PATTERNS) compiles 0 rules.
        res_import = self._run_py_json(
            "import json, nrem.secrets as s\n"
            "n_rules = len(s._SECRET_RULES)\n"
            "n_pats = len(s.SECRET_PATTERNS)\n"
            "_ = repr(s.SECRET_PATTERNS)\n"
            "compiled = [i for i, r in enumerate(s._SECRET_RULES) if r.is_compiled]\n"
            "shell_compiled = [i for i, r in enumerate(s._SECRET_RULES) if r._compiled_shell_cmd is not None]\n"
            "print(json.dumps({'n_rules': n_rules, 'n_pats': n_pats, 'compiled': compiled, "
            "'shell_compiled': shell_compiled, 'yaml_res': s._YAML_VALIDATOR_RES is not None, "
            "'bt_res': s._SAFE_BACKTICK_RES is not None}))\n"
        )
        self.assertGreaterEqual(res_import["n_rules"], 38)
        self.assertEqual(res_import["n_pats"], res_import["n_rules"])
        self.assertEqual(res_import["compiled"], [])
        self.assertEqual(res_import["shell_compiled"], [])
        self.assertFalse(res_import["yaml_res"])
        self.assertFalse(res_import["bt_res"])

        # 2. Scanning clean prose and placeholder docs does NOT compile heavy assignment rules (#32/#33).
        res_clean = self._run_py_json(
            "import json, nrem.secrets as s\n"
            "samples = [\n"
            "    '# Network notes\\nEdge router is running firmware 4.1 on gateway-01.\\n',\n"
            "    'password: <placeholder>\\napi_key: <REDACTED>\\n',\n"
            "    'Configure Kubernetes ingress TLS rotation and PostgreSQL failover runbooks.\\n' * 3,\n"
            "]\n"
            "hits = [s.scan_for_secrets(x) for x in samples]\n"
            "compiled_names = [(i, r.name) for i, r in enumerate(s._SECRET_RULES) if r.is_compiled]\n"
            "assign_compiled = [i for i, r in enumerate(s._SECRET_RULES) "
            "if r.name == 'Hardcoded Secret/Password Assignment' and r.is_compiled]\n"
            "print(json.dumps({'hits': hits, 'compiled_names': compiled_names, "
            "'assign_compiled': assign_compiled}))\n"
        )
        self.assertEqual(res_clean["hits"], [None, None, None])
        self.assertEqual(res_clean["assign_compiled"], [])

        # 3. Scanning a specific token compiles and caches only that matching rule, not #32/#33.
        res_single = self._run_py_json(
            "import json, re, nrem.secrets as s\n"
            "tok = 'ghp_' + ('A1b2C3d4E5' * 4)\n"
            "hit = s.scan_for_secrets(f'leaked {tok}')\n"
            "gh_rules = [r for r in s._SECRET_RULES if r.name == 'GitHub Personal/App Token']\n"
            "gh = gh_rules[0]\n"
            "p1 = gh.pattern\n"
            "p2 = gh.pattern\n"
            "assign_compiled = [i for i, r in enumerate(s._SECRET_RULES) "
            "if r.name == 'Hardcoded Secret/Password Assignment' and r.is_compiled]\n"
            "print(json.dumps({'hit': hit, 'gh_compiled': gh.is_compiled, "
            "'is_pattern': isinstance(p1, re.Pattern), 'cached': p1 is p2, "
            "'assign_compiled': assign_compiled}))\n"
        )
        self.assertEqual(res_single["hit"], "GitHub Personal/App Token")
        self.assertTrue(res_single["gh_compiled"])
        self.assertTrue(res_single["is_pattern"])
        self.assertTrue(res_single["cached"])
        self.assertEqual(res_single["assign_compiled"], [])

        # 4. SECRET_PATTERNS indexing/slicing compiles strictly the accessed entries.
        res_seq = self._run_py_json(
            "import json, re, nrem.secrets as s\n"
            "name0, pat0 = s.SECRET_PATTERNS[0]\n"
            "after_idx0 = [i for i, r in enumerate(s._SECRET_RULES) if r.is_compiled]\n"
            "sliced = s.SECRET_PATTERNS[0:2]\n"
            "after_slice = [i for i, r in enumerate(s._SECRET_RULES) if r.is_compiled]\n"
            "all_pats = list(s.SECRET_PATTERNS)\n"
            "print(json.dumps({'name0': name0, 'pat0_ok': isinstance(pat0, re.Pattern), "
            "'after_idx0': after_idx0, 'slice_len': len(sliced), 'after_slice': after_slice, "
            "'all_len': len(all_pats), 'all_ok': all(isinstance(p, re.Pattern) for _, p in all_pats)}))\n"
        )
        self.assertEqual(res_seq["name0"], "Private Key Block")
        self.assertTrue(res_seq["pat0_ok"])
        self.assertEqual(res_seq["after_idx0"], [0])
        self.assertEqual(res_seq["slice_len"], 2)
        self.assertEqual(res_seq["after_slice"], [0, 1])
        self.assertEqual(res_seq["all_len"], len(_SECRET_RULES))
        self.assertTrue(res_seq["all_ok"])


if __name__ == "__main__":
    unittest.main()
