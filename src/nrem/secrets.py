"""Deterministic + scoped-entropy Zero-Secrets scanner for memory and config writes."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
import math
import re
import string

_ASCII_LOWER_TABLE = str.maketrans(string.ascii_uppercase, string.ascii_lowercase)
_ASCII_LOWER_BYTES_TABLE = bytes.maketrans(
    string.ascii_uppercase.encode("ascii"),
    string.ascii_lowercase.encode("ascii"),
)


def _ascii_lower(text: str) -> str:
    """Return 1:1 length-preserving ASCII-lowercased `text` across all Unicode codepoints."""
    if text.isascii() or len(text) <= 2048:
        return text.translate(_ASCII_LOWER_TABLE)
    return (
        text.encode("utf-8", "surrogatepass")
        .translate(_ASCII_LOWER_BYTES_TABLE)
        .decode("utf-8", "surrogatepass")
    )


class SecretDetectedError(ValueError):
    """Raised when text matches a prohibited credential, key, or token pattern."""

    def __init__(self, pattern_name: str, message: str | None = None) -> None:
        self.pattern_name = pattern_name
        if message is None:
            message = (
                f"ZERO-SECRETS POLICY VIOLATION ({pattern_name}): "
                "Credentials, tokens, API keys, passwords, and private keys "
                "are strictly forbidden in memory files. Record only the "
                "variable name or secret file path."
            )
        super().__init__(message)


def _shannon_entropy(value: str) -> float:
    """Compute Shannon entropy in bits/char (used strictly inside scoped matches)."""
    if not value:
        return 0.0
    length = len(value)
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _entropy_at_least(value: str, threshold: float) -> bool:
    """Return `True` iff `_shannon_entropy(value) >= threshold`, fast-pathing via `log2(|set|)`."""
    if not value:
        return threshold <= 0.0
    uniq = len(set(value))
    if uniq <= 1:
        return threshold <= 0.0
    if math.log2(uniq) < threshold:
        return False
    return _shannon_entropy(value) >= threshold


# Canonical public documentation specimen JWT payloads (jwt.io & RFC 7515 Appendix A.1).
_PUBLIC_DEMO_JWT_PAYLOADS = frozenset(
    {
        # jwt.io standard interactive debugger sample ("sub": "1234567890", "name": "John Doe")
        "eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiaWF0IjoxNTE2MjM5MDIyfQ",
        # RFC 7515 Appendix A.1 example ("iss": "joe", "exp": 1300819380)
        "eyJpc3MiOiJqb2UiLA0KICJleHAiOjEzMDA4MTkzODAsDQogImh0dHA6Ly9leGFtcGxlLmNvbS9pc19yb290Ijp0cnVlfQ",
    }
)

_PLACEHOLDER_LOOKAHEAD = (
    r"(?!"
    r"<"
    r"|YOUR[\s_-]"
    r"|REPLACE[\s_-]"
    r"|REDACTED\b"
    r"|PLACEHOLDER\b"
    r"|CHANGEME"
    r"|EXAMPLE"
    r"|DUMMY"
    r"|(?:true|false|null|none|undefined|required|optional|enabled|disabled)\b"
    r"|\*{3,}(?=['\"`\s,;)\]}#]|$)"
    r"|\$[A-Za-z_({]"
    r"|\{\{"
    r"|(?:/(?:etc|run|var|opt|usr|home|tmp|srv|mnt|root)|~/|\.\.?/)"
    r"|(?:https?|file|vault|op|arn|sha(?:1|256|384|512)):"
    r"|kubernetes\.io/"
    r"|(?:os\.environ|os\.getenv|process\.env)\b"
    r"|[A-Za-z0-9_.-]++\.(?:pem|key|crt|cer|pfx|p12|pub|ppk|asc|gpg|age|json|ya?ml|toml|ini|conf|cfg|env|txt|md)(?=['\"`\s,;)\]}#]|$)"
    r")"
)

# Lowercase RFC 1123 / kebab-case resource slugs (e.g. Kubernetes/Traefik/Compose
# `secret: ingress-mtls-ca`, `secret: 1password-connect-credentials`,
# `secret: tls-wildcard-20261114`, `secret: s3-backup-credentials`,
# `token: k8s-cluster-admin`, `secretKey: cloudflare-api-token`, or `namespace/name`)
# are resource identifiers rather than raw secret values. Requires at least one
# lowercase `[a-z]` and rejects hex UUIDs / 12+ char hex digest segments.
_K8S_SLUG_ATOM = (
    r"(?![0-9a-f]{12,}+(?=[-/]|['\"`\s,;)\]}#]|$))"
    r"(?>[a-z][a-z0-9]*+|[0-9]{1,4}+[a-z][a-z0-9]*+|[0-9]{1,8}+)"
)
_K8S_SLUG_SEGMENT = _K8S_SLUG_ATOM + r"(?:-" + _K8S_SLUG_ATOM + r")*+"
_RESOURCE_SLUG = (
    r"(?=[a-z0-9]*+[-/])"
    r"(?=[0-9/-]*+[a-z])"
    + _K8S_SLUG_SEGMENT
    + r"(?:/"
    + _K8S_SLUG_SEGMENT
    + r")?"
)
_RESOURCE_SLUG_LOOKAHEAD = (
    r"(?!(?-i:"
    + _RESOURCE_SLUG
    + r")(?=['\"`\s,;)\]}#]|$))"
)

# Pure snake_case or dotted code identifiers (e.g. `Client(api_key=settings_api_key_value)`
# or `connect(password=config.db_password)`) in unquoted assignments are variable references.
_SNAKE_OR_ATTR_IDENT_LOOKAHEAD = (
    r"(?!(?:"
    r"(?-i:[a-z]++[0-9]{0,3}+(?:_[a-z]++[0-9]{0,3}+)++)"
    r"|(?:[A-Za-z_][A-Za-z0-9_]*+(?:\.[A-Za-z_][A-Za-z0-9_]*+)++)"
    r")(?=$|\s|['\"`,;)\]}#]))"
)

# Multi-word prose or schema documentation inside quoted values (e.g.
# `{"password": "string (min 12 chars, argon2id hashed)"}` or
# `password: "configured via Vault dynamic secrets"`), while still catching
# space-separated passphrases such as `"correct horse battery staple"`.
_QUOTED_PROSE_LOOKAHEAD = (
    r"(?!(?=[^\r\n'\"`\s]*+\s)[^\r\n'\"`]*(?:"
    r"[(),;]"
    r"|\b(?:string|bool|boolean|int|integer|float|number|object|array"
    r"|required|optional|default|nullable|description|schema"
    r"|via|from|using|with|in|by|for|to|of|the|a|an|is|are|must|should|can|will|not|never"
    r"|stored|loaded|configured|managed|injected|mounted|fetched|retrieved|provided"
    r"|generated|rotated|hashed|encrypted|signed|see|refer"
    r"|env|environment|vault|keychain|kms|sops|systemd|pam"
    r"|chars|characters|bytes|bits|min|max)\b"
    r"))"
)

# Common 12+ character lowercase English prose words that may follow `--token <word>`
# in technical documentation sentences (e.g. `Flag --token authenticates requests`).
_CLI_LOWER_PROSE_LOOKAHEAD = (
    r"(?!(?:authenticat|authoriz|configur|document|specific|implement|automatic"
    r"|administrat|environment|placeholder|description|information|application"
    r"|connection|credential|certificate|verification|validation|permission"
    r"|invocation|organisation|organization|registration|generation|expiration"
    r"|interactiv|transparent|independent|correspond|recommend|unsupport)[a-z]*+\b)"
)

_KEY_LEFT_BOUNDARY = r"(?:(?<![A-Za-z0-9])|(?<=[a-z0-9])(?=(?-i:[A-Z])))"

_UNQUOTED_SECRET_VALUE = r"[A-Za-z0-9/+_~@!#$%^&*.-]{12,}+={0,2}+"
_UNQUOTED_STRICT_EQ_VALUE = (
    r"(?>"
    r"(?=[a-z]{0,11}+(?-i:[0-9A-Z/+_~@!#$%^&*.-]))"
    r"[A-Za-z0-9/+_~@!#$%^&*.-]{8,}+"
    r"|[A-Za-z0-9/+_~@!#$%^&*.-]{12,}+"
    r")={0,2}+"
)
_UNQUOTED_EQ_END = r"(?=$|\s|[#;,\)\]}'\"`])"
_UNQUOTED_COLON_END = r"(?=[ \t]*+(?:$|\r|\n|#|--|//|[,;)\]}'\"`]))"

_KEY_RIGHT_SEP = r"(?![A-Za-z0-9]|[-_]++[A-Za-z0-9])['\"`*_]*+[ \t]*+"


_UNQUOTED_MIN8_LOOKAHEAD = r"(?=[A-Za-z0-9/+_~@!#$%^&*.-]{8,})"
_UNQUOTED_MIN12_LOOKAHEAD = r"(?=[A-Za-z0-9/+_~@!#$%^&*.-]{12,})"


def _tier1_assign_tail(q_name: str) -> str:
    return (
        _KEY_RIGHT_SEP
        + r"(?:"
        + r"(?:=[ \t]*+|:[*_]{0,3}+[ \t]*+)(?!\x60[ \t])(?P<"
        + q_name
        + r">['\"`])(?=[^\r\n'\"`]{8,}+(?!(?<=[ \t])`)(?P="
        + q_name
        + r")(?!:(?:$|[ \t\r\n])))"
        + _PLACEHOLDER_LOOKAHEAD
        + _QUOTED_PROSE_LOOKAHEAD
        + r"[^\r\n'\"`]{8,}+(?P="
        + q_name
        + r")"
        + r"|"
        + r"=[ \t]*+"
        + _UNQUOTED_MIN8_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_STRICT_EQ_VALUE
        + _UNQUOTED_EQ_END
        + r"|"
        + r":[*_]{0,3}+[ \t]*+"
        + _UNQUOTED_MIN8_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_STRICT_EQ_VALUE
        + _UNQUOTED_COLON_END
        + r")"
    )


def _tier2_assign_tail(q_name: str) -> str:
    return (
        _KEY_RIGHT_SEP
        + r"(?:"
        + r"(?:=[ \t]*+|:[*_]{0,3}+[ \t]*+)(?!\x60[ \t])(?P<"
        + q_name
        + r">['\"`])(?=[^\r\n'\"`]{8,}+(?!(?<=[ \t])`)(?P="
        + q_name
        + r")(?!:(?:$|[ \t\r\n])))"
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + _QUOTED_PROSE_LOOKAHEAD
        + r"[^\r\n'\"`]{8,}+(?P="
        + q_name
        + r")"
        + r"|"
        + r"=[ \t]*+"
        + _UNQUOTED_MIN8_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_STRICT_EQ_VALUE
        + _UNQUOTED_EQ_END
        + r"|"
        + r":[*_]{0,3}+[ \t]*+"
        + _UNQUOTED_MIN8_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_STRICT_EQ_VALUE
        + _UNQUOTED_COLON_END
        + r")"
    )


def _tier3_assign_tail(q_name: str) -> str:
    return (
        _KEY_RIGHT_SEP
        + r"(?:"
        + r"(?:=[ \t]*+|:[*_]{0,3}+[ \t]*+)(?!\x60[ \t])(?P<"
        + q_name
        + r">['\"`])(?=[^\s'\"`]{8,}+(?P="
        + q_name
        + r")(?!:(?:$|[ \t\r\n])))"
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + r"[^\s'\"`]{8,}+(?P="
        + q_name
        + r")"
        + r"|"
        + r"=[ \t]*+"
        + _UNQUOTED_MIN12_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_SECRET_VALUE
        + _UNQUOTED_EQ_END
        + r"|"
        + r":[*_]{0,3}+[ \t]*+"
        + _UNQUOTED_MIN12_LOOKAHEAD
        + _PLACEHOLDER_LOOKAHEAD
        + _RESOURCE_SLUG_LOOKAHEAD
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + _UNQUOTED_SECRET_VALUE
        + _UNQUOTED_COLON_END
        + r")"
    )


# Key groups partitioned by validation tier so each tier's assignment tail is
# expanded only once (3 tails instead of 11). `_rule_matches_at_offsets()` runs
# anchored `.match()` at pre-filtered offsets, and Tier 2 (`secret_key`) precedes
# Tier 3 (`secret`) so `secret_key` always takes its stricter tier first.
_TIER1_CREDENTIAL_KEYS = (
    r"(?:a(?:ws[_-]?secret[_-]?access[_-]?key|zure[_-]?client[_-]?secret"
    r"|pi[_-]?key|pp[_-]?key|uth[_-]?token|ccess[_-]?(?:key|token))"
    r"|passw(?:ord|d)"
    r"|c(?:lient[_-]?secret|srf[_-]?token)"
    r"|b(?:earer|ot)[_-]?token"
    r"|s(?:ession[_-]?token|igning[_-]?secret)"
    r"|refresh[_-]?token"
    r"|webhook[_-]?secret)"
)
_TIER2_CREDENTIAL_KEYS = r"(?:pr(?:ivate|eshared)[_-]?key|secret[_-]?key)"
_TIER3_CREDENTIAL_KEYS = r"(?:secret|token)"

_CREDENTIAL_ASSIGNMENT = (
    r"(?:"
    + _TIER1_CREDENTIAL_KEYS
    + _tier1_assign_tail("q1")
    + r"|"
    + _TIER2_CREDENTIAL_KEYS
    + _tier2_assign_tail("q2")
    + r"|"
    + _TIER3_CREDENTIAL_KEYS
    + _tier3_assign_tail("q3")
    + r")"
)


def _yaml_multiline_tail(q_name: str, bs_name: str, ind_name: str, val_name: str, *, slug_exempt: bool, generic_len: bool) -> str:
    slug_la = _RESOURCE_SLUG_LOOKAHEAD if slug_exempt else ""
    unq_min_la = _UNQUOTED_MIN12_LOOKAHEAD if generic_len else _UNQUOTED_MIN8_LOOKAHEAD
    unq_val = _UNQUOTED_SECRET_VALUE if generic_len else _UNQUOTED_STRICT_EQ_VALUE
    q_fast_la = (
        r"(?=[^\s'\"`]{8,}+(?P=" + q_name + r")(?!:(?:$|[ \t\r\n])))"
        if generic_len
        else r"(?=[^\r\n'\"`]{8,}+(?!(?<=[ \t])`)(?P=" + q_name + r")(?!:(?:$|[ \t\r\n])))"
    )
    q_body = (
        r"[^\s'\"`]{8,}+"
        if generic_len
        else (_QUOTED_PROSE_LOOKAHEAD + r"[^\r\n'\"`]{8,}+")
    )
    return (
        _KEY_RIGHT_SEP
        + r":[*_]{0,3}+[ \t]*+"
        + r"(?P<"
        + bs_name
        + r">[|>](?:[-+]|\d++|[-+]\d++|\d++[-+])?)?[ \t]*+"
        + r"(?:#[^\r\n]*+)?\r?\n"
        + r"(?:[ \t]*+(?:#[^\r\n]*+)?\r?\n){0,3}+"
        + r"(?P<"
        + ind_name
        + r">[ \t]++)"
        + r"(?!#|-[ \t])"
        + r"(?P<"
        + val_name
        + r">"
        + r"(?!\x60[ \t])(?P<"
        + q_name
        + r">['\"`])"
        + q_fast_la
        + _PLACEHOLDER_LOOKAHEAD
        + slug_la
        + q_body
        + r"(?P="
        + q_name
        + r")"
        + r"|"
        + unq_min_la
        + _PLACEHOLDER_LOOKAHEAD
        + slug_la
        + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
        + unq_val
        + _UNQUOTED_COLON_END
        + r")"
    )


_YAML_MULTILINE_CREDENTIAL_ASSIGNMENT = (
    r"(?:"
    + _TIER1_CREDENTIAL_KEYS
    + _yaml_multiline_tail("yq1", "yb1", "yi1", "yv1", slug_exempt=False, generic_len=False)
    + r"|"
    + _TIER2_CREDENTIAL_KEYS
    + _yaml_multiline_tail("yq2", "yb2", "yi2", "yv2", slug_exempt=True, generic_len=False)
    + r"|"
    + _TIER3_CREDENTIAL_KEYS
    + _yaml_multiline_tail("yq3", "yb3", "yi3", "yv3", slug_exempt=True, generic_len=True)
    + r")"
)

_CLI_FLAG_ASSIGNMENT = (
    r"(?P<cli_flag>--(?:[a-z0-9]{1,32}+[-_]){0,6}(?:password|passwd|(?:api|app|secret|access|private|preshared)[-_]?key"
    r"|client[-_]?secret|access[-_]?token|auth[-_]?token"
    r"|bearer[-_]?token|csrf[-_]?token|token|secret))"
    r"(?:(?P<cli_eq>=)[ \t]*+|[ \t]++)"
    + r"(?:"
    + r"(?!\x60[ \t])(?P<q4>['\"`])(?=[^\r\n'\"`]{8,}+(?!(?<=[ \t])`)(?P=q4))"
    + _PLACEHOLDER_LOOKAHEAD
    + _RESOURCE_SLUG_LOOKAHEAD
    + _QUOTED_PROSE_LOOKAHEAD
    + r"[^\r\n'\"`]{8,}+(?P=q4)"
    + r"|"
    + r"(?!-)"
    + _UNQUOTED_MIN8_LOOKAHEAD
    + _PLACEHOLDER_LOOKAHEAD
    + _RESOURCE_SLUG_LOOKAHEAD
    + _SNAKE_OR_ATTR_IDENT_LOOKAHEAD
    + _CLI_LOWER_PROSE_LOOKAHEAD
    + _UNQUOTED_STRICT_EQ_VALUE
    + _UNQUOTED_EQ_END
    + r")"
)

_CURL_CMD_PATTERN = r"(?<![A-Za-z0-9_.-])curl\b"

_CURL_USER_AUTH = (
    r"(?:^|[ \t])(?:-u|--user)(?:=(?>[ \t]|\\\r?\n)*+|(?>[ \t]|\\\r?\n)++)['\"]?"
    r"[A-Za-z0-9_.@-]++:(?=[^\s'\"`:]{6,})"
    r"(?!<|\$|\{[A-Za-z0-9_.-]++\}|\{\{|\*{3,}(?=['\"`\s,;)\]}#]|$)|REDACTED\b|PLACEHOLDER\b"
    r"|YOUR[\s_-]|REPLACE[\s_-]|CHANGEME|EXAMPLE|DUMMY|password\b|pass\b)"
    r"[^\s'\"`:]{6,}+"
)

_MYSQL_CMD_PATTERN = (
    r"(?<![A-Za-z0-9_.-])(?:mysql(?:dump|admin|check|import|show)?|mariadb(?:-(?:dump|admin|check|import|show))?)\b"
)

_MYSQL_INLINE_PASSWORD = (
    r"(?:^|[ \t])(?-i:-p)(?:\\\r?\n)?(?:"
    r"(?P<mpq>['\"])(?=[^\r\n'\"`]{4,}+(?P=mpq))"
    + _PLACEHOLDER_LOOKAHEAD
    + r"(?!password\b|pass\b)[^\r\n'\"`]{4,}+(?P=mpq)"
    r"|"
    r"(?!['\"`\s-])(?=[^\s'\"`;#)&|]{4,})"
    + _PLACEHOLDER_LOOKAHEAD
    + r"(?!password\b|pass\b)[^\s'\"`;#)&|]{4,}+"
    r")"
)

_NETRC_CREDENTIALS = (
    r"(?<![A-Za-z0-9_.-])machine[ \t]++[A-Za-z0-9._-]++"
    r"(?:[ \t]++(?:login|account)[ \t]++[^\s#]++|[ \t]*+\r?\n[ \t]++(?:login|account)[ \t]++[^\s#\r\n]++)*+"
    r"(?:[ \t]++|[ \t]*+\r?\n[ \t]++)password[ \t]++"
    r"(?:"
    r"(?P<nq>['\"`])"
    + _PLACEHOLDER_LOOKAHEAD
    + r"(?!password\b|pass\b)[^\r\n'\"`]{4,}+(?P=nq)"
    r"|"
    r"(?!['\"`])"
    + _PLACEHOLDER_LOOKAHEAD
    + r"(?!password\b|pass\b)[^\s'\"`#;]{4,}+"
    r")"
)

_YAML_KEY_PREFIX_PATTERN = r"^(?P<indent>[ \t]*)(?:-[ \t]+)?['\"`*_]*[A-Za-z0-9_.-]*$"
_YAML_NESTED_KEY_PATTERN = (
    r"^(?:[*_]{0,3}(?P<nkq>['\"`])[A-Za-z0-9_./:-]+(?P=nkq)[*_]{0,3}|[*_]{0,3}[A-Za-z0-9_./-]+[*_]{0,3})[ \t]*:(?:[ \t]|$)"
)
_SAFE_BACKTICK_ALGO_PATTERN = (
    r"(?i)^(?:"
    r"argon2(?:i|d|id)?"
    r"|bcrypt(?:[-_][a-z0-9]+)?"
    r"|scrypt(?:[-_][a-z0-9]+)?"
    r"|pbkdf2(?:[-_][a-z0-9]+)?"
    r"|sha(?:1|224|256|384|512)(?:[-_][a-z0-9]+)?"
    r"|hmac[-_][a-z0-9_-]+"
    r"|aes[-_][0-9]{3}[-_][a-z0-9]+"
    r"|chacha20(?:[-_][a-z0-9]+)?"
    r"|ed25519|x25519|secp256[kr]1|ecdsa|rsa[-_][0-9]{3,4}"
    r"|[erhp]s(?:256|384|512)"
    r"|x(?:-[a-z]{2,16})+(?:-(?:1|2|128|256|384|512|v\d))?"
    r"|(?:proxy-|www-)?authenticat(?:e|ion)|authorization|set-cookie|httponly|samesite"
    r")$"
)
_SAFE_BACKTICK_CODE_REF_PATTERN = (
    r"^(?:"
    r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+"
    r"|--[a-z0-9][a-z0-9_-]*"
    r"|[A-Za-z_][A-Za-z0-9_.]*\([^\r\n]*\)"
    r")$"
)
_SAFE_BACKTICK_PROSE_IDENT_PATTERN = r"^[A-Za-z][A-Za-z0-9_.-]{7,23}$"
_TRAILING_PROSE_WORD_PATTERN = r"[ \t]+[A-Za-z]"

_YAML_VALIDATOR_RES: tuple[re.Pattern[str], re.Pattern[str]] | None = None
_SAFE_BACKTICK_RES: (
    tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]] | None
) = None


def _get_yaml_validator_res() -> tuple[re.Pattern[str], re.Pattern[str]]:
    global _YAML_VALIDATOR_RES
    cached = _YAML_VALIDATOR_RES
    if cached is None:
        cached = (
            re.compile(_YAML_KEY_PREFIX_PATTERN, re.ASCII | re.MULTILINE),
            re.compile(_YAML_NESTED_KEY_PATTERN, re.ASCII),
        )
        _YAML_VALIDATOR_RES = cached
    return cached


def _get_safe_backtick_res() -> tuple[
    re.Pattern[str], re.Pattern[str], re.Pattern[str], re.Pattern[str]
]:
    global _SAFE_BACKTICK_RES
    cached = _SAFE_BACKTICK_RES
    if cached is None:
        cached = (
            re.compile(_SAFE_BACKTICK_ALGO_PATTERN, re.ASCII),
            re.compile(_SAFE_BACKTICK_CODE_REF_PATTERN, re.ASCII),
            re.compile(_SAFE_BACKTICK_PROSE_IDENT_PATTERN, re.ASCII),
            re.compile(_TRAILING_PROSE_WORD_PATTERN, re.ASCII),
        )
        _SAFE_BACKTICK_RES = cached
    return cached


def _extract_scoped_secret(match: re.Match[str]) -> str:
    """Return the first non-None named capture group, or the full match string."""
    groupdict = match.groupdict()
    if "secret" in groupdict and groupdict["secret"] is not None:
        return groupdict["secret"]
    for val in groupdict.values():
        if val is not None:
            return val
    return match.group(0)


def _validate_azure_match(match: re.Match[str]) -> bool:
    gd = match.groupdict()
    acct = gd.get("az_acct")
    if acct is not None:
        return _entropy_at_least(acct, 3.0)
    sig = gd.get("az_sig")
    if sig is not None:
        start = match.start()
        if start > 0 and match.string[start - 1] in _TOKEN_WORD_CHARS:
            return False
        if not _entropy_at_least(sig, 3.3):
            return False
        # Bare hex digests without URL-encoding or Base64 padding/mixed-case are not SAS sigs.
        if re.fullmatch(r"[0-9a-fA-F]+", sig):
            return False
        return True
    ad_sec = gd.get("az_ad")
    if ad_sec is not None:
        return _entropy_at_least(ad_sec, 3.2)
    return False


def _validate_jwt_match(match: re.Match[str]) -> bool:
    payload = match.group("pay")
    sig = match.group("secret")
    if payload in _PUBLIC_DEMO_JWT_PAYLOADS:
        return False
    return _entropy_at_least(sig, 2.8)


def _validate_short_prefix_entropy(match: re.Match[str]) -> bool:
    """Enforce scoped Shannon entropy on short/ambiguous prefix sub-branches only."""
    gd = match.groupdict()
    for grp in ("sk_gen", "fw", "ntn_leg"):
        val = gd.get(grp)
        if val is not None:
            return _entropy_at_least(val, 2.8)
    return True


_TOKEN_WORD_CHARS = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-"
)


def _validate_discord_bot_token(match: re.Match[str]) -> bool:
    text = match.string
    start, end = match.span()
    if start > 0 and text[start - 1] in _TOKEN_WORD_CHARS:
        return False
    if end < len(text) and text[end] in _TOKEN_WORD_CHARS:
        return False
    seg_id = match.group("d_id")
    seg_hmac = match.group("secret")
    if not _entropy_at_least(seg_id, 3.0) or not _entropy_at_least(seg_hmac, 3.3):
        return False
    has_upper = any(ch.isupper() for ch in seg_hmac)
    has_lower = any(ch.islower() for ch in seg_hmac)
    has_digit = any(ch.isdigit() for ch in seg_hmac)
    return has_upper and has_lower and has_digit


def _check_keyword_left_boundary(text: str, kw_start: int) -> bool:
    if kw_start > 0:
        prev = text[kw_start - 1]
        if prev.isascii() and prev.isalnum():
            if not ((prev.islower() or prev.isdigit()) and text[kw_start].isupper()):
                return False
    return True


class _BacktickParityTracker:
    """Amortized O(1) same-line backtick parity tracker across sequential matches."""

    __slots__ = ("_text", "_line_start", "_pos", "_parity")

    def __init__(self, text: str) -> None:
        self._text = text
        self._line_start = 0
        self._pos = 0
        self._parity = 0

    def is_odd_before(self, q_pos: int) -> bool:
        text = self._text
        if q_pos < self._pos or q_pos < self._line_start:
            line_start = text.rfind("\n", 0, q_pos) + 1
            self._line_start = line_start
            self._pos = q_pos
            self._parity = text.count("`", line_start, q_pos) & 1
            return bool(self._parity)

        nl = text.rfind("\n", self._pos, q_pos)
        if nl != -1:
            line_start = nl + 1
            self._line_start = line_start
            self._parity = text.count("`", line_start, q_pos) & 1
        elif q_pos > self._pos:
            self._parity ^= text.count("`", self._pos, q_pos) & 1
        self._pos = q_pos
        return bool(self._parity)


def _is_safe_backtick_code_token(inner: str, text: str, match_end: int) -> bool:
    """Return True if a backtick-wrapped span is a safe code/algorithm/header identifier."""
    if not inner or inner[0] in " \t" or inner[-1] in " \t":
        return True
    algo_re, code_ref_re, prose_ident_re, trailing_word_re = _get_safe_backtick_res()
    if algo_re.match(inner) is not None:
        return True
    if code_ref_re.match(inner) is not None:
        return True
    if (
        trailing_word_re.match(text, match_end) is not None
        and prose_ident_re.match(inner) is not None
    ):
        digits = sum(ch.isdigit() for ch in inner)
        if digits == 0 or (digits <= 2 and (inner.islower() or inner.isupper())):
            return True
    return False


def _validate_assignment_match(match: re.Match[str]) -> bool:
    """Enforce word / snake_case / kebab-case / camelCase left boundary on keywords."""
    return _check_keyword_left_boundary(match.string, match.start())


def _indent_columns(ws: str) -> int:
    cols = 0
    for ch in ws:
        cols += 4 if ch == "\t" else 1
    return cols


def _validate_yaml_multiline_match(match: re.Match[str]) -> bool:
    """Validate indentation depth, left keyword boundary, and non-mapping value on 2-line YAML secrets."""
    text = match.string
    kw_start = match.start()
    if not _check_keyword_left_boundary(text, kw_start):
        return False

    yaml_key_prefix_re, yaml_nested_key_re = _get_yaml_validator_res()
    line1_start = text.rfind("\n", 0, kw_start) + 1
    m_pref = yaml_key_prefix_re.fullmatch(text, line1_start, kw_start)
    if m_pref is None:
        return False

    gd = match.groupdict()
    val_indent_str = next(
        (v for k, v in gd.items() if k.startswith("yi") and v is not None),
        "",
    )
    has_bs = any(k.startswith("yb") and v is not None for k, v in gd.items())

    base_indent = _indent_columns(m_pref.group("indent"))
    val_indent = _indent_columns(val_indent_str)
    if base_indent > 0 and val_indent <= base_indent:
        return False

    if not has_bs:
        val_start = next(
            (match.start(k) for k, v in gd.items() if k.startswith("yv") and v is not None),
            -1,
        )
        if val_start >= 0:
            line2_nl = text.find("\n", val_start)
            line2_end = len(text) if line2_nl == -1 else line2_nl
            if line2_end > val_start and text[line2_end - 1] == "\r":
                line2_end -= 1
            line2_trimmed = text[val_start:line2_end].rstrip(" \t")
            if yaml_nested_key_re.match(line2_trimmed):
                return False

    return True


def _validate_cli_flag_match(match: re.Match[str]) -> bool:
    """Enforce non-word left boundary before `--flag`."""
    fl_start = match.start("cli_flag")
    if fl_start > 0 and match.string[fl_start - 1] in _TOKEN_WORD_CHARS:
        return False
    return True


class _SecretRule:
    """Lazy-compiled Zero-Secrets detection rule."""

    __slots__ = (
        "name",
        "pattern_source",
        "flags",
        "keywords",
        "all_keywords",
        "cs_keywords",
        "min_entropy",
        "validator",
        "require_assignment_sep",
        "only_colon_sep",
        "shell_cmd_source",
        "shell_cmd_flags",
        "quote_groups",
        "min_text_len",
        "_compiled_pattern",
        "_compiled_shell_cmd",
    )

    def __init__(
        self,
        *,
        name: str,
        pattern_source: str,
        flags: int = re.ASCII,
        keywords: tuple[str, ...] = (),
        all_keywords: tuple[str, ...] = (),
        cs_keywords: tuple[str, ...] = (),
        min_entropy: float = 0.0,
        validator: Callable[[re.Match[str]], bool] | None = None,
        require_assignment_sep: bool = False,
        only_colon_sep: bool = False,
        shell_cmd_source: str | None = None,
        shell_cmd_flags: int = re.IGNORECASE | re.ASCII,
        quote_groups: tuple[str, ...] = (),
        min_text_len: int = 0,
    ) -> None:
        self.name = name
        self.pattern_source = pattern_source
        self.flags = flags
        self.keywords = keywords
        self.all_keywords = all_keywords
        self.cs_keywords = cs_keywords
        self.min_entropy = min_entropy
        self.validator = validator
        self.require_assignment_sep = require_assignment_sep
        self.only_colon_sep = only_colon_sep
        self.shell_cmd_source = shell_cmd_source
        self.shell_cmd_flags = shell_cmd_flags
        self.quote_groups = quote_groups
        self.min_text_len = min_text_len
        self._compiled_pattern: re.Pattern[str] | None = None
        self._compiled_shell_cmd: re.Pattern[str] | None = None

    @property
    def is_compiled(self) -> bool:
        """Return True iff the main rule regex has been compiled."""
        return self._compiled_pattern is not None

    @property
    def pattern(self) -> re.Pattern[str]:
        """Compile and cache the rule's regex on first use."""
        compiled = self._compiled_pattern
        if compiled is None:
            compiled = re.compile(self.pattern_source, self.flags)
            self._compiled_pattern = compiled
        return compiled

    @property
    def shell_cmd_pattern(self) -> re.Pattern[str] | None:
        """Compile and cache the optional shell-command locator regex on first use."""
        if self.shell_cmd_source is None:
            return None
        compiled = self._compiled_shell_cmd
        if compiled is None:
            compiled = re.compile(self.shell_cmd_source, self.shell_cmd_flags)
            self._compiled_shell_cmd = compiled
        return compiled

    def __repr__(self) -> str:
        return f"_SecretRule(name={self.name!r}, compiled={self._compiled_pattern is not None})"


_ASSIGNMENT_KEYWORDS = ("password", "passwd", "secret", "token", "key")
_KEY_QUALIFIER_PREFIXES = ("api", "access", "app", "secret", "private", "preshared")

_SECRET_RULES: tuple[_SecretRule, ...] = (
    _SecretRule(
        name="Private Key Block",
        keywords=("-----begin", "putty-user-key-file-"),
        pattern_source=(
            r"(?:-----BEGIN[ \t]++(?:(?!PRIVATE[ \t]++KEY)[A-Z0-9_]{1,24}+[ \t]++){0,5}+"
            r"PRIVATE[ \t]++KEY(?:[ \t]++BLOCK)?-----"
            r"|^[ \t]*+PuTTY-User-Key-File-[23]:[ \t]*+\S++)"
        ),
        flags=re.ASCII | re.MULTILINE,
    ),
    _SecretRule(
        name="Age Secret Key",
        keywords=("age-secret-key-",),
        pattern_source=(
            r"(?i)\bAGE-SECRET-KEY-(?:PQ-)?1"
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            r"(?P<secret>[A-Z0-9]{16,}+)\b"
        ),
    ),
    _SecretRule(
        name="WireGuard Private Key",
        keywords=("privatekey", "presharedkey"),
        min_entropy=2.8,
        pattern_source=(
            r"(?i)\b(?:PrivateKey|PresharedKey)['\"`*_]*+[ \t]*+=[ \t]*+['\"`]?"
            r"(?!<|\$|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|\*{3,}(?=['\"`\s#;]|$))"
            r"(?P<secret>[A-Za-z0-9+/]{42,43}+={1,2}+)(?=['\"`\s#;]|$)"
        ),
    ),
    _SecretRule(
        name="AWS Access Key ID",
        cs_keywords=("AKIA", "ASIA", "ABIA", "ACCA", "A3T", "ABSK"),
        pattern_source=(
            r"\b(?:(?P<aws_id>(?:AKIA|ASIA|ABIA|ACCA|A3T[A-Z0-9])"
            r"(?!YOUR_|REPLACE_|REDACTED|X{8,}|0{12,})[0-9A-Z]{16})"
            r"|(?P<aws_bedrock>ABSK(?!0{12,}|X{8,})[A-Za-z0-9+/]{80,}+={0,2}+))(?![A-Za-z0-9_])"
        ),
    ),
    _SecretRule(
        name="Google Cloud / OAuth Secret",
        cs_keywords=("AIza", "GOCSPX-", "ya29."),
        pattern_source=(
            r"\b(?:AIza(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<gcp_api>[0-9A-Za-z_-]{35})(?![0-9A-Za-z_-])"
            r"|GOCSPX-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<gcp_oauth>[A-Za-z0-9_-]{28})(?![A-Za-z0-9_-])"
            r"|ya29\.(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<gcp_tok>[0-9A-Za-z_-]{30,}+))"
        ),
    ),
    _SecretRule(
        name="Azure Storage / SAS / AD Secret",
        keywords=("accountkey",),
        validator=_validate_azure_match,
        pattern_source=(
            r"(?i)\bAccountKey[ \t]*+=[ \t]*+"
            r"(?!<|\$|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|\*{3,}(?=[;\s'\"`]|$))"
            r"(?P<az_acct>[A-Za-z0-9+/]{32,100}+={0,2}+)(?=[;\s'\"`]|$)"
        ),
    ),
    _SecretRule(
        name="Azure Storage / SAS / AD Secret",
        keywords=("sig=",),
        validator=_validate_azure_match,
        pattern_source=(
            r"(?i)sig="
            r"(?!<|\$|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|\*{3,}(?=[&\s'\"`;]|$))"
            r"(?P<az_sig>[A-Za-z0-9%+/_-]{32,}+={0,2}+)(?=[&\s'\"`;]|$)"
        ),
    ),
    _SecretRule(
        name="Azure Storage / SAS / AD Secret",
        cs_keywords=("Q~",),
        validator=_validate_azure_match,
        pattern_source=(
            r"(?<![A-Za-z0-9_~.-])(?P<az_ad>[A-Za-z0-9_~.]{3}\dQ~[A-Za-z0-9_~.-]{31,34}+)(?![A-Za-z0-9_~.-])"
        ),
    ),
    _SecretRule(
        name="Presigned Cloud URL Signature",
        keywords=("x-goog-signature=", "x-amz-signature="),
        min_entropy=3.0,
        pattern_source=(
            r"(?i)(?:[?&]|(?<![A-Za-z0-9_-]))X-(?:Goog|Amz)-Signature="
            r"(?!<|\$|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|\*{3,}(?=[&\s'\"`;]|$)|0{12,}|X{8,})"
            r"(?P<secret>[A-Za-z0-9%+/_=-]{32,}+)(?=[&\s'\"`;]|$)"
        ),
    ),
    _SecretRule(
        name="Cloudflare Origin CA / Tunnel Token",
        keywords=("v1.0-", "eyjhijoi"),
        pattern_source=(
            r"\b(?:v1\.0-(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<cf_ca>[a-fA-F0-9]{24}-[a-fA-F0-9]{40,}+)\b"
            r"|(?P<cf_tun>eyJhIjoi(?!0{12,}|X{8,})[A-Za-z0-9+/=_-]{40,}+))"
        ),
    ),
    _SecretRule(
        name="Tailscale Auth / API Key",
        keywords=("tskey-",),
        pattern_source=(
            r"\btskey-(?:auth|api|client|scim|oauth|webhook)-"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER)[A-Za-z0-9_]++-"
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<secret>[A-Za-z0-9_-]{12,}+)"
        ),
    ),
    _SecretRule(
        name="DigitalOcean Access Token",
        keywords=("dop_v1_", "doo_v1_", "dor_v1_"),
        pattern_source=(
            r"(?i)\bdo[por]_v1_(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<secret>[a-f0-9]{40,64}+)\b"
        ),
    ),
    _SecretRule(
        name="HashiCorp Vault / Terraform / Pulumi Token",
        keywords=("hvs.", "hvb.", "hvr.", "atlasv1.", "pul-"),
        pattern_source=(
            r"\b(?:hv[sbr]\.(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<hv>[A-Za-z0-9_-]{24,}+)"
            r"|(?:[A-Za-z0-9]{14}\.)?atlasv1\.(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<tf>[A-Za-z0-9_-]{24,}+)"
            r"|pul-(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<pul>[a-fA-F0-9]{32,48}+)(?![A-Za-z0-9_]))"
        ),
    ),
    _SecretRule(
        name="Proxmox API Token",
        keywords=("!",),
        cs_keywords=("@",),
        min_entropy=2.5,
        pattern_source=(
            r"(?:\bPVEAPIToken[ \t]*+=[ \t]*+(?!<|\$|YOUR_|REPLACE_|REDACTED)"
            r"[A-Za-z0-9._-]++@[A-Za-z0-9._-]++![A-Za-z0-9._-]++[ \t]*+[:=][ \t]*+"
            r"(?!<|\$|YOUR_|REPLACE_|REDACTED|0{8}-)(?P<pve1>[0-9a-fA-F-]{16,}+)"
            r"|(?<![A-Za-z0-9._-])[A-Za-z0-9._-]++@[A-Za-z0-9._-]++![A-Za-z0-9._-]++="
            r"(?!00000000-0000-0000-0000-000000000000)"
            r"(?P<pve2>[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})\b)"
        ),
    ),
    _SecretRule(
        name="GitHub Personal/App Token",
        cs_keywords=("ghp_", "gho_", "ghu_", "ghs_", "ghr_", "github_pat_"),
        pattern_source=(
            r"\b(?:gh[pousr]_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<gh1>[A-Za-z0-9_]{30,}+)"
            r"|github_pat_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<gh2>[A-Za-z0-9_]{22,}+))"
        ),
    ),
    _SecretRule(
        name="GitLab Token",
        cs_keywords=(
            "glpat-",
            "glptt-",
            "glrt-",
            "gldt-",
            "glsoat-",
            "glcbt-",
            "gloas-",
            "glagent-",
            "glimt-",
            "glffct-",
            "glft-",
            "GR1348941",
        ),
        pattern_source=(
            r"\b(?:gl(?:pat|ptt|rt|dt|soat|cbt|oas|agent|imt|ffct|ft)-"
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?P<gl1>[A-Za-z0-9_-]++(?:\.[A-Za-z0-9_-]++)*+)"
            r"|GR1348941(?!X{8,}|0{12,})(?P<gl2>[A-Za-z0-9_-]{20,}+))"
        ),
        validator=lambda m: m.group("gl1") is None or len(m.group("gl1")) >= 16,
    ),
    _SecretRule(
        name="Anthropic API Key",
        cs_keywords=("sk-ant-",),
        pattern_source=(
            r"\bsk-ant-(?:(?:api|admin|oat|sid)\d++-)?"
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?P<secret>[A-Za-z0-9_-]{20,}+)"
        ),
    ),
    _SecretRule(
        name="OpenAI / OpenRouter API Key",
        cs_keywords=("sk-",),
        validator=_validate_short_prefix_entropy,
        pattern_source=(
            r"\b(?:sk-or-v1-(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<or_key>[a-fA-F0-9]{32,64}+)(?![A-Za-z0-9_])"
            r"|sk-(?:proj|svcacct|admin|None)-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<oai_proj>[A-Za-z0-9_-]{20,}+)"
            r"|sk-(?P<oai_legacy>[A-Za-z0-9]{16,}T3BlbkFJ[A-Za-z0-9_-]{16,}+)"
            r"|sk-(?!ant-|or-v1-|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            r"(?=[a-z]*+[0-9A-Z])(?P<sk_gen>[A-Za-z0-9]{20,}+)(?![A-Za-z0-9_-]))"
        ),
    ),
    _SecretRule(
        name="Hugging Face Access Token",
        cs_keywords=("hf_", "api_org_"),
        pattern_source=(
            r"\b(?:hf|api_org)_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            r"(?P<secret>[A-Za-z0-9]{20,}+)(?![A-Za-z0-9_])"
        ),
    ),
    _SecretRule(
        name="AI / LLM Provider API Key",
        cs_keywords=("gsk_", "pplx-", "xai-", "r8_", "fw_", "tvly-", "fc-"),
        validator=_validate_short_prefix_entropy,
        pattern_source=(
            r"\b(?:gsk_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<groq>[A-Za-z0-9]{24,}+)(?![A-Za-z0-9_])"
            r"|pplx-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<pplx>[A-Za-z0-9]{24,}+)(?![A-Za-z0-9_])"
            r"|xai-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<xai>[A-Za-z0-9_]{24,}+)"
            r"|r8_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<rep>[A-Za-z0-9_-]{24,}+)"
            r"|fw_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?=[A-Za-z]*+[0-9])(?P<fw>[A-Za-z0-9]{24,}+)(?![A-Za-z0-9_])"
            r"|tvly-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?P<tvly>[A-Za-z0-9_-]{20,}+)"
            r"|fc-(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<fc>[a-fA-F0-9]{32,64}+)(?![A-Za-z0-9_-]))"
        ),
    ),
    _SecretRule(
        name="Package Registry Token",
        cs_keywords=("npm_", "pypi-", "dckr_pat_", "dckr_oat_", "rubygems_"),
        pattern_source=(
            r"\b(?:npm_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<npm>[A-Za-z0-9]{30,}+)(?![A-Za-z0-9_])"
            r"|pypi-(?:AgEIcHlwaS5vcmc(?!X{8,}|0{12,})(?P<pypi1>[A-Za-z0-9_-]{16,}+)|"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<pypi2>[A-Za-z0-9_-]{24,}+))"
            r"|dckr_[po]at_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<dckr>[A-Za-z0-9_-]{20,}+)"
            r"|rubygems_(?!YOUR_|REPLACE_|REDACTED|0{12,})(?P<gem>[a-fA-F0-9]{48})(?![A-Za-z0-9_]))"
        ),
    ),
    _SecretRule(
        name="Slack Token / Webhook",
        keywords=("xox", "xapp-", "hooks.slack.com/"),
        pattern_source=(
            r"(?:https?://hooks\.slack\.com/(?:services|workflows|triggers)/"
            r"[A-Za-z0-9]{4,20}+/[A-Za-z0-9]{4,20}+/"
            r"(?!<|\$|\{\{|(?i:YOUR[\s_-]|REPLACE[\s_-]|REDACTED|EXAMPLE|PLACEHOLDER|CHANGEME|DUMMY)"
            r"|\*{3,}(?=['\"`\s,;)\]}#]|$)|[Xx]{6,}|0{8,})(?P<sl_wh>[A-Za-z0-9_-]{10,}+)"
            r"|\b(?:xoxe\.xox[bp]-\d++-(?!X{8,}|0{12,})(?P<sl_cfg>[A-Za-z0-9-]{20,}+)"
            r"|xox[baprseos]-(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            + _RESOURCE_SLUG_LOOKAHEAD
            + r"(?P<sl_tok>[0-9A-Za-z-]{15,}+)"
            r"|xapp-\d++-[A-Z0-9]++-\d++-(?!X{8,}|0{12,})(?P<sl_app>[a-zA-Z0-9]{16,}+)(?![A-Za-z0-9_])))"
        ),
    ),
    _SecretRule(
        name="Telegram Bot Token",
        cs_keywords=(":A",),
        pattern_source=(
            r"(?<!#conv:)\b\d{8,12}:(?P<secret>A(?!YOUR_|REPLACE_|REDACTED|X{8,}|0{12,})[A-Za-z0-9_-]{32,36}+)(?![A-Za-z0-9_-])"
        ),
    ),
    _SecretRule(
        name="Discord Webhook URL",
        keywords=("discord.com/api", "discordapp.com/api"),
        pattern_source=(
            r"https?://(?:(?:ptb|canary)\.)?discord(?:app)?\.com/api(?:/v\d++)?/webhooks/\d++/"
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|<|\$|\*{3,}(?=['\"`\s,;)\]}#]|$)|X{8,}|0{12,})(?P<secret>[A-Za-z0-9_-]{50,}+)"
        ),
    ),
    _SecretRule(
        name="Discord Bot Token",
        cs_keywords=(".",),
        min_text_len=58,
        validator=_validate_discord_bot_token,
        pattern_source=(
            r"(?<![A-Za-z0-9_-])(?P<d_id>[MNOPQRSTUVWXYZ][A-Za-z0-9]{22,28}+)\."
            r"(?P<d_ts>[A-Za-z0-9_-]{6})\."
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER)(?P<secret>[A-Za-z0-9_-]{27,40}+)"
        ),
    ),
    _SecretRule(
        name="Signed JWT Token",
        cs_keywords=("eyJ",),
        validator=_validate_jwt_match,
        pattern_source=(
            r"\b(?P<hdr>eyJ[A-Za-z0-9_-]{10,}+)\."
            r"(?P<pay>eyJ[A-Za-z0-9_-]{10,}+)\."
            r"(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER)(?P<secret>[A-Za-z0-9_-]{16,}+)(?![A-Za-z0-9_-])"
        ),
    ),
    _SecretRule(
        name="Stripe API / Webhook Secret",
        cs_keywords=(
            "sk_live_",
            "sk_test_",
            "sk_prod_",
            "rk_live_",
            "rk_test_",
            "rk_prod_",
            "whsec_",
        ),
        pattern_source=(
            r"\b(?:(?:sk|rk)_(?:live|test|prod)_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<st1>[A-Za-z0-9]{16,}+)"
            r"|whsec_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<st2>[A-Za-z0-9]{16,}+))(?![A-Za-z0-9_])"
        ),
    ),
    _SecretRule(
        name="SaaS API Token",
        cs_keywords=("SG.", "lin_api_", "ntn_", "secret_"),
        validator=_validate_short_prefix_entropy,
        pattern_source=(
            r"\b(?:SG\.(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})[A-Za-z0-9_-]{16,}+\.(?P<sg>[A-Za-z0-9_-]{30,}+)"
            r"|lin_api_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<lin>[A-Za-z0-9]{32,}+)(?![A-Za-z0-9_])"
            r"|ntn_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<ntn>[A-Za-z0-9]{36,}+)(?![A-Za-z0-9_])"
            r"|secret_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})"
            r"(?=[a-z0-9]*+[A-Z])(?=[A-Z0-9]*+[a-z])(?=[A-Za-z]*+[0-9])(?P<ntn_leg>[A-Za-z0-9]{43})(?![A-Za-z0-9_]))"
        ),
    ),
    _SecretRule(
        name="Observability API Token",
        keywords=("glsa_", "glc_", "eyjrijoi", "gljrijoi", "sntrys_", "sntryu_", "dd_api_key", "dd-api-key", "dd_app", "dd-app", "datadog"),
        pattern_source=(
            r"(?:\b(?:glsa_(?!YOUR_|REPLACE_|REDACTED|X{8,}|0{12,})(?P<glsa>[A-Za-z0-9_]{28,}+)"
            r"|glc_(?!YOUR_|REPLACE_|REDACTED|X{8,}|0{12,})(?P<glc>[A-Za-z0-9+/=_-]{28,}+)"
            r"|(?P<gl_leg>(?:eyJrIjoi|glJrIjoi)(?!X{8,}|0{12,})[A-Za-z0-9+/=_-]{40,}+)"
            r"|sntry[su]_(?!YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|X{8,}|0{12,})(?P<sntry>[A-Za-z0-9+/=_-]{28,}+))"
            r"|(?i:\b(?:dd[-_](?:api|app(?:lication)?)[-_]key|datadog[-_](?:api[-_]?key|app(?:lication)?[-_]?key|token))"
            r"['\"`*_]*+[ \t]*+[:=][ \t]*+['\"`]?(?!<|\$|YOUR_|REPLACE_|REDACTED|EXAMPLE|PLACEHOLDER|\*{3,}(?=['\"`\s,;)\]}#]|$)|0{12,})(?P<dd>[a-f0-9]{32,40}+)(?![a-f0-9])))"
        ),
    ),
    _SecretRule(
        name="Credential URI",
        keywords=("://",),
        cs_keywords=("@",),
        pattern_source=(
            r"(?<![A-Za-z0-9+.-])[A-Za-z][A-Za-z0-9+.-]{1,24}+://"
            r"[^/\s?#@:'\"`<>]*+:"
            r"(?!<|\$|\{[A-Za-z0-9_.-]++\}@|\{\{|(?i:REDACTED|PLACEHOLDER|CHANGEME|EXAMPLE|DUMMY)\b"
            r"|(?i:YOUR|REPLACE)[\s_-]|\*{3,}(?=@))"
            r"[^/\s?#@'\"`<>]{3,}+@"
            r"[A-Za-z0-9._\[\]-]++"
        ),
    ),
    _SecretRule(
        name="Credential URI",
        keywords=("@tcp(",),
        cs_keywords=("@",),
        pattern_source=(
            r"(?<![A-Za-z0-9_.:/-])[A-Za-z0-9_.-]++:"
            r"(?!<|\$|\{[A-Za-z0-9_.-]++\}@|\{\{|(?i:REDACTED|PLACEHOLDER|CHANGEME|EXAMPLE|DUMMY)\b"
            r"|(?i:YOUR|REPLACE)[\s_-]|\*{3,}(?=@))"
            r"[^/\s?#@,;'\"`<>()]{3,}+@tcp\([A-Za-z0-9._\[\]:-]++\)"
        ),
    ),
    _SecretRule(
        name="Authorization Header",
        keywords=("authorization",),
        pattern_source=(
            r"(?i)\bauthorization['\"`*_]*+[ \t]*+:['\"`*_]*+[ \t]*+['\"`]?"
            r"(?:bearer|basic|token|apikey|api-key|digest)[ \t]++"
            + _PLACEHOLDER_LOOKAHEAD
            + r"[A-Za-z0-9._~+/=-]{8,}+"
        ),
    ),
    _SecretRule(
        name="Hardcoded Secret/Password Assignment",
        keywords=_ASSIGNMENT_KEYWORDS,
        cs_keywords=("=", ":"),
        validator=_validate_assignment_match,
        require_assignment_sep=True,
        quote_groups=("q1", "q2", "q3"),
        pattern_source=_CREDENTIAL_ASSIGNMENT,
        flags=re.IGNORECASE | re.ASCII,
    ),
    _SecretRule(
        name="Hardcoded Secret/Password Assignment",
        keywords=_ASSIGNMENT_KEYWORDS,
        cs_keywords=(":", "\n"),
        validator=_validate_yaml_multiline_match,
        require_assignment_sep=True,
        only_colon_sep=True,
        quote_groups=("yq1", "yq2", "yq3"),
        pattern_source=_YAML_MULTILINE_CREDENTIAL_ASSIGNMENT,
        flags=re.IGNORECASE | re.ASCII,
    ),
    _SecretRule(
        name="CLI Secret Flag",
        keywords=_ASSIGNMENT_KEYWORDS,
        cs_keywords=("--",),
        validator=_validate_cli_flag_match,
        quote_groups=("q4",),
        pattern_source=_CLI_FLAG_ASSIGNMENT,
        flags=re.IGNORECASE | re.ASCII,
    ),
    _SecretRule(
        name="cURL Inline Credentials",
        keywords=("curl",),
        cs_keywords=("-u", "--user"),
        shell_cmd_source=_CURL_CMD_PATTERN,
        shell_cmd_flags=re.IGNORECASE | re.ASCII,
        pattern_source=_CURL_USER_AUTH,
        flags=re.IGNORECASE | re.ASCII | re.MULTILINE,
    ),
    _SecretRule(
        name="MySQL CLI Inline Password",
        keywords=("mysql", "mariadb"),
        cs_keywords=("-p",),
        shell_cmd_source=_MYSQL_CMD_PATTERN,
        shell_cmd_flags=re.IGNORECASE | re.ASCII,
        pattern_source=_MYSQL_INLINE_PASSWORD,
        flags=re.IGNORECASE | re.ASCII | re.MULTILINE,
    ),
    _SecretRule(
        name="Netrc Credentials",
        all_keywords=("machine", "password"),
        quote_groups=("nq",),
        pattern_source=_NETRC_CREDENTIALS,
        flags=re.IGNORECASE | re.ASCII,
    ),
)


class _LazySecretPatterns(Sequence[tuple[str, re.Pattern[str]]]):
    """Read-only sequence view of `(rule.name, rule.pattern)` compiling regexes on demand."""

    __slots__ = ("_rules",)

    def __init__(self, rules: tuple[_SecretRule, ...]) -> None:
        self._rules = rules

    def __len__(self) -> int:
        return len(self._rules)

    def __getitem__(
        self, index: int | slice
    ) -> tuple[str, re.Pattern[str]] | list[tuple[str, re.Pattern[str]]]:
        if isinstance(index, slice):
            return [(rule.name, rule.pattern) for rule in self._rules[index]]
        rule = self._rules[index]
        return (rule.name, rule.pattern)

    def __repr__(self) -> str:
        return f"_LazySecretPatterns({len(self._rules)} rules)"


SECRET_PATTERNS: Sequence[tuple[str, re.Pattern[str]]] = _LazySecretPatterns(_SECRET_RULES)


def _contains_any(haystack: str, needles: tuple[str, ...]) -> bool:
    for needle in needles:
        if needle in haystack:
            return True
    return False


def _contains_all(haystack: str, needles: tuple[str, ...]) -> bool:
    for needle in needles:
        if needle not in haystack:
            return False
    return True


_KEY_PREF_BY_LAST_CHAR: dict[str, tuple[str, ...]] = {
    "i": ("api",),
    "p": ("app",),
    "t": ("secret",),
    "e": ("private",),
    "d": ("preshared",),
    "s": (
        "aws_secret_access",
        "aws-secret-access",
        "aws_secret-access",
        "aws-secret_access",
        "awssecret_access",
        "aws_secretaccess",
        "awssecret-access",
        "aws-secretaccess",
        "awssecretaccess",
        "access",
    ),
}

_OTHER_PREF_BY_KW_AND_LAST: dict[str, dict[str, tuple[str, ...]]] = {
    "password": {},
    "passwd": {},
    "token": {
        "s": ("access",),
        "h": ("auth", "refresh"),
        "r": ("bearer",),
        "n": ("session",),
        "f": ("csrf",),
        "t": ("bot",),
    },
    "secret": {
        "t": ("azure_client", "azure-client", "azureclient", "client"),
        "k": ("webhook",),
        "g": ("signing",),
    },
}


def _has_inline_value_head(
    text_lower: str,
    vpos: int,
    text_len: int,
    raw_text: str | None = None,
) -> bool:
    if vpos + 8 > text_len:
        return False
    vch = text_lower[vpos]
    if vch == "<" or (vch == "r" and text_lower.startswith("redacted", vpos)):
        return False
    if vch in "'\"`":
        if vpos + 10 > text_len:
            return False
        next_ch = text_lower[vpos + 1]
        if next_ch == "<":
            return False
        if vch == "`":
            if next_ch in " \t":
                return False
            if raw_text is not None:
                close_bt = raw_text.find("`", vpos + 1, min(text_len, vpos + 66))
                if close_bt != -1:
                    inner_len = close_bt - (vpos + 1)
                    if inner_len < 8:
                        return False
                    if _is_safe_backtick_code_token(
                        raw_text[vpos + 1 : close_bt], raw_text, close_bt + 1
                    ):
                        return False
        return True
    chunk = text_lower[vpos : vpos + 8]
    if " " in chunk or "\n" in chunk or "\t" in chunk or "\r" in chunk:
        return False
    if raw_text is not None:
        # Unquoted 8..11-char pure `[a-z]` words before whitespace/EOF cannot match any tier.
        tail = raw_text[vpos : min(text_len, vpos + 12)]
        ws_idx = -1
        for i in range(8, len(tail)):
            if tail[i] in " \t\r\n":
                ws_idx = i
                break
        if ws_idx != -1 or len(tail) < 12:
            word = tail[:ws_idx] if ws_idx != -1 else tail
            if word.isascii() and word.isalpha() and word.islower():
                return False
    return True


def _collect_assignment_offsets(
    text_lower: str,
    raw_text: str | None = None,
) -> tuple[list[int], list[int]]:
    """Return `(inline_offsets, colon_offsets)` in `text_lower` for Rules #32 and #33."""
    text_len = len(text_lower)
    inline_starts: set[int] = set()
    colon_starts: set[int] = set()
    find = text_lower.find
    for kw in _ASSIGNMENT_KEYWORDS:
        kw_len = len(kw)
        is_key = kw == "key"
        pref_map = _KEY_PREF_BY_LAST_CHAR if is_key else _OTHER_PREF_BY_KW_AND_LAST[kw]
        pos = find(kw)
        while pos != -1:
            if (
                pos >= 2
                and text_lower[pos - 1] == "-"
                and text_lower[pos - 2] == "-"
                and (pos == 2 or text_lower[pos - 3] not in _TOKEN_WORD_CHARS)
            ):
                pos = find(kw, pos + kw_len)
                continue
            idx = pos + kw_len
            if idx < text_len:
                sep = text_lower[idx]
                if sep != ":" and sep != "=" and sep in " \t'\"`*_":
                    idx += 1
                    while idx < text_len and text_lower[idx] in " \t'\"`*_":
                        idx += 1
                    sep = text_lower[idx] if idx < text_len else ""
                if sep == ":" or sep == "=":
                    p1 = idx + 1
                    vpos1 = p1
                    while vpos1 < text_len and text_lower[vpos1] in " \t":
                        vpos1 += 1
                    can_inline = _has_inline_value_head(text_lower, vpos1, text_len, raw_text)
                    if (
                        can_inline
                        and text_lower[vpos1] == "`"
                        and "`" not in text_lower[pos:idx]
                        and (
                            (pos > 0 and text_lower[pos - 1] == "`")
                            or (pos >= 3 and text_lower[pos - 3 : pos] == "`--")
                        )
                    ):
                        can_inline = False
                    can_yaml = sep == ":" and vpos1 < text_len and text_lower[vpos1] in "\r\n|>#"

                    if (
                        sep == ":"
                        and p1 < text_len
                        and text_lower[p1] in "*_"
                        and (not can_inline or not can_yaml)
                    ):
                        p2 = p1
                        md_limit = min(text_len, p1 + 3)
                        while p2 < md_limit and text_lower[p2] in "*_":
                            p2 += 1
                        if p2 > p1:
                            vpos2 = p2
                            while vpos2 < text_len and text_lower[vpos2] in " \t":
                                vpos2 += 1
                            if not can_inline:
                                can_inline = _has_inline_value_head(
                                    text_lower, vpos2, text_len, raw_text
                                )
                            if not can_yaml and vpos2 < text_len and text_lower[vpos2] in "\r\n|>#":
                                can_yaml = True

                    if can_inline or can_yaml:
                        sep_end = pos
                        if sep_end > 0 and text_lower[sep_end - 1] in "_-":
                            sep_end -= 1
                        if sep_end > 0 and pref_map:
                            prefs = pref_map.get(text_lower[sep_end - 1])
                            if prefs:
                                for pref in prefs:
                                    p_start = sep_end - len(pref)
                                    if p_start >= 0 and text_lower.startswith(pref, p_start):
                                        if can_inline:
                                            inline_starts.add(p_start)
                                        if can_yaml:
                                            colon_starts.add(p_start)
                        if not is_key:
                            # Keep `pos` in case a compound prefix had an invalid left boundary
                            # while inner `secret` / `token` has a camelCase or separator boundary.
                            if can_inline:
                                inline_starts.add(pos)
                            if can_yaml:
                                colon_starts.add(pos)
            pos = find(kw, pos + kw_len)
    return sorted(inline_starts), sorted(colon_starts)


def _collect_assignment_start_offsets(text_lower: str) -> list[int]:
    """Return candidate start offsets in `text_lower` for inline or multiline assignments."""
    inline_offsets, colon_offsets = _collect_assignment_offsets(text_lower)
    if not colon_offsets:
        return inline_offsets
    if not inline_offsets:
        return colon_offsets
    return sorted(set(inline_offsets) | set(colon_offsets))


def _has_keyword_assignment_syntax(text_lower: str, keywords: tuple[str, ...] = _ASSIGNMENT_KEYWORDS) -> bool:
    """Return True if any keyword in `text_lower` is followed immediately by `['\"`*_ \\t]*[:=]`."""
    text_len = len(text_lower)
    for kw in keywords:
        pos = text_lower.find(kw)
        while pos != -1:
            idx = pos + len(kw)
            while idx < text_len and text_lower[idx] in " \t'\"`*_":
                idx += 1
            if idx < text_len and text_lower[idx] in ":=":
                valid = (
                    text_lower[:pos].rstrip("_-`*_").endswith(_KEY_QUALIFIER_PREFIXES)
                    if kw == "key"
                    else True
                )
                if valid:
                    return True
            pos = text_lower.find(kw, pos + 1)
    return False


def _check_quote_groups(
    rule: _SecretRule,
    match: re.Match[str],
    parity_tracker: _BacktickParityTracker,
) -> tuple[bool, int]:
    """Validate quoted/backticked matches against cross-span pairing, mapping colons, and code tokens."""
    if not rule.quote_groups:
        return True, -1
    text = match.string
    end = match.end()
    if end <= 0:
        return True, -1
    q_char = text[end - 1]
    if q_char not in "'\"`":
        return True, -1

    if end < len(text) and text[end] == ":":
        if end + 1 == len(text) or text[end + 1] in " \t\r\n":
            return False, -1

    if q_char == "`":
        q_open = text.rfind("`", match.start(), end - 1)
        if q_open == -1:
            return True, -1
        if parity_tracker.is_odd_before(q_open):
            return False, q_open + 1
        inner = text[q_open + 1 : end - 1]
        if _is_safe_backtick_code_token(inner, text, end):
            return False, -1

    return True, -1


def _evaluate_match(
    rule: _SecretRule,
    match: re.Match[str],
    parity_tracker: _BacktickParityTracker,
) -> tuple[bool, int]:
    if rule.quote_groups:
        ok_quote, resume_pos = _check_quote_groups(rule, match, parity_tracker)
        if not ok_quote:
            return False, resume_pos
    if rule.validator is not None and not rule.validator(match):
        return False, -1
    if rule.min_entropy > 0.0:
        scoped = _extract_scoped_secret(match)
        if not _entropy_at_least(scoped, rule.min_entropy):
            return False, -1
    return True, -1


def _rule_matches_segment(
    rule: _SecretRule,
    segment: str,
    parity_tracker: _BacktickParityTracker,
    start_pos: int = 0,
) -> bool:
    if not rule.quote_groups:
        for match in rule.pattern.finditer(segment, start_pos):
            ok, _ = _evaluate_match(rule, match, parity_tracker)
            if ok:
                return True
        return False

    search_fn = rule.pattern.search
    pos = start_pos
    seg_len = len(segment)
    while pos < seg_len:
        m = search_fn(segment, pos)
        if m is None:
            return False
        ok, resume_pos = _evaluate_match(rule, m, parity_tracker)
        if ok:
            return True
        pos = resume_pos if resume_pos > m.start() else max(m.end(), m.start() + 1)
    return False


def _logical_line_end(text: str, pos: int) -> int:
    """Return end offset of the shell logical line starting at `pos`, extending across `\\\\\\r?\\n`."""
    text_len = len(text)
    cur = pos
    while cur < text_len:
        nl = text.find("\n", cur)
        if nl == -1:
            return text_len
        line_end = nl - 1 if nl > cur and text[nl - 1] == "\r" else nl
        if line_end > cur and text[line_end - 1] == "\\":
            bs_start = line_end - 1
            while bs_start > cur and text[bs_start - 1] == "\\":
                bs_start -= 1
            if (line_end - bs_start) % 2 == 1:
                cur = nl + 1
                continue
        return line_end
    return text_len


def _rule_matches_shell_command(
    rule: _SecretRule,
    text: str,
    parity_tracker: _BacktickParityTracker,
) -> bool:
    """Scan forward once per logical command line (`O(N)` total across the document)."""
    cmd_pattern = rule.shell_cmd_pattern
    assert cmd_pattern is not None
    cmd_search = cmd_pattern.search
    flag_finditer = None
    text_len = len(text)
    search_pos = 0
    while search_pos < text_len:
        cmd_match = cmd_search(text, search_pos)
        if cmd_match is None:
            return False
        if flag_finditer is None:
            flag_finditer = rule.pattern.finditer
        scan_start = cmd_match.end()
        line_end = _logical_line_end(text, scan_start)
        for m in flag_finditer(text, scan_start, line_end):
            ok, _ = _evaluate_match(rule, m, parity_tracker)
            if ok:
                return True
        search_pos = line_end + 1
    return False


def _rule_matches_at_offsets(
    rule: _SecretRule,
    text: str,
    offsets: list[int],
    parity_tracker: _BacktickParityTracker,
) -> bool:
    match_fn = rule.pattern.match
    for pos in offsets:
        m = match_fn(text, pos)
        if m is not None:
            ok, _ = _evaluate_match(rule, m, parity_tracker)
            if ok:
                return True
    return False


def scan_for_secrets(text: str) -> str | None:
    """Return the matched secret pattern name if a secret is found, else None."""
    if not text:
        return None
    text_len = len(text)
    text_lower = _ascii_lower(text)
    inline_offsets: list[int] | None = None
    colon_offsets: list[int] | None = None
    parity_tracker = _BacktickParityTracker(text)

    for rule in _SECRET_RULES:
        if rule.min_text_len and text_len < rule.min_text_len:
            continue
        if rule.cs_keywords and not _contains_any(text, rule.cs_keywords):
            continue
        if rule.all_keywords and not _contains_all(text_lower, rule.all_keywords):
            continue
        if rule.keywords and not _contains_any(text_lower, rule.keywords):
            continue
        if rule.require_assignment_sep:
            if inline_offsets is None or colon_offsets is None:
                inline_offsets, colon_offsets = _collect_assignment_offsets(text_lower, text)
            target_offsets = colon_offsets if rule.only_colon_sep else inline_offsets
            if not target_offsets:
                continue
            if _rule_matches_at_offsets(rule, text, target_offsets, parity_tracker):
                return rule.name
            continue
        if rule.shell_cmd_source is not None:
            if _rule_matches_shell_command(rule, text, parity_tracker):
                return rule.name
            continue
        if _rule_matches_segment(rule, text, parity_tracker):
            return rule.name

    return None


def assert_no_secrets(text: str) -> None:
    """Raise `SecretDetectedError` if `text` matches any known secret pattern."""
    matched = scan_for_secrets(text)
    if matched is not None:
        raise SecretDetectedError(matched)
