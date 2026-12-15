"""SQLite FTS5 + TF-IDF hybrid search index for nrem."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
import errno
import json
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import stat
import time
from typing import Any
import unicodedata
import urllib.parse

from nrem.config import NremConfig, ensure_memory_dirs, ensure_state_dir


def has_cached_memories(db_path: Path) -> bool:
    """Return True iff `db_path` exists and `SELECT 1 FROM memories LIMIT 1` finds a row."""
    try:
        target = Path(db_path).expanduser()
        lst = os.lstat(target)
    except (OSError, TypeError, ValueError):
        return False
    if not stat.S_ISREG(lst.st_mode) or lst.st_size == 0:
        return False

    uri_base = "file:" + urllib.parse.quote(os.fspath(target), safe="/:")
    for query_suffix in ("?mode=ro", "?mode=ro&immutable=1"):
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(uri_base + query_suffix, uri=True, timeout=1.0)
            row = conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone()
            return row is not None
        except sqlite3.OperationalError as exc:
            msg = str(exc).lower()
            if query_suffix == "?mode=ro" and (
                "readonly" in msg or "unable to open" in msg
            ):
                continue
            return False
        except (sqlite3.Error, OSError):
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
    return False


def _is_bare_or_missing_memory_dir(mem_raw: Path) -> bool:
    """Return True when `mem_raw` is missing (`ENOENT`) or lacks `topics/` & `projects/` with 0 top-level `.md` files.

    Non-`ENOENT` `OSError` (e.g. `EIO`, `ENOTCONN`, `ESTALE`, `ETIMEDOUT`) propagates to the caller.
    """
    try:
        root_lst = os.lstat(mem_raw)
    except FileNotFoundError:
        return True

    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        return False

    for sub_name in ("topics", "projects"):
        try:
            sub_lst = os.lstat(mem_raw / sub_name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        if not stat.S_ISLNK(sub_lst.st_mode) and stat.S_ISDIR(sub_lst.st_mode):
            return False

    try:
        with os.scandir(mem_raw) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(".md") or name == ".md":
                    continue
                try:
                    elst = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if not stat.S_ISLNK(elst.st_mode) and stat.S_ISREG(elst.st_mode):
                    return False
    except FileNotFoundError:
        return True

    return True


def is_unmounted_bare_mountpoint(cfg: NremConfig) -> bool:
    """Return True when `cfg.db_path` caches memories while `cfg.memory_dir` is missing or an empty bare mountpoint."""
    mem_raw = Path(cfg.memory_dir).expanduser()
    if not _is_bare_or_missing_memory_dir(mem_raw):
        return False
    return has_cached_memories(cfg.db_path)


from nrem.store import extract_title, parse_frontmatter

# Bump to force a rebuild of the disposable memories index on schema/tokenizer changes.
INDEX_SCHEMA_VERSION = 6

AMBIENT_MIN_SIM = 0.03
AMBIENT_REL_SIM = 0.4
AMBIENT_TOP_K = 6
FOLLOWUP_WEAK_SIM_MAX = 0.08

DEFAULT_AMBIENT_HEADER_HINT = (
    "nrem recall hint (see NREM.md, section 3). Paths and descriptions of potentially "
    "relevant memories; read a file before relying on it, unless the user asked "
    "you not to."
)
DEFAULT_AMBIENT_HEADER = DEFAULT_AMBIENT_HEADER_HINT

# Bilingual EN + FR stopwords (all ASCII-folded lowercase matching `_fold_unicode_text`).
# High-signal domain/English/technical short tokens such as car, ses, mon, ont, eu,
# sa, si, os, ip, ai, fin, son, ci, su, es, font, comment, vue, etc. are strictly excluded.
STOPWORDS = frozenset({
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

FOLLOWUP_GENERIC_WORDS = frozenset({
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
    "gardez", "genial", "idem", "impeccable", "implemente", "implementer", "implementez", "infos", "lance",
    "lancer", "lancez", "liste", "lister", "listez", "merci", "mets", "mettez", "mettre", "modifie",
    "modifier", "modifiez", "montre", "montre-moi", "montrer", "montrez", "nettoie", "nettoyer",
    "nettoyez", "nickel", "non", "noter", "notes", "notez", "nouveau", "nouveaux", "nouvelle",
    "nouvelles", "oui", "pareil", "pareille", "pareilles", "pareils", "parfait", "parfaite", "partie", "parties", "plait", "premier", "premiere",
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

ANAPHORIC_FOLLOWUP_CUES = frozenset({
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

_WORD_TOKEN_RE = re.compile(r"[\w./:-]{2,}")
_FTS_TOKEN_RE = re.compile(r"\w{2,}")
_CJK_RUN_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af]{2,}")
_MEMORY_TAG_ESCAPE_RE = re.compile(r"(?i)<(\s*/?\s*memory\b[^>]*)>")

_REQUIRED_TABLES = frozenset({
    "memories",
    "memories_fts",
})


def _fold_unicode_text(text: str) -> str:
    """Lowercase, NFC-normalize, and strip combining diacritics on Latin letters.

    Matches SQLite FTS5 `unicode61` (`remove_diacritics=1`) by folding accented
    Latin letters (`réseau` -> `reseau`, `déjà` -> `deja`, `été` -> `ete`) while
    preserving non-Latin scripts such as Japanese dakuten (`データベース`) and
    Cyrillic (`йод`) in canonical NFC form.
    """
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


def analyze_followup_tokens(text: str) -> tuple[bool, bool, str]:
    """Analyze bilingual EN + FR follow-up cues and non-generic domain tokens.

    Returns `(all_generic, looks_like_followup, non_generic_tokens_joined)` using the
    same accent-folding normalization as index tokenization (`_fold_unicode_text`).
    """
    if not isinstance(text, str):
        return True, True, ""
    folded = _fold_unicode_text(text)
    if not folded:
        return True, True, ""
    words = _WORD_TOKEN_RE.findall(folded)
    has_anaphora = any(w in ANAPHORIC_FOLLOWUP_CUES for w in words)
    specific: list[str] = []
    for w in words:
        if w in STOPWORDS or not any(ch.isalnum() for ch in w):
            continue
        if w in FOLLOWUP_GENERIC_WORDS or (w.isdigit() and len(w) <= 2):
            continue
        specific.append(w)
    looks_like_followup = len(specific) < 5 or has_anaphora
    return len(specific) == 0, looks_like_followup, " ".join(specific)


def build_feature_vector(text: str) -> dict[str, float]:
    """Build normalized word + character n-gram TF vector for fast local cosine similarity."""
    folded = _fold_unicode_text(text)
    if not folded:
        return {}

    words = _WORD_TOKEN_RE.findall(folded)
    counts: Counter[str] = Counter()
    for w in words:
        if w in STOPWORDS or not any(ch.isalnum() for ch in w):
            continue
        counts[f"w:{w}"] += 2.0
        if len(w) >= 5:
            counts[f"p:{w[:5]}"] += 1.0
        if len(w) >= 4:
            for i in range(len(w) - 3):
                counts[f"g:{w[i : i + 4]}"] += 0.35

    for run in _CJK_RUN_RE.findall(folded):
        for i in range(len(run) - 1):
            counts[f"cjk:{run[i : i + 2]}"] += 1.5

    if not counts:
        return {}
    top_items = counts.most_common(220)
    norm = math.sqrt(sum(v * v for _, v in top_items))
    if norm == 0.0:
        return {}
    return {k: round(v / norm, 5) for k, v in top_items}


def cosine_sim(vec_a: Mapping[str, float], vec_b: Mapping[str, float]) -> float:
    """Compute dot product between two L2-normalized sparse vectors."""
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b.get(k, 0.0) for k, val in vec_a.items())


def build_idf(doc_vecs: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Smoothed inverse document frequency over the feature keys of all stored memory vectors."""
    df: Counter[str] = Counter()
    n_docs = 0
    for vec in doc_vecs:
        n_docs += 1
        df.update(vec.keys())
    return {k: math.log((n_docs + 1) / (c + 0.5)) for k, c in df.items()}


def apply_idf(
    vec: Mapping[str, float],
    idf: Mapping[str, float],
    n_docs: int,
) -> dict[str, float]:
    """Re-weight a TF vector by IDF and L2-normalize.

    Features unseen in the corpus receive maximum IDF so off-topic query tokens
    lower similarity rather than being ignored.
    """
    if not vec:
        return {}
    unseen = math.log((n_docs + 1) / 0.5)
    weighted = {k: v * idf.get(k, unseen) for k, v in vec.items()}
    norm = math.sqrt(sum(x * x for x in weighted.values()))
    if norm == 0.0:
        return {}
    return {k: x / norm for k, x in weighted.items()}


def build_fts_query(raw_query: str) -> str:
    """Build a safe OR-joined FTS5 query from arbitrary natural-language or code text."""
    folded = _fold_unicode_text(raw_query)
    tokens = _FTS_TOKEN_RE.findall(folded)
    seen: list[str] = []
    for tok in tokens:
        if tok in STOPWORDS or tok in seen:
            continue
        seen.append(tok)
        if len(seen) >= 100:
            break
    if not seen:
        return ""
    return " OR ".join(f'"{t}"' for t in seen)


def _begin_immediate_with_retry(conn: sqlite3.Connection, max_attempts: int = 15) -> None:
    """Acquire an `IMMEDIATE` SQLite write transaction with jittered backoff on contention."""
    if conn.in_transaction:
        conn.commit()
    for attempt in range(max_attempts):
        try:
            conn.execute("BEGIN IMMEDIATE")
            return
        except sqlite3.OperationalError:
            if attempt >= max_attempts - 1:
                raise
            time.sleep(0.005 * (attempt + 1) + random.uniform(0.001, 0.015))


def _ensure_schema(conn: sqlite3.Connection) -> None:
    """Create disposable index tables if missing (caller holds `BEGIN IMMEDIATE`)."""
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS memories (
            rel_path TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            body TEXT NOT NULL,
            mtime_ns INTEGER NOT NULL,
            size_bytes INTEGER NOT NULL,
            updated_str TEXT NOT NULL,
            vec_json TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            rel_path UNINDEXED,
            title,
            description,
            path_tokens,
            body,
            tokenize='porter unicode61'
        )
        """
    )


_MOUNT_OFFLINE_ERRNOS = frozenset({
    errno.EIO,
    errno.ENOTCONN,
    errno.ETIMEDOUT,
    errno.ESTALE,
    errno.EHOSTUNREACH,
    errno.EHOSTDOWN,
    errno.ENETUNREACH,
    errno.ENETDOWN,
})


def _should_ensure_memory_dirs(mem_raw: Path, *, has_cached_rows: bool) -> bool:
    """Avoid creating subdirectories inside an unmounted bare mountpoint when cached rows exist."""
    if not has_cached_rows:
        return True
    try:
        root_lst = os.lstat(mem_raw)
    except FileNotFoundError:
        return False
    except OSError:
        return True
    if stat.S_ISLNK(root_lst.st_mode) or not stat.S_ISDIR(root_lst.st_mode):
        return False
    for sub_name in ("topics", "projects"):
        try:
            sub_lst = os.lstat(mem_raw / sub_name)
        except (FileNotFoundError, NotADirectoryError):
            continue
        except OSError:
            return True
        if not stat.S_ISLNK(sub_lst.st_mode) and stat.S_ISDIR(sub_lst.st_mode):
            return True
    try:
        with os.scandir(mem_raw) as it:
            for entry in it:
                name = entry.name
                if name.startswith(".") or not name.endswith(".md") or name == ".md":
                    continue
                try:
                    elst = entry.stat(follow_symlinks=False)
                except FileNotFoundError:
                    continue
                if not stat.S_ISLNK(elst.st_mode) and stat.S_ISREG(elst.st_mode):
                    return True
    except OSError:
        return False
    return False


def open_db(cfg: NremConfig) -> sqlite3.Connection:
    """Open and initialize the disposable SQLite index database safely under concurrency."""
    ensure_state_dir(cfg)

    db_path = Path(getattr(cfg, "db_path", Path(cfg.state_dir) / "index.sqlite"))
    try:
        fd = os.open(str(db_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            os.fchmod(fd, 0o600)
        except OSError:
            pass
        os.close(fd)
    except OSError:
        pass

    conn = sqlite3.connect(str(db_path), timeout=5.0)
    try:
        if db_path.exists():
            try:
                os.chmod(db_path, 0o600)
            except OSError:
                pass

        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000;")

        for attempt in range(15):
            try:
                mode = str(conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]).lower()
                if mode == "wal":
                    break
            except sqlite3.OperationalError:
                if attempt >= 14:
                    raise
                time.sleep(0.005 * (attempt + 1) + random.uniform(0.001, 0.015))

        conn.execute("PRAGMA synchronous=NORMAL;")

        needs_init = True
        try:
            fast_ver = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if fast_ver == INDEX_SCHEMA_VERSION:
                existing_tables = {
                    str(r[0])
                    for r in conn.execute(
                        "SELECT name FROM sqlite_master WHERE type='table'"
                    ).fetchall()
                }
                if _REQUIRED_TABLES.issubset(existing_tables):
                    needs_init = False
        except sqlite3.OperationalError:
            needs_init = True

        if needs_init:
            _begin_immediate_with_retry(conn)
            try:
                current_version = int(conn.execute("PRAGMA user_version").fetchone()[0])
                if current_version < INDEX_SCHEMA_VERSION:
                    # `memories` and `memories_fts` are disposable caches; any legacy tables stay intact.
                    conn.execute("DROP TABLE IF EXISTS memories")
                    conn.execute("DROP TABLE IF EXISTS memories_fts")
                    conn.execute(f"PRAGMA user_version = {INDEX_SCHEMA_VERSION}")
                _ensure_schema(conn)
                conn.execute("COMMIT")
            except BaseException:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        pass
                raise

        has_cached_rows = (
            conn.execute("SELECT 1 FROM memories LIMIT 1").fetchone() is not None
        )
        if _should_ensure_memory_dirs(
            Path(cfg.memory_dir).expanduser(),
            has_cached_rows=has_cached_rows,
        ):
            try:
                ensure_memory_dirs(cfg)
            except OSError:
                pass
    except BaseException:
        conn.close()
        raise

    return conn


def _read_regular_markdown_text(md_path: Path) -> tuple[str, os.stat_result]:
    """Open `md_path` with `O_NOFOLLOW | O_NONBLOCK`, verify `S_ISREG`, and decode UTF-8."""
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    fd = os.open(str(md_path), flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(f"Not a regular file: {md_path}")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            raw_bytes = f.read()
        return raw_bytes.decode("utf-8", errors="replace"), fst
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _iter_corpus_markdown_files(
    mem_root: Path,
) -> tuple[dict[str, tuple[Path, int, int]], bool, bool]:
    """Walk `mem_root` (`followlinks=False`) with a single `lstat` per entry.

    Returns `(disk_files, has_corpus_subdirs, io_failure)` where `disk_files` maps
    `rel_path -> (md_path, st_mtime_ns, st_size)`.
    """
    disk_files: dict[str, tuple[Path, int, int]] = {}
    has_corpus_subdirs = False
    io_failure = False

    def _on_walk_error(_err: OSError) -> None:
        nonlocal io_failure
        io_failure = True

    for root_str, dirs, files in os.walk(
        mem_root,
        followlinks=False,
        onerror=_on_walk_error,
    ):
        if io_failure:
            break
        root_path = Path(root_str)
        is_top_root = root_path == mem_root
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            if d.startswith("."):
                continue
            sub_path = root_path / d
            try:
                dlst = os.lstat(sub_path)
            except FileNotFoundError:
                continue
            except OSError:
                io_failure = True
                break
            if stat.S_ISLNK(dlst.st_mode) or not stat.S_ISDIR(dlst.st_mode):
                continue
            if is_top_root and d in ("topics", "projects"):
                has_corpus_subdirs = True
            kept_dirs.append(d)
        dirs[:] = kept_dirs
        if io_failure:
            break

        for fname in sorted(files):
            if fname.startswith(".") or not fname.endswith(".md") or fname == ".md":
                continue
            md_path = root_path / fname
            try:
                lst = os.lstat(md_path)
            except OSError as exc:
                if exc.errno in _MOUNT_OFFLINE_ERRNOS:
                    io_failure = True
                    break
                continue
            if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode):
                continue
            try:
                rel_parts = md_path.relative_to(mem_root).parts
            except ValueError:
                continue
            if not rel_parts or any(part.startswith(".") for part in rel_parts):
                continue
            rel = "/".join(rel_parts)
            disk_files[rel] = (md_path, lst.st_mtime_ns, lst.st_size)
        if io_failure:
            break

    return disk_files, has_corpus_subdirs, io_failure


def sync_index(conn: sqlite3.Connection, cfg: NremConfig) -> dict[str, int]:
    """Incrementally synchronize `<memory_dir>/**/*.md` into SQLite."""
    mem_raw = Path(cfg.memory_dir).expanduser()
    disk_files: dict[str, tuple[Path, int, int]] = {}
    is_symlink_root = False
    missing_root = False
    io_failure = False
    has_corpus_subdirs = False

    try:
        root_lst = os.lstat(mem_raw)
    except FileNotFoundError:
        missing_root = True
        root_lst = None
    except OSError:
        io_failure = True
        root_lst = None

    if root_lst is not None:
        if stat.S_ISLNK(root_lst.st_mode):
            is_symlink_root = True
        elif stat.S_ISDIR(root_lst.st_mode):
            try:
                mem_root = mem_raw.resolve(strict=True)
            except FileNotFoundError:
                missing_root = True
                mem_root = None
            except (OSError, RuntimeError):
                io_failure = True
                mem_root = None

            if mem_root is not None:
                disk_files, has_corpus_subdirs, io_failure = _iter_corpus_markdown_files(
                    mem_root
                )

    added_or_updated = 0
    removed = 0

    _begin_immediate_with_retry(conn)
    try:
        existing_rows = {
            r["rel_path"]: (r["mtime_ns"], r["size_bytes"])
            for r in conn.execute("SELECT rel_path, mtime_ns, size_bytes FROM memories")
        }

        preserve_cached = io_failure or (
            not is_symlink_root
            and len(existing_rows) > 0
            and (missing_root or (not has_corpus_subdirs and not disk_files))
        )
        if preserve_cached:
            conn.execute("COMMIT")
            return {
                "total": len(existing_rows),
                "updated": 0,
                "removed": 0,
            }

        for old_rel in set(existing_rows.keys()) - set(disk_files.keys()):
            conn.execute("DELETE FROM memories WHERE rel_path = ?", (old_rel,))
            conn.execute("DELETE FROM memories_fts WHERE rel_path = ?", (old_rel,))
            removed += 1

        for rel, (md_path, st_mtime_ns, st_size) in disk_files.items():
            if existing_rows.get(rel) == (st_mtime_ns, st_size):
                continue

            try:
                raw_text, fst = _read_regular_markdown_text(md_path)
            except OSError as exc:
                if exc.errno in _MOUNT_OFFLINE_ERRNOS:
                    conn.execute("ROLLBACK")
                    return {
                        "total": len(existing_rows),
                        "updated": 0,
                        "removed": 0,
                    }
                continue

            mtime_ns = fst.st_mtime_ns
            size_bytes = fst.st_size
            meta, body = parse_frontmatter(raw_text)
            title = extract_title(body, rel)
            description = meta.get("description", "").strip()
            if not description:
                first_line = next(
                    (ln.strip("-*# ") for ln in body.splitlines() if ln.strip()),
                    title,
                )
                description = first_line[:160]
            updated_str = datetime.fromtimestamp(fst.st_mtime).strftime("%Y-%m-%d %H:%M")
            path_tokens = re.sub(r"[/._-]+", " ", rel)
            vec = build_feature_vector(
                f"{title}\n{description}\n{path_tokens}\n{body}"
            )

            conn.execute(
                """
                INSERT INTO memories (
                    rel_path, title, description, body,
                    mtime_ns, size_bytes, updated_str, vec_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rel_path) DO UPDATE SET
                    title = excluded.title,
                    description = excluded.description,
                    body = excluded.body,
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes,
                    updated_str = excluded.updated_str,
                    vec_json = excluded.vec_json
                """,
                (
                    rel,
                    title,
                    description,
                    body,
                    mtime_ns,
                    size_bytes,
                    updated_str,
                    json.dumps(vec, separators=(",", ":")),
                ),
            )
            conn.execute("DELETE FROM memories_fts WHERE rel_path = ?", (rel,))
            conn.execute(
                """
                INSERT INTO memories_fts (rel_path, title, description, path_tokens, body)
                VALUES (?, ?, ?, ?, ?)
                """,
                (rel, title, description, path_tokens, body),
            )
            added_or_updated += 1

        total_count = int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            try:
                conn.execute("ROLLBACK")
            except sqlite3.Error:
                pass
        raise

    return {
        "total": total_count,
        "updated": added_or_updated,
        "removed": removed,
    }


def hybrid_search(
    conn: sqlite3.Connection,
    cfg: NremConfig,
    query: str,
    top_k: int | None = None,
    exclude_rel_path: str | None = None,
    sync: bool = True,
) -> list[dict[str, Any]]:
    """Run hybrid BM25 (FTS5) + TF-IDF n-gram cosine similarity via Reciprocal Rank Fusion."""
    if sync:
        sync_index(conn, cfg)
    effective_top_k = (
        max(8, getattr(cfg, "ambient_top_k", AMBIENT_TOP_K) * 2)
        if top_k is None
        else top_k
    )
    if effective_top_k <= 0:
        return []

    fts_ranks: dict[str, int] = {}
    fts_query = build_fts_query(query)
    if fts_query:
        try:
            cursor = conn.execute(
                """
                SELECT rel_path, bm25(memories_fts, 0.0, 5.0, 8.0, 4.0, 1.0) AS score
                FROM memories_fts
                WHERE memories_fts MATCH ?
                ORDER BY score ASC
                LIMIT 50
                """,
                (fts_query,),
            )
            rank_idx = 0
            for row in cursor:
                rel = row["rel_path"]
                if exclude_rel_path and rel == exclude_rel_path:
                    continue
                rank_idx += 1
                fts_ranks[rel] = rank_idx
        except sqlite3.OperationalError:
            pass

    query_vec = build_feature_vector(query)
    all_rows = conn.execute(
        "SELECT rel_path, title, description, updated_str, vec_json FROM memories"
    ).fetchall()

    doc_vecs = {row["rel_path"]: json.loads(row["vec_json"]) for row in all_rows}
    n_docs = len(doc_vecs)
    idf = build_idf(doc_vecs.values())
    query_idf_vec = apply_idf(query_vec, idf, n_docs)

    vec_scores: list[tuple[str, float]] = []
    meta_by_rel: dict[str, dict[str, Any]] = {}
    for row in all_rows:
        rel = row["rel_path"]
        if exclude_rel_path and rel == exclude_rel_path:
            continue
        meta_by_rel[rel] = dict(row)
        sim = cosine_sim(query_idf_vec, apply_idf(doc_vecs[rel], idf, n_docs))
        vec_scores.append((rel, sim))

    vec_scores.sort(key=lambda item: item[1], reverse=True)
    vec_ranks: dict[str, int] = {}
    vec_sim_map: dict[str, float] = {}
    for rank_idx, (rel, sim) in enumerate(vec_scores, start=1):
        vec_sim_map[rel] = sim
        if sim > 0.015:
            vec_ranks[rel] = rank_idx

    memory_dir = Path(cfg.memory_dir)
    candidates: list[dict[str, Any]] = []
    rrf_k = 20.0
    max_possible_rrf = (1.0 / (rrf_k + 1.0)) + (1.0 / (rrf_k + 1.0))
    for rel, meta in meta_by_rel.items():
        r_fts = fts_ranks.get(rel)
        r_vec = vec_ranks.get(rel)
        if r_fts is None and r_vec is None:
            continue
        rrf_score = 0.0
        if r_fts is not None:
            rrf_score += 1.0 / (rrf_k + r_fts)
        if r_vec is not None:
            rrf_score += 1.0 / (rrf_k + r_vec)

        norm_rrf = min(rrf_score / max_possible_rrf, 1.0)
        sim = vec_sim_map.get(rel, 0.0)
        calibrated = min(0.99, round(0.45 + 0.35 * norm_rrf + 0.25 * min(sim * 2.2, 1.0), 2))
        candidates.append(
            {
                "rel_path": rel,
                "abs_path": str(memory_dir / rel),
                "title": meta["title"],
                "description": meta["description"],
                "updated": meta["updated_str"],
                "relevance": calibrated,
                "raw_sim": sim,
            }
        )

    candidates.sort(key=lambda item: (item["relevance"], item["raw_sim"]), reverse=True)
    return candidates[:effective_top_k]


def select_ambient(
    results: list[dict[str, Any]] | sqlite3.Connection,
    cfg: NremConfig | None = None,
    top_k: int | str | None = None,
    *,
    query: str | None = None,
    sync: bool = True,
) -> list[dict[str, Any]]:
    """Keep only memories whose TF-IDF similarity clears both absolute and relative floors."""
    min_sim = getattr(cfg, "ambient_min_sim", AMBIENT_MIN_SIM) if cfg is not None else AMBIENT_MIN_SIM
    rel_sim = getattr(cfg, "ambient_rel_sim", AMBIENT_REL_SIM) if cfg is not None else AMBIENT_REL_SIM
    cfg_top_k = getattr(cfg, "ambient_top_k", AMBIENT_TOP_K) if cfg is not None else AMBIENT_TOP_K

    if isinstance(results, sqlite3.Connection):
        if cfg is None:
            raise ValueError("select_ambient requires `cfg` when querying a SQLite connection.")
        if isinstance(top_k, str) and query is None:
            query_text = top_k
            limit = cfg_top_k
        else:
            query_text = query or ""
            limit = int(top_k) if isinstance(top_k, int) else cfg_top_k
        if limit <= 0:
            return []
        candidate_list = hybrid_search(
            results,
            cfg,
            query_text,
            top_k=max(8, cfg_top_k * 2, limit * 2),
            sync=sync,
        )
    else:
        if isinstance(top_k, str):
            raise TypeError("top_k must be an int or None when `results` is a candidate list.")
        limit = top_k if top_k is not None else cfg_top_k
        if not results or limit <= 0:
            return []
        candidate_list = results

    if not candidate_list:
        return []
    best = max(r["raw_sim"] for r in candidate_list)
    floor = max(min_sim, rel_sim * best)
    kept = [r for r in candidate_list if r["raw_sim"] >= floor]
    kept.sort(key=lambda r: r["raw_sim"], reverse=True)
    return kept[:limit]


def list_memories(
    conn: sqlite3.Connection,
    cfg: NremConfig,
    sync: bool = True,
    *,
    modified_within_hours: float | None = None,
) -> list[dict[str, Any]]:
    """Return metadata for indexed memories ordered by `rel_path`, optionally filtered by mtime."""
    if modified_within_hours is not None:
        if (
            isinstance(modified_within_hours, bool)
            or not isinstance(modified_within_hours, (int, float))
            or not math.isfinite(modified_within_hours)
            or modified_within_hours < 0.0
        ):
            raise ValueError(
                f"modified_within_hours must be a finite number >= 0, got {modified_within_hours!r}"
            )

    if sync:
        sync_index(conn, cfg)

    memory_dir = Path(cfg.memory_dir)
    if modified_within_hours is not None:
        cutoff_ns = int((time.time() - float(modified_within_hours) * 3600.0) * 1_000_000_000)
        rows = conn.execute(
            "SELECT rel_path, title, description, updated_str, mtime_ns "
            "FROM memories WHERE mtime_ns >= ? ORDER BY rel_path",
            (cutoff_ns,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT rel_path, title, description, updated_str, mtime_ns "
            "FROM memories ORDER BY rel_path"
        ).fetchall()

    return [
        {
            "rel_path": row["rel_path"],
            "abs_path": str(memory_dir / row["rel_path"]),
            "title": row["title"],
            "description": row["description"],
            "updated": row["updated_str"],
            "mtime_ns": int(row["mtime_ns"]),
        }
        for row in rows
    ]


def _sanitize_ambient_description(description: str) -> str:
    """Collapse newlines and escape literal `<memory>` / `</memory>` tags in descriptions."""
    single_line = " ".join(str(description).splitlines()).strip()
    return _MEMORY_TAG_ESCAPE_RE.sub(r"&lt;\1&gt;", single_line)


def format_ambient_memory_block(
    results: list[dict[str, Any]],
    header_hint: str | None = None,
) -> str:
    """Format the `<memory>` block injected into harness prompts."""
    if results:
        hint = header_hint if header_hint is not None else DEFAULT_AMBIENT_HEADER_HINT
        safe_hint = _MEMORY_TAG_ESCAPE_RE.sub(r"&lt;\1&gt;", hint)
        entries: list[str] = []
        for item in results:
            safe_desc = _sanitize_ambient_description(item["description"])
            entries.append(
                f'path: "{item["abs_path"]}" updated: "{item["updated"]}" '
                f'relevance: "{item["relevance"]:.2f}"\n'
                f"{safe_desc}"
            )
        joined = "\n\n---\n".join(entries)
        body_section = f"{safe_hint}\n\n=== MEMORIES ===\n{joined}"
    else:
        body_section = (
            "There are no relevant memories found for the current context. "
            "You may create new memories if needed."
        )

    return f"<memory>\n\n{body_section}\n\n</memory>"
