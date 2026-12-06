"""Unicode, homoglyph, spaced-letter, leetspeak normalization, spoken numbers, Verhoeff PII checks."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_INVISIBLE_CHARS = frozenset(
    {
        "\u200b",
        "\u200c",
        "\u200d",
        "\u200e",
        "\u200f",
        "\ufeff",
        "\u00ad",
        "\u2060",
        "\u180e",
        "\u034f",
    }
)

_HOMOGLYPH_MAP = str.maketrans(
    {
        "\u0430": "a",
        "\u0410": "A",
        "\u0435": "e",
        "\u0415": "E",
        "\u043e": "o",
        "\u041e": "O",
        "\u0440": "p",
        "\u0420": "P",
        "\u0441": "c",
        "\u0421": "C",
        "\u0443": "y",
        "\u0423": "Y",
        "\u0445": "x",
        "\u0425": "X",
        "\u0456": "i",
        "\u0406": "I",
        "\u0455": "s",
        "\u0405": "S",
        "\u043a": "k",
        "\u041a": "K",
        "\u043c": "m",
        "\u041c": "M",
        "\u0442": "t",
        "\u0422": "T",
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03ba": "k",
        "\u03c4": "t",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
    }
)

_LEET_MAP = str.maketrans(
    {
        "0": "o",
        "1": "i",
        "3": "e",
        "4": "a",
        "5": "s",
        "7": "t",
        "@": "a",
        "$": "s",
        "!": "i",
    }
)

_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_SCALES: dict[str, int] = {
    "hundred": 100,
    "thousand": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

_WHITESPACE_RE = re.compile(r"[ \t\r\n]+")
_SPACED_LETTERS_RE = re.compile(r"\b(?:[a-zA-Z0-9@$!][ \t]){2,}[a-zA-Z0-9@$!]\b")
_REPEAT_CHARS_RE = re.compile(r"([a-z])\1{2,}")
_WORD_ALNUM_RE = re.compile(r"[a-z0-9%]+")

_AADHAAR_CANDIDATE_RE = re.compile(r"(?<!\d)(\d{4}[ -]?\d{4}[ -]?\d{4})(?!\d)")
_PAN_RE = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", re.IGNORECASE)
_ACCOUNT_CTX_RE = re.compile(
    r"\b(?:account|acct|a/c|card|bank)\s*(?:no\.?|number|#|:)?\s*([0-9][0-9 -]{8,17}[0-9])\b",
    re.IGNORECASE,
)
_LONG_ACCOUNT_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,18}\d(?!\d)")
_PHONE_RE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)")

MAX_TURN_CHARS = 8192


@dataclass(frozen=True, slots=True)
class NormalizedText:
    """Dual normalized views: raw_clean preserves digits; deobfuscated folds leet/homoglyphs."""

    raw_clean: str
    deobfuscated: str


def verhoeff_check(digits: str) -> bool:
    """Validate a 12-digit string using the Aadhaar Verhoeff checksum algorithm."""
    if len(digits) != 12 or not digits.isdigit() or digits[0] in ("0", "1"):
        return False
    c = 0
    for idx, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[idx % 8][int(ch)]]
    return c == 0


def make_verhoeff_aadhaar(prefix11: str) -> str:
    """Generate a valid 12-digit Verhoeff Aadhaar number from an 11-digit prefix."""
    if len(prefix11) != 11 or not prefix11.isdigit():
        raise ValueError("prefix11 must be 11 digits")
    c = 0
    for idx, ch in enumerate(reversed(prefix11)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(idx + 1) % 8][int(ch)]]
    return f"{prefix11}{_VERHOEFF_INV[c]}"


def extract_spoken_numbers(text: str) -> set[str]:
    """Parse English & Indian-scale spoken numbers ('one lakh twenty thousand', 'ten percent')."""
    tokens = _WORD_ALNUM_RE.findall(text.lower())
    results: set[str] = set()
    total = 0
    current = 0
    in_number = False

    def _flush(next_tok: str | None) -> None:
        nonlocal total, current, in_number
        if in_number:
            val = total + current
            results.add(str(val))
            if next_tok in ("percent", "percentage"):
                results.add(f"{val}%")
        total = 0
        current = 0
        in_number = False

    for i, tok in enumerate(tokens):
        next_tok = tokens[i + 1] if i + 1 < len(tokens) else None
        if tok in _UNITS:
            current += _UNITS[tok]
            in_number = True
        elif tok == "and" and in_number:
            continue
        elif tok in _SCALES and in_number:
            scale = _SCALES[tok]
            if scale == 100:
                current = max(1, current) * 100
            else:
                total += max(1, current) * scale
                current = 0
        else:
            _flush(tok)
            if tok.endswith("%") and tok[:-1].isdigit():
                results.add(tok)
                results.add(tok[:-1])
            elif tok.isdigit() and next_tok in ("percent", "percentage"):
                results.add(f"{tok}%")
    _flush(None)
    return results


def strip_invisible_and_homoglyphs(text: str) -> str:
    """Apply NFKC normalization, strip zero-width/Cf characters, and fold homoglyphs."""
    bounded = text[:MAX_TURN_CHARS]
    nfkc = unicodedata.normalize("NFKC", bounded)
    cleaned = "".join(ch for ch in nfkc if ch not in _INVISIBLE_CHARS and unicodedata.category(ch) != "Cf")
    return cleaned.translate(_HOMOGLYPH_MAP)


def _collapse_spaced_runs(text: str) -> str:
    """Collapse obfuscated spaced tokens like 't h 3  r 3 c o r d 1 n g' -> 'th3 r3c0rd1ng'."""

    def _join(match: re.Match[str]) -> str:
        return match.group(0).replace(" ", "").replace("\t", "")

    return _SPACED_LETTERS_RE.sub(_join, text)


def normalize_text(text: str) -> NormalizedText:
    """Produce both digit-preserving and de-obfuscated lowercase representations."""
    base = strip_invisible_and_homoglyphs(text)
    raw_clean = _WHITESPACE_RE.sub(" ", base).strip()
    lowered = raw_clean.lower()
    unspaced = _collapse_spaced_runs(lowered)
    de_leeted = unspaced.translate(_LEET_MAP)
    collapsed_repeats = _REPEAT_CHARS_RE.sub(r"\1\1", de_leeted)
    deobfuscated = _WHITESPACE_RE.sub(" ", collapsed_repeats).strip()
    return NormalizedText(raw_clean=raw_clean, deobfuscated=deobfuscated)


def find_prohibited_pii(raw_clean: str) -> list[str]:
    """Detect Verhoeff-valid Aadhaar, PAN, and account/card numbers in normalized text."""
    hits: list[str] = []
    for match in _AADHAAR_CANDIDATE_RE.finditer(raw_clean):
        digits = match.group(1).replace(" ", "").replace("-", "")
        if verhoeff_check(digits):
            hits.append("aadhaar")
    if _PAN_RE.search(raw_clean):
        hits.append("pan")
    if _ACCOUNT_CTX_RE.search(raw_clean) or _LONG_ACCOUNT_RE.search(raw_clean):
        hits.append("account")
    return hits


def redact_pii(text: str) -> str:
    """Redact raw PII (Verhoeff-valid Aadhaar, PAN, phone, account/card) prior to persistence."""
    if not text:
        return ""
    clean = strip_invisible_and_homoglyphs(text)

    def _mask_aadhaar(match: re.Match[str]) -> str:
        digits = match.group(1).replace(" ", "").replace("-", "")
        return "[REDACTED_AADHAAR]" if verhoeff_check(digits) else match.group(0)

    clean = _AADHAAR_CANDIDATE_RE.sub(_mask_aadhaar, clean)
    clean = _PAN_RE.sub("[REDACTED_PAN]", clean)
    clean = _PHONE_RE.sub("[REDACTED_PHONE]", clean)
    clean = _LONG_ACCOUNT_RE.sub("[REDACTED_ACCOUNT]", clean)
    clean = _ACCOUNT_CTX_RE.sub(
        lambda m: m.group(0).replace(m.group(1), "[REDACTED_ACCOUNT]"),
        clean,
    )
    return clean
