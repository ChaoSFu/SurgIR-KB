"""Attribute vocabulary (configs/text_kb/attributes.yaml), value normalisation and source verification helpers."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml

VOCAB_FILE = PROJECT_ROOT / "configs/text_kb/attributes.yaml"
UNICODE_FRACTIONS = {"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8", "⅓": " 1/3", "⅔": " 2/3"}


@dataclass
class Vocab:
    version: str
    attributes: dict[str, dict]
    legacy_map: dict[str, dict]
    admin_labels: set[str]
    synonyms: dict[str, dict[str, str]]       # attribute -> normalised synonym -> canonical value

    def spec(self, attribute: str) -> dict | None:
        return self.attributes.get(attribute)

    def is_negative(self, attribute: str, value) -> bool:
        return str(value) in (self.attributes.get(attribute) or {}).get("negative", [])

    def normalize_value(self, attribute: str, raw) -> tuple[str | float | int, bool]:
        """-> (value, in_vocabulary). Enum values are mapped through their synonyms; others pass through."""
        spec = self.attributes.get(attribute) or {}
        t = spec.get("type")
        if t == "enum":
            key = canon_text(str(raw)).replace("_", " ")
            if str(raw) in spec.get("values", {}):
                return str(raw), True
            hit = self.synonyms.get(attribute, {}).get(key)
            return (hit, True) if hit else (canon_text(str(raw)).replace(" ", "_"), False)
        if t == "count":
            try:
                return int(float(str(raw).strip())), True
            except ValueError:
                words = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8}
                return (words[str(raw).strip().lower()], True) if str(raw).strip().lower() in words else (str(raw), False)
        if t == "number":
            try:
                return float(raw), True
            except (TypeError, ValueError):
                return str(raw), False
        return re.sub(r"\s+", " ", str(raw)).strip(), True

    def attribute_list_text(self) -> str:
        lines = []
        for a, s in self.attributes.items():
            kind = s["type"] + (f" ({s['unit']})" if s.get("unit") else "")
            if s["type"] == "enum":
                kind += ": " + ", ".join(s.get("values", {}))
            lines.append(f"- {a}: {s['part']}, {kind}")
        return "\n".join(lines)


def load_vocab(path: Path = VOCAB_FILE) -> Vocab:
    d = load_yaml(path)
    syn = {}
    for a, s in d["attributes"].items():
        if s.get("type") == "enum":
            m = {}
            for v, alts in (s.get("values") or {}).items():
                m[canon_text(v).replace("_", " ")] = v
                for x in alts or []:
                    m[canon_text(x).replace("_", " ")] = v
            syn[a] = m
    return Vocab(d["version"], d["attributes"], d.get("legacy_map", {}), {x.lower() for x in d.get("admin_labels", [])}, syn)


# ------------------------------------------------------------------------------------------------ text matching
def canon_text(s: str) -> str:
    """Normalisation used for source verification: NFKC, unify quotes / dashes / fractions, lower-case, collapse spaces."""
    t = str(s)
    for k, v in UNICODE_FRACTIONS.items():
        t = t.replace(k, v)
    t = unicodedata.normalize("NFKC", t).replace("⁄", "/")
    t = t.translate(str.maketrans({"“": '"', "”": '"', "″": '"', "’": "'", "‘": "'", "´": "'", "–": "-", "—": "-", "‐": "-", " ": " "}))
    t = t.replace("®", "").replace("™", "")
    return re.sub(r"\s+", " ", t).strip().lower()


def supporting_text_found(supporting: str, field_text: str) -> bool:
    s = canon_text(supporting)
    return bool(s) and s in canon_text(field_text)


_NUM = re.compile(r"(?<![\d.])(\d+)\s*[- ]\s*(\d+)\s*/\s*(\d+)|(?<![\d./])(\d+)\s*/\s*(\d+)(?![\d/])|(\d*[.,]\d+|\d+)")


def numbers_in(text: str) -> list[float]:
    """All numbers in a text, including mixed fractions (5 1/2, 5-1/2), simple fractions and decimal commas (14,5)."""
    out = []
    for m in _NUM.finditer(canon_text(text)):
        if m.group(1):
            out.append(int(m.group(1)) + int(m.group(2)) / int(m.group(3)))
        elif m.group(4):
            if int(m.group(5)):
                out.append(float(Fraction(int(m.group(4)), int(m.group(5)))))
        else:
            out.append(float(m.group(6).replace(",", ".")))
    return out


def number_in_text(x: float, text: str, tol: float = 1e-6) -> bool:
    return any(abs(x - y) <= tol for y in numbers_in(text))


def value_in_support(vocab: Vocab, attribute: str, value, original_value, support: str) -> bool | None:
    spec = vocab.spec(attribute) or {}
    t = spec.get("type")
    if t in ("number", "count"):
        probe = original_value if original_value not in (None, "") else value
        try:
            return number_in_text(float(str(probe).replace(",", ".")), support)
        except ValueError:
            return canon_text(str(probe)) in canon_text(support)
    s = canon_text(support).replace("_", " ")
    if t == "enum":
        alts = [value] + list((spec.get("values") or {}).get(str(value), []) or [])
        if original_value:
            alts.append(original_value)
        return any(canon_text(str(a)).replace("_", " ") in s for a in alts if a)
    words = [w for w in re.findall(r"[a-z0-9]+", canon_text(str(original_value or value))) if len(w) > 2]
    return all(w in s for w in words) if words else None


LENGTH_UNITS = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "inch": 25.4, "inches": 25.4, '"': 25.4}


def to_mm(value, unit: str | None) -> float | None:
    try:
        v = float(str(value).replace(",", "."))
    except (TypeError, ValueError):
        try:
            v = float(Fraction(str(value).strip()))
        except (ValueError, ZeroDivisionError):
            nums = numbers_in(str(value))                 # '5 3/4"', '5-1/2 in', '14,5 cm / 5 6/8"' (first = the stated unit)
            if not nums:
                return None
            v = nums[0]
    u = (unit or "mm").strip().lower()
    if u not in LENGTH_UNITS:
        import re as _re
        m = _re.match(r'\s*(mm|cm|m|inches|inch|in|")', u)      # combined units, e.g. "cm / inch"
        u = m.group(1) if m else u
    f = LENGTH_UNITS.get(u)
    return round(v * f, 3) if f else None
