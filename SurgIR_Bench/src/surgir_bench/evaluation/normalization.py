"""Answer normalisation (frozen with configs/answer_aliases.json, version recorded in every evaluation).

L1 -> family name of the GT vocabulary (exact alias, else head-noun rule) or None (unmapped).
L2 -> canonical token bag (text rules + per-type approved aliases; word order ignored; variant words
      and generic descriptors removed; head noun completed from the predicted L1 when missing).
L3 -> structured attributes (curvature, length_mm, tip_size_mm, gauge, tooth_pattern, locking,
      prong_count, and other attributes) by deterministic regular expressions.
No fuzzy matching anywhere: two strings match only if their canonical forms are identical.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from ..common import read_json, sha256_file

UNKNOWN_VALUES = {"unknown", "unk", "n a", "na", "none", "null", "not applicable", "not determinable", "undeterminable",
                  "undetermined", "indeterminate", "cannot be determined", "can t be determined", "cannot determine",
                  "not determined", "unclear", "uncertain", "unspecified", "not specified", "not visible", "not identifiable",
                  "unidentifiable", "not available", ""}

ATTRIBUTE_GROUPS = {"curvature": "curvature", "length_mm": "length", "tip_size_mm": "tip_size", "gauge": "tip_size",
                    "tooth_pattern": "tooth_pattern", "locking": "locking", "prong_count": "prong_count"}
REPORT_GROUPS = ("curvature", "length", "tip_size", "tooth_pattern", "locking", "prong_count", "other")
SIZE_KEYS = {"length_mm", "tip_size_mm", "gauge", "blade_size_mm"}
_UNICODE_FRACTIONS = {"½": " 1/2", "¼": " 1/4", "¾": " 3/4", "⅛": " 1/8", "⅜": " 3/8", "⅝": " 5/8", "⅞": " 7/8",
                      "⅓": " 1/3", "⅔": " 2/3"}
_NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
                 "single": 1, "double": 2, "triple": 3}


def fold(s: str) -> str:
    for k, v in _UNICODE_FRACTIONS.items():            # before NFKD, which would turn '¼' into '1⁄4'
        s = s.replace(k, v)
    s = unicodedata.normalize("NFKD", s).replace("\u2044", "/")
    return "".join(c for c in s if not unicodedata.combining(c))


def basic_text(s: str | None, keep_parens: bool = False) -> str:
    """lower-case, accents folded, apostrophes removed, (parenthesised text) removed, punctuation -> space."""
    if s is None:
        return ""
    t = fold(str(s)).lower()
    for k, v in _UNICODE_FRACTIONS.items():
        t = t.replace(k, v)
    t = re.sub(r"['’`´]", "", t)
    if not keep_parens:
        t = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", t)
    t = re.sub(r"[-/_.,:;!?\"“”()\[\]{}+&*|]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def is_unknown(v) -> bool:
    if v is None:
        return False                      # missing is not "Unknown" (counted separately)
    t = basic_text(v)
    return t in UNKNOWN_VALUES or t.startswith("unknown")


@dataclass
class Aliases:
    version: str
    sha256: str
    phrase: list[tuple[re.Pattern, str]]
    token: dict[str, str]
    l2_drop: set[str]
    attr_drop: set[str]
    families: dict[str, dict]
    l1_alias: dict[str, str]
    l1_heads: list[tuple[str, str]]            # (canonical head phrase, family), longest first
    l2_types: dict[str, set[str]]              # GT L2 name -> canonical forms (name + approved aliases)
    canon_to_l2: dict[str, str]
    l3_policy: dict
    pending: list[dict]


def _apply_text_aliases(t: str, al: "Aliases | None" = None, phrase=None, token=None) -> str:
    phrase = phrase if phrase is not None else al.phrase
    token = token if token is not None else al.token
    for pat, rep in phrase:
        t = pat.sub(rep, t)
    toks = [token.get(w, w) for w in t.split()]
    return " ".join(w for w in " ".join(toks).split() if w)


def load_aliases(path: Path) -> Aliases:
    d = read_json(path)
    tx = d["text"]
    phrase = [(re.compile(rf"\b{re.escape(k)}\b"), v) for k, v in sorted(tx["phrase_aliases"].items(), key=lambda kv: -len(kv[0]))]
    token = dict(tx["token_aliases"])
    norm = lambda s: _apply_text_aliases(basic_text(s), phrase=phrase, token=token)   # noqa: E731
    families = d["l1"]["families"]
    l1_alias, heads = {}, []
    for fam, spec in families.items():
        l1_alias[norm(fam)] = fam
        for a in spec.get("aliases", []):
            l1_alias[norm(a)] = fam
        for h in spec.get("head_terms", []):
            heads.append((norm(h), fam))
    heads.sort(key=lambda x: -len(x[0]))
    al = Aliases(version=d["version"], sha256=sha256_file(path), phrase=phrase, token=token,
                 l2_drop=set(tx["l2_descriptor_drop"]["tokens"]), attr_drop=set(tx["l2_attribute_drop"]["tokens"]),
                 families=families, l1_alias=l1_alias, l1_heads=heads, l2_types={}, canon_to_l2={},
                 l3_policy=d["l3"], pending=d.get("pending_review", []))
    for name, alts in d["l2"]["types"].items():
        forms = {l2_canonical(name, al)} | {l2_canonical(a, al) for a in alts}
        forms.discard(None)
        al.l2_types[name] = forms
        for f in forms:
            if f in al.canon_to_l2 and al.canon_to_l2[f] != name:
                raise ValueError(f"alias collision: canonical form '{f}' maps to both '{al.canon_to_l2[f]}' and '{name}'")
            al.canon_to_l2[f] = name
    return al


# --------------------------------------------------------------------------------------------- L1
def l1_family(v, al: Aliases) -> str | None:
    if v is None or is_unknown(v):
        return None
    t = _apply_text_aliases(basic_text(v), al)
    if t in al.l1_alias:
        return al.l1_alias[t]
    best, pos = None, -1
    for head, fam in al.l1_heads:                    # the head noun occurring LAST decides ("tissue forceps")
        for m in re.finditer(rf"\b{re.escape(head)}\b", t):
            if m.start() > pos:
                best, pos = fam, m.start()
    return best


# --------------------------------------------------------------------------------------------- L2
_MEASURE = re.compile(r"\d*\.?\d+\s*(?:\d+\s*/\s*\d+\s*)?(?:inches|inch|in\b|cm\b|mm\b|gauge\b|ga\b|g\b|\"|”|″)|"
                      r"\b(?:no|number|size)\s*\d+\b|#\s*\d+|\b\d+(?:\.\d+)?\b|\b\d+\s*x\s*\d+\b")
_HEAD_NOUNS = {"clamp", "forceps", "scissors", "holder", "retractor", "hook", "speculum", "cannula", "handle", "adapter",
               "depressor", "caliper", "marker", "hemostat", "rake", "serrefine", "pickups", "pickup"}


def l2_canonical(v, al: Aliases, pred_family: str | None = None) -> str | None:
    if v is None or is_unknown(v):
        return None
    raw = fold(str(v)).lower()
    for k, rep in _UNICODE_FRACTIONS.items():
        raw = raw.replace(k, rep)
    raw = _MEASURE.sub(" ", raw)
    t = _apply_text_aliases(basic_text(raw), al)
    toks = [w for w in t.split() if w not in al.l2_drop and w not in al.attr_drop]
    if not toks:
        return None
    if pred_family and not (_HEAD_NOUNS & set(toks)):
        heads = al.families.get(pred_family, {}).get("head_terms", [])
        if heads:
            toks += _apply_text_aliases(basic_text(heads[0]), al).split()
    return " ".join(sorted(toks))


def l2_match(pred_l2, pred_family: str | None, gt_l2: str, al: Aliases) -> bool:
    c = l2_canonical(pred_l2, al, pred_family)
    return c is not None and c in al.l2_types.get(gt_l2, set())


def l2_to_vocab(pred_l2, pred_family: str | None, al: Aliases) -> str | None:
    """Map a prediction onto the GT L2 vocabulary (None if it names no GT type)."""
    c = l2_canonical(pred_l2, al, pred_family)
    return al.canon_to_l2.get(c) if c else None


# --------------------------------------------------------------------------------------------- L3
_NUM = r"(\d*\.\d+|\d+(?:\.\d+)?)"
_INCH_UNIT = r"(?:inches|inch|in\b\.?|\"|”|″|'')"
_P = {
    "inch_mixed": re.compile(rf"(\d+)\s*(?:-|\s)\s*(\d+)\s*/\s*(\d+)\s*-?\s*{_INCH_UNIT}"),
    "inch_frac": re.compile(rf"(?<![\d.])(\d+)\s*/\s*(\d+)\s*-?\s*{_INCH_UNIT}"),
    "inch": re.compile(rf"{_NUM}\s*-?\s*{_INCH_UNIT}"),
    "cm": re.compile(rf"{_NUM}\s*-?\s*cm\b"),
    "mm_blade": re.compile(rf"{_NUM}\s*-?\s*mm\s*-?\s*(?:wide\s+|long\s+)?blades?\b"),
    "mm_tip": re.compile(rf"{_NUM}\s*-?\s*mm\s*-?\s*(?:wide\s+|diameter\s+)?tips?\b"),
    "mm": re.compile(rf"{_NUM}\s*-?\s*mm\b"),
    "gauge": re.compile(r"(\d+)\s*-?\s*(?:gauge|ga\b|g\b)"),
    "angle": re.compile(rf"{_NUM}\s*(?:°|-?\s*deg(?:ree)?s?\b)"),
    "prong": re.compile(r"\b(\d+|one|two|three|four|five|six|seven|eight)\s*-?\s*(?:prong(?:s|ed)?|tine(?:s|d)?)\b"),
    "prong_teeth": re.compile(r"(?<![x:]\s)(?<![x:])\b([2-9]|two|three|four|five|six|seven|eight)\s*-?\s*(?:teeth|tooth(?:ed)?)\b(?!\s*x)"),
    "size_no": re.compile(r"(?:\bno\b\.?|\bnumber\b|#|\bsize\b)\s*(\d+)\b"),
}
_CATEGORICAL = [   # (key, value, regex) - applied in order; matched text is blanked so it cannot match twice
    ("tooth_pattern", "toothed", r"\b\d\s*(?:x|:)\s*\d\b(?:\s*teeth)?|\brat\s*-?\s*tooth(?:ed)?\b"),
    ("tooth_pattern", "smooth", r"\bnon\s*-?\s*toothed\b|\bwithout teeth\b|\bno teeth\b|\btoothless\b|\buntoothed\b"),
    ("tooth_pattern", "toothed", r"\btoothed\b|\bwith teeth\b|\bw/?\s+teeth\b|\bteeth\b"),
    ("tooth_pattern", "smooth", r"\bsmooth\b"),
    ("tooth_pattern", "serrated", r"\bserrat(?:ed|ion|ions)\b"),
    ("locking", "non_locking", r"\bnon\s*-?\s*locking\b|\bwithout (?:a )?(?:lock|ratchet)\b|\bno (?:lock|ratchet)\b|\bunlocked\b"),
    ("locking", "locking", r"\blocking\b|\bwith (?:a )?(?:lock|ratchet)\b|\bratchet(?:ed|ing|s)?\b|\block\b"),
    ("curvature", "angled", r"\bright\s*-?\s*angled?\b"),
    ("curvature", "curved", r"\bcurved?\b|\bcurving\b"),
    ("curvature", "straight", r"\bstraight\b"),
    ("curvature", "angled", r"\bangled\b|\bangulated\b|\bangle\b"),
    ("tip_shape", "blunt", r"\bblunt\b|\bdull\b|\brounded\b"),
    ("tip_shape", "sharp", r"\bsharp\b|\bpointed\b"),
    ("tip_type", "thoracic", r"\bthoracic\b"),
    ("tip_type", "petit_point", r"\bpetite?\s*-?\s*point\b"),
    ("tip_type", "regular", r"\bregular\b"),
    ("delicacy", "extra_delicate", r"\bextra\s*-?\s*delicate\b|\bx\s*-?\s*delicate\b|\bextra\s*-?\s*fine\b"),
    ("delicacy", "delicate", r"\bdelicate\b"),
    ("delicacy", "standard", r"\bstandard\b"),
    ("size_class", "small", r"\bsmall\b|\bsm\b|\bmini\b"),
    ("size_class", "medium", r"\bmedium\b"),
    ("size_class", "large", r"\blarge\b|\blg\b"),
    ("connector", "female", r"\bfemale\b"),
    ("connector", "male", r"\bmale\b"),
    ("material", "plastic", r"\bplastic\b"),
    ("material", "metal", r"\bstainless\s+steel\b|\bsteel\b|\bmetal(?:lic)?\b"),
    ("material", "titanium", r"\btitanium\b"),
    ("color", "white", r"\bwhite\b"),
    ("color", "other", r"\b(?:black|blue|green|red|yellow|clear|transparent|grey|gray)\b"),
    ("ends", "double_ended", r"\bdouble\s*-?\s*end(?:ed)?\b|\btwo\s*-?\s*ended\b"),
    ("ends", "single_ended", r"\bsingle\s*-?\s*end(?:ed)?\b"),
    ("patient", "adult", r"\badult\b"),
    ("patient", "pediatric", r"\bpa?ediatric\b|\bchild(?:ren)?\b|\binfant\b"),
    ("wire", "heavy", r"\bheavy\s*-?\s*wire\b"),
    ("wire_shape", "v", r"\bv\s*-?\s*wire\b|\bv\s*-?\s*shaped\b"),
    ("adjustable", True, r"\badjustable\b"),
    ("collet_screw", True, r"\bcollet\b"),
    ("handle_length", "long", r"\blong\b"),
    ("handle_length", "short", r"\bshort\b"),
]
_CAT = [(k, v, re.compile(p)) for k, v, p in _CATEGORICAL]
_STOP = {"with", "w", "and", "or", "the", "a", "of", "tip", "tips", "jaw", "jaws", "blade", "blades", "lid", "screw", "handle",
         "on", "flat", "slightly", "both", "end", "ends", "length", "shape", "shaped", "type", "design", "pattern", "version",
         "model", "approx", "approximately", "about", "overall", "wire", "in", "mm", "cm", "inch", "is", "are", "to", "for"}
CONFLICT = "__conflict__"


def _add(attrs: dict, key: str, value) -> None:
    if key in attrs and attrs[key] != value:
        attrs[key] = CONFLICT
    else:
        attrs.setdefault(key, value)


def parse_l3(v) -> dict:
    """-> {"attributes": {...}, "lengths": [{"mm", "unit"}], "unparsed": [...], "unknown": bool, "empty": bool}"""
    out = {"attributes": {}, "lengths": [], "unparsed": [], "unknown": False, "empty": v is None}
    if v is None:
        return out
    if is_unknown(v):
        out["unknown"] = True
        return out
    s = fold(str(v)).lower()
    for k, rep in _UNICODE_FRACTIONS.items():
        s = s.replace(k, rep)
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)             # decimal comma
    A = out["attributes"]

    def take(pat, fn):
        nonlocal s
        for m in list(pat.finditer(s)):
            fn(m)
        s = pat.sub(" ", s)

    take(_P["inch_mixed"], lambda m: out["lengths"].append({"mm": (int(m[1]) + int(m[2]) / int(m[3])) * 25.4, "unit": "in"}))
    take(_P["inch_frac"], lambda m: out["lengths"].append({"mm": int(m[1]) / int(m[2]) * 25.4, "unit": "in"}))
    take(_P["inch"], lambda m: out["lengths"].append({"mm": float(m[1]) * 25.4, "unit": "in"}))
    take(_P["cm"], lambda m: out["lengths"].append({"mm": float(m[1]) * 10.0, "unit": "cm"}))
    take(_P["mm_blade"], lambda m: _add(A, "blade_size_mm", float(m[1])))
    take(_P["mm_tip"], lambda m: _add(A, "tip_size_mm", float(m[1])))

    def bare_mm(m):
        x = float(m[1])
        if x < 3.0:
            _add(A, "tip_size_mm", x)
        elif x >= 40.0:
            out["lengths"].append({"mm": x, "unit": "mm"})
        else:
            _add(A, "dimension_mm", x)
    take(_P["mm"], bare_mm)
    take(_P["gauge"], lambda m: _add(A, "gauge", int(m[1])))
    take(_P["angle"], lambda m: _add(A, "angle_deg", float(m[1])))
    take(_P["prong"], lambda m: _add(A, "prong_count", int(_NUMBER_WORDS.get(m[1], m[1]))))
    take(_P["prong_teeth"], lambda m: _add(A, "prong_count", int(_NUMBER_WORDS.get(m[1], m[1]))))
    take(_P["size_no"], lambda m: _add(A, "size_number", int(m[1])))
    for key, val, pat in _CAT:
        if pat.search(s):
            if key == "curvature" and val == "angled" and re.search(r"\bright\s*-?\s*angled?\b", s):
                _add(A, "angle_deg", 90.0)
            _add(A, key, val)
            s = pat.sub(" ", s)
    for m in re.finditer(r"(?<![\d.])(\d+)(?![\d.])", s):   # remaining standalone integer = model / size number ("3, Long")
        _add(A, "size_number", int(m[1]))
    s = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s)
    if out["lengths"]:
        A["length_mm"] = out["lengths"][0]["mm"]
    out["unparsed"] = [w for w in re.sub(r"[^a-z0-9 ]", " ", s).split() if w not in _STOP]
    return out


def compare_l3(gt: dict, pred: dict, policy: dict) -> dict:
    """Per GT attribute: correct | wrong | missing. strict = all correct."""
    lp = policy["length"]
    res, wrong_keys, missing_keys = {}, [], []
    ga, pa = gt["attributes"], pred["attributes"]
    for k, gv in ga.items():
        if k == "length_mm":
            if not pred["lengths"]:
                st = "missing"
            else:
                ok = []
                for L in pred["lengths"]:
                    d = abs(L["mm"] - gv)
                    ok.append(d <= lp["same_unit_abs_tolerance_mm"] if L["unit"] == "in"
                              else d <= lp["metric_vs_inch_relative_tolerance"] * gv)
                st = "correct" if all(ok) else "wrong"
            res[k] = st
        else:
            pv = pa.get(k)
            if pv is None:
                st = "missing"
            elif pv == CONFLICT:
                st = "wrong"
            elif k == "tip_size_mm":
                st = "correct" if abs(pv - gv) <= policy["tip_size_mm_abs_tolerance"] else "wrong"
            elif k == "blade_size_mm":
                st = "correct" if abs(pv - gv) <= policy["blade_size_mm_abs_tolerance"] else "wrong"
            elif k == "angle_deg":
                st = "correct" if abs(pv - gv) <= policy["angle_deg_abs_tolerance"] else "wrong"
            else:
                st = "correct" if pv == gv else "wrong"
            res[k] = st
        (wrong_keys if res[k] == "wrong" else missing_keys if res[k] == "missing" else []).append(k)
    length_exact = None
    if "length_mm" in ga:
        length_exact = bool(pred["lengths"]) and all(abs(L["mm"] - ga["length_mm"]) <= lp["same_unit_abs_tolerance_mm"] for L in pred["lengths"])
    extra = sorted(k for k in pa if k not in ga and k != "dimension_mm")
    return {"per_attribute": res, "strict": bool(ga) and not wrong_keys and not missing_keys, "wrong": wrong_keys,
            "missing": missing_keys, "extra_predicted": extra, "length_exact": length_exact}


def attribute_group(key: str) -> str:
    return ATTRIBUTE_GROUPS.get(key, "other")
