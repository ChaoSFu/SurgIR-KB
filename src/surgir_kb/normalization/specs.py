"""Rule-based specification normalisation.

Every parser returns a list of ``Parsed`` items. Each keeps the raw evidence string and, for unit
conversions, the conversion rule, so the original value can always be recovered.
Units: lengths in mm (inch * 25.4, cm * 10), angles in degree, gauge kept in its own system.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

from ..common.core import clean_text

INCH_MM = 25.4


@dataclass
class Parsed:
    attribute: str
    value: Any
    unit: str | None = None
    conversion: dict | None = None
    evidence: str = ""
    note: str | None = None
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- numbers & units
_FRAC = r"(?:(\d+)\s*[- ]\s*)?(\d+)\s*/\s*(\d+)"       # 5-1/2 | 5 1/2 | 3/8
_DEC = r"(\d+(?:[.,]\d+)?)"
_UNIT = r"(mm|cm|inches|inch|in\b|\"|″|''|”)"
MEAS_RE = re.compile(rf"(?:{_FRAC}|{_DEC})\s*{_UNIT}", re.I)


def _num_from_match(m: re.Match) -> float:
    whole, num, den, dec = m.group(1), m.group(2), m.group(3), m.group(4)
    if num and den:
        return (int(whole) if whole else 0) + float(Fraction(int(num), int(den)))
    return float(dec.replace(",", "."))


def _to_mm(value: float, unit: str) -> tuple[float, dict | None]:
    u = unit.lower()
    if u == "mm":
        return round(value, 2), None
    if u == "cm":
        return round(value * 10, 2), {"from_value": value, "from_unit": "cm", "rule": "cm*10"}
    return round(value * INCH_MM, 2), {"from_value": value, "from_unit": "inch", "rule": "inch*25.4"}


def parse_length(text: str, attribute: str) -> list[Parsed]:
    t = clean_text(text)
    m = MEAS_RE.search(t)
    if not m:
        return []
    v, unit = _num_from_match(m), m.group(5)
    mm, conv = _to_mm(v, unit)
    return [Parsed(attribute, mm, "mm", conv, evidence=t)]


def parse_length_mm_number(text: str, attribute: str) -> list[Parsed]:
    t = clean_text(text)
    m = re.fullmatch(r"(\d+(?:\.\d+)?)", t)
    if not m:
        return parse_length(t, attribute)
    return [Parsed(attribute, round(float(m.group(1)), 2), "mm", None, evidence=t, note="label states mm")]


def parse_length_inch(text: str, attribute: str) -> list[Parsed]:
    t = clean_text(text)
    m = MEAS_RE.search(t)
    if not m:
        m2 = re.fullmatch(r"(\d+(?:\.\d+)?)", t)
        if not m2:
            return []
        v = float(m2.group(1))
    else:
        if m.group(5).lower() in ("mm", "cm"):
            return []
        v = _num_from_match(m)
    return [Parsed(attribute, round(v, 4), "in", {"to_mm": round(v * INCH_MM, 2), "rule": "inch*25.4"}, evidence=t)]


# ----------------------------------------------------------------------------- categorical vocab
CURV_WORDS = [
    (r"\bdouble[- ]curved\b", "double_curved"),
    (r"\bcurved (?:on flat|sideways|to (?:the )?(?:left|right))\b|\bside[- ]?curved\b|\bsidecvd\b", "curved_sideways"),
    (r"\bbayonet(?:[- ]shaped)?\b", "bayonet"),
    (r"\bright[- ]angled?\b", "angled"),
    (r"\bangled\b|\bangular\b|\bang\b", "angled"),
    (r"\b(?:slightly |strongly |gently )?curved\b|\bcvd\b", "curved"),
    (r"\bstraight\b|\bstr\b", "straight"),
]
ANGLE_RE = re.compile(r"(\d{1,3})\s*(?:°|deg\b|degrees?\b)", re.I)


def parse_curvature(text: str, attribute: str = "curvature", optional: bool = False) -> list[Parsed]:
    t = clean_text(text).lower()
    found = []
    rest = t
    for pat, val in CURV_WORDS:
        if re.search(pat, rest):
            found.append(val)
            rest = re.sub(pat, " ", rest)
    out = []
    found = list(dict.fromkeys(found))
    if len(found) == 1:
        out.append(Parsed(attribute, found[0], None, evidence=clean_text(text)))
    # several curvature terms in one statement ('straight/curved shaft', 'curved, angled shank') are
    # ambiguous about the working end -> no fact is emitted
    am = ANGLE_RE.search(t)
    if am and attribute == "curvature":
        out.append(Parsed("angle_deg", int(am.group(1)), "degree", evidence=clean_text(text)))
    if not out and not optional:
        return []
    return out


TIP_RE = re.compile(r"\b(sharp|blunt|sh|bl|s|b)\s*[/,]\s*(sharp|blunt|sh|bl|s|b)\b", re.I)
_TIP_MAP = {"sharp": "sharp", "sh": "sharp", "s": "sharp", "blunt": "blunt", "bl": "blunt", "b": "blunt"}


def parse_tip_profile(text: str, attribute: str = "tip_profile") -> list[Parsed]:
    t = clean_text(text)
    m = TIP_RE.search(t)
    if not m:
        return []
    return [Parsed("tip_profile", f"{_TIP_MAP[m.group(1).lower()]}/{_TIP_MAP[m.group(2).lower()]}", evidence=t)]


TEETH_RE = re.compile(r"\b(\d)\s*[x×]\s*(\d)\s*(?:teeth|tooth|prongs?)\b", re.I)


def parse_jaw_surface(text: str, attribute: str = "jaw_profile") -> list[Parsed]:
    t = clean_text(text)
    lt = t.lower()
    out: list[Parsed] = []
    m = TEETH_RE.search(lt)
    if m:
        kind = "prong" if "prong" in m.group(0) else "teeth"
        out.append(Parsed("teeth_pattern" if kind == "teeth" else "prong_pattern", f"{m.group(1)}x{m.group(2)}", evidence=t))
        if kind == "teeth":
            out.append(Parsed("toothed", True, evidence=t))
    elif re.search(r"\bwithout teeth\b|\bnon[- ]?toothed\b|\btoothless\b", lt):
        out.append(Parsed("toothed", False, evidence=t))
    elif re.search(r"\bwith teeth\b|\btoothed\b|\bw teeth\b|\bdelicate teeth\b", lt):
        out.append(Parsed("toothed", True, evidence=t))
    if re.search(r"cross[- ]serrat", lt):
        out.append(Parsed("jaw_surface", "serrated", evidence=t))
        out.append(Parsed("serration_pattern", "cross", evidence=t))
    elif re.search(r"longitudinal(?:ly)? serrat", lt):
        out.append(Parsed("jaw_surface", "serrated", evidence=t))
        out.append(Parsed("serration_pattern", "longitudinal", evidence=t))
    elif re.search(r"\bserrat", lt):
        out.append(Parsed("jaw_surface", "serrated", evidence=t))
    elif re.search(r"\batraumatic\b|\bdebakey\b(?= (?:jaw|teeth|serration))", lt):
        out.append(Parsed("jaw_surface", "atraumatic", evidence=t))
    elif re.search(r"\bsmooth\b", lt):
        out.append(Parsed("jaw_surface", "smooth", evidence=t))
    if re.search(r"tying platform", lt):
        out.append(Parsed("tying_platform", True, evidence=t))
    if re.search(r"fenestrat", lt):
        out.append(Parsed("fenestrated", True, evidence=t))
    out += [p for p in parse_tip_profile(t) if not out or attribute == "jaw_profile"]
    return out


def parse_tip_config(text: str, attribute: str = "tip_config") -> list[Parsed]:
    out = parse_jaw_surface(text, attribute)
    if re.search(r"\bblade\b", text, re.I):
        out.append(Parsed("working_end_type", "blade", evidence=clean_text(text)))
    return out


def parse_scissor_tip(text: str, attribute: str = "scissor_tip") -> list[Parsed]:
    """KLS 'Scissor tip' options mix curvature and tip profile ('Curved', 'Blunt, blunt, straight')."""
    out = parse_curvature(text, "curvature", optional=True) + parse_tip_profile(text)
    return out


def parse_pattern_weight(text: str, attribute: str = "pattern_weight") -> list[Parsed]:
    lt = clean_text(text).lower()
    for pat, val in [(r"extra[- ]?delicate|x[- ]delicate|very delicate|ultra[- ]delicate", "extra_delicate"),
                     (r"\bdelicate\b|\bfine\b", "delicate"), (r"\bheavy\b|\bstrong\b", "heavy"), (r"\bstandard\b", "standard")]:
        if re.search(pat, lt):
            return [Parsed("pattern_weight", val, evidence=clean_text(text))]
    return []


def parse_handle(text: str, attribute: str = "handle_design") -> list[Parsed]:
    t = clean_text(text)
    lt = t.lower()
    out = []
    for pat, val in [(r"ring handle|finger rings?|ring", "ring_handle"), (r"flat handle", "flat_handle"),
                     (r"round handle|round body", "round_handle"), (r"spring handle|spring", "spring_handle"),
                     (r"t[- ]handle", "t_handle"), (r"octagonal", "octagonal_handle")]:
        if re.search(pat, lt):
            out.append(Parsed("handle_design", val, evidence=t))
            break
    out += parse_locking(t)
    if re.search(r"\bgold\b", lt):
        out.append(Parsed("gold_handle_marking", True, evidence=t,
                          note="manufacturer colour coding (commonly tungsten-carbide inserts); not interpreted further"))
    return out


def parse_locking(text: str, attribute: str = "locking_mechanism") -> list[Parsed]:
    lt = clean_text(text).lower()
    if re.search(r"without (?:ratchet|lock)|non[- ]?locking|no ratchet|w/?o (?:ratchet|lock)", lt):
        return [Parsed("locking_mechanism", "none", evidence=clean_text(text))]
    if re.search(r"\bratchet(?:ed)?\b", lt):
        return [Parsed("locking_mechanism", "ratchet", evidence=clean_text(text))]
    if re.search(r"\blocking\b|\bwith lock\b|\block\b(?! nut)", lt) and not re.search(r"screw[- ]lock|box[- ]lock|pin[- ]lock", lt):
        return [Parsed("locking_mechanism", "locking_catch", evidence=clean_text(text))]
    return []


def parse_joint(text: str) -> list[Parsed]:
    lt = clean_text(text).lower()
    for pat, val in [(r"screw[- ]lock|screw joint", "screw_joint"), (r"box[- ]lock|box joint", "box_joint"),
                     (r"pin[- ]lock", "pin_joint")]:
        if re.search(pat, lt):
            return [Parsed("joint_type", val, evidence=clean_text(text))]
    return []


def parse_material(text: str, attribute: str = "material") -> list[Parsed]:
    lt = clean_text(text).lower()
    out = []
    if "stainless" in lt:
        out.append(Parsed("material", "stainless_steel", evidence=clean_text(text)))
    if "titanium" in lt:
        out.append(Parsed("material", "titanium", evidence=clean_text(text)))
    if "tungsten carbide" in lt or re.search(r"\btc\b", lt):
        out.append(Parsed("tungsten_carbide_inserts", True, evidence=clean_text(text)))
    return out


def parse_yes_no(text: str, attribute: str) -> list[Parsed]:
    lt = clean_text(text).lower()
    if lt in ("yes", "y", "true"):
        return [Parsed(attribute, True, evidence=clean_text(text))]
    if lt in ("no", "n", "false"):
        return [Parsed(attribute, False, evidence=clean_text(text))]
    return []


def parse_eponym(text: str, attribute: str = "eponym") -> list[Parsed]:
    t = clean_text(text).lower().replace("–", "-")
    return [Parsed("eponym", t, evidence=clean_text(text))] if t else []


def parse_lower_text(text: str, attribute: str) -> list[Parsed]:
    t = clean_text(text)
    return [Parsed(attribute, t.lower(), evidence=t)] if t else []


def parse_list_text(text: str, attribute: str) -> list[Parsed]:
    t = clean_text(text)
    items = [clean_text(x).lower() for x in re.split(r",(?![^()]*\))", t) if clean_text(x)]
    return [Parsed(attribute, sorted(set(items)), evidence=t)] if items else []


def parse_weight(text: str, attribute: str = "weight") -> list[Parsed]:
    t = clean_text(text)
    m = re.search(r"(\d+(?:[.,]\d+)?)\s*(kg|g)\b", t, re.I)
    if not m:
        return []
    v = float(m.group(1).replace(",", "."))
    g = v * 1000 if m.group(2).lower() == "kg" else v
    return [Parsed("weight", round(g, 2), "g", {"from_value": v, "from_unit": m.group(2).lower()} if m.group(2).lower() == "kg" else None, evidence=t)]


PARSERS: dict[str, Callable[..., list[Parsed]]] = {
    "length": parse_length, "length_mm_number": parse_length_mm_number, "length_inch": parse_length_inch,
    "curvature": lambda t, a: parse_curvature(t, a), "curvature_optional": lambda t, a: parse_curvature(t, a, optional=True),
    "scissor_tip": parse_scissor_tip, "tip_profile": parse_tip_profile, "tip_config": parse_tip_config,
    "jaw_surface": parse_jaw_surface, "pattern_weight": parse_pattern_weight, "handle": parse_handle,
    "material": parse_material, "yes_no": parse_yes_no, "eponym": parse_eponym, "lower_text": parse_lower_text,
    "list_text": parse_list_text, "weight": parse_weight,
}


# ----------------------------------------------------------------------------- free text (titles)
CTX_ATTR = [
    (r"jaw depth|blade depth|depth", "jaw_or_blade_depth"),
    (r"jaw width|blade width|width", "jaw_or_blade_width"),
    (r"jaw length", "jaw_length"),
    (r"blade length", "blade_length"),
    (r"working length|work\.? length", "working_length"),
    (r"pitch", "serration_pitch"),
    (r"diameter|dia\.?|ø", "diameter"),
    (r"overall length|total length|length", "overall_length"),
]
AFTER_ATTR = [
    (r"^\s*(?:wide\s+)?teeth\b", "teeth_size"),
    (r"^\s*tips?\b|^\s*tip width", "tip_width"),
    (r"^\s*pitch\b", "serration_pitch"),
    (r"^\s*(?:jaws?|blades?)\b", "jaw_length"),
    (r"^\s*long\b", None),          # ambiguous ('4mm Long') -> not assigned
    (r"^\s*(?:x|×)\s*\d", None),     # dimension pairs '3/8" x 1-1/8"' -> not assigned
    (r"^\s*(?:stop|shaft|working)", None),
]


# Manufacturer statements about the instrument TYPE (not the SKU), e.g. Sklar:
# "The jaws of Kelly Forceps are 1/3 the length of the shanks and serrations are 1/2 the length of the jaws."
TYPE_CLAIMS = [
    (r"serrations? (?:are |run |extend )?(?:only )?(?:1/2|one[- ]half|half) (?:the length )?of the jaws?", "serration_extent", "half_of_jaw"),
    (r"serrations? (?:are |run |extend )?(?:along )?(?:the )?(?:entire|full|whole) length of the jaws?", "serration_extent", "full_jaw"),
    (r"jaws?(?: of [a-z \-]+?)? (?:are )?(?:1/3|one[- ]third) (?:the )?length of the shanks?", "jaw_to_shank_length_ratio", "1/3"),
    (r"jaws? (?:are )?(?:1/2|one[- ]half|half) (?:the )?length of the shanks?", "jaw_to_shank_length_ratio", "1/2"),
    (r"\bhorizontal serrations?\b|\btransverse serrations?\b", "serration_pattern", "transverse"),
    (r"\blongitudinal serrations?\b", "serration_pattern", "longitudinal"),
    (r"\bratchet(?:ed)?\b", "locking_mechanism", "ratchet"),
    (r"\bwide (?:fine[- ]tooth |fine )?jaws?\b", "jaw_width_qualitative", "wide"),
    (r"\bfine[- ]tooth(?:ed)? jaws?\b", "jaw_surface", "fine_teeth"),
    (r"\bbevel(?:l)?ed blades?\b", "blade_edge", "beveled"),
]


def parse_type_statements(text: str) -> list[Parsed]:
    """Sentences of an official description that describe the instrument type (not 'This product')."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+", clean_text(text)):
        if re.search(r"\bthis (?:product|item)\b", sent, re.I):
            continue
        for pat, attr, val in TYPE_CLAIMS:
            if re.search(pat, sent, re.I):
                out.append(Parsed(attr, val, evidence=sent, extra={"scope": "type"},
                                  note="manufacturer statement about the instrument type"))
    return out


def parse_free_text(text: str, label: str) -> list[Parsed]:
    """Extract SKU-level facts from an official title / short spec text.

    Conservative: a measurement is assigned to an attribute only from an explicit context word or
    the title convention '<length> mm (<inch>")' / leading inch length. Ambiguous measurements are
    skipped (kept in raw text)."""
    t = clean_text(text)
    if not t:
        return []
    lt = t.lower()
    out: list[Parsed] = []
    if label == "description":
        # only explicit SKU statements; generic type statements ('available curved or straight') are skipped
        sents = re.split(r"(?<=[.!?])\s+", t)
        sku_sents = [s for s in sents if re.search(r"\bthis (?:product|instrument|item)\b", s, re.I)]
        for s in sku_sents:
            m = re.search(r"overall length of\s*([^,.;]+?)(?:\.|,|;| and|$)", s, re.I)
            if m:
                out += parse_length(m.group(1), "overall_length")
            out += parse_curvature(s, "curvature", optional=True)
            m2 = re.search(rf"(?:{_DEC})\s*mm\s*tips?\b", s, re.I)
            if m2:
                out.append(Parsed("tip_width", float(m2.group(1).replace(",", ".")), "mm", evidence=s))
            out += [p for p in parse_jaw_surface(s) if p.attribute in ("teeth_pattern", "toothed", "tying_platform")]
        out += parse_type_statements(t)
        for p in out:
            p.evidence = p.evidence or t
        return out
    # measurements with context
    overall_done = False
    explicit_length = bool(re.search(r"(?:overall |total )?length[:\s]*\d", lt))
    for m in MEAS_RE.finditer(t):
        before = lt[max(0, m.start() - 24): m.start()]
        after = lt[m.end(): m.end() + 14]
        v, unit = _num_from_match(m), m.group(5)
        attr = None
        assigned = False
        if re.search(r"(?:x|×)\s*$", before):   # second member of an 'A x B' dimension pair -> ambiguous
            continue
        for pat, a in AFTER_ATTR:
            if re.search(pat, after):
                attr, assigned = a, True
                break
        if not assigned and re.search(r"tip:?\s*[a-z/ ]{0,20},?\s*width\W*$", before):
            attr, assigned = "tip_width", True        # 'tip: sharp, width: 2 mm' -> width of the tip
        if not assigned:
            for pat, a in CTX_ATTR:
                if re.search(pat + r"\W*$", before) or (a == "overall_length" and re.search(r"length\W*$", before)):
                    attr, assigned = a, True
                    break
        if not assigned:
            # title convention: first stand-alone length >= 40 mm is the overall length;
            # an inch value in parentheses right after it is the nominal inch length
            mm, _ = _to_mm(v, unit)
            if before.rstrip().endswith("(") and unit.lower() not in ("mm", "cm") and overall_done:
                out.append(Parsed("nominal_length_in", round(v, 4), "in", {"to_mm": round(v * INCH_MM, 2), "rule": "inch*25.4"},
                                  evidence=t))
                continue
            if mm >= 40 and not overall_done and not explicit_length:
                attr = "overall_length"
        if attr is None:
            continue
        if attr == "overall_length":
            if overall_done:
                continue
            overall_done = True
        mm, conv = _to_mm(v, unit)
        out.append(Parsed(attr, mm, "mm", conv, evidence=t))
    out += parse_curvature(t, "curvature", optional=True)
    out += [p for p in parse_jaw_surface(t)]
    out += parse_pattern_weight(t) if re.search(r"delicate|heavy|standard pattern|heavy pattern", lt) else []
    out += parse_locking(t)
    out += parse_joint(t)
    fm = re.search(r"\bfig\.?\s*(0{1,4}|\d+)\b", lt)
    if fm:
        out.append(Parsed("figure_size", f"fig. {fm.group(1)}", evidence=t))
    pm = re.search(r"\b(\d)\s*(?:sharp|blunt|dull)?\s*prongs?\b", lt)
    if pm and not TEETH_RE.search(lt):
        out.append(Parsed("prong_count", int(pm.group(1)), evidence=t))
    pt = re.search(r"\b(sharp|blunt|dull|semi[- ]sharp)\s*(?:prongs?|tines?)\b|prongs?\s*(sharp|blunt|dull)", lt)
    if pt:
        out.append(Parsed("prong_tip", (pt.group(1) or pt.group(2)).replace("dull", "blunt"), evidence=t))
    hm = re.search(r"(?:handle|no\.?|#)\s*(?:no\.?|#)?\s*(\d{1,2})\b", lt)
    if hm and re.search(r"scalpel|knife|blade handle|bp handle", lt):
        out.append(Parsed("handle_number", int(hm.group(1)), evidence=t))
    gm = re.search(r"\b(\d{2})\s*(?:g|ga|gauge)\b", lt)
    if gm:
        out.append(Parsed("gauge", int(gm.group(1)), "gauge", evidence=t))
    if re.search(r"\btc\b|tungsten carbide", lt):
        out.append(Parsed("tungsten_carbide_inserts", True, evidence=t))
    for p in out:
        p.evidence = p.evidence or t
    return out
