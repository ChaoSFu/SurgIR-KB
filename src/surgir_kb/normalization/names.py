"""Instrument name normalisation and taxonomy mapping."""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from ..common.core import config_file, load_yaml

BRAND_WORDS = r"\b(sklar|merit|meritt?m|aesculap|b\.? braun|kls martin|durogrip|durotip|noir|supercut|aquila|blackline|tcc|tc gold|econo|surgical instrument)\b"


@lru_cache(maxsize=1)
def taxonomy() -> dict:
    t = load_yaml(config_file("taxonomy.yaml"))
    for ty in t["types"]:
        for k in ("match", "require", "exclude"):
            if ty.get(k):
                ty[f"_{k}"] = re.compile(ty[k], re.I)
    t["_rewrites"] = [(re.compile(a, re.I), b) for a, b in t.get("name_rewrites", [])]
    t["_fallback"] = [(re.compile(a, re.I), b) for a, b in t.get("family_fallback", [])]
    t["_by_id"] = {ty["id"]: ty for ty in t["types"]}
    return t


def normalize_name(name: str) -> str:
    s = unicodedata.normalize("NFKC", name or "")
    s = s.replace("®", " ").replace("™", " ").replace("’", "'").replace("–", "-").replace("″", '"')
    s = s.lower()
    s = re.sub(r"\bmerittm\b", "merit", s)
    s = re.sub(r"[,;:()\[\]]", " ", s)
    for pat, rep in taxonomy()["_rewrites"]:
        s = pat.sub(rep, s)
    s = re.sub(BRAND_WORDS, " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -")
    return s


def _match_type(ty: dict, text: str) -> bool:
    if not ty["_match"].search(text):
        return False
    if ty.get("_require") and not ty["_require"].search(text):
        return False
    if ty.get("_exclude") and ty["_exclude"].search(text):
        return False
    return True


def map_to_type(name: str, eponym: str | None = None, manufacturer_type: str | None = None,
                alternative_name: str | None = None) -> dict:
    """Return mapping dict: canonical_type_id, family, method, confidence, status, matched_on."""
    tax = taxonomy()
    nname = normalize_name(name)
    texts = [("name", nname)]
    if manufacturer_type:
        texts.append(("name+manufacturer_type", f"{nname} {normalize_name(manufacturer_type)}"))
    if alternative_name:
        texts.append(("alternative_name", normalize_name(alternative_name)))
    for where, text in texts:
        for ty in tax["types"]:
            if _match_type(ty, text):
                epo_ok = bool(eponym) and bool(ty["_match"].search(normalize_name(eponym)))
                conf = "high" if (where == "name" and epo_ok) else ("medium" if where == "name" else "low")
                return {"canonical_type_id": f"type:{ty['id']}", "family": ty["family"], "specialties": ty.get("specialties", []),
                        "method": f"rule:taxonomy_regex@{tax['version']}", "matched_on": where, "matched_pattern": ty["match"],
                        "eponym_field_agrees": epo_ok if eponym else None, "confidence": conf,
                        "status": "rule_matched_unreviewed", "normalized_name": nname}
    for pat, fam in tax["_fallback"]:
        if pat.search(nname):
            return {"canonical_type_id": None, "family": fam, "specialties": [], "method": "rule:family_fallback",
                    "matched_on": "name", "matched_pattern": pat.pattern, "eponym_field_agrees": None, "confidence": "low",
                    "status": "family_only_unmapped_type", "normalized_name": nname}
    return {"canonical_type_id": None, "family": None, "specialties": [], "method": "none", "matched_on": None,
            "matched_pattern": None, "eponym_field_agrees": None, "confidence": None, "status": "unmapped",
            "normalized_name": nname}


def type_info(type_id: str | None) -> dict | None:
    if not type_id:
        return None
    return taxonomy()["_by_id"].get(type_id.replace("type:", ""))
