"""Dataset coverage audit (stage `audit`) - the ONLY module that reads evaluation label lists.

Inputs : data/audit_inputs/ufg_sic_structure.txt, data/audit_inputs/hospi_tools_structure.txt
         (directory listings: only class NAMES are used; no evaluation image is read)
         built knowledge cards (product / type / part / discriminative)
Outputs: reports/audit/<dataset>_coverage.{json,csv,md}, reports/audit/summary.{json,md}

Status definitions (task section 13):
  FULL         exact canonical type + all parsed label specs matched by >=1 product + global image +
               part image + discriminative knowledge, and no unverifiable label qualifier
  PARTIAL      exact type + parsed specs matched, but some knowledge (image/part/discriminative) missing
               or a label qualifier cannot be verified
  APPROXIMATE  exact type but specs not matched, or only family-level / similar-type match
  MISSING      label interpreted, but no corresponding knowledge in the KB
  OUT_OF_SCOPE sets, trays, extra-image folders
  UNVERIFIED   label could not be interpreted to an instrument type
Approximate matches are never counted in the exact coverage metrics.
"""
from __future__ import annotations

import csv
import io
import logging
import re
from collections import Counter, defaultdict

from ..common.core import Config, config_file, load_yaml, read_jsonl, utc_now, write_json
from ..normalization.names import map_to_type, normalize_name, type_info

log = logging.getLogger("surgir_kb.audit")
INCH = 25.4
FRACS = {"12": 0.5, "14": 0.25, "34": 0.75, "18": 0.125, "38": 0.375, "58": 0.625, "78": 0.875}


# ----------------------------------------------------------------------------- label lists
def ufg_labels(path) -> list[dict]:
    seen = {}
    for l in open(path, encoding="utf-8"):
        parts = l.strip().strip("./").split("/")
        if len(parts) == 2 and parts[0].endswith("_fgvc12"):
            seen.setdefault(parts[1], []).append(parts[0].replace("_images_fgvc12", ""))
    return [{"dataset": "UFG-SIC", "label": k, "groups": v} for k, v in sorted(seen.items())]


def hospi_labels(path) -> list[dict]:
    paths = [l.strip().strip("./") for l in open(path, encoding="utf-8") if l.strip() not in (".", "")]
    leaves = [p for p in paths if not any(q.startswith(p + "/") for q in paths)]
    out = []
    for p in sorted(leaves):
        parts = p.split("/")
        out.append({"dataset": "HOSPI-Tools", "label": parts[-1], "groups": ["/".join(parts[:-1])], "path": p})
    return out


# ----------------------------------------------------------------------------- label interpretation
def _rules() -> dict:
    r = load_yaml(config_file("audit/label_rules.yaml"))
    r["_rw"] = [(re.compile(a, re.I), b) for a, b in r["rewrites"]]
    r["_oos"] = [(re.compile(a, re.I), why) for a, why in r["out_of_scope"]]
    sc = r["system_component"]
    r["_sys"] = re.compile("|".join(sc) if isinstance(sc, list) else sc, re.I)
    return r


def parse_label(item: dict, rules: dict) -> dict:
    raw = item["label"]
    for rx, why in rules["_oos"]:
        if rx.search(raw):
            return {"query": None, "constraints": {}, "status_hint": "OUT_OF_SCOPE", "notes": [why], "assumptions": []}
    s = raw.replace("_", " ").replace("&", " and ").lower()
    s = re.sub(r"\s+", " ", s).strip()
    lead = None
    m = re.match(r"^(\d+)\s+(.*)$", s)
    if m and item["dataset"] == "HOSPI-Tools":
        lead, s = m.group(1), m.group(2)
    for rx, rep in rules["_rw"]:
        s = rx.sub(rep, s)
    cons, notes, assumptions = {}, [], []
    # curvature / angle
    for w, v in (("straight", "straight"), ("curved", "curved"), ("angled", "angled")):
        if re.search(rf"\b{w}\b", s):
            cons["curvature"] = v
    am = re.search(r"(\d{2,3})\s*deg", s)
    if am:
        cons["angle_deg"] = int(am.group(1))
    if re.search(r"with teeth|\btoothed\b", s) and not re.search(r"non[- ]?toothed", s):
        cons["toothed"] = True
    if re.search(r"non[- ]?toothed", s):
        cons["toothed"] = False
    if re.search(r"\bnon[- ]locking\b", s):
        cons["locking_mechanism"] = "none"
    elif re.search(r"\blocking\b", s):
        cons["locking_mechanism"] = "locking"
    gm = re.search(r"\b(\d{2})\s*g\b", s)
    if gm:
        cons["gauge"] = int(gm.group(1))
    pm = re.search(r"\b(\d)\s*prong", s)
    if pm:
        cons["prong_count"] = int(pm.group(1))
    if re.search(r"prong blunt|blunt prong|\bblunt\b", s) and "prong" in s:
        cons["prong_tip"] = "blunt"
    hm = re.search(r"scalpel handle no (\d)|#\s?(\d)", s)
    if hm:
        cons["handle_number"] = int(hm.group(1) or hm.group(2))
    tm = re.search(r"(?:^|\s)(0?\.\d+)\s*(?:mm)?(?:\s|$)", s)
    if tm:
        cons["tip_or_teeth_size_mm"] = float(tm.group(1))
    bm = re.search(r"(\d+)\s*mm blade", s)
    if bm:
        cons["jaw_or_blade_width"] = float(bm.group(1))
    # length: trailing numeric tokens (UFG) or leading number (HOSPI)
    s_wo = re.sub(r"(?:^|\s)0?\.\d+\s*(?:mm)?", " ", s)
    s_wo = re.sub(r"\b\d+\s*(?:mm|g|deg)\b|\b\d\s*prong\w*|#\s?\d|scalpel handle no \d|size \d", " ", s_wo)
    nums = re.findall(r"\b(\d{1,3})\b", s_wo)
    length_in = None
    if item["dataset"] == "UFG-SIC" and nums:
        if len(nums) >= 2 and nums[-1] in FRACS:
            length_in = int(nums[-2]) + FRACS[nums[-1]]
        elif len(nums[-1]) >= 2 and nums[-1].endswith("5") and 30 <= int(nums[-1]) <= 125:
            length_in = int(nums[-1]) / 10
        else:
            length_in = float(nums[-1])
        assumptions.append(f"label numbers interpreted as inches ({' '.join(nums)} -> {length_in} in)")
    if lead:
        length_in = float(lead)
        assumptions.append(f"leading number interpreted as inches ({lead} -> {length_in} in)")
    query = re.sub(r"\b\d+(?:\.\d+)?\b", " ", s).strip()
    mapping = map_to_type(query)
    if lead and mapping["canonical_type_id"] in rules.get("blade_width_mm_types", []):
        length_in = None
        cons["jaw_or_blade_width"] = float(lead)
        assumptions[-1] = f"leading number interpreted as blade width in mm ({lead} mm)"
    if length_in:
        cons["overall_length_in"] = length_in
    # family-dependent qualifiers (the same word means different things per instrument family)
    fam = mapping.get("family") or ""
    if re.search(r"\bserrated\b", s):
        cons["jaw_surface"] = "serrated"
    if re.search(r"\bsmooth\b", s):
        if fam == "thumb_forceps":
            cons["toothed"] = False
        else:
            cons["jaw_surface"] = "smooth"
    if fam in ("scissors", "ophthalmic_scissors"):
        if re.search(r"\bsharp\b", s):
            cons["tip_profile"] = "sharp/sharp"
        elif re.search(r"\bblunt\b", s):
            cons["tip_profile"] = "blunt/blunt"
    elif fam.startswith("retractors") and re.search(r"\bblunt\b", s) and "prong_tip" not in cons:
        cons["prong_tip"] = "blunt"
    known = r"clamp|forceps?|scissors|needle|holder|driver|retractor|hook|probe|speculum|cannula|handle|caliper|depressor|" \
            r"curved|straight|angled|with|teeth|smooth|blunt|sharp|locking|non|prong|rake|eye|adult|pediatric|size|lens|" \
            r"tip|blade|mm|deg|regular|tissue|dressing|artery|hemostatic|dissecting|tying|suturing|suture|muscle|" \
            r"standard|delicate|wire|lid|heavy|large|small|long|short|no|and|w|scalpel|clips?|towel|abdominal|jaw|serrated|tips?"
    tinfo = type_info(mapping["canonical_type_id"]) or {}
    covered = set(re.findall(r"[a-z]+", " ".join([tinfo.get("name", ""), tinfo.get("match", ""), tinfo.get("require", "") or "",
                                                  " ".join(tinfo.get("aliases", []))]).lower()))
    covered |= set(re.findall(r"[a-z]+", normalize_name(query)))  & set(re.findall(r"[a-z]+", tinfo.get("match", "").lower()))
    raw_tokens = set(re.findall(r"[a-z]+", query)) | set(re.findall(r"[a-z]+", normalize_name(query)))
    unverifiable = sorted(t for t in raw_tokens if t not in covered and not re.fullmatch(known, t)
                          and normalize_name(t) not in covered and t not in ("dull", "x", "ii", "metz", "castro"))
    for t in ("long", "short", "large", "small", "adult", "pediatric", "heavy", "thoracic", "petit", "regular",
              "x-delicate", "delicate", "white", "plastic", "collet", "size"):
        if re.search(rf"\b{t}\b", s) and t not in unverifiable:
            unverifiable.append(t)
    if not mapping["canonical_type_id"] and not mapping["family"] and rules["_sys"].search(raw):
        notes.append("proprietary orthopaedic system component / implant (manufacturer not among V1.0 sources)")
    return {"query": query, "mapping": mapping, "constraints": cons, "unverifiable_qualifiers": sorted(set(unverifiable)),
            "status_hint": None, "notes": notes, "assumptions": assumptions}


# ----------------------------------------------------------------------------- KB index
class KBIndex:
    def __init__(self, cfg: Config):
        cd = cfg.path("cards")
        self.products = {p["product_id"]: p for p in read_jsonl(cd / "product_cards.jsonl")}
        self.types = {t["instrument_type_id"]: t for t in read_jsonl(cd / "instrument_type_cards.jsonl")}
        self.disc = read_jsonl(cd / "discriminative_cards.jsonl")
        self.image_role = {i["image_id"]: i["image_role"] for i in read_jsonl(cfg.path("manifests") / "images.jsonl")}
        self.parts = defaultdict(list)
        for p in read_jsonl(cd / "part_visual_cards.jsonl"):
            self.parts[p["product_id"]].append(p)
        self.by_type = defaultdict(list)
        self.by_family = defaultdict(list)
        for p in self.products.values():
            if p["canonical_type_id"]:
                self.by_type[p["canonical_type_id"]].append(p)
            if p["family"]:
                self.by_family[p["family"]].append(p)
        self.disc_types = defaultdict(list)
        self.disc_variants = defaultdict(list)
        for c in self.disc:
            if not c["discriminative_attributes"]:
                continue
            for t in c["candidate_type_ids"]:
                self.disc_types[t].append(c["discrimination_id"])
            for v in c["candidate_variant_ids"]:
                self.disc_variants[v].append(c["discrimination_id"])

    @staticmethod
    def fact_values(p: dict, attr: str) -> list:
        return [f["value"] for f in p["source_facts"] if f["attribute"] == attr and f["evidence_status"] == "explicitly_documented"
                and f.get("scope", "sku") == "sku"]


def product_satisfies(p: dict, cons: dict) -> tuple[bool, list[str]]:
    missing = []
    for k, v in cons.items():
        if k == "overall_length_in":
            vals = [x for x in KBIndex.fact_values(p, "overall_length") if isinstance(x, (int, float))]
            target = v * INCH
            if not vals:
                missing.append("overall_length undocumented")
            elif not any(abs(x - target) <= max(6.0, 0.03 * target) for x in vals):
                missing.append(f"length {vals[0]} mm != {v} in ({target:.0f} mm)")
        elif k == "tip_or_teeth_size_mm":
            vals = KBIndex.fact_values(p, "teeth_size") + KBIndex.fact_values(p, "tip_width")
            if not any(abs(float(x) - v) <= 0.05 for x in vals if isinstance(x, (int, float))):
                missing.append(f"tip/teeth size {v} mm not documented")
        elif k == "locking_mechanism":
            vals = KBIndex.fact_values(p, "locking_mechanism")
            ok = (v == "none" and "none" in vals) or (v == "locking" and any(x in ("ratchet", "locking_catch") for x in vals))
            if not ok:
                missing.append(f"locking={v} not documented")
        elif k == "toothed":
            vals = KBIndex.fact_values(p, "toothed")
            if v not in vals:
                missing.append(f"toothed={v} not documented")
        elif k in ("jaw_or_blade_width",):
            vals = [x for x in KBIndex.fact_values(p, k) if isinstance(x, (int, float))]
            if not any(abs(x - v) <= 2.0 for x in vals):
                missing.append(f"{k}={v} not documented")
        elif k == "angle_deg":
            vals = KBIndex.fact_values(p, k)
            if not any(abs(float(x) - v) <= 5 for x in vals):
                missing.append(f"angle {v} not documented")
        else:
            vals = KBIndex.fact_values(p, k)
            if v not in vals:
                missing.append(f"{k}={v} not documented")
    return not missing, missing


def audit_label(item: dict, kb: KBIndex, rules: dict) -> dict:
    pl = parse_label(item, rules)
    row = {"dataset": item["dataset"], "dataset_label": item["label"], "label_groups": item["groups"],
           "interpreted_query": pl.get("query"), "parsed_constraints": pl["constraints"],
           "label_assumptions": pl["assumptions"], "unverifiable_qualifiers": pl.get("unverifiable_qualifiers", []),
           "canonical_instrument_type": None, "matched_variant": [], "manufacturer": [], "matched_sku": [],
           "official_source_url": [], "global_image_availability": False, "global_photo_availability": False, "part_image_availability": False,
           "attribute_availability": False, "discriminative_evidence_availability": False, "mapping_confidence": None,
           "coverage_status": None, "missing_information": list(pl["notes"]), "mapping_review_status": "auto_rule_unreviewed"}
    if pl["status_hint"] == "OUT_OF_SCOPE":
        row["coverage_status"] = "OUT_OF_SCOPE"
        return row
    m = pl["mapping"]
    tid, fam = m["canonical_type_id"], m["family"]
    row["canonical_instrument_type"] = tid
    row["mapping_confidence"] = {"high": "medium", "medium": "medium", "low": "low"}.get(m["confidence"] or "", None) \
        if pl["assumptions"] else m["confidence"]
    if not tid and not fam:
        row["coverage_status"] = "MISSING" if pl["notes"] else "UNVERIFIED"
        if not pl["notes"]:
            row["missing_information"].append("label could not be mapped to a canonical instrument type")
        return row
    if not tid or tid not in kb.types:
        fam_products = kb.by_family.get(fam, []) if fam else []
        row["coverage_status"] = "APPROXIMATE" if fam_products else "MISSING"
        row["missing_information"].append(
            f"canonical type {tid} has no products in KB" if tid else f"only family-level match ({fam})")
        if fam_products:
            row["manufacturer"] = sorted({p["manufacturer"] for p in fam_products})
        return row
    prods = kb.by_type[tid]
    sat, why = [], Counter()
    for p in prods:
        ok, miss = product_satisfies(p, pl["constraints"])
        if ok:
            sat.append(p)
        else:
            for x in miss:
                why[x.split(" ")[0]] += 1
    row["manufacturer"] = sorted({p["manufacturer"] for p in (sat or prods)})
    if not sat:
        row["coverage_status"] = "APPROXIMATE"
        row["missing_information"].append(
            "type covered but required specification not documented by any product: " + ", ".join(f"{k}({n})" for k, n in why.most_common(4)))
        row["discriminative_evidence_availability"] = bool(kb.disc_types.get(tid))
        return row
    row["matched_sku"] = [p["sku"] for p in sat][:20]
    row["matched_variant"] = sorted({p["variant_id"] for p in sat if p["variant_id"]})[:10]
    row["official_source_url"] = sorted({p["product_url"] for p in sat})[:5]
    row["manufacturer"] = sorted({p["manufacturer"] for p in sat})
    row["global_image_availability"] = any(p["global_images"] for p in sat)
    row["global_photo_availability"] = any(kb.image_role.get(i) == "global_photo" for p in sat for i in p["global_images"])
    row["part_image_availability"] = any(kb.parts.get(p["product_id"]) for p in sat)
    row["attribute_availability"] = any(any(f["attribute"] in ("curvature", "jaw_surface", "teeth_pattern", "tip_profile", "locking_mechanism",
                                                              "overall_length") for f in p["source_facts"]) for p in sat)
    row["discriminative_evidence_availability"] = bool(kb.disc_types.get(tid)) or any(kb.disc_variants.get(v) for v in row["matched_variant"])
    gaps = []
    if not row["global_image_availability"]:
        gaps.append("no global reference image for matched SKUs")
    if not row["part_image_availability"]:
        gaps.append("no part-level reference image for matched SKUs")
    if not row["discriminative_evidence_availability"]:
        gaps.append("no discriminative knowledge card")
    if row["unverifiable_qualifiers"]:
        gaps.append("label qualifier(s) not verifiable against official facts: " + ", ".join(row["unverifiable_qualifiers"]))
    row["missing_information"] += gaps
    row["coverage_status"] = "FULL" if not gaps else "PARTIAL"
    return row


def metrics(rows: list[dict]) -> dict:
    in_scope = [r for r in rows if r["coverage_status"] != "OUT_OF_SCOPE"]
    n = len(in_scope) or 1
    exact_type = [r for r in in_scope if r["coverage_status"] in ("FULL", "PARTIAL") or
                  (r["coverage_status"] == "APPROXIMATE" and r["canonical_instrument_type"] and r["matched_sku"] == []
                   and any("type covered" in m for m in r["missing_information"]))]
    spec = [r for r in in_scope if r["coverage_status"] in ("FULL", "PARTIAL")]
    return {
        "n_labels": len(rows), "n_in_scope": len(in_scope),
        "status_counts": dict(Counter(r["coverage_status"] for r in rows)),
        "instrument_type_coverage": round(len(exact_type) / n, 4),
        "specification_coverage": round(len(spec) / n, 4),
        "global_visual_coverage": round(sum(r["global_image_availability"] for r in spec) / n, 4),
        "global_photo_coverage": round(sum(r.get("global_photo_availability", False) for r in spec) / n, 4),
        "part_level_visual_coverage": round(sum(r["part_image_availability"] for r in spec) / n, 4),
        "discriminative_knowledge_coverage": round(sum(r["discriminative_evidence_availability"] for r in spec) / n, 4),
        "note": "denominator = in-scope labels (all but OUT_OF_SCOPE); APPROXIMATE matches are not counted except in "
                "instrument_type_coverage when the exact canonical type (not only the family) exists in the KB",
    }


def _md(dataset: str, rows: list[dict], met: dict) -> str:
    out = io.StringIO()
    out.write(f"# Coverage audit - {dataset}\n\nGenerated {utc_now()} by `surgir-kb audit`. Label interpretation is rule-based "
              f"(configs/audit/label_rules.yaml) and **unreviewed**; numeric label tokens are interpreted under the stated assumptions.\n\n")
    out.write("| metric | value |\n|---|---|\n")
    for k in ("n_labels", "n_in_scope", "instrument_type_coverage", "specification_coverage", "global_visual_coverage", "global_photo_coverage",
              "part_level_visual_coverage", "discriminative_knowledge_coverage"):
        out.write(f"| {k} | {met[k]} |\n")
    out.write(f"\nStatus counts: {met['status_counts']}\n\n")
    out.write("| label | status | type | constraints | matched SKUs | manufacturers | img | part | disc | missing |\n|---|---|---|---|---|---|---|---|---|---|\n")
    for r in rows:
        out.write(f"| {r['dataset_label']} | {r['coverage_status']} | {(r['canonical_instrument_type'] or '').replace('type:', '')} | "
                  f"{r['parsed_constraints'] or ''} | {', '.join(r['matched_sku'][:4])}{'…' if len(r['matched_sku']) > 4 else ''} | "
                  f"{', '.join(r['manufacturer'])} | {'Y' if r['global_image_availability'] else ''} | "
                  f"{'Y' if r['part_image_availability'] else ''} | {'Y' if r['discriminative_evidence_availability'] else ''} | "
                  f"{'; '.join(r['missing_information'])[:180]} |\n")
    return out.getvalue()


def run_audit(cfg: Config) -> dict:
    rules = _rules()
    kb = KBIndex(cfg)
    inp = cfg.path("audit_inputs")
    out_dir = cfg.path("reports") / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, loader, fn in (("ufg_sic", ufg_labels, "ufg_sic_structure.txt"), ("hospi_tools", hospi_labels, "hospi_tools_structure.txt")):
        if not (inp / fn).exists():
            summary[name] = {"error": f"missing {fn}"}
            continue
        rows = [audit_label(it, kb, rules) for it in loader(inp / fn)]
        met = metrics(rows)
        groups = defaultdict(list)
        for r in rows:
            for g in r["label_groups"]:
                groups[g.split("/")[0] if name == "hospi_tools" else g].append(r)
        met["by_subset"] = {g: {k: v for k, v in metrics(rs).items() if k != "note"} for g, rs in sorted(groups.items())}
        write_json(out_dir / f"{name}_coverage.json", {"metrics": met, "rows": rows})
        with open(out_dir / f"{name}_coverage.csv", "w", newline="", encoding="utf-8") as f:
            cols = list(rows[0].keys())
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            for r in rows:
                w.writerow({k: (";".join(map(str, v)) if isinstance(v, list) else v) for k, v in r.items()})
        (out_dir / f"{name}_coverage.md").write_text(_md(rows[0]["dataset"], rows, met), encoding="utf-8")
        summary[name] = met
    write_json(out_dir / "summary.json", summary)
    return summary
