"""Stages 2-3 - deterministic, local fact extraction and entity normalisation (no LLM, no network).

Entities are the sections of a source (instrument headings, bold title paragraphs, PDF 'Name:' blocks, table labels).
Each is mapped to the KB taxonomy (configs/taxonomy.yaml) without string similarity:
  mapped_exact            the label (heading context removed) equals a type name or alias
  mapped_by_taxonomy_rule the type's own match / require / exclude rule accepts 'label + heading path' (review needed)
  family_level            the label names a taxonomy family or a generic class (facts stay at family level)
  ambiguous               several types accept it
  unmapped                no type: a taxonomy-extension suggestion, never forced onto a type
Facts come from lexicon rules (configs/kb_v2/lexicon.yaml) on the sentences of an entity's own section; the sentence is
the verbatim supporting evidence. A fact is `directly_supported` only if its sentence names no other instrument;
otherwise it is `pending_review` (the subject may be another instrument). Nothing is inferred from silence: an
attribute the text does not state stays unknown; absence is recorded only when the text states it ('non-toothed').
"""
from __future__ import annotations

import re
from collections import defaultdict

from ..common.core import PROJECT_ROOT, load_yaml, short_hash
from .parse import norm, sentences

LEXICON_PATH = PROJECT_ROOT / "configs" / "kb_v2" / "lexicon.yaml"
NUM = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
GENERIC_CLASSES = {          # generic headings of the sources -> taxonomy family ids (family-level knowledge only)
    "scissors": "scissors", "forceps": None, "dissecting forceps": "thumb_forceps", "non-toothed forceps": "thumb_forceps",
    "toothed forceps": "thumb_forceps", "hinged forceps": "hemostatic_forceps", "clamps": "hemostatic_forceps",
    "retractors": None, "handheld retractors": "retractors_handheld", "self-retaining retractors": "retractors_self_retaining",
    "needle holder": "needle_holders", "needle holders/needle drivers": "needle_holders", "needle holders": "needle_holders",
    "scalpel": "scalpel_handles", "scalpels": "scalpel_handles", "probes": "probes",
    # KB v3 additions (common textbook class names, family level only)
    "hemostat": "hemostatic_forceps", "hemostats": "hemostatic_forceps", "haemostat": "hemostatic_forceps",
    "haemostats": "hemostatic_forceps", "hemostatic forceps": "hemostatic_forceps", "haemostatic forceps": "hemostatic_forceps",
    "artery forceps": "hemostatic_forceps", "swab holding forceps": "sponge_forceps", "sponge forceps": "sponge_forceps",
    "tissue holding forceps": "tissue_grasping_forceps", "tissue grasping forceps": "tissue_grasping_forceps",
    "vascular clamps": "vascular_clamps",
}


def slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", norm(s).lower()).strip("_")[:60]


def load_lexicon(path=LEXICON_PATH) -> dict:
    lx = load_yaml(path)
    for r in lx["rules"]:
        r["rx"] = re.compile(r["pattern"], re.I)
    for k in ("variant_cues", "qualifier_cues", "contrast_cues", "observation_cues", "parts", "product_cues"):
        lx[k + "_rx"] = re.compile(lx[k], re.I if k != "product_cues" else 0)
    return lx


# ------------------------------------------------------------------------------------------------ entities
class TypeIndex:
    def __init__(self, tax: dict):
        self.types = tax["types"]
        self.families = tax.get("families") or {}
        self.by_name = defaultdict(set)
        for t in self.types:
            for n in [t["name"], *(t.get("aliases") or [])]:
                self.by_name[self._key(n)].add(t["id"])
        self.rx = []
        for t in self.types:
            self.rx.append((t["id"], re.compile(t["match"], re.I) if t.get("match") else None,
                            re.compile(t["require"], re.I) if t.get("require") else None,
                            re.compile(t["exclude"], re.I) if t.get("exclude") else None))
        self.family_of = {t["id"]: t.get("family") for t in self.types}

    @staticmethod
    def _key(s: str) -> str:
        s = norm(s).lower().replace("’", "'")
        s = re.sub(r"\(a\.k\.a[^)]*\)", "", s)
        return re.sub(r"[^a-z0-9]+", " ", s).strip()

    def map(self, label: str, context: list[str]) -> dict:
        k = self._key(label)
        exact = self.by_name.get(k, set())
        if len(exact) == 1:
            t = next(iter(exact))
            return {"status": "mapped_exact", "type_ids": [t], "family": self.family_of[t]}
        gen = {self._key(g): f for g, f in GENERIC_CLASSES.items()}
        if k in gen:
            return {"status": "family_level", "type_ids": [], "family": gen[k]}
        text = " ".join([label, *context]).replace("’", "'")
        hits = []
        for tid, m, req, exc in self.rx:
            if m and m.search(label.replace("’", "'")) and (req is None or req.search(text)) and (exc is None or not exc.search(text)):
                hits.append(tid)
        if len(hits) == 1:
            return {"status": "mapped_by_taxonomy_rule", "type_ids": hits, "family": self.family_of[hits[0]]}
        if len(hits) > 1:
            return {"status": "ambiguous", "type_ids": sorted(hits), "family": None}
        return {"status": "unmapped", "type_ids": [], "family": None}

    def first_position(self, sentence: str, tid: str) -> int | None:
        """Character position of the first name / alias of `tid` in the sentence (None if absent)."""
        low = sentence.lower().replace("’", "'")
        pos = []
        for name, tids in self.by_name.items():
            if tid in tids and len(name) > 3:
                m = re.search(r"\b" + r"[^a-z0-9]+".join(map(re.escape, name.split())) + r"\b", low)
                if m:
                    pos.append(m.start())
        return min(pos) if pos else None

    def mentions_loose(self, sentence: str) -> set[str]:
        """Names / aliases plus the types' own match rules: used only to FLAG that a sentence may be about another
        instrument (conservative direction: a false flag only adds a review item)."""
        hits = set(self.mentions(sentence))
        txt = sentence.replace("’", "'")
        for tid, m, req, exc in self.rx:
            if m and m.search(txt) and (req is None or req.search(txt)) and (exc is None or not exc.search(txt)):
                hits.add(tid)
        return hits

    def mentions(self, sentence: str) -> set[str]:
        """KB types whose name or alias occurs in the sentence (whole words; used only to flag other subjects)."""
        s = " " + self._key(sentence) + " "
        return {tid for name, tids in self.by_name.items() if len(name) > 3 and f" {name} " in s for tid in tids}


def entity_id(sid: str, label: str, context: list[str]) -> str:
    """Sections are identified by heading path + label: the same heading can name two instruments (a Kelly forceps and a
    Kelly retractor on one page)."""
    return f"ent:{sid}:{slug(label)}:{short_hash('|'.join(context), n=6)}"


def build_entities(segs: list[dict], imgs: list[dict], ti: TypeIndex) -> dict[str, dict]:
    ents: dict[str, dict] = {}
    labels = [(s["source_id"], s["section_entity"], s["heading_path"]) for s in segs if s.get("section_entity")]
    labels += [(i["source_id"], i["caption"], i.get("heading_path") or []) for i in imgs if i.get("association_basis") == "table_cell_label" and i.get("caption")]
    for sid, label, hp in labels:
        ctx = [h for h in hp if norm(h) != norm(label)]
        eid = entity_id(sid, label, ctx)
        if eid in ents:
            continue
        m = ti.map(label, ctx)
        aka = re.search(r"\(a\.k\.a\.?\s*([^)]*)\)", label, re.I)
        ents[eid] = {"entity_id": eid, "source_id": sid, "label": label, "heading_context": ctx, **m,
                     "source_aliases": [norm(x) for x in re.split(r"/|,| or ", aka.group(1)) if norm(x)] if aka else []}
    return ents


# ------------------------------------------------------------------------------------------------ facts
def _value(rule: dict, m: re.Match):
    v = rule["value"]
    if v == "from_number":
        w = m.group(1).lower()
        return NUM.get(w, int(w) if w.isdigit() else w)
    if v == "from_ratio":
        return f"{m.group(1)}x{m.group(2)}"
    if v == "from_length":
        x = float(m.group(1))
        return round(x * 10, 1) if m.group(2).lower() == "cm" else x
    if v == "from_verb":
        w = (m.group(1) or "").lower()
        stem = re.sub(r"(ting|ing|ion|ement|ation|e)$", "", w)
        return {"cut": "cutting", "dissect": "dissecting", "grasp": "grasping", "hold": "holding", "retract": "retracting", "clamp": "clamping",
                "occlud": "occluding", "compress": "compressing", "sutur": "suturing", "debrid": "debriding", "incis": "incising",
                "manipulat": "manipulating", "ligat": "ligating", "block": "occluding", "suction": "suction", "cauteris": "cauterising",
                "cauteriz": "cauterising"}.get(stem, w)
    return v


def extract(segs: list[dict], ents: dict[str, dict], ti: TypeIndex, lx: dict, src_types: dict[str, str]) -> dict:
    facts, contrasts, guidance, aliases = [], [], [], []
    by_section = {e["entity_id"]: e for e in ents.values()}
    for e in ents.values():
        for a in e["source_aliases"]:
            aliases.append({"relation_id": f"rel:{short_hash(e['entity_id'] + a, n=12)}", "entity_id": e["entity_id"], "label": e["label"],
                            "alias": a, "relation": "source_states_aka", "source_id": e["source_id"], "evidence_status": "pending_review"})
    labels_by_source = defaultdict(set)                  # other section names of the same source count as mentions
    for x in ents.values():
        k = TypeIndex._key(re.sub(r"\(.*?\)", "", x["label"]))
        if len(k) >= 4:
            labels_by_source[x["source_id"]].add(k)
    for s in segs:
        if not s.get("section_entity"):
            continue
        e = by_section.get(entity_id(s["source_id"], s["section_entity"], [h for h in s["heading_path"] if norm(h) != norm(s["section_entity"])]))
        if e is None:
            continue
        own = set(e["type_ids"])
        own_label = TypeIndex._key(re.sub(r"\(.*?\)", "", e["label"]))
        for k, sent in enumerate(sentences(s["text"])):
            others = ti.mentions_loose(sent) - own
            ks = " " + TypeIndex._key(sent) + " "
            others |= {f"label:{x}" for x in labels_by_source[s["source_id"]] if x != own_label and f" {x} " in ks and x not in own_label}
            if s["kind"] == "caption" and re.search(r"\b(left to right|right to left|top to bottom|from left|from top)\b", sent, re.I):
                others.add("composite_caption")
            loc = f"{s['locator']};sentence={k}"
            qual = sorted({q.lower() for q in lx["qualifier_cues_rx"].findall(sent)})
            variant = bool(lx["variant_cues_rx"].search(sent))
            product = s["source_id"] == "S05" and bool(lx["product_cues_rx"].search(sent + " " + e["label"]))
            sent_facts = []
            subject = {"entity_level": "family" if e["status"] == "family_level" else "type", "mapping_status": e["status"],
                       "instrument_type_ids": e["type_ids"], "family": e["family"]}
            named = ti.mentions(sent)
            if e["status"] in ("family_level", "unmapped") and len(named) == 1:
                t = next(iter(named))                    # a generic section's sentence about one named instrument
                subject = {"entity_level": "type", "mapping_status": "sentence_mention", "instrument_type_ids": [t], "family": ti.family_of[t]}
                others = set()
            for rule in lx["rules"]:
                for m in rule["rx"].finditer(sent):
                    attr = rule["attribute"]
                    meta = lx["attributes"][attr]
                    val = _value(rule, m)
                    if val in ("", None):
                        continue
                    if subject["mapping_status"] == "sentence_mention":
                        p0 = ti.first_position(sent, subject["instrument_type_ids"][0])
                        if p0 is None or p0 > m.start():
                            continue                     # the named instrument must come before the statement
                    scope = ("product_specific" if product else "variant_specific" if variant else "type_typical") if subject["entity_level"] == "type" else "family_typical"
                    f = {"attribute": attr, "value": val, "polarity": rule.get("polarity", "present"), "rule_id": rule["id"],
                         "matched_text": m.group(0)}
                    if any(x["attribute"] == attr and x["value"] == val and x["polarity"] == f["polarity"] for x in sent_facts):
                        continue
                    sent_facts.append(f)
                    fid = f"edufact:{short_hash('|'.join([e['entity_id'], attr, str(val), f['polarity'], s['segment_id'], str(k)]), n=16)}"
                    facts.append({"fact_id": fid, "entity_id": e["entity_id"], "entity_label": e["label"], **subject,
                                  "attribute": attr, "value": val, "polarity": f["polarity"], "qualifier": qual, "attribute_scope": scope,
                                  "visual_granularity": meta["granularity"], "part": meta["part"], "visual": meta["visual"],
                                  "attribute_origin": "kb_v2_extension" if (meta["origin"] == "kb_v2_extension" or rule.get("extension")) else "text_kb",
                                  "source_id": s["source_id"], "source_type": src_types[s["source_id"]], "segment_id": s["segment_id"], "source_locator": loc,
                                  "supporting_evidence": sent, "matched_text": f["matched_text"],
                                  "evidence_status": "directly_supported" if not others and subject["mapping_status"] != "sentence_mention" else "pending_review",
                                  "other_instruments_mentioned": sorted(others), "extraction_method": f"rule:{lx['version']}:{rule['id']}",
                                  "review_status": "pending"})
            cue = lx["contrast_cues_rx"].search(sent)
            implicit = re.search(r"\b(compared to|than) (the )?others?\b|\bother (scissors|forceps|retractors|clamps)\b", sent, re.I)
            if cue and (others or implicit):
                contrasts.append({"contrast_id": f"dcon:{short_hash(s['segment_id'] + str(k), n=14)}", "contrast_origin": "direct", "source_id": s["source_id"],
                                  "segment_id": s["segment_id"], "source_locator": loc, "subject_entity_id": e["entity_id"], "subject_label": e["label"],
                                  "subject_type_ids": e["type_ids"], "compared_type_ids": sorted(others), "compared_to_unspecified_others": bool(implicit and not others),
                                  "cue": cue.group(0), "attributes_in_sentence": [{"attribute": x["attribute"], "value": x["value"], "polarity": x["polarity"]} for x in sent_facts],
                                  "supporting_evidence": sent, "evidence_status": "pending_review", "review_status": "pending"})
            ob = lx["observation_cues_rx"].search(sent)
            if ob:
                guidance.append({"guidance_id": f"oguide:{short_hash(s['segment_id'] + str(k), n=14)}", "guidance_origin": "source_supported",
                                 "source_id": s["source_id"], "segment_id": s["segment_id"], "source_locator": loc, "entity_id": e["entity_id"],
                                 "entity_label": e["label"], "instrument_type_ids": e["type_ids"], "cue": ob.group(0),
                                 "regions": sorted({p.lower() for p in lx["parts_rx"].findall(sent)}),
                                 "attributes_in_sentence": [x["attribute"] for x in sent_facts], "supporting_evidence": sent,
                                 "evidence_status": "pending_review", "review_status": "pending"})
    return {"facts": facts, "contrasts": contrasts, "guidance": guidance, "aliases": aliases}
