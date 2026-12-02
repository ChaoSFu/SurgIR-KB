"""Per-type candidate knowledge for E4-New recognition (multimodal retrieval study, phase 2), from KB v1 only.

For each of the 94 gallery types, three layers that the E4-New conditions add one at a time:
  identity    canonical name, verified aliases (name dictionary), family (type card)            -> condition A
  morphology  the R13 visual attribute inventory (retrieval/multigranular.attribute_values: attributes all
              documenting products agree on, then variant-dependent ones with their 3 most frequent values),
              rendered "{attribute}: {value or value}"; nothing added, reviewed or selected per sample  -> + condition B
  reference   one whole-instrument catalogue image: the FineG KB representative with rank_in_type 0 (fixed per
              type, never chosen by the query), with its type, product ids and source type             -> + condition C
The package is built on the development machine and copied to the GPU server, so inference never reads KB v1 itself.
"""
from __future__ import annotations

from ..retrieval import multigranular as mg
from ..retrieval import type_text

CANDIDATE_KB_VERSION = "candidate_kb_v1"


def morphology_lines(card: dict) -> list[dict]:
    return [{"attribute": a["attribute"], "label": type_text._label(a["attribute"]),
             "values": [type_text._value(v) for v in a["values"]], "evidence": a["evidence"],
             "text": f"{type_text._label(a['attribute'])}: {' or '.join(type_text._value(v) for v in a['values'])}"}
            for a in mg.attribute_values(card)]


def build(cards: list[dict], name_dictionary: list[dict], reps: list[dict], types: list[str]) -> tuple[list[dict], dict]:
    """-> (one record per gallery type, coverage). ids in 'type:x' or 'type.x' form are accepted."""
    norm = lambda t: t.replace("type.", "type:", 1)  # noqa: E731
    by_card = {norm(c["instrument_type_id"]): c for c in cards}
    aliases = {norm(d["instrument_type_id"]): d.get("verified_aliases") or [] for d in name_dictionary}
    ref = {}
    for r in sorted(reps, key=lambda r: (r["type_id"], r["rank_in_type"])):
        ref.setdefault(r["type_id"], r)
    out, missing = [], {"card": [], "reference": []}
    for t in types:
        c = by_card.get(t)
        if c is None:
            missing["card"].append(t)
            continue
        canon = c["canonical_name"]
        al = []
        for a in aliases.get(t, []):
            if a and a.lower() != canon.lower() and a.lower() not in (x.lower() for x in al):
                al.append(a)
        r = ref.get(t)
        if r is None:
            missing["reference"].append(t)
        out.append({"type_id": t, "canonical_name": canon, "verified_aliases": al, "family": c.get("family"),
                    "family_name": type_text._family(c.get("family_name")), "review_status": c.get("review_status"),
                    "morphology": morphology_lines(c),
                    "reference": None if r is None else {"image_id": r["image_id"], "file": r["file"], "sha256": r["sha256"],
                                                         "rank_in_type": r["rank_in_type"], "modality": r.get("modality"),
                                                         "source_type": r.get("source_type"), "product_ids": r.get("product_ids") or []}})
    cov = {"version": CANDIDATE_KB_VERSION, "types": len(types), "with_card": len(out), "missing": missing,
           "with_aliases": sum(1 for x in out if x["verified_aliases"]), "with_morphology": sum(1 for x in out if x["morphology"]),
           "without_morphology": sorted(x["type_id"] for x in out if not x["morphology"]),
           "morphology_lines": sum(len(x["morphology"]) for x in out), "with_reference": sum(1 for x in out if x["reference"]),
           "reference_modality": {m: sum(1 for x in out if x["reference"] and x["reference"]["modality"] == m)
                                  for m in sorted({x["reference"]["modality"] for x in out if x["reference"]})}}
    return out, cov
