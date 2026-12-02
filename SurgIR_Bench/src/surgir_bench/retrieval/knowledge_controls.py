"""Knowledge-contribution controls for SigLIP2 type texts (multimodal retrieval study, phase 2). No GT, no model.

Every variant keeps the R13 rules: the same identity texts (canonical name, verified aliases, family), the R13 template
"a photo of a {canonical} with {attribute}: {value}." for every structure text (so every type keeps its name the same
way), lower-casing at encoding, and one type vector = L2(mean of L2-normalised text embeddings).

  K0  identity texts only                                                                         (= T1)
  N   name repetition: identity + one "a photo of a {canonical}, a surgical instrument." per KB v1 attribute text:
      the same number of texts and canonical-name occurrences as K1, no structure
  S   split encoding: identity + per attribute slot the L2 mean of the canonical-name text and the name-free attribute
      text: the same slots, names and facts as K1, encoded separately instead of in one sentence
  K1  identity + KB v1 morphology (the R13 inventory)                                             (= T0 = R13)
  K3  identity + shuffled KB v1 morphology (diagnostic): inside each KB family, the values of each attribute rotate
      over the types that document it (order fixed by a seeded hash), so names, template, number of texts, semantic
      groups and missing pattern stay those of K1 and only the values belong to another type of the same family
  K2  K1 + the KB v3 visual claims that passed its checks (education origin, evidence tier llm_verified or
      source_supported, visual granularity, type-level or variant-level scope), minus values K1 already states
Mismatched knowledge (K3) is a retrieval diagnostic only: it is never written to a KB and never shown to a VLM.
"""
from __future__ import annotations

import hashlib

from . import multigranular as mg
from . import type_text

CONTROLS_VERSION = "knowledge_controls_v1"
SHUFFLE_SEED = "k3_v1"
V3_TIERS = ("llm_verified", "source_supported")
V3_GRANULARITY = ("macro", "meso", "micro", "fine")
V3_SCOPES = ("type_typical", "type_invariant", "variant_specific")
NEGATIVE_PREFIXES = ("non_", "no_", "without_")


def name_text(canon: str) -> str:
    return f"a photo of a {canon}, a surgical instrument."


def identity_texts(card: dict, aliases: list[str]) -> list[str]:
    return [x["text"] for x in type_text.type_texts(card, aliases) if x["kind"] in ("name", "family")]


def k1_texts(card: dict, aliases: list[str]) -> list[str]:
    return [x["text"] for x in type_text.type_texts(card, aliases)]


def namerep_texts(card: dict, aliases: list[str]) -> list[str]:
    return identity_texts(card, aliases) + [name_text(card["canonical_name"])] * len(mg.attribute_values(card))


def split_slots(card: dict) -> list[tuple[str, str]]:
    """Per K1 attribute text: (canonical-name text, name-free attribute text)."""
    return [(name_text(card["canonical_name"]), mg.attribute_text(mg.SUBJECT, a["attribute"], a["values"])) for a in mg.attribute_values(card)]


def _order_key(type_id: str) -> str:
    return hashlib.sha256(f"{SHUFFLE_SEED}:{type_id}".encode()).hexdigest()


def shuffle_morphology(cards: dict[str, dict], types: list[str]) -> tuple[dict[str, list[dict]], dict]:
    """-> ({type: K3 attribute list (attribute, values, evidence, from_type, changed)}, log). Inside each (KB family,
    attribute), holders sorted by a seeded hash take the values of the next holder (a cyclic rotation: no type keeps its
    own slot when there are >= 2 holders)."""
    inv = {t: mg.attribute_values(cards[t]) for t in types if t in cards}
    groups: dict[tuple, list[str]] = {}
    for t, attrs in inv.items():
        for a in attrs:
            groups.setdefault((cards[t].get("family"), a["attribute"]), []).append(t)
    new = {t: [dict(a, from_type=t, changed=False) for a in attrs] for t, attrs in inv.items()}
    log = {"seed": SHUFFLE_SEED, "rule": "rotate values within (KB family, attribute) over holders sorted by sha256(seed:type)",
           "single_holder": [], "same_value_after_rotation": [], "slots": 0, "changed_slots": 0}
    for (fam, attr), holders in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1])):
        if len(holders) < 2:
            log["single_holder"].append({"family": fam, "attribute": attr, "type": holders[0]})
            continue
        order = sorted(holders, key=_order_key)
        for i, t in enumerate(order):
            src = order[(i + 1) % len(order)]
            a_src = next(a for a in inv[src] if a["attribute"] == attr)
            slot = next(a for a in new[t] if a["attribute"] == attr)
            changed = [type_text._value(v) for v in a_src["values"]] != [type_text._value(v) for v in slot["values"]]
            slot.update(values=a_src["values"], evidence=a_src["evidence"], from_type=src, changed=changed)
            if not changed:
                log["same_value_after_rotation"].append({"family": fam, "attribute": attr, "type": t})
    for t, attrs in new.items():
        log["slots"] += len(attrs)
        log["changed_slots"] += sum(a["changed"] for a in attrs)
    log["types_with_morphology"] = sum(1 for a in new.values() if a)
    log["types_changed"] = sorted(t for t, a in new.items() if any(x["changed"] for x in a))
    log["types_unchanged_with_morphology"] = sorted(t for t, a in new.items() if a and not any(x["changed"] for x in a))
    return new, log


def k3_texts(card: dict, aliases: list[str], shuffled: list[dict]) -> list[str]:
    return identity_texts(card, aliases) + [mg.attribute_text(card["canonical_name"], a["attribute"], a["values"]) for a in shuffled]


def _render(attribute: str, value: str, polarity: str) -> str:
    v = value.replace("_", " ")
    if polarity == "absent" and not value.startswith(NEGATIVE_PREFIXES):
        v = f"no {v}"
    return v


def kb_v3_additions(claims: list[dict], cards: dict[str, dict], types: list[str], legacy_map: dict, compatible: dict) -> tuple[dict[str, list[dict]], dict]:
    """KB v3 visual claims that passed its checks, per gallery type, grouped by attribute, minus what K1 already states
    (same value after mapping the KB v1 attribute and value to the KB v3 vocabulary, or a compatible value).
    -> ({type: [{attribute, values, claim_ids}]}, log)."""
    short = {t.split(":", 1)[1]: t for t in types}
    known: dict[str, dict[str, set]] = {}
    for t in types:
        for a in mg.attribute_values(cards[t]) if t in cards else []:
            m = legacy_map.get(a["attribute"]) or {}
            v3a = m.get("attribute", a["attribute"])
            for v in a["values"]:
                known.setdefault(t, {}).setdefault(v3a, set()).add(str((m.get("values") or {}).get(str(v), v)))
    keep: dict[str, dict[str, dict]] = {}
    log = {"selected": 0, "dropped_known": 0, "differs_from_k1": [], "rule": {"origin": "education", "tiers": V3_TIERS,
           "granularity": V3_GRANULARITY, "scopes": V3_SCOPES}}
    for c in claims:
        t = short.get(c["instrument_type_id"])
        if (t is None or c.get("origin") != "education" or c.get("evidence_tier") not in V3_TIERS
                or c.get("visual_granularity") not in V3_GRANULARITY or c.get("scope") not in V3_SCOPES):
            continue
        log["selected"] += 1
        have = known.get(t, {}).get(c["attribute"], set())
        same = c["polarity"] == "present" and any(c["value"] == h or any({c["value"], h} <= s for s in compatible.get(c["attribute"], [])) for h in have)
        if same:
            log["dropped_known"] += 1
            continue
        if have:                                     # another value of an attribute K1 documents (kept, recorded)
            log["differs_from_k1"].append({"type": t, "attribute": c["attribute"], "kb_v3": f"{c['polarity']} {c['value']}", "kb_v1": sorted(have),
                                           "contradiction": c["polarity"] == "absent" and c["value"] in have})
        e = keep.setdefault(t, {}).setdefault(c["attribute"], {"attribute": c["attribute"], "values": [], "claim_ids": []})
        r = _render(c["attribute"], c["value"], c["polarity"])
        if r not in e["values"]:
            e["values"].append(r)
        e["claim_ids"].append(c["claim_id"])
    out = {t: [dict(v, values=sorted(v["values"])) for _, v in sorted(d.items())] for t, d in keep.items()}
    log["types_with_additions"] = sorted(out)
    log["texts_added"] = sum(len(v) for v in out.values())
    return out, log


def k2_texts(card: dict, aliases: list[str], additions: list[dict]) -> list[str]:
    canon = card["canonical_name"]
    return k1_texts(card, aliases) + [f"a photo of a {canon} with {a['attribute'].replace('_', ' ')}: {' or '.join(a['values'])}." for a in additions]
