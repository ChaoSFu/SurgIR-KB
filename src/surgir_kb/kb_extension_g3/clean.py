"""Final clean G3 knowledge versions g3_rules_clean_v1 / g3_llm_clean_v1 (Phase 9B, configs/kb_extension_g3/g3_clean_v1.yaml).

Both versions are overlays with the layout of knowledge/kb_v1_extended_g3, so the frozen loader
(surgir_bench.retrieval.kb_extension) reads them unchanged. They share the references (the 57 representatives, already
identity-confirmed and licence-checked), DINOv2 / SigLIP2 reference features, names, family texts, encoders and the
type_text_v1 template; they differ only in the R13 attribute entries of the type cards:
- rules: the G3 rules type cards after the quality control (QC) of the config;
- llm: the rules result plus the legal, effective LLM increments of the AI-assisted pre-review consolidation.
Text vectors of strings already in the original extension are reused bit for bit; only new strings are encoded with the
frozen SigLIP2 encoder. The original extension, KB v1 and FineG KB v1 are read only.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, utc_now, write_jsonl
from . import CONFIG_DIR
from .build import BENCH, _bench, sha256_file
from .llm_consolidate import map_value

CONFIG = CONFIG_DIR / "g3_clean_v1.yaml"


def kb_v1_vocab() -> dict[str, set[str]]:
    vocab = defaultdict(set)
    for c in read_jsonl(PROJECT_ROOT / "data" / "knowledge_cards" / "instrument_type_cards.jsonl"):
        for x in c.get("common_attributes") or []:
            vocab[x["attribute"]].add(str(x["value"]))
        for x in c.get("variable_attributes") or []:
            vocab[x["attribute"]].update(str(v) for v in (x.get("values") or {}))
    return vocab


def qc_flags(queue: list[dict], cons_cfg: dict, cfg: dict) -> dict:
    """(type, R13 attribute) -> sorted reasons, from unresolved consolidation queue entries."""
    dims = cons_cfg["dimensions"]
    cats = set(cfg["quality_control"]["exclude_queue_categories"])
    curv = set(cfg["quality_control"]["curvature_dimensions"])
    out = defaultdict(set)
    for q in queue:
        iid = q.get("item_id")
        if not iid or q["category"] not in cats:
            continue
        e = cons_cfg["items"][iid]
        targets = set()
        for spec in list((e.get("map") or {}).values()) + ([e["all"]] if e.get("all") else []):
            tg = map_value({"map": {"x": spec}}, "x")[0]
            targets |= {d for d, _, _ in tg}
        attrs = {dims[d]["r13"] for d in targets if dims.get(d, {}).get("r13")}
        if targets & curv:
            attrs.add("curvature")
        if q["attribute"] == "jaw_surface":
            attrs.add("jaw_surface")
        for a in attrs:
            out[(q["type_id"], a)].add(q["category"])
    return {k: sorted(v) for k, v in out.items()}


def _vals(a: dict) -> dict[str, int]:
    if "values" in a and a["values"]:
        return {str(k): int(v) for k, v in a["values"].items()}
    return {str(a["value"]): int((a.get("support") or {}).get("n_with_value") or 1)}


def clean_cards(cards: list[dict], visual: set[str], vocab: dict, flags: dict, cfg: dict) -> tuple[list[dict], list[dict]]:
    """Rules clean: QC on the R13 (visual) attributes; other attributes are left as they are (never in an R13 text)."""
    qc = cfg["quality_control"]
    no_jaw = set(qc["no_jaw_types"])
    out, log = [], []
    for c in cards:
        t = c["instrument_type_id"]
        attrs = {a["attribute"]: a for a in (c.get("common_attributes") or []) + (c.get("variable_attributes") or [])}
        drop = {}
        for name, a in attrs.items():
            if name not in visual:
                continue
            if (t, name) in flags:
                drop[name] = "qc_flagged:" + "+".join(flags[(t, name)])
            elif name == "jaw_surface" and t in no_jaw:
                drop[name] = "no_jaw_type"
            elif any(v not in vocab.get(name, set()) for v in _vals(a)):
                drop[name] = "value_outside_kb_v1_vocabulary"
        for rule in qc["duplicate_rules"]:
            d, w = rule["drop"], rule["when_same_value_as"]
            if d in attrs and w in attrs and d not in drop and w not in drop and set(_vals(attrs[d])) == set(_vals(attrs[w])):
                drop[d] = f"duplicate_of_{w}"
        nc = dict(c)
        nc["common_attributes"] = [a for a in c.get("common_attributes") or [] if a["attribute"] not in drop]
        nc["variable_attributes"] = [a for a in c.get("variable_attributes") or [] if a["attribute"] not in drop]
        nc["review_status"] = cfg["review_label"]
        log += [{"type_id": t, "attribute": k, "action": "removed", "reason": v} for k, v in sorted(drop.items())]
        out.append(nc)
    return out, log


def llm_increments(units: list[dict], cons_cfg: dict, formal: set[str], vocab: dict, flags: dict) -> tuple[dict, list[dict]]:
    """(type, R13 attribute) -> {"scope", "values": {value: n_products}} of legal effective LLM units."""
    dims = cons_cfg["dimensions"]
    by = defaultdict(list)
    for u in units:
        if u["status"] == "effective" and u["scope"] in ("variant_level", "type_typical") and u.get("r13_attribute"):
            by[(u["type_id"], u["r13_attribute"])].append(u)
    out, log = {}, []
    for (t, a), us in sorted(by.items()):
        vals = {u["r13_value"]: len(u["products"]) for u in us}
        why = None
        if t not in formal:
            why = "type_not_indexed"
        elif (t, a) in flags:
            why = "qc_flagged:" + "+".join(flags[(t, a)])
        elif any(v not in vocab.get(a, set()) for v in vals):
            why = "value_outside_kb_v1_vocabulary"
        elif any(dims[u["dimension"]].get("product_only") for u in us):
            why = "product_only_dimension"
        if why:
            log.append({"type_id": t, "attribute": a, "values": sorted(vals), "action": "llm_increment_rejected", "reason": why})
            continue
        scope = "type_typical" if all(u["scope"] == "type_typical" for u in us) and len(vals) == 1 else "variant_level"
        out[(t, a)] = {"scope": scope, "values": vals, "units": sorted(f"{u['type_id']}::{u['dimension']}={u['value']}" for u in us)}
    return out, log


def merge_llm(rules_cards: list[dict], inc: dict) -> tuple[list[dict], list[dict]]:
    out, log = [], []
    for c in rules_cards:
        t = c["instrument_type_id"]
        nc = json.loads(json.dumps(c))
        cur = {a["attribute"]: a for a in nc["common_attributes"] + nc["variable_attributes"]}
        for (tt, a), x in sorted(inc.items()):
            if tt != t:
                continue
            if a in cur:
                old = _vals(cur[a])
                merged = {v: max(old.get(v, 0), x["values"].get(v, 0)) for v in set(old) | set(x["values"])}
                if set(merged) == set(old):
                    log.append({"type_id": t, "attribute": a, "action": "llm_confirms_rules", "values": sorted(merged)})
                    continue
                nc["common_attributes"] = [y for y in nc["common_attributes"] if y["attribute"] != a]
                nc["variable_attributes"] = [y for y in nc["variable_attributes"] if y["attribute"] != a]
                nc["variable_attributes"].append({"attribute": a, "scope": "variant_level", "values": merged,
                                                  "support": {"sources": ["rules", "llm_ai_assisted_review"]}})
                log.append({"type_id": t, "attribute": a, "action": "merged_rules_and_llm", "values": sorted(merged)})
            elif x["scope"] == "type_typical":
                (v, n), = x["values"].items()
                nc["common_attributes"].append({"attribute": a, "value": v, "scope": "type_typical",
                                                "support": {"n_with_value": n, "sources": ["llm_ai_assisted_review"]}})
                log.append({"type_id": t, "attribute": a, "action": "added_from_llm", "values": [v], "scope": "type_typical"})
            else:
                nc["variable_attributes"].append({"attribute": a, "scope": "variant_level", "values": x["values"],
                                                  "support": {"sources": ["llm_ai_assisted_review"]}})
                log.append({"type_id": t, "attribute": a, "action": "added_from_llm", "values": sorted(x["values"]), "scope": "variant_level"})
        out.append(nc)
    return out, log


def _write_version(name: str, out: Path, base: Path, X_man: dict, cards: list[dict], names: list[dict], formal: list[str],
                   text_cache: dict, encoder, type_text, cfg: dict, audit: dict) -> dict:
    if out.exists():
        raise SystemExit(f"{out} exists: versions are never overwritten (remove it explicitly to rebuild before the freeze)")
    ext = out / "extension"
    shutil.copytree(base / "extension" / "images", ext / "images")
    for rel in ("representatives.jsonl", "vectors.npy", "siglip2/refs_x_angles.npz"):
        (ext / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / "extension" / rel, ext / rel)
    write_jsonl(ext / "type_cards.jsonl", cards)
    write_jsonl(ext / "name_dictionary.jsonl", names)
    texts, tcov = type_text.build(cards, names, formal)
    flat = [(t, x["text"]) for t in formal for x in texts.get(t, [])]
    new = [s for _, s in flat if s not in text_cache]
    if new:
        V = encoder().encode_texts(new)
        for s, v in zip(new, V):
            text_cache[s] = np.asarray(v, dtype=np.float32)
    Ex = np.stack([text_cache[s] for _, s in flat]).astype(np.float32)
    np.savez(ext / "siglip2" / "type_texts.npz", V=Ex)
    write_jsonl(ext / "siglip2" / "type_texts.jsonl", [{"type_id": t, "text": s, "kind": k["kind"], **({"attribute": k["attribute"]} if k.get("attribute") else {})}
                                                        for t in formal for k in texts.get(t, []) for s in [k["text"]]])
    mod = out / "modules"
    mod.mkdir(parents=True, exist_ok=True)
    for f in ("g3_type_registry.jsonl", "g3_names.jsonl", "g3_visual.jsonl", "g3_visual_dinov2.npy"):
        shutil.copyfile(base / "modules" / f, mod / f)
    write_jsonl(mod / "g3_semantic.jsonl", [{"type_id": c["instrument_type_id"], "canonical_name": c["canonical_name"],
                                             "common_attributes": c["common_attributes"], "variable_attributes": c["variable_attributes"]}
                                            for c in cards])
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name not in ("kb_extension_manifest.json", "kb_extension_checksums.json"))
    checks = {str(p.relative_to(out)): sha256_file(p) for p in files}
    (out / "kb_extension_checksums.json").write_text(json.dumps(checks, indent=1, sort_keys=True) + "\n")
    content = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(checks.items())).encode()).hexdigest()
    attr_texts = [(t, s) for t in formal for k in texts.get(t, []) if k["kind"] == "attribute" for s in [k["text"]]]
    man = {"version": name, "created_at": utc_now(), "status": cfg["review_label"], "review": {**cfg["review_flags"],
           "basis": "AI-assisted pre-review (ChatGPT, textual) + automated quality control; no human or expert review"},
           "derived_from": {"version": X_man["version"], "content_hash": X_man["content_hash"], "status": X_man["status"]},
           "base": X_man["base"], "base_rule": X_man["base_rule"], "formal_types": formal, "n_formal_types": len(formal),
           "n_representatives": len(read_jsonl(ext / "representatives.jsonl")), "coverage_status": X_man["coverage_status"],
           "taxonomy_decisions": cfg["taxonomy"], "quality_control": cfg["quality_control"],
           "encoders": {**X_man["encoders"], "type_text_coverage": tcov, "new_text_strings_encoded": len(new)},
           "rules": X_man["rules"], "r13_attribute_texts": len(attr_texts),
           "r13_types_with_attribute_text": len({t for t, _ in attr_texts}), "audit": audit,
           "content_hash": content, "n_files": len(checks), "rights": X_man["rights"]}
    (out / "kb_extension_manifest.json").write_text(json.dumps(man, indent=2) + "\n")
    return man


def build(device: str = "auto") -> dict:
    cfg = load_yaml(CONFIG)
    cons_cfg = load_yaml(PROJECT_ROOT / cfg["consolidation"]["config"])
    F, stage2, type_text, make_encoder = _bench()
    base = BENCH / cfg["base_extension"]
    from surgir_bench.retrieval.kb_extension import load_extension  # verifies the original checksums
    X = load_extension(base)
    formal = sorted(X["manifest"]["formal_types"])
    bad = set(formal) & set(cfg["taxonomy"]["never_indexed_identity_unclear"])
    if bad:
        raise SystemExit(f"identity-unclear types in the formal index: {bad}")
    rdir = PROJECT_ROOT / "data" / "kb_extension_g3_llm_v1" / "review" / f"consolidated_{cfg['consolidation']['review_type']}"
    units, queue = read_jsonl(rdir / "knowledge_units.jsonl"), read_jsonl(rdir / "human_review_queue.jsonl")
    vocab = kb_v1_vocab()
    visual = set(type_text.VISUAL_ATTRIBUTES)
    flags = qc_flags(queue, cons_cfg, cfg)
    rules_cards, log_r = clean_cards(X["cards"], visual, vocab, flags, cfg)
    inc, log_inc = llm_increments(units, cons_cfg, set(formal), vocab, flags)
    llm_cards, log_m = merge_llm(rules_cards, inc)
    text_cache = {s: X["E"][i] for i, (_, s) in enumerate(X["flat"])}
    enc = {}

    def encoder():
        if "e" not in enc:
            sig, _, _ = F.siglip2_config()
            enc["e"] = make_encoder("siglip2", {**sig, "device": device})
            enc["e"].load()
        return enc["e"]

    names = X["names"]
    audit_common = {"qc_flags": [{"type_id": t, "attribute": a, "reasons": r} for (t, a), r in sorted(flags.items())]}
    out = {}
    out["rules"] = _write_version("g3_rules_clean_v1", BENCH / cfg["outputs"]["rules"], base, X["manifest"], rules_cards, names, formal,
                                  text_cache, encoder, type_text, cfg, {**audit_common, "changes": log_r})
    out["llm"] = _write_version("g3_llm_clean_v1", BENCH / cfg["outputs"]["llm"], base, X["manifest"], llm_cards, names, formal,
                                text_cache, encoder, type_text, cfg, {**audit_common, "changes": log_r + log_m, "llm_increments_rejected": log_inc,
                                                                      "llm_increments": [{"type_id": t, "attribute": a, **x} for (t, a), x in sorted(inc.items())]})
    return out
