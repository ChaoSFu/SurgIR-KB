"""KB v2 LLM extraction (Stage 1 source-grounded facts, Stage 4 evidence validation; Stages 2-3 = build.build on the
accepted facts). Reuses the text-KB OpenAI-compatible client (text_kb/llm.py: key from the environment only, retries,
SQLite response cache, usage ledger) behind the permission gate (permissions.py).

Stage 1: each section of a source (segments with ids, heading path) is sent with prompts/kb_v2_llm_facts_v1.txt. Every
returned fact must quote one segment VERBATIM (normalised whitespace / quotes), use an attribute of
configs/kb_v2/llm_schema.yaml and, for enums, an allowed value (synonyms mapped deterministically); everything else is
rejected with its reason. Instrument names are mapped to the taxonomy by the same deterministic TypeIndex as the rule
extraction (no model judgement, no string similarity). Comparisons, observation statements and alias statements are
kept with their quotes.
Stage 4: deterministic checks (quote present, schema, scope, subject) and, optionally, the same endpoint answers
prompts/kb_v2_llm_verify_v1.txt for each accepted fact: not_supported -> rejected, unclear -> pending_review.
Outputs go to data/kb_v2/llm/<output_version>/ and never overwrite another version. Nothing is sent without execute=True.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from ..common.core import PROJECT_ROOT, load_yaml, read_jsonl, sha256_text, short_hash, utc_now, write_jsonl
from . import extract, permissions, registry
from .parse import norm

SCHEMA_PATH = PROJECT_ROOT / "configs" / "kb_v2" / "llm_schema.yaml"
FACTS_PROMPT = PROJECT_ROOT / "prompts" / "kb_v2_llm_facts_v1.txt"
VERIFY_PROMPT = PROJECT_ROOT / "prompts" / "kb_v2_llm_verify_v1.txt"
PROMPT_VERSION = "kb_v2_llm_facts_v1"          # default; a config may name another prompt (`prompt`) and schema (`schema`)
SCOPE = {"general": "type_typical", "typical": "type_typical", "variant": "variant_specific", "product": "product_specific",
         "sku": "sku_specific", "unknown": "unknown", "invariant": "type_invariant"}
UNIVERSAL = re.compile(r"\b(all|always|every|invariably|must|without exception)\b", re.I)
ALIAS_RELATIONS = ("synonym", "broader_term", "narrower_term", "related", "product_name", "design_modifier")


def load_schema(path=SCHEMA_PATH) -> dict:
    return load_yaml(path)


def attribute_list(schema: dict) -> str:
    out = []
    for a, m in schema["attributes"].items():
        tail = f"one of: {', '.join(m['values'])}" if m["type"] == "enum" else {"text": "short text copied or condensed from the quote",
                                                                                 "count": "an integer", "number": f"a number in {m.get('unit', '')}"}[m["type"]]
        out.append(f"  - {a} ({m['granularity']}{', relative' if m.get('relative') else ''}): {tail}")
    return "\n".join(out)


GENERIC_ENTITY = re.compile(r"^(?:an? |the |any |all )?(?:typical |general |common |basic |long |most )?(?:surgical |medical |operating )?"
                            r"(?:instruments?|tools?|devices?)(?:\s.*)?$", re.I)


def _qnorm(s: str) -> str:
    s = norm(s).casefold()
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'), ("–", "-"), ("—", "-")):
        s = s.replace(a, b)
    return re.sub(r"\s+", " ", s)


def chunks(segs: list[dict], max_chars: int) -> list[dict]:
    """Consecutive segments of one source and one section (heading path) form a chunk; small sections of the same
    top-level heading are merged up to max_chars. A chunk never mixes sources or knowledge kinds (instrument text,
    instrument sets, inspection)."""
    out, cur = [], None
    for s in segs:
        kk = s.get("knowledge_kind") or "instrument_text"
        key = (s["source_id"], kk, ("page", s["page"])) if s.get("page") else (s["source_id"], kk, tuple(s["heading_path"][:1]))   # PDFs: by page
        head = " > ".join(s["heading_path"])
        hp = list(s["heading_path"])
        if len(hp) > 1 and _qnorm(hp[-1]) in _qnorm(s["text"]):   # the segment names its own heading: show only the parents
            hp = hp[:-1]
        shown = " > ".join(hp)
        line = f"[{s['segment_id']}] {s['text']}"
        if cur and cur["key"] == key and len(cur["text"]) + len(line) + len(shown) + 5 <= max_chars:
            cur["segments"].append(s["segment_id"])
            if shown != cur["shown"]:                           # each heading is written right above the segments it covers
                cur["text"] += f"\n## {shown}"
                cur["shown"] = shown
            cur["headings"].append(head)
            cur["text"] += "\n" + line
            continue
        if cur:
            out.append(cur)
        cur = {"key": key, "source_id": s["source_id"], "knowledge_kind": kk, "segments": [s["segment_id"]], "headings": [head], "shown": shown,
               "text": (f"## {shown}\n" if shown else "") + line}
    if cur:
        out.append(cur)
    for c in out:
        c["chunk_id"] = f"chunk:{c['source_id']}:{short_hash(c['text'], n=14)}"
        c["headings"] = list(dict.fromkeys(h for h in c["headings"] if h))
        del c["key"], c["shown"]
    return out


DOMAIN_NOTES = {
    "veterinary": "This is a VETERINARY teaching source: record only the design / structure / shape of general surgical instruments. "
                  "Skip animal anatomy, veterinary-only instruments and clinical procedures.",
    "manufacturer_catalog": "This is a MANUFACTURER CATALOG: statements about a listed product are product / sku scope, not facts about "
                            "the whole instrument type.",
    "instrument_sets": "This excerpt lists instruments of SETS / TRAYS / procedure steps: record set membership (sets) and names; "
                       "do not invent shape facts.",
    "instrument_inspection": "This excerpt is about instrument CARE / INSPECTION: function checks are not visible shape attributes."}


def user_message(c: dict, src: dict) -> str:
    notes = [DOMAIN_NOTES[k] for k in (src.get("domain"), src.get("source_type"), c.get("knowledge_kind")) if k in DOMAIN_NOTES]
    if src.get("specialty"):
        notes.append(f"Specialty of the source: {src['specialty']}.")
    return (f"Source: {src['source_name']} ({src['document_title']})\n" + "".join(n + "\n" for n in notes) + "Section headings: "
            + (" | ".join(c["headings"]) or "(none)") + "\n\nSegments:\n" + c["text"])


def parse_json(text: str | None) -> dict | None:
    if not text:
        return None
    t = re.sub(r"(?s)^.*</think>", "", text).strip()          # a reasoning model that still emits its thought: keep the answer only
    t = re.sub(r"^```(?:json)?|```$", "", t, flags=re.M).strip()
    i, j = t.find("{"), t.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        return json.loads(t[i:j + 1])
    except ValueError:
        return None


def normalise_value(attr: str, value, schema: dict) -> tuple[object | None, str | None]:
    m = schema["attributes"].get(attr)
    if m is None:
        return None, f"attribute_not_in_schema:{attr}"
    v = str(value).strip()
    if not v:
        return None, "empty_value"
    if m["type"] == "enum":
        k = v.lower().replace("-", "_").replace(" ", "_").replace("/", "_")
        syn = {str(a).lower(): b for a, b in (schema.get("synonyms") or {}).items()}
        k = syn.get(v.lower(), k)
        return (k, None) if k in m["values"] else (None, f"value_not_allowed:{attr}={v}")
    if m["type"] == "count":
        w = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}.get(v.lower())
        return (w, None) if w else ((int(v), None) if v.isdigit() else (None, f"not_a_count:{v}"))
    if m["type"] == "number":
        mm = re.match(r"^([\d.]+)\s*(mm|cm)?$", v.lower())
        if not mm:
            return None, f"not_a_number:{v}"
        x = float(mm.group(1))
        return (round(x * 10, 1) if mm.group(2) == "cm" else x), None
    return v[:120], None


def validate_instrument(inst: dict, chunk: dict, segs_by_id: dict, ti: extract.TypeIndex, schema: dict, sid: str, src: dict,
                        lx: dict, model_tag: str, prompt_version: str = PROMPT_VERSION) -> tuple[list[dict], ...]:
    """-> facts, rejected, contrasts, guidance, aliases, products, sets (each item grounded in a verbatim quote)."""
    PROMPT_VERSION = prompt_version                         # noqa: N806 (recorded in every item's extraction_method)
    facts, rejected, contrasts, guidance, aliases, products, sets = [], [], [], [], [], [], []
    name = norm(inst.get("name") or "")
    if not name:
        return facts, [{"reason": "instrument_without_name", "raw": inst}], contrasts, guidance, aliases, products, sets
    if GENERIC_ENTITY.match(name):                         # "surgical instrument", "instruments having finger bows": no instrument
        return facts, [{"source_id": sid, "chunk_id": chunk["chunk_id"], "instrument": name, "item": inst, "reason": "generic_entity"}], \
            contrasts, guidance, aliases, products, sets
    seg0 = segs_by_id.get((inst.get("facts") or [{}])[0].get("segment_id")) or segs_by_id.get(chunk["segments"][0])
    ctx = [h for h in (seg0 or {}).get("heading_path", []) if norm(h) != name]
    mapping = ti.map(name, ctx)
    level = "family" if mapping["status"] == "family_level" else "type"
    eid = f"ent:{sid}:{extract.slug(name)}:{short_hash('|'.join(ctx), n=6)}"

    def grounded(item: dict) -> tuple[dict | None, str | None]:
        seg = segs_by_id.get(item.get("segment_id"))
        if seg is None or seg["source_id"] != sid or item.get("segment_id") not in chunk["segments"]:
            return None, "segment_id_not_in_chunk"
        q = norm(item.get("quote") or "")
        if len(q) < 3 or _qnorm(q) not in _qnorm(seg["text"]):
            return None, "quote_not_found_verbatim"
        return seg, None

    for f in inst.get("facts") or []:
        seg, err = grounded(f)
        val, verr = normalise_value(str(f.get("attribute")), f.get("value"), schema) if not err else (None, None)
        if err or verr:
            rejected.append({"source_id": sid, "chunk_id": chunk["chunk_id"], "instrument": name, "item": f, "reason": err or verr})
            continue
        meta = schema["attributes"][f["attribute"]]
        pol = "absent" if (f.get("polarity") == "absent" or str(val) in meta.get("negative", [])) else "present"
        scope = SCOPE.get(str(f.get("scope")).lower(), "type_typical")
        if scope == "type_invariant" and not UNIVERSAL.search(f["quote"]):
            scope = "type_typical"                          # 'invariant' needs the text's own universal wording
        if src.get("source_type") == "manufacturer_catalog" and scope in ("type_invariant", "type_typical"):
            scope = "product_specific"                      # a catalog never states a type-level fact by itself
        if sid == "S05" and lx["product_cues_rx"].search(f["quote"] + " " + name):
            scope = "product_specific"
        if level == "family":
            scope = "family_typical"
        quote = norm(f["quote"])
        others = ti.mentions_loose(quote) - set(mapping["type_ids"])
        named = _qnorm(name) in _qnorm(quote) or any(_qnorm(name) == _qnorm(h) for h in seg["heading_path"])
        fid = f"llmfact:{short_hash('|'.join([sid, name, f['attribute'], str(val), pol, seg['segment_id'], quote]), n=16)}"
        facts.append({"fact_id": fid, "entity_id": eid, "entity_label": name, "entity_level": level, "mapping_status": mapping["status"],
                      "instrument_type_ids": mapping["type_ids"], "family": mapping["family"], "attribute": f["attribute"], "value": val,
                      "polarity": pol, "qualifier": [q for q in [norm(f.get("qualifier") or "").lower()] if q], "attribute_scope": scope,
                      "visual_granularity": meta["granularity"], "part": meta["part"], "visual": meta["granularity"] != "non_visual",
                      "relative": bool(meta.get("relative")), "attribute_origin": "kb_v2_extension" if meta.get("extension") else "text_kb",
                      "value_type": meta["type"], "source_id": sid, "source_type": src["source_type"], "source_domain": src.get("domain", "human"),
                      "source_specialty": src.get("specialty"), "source_trust": src.get("trust"), "knowledge_kind": chunk.get("knowledge_kind", "instrument_text"),
                      "segment_id": seg["segment_id"], "source_locator": seg["locator"], "supporting_evidence": quote, "matched_text": quote,
                      "evidence_status": "directly_supported" if (named and not others and mapping["status"] != "ambiguous") else "pending_review",
                      "other_instruments_mentioned": sorted(others), "extraction_method": f"llm:{model_tag}:{PROMPT_VERSION}",
                      "knowledge_origin": "source_fact", "review_status": "pending"})
    for c in inst.get("comparisons") or []:
        seg, err = grounded(c)
        if err:
            rejected.append({"source_id": sid, "chunk_id": chunk["chunk_id"], "instrument": name, "item": c, "reason": f"comparison:{err}"})
            continue
        comp = [ti.map(norm(o), ctx) for o in c.get("other_instruments") or []]
        contrasts.append({"contrast_id": f"dcon:{short_hash(sid + seg['segment_id'] + norm(c['quote']), n=14)}", "contrast_origin": "direct", "source_id": sid,
                          "segment_id": seg["segment_id"], "source_locator": seg["locator"], "subject_entity_id": eid, "subject_label": name,
                          "subject_type_ids": mapping["type_ids"], "compared_type_ids": sorted({t for m in comp if len(m["type_ids"]) == 1 for t in m["type_ids"]}),
                          "compared_labels": [norm(o) for o in c.get("other_instruments") or []], "cue": norm(c.get("relation") or ""),
                          "shared_feature": norm(c.get("shared") or "") or None,
                          "attributes_in_sentence": [{"attribute": c.get("attribute")}], "supporting_evidence": norm(c["quote"]),
                          "relative_morphology": str(c.get("attribute")) in {a for a, m in schema["attributes"].items() if m.get("relative")} or
                          bool(re.search(r"\b(heavier|lighter|longer|shorter|wider|narrower|finer|larger|smaller|thicker|thinner|stronger)\b", c.get("relation") or "", re.I)),
                          "extraction_method": f"llm:{model_tag}:{PROMPT_VERSION}", "evidence_status": "pending_review", "review_status": "pending"})
    for o in inst.get("observation_statements") or []:
        seg, err = grounded(o)
        if not err:
            guidance.append({"guidance_id": f"oguide:{short_hash(sid + seg['segment_id'] + norm(o['quote']), n=14)}", "guidance_origin": "source_supported",
                             "source_id": sid, "segment_id": seg["segment_id"], "source_locator": seg["locator"], "entity_id": eid, "entity_label": name,
                             "instrument_type_ids": mapping["type_ids"], "cue": "llm", "regions": [norm(o.get("what_to_look_at") or "")],
                             "preferred_view": norm(o.get("preferred_view") or "") or None, "insufficient_when": norm(o.get("insufficient_when") or "") or None,
                             "attributes_in_sentence": [], "supporting_evidence": norm(o["quote"]), "evidence_status": "pending_review", "review_status": "pending"})
    for a in inst.get("aliases") or []:
        seg, err = grounded(a)
        if not err and norm(a.get("alias") or ""):
            aliases.append({"relation_id": f"rel:{short_hash(eid + norm(a['alias']), n=12)}", "entity_id": eid, "label": name, "alias": norm(a["alias"]),
                            "relation": a.get("relation") if a.get("relation") in ALIAS_RELATIONS else "related",
                            "source_id": sid, "segment_id": seg["segment_id"], "source_locator": seg["locator"],
                            "supporting_evidence": norm(a["quote"]), "evidence_status": "pending_review"})
    for pr in inst.get("products") or []:
        seg, err = grounded(pr)
        sku = norm(pr.get("sku") or "")
        if not err and sku and _qnorm(sku) not in _qnorm(pr.get("quote") or ""):
            err = "sku_not_in_quote"
        if err:
            rejected.append({"source_id": sid, "chunk_id": chunk["chunk_id"], "instrument": name, "item": pr, "reason": f"product:{err}"})
            continue
        products.append({"product_record_id": f"llmprod:{short_hash(sid + seg['segment_id'] + norm(pr['quote']), n=14)}", "entity_id": eid, "label": name,
                         "instrument_type_ids": mapping["type_ids"], "mapping_status": mapping["status"], "product_name": norm(pr.get("product_name") or name),
                         "sku": sku or None, "manufacturer": norm(pr.get("manufacturer") or "") or src.get("document", {}).get("manufacturer"),
                         "variant": norm(pr.get("variant") or "") or None, "dimensions": norm(pr.get("dimensions") or "") or None,
                         "source_id": sid, "segment_id": seg["segment_id"], "source_locator": seg["locator"], "supporting_evidence": norm(pr["quote"]),
                         "attribute_scope": "sku_specific" if sku else "product_specific", "extraction_method": f"llm:{model_tag}:{PROMPT_VERSION}",
                         "evidence_status": "pending_review", "review_status": "pending"})
    for st in inst.get("sets") or []:
        seg, err = grounded(st)
        if not err and norm(st.get("set_name") or ""):
            sets.append({"set_member_id": f"set:{short_hash(sid + seg['segment_id'] + name + norm(st['set_name']), n=14)}", "set_name": norm(st["set_name"]),
                         "entity_id": eid, "label": name, "instrument_type_ids": mapping["type_ids"], "source_id": sid, "segment_id": seg["segment_id"],
                         "source_locator": seg["locator"], "supporting_evidence": norm(st["quote"]), "evidence_status": "pending_review"})
    return facts, rejected, contrasts, guidance, aliases, products, sets


def make_client(cfg: dict, out_dir: Path, responder=None):
    from ..text_kb.llm import TextKBLLMClient
    llm = dict(cfg["llm"])
    if cfg["extraction_backend"] == "mock":
        llm["provider"] = "mock"
    cache = Path(cfg.get("cache_dir") or "data/kb_v2/llm/cache")
    cache = cache if cache.is_absolute() else PROJECT_ROOT / cache
    return TextKBLLMClient(llm, cache / "responses.sqlite", out_dir / "usage_ledger.jsonl", responder=responder)


def run(cfg: dict, reg: dict, segs: list[dict], source_ids: list[str], execute: bool = False, limit: int | None = None,
        responder=None, log=print, out_root: Path | None = None, only_chunks: set[str] | None = None) -> dict:
    """only_chunks: run just these chunk ids (a retry of the chunks a finished version could not extract, e.g. output
    cut off at max_output_tokens); every id must still be a chunk of the current segments."""
    version = str(cfg.get("output_version") or "llm_v1")
    if version in ("rules", "rules_v1", "rules_plus_new"):
        raise ValueError("output_version must not reuse a rule-extraction version name")
    out = (out_root or PROJECT_ROOT / "data" / "kb_v2" / "llm") / version
    endpoint, why = permissions.endpoint_class(cfg["llm"].get("base_url"), cfg["extraction_backend"], cfg.get("self_hosted_hosts"))
    manifest = permissions.load_manifest(cfg.get("source_permission_manifest"))
    decisions = permissions.decide_all(reg, endpoint, manifest, source_ids)
    allowed = [s for s in source_ids if decisions.get(s, {}).get("allowed")]
    prompt_version = str(cfg.get("prompt") or PROMPT_VERSION)
    schema = load_schema(PROJECT_ROOT / cfg["schema"]) if cfg.get("schema") else load_schema()
    sys_facts = (PROJECT_ROOT / "prompts" / f"{prompt_version}.txt").read_text(encoding="utf-8").replace("{attribute_list}", attribute_list(schema))
    sys_verify = (PROJECT_ROOT / "prompts" / f"{cfg.get('verify_prompt') or 'kb_v2_llm_verify_v1'}.txt").read_text(encoding="utf-8")
    sel = [s for s in segs if s["source_id"] in allowed]
    cks = chunks(sel, int(cfg.get("max_chunk_chars", 6000)))
    if only_chunks is not None:
        missing = sorted(set(only_chunks) - {c["chunk_id"] for c in cks})
        if missing:
            raise SystemExit(f"{len(missing)} chunk(s) to retry are not chunks of the current segments (segments changed "
                             f"since that run?): {missing[:5]}")
        cks = [c for c in cks if c["chunk_id"] in only_chunks]
    if limit:
        cks = cks[:limit]
    plan = {"endpoint_class": endpoint, "endpoint_reason": why, "decisions": decisions, "chunks": len(cks),
            "chunks_by_source": dict(Counter(c["source_id"] for c in cks)), "chars": sum(len(c["text"]) for c in cks),
            "approx_input_tokens": int(sum(len(c["text"]) for c in cks) / 3.5 + len(cks) * len(sys_facts) / 3.5)}
    if not execute:
        return {"dry_run": True, **plan}
    if (out / "run_manifest.json").exists():               # a finished run is history: never overwritten
        raise SystemExit(f"{out} already holds a finished run; choose another output_version (--output-version). "
                         "An interrupted run (no run_manifest.json yet) resumes from the response cache.")
    out.mkdir(parents=True, exist_ok=True)
    client = make_client(cfg, out, responder)
    client.check()
    model_tag = f"{client.provider.name}/{client.model_name}"
    ti = extract.TypeIndex(load_yaml(PROJECT_ROOT / "configs" / "taxonomy.yaml"))
    lx = extract.load_lexicon()
    segs_by_id = {s["segment_id"]: s for s in sel}
    res = defaultdict(list)
    ext_log = []
    schema_sha = sha256_text(json.dumps(schema, sort_keys=True))
    for i, c in enumerate(cks, 1):
        src = reg["sources"][c["source_id"]]
        key = client.cache_key(sha256_text(c["text"]), sha256_text(sys_facts), schema_sha, c["chunk_id"])
        r, cached = client.complete(key, sys_facts, user_message(c, src), None)
        obj = parse_json(r.text) if r.status == "success" else None
        ext_log.append({"chunk_id": c["chunk_id"], "source_id": c["source_id"], "status": r.status if obj is not None or r.status != "success" else "invalid_json",
                        "from_cache": cached, "usage": r.usage, "latency_ms": r.latency_ms, "raw_response": r.text, "error": r.error})
        for inst in (obj or {}).get("instruments") or []:
            if isinstance(inst, dict):
                for k, v in zip(("facts", "rejected", "contrasts", "guidance", "aliases", "products", "sets"),
                                validate_instrument(inst, c, segs_by_id, ti, schema, c["source_id"], src, lx, model_tag, prompt_version)):
                    res[k] += v
        if i % 10 == 0 or i == len(cks):
            log(f"[{i}/{len(cks)}] facts {len(res['facts'])}, rejected {len(res['rejected'])}")
    # Stage 4: evidence validation by the same endpoint (same permission gate: the quote is source text of an allowed source)
    verification = []
    if cfg.get("verify_with_llm", True):
        kept = []
        for f in res["facts"]:
            claim = (f"Instrument: {f['entity_label']}\nAttribute: {f['attribute']}\nValue: {f['value']}\nPolarity: {f['polarity']}\n"
                     f"Quote: \"{f['supporting_evidence']}\"")
            key = client.cache_key(sha256_text(claim), sha256_text(sys_verify), "verify_v1", f["fact_id"])
            r, cached = client.complete(key, sys_verify, claim, None)
            v = (parse_json(r.text) or {}).get("verdict") if r.status == "success" else None
            verification.append({"fact_id": f["fact_id"], "verdict": v or "no_verdict", "reason": (parse_json(r.text) or {}).get("reason") if r.status == "success" else r.error,
                                 "from_cache": cached})
            if len(verification) % 50 == 0 or len(verification) == len(res["facts"]):
                log(f"verify [{len(verification)}/{len(res['facts'])}]")
            if v == "not_supported":
                res["rejected"].append({"source_id": f["source_id"], "fact": f, "reason": "verifier_not_supported"})
                continue
            if v != "supported":
                f["evidence_status"] = "pending_review"
            f["verifier_verdict"] = v or "no_verdict"
            kept.append(f)
        res["facts"] = kept
    for k in ("facts", "rejected", "contrasts", "guidance", "aliases", "products", "sets"):
        write_jsonl(out / f"{k}.jsonl", res[k])
    write_jsonl(out / "extractions.jsonl", ext_log)
    write_jsonl(out / "verification.jsonl", verification)
    ents = {}
    for f in res["facts"]:
        ents.setdefault(f["entity_id"], {"entity_id": f["entity_id"], "source_id": f["source_id"], "label": f["entity_label"], "heading_context": [],
                                         "status": f["mapping_status"], "type_ids": f["instrument_type_ids"], "family": f["family"], "source_aliases": []})
    write_jsonl(out / "entities.jsonl", list(ents.values()))
    man = {"version": version, "created_at": utc_now(), "prompt_version": prompt_version, "prompt_sha256": sha256_text(sys_facts),
           "verify_prompt_sha256": sha256_text(sys_verify), "schema_version": schema["version"], "schema_sha256": schema_sha,
           "provider": client.provider.name, "model_name": client.model_name, "base_url_host": re.sub(r"^https?://([^/]+).*$", r"\1", str(cfg["llm"].get("base_url"))),
           **plan, "extractions": dict(Counter(e["status"] for e in ext_log)), "from_cache": sum(e["from_cache"] for e in ext_log),
           "facts": len(res["facts"]), "products": len(res["products"]), "sets": len(res["sets"]),
           "rejected": dict(Counter(r["reason"].split(":")[0] for r in res["rejected"])),
           "model_config": {k: cfg["llm"].get(k) for k in ("provider", "model_name", "temperature", "max_output_tokens", "response_format", "extra_body")},
           "verification": dict(Counter(v["verdict"] for v in verification)), "kb_v1_hash": registry.kb_v1_hash(),
           **({"retry_of": cfg["retry_of"]} if cfg.get("retry_of") else {}),
           "usage": {"input_tokens": sum((e["usage"] or {}).get("input_tokens") or 0 for e in ext_log),
                     "output_tokens": sum((e["usage"] or {}).get("output_tokens") or 0 for e in ext_log)}}
    (out / "run_manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False), encoding="utf-8")
    return man


def load_version(version: str) -> dict:
    d = PROJECT_ROOT / "data" / "kb_v2" / "llm" / version
    return {k: read_jsonl(d / f"{k}.jsonl") if (d / f"{k}.jsonl").exists() else [] for k in ("facts", "contrasts", "guidance", "aliases", "entities",
                                                                                               "products", "sets")}
