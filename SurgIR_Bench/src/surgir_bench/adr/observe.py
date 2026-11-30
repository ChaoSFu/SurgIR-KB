"""ADR observation call: prompt parts and strict parsing (inference side; never reads ground truth).

Layout: intro, Image 1 (top view), Image 2 (side view), then per selected attribute its block (label, KB-wide values,
observation conditions) followed by its anonymous reference images, each preceded by its label; then rules and output.
Parsing is strict and never repaired or re-requested: a missing entry, a value outside the attribute's KB vocabulary,
"unknown", "insufficient" visibility or an invalid view all count as no evidence.
"""
from __future__ import annotations

import hashlib

from ..methods.text_rag import parse_description
from ..models.base import PreparedImage

VIEWS = {"top": "top", "side": "side", "both": "both"}


def _gloss(cfg: dict, attr: str, v: str) -> str:
    return ((cfg["index"]["attributes"][attr].get("values") or {}).get(v)) or v


def _paren(cfg: dict, attr: str, v: str) -> str:
    g = _gloss(cfg, attr, v)
    return f" ({g})" if g != v else ""


def _conditions(index_entry_rules: list[dict]) -> str:
    return "; ".join(r["requirement"] for r in index_entry_rules) or "the relevant part is clearly visible"


def build_parts(plan: dict, q_imgs: list[PreparedImage], load_ref, tpl: dict, cfg: dict, vocab: dict, rules: dict) -> tuple[list, dict]:
    """-> (parts for predict_parts, description of what was shown). `load_ref(file)` -> PreparedImage."""
    parts: list = [tpl["intro"], tpl["query_labels"][0], q_imgs[0], tpl["query_labels"][1], q_imgs[1]]
    shown = []
    for s in plan["selected"]:
        a = s["attribute"]
        lab = cfg["index"]["attributes"][a]["label"]
        vals = ", ".join(f'"{v}"{_paren(cfg, a, v)}' for v in vocab[a])
        parts.append(tpl["attribute"].format(key=a, label=lab, values=vals, conditions=_conditions(rules.get(a, []))))
        refs = [e for e in s["evidence"] if e.get("file")]
        if refs:
            parts.append(tpl["reference_header"].format(key=a))
        for e in s["evidence"]:
            if e.get("file"):
                parts += [tpl["reference_label"].format(slot=s["slot"], letter=e["ref_label"], key=a, value=f'"{e["value"]}"',
                                                         gloss=_paren(cfg, a, e["value"])), load_ref(e["file"])]
            else:
                parts.append(tpl["text_only"].format(value=f'"{e["value"]}"', gloss=_paren(cfg, a, e["value"])))
        shown.append({"attribute": a, "references": [{"label": f'{s["slot"]}{e["ref_label"]}', "value": e["value"], "image_id": e.get("image_id"),
                                                       "knowledge_modality": e["knowledge_modality"]} for e in s["evidence"]]})
    parts += [tpl["rules"], tpl["output"]]
    return parts, {"attributes": shown, "n_images": sum(isinstance(p, PreparedImage) for p in parts)}


def call_key(parts: list, model_fingerprint: dict) -> str:
    """Identity of one call: model fingerprint, every text segment and the pixels of every image, in order."""
    h = hashlib.sha256(repr(sorted(model_fingerprint.items())).encode())
    for p in parts:
        if isinstance(p, PreparedImage):
            h.update(b"img:" + hashlib.sha256(p.image.convert("RGB").tobytes()).digest())
        else:
            h.update(b"txt:" + str(p).encode("utf-8"))
    return h.hexdigest()


def parse(text: str | None, plan: dict, vocab: dict) -> tuple[list[dict], str]:
    obj, _ = parse_description(text)
    items = obj.get("observations") if isinstance(obj, dict) else None
    status = "ok" if isinstance(items, list) else "no_json"
    by: dict[str, dict] = {}
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict) and isinstance(it.get("attribute"), str):
            by.setdefault(it["attribute"].strip(), it)
    out = []
    for s in plan["selected"]:
        a = s["attribute"]
        it = by.get(a)
        e = {"attribute": a, "raw": it, "observed_value": None, "source_view": None}
        lv = {v.lower(): v for v in vocab[a]}
        if it is None:
            e["status"] = "missing"
        else:
            val = str(it.get("observed_value", "")).strip()
            vis = str(it.get("visibility", "")).strip().lower()
            view = str(it.get("source_view", "")).strip().lower()
            if val.lower() == "unknown":
                e["status"] = "unknown"
            elif vis != "visible":
                e["status"] = "insufficient" if vis == "insufficient" else "invalid_visibility"
            elif val.lower() not in lv:
                e["status"] = "invalid_value"
            elif view not in VIEWS:
                e["status"] = "invalid_view"
            else:
                e.update(status="observed", observed_value=lv[val.lower()], source_view=VIEWS[view])
        out.append(e)
    return out, status
