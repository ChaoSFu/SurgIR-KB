"""E4 inference method: AD-VRAG - adaptive discriminative visual retrieval-augmented generation.

Per sample, at most two VLM calls, both with the anonymised query images (Image 1 top view, Image 2 side view):
 1. global recall (retrieval/candidates.py): the K best distinct KB types from the FineG knowledge database
    (frozen DINOv2, validated query-vector cache), one representative image each; per-view and fused rankings kept;
 2. trigger: top-1 type differs between the views | fused cosine margin top-1 vs top-2 below a threshold | top-2 in
    the same KB family (all configurable, fixed on development data; DINOv2 margins are only a heuristic signal);
 3. evidence: usable discriminative attributes for the pairs among the top `verify_top_n` candidates from the
    E4 package (knowledge/e4_kb_v1: two-sided official facts, disjoint values, no metric-scale attributes);
 4. observe call: ONLY the two query images + feature questions (part, observability conditions, the attribute's
    KB-wide value vocabulary). No candidate names, no reference images, no candidate values. Output: image, bbox
    (0-1000), visibility, issues, value - validated; reflection / occlusion / invalid coordinates / not visible
    count as missing evidence;
 5. part retrieval (evidence cards_parts): the observed region is cropped from the query image (box kept for
    traceability), encoded with the frozen KB encoder, and for each candidate of the pair the most similar official
    close-up of a compatible part is selected (local score recorded separately from the global score);
 6. answer call: query images, the candidates, and - only if at least one feature was observed - the documented
    differences, the model's own observation and the close-ups; open-ended E1-style task (no forced choice).
Modes: e4 | global (control: same pool and task, global references only, one call) |
       generic_observe (equal-call control: on the samples E4 would verify, a general morphology observation, then
       the same candidate pool with the same image budget and no difference cards).
Inference never reads ground truth; the KBs are read-only; crops (optional) are written only to the run directory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common import load_yaml
from ..knowledge.e4_kb import E4KB, norm_value, pair_key
from ..models.base import prepare_image
from ..retrieval.candidates import rank_types
from ..retrieval.visual import FineGKB
from .text_rag import parse_description
from .zero_shot import ZeroShotMethod

MODES = ("e4", "global", "generic_observe")
EVIDENCE = ("cards", "cards_parts")
POLICIES = ("adaptive", "always", "never")
ISSUES = ("occluded", "reflection", "out_of_frame", "too_small", "blurred")
GENERIC_FIELDS = ("overall_shape", "handle", "joint_or_lock", "working_end", "tip", "curvature")
DEFAULT_CFG = {
    "mode": "e4", "evidence": "cards", "candidates_k": 5, "fusion": "mean", "rrf_k": 60,
    "trigger": {"policy": "adaptive", "view_disagreement": False, "cosine_margin_below": 0.005, "same_family_top2": True},
    "verify_top_n": 3, "max_attributes": 2, "max_part_images": 4, "bbox_scale": 1000, "min_bbox_area": 0.0005,
    "crop_padding": 0.1, "min_crop_side": 16, "order_by_evidence": False, "reference_max_side": 512, "save_crops": False,
}


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _true(v) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() == "true")


def _issues(v) -> list[str]:
    if isinstance(v, str):
        v = [] if v.strip().lower() in ("", "none", "[]", "no") else [v]
    return sorted(str(x).strip() for x in (v if isinstance(v, (list, tuple)) else []) if str(x).strip())


def check_bbox(b, scale: float, min_area: float) -> tuple[list[float] | None, str | None]:
    if not isinstance(b, (list, tuple)) or len(b) != 4:
        return None, "invalid_bbox"
    try:
        x0, y0, x1, y1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None, "invalid_bbox"
    if min(x0, y0, x1, y1) < 0 or max(x0, y0, x1, y1) > scale or x1 <= x0 or y1 <= y0:
        return None, "invalid_bbox"
    if (x1 - x0) * (y1 - y0) / (scale * scale) < min_area:
        return None, "bbox_too_small"
    return [round(x0 / scale, 4), round(y0 / scale, 4), round(x1 / scale, 4), round(y1 / scale, 4)], None


def parse_observations(text: str | None, features: list[dict], scale: float, min_area: float) -> tuple[list[dict], str]:
    """-> (one validated entry per feature, json status). Never repaired, never re-requested."""
    obj, _ = parse_description(text)
    items = obj.get("observations") if isinstance(obj, dict) else None
    status = "ok" if isinstance(items, list) else "no_json"
    by = {}
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            try:
                by.setdefault(int(str(it.get("feature")).strip()), it)
            except (TypeError, ValueError):
                continue
    out = []
    for i, f in enumerate(features, 1):
        it = by.get(i)
        e = {"feature": i, "attribute": f["attribute"], "raw": it, "value": None, "image": None, "bbox": None}
        if it is None:
            e["status"] = "missing"
        elif not _true(it.get("visible")):
            e["status"] = "not_visible"
        elif _issues(it.get("issues")):
            e["status"] = "issue:" + ",".join(_issues(it.get("issues")))
        elif norm_value(it.get("value")) == "cannot_determine":
            e["status"] = "not_determined"
        elif norm_value(it.get("value")) not in f["vocab_norm"]:
            e["status"] = "invalid_value"
        elif str(it.get("image")).strip() not in ("1", "2"):
            e["status"] = "invalid_view"
        else:
            box, err = check_bbox(it.get("bbox"), scale, min_area)
            if err:
                e["status"] = err
            else:
                e.update(status="observed", value=norm_value(it.get("value")), image=int(str(it.get("image")).strip()), bbox=box)
        out.append(e)
    return out, status


class ADVRAGMethod(ZeroShotMethod):
    method_id = "ad_vrag"

    def __init__(self, client, prompt_path, prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id,
                 ad_cfg: dict, fineg_kb: FineGKB, query_vectors: dict, qv_index: dict[str, int], qv_info: dict, e4kb: E4KB,
                 observe_path: Path, observe_sha256: str, part_encoder=None, encoder_info: dict | None = None):
        if input_mode != "dual_view":
            raise NotImplementedError("E4 AD-VRAG is implemented for dual_view input")
        self.tpl = load_yaml(prompt_path)
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = _merge(DEFAULT_CFG, ad_cfg or {})
        c = self.cfg
        if c["mode"] not in MODES or c["evidence"] not in EVIDENCE or c["trigger"]["policy"] not in POLICIES:
            raise ValueError(f"ad_vrag: mode in {MODES}, evidence in {EVIDENCE}, trigger.policy in {POLICIES}")
        if int(c["candidates_k"]) < 2 or int(c["verify_top_n"]) < 2 or int(c["max_attributes"]) < 1:
            raise ValueError("ad_vrag: candidates_k >= 2, verify_top_n >= 2, max_attributes >= 1")
        self.kb, self.qv, self.qv_index, self.qv_info, self.e4 = fineg_kb, query_vectors, qv_index, qv_info, e4kb
        self.otpl, self.observe_path, self.observe_sha = load_yaml(observe_path), observe_path, observe_sha256
        self.part_encoder, self.encoder_info = part_encoder, encoder_info or {}
        self.rep_types = [r["type_id"] for r in fineg_kb.reps]
        self.reps_by_type: dict[str, list[dict]] = {}
        for r in sorted(fineg_kb.reps, key=lambda r: (r["type_id"], r["rank_in_type"])):
            self.reps_by_type.setdefault(r["type_id"], []).append(r)
        self.refs_by_type: dict[str, list[int]] = {}
        for i, r in enumerate(e4kb.part_refs):
            self.refs_by_type.setdefault(r["type_id"], []).append(i)
        self._img_cache: dict[str, object] = {}
        self.run_dir: Path | None = None
        self.encoder_selfcheck = None

    # ------------------------------------------------------------------ provenance
    def fingerprint_params(self) -> dict:
        c = self.cfg
        return {"fineg_kb_content_hash": self.kb.manifest["content_hash"], "query_vectors_sha256": self.qv_info["sha256"],
                "e4_kb_content_hash": self.e4.manifest["content_hash"], "observe_prompt_sha256": self.observe_sha,
                "part_encoder": self.encoder_info if (c["mode"] == "e4" and c["evidence"] == "cards_parts") else None,
                **{k: c[k] for k in DEFAULT_CFG if k != "save_crops"}}

    # ------------------------------------------------------------------ retrieval + trigger + evidence
    def ranking(self, sid: str) -> dict:
        if sid not in self.qv_index:
            raise KeyError(f"no query vectors for {sid}")
        i = self.qv_index[sid]
        return rank_types(self.qv["topCam"][i], self.qv["sideView"][i], self.kb.vectors, self.rep_types, self.cfg["fusion"], int(self.cfg["rrf_k"]))

    def pool(self, rk: dict) -> list[dict]:
        out = []
        for e in rk["fused"][: int(self.cfg["candidates_k"])]:
            d = self.kb.descriptions.get(e["type_id"]) or {}
            rep = self.kb.reps[e["rep_index"]]
            out.append({"rank": e["rank"], "type_id": e["type_id"], "name": d.get("canonical_name", e["type_id"]),
                        "family": d.get("family_name") or d.get("family"), "family_id": d.get("family"), "aliases": d.get("aliases") or [],
                        "score": e["score"], "cosine": e["cosine"], "image_id": rep["image_id"], "_file": rep["file"]})
        return out

    def trigger(self, rk: dict, pool: list[dict]) -> dict:
        t = self.cfg["trigger"]
        cond = {"view_disagreement": bool(t.get("view_disagreement")) and rk["view_top1"]["top"] != rk["view_top1"]["side"],
                "low_margin": t.get("cosine_margin_below") is not None and len(pool) > 1
                and (pool[0]["cosine"] - pool[1]["cosine"]) < float(t["cosine_margin_below"]),
                "same_family_top2": bool(t.get("same_family_top2")) and len(pool) > 1 and pool[0]["family_id"] is not None
                and pool[0]["family_id"] == pool[1]["family_id"]}
        pol = t["policy"]
        fired = pol == "always" or (pol == "adaptive" and any(cond.values()))
        return {"policy": pol, "conditions": cond, "triggered": bool(fired)}

    def select_evidence(self, pool: list[dict]) -> tuple[list[dict], list[dict], str | None]:
        top = pool[: int(self.cfg["verify_top_n"])]
        pairs = sorted(((i, j) for i in range(len(top)) for j in range(i + 1, len(top))), key=lambda p: (p[0] + p[1], p))
        chosen, checked, seen = [], [], set()
        for i, j in pairs:
            card = self.e4.pairs.get(pair_key(top[i]["type_id"], top[j]["type_id"]))
            checked.append({"pair": [top[i]["type_id"], top[j]["type_id"]], "card_id": card and card["card_id"],
                            "n_usable_attributes": len(card["attributes"]) if card else 0})
            for a in (card or {}).get("attributes", []):
                if len(chosen) >= int(self.cfg["max_attributes"]):
                    break
                if a["attribute"] in seen:
                    continue
                seen.add(a["attribute"])
                chosen.append({**a, "card_id": card["card_id"], "pair_ranks": [i + 1, j + 1]})
        if chosen:
            return chosen, checked, None
        return [], checked, "no_card" if not any(c["card_id"] for c in checked) else "no_usable_attribute"

    # ------------------------------------------------------------------ prompts
    def _attr_label(self, attr: str) -> str:
        return ((self.otpl.get("attributes") or {}).get(attr) or {}).get("label") or attr.replace("_", " ")

    def _value_text(self, attr: str, v: str) -> str:
        g = (((self.otpl.get("attributes") or {}).get(attr) or {}).get("values") or {}).get(v)
        return f"{v} ({g})" if g else v

    def features(self, evidence: list[dict]) -> list[dict]:
        out = []
        for a in evidence:
            vocab = self.e4.vocab.get(a["attribute"]) or sorted({v for c in a["candidates"] for v in c["values"]})
            out.append({"attribute": a["attribute"], "part": a["part"].replace("_", " "), "vocab": vocab, "vocab_norm": {norm_value(v) for v in vocab},
                        "conditions": [r["requirement"] for r in a["observation_rules"]] or
                                      [self.otpl["generic_condition"].format(part=a["part"].replace("_", " "))]})
        return out

    def observe_text(self, features: list[dict]) -> str:
        o = self.otpl
        lines = [o["feature_line"].format(i=i, label=self._attr_label(f["attribute"]), part=f["part"],
                                          values=", ".join(self._value_text(f["attribute"], v) for v in f["vocab"]),
                                          conditions="; ".join(f["conditions"]))
                 for i, f in enumerate(features, 1)]
        return f"{o['intro']}\n\n{o['targeted']}\n\n" + "\n".join(lines) + f"\n\n{o['targeted_output']}"

    def generic_text(self) -> str:
        return f"{self.otpl['intro']}\n\n{self.otpl['generic']}"

    def _ref(self, path: Path):
        k = str(path)
        if k not in self._img_cache:
            self._img_cache[k] = prepare_image(path, max_side=self.cfg["reference_max_side"], encode_png=self.client.needs_png_bytes())
        return self._img_cache[k]

    def answer_parts(self, q_imgs: list, pool: list[dict], shown: list[dict], observation_lines: list[str] | None,
                     generic_lines: list[str] | None, part_blocks: list[dict], extra_refs: dict[str, list[dict]]) -> tuple[list, list[dict]]:
        t = self.tpl
        parts = [f"{t['intro']}\n\n{t['query_intro']}\n{t['query_image_labels'][0]}", q_imgs[0], t["query_image_labels"][1], q_imgs[1],
                 t["candidates_intro"]]
        roles = [{"view": "topCam"}, {"view": "sideView"}]
        idx = {c["type_id"]: i for i, c in enumerate(pool, 1)}
        for i, c in enumerate(pool, 1):
            parts += [t["candidate_label"].format(i=i, name=c["name"], family=c["family"]), self._ref(self.kb.root / c["_file"])]
            roles.append({"view": "candidate", "type_id": c["type_id"], "image_id": c["image_id"], "candidate": i})
            for r in extra_refs.get(c["type_id"], []):
                parts += [t["extra_reference_label"].format(i=i, name=c["name"]), self._ref(self.kb.root / r["file"])]
                roles.append({"view": "candidate_extra", "type_id": c["type_id"], "image_id": r["image_id"], "candidate": i})
        if shown:
            lines = []
            for a in shown:
                vals = "; ".join(t["evidence_value"].format(i=idx[s["type_id"]], name=pool[idx[s["type_id"]] - 1]["name"],
                                                            value=" / ".join(self._value_text(a["attribute"], v) for v in s["values"]),
                                                            n_doc=s["n_products_documented"], n_products=s["n_products"],
                                                            manufacturers=", ".join(s["manufacturers"]))
                                 for s in sorted(a["candidates"], key=lambda s: idx[s["type_id"]]))
                lines.append(t["evidence_line"].format(feature=self._attr_label(a["attribute"]), values=vals))
            parts.append(t["evidence_intro"] + "\n" + "\n".join(lines))
            parts.append(t["observation_intro"] + "\n" + "\n".join(observation_lines or []))
            for b in part_blocks:
                parts.append(t["parts_intro"].format(part=b["part"], feature=self._attr_label(b["attribute"])))
                for tid, ref in sorted(b["refs"].items(), key=lambda kv: idx[kv[0]]):
                    i = idx[tid]
                    parts += [t["part_label"].format(i=i, name=pool[i - 1]["name"]), self._ref(self.e4.root / self.e4.part_refs[ref["index"]]["file"])]
                    roles.append({"view": "part_reference", "type_id": tid, "image_id": ref["image_id"], "candidate": i, "attribute": b["attribute"]})
        if generic_lines:
            parts.append(t["generic_observation_intro"] + "\n" + "\n".join(generic_lines))
        parts.append(f"{t['instruction']}\n\n{t['task']}")
        merged = []
        for p in parts:
            if isinstance(p, str) and merged and isinstance(merged[-1], str):
                merged[-1] = merged[-1] + "\n" + p
            else:
                merged.append(p)
        return merged, roles

    # ------------------------------------------------------------------ local verification helpers
    def crop(self, q_imgs: list, ob: dict) -> tuple[object | None, dict]:
        im = q_imgs[ob["image"] - 1].image
        w, h = im.size
        x0, y0, x1, y1 = ob["bbox"]
        pad = float(self.cfg["crop_padding"])
        bw, bh = (x1 - x0) * w, (y1 - y0) * h
        box = [max(0, int(round(x0 * w - pad * bw))), max(0, int(round(y0 * h - pad * bh))),
               min(w, int(round(x1 * w + pad * bw))), min(h, int(round(y1 * h + pad * bh)))]
        info = {"view": "topCam" if ob["image"] == 1 else "sideView", "bbox_rel": ob["bbox"], "image_size": [w, h], "crop_box_px": box,
                "padding": pad}
        if min(box[2] - box[0], box[3] - box[1]) < int(self.cfg["min_crop_side"]):
            return None, {**info, "status": "crop_too_small"}
        return im.crop(box), {**info, "status": "ok"}

    def part_references(self, vec: np.ndarray, a: dict) -> dict:
        out = {}
        for c in a["candidates"]:
            idx = [i for i in self.refs_by_type.get(c["type_id"], [])
                   if set(self.e4.part_refs[i]["part_names"]) & set(a["part_image_names"])]
            pref = [i for i in idx if a["attribute"] in self.e4.part_refs[i]["documents_attributes"]]
            use = pref or idx
            if not use:
                out[c["type_id"]] = {"status": "missing_part_reference"}
                continue
            sc = self.e4.part_vectors[use] @ vec
            k = min(range(len(use)), key=lambda j: (-float(sc[j]), self.e4.part_refs[use[j]]["image_id"]))
            r = self.e4.part_refs[use[k]]
            out[c["type_id"]] = {"status": "ok", "index": use[k], "image_id": r["image_id"], "product_ids": r["product_ids"],
                                 "local_score": round(float(sc[k]), 6), "documents_attribute": bool(pref),
                                 "link_verified": r["link_verified"], "n_compatible": len(idx)}
        return out

    def extra_global(self, evidence: list[dict], n: int, pool: list[dict]) -> dict[str, list[dict]]:
        """Equal image budget for the control: further representative images of the verified pair candidates."""
        shown = {c["image_id"] for c in pool}
        order = []
        for a in evidence:
            for c in a["candidates"]:
                if c["type_id"] not in order:
                    order.append(c["type_id"])
        out, k = {t: [] for t in order}, 0
        while k < n:
            added = False
            for tid in order:
                rest = [r for r in self.reps_by_type.get(tid, []) if r["image_id"] not in shown]
                if rest and k < n:
                    out[tid].append(rest[0])
                    shown.add(rest[0]["image_id"])
                    k += 1
                    added = True
            if not added:
                break
        return {t: v for t, v in out.items() if v}

    def _support(self, pool, shown, obs_by_attr):
        s = {c["type_id"]: 0 for c in pool}
        for a in shown:
            v = obs_by_attr[a["attribute"]]["value"]
            for c in a["candidates"]:
                s[c["type_id"]] += 1 if v in c["values"] else -1
        return s

    # ------------------------------------------------------------------ inference
    def run_batch(self, qs: list[dict]) -> list[dict]:
        c = self.cfg
        plans = []
        for q in qs:
            try:
                q_imgs = self.build_images(q)
                rk = self.ranking(q["sample_id"])
                pool = self.pool(rk)
                trig = self.trigger(rk, pool)
                ev, checked, reason = ([], [], "mode_global") if c["mode"] == "global" else \
                    (self.select_evidence(pool) if trig["triggered"] else ([], [], "not_triggered"))
                plans.append({"q": q, "imgs": q_imgs, "rk": rk, "pool": pool, "trig": trig, "evidence": ev, "checked": checked,
                              "fallback": reason, "features": self.features(ev) if ev else []})
            except Exception as e:  # noqa: BLE001 - recorded, not hidden
                plans.append(e)
        obs_idx = [i for i, p in enumerate(plans) if not isinstance(p, Exception) and p["evidence"]]
        for i in obs_idx:
            p = plans[i]
            p["observe_text"] = self.observe_text(p["features"]) if c["mode"] == "e4" else self.generic_text()
        obs_res = dict(zip(obs_idx, self.client.predict_parts_batch([[*plans[i]["imgs"], plans[i]["observe_text"]] for i in obs_idx])
                           if obs_idx else []))
        if obs_idx and c["mode"] == "e4" and c["evidence"] == "cards_parts" and self.part_encoder is not None and self.encoder_selfcheck is None:
            from ..retrieval.part_encoder import selfcheck
            self.part_encoder.load()
            self.encoder_selfcheck = selfcheck(self.part_encoder, self.e4)
        ans_idx, built = [], {}
        for i, p in enumerate(plans):
            if isinstance(p, Exception):
                continue
            if i in obs_res and obs_res[i].status != "success":
                continue                                            # service error: no answer call, retried on resume
            try:
                built[i] = self._prepare_answer(p, obs_res.get(i))
                ans_idx.append(i)
            except Exception as e:  # noqa: BLE001
                plans[i] = e
        ans_res = dict(zip(ans_idx, self.client.predict_parts_batch([built[i][0] for i in ans_idx]) if ans_idx else []))
        out = []
        for i, q in enumerate(qs):
            p = plans[i]
            if isinstance(p, Exception):
                out.append(self._record(q, None, None, error=f"E4 preparation failed: {type(p).__name__}: {p}"))
                continue
            if i not in ans_res:
                rec = self._record(q, p["imgs"], obs_res[i])
                rec["stage_failed"] = "observe"
                rec["ad_vrag"] = self._trace(p, None, obs_res.get(i))
                out.append(rec)
                continue
            parts, roles, info = built[i]
            res, ob = ans_res[i], obs_res.get(i)
            rec = self._record(q, [x for x in parts if not isinstance(x, str)], res, roles=roles)
            rec["ad_vrag"] = self._trace(p, info, ob)
            rec["ad_vrag"]["answer_call"] = {"latency_ms": res.latency_ms, "input_tokens": res.input_tokens, "output_tokens": res.output_tokens,
                                             "finish_reason": (res.extra or {}).get("finish_reason")}
            if ob is not None:
                for k in ("input_tokens", "output_tokens"):
                    a, b = getattr(res, k), getattr(ob, k)
                    rec[k] = a + b if a is not None and b is not None else None
                if res.latency_ms is not None and ob.latency_ms is not None:
                    rec["latency_ms"] = res.latency_ms + ob.latency_ms
            out.append(rec)
        return out

    def _prepare_answer(self, p: dict, ob) -> tuple[list, list[dict], dict]:
        c = self.cfg
        pool, shown, obs_lines, gen_lines, blocks, extra, info = p["pool"], [], None, None, [], {}, {"path": "global"}
        if ob is not None and c["mode"] == "e4":
            entries, js = parse_observations(ob.raw_response, p["features"], float(c["bbox_scale"]), float(c["min_bbox_area"]))
            info.update(observation_json=js, observations=entries)
            by = {e["attribute"]: e for e in entries}
            shown = [a for a in p["evidence"] if by[a["attribute"]]["status"] == "observed"]
            if not shown:
                info["path"], p["fallback"] = "observed_no_evidence", "no_observable_evidence"
            else:
                info["path"] = "evidence"
                obs_lines = [self.tpl["observation_line"].format(feature=self._attr_label(a["attribute"]),
                                                                 value=self._value_text(a["attribute"], by[a["attribute"]]["value"]),
                                                                 image=by[a["attribute"]]["image"]) for a in shown]
                info["support"] = self._support(pool, shown, by)
                if c["order_by_evidence"]:
                    pool = sorted(pool, key=lambda x: -info["support"][x["type_id"]])           # stable: ties keep the global order
                if c["evidence"] == "cards_parts":
                    budget = int(c["max_part_images"])
                    crops = info["crops"] = {}
                    for a in shown:
                        e = by[a["attribute"]]
                        img, cinfo = self.crop(p["imgs"], e)
                        crops[a["attribute"]] = cinfo
                        if img is None:
                            continue
                        if self.cfg.get("save_crops") and self.run_dir is not None:
                            d = self.run_dir / "e4_crops"
                            d.mkdir(exist_ok=True)
                            name = f"{p['q']['sample_id']}__{a['attribute']}.png"
                            img.save(d / name)
                            cinfo["file"] = f"e4_crops/{name}"
                        refs = self.part_references(self.part_encoder.encode([img])[0], a)
                        cinfo["part_references"] = refs
                        ok = {t: r for t, r in refs.items() if r["status"] == "ok"}
                        if ok and budget >= len(ok):
                            blocks.append({"attribute": a["attribute"], "part": a["part"].replace("_", " "), "refs": ok})
                            budget -= len(ok)
        elif ob is not None and c["mode"] == "generic_observe":
            obj, _ = parse_description(ob.raw_response)
            info.update(path="control", observation_json="ok" if obj is not None else "no_json")
            if obj is not None:
                gen_lines = [f"- {f.replace('_', ' ')}: {obj[f]}" for f in GENERIC_FIELDS if obj.get(f) and str(obj[f]).strip()]
            if c["evidence"] == "cards_parts":
                extra = self.extra_global(p["evidence"], min(int(c["max_part_images"]), 2 * len(p["evidence"])), pool)
        parts, roles = self.answer_parts(p["imgs"], pool, shown, obs_lines, gen_lines, blocks, extra)
        info["shown_pool"] = [x["type_id"] for x in pool]
        info["shown_attributes"] = [a["attribute"] for a in shown]
        return parts, roles, info

    def _trace(self, p: dict, info: dict | None, ob) -> dict:
        rk, pool = p["rk"], p["pool"]
        t = {"mode": self.cfg["mode"], "evidence_mode": self.cfg["evidence"],
             "ranking": {"fusion": rk["fusion"], "fused_top10": [{k: v for k, v in e.items() if k != "rep_index"} for e in rk["fused"][:10]],
                         "top_view_top5": rk["top"][:5], "side_view_top5": rk["side"][:5], "margin": rk["margin"],
                         "cosine_margin": rk["cosine_margin"], "view_top1": rk["view_top1"]},
             "pool": [{k: v for k, v in x.items() if not k.startswith("_")} for x in pool],
             "trigger": p["trig"], "pairs_checked": p["checked"],
             "evidence_candidates": [{k: a[k] for k in ("attribute_id", "attribute", "part", "card_id", "pair_ranks", "coverage", "observability")}
                                     | {"candidates": [{k: s[k] for k in ("type_id", "values", "fact_ids", "product_ids", "manufacturers",
                                                                           "n_products_documented", "n_products")} for s in a["candidates"]]}
                                     for a in p["evidence"]],
             "fallback_reason": p["fallback"], "n_calls": 1 + (ob is not None)}
        if ob is not None:
            t["observe_call"] = {"prompt_version": self.otpl.get("version"), "raw_response": ob.raw_response, "status": ob.status,
                                 "latency_ms": ob.latency_ms, "input_tokens": ob.input_tokens, "output_tokens": ob.output_tokens,
                                 "finish_reason": (ob.extra or {}).get("finish_reason")}
        if info:
            t.update({k: v for k, v in info.items()})
            t["fallback_reason"] = p["fallback"] if info["path"] != "evidence" and info["path"] != "control" else None
        if self.encoder_selfcheck is not None:
            t["part_encoder_selfcheck"] = self.encoder_selfcheck
        return t
