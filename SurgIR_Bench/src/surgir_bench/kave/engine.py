"""Method execution for Phase 11B with one shared call cache. Every Qwen call is cached under
(sent-image ids, prompt sha256, model fingerprint, generation config); identical requests of different methods (for example
KAVE's single-view observations and AO1-AO3, or R08 and B01 / B04 / B06) are made once."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..common import read_json, utc_now, write_json
from . import knowledge as K
from . import parse as P
from . import policy as POL
from . import prompts as PR

SHOWN = {"AB": {"A": "A", "B": "B"}, "BA": {"A": "B", "B": "A"}}       # shown label -> item candidate


def cache_key(image_ids: list[str], prompt: str, fingerprint: dict, generation: dict) -> str:
    blob = json.dumps({"images": image_ids, "prompt": PR.sha(prompt), "model": fingerprint, "generation": generation},
                      sort_keys=True, default=str)
    return hashlib.sha256(blob.encode()).hexdigest()


class Engine:
    def __init__(self, client, fingerprint: dict, cache_dir: Path, gen: dict, store, manifest: dict, cards: dict, acq: dict):
        self.client, self.fp, self.cache, self.gen = client, fingerprint, Path(cache_dir), gen
        self.store, self.manifest, self.cards, self.acq = store, manifest, cards, acq
        self.items = {it["id"]: it for it in manifest["items"]}
        self.n_calls = 0
        self.n_hits = 0

    # ------------------------------------------------------------------ calls
    def call(self, views: list[str], item_id: str, prompt: str, gen_name: str) -> dict:
        ims, ids, info = [], [], []
        for v in PR.ordered(views):
            im, iid, meta = self.store.get(item_id, v)
            ims.append(im)
            ids.append(iid)
            info.append(meta)
        g = dict(self.gen[gen_name])
        key = cache_key(ids, prompt, self.fp, g)
        f = self.cache / key[:2] / f"{key}.json"
        if f.exists():
            rec = read_json(f)
            self.n_hits += 1
            return {**rec, "cache_hit": True, "inputs": info}
        self.client.gen_cfg = g
        r = self.client.predict_parts([*ims, prompt])
        self.n_calls += 1
        rec = {"key": key, "created_at": utc_now(), "image_ids": ids, "prompt_sha256": PR.sha(prompt), "generation": g,
               **r.to_dict()}
        if r.status == "success":
            write_json(f, rec)
        return {**rec, "cache_hit": False, "inputs": info}

    @staticmethod
    def call_summary(rec: dict) -> dict:
        return {k: rec.get(k) for k in ("key", "cache_hit", "status", "error", "latency_ms", "input_tokens", "output_tokens",
                                        "model_input_resolution", "image_ids", "prompt_sha256")} | \
            {"finish_reason": (rec.get("extra") or {}).get("finish_reason"), "inputs": rec.get("inputs")}

    # ------------------------------------------------------------------ helpers
    def names(self, item: dict, order: str) -> dict:
        return {s: item["candidates"][SHOWN[order][s]]["name"] for s in ("A", "B")}

    def view_for(self, item: dict, shown_a_item: str) -> dict:
        card = self.cards[item["pair"]]
        return K.pilot_view(card, item["candidates"][shown_a_item]["eval_type"])

    def knowledge_text(self, item: dict, order: str, kind: str) -> str | None:
        if kind == "none":
            return None
        if kind == "general":
            return PR.general_block({s: item["candidates"][SHOWN[order][s]]["general"] for s in ("A", "B")})
        if kind == "contrastive":
            dec = K.decision_attributes(self.view_for(item, SHOWN[order]["A"]))
            return PR.contrastive_block(dec) if dec else None
        raise ValueError(kind)

    def obs_attrs(self, item: dict) -> list[dict]:
        return self.view_for(item, "A")["attributes"]

    # ------------------------------------------------------------------ methods
    def choice(self, method: str, item_id: str, views: list[str], order: str, knowledge: str) -> dict:
        it = self.items[item_id]
        kt = self.knowledge_text(it, order, knowledge)
        prompt = PR.choice_prompt(views, self.names(it, order), kt)
        rec = self.call(views, item_id, prompt, "choice")
        pc = P.parse_choice(rec.get("raw_response")) if rec.get("status") == "success" else {"choice": "UNKNOWN", "status": "inference_error", "reason": ""}
        choice = SHOWN[order].get(pc["choice"], "UNKNOWN")
        return {"method": method, "item": item_id, "pair": it["pair"], "order": order, "views": PR.ordered(views), "knowledge": knowledge,
                "knowledge_present": kt is not None, "prompt_sha256": PR.sha(prompt), "prompt_chars": len(prompt),
                "status": rec.get("status"), "parsed": pc, "choice_shown": pc["choice"], "choice": choice,
                "raw_response": rec.get("raw_response"), "calls": [self.call_summary(rec)]}

    def observe(self, method: str, item_id: str, views: list[str]) -> dict:
        it = self.items[item_id]
        attrs = self.obs_attrs(it)
        prompt = PR.observe_prompt(views, attrs)
        rec = self.call(views, item_id, prompt, "observe")
        parsed = P.parse_observation(rec.get("raw_response") if rec.get("status") == "success" else None, attrs)
        if rec.get("status") != "success":
            parsed["status"] = "inference_error"
        ev = POL.view_evidence(parsed, attrs)
        dec = [a for a in attrs if a["decision_use"] != "none"]
        ver = POL.verify(POL.fuse([("+".join(PR.ordered(views)), ev)], attrs), dec)
        fin = POL.final_choice(ver["decision"], it["baseline"]["order"])
        return {"method": method, "item": item_id, "pair": it["pair"], "views": PR.ordered(views), "prompt_sha256": PR.sha(prompt),
                "status": rec.get("status"), "observation": parsed, "evidence": ev, "verification": ver,
                "mapped_choice": fin["abstain_choice"], "mapped_choice_fallback": fin["choice"],
                "raw_response": rec.get("raw_response"), "calls": [self.call_summary(rec)]}

    def kave(self, method: str, item_id: str, mode: str) -> dict:
        """B08: observe TopCam; acquire a crop / the SideView only when the current evidence is insufficient; verify; re-rank."""
        it = self.items[item_id]
        attrs = self.obs_attrs(it)
        avail = self.store.available(item_id)
        used, steps, evidence, why = [], [], [], "start"
        view = "top"
        while view:
            o = self.observe(method, item_id, [view])
            used.append(view)
            evidence.append((view, o["evidence"]))
            steps.append({"view": view, "trigger": why, "status": o["status"], "jaw_state": o["observation"]["jaw_state"],
                          "evidence": o["evidence"], "call": o["calls"][0]})
            fused = POL.fuse(evidence, attrs)
            view, why = POL.next_view(fused, attrs, used, avail, self.acq, mode)
        fused = POL.fuse(evidence, attrs)
        ver = POL.verify(fused, attrs)
        fin = POL.final_choice(ver["decision"], it["baseline"]["order"])
        return {"method": method, "item": item_id, "pair": it["pair"], "mode": mode, "acquired": used, "stop_reason": why,
                "steps": steps, "fused": fused, "verification": ver, "final": fin, "choice": fin["choice"],
                "abstain_choice": fin["abstain_choice"], "decision_source": fin["source"],
                "status": "inference_error" if any(s["status"] != "success" for s in steps) else "success",
                "n_observation_calls": len(used), "calls": [s["call"] for s in steps],
                "knowledge_trace": [{"attribute_id": a["attribute_id"], "attribute_sha256": a["attribute_sha256"], "role": a["role"],
                                     "decision_use": a["decision_use"]} for a in attrs]}

    def replay(self, method: str, item_id: str, b08_row: dict, order: str) -> dict:
        r = self.choice(method, item_id, b08_row["acquired"], order, "none")
        r["replay_of"] = {"method": b08_row["method"], "acquired": b08_row["acquired"]}
        return r
