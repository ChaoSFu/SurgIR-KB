"""E3 inference method: VLM + FineG-RAG (fine-grained retrieval-augmented generation).

Re-implementation of FineG-RAG (Jin et al., IEEE TCSVT 36(6), 2026, Sec. III-C) on SurgIR-KB:
  retrieval  : precomputed image-to-image retrieval (retrieval/visual.py) over the representative images
               of the FineG knowledge database; the top-m images (paper: m=1) are grouped by KB type;
  prompt     : interleaved visual-language augmented prompt (prompts/fineg_rag_v1.yaml):
               query top view, query side view, then per group its reference images and the type's
               multi-perspective description, the paper's 4-step instruction, and the unchanged E1 task.
  variants   : augmentation = image_description (paper "RAG-(I+D)", default) | description_only ("RAG-D")
Everything else (benchmark, clients, parsing, evaluation) is shared with E1.
"""
from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from ..common import load_yaml
from ..models.base import prepare_image
from ..retrieval.visual import FineGKB
from .parsing import parse_response
from .zero_shot import INPUT_MODES, ZeroShotMethod, query_parts

AUGMENTATIONS = ("image_description", "description_only")
GROUP_IMAGES = ("retrieved", "all_representatives")


class FineGRAGMethod(ZeroShotMethod):
    method_id = "fineg_rag"

    def __init__(self, client, prompt_path: Path, prompt_version: str, prompt_sha256: str, input_mode: str, dataset_root: Path,
                 image_cfg: dict, experiment_id: str, run_id: str, fineg_cfg: dict, kb: FineGKB, retrieval_manifest: dict,
                 retrieval: dict[str, dict]):
        if input_mode not in ("dual_view", "top_only", "single_view"):
            raise NotImplementedError("FineG-RAG (E3) is implemented for dual_view and (with single-view prompts) top_only / single_view input")
        self.tpl = load_yaml(prompt_path)
        if len(self.tpl["query_image_labels"]) != len(INPUT_MODES[input_mode]):
            raise NotImplementedError(f"input_mode={input_mode} needs a prompt with {len(INPUT_MODES[input_mode])} query image label(s)")
        super().__init__(client, "", prompt_version, prompt_sha256, input_mode, dataset_root, image_cfg, experiment_id, run_id)
        self.cfg = {"top_m": 1, "augmentation": "image_description", "group_images": "retrieved",
                    "perspectives": ["hierarchical", "appearance", "category_specific"], "reference_max_side": 512, **(fineg_cfg or {})}
        if self.cfg["augmentation"] not in AUGMENTATIONS:
            raise ValueError(f"fineg.augmentation must be one of {AUGMENTATIONS}")
        if self.cfg["group_images"] not in GROUP_IMAGES:
            raise ValueError(f"fineg.group_images must be one of {GROUP_IMAGES}")
        if int(self.cfg["top_m"]) < 1:
            raise ValueError("fineg.top_m must be >= 1")
        self.kb, self.retrieval_manifest, self.retrieval = kb, retrieval_manifest, retrieval
        self.rep_by_image = {r["image_id"]: r for r in kb.reps}
        self.reps_by_type: dict[str, list[dict]] = {}
        for r in sorted(kb.reps, key=lambda r: (r["type_id"], r["rank_in_type"])):
            self.reps_by_type.setdefault(r["type_id"], []).append(r)
        self._ref_cache: dict[str, object] = {}

    # ------------------------------------------------------------------ provenance
    def fingerprint_params(self) -> dict:
        return {"fineg_kb_content_hash": self.kb.manifest["content_hash"], "retrieval_content_hash": self.retrieval_manifest["content_hash"],
                "fusion": self.retrieval_manifest["fusion"], **{k: self.cfg[k] for k in ("top_m", "augmentation", "group_images",
                                                                                         "perspectives", "reference_max_side")}}

    # ------------------------------------------------------------------ retrieval -> groups
    def groups(self, sample_id: str) -> list[dict]:
        r = self.retrieval.get(sample_id)
        if r is None:
            raise KeyError(f"no retrieval result for {sample_id} (run scripts/retrieve_fineg.py for this benchmark)")
        top = r["images"][: int(self.cfg["top_m"])]
        g: "OrderedDict[str, dict]" = OrderedDict()
        for hit in top:
            e = g.setdefault(hit["type_id"], {"type_id": hit["type_id"], "retrieved": [], "best_score": hit["score"]})
            e["retrieved"].append(hit)
        out = []
        for t, e in g.items():
            d = self.kb.descriptions.get(t) or {}
            imgs = ([self.rep_by_image[h["image_id"]] for h in e["retrieved"]] if self.cfg["group_images"] == "retrieved"
                    else self.reps_by_type.get(t, []))
            text = " ".join(d.get("perspectives", {}).get(p, "") for p in self.cfg["perspectives"]).strip()
            out.append({"type_id": t, "type_name": d.get("canonical_name", t), "description": text,
                        "image_ids": [x["image_id"] for x in imgs], "retrieved_image_ids": [h["image_id"] for h in e["retrieved"]],
                        "scores": [h["score"] for h in e["retrieved"]], "_files": [x["file"] for x in imgs]})
        return out

    def _ref_image(self, rel: str):
        if rel not in self._ref_cache:
            self._ref_cache[rel] = prepare_image(self.kb.root / rel, max_side=self.cfg["reference_max_side"],
                                                 encode_png=self.client.needs_png_bytes())
        return self._ref_cache[rel]

    # ------------------------------------------------------------------ prompt
    def build_parts(self, q: dict) -> tuple[list, list[dict], list[dict]]:
        t = self.tpl
        fmt = {"super_class": t["super_class"], "class_unit": t["class_unit"]}
        q_imgs = self.build_images(q)                          # anonymised query view(s) (E1 code path)
        groups = self.groups(q["sample_id"])
        with_images = self.cfg["augmentation"] == "image_description"
        parts = query_parts(f"{t['intro']}\n\n{t['query_intro']}", t["query_image_labels"], q_imgs)
        roles = [{"view": v} for v in INPUT_MODES[self.input_mode]]
        parts.append((t["reference_intro"] if with_images else t["reference_intro_description_only"]).format(**fmt))
        for i, g in enumerate(groups, 1):
            if with_images:
                parts.append(t["group_label"].format(i=i))
                for iid, rel in zip(g["image_ids"], g["_files"]):
                    parts.append(self._ref_image(rel))
                    roles.append({"view": "reference", "image_id": iid, "type_id": g["type_id"]})
            parts.append(t["description_label"].format(i=i, description=g["description"]))
        parts.append((t["steps"] if with_images else t["steps_description_only"]).format(**fmt) + "\n\n" + t["task"])
        merged = []                                           # merge consecutive text segments
        for p in parts:
            if isinstance(p, str) and merged and isinstance(merged[-1], str):
                merged[-1] = merged[-1] + "\n" + p
            else:
                merged.append(p)
        return merged, roles, [{k: v for k, v in g.items() if not k.startswith("_")} for g in groups]

    # ------------------------------------------------------------------ inference
    def run_batch(self, qs: list[dict]) -> list[dict]:
        built = []
        for q in qs:
            try:
                built.append(self.build_parts(q))
            except Exception as e:  # noqa: BLE001 - recorded, not hidden
                built.append(e)
        todo = [b[0] for b in built if not isinstance(b, Exception)]
        results = iter(self.client.predict_parts_batch(todo) if todo else [])
        out = []
        for q, b in zip(qs, built):
            if isinstance(b, Exception):
                out.append(self._record(q, None, None, error=f"prompt construction failed: {type(b).__name__}: {b}"))
                continue
            parts, roles, groups = b
            res = next(results)
            images = [p for p in parts if not isinstance(p, str)]
            rec = self._record(q, images, res, roles=roles)
            rec["retrieval"] = {"groups": groups, "top_m": int(self.cfg["top_m"]), "augmentation": self.cfg["augmentation"],
                                "fusion": self.retrieval_manifest["fusion"],
                                "type_ranking_top5": self.retrieval[q["sample_id"]]["types"][:5]}
            out.append(rec)
        return out


__all__ = ["FineGRAGMethod", "parse_response"]
