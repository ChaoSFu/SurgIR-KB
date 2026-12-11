"""R05 generic pretrained segmentation ROI (protocol section 5.7), version SEG_VERSION.

Model (one, frozen): facebook/sam-vit-base, revision 70c1a07f894ebb5b307fd9eaaee97b9dfc16068f (Apache-2.0, ~94 M parameters),
run locally through transformers' class-agnostic "mask-generation" pipeline (automatic mask generation: a 32 x 32 point grid,
pred_iou_thresh 0.88, stability_score_thresh 0.95, crops_nms_thresh 0.7, no crop layers - the library defaults). No prompt
text, no class name, no box, no GT; the only spatial prompt is the fixed point grid.

Mask selection (frozen, class-agnostic; select() is pure numpy):
  background-like  area >= 80 % of the image, or covering >= 20 % of the image's border pixels, or touching >= 3 sides
  speck            area < 0.1 % of the image
  object masks     all others; their union is the foreground (several masks of one instrument - rings, shanks, jaws -
                   merge; no largest-mask rule, no aspect-ratio rule)
  cleanup          connected components (8-neighbourhood) of the union smaller than 5 % of the largest are dropped
  reliability      no object mask -> no_object_mask; union > 60 % of the image -> foreground_too_large
  box              tight box of the union -> roi_safety.safe_box (0.15 margin, 2 % / 90 % area)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

from . import roi_safety as RS
from .base import STATUS_OK, make_result

SEG_VERSION = "seg_v1"
SEG_MODEL = {"model_id": "facebook/sam-vit-base", "revision": "70c1a07f894ebb5b307fd9eaaee97b9dfc16068f", "license": "apache-2.0",
             "task": "mask-generation", "points_per_crop": 32, "points_per_batch": 64, "pred_iou_thresh": 0.88,
             "stability_score_thresh": 0.95, "crops_nms_thresh": 0.7, "crops_n_layers": 0}
SEG = {"bg_area": 0.80, "bg_border": 0.20, "bg_sides": 3, "speck_area": 0.001, "min_comp_rel": 0.05, "max_union_share": 0.60, **RS.SAFE}


def border_stats(m: np.ndarray) -> tuple[float, int]:
    """(share of the image's border pixels inside the mask, number of sides touched)."""
    edges = [m[0], m[-1], m[:, 0], m[:, -1]]
    sides = sum(bool(e.any()) for e in edges)
    tot = 2 * (m.shape[0] + m.shape[1]) - 4
    on = int(m[0].sum() + m[-1].sum() + m[1:-1, 0].sum() + m[1:-1, -1].sum())
    return on / float(tot), sides


def select(masks: list[np.ndarray], p: dict | None = None) -> tuple[np.ndarray | None, dict]:
    """masks: boolean [H, W] arrays (any order) -> (union of object masks or None, diagnostics)."""
    p = p or SEG
    roles = []
    union = None
    for m in masks:
        a = float(m.mean())
        c, sides = border_stats(m)
        if a >= p["bg_area"] or c >= p["bg_border"] or sides >= p["bg_sides"]:
            roles.append("background")
            continue
        if a < p["speck_area"]:
            roles.append("speck")
            continue
        roles.append("object")
        union = m.copy() if union is None else (union | m)
    info = {"n_masks": len(masks), "n_background": roles.count("background"), "n_speck": roles.count("speck"), "n_object": roles.count("object")}
    if union is None:
        return None, info
    lab, n = ndi.label(union, structure=np.ones((3, 3), dtype=bool))
    sizes = ndi.sum(union, lab, np.arange(1, n + 1))
    keep = [j + 1 for j in range(n) if sizes[j] >= p["min_comp_rel"] * sizes.max()]
    union = np.isin(lab, keep)
    info.update(components_raw=int(n), components_kept=len(keep), union_share=round(float(union.mean()), 6))
    return union, info


class SamLocalizer:
    """Loads the frozen pipeline once (local files only), localizes images, then release() frees the model."""

    def __init__(self, device: str | None = None, model: dict | None = None, cfg: dict | None = None):
        import torch
        from transformers import pipeline
        self.model_cfg = model or SEG_MODEL
        self.cfg = cfg or SEG
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.pipe = pipeline(self.model_cfg["task"], model=self.model_cfg["model_id"], revision=self.model_cfg["revision"], device=self.device)
        self.n_params = int(sum(q.numel() for q in self.pipe.model.parameters()))

    def fingerprint(self) -> dict:
        from huggingface_hub import try_to_load_from_cache
        from ..patch_encoder import sha256_path
        f = try_to_load_from_cache(self.model_cfg["model_id"], "model.safetensors", revision=self.model_cfg["revision"])
        return {**self.model_cfg, "weights_sha256": sha256_path(f) if isinstance(f, str) else None, "n_params": self.n_params,
                "device": self.device, "version": SEG_VERSION}

    def masks(self, im) -> list[np.ndarray]:
        m = self.model_cfg
        out = self.pipe(im.convert("RGB"), points_per_batch=m["points_per_batch"], points_per_crop=m["points_per_crop"],
                        pred_iou_thresh=m["pred_iou_thresh"], stability_score_thresh=m["stability_score_thresh"],
                        crops_nms_thresh=m["crops_nms_thresh"], crops_n_layers=m["crops_n_layers"])
        return [np.asarray(x.cpu().numpy() if hasattr(x, "cpu") else x).astype(bool) for x in out["masks"]]

    def localize(self, image_id: str, im, fp: dict | None = None) -> dict:
        W, H = im.size
        ms = self.masks(im)
        union, info = select(ms, self.cfg)
        if union is None:
            return make_result(image_id, "R05", (W, H), None, "fallback_full_image:no_object_mask", diagnostics=info, model_fingerprint=fp, cfg=self.cfg)
        if union.mean() > self.cfg["max_union_share"]:
            return make_result(image_id, "R05", (W, H), None, "fallback_full_image:foreground_too_large", mask=union, diagnostics=info,
                               model_fingerprint=fp, cfg=self.cfg)
        core = RS.mask_bbox(union)
        info["core_box"] = core
        box, why = RS.safe_box(core, W, H, self.cfg["margin"], self.cfg["min_area"], self.cfg["max_area"])
        if box is None:
            return make_result(image_id, "R05", (W, H), None, f"fallback_full_image:{why}", mask=union, diagnostics=info, model_fingerprint=fp, cfg=self.cfg)
        return make_result(image_id, "R05", (W, H), box, STATUS_OK, mask=union, diagnostics=info, model_fingerprint=fp, cfg=self.cfg)

    def release(self) -> None:
        del self.pipe
        if self.device == "mps":
            self.torch.mps.empty_cache()
