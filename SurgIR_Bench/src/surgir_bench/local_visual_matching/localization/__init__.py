"""Phase 10B.1 domain-independent instrument localization (docs/phase10b1_protocol.md). Version LOC_VERSION.

Every localizer sees one RGB image (plus, for R04, the frozen SigLIP2 patch tokens of that same image) and its own
frozen configuration - never a dataset name, a camera view, a class label, a candidate name or the ground truth. It
returns one record (base.make_result): a box in original-image pixels, an optional pixel mask, a status, a fallback
flag, the ROI area ratio and label-free quality diagnostics. No localizer predicts an instrument class.

  R00  full image                      (no crop)
  R01  fixed centre crop               center_crop.py (80 % of width and height)
  R02  frozen P02 safe ROI             retrieval/stage2.roi_box via preprocessing.plan - UFG-specific historical control
  R03  generic foreground ROI          generic_foreground.py (border colour model + edges, no tray / holder rule)
  R04  SigLIP2 border-contrast ROI     siglip2_saliency.py (patch-token figure-ground against the border tokens)
  R05  SAM non-background ROI          generic_segmentation.py (class-agnostic automatic masks, frozen selection rule)
Shared: roi_safety.py (P02's 0.15 x longer-side margin and 2 % / 90 % area fallback), diagnostics.py.
"""
from __future__ import annotations

LOC_VERSION = "loc_v1"
METHODS = ("R00", "R01", "R02", "R03", "R04", "R05")
GENERIC = ("R03", "R04", "R05")
