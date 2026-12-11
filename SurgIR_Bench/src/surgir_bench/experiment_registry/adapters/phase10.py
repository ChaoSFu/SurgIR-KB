"""Local visual matching phases: 10A, 10A+, 10B.0 (test_v2), 10B.1 and 10B.2 (TopCam-only).

Arm keys: a suffix @top / @side marks a single-view arm (recomputed from the first stage in that view, as each
protocol requires: no dual-view candidates), no suffix = dual view (mean of the two views). #photo / #illus restrict the
reference set to photographs / line drawings (a KB-subset diagnostic); the _m variants restrict the records to types
that have both forms. All metrics come from the phase's own evaluator (knowledge_utilization.evaluation, unified
taxonomy: 94 KB types -> 93 evaluation types)."""
from __future__ import annotations

import hashlib
import json
import re

from .. import metrics as MX
from ..common import QWEN35, SIGLIP2, SIGLIP2_TEXT, cand, ds, kb, train, view  # noqa: F401
from ..methods import R12B_COMP, T02_COMP
from . import dig, num

WT = {"P10A": "phase10a-siglip2-local", "P10AP": "phase10aplus-local-refinement", "P10B0": "phase10b0-frozen-test",
      "P10B1": "phase10b1-domain-localization", "P10B2": "phase10b2-single-view-fusion"}
LOCAL = dict(SIGLIP2, input_resolution="384", local_feature_layer="last_hidden_state (layer 12)")


def _loc(phase: str, rel: str) -> str:
    return f"wt:{WT[phase]}:SurgIR_Bench/{rel}"


def pred_hash(per_sample: dict | None) -> str | None:
    if not isinstance(per_sample, dict) or not per_sample:
        return None
    preds = {k: (v.get("pred") if isinstance(v, dict) else v) for k, v in per_sample.items()}
    return hashlib.sha256(json.dumps(preds, sort_keys=True).encode()).hexdigest()


SPLIT_KEY = re.compile(r"^(?P<base>[^@#]+)(?:@(?P<view>top|side))?(?:#(?P<form>[a-z_]+))?$")


def _arm(phase: str, base: str) -> dict:
    """Arm metadata: canon (canonical method) or label + family + comps + role + component overrides."""
    # ------------------------------------------------------------ shared frozen baselines
    shared = {
        "R12b": dict(canon="SigLIP2 I2I + rotation (R12b)", comps=("i2i",), role="BASELINE"),
        "R13": dict(canon="SigLIP2 I2T KB v1 texts (R13)", comps=("i2t",), role="BASELINE"),
        "K00": dict(canon="SigLIP2 Zero-shot", comps=("i2t",), role="BASELINE"),
        "L00": dict(canon="SurgIR-R (R14)", comps=("i2i", "i2t"), role="BASELINE"),
        "L01": dict(canon="Name + Alias Global RRF (F-T02)", comps=("i2i", "i2t"), role="BASELINE"),
        "L02": dict(canon="Discriminative-attribute Global RRF (F-A07)", comps=("i2i", "i2t"), role="BASELINE"),
        "L03": dict(canon="SigLIP2 I2I + rotation (R12b)", comps=("i2i",), role="BASELINE"),
    }
    if base in shared and phase in ("P10A", "P10AP"):
        return shared[base]
    lp = dict(local_patch_matching="symmetric NN, uniform (S00)", reference_aggregation="rotation max, max per type")
    fgp = dict(local_patch_matching="symmetric NN on foreground patches (fgp_v2, tau 0.25)", reference_aggregation="rotation max, max per type")
    gens = {"R14": "R14", "F-T02": "F-T02", "FT02": "F-T02", "F-A07": "F-A07", "FA07": "F-A07", "K00": "K00", "R13": "R13"}
    if phase in ("P10A", "P10AP"):
        if base == "L04":
            return dict(label="Uniform Patch Matching (P00, S00), direct", fam="local matching", comps=("local",),
                        role="ABLATION", comp=dict(LOCAL, query_roi_method="none (P00 resize)", **lp))
        if base == "L05":
            return dict(label="Foreground Patch Matching (fgp_v2), direct", fam="local matching", comps=("local",),
                        role="NEGATIVE_RESULT", comp=dict(LOCAL, query_roi_method="fgp_v2 foreground patches", **fgp))
        if base == "L06":
            return dict(label="High-resolution (768) Global I2I", fam="global retrieval", comps=("i2i",), role="NEGATIVE_RESULT",
                        comp=dict(SIGLIP2, input_resolution="768 (interpolated position embedding)", **R12B_COMP))
        if base == "L07":
            return dict(label="High-resolution (768) Foreground Patch Matching", fam="local matching", comps=("local",),
                        role="NEGATIVE_RESULT", comp=dict(LOCAL, input_resolution="768", **fgp))
        if base == "L07-U":
            return dict(label="High-resolution (768) Uniform Patch Matching (diagnostic)", fam="local matching", comps=("local",),
                        role="DIAGNOSTIC", comp=dict(LOCAL, input_resolution="768", **lp))
        if base == "L04-qr":
            return dict(label="Uniform patch, query->reference only (one-directional diagnostic)", fam="local matching",
                        comps=("local",), role="DIAGNOSTIC", comp=dict(LOCAL, local_patch_matching="mean_i max_j (q->r only)"))
        if base == "L03-patchpath":
            return dict(label="Global I2I recomputed through the patch-encoding path (equivalence diagnostic)", fam="global retrieval",
                        comps=("i2i",), role="DIAGNOSTIC", comp=dict(SIGLIP2, **R12B_COMP))
        m = re.match(r"^L08-([UFH])$", base)
        if m:
            loc = {"U": "L04 uniform", "F": "L05 foreground", "H": "L07 768 foreground"}[m.group(1)]
            role = {"U": "ABLATION", "F": "MAIN_METHOD", "H": "NEGATIVE_RESULT"}[m.group(1)]
            return dict(label=f"R14 + {loc} local, top-10 RRF", fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"),
                        role=role, comp=dict(LOCAL, fusion_method="RRF inside R14 top 10", rrf_k=60, reranking_method="top-10 RRF",
                                             local_patch_matching=loc), extra=dict(candidate_top_k=10, candidate_generator="R14"))
        m = re.match(r"^RR-(R14|F-T02|F-A07|K00)-(L0[4-7])$", base)
        if m:
            return dict(label=f"local-only re-ranking ({m.group(2)}) inside the {m.group(1)} top 10", fam="local re-ranking",
                        comps=("i2i", "i2t", "local", "cand"), role="NEGATIVE_RESULT",
                        comp=dict(LOCAL, reranking_method=f"{m.group(2)} score inside top 10"),
                        extra=dict(candidate_top_k=10, candidate_generator=m.group(1)))
    if phase == "P10AP":
        m = re.match(r"^C0([0-4])-([UF])$", base)
        if m:
            g = ["R14", "F-T02 (L01)", "F-A07 (L02)", "R13", "K00 SigLIP2 zero-shot"][int(m.group(1))]
            loc = "L04 uniform" if m.group(2) == "U" else "L05 foreground"
            role = "ABLATION"
            canon = "F-T02 + P00 Uniform Local RRF" if base == "C01-U" else None
            return dict(canon=canon, label=f"{g} + {loc} local, top-10 RRF", fam="global-local fusion",
                        comps=("i2i", "i2t", "local", "cand"), role=role,
                        comp=dict(LOCAL, fusion_method="top-10 RRF", rrf_k=60, local_patch_matching=loc),
                        extra=dict(candidate_top_k=10, candidate_generator=g))
        if base == "C05":
            return dict(label="R14 + Global I2I (L03), nested RRF (control)", fam="global retrieval", comps=("i2i", "i2t", "cand"),
                        role="ABLATION", comp=dict(SIGLIP2, fusion_method="nested RRF", rrf_k=60))
        m = re.match(r"^C06-([UF])$", base)
        if m:
            return dict(label=f"direct three-branch RRF in R14 top 10 (I2I, I2T, {'uniform' if m.group(1) == 'U' else 'foreground'} local)",
                        fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"), role="ABLATION",
                        comp=dict(LOCAL, fusion_method="1/(60+r_I2I)+1/(60+r_I2T)+1/(60+r_loc)", rrf_k=60))
        if base == "C07":
            return dict(label="three-branch control: I2I counted twice (not a recommended method)", fam="global retrieval",
                        comps=("i2i", "i2t", "cand"), role="DIAGNOSTIC", comp=dict(SIGLIP2, fusion_method="2/(60+r_I2I)+1/(60+r_I2T)"))
        m = re.match(r"^(RR-R14-|RRF-R14-)?V0([0-4])-([GUF])$", base)
        if m:
            rule = ["V00 mean of view scores", "V01 mean of view ranks", "V02 view-level RRF", "V03 per-view z-score mean",
                    "V04 same-reference joint score"][int(m.group(2))]
            sig = {"G": "global I2I", "U": "uniform local", "F": "foreground local"}[m.group(3)]
            mode = {"RR-R14-": "re-ranking inside R14 top 10", "RRF-R14-": "RRF with R14 inside top 10", None: "direct"}[m.group(1)]
            return dict(label=f"view aggregation {rule}, {sig}, {mode}", fam="view aggregation", comps=("i2i", "local", "cand") if m.group(1) else ("i2i", "local"),
                        role="ABLATION" if m.group(2) != "0" else "BASELINE",
                        comp=dict(LOCAL, view_aggregation_method=rule), view_agg=rule)
        m = re.match(r"^P0([1-3])-([GU])$", base)
        if m:
            prep = {"1": "P01 aspect-preserving padding", "2": "P02 safe foreground crop (safe_roi_v2)", "3": "P03 safe crop + padding"}[m.group(1)]
            sig = "global I2I" if m.group(2) == "G" else "uniform local (S00)"
            canon = "P02 Uniform Local Direct" if base == "P02-U" else None
            role = "MAIN_METHOD" if base == "P02-U" else ("NEGATIVE_RESULT" if m.group(1) == "1" else "ABLATION")
            return dict(canon=canon, label=f"{prep}, {sig}, direct", fam="local matching" if m.group(2) == "U" else "global retrieval",
                        comps=("local",) if m.group(2) == "U" else ("i2i",), role=role,
                        comp=dict(LOCAL, query_roi_method=prep, reference_roi_method=prep, **(lp if m.group(2) == "U" else R12B_COMP)))
        m = re.match(r"^M0([2-4])$", base)
        if m:
            desc = {"2": "M02 dilated foreground mask", "3": "M03 soft foreground weighting", "4": "M04 soft weighting + background suppression"}[m.group(1)]
            return dict(label=f"{desc}, direct local", fam="local matching", comps=("local",), role="NEGATIVE_RESULT",
                        comp=dict(LOCAL, local_patch_matching=desc))
        m = re.match(r"^S0([12])$", base)
        if m:
            desc = {"1": "S01 mutual nearest neighbours", "2": "S02 geometry-aware matching (lambda_geo 0.1)"}[m.group(1)]
            return dict(label=f"{desc}, direct local", fam="local matching", comps=("local",), role="NEGATIVE_RESULT",
                        comp=dict(LOCAL, local_patch_matching=desc))
        m = re.match(r"^(D00|D01|D01s)-(R14|FT02|FA07)-([LF])$", base)
        if m:
            d = {"D00": "D00 plain support (equivalence control)", "D01": "D01 candidate-contrast weighting (CCLM)",
                 "D01s": "D01 with top-3 representative references (sensitivity)"}[m.group(1)]
            return dict(label=f"{d} inside the {gens[m.group(2)]} top 10, {'uniform' if m.group(3) == 'L' else 'foreground'} local",
                        fam="candidate-contrast matching (CCLM)", comps=("i2i", "i2t", "local", "cand"),
                        role="DIAGNOSTIC" if m.group(1) == "D00" else "NEGATIVE_RESULT",
                        comp=dict(LOCAL, reranking_method=d), extra=dict(candidate_top_k=10, candidate_generator=gens[m.group(2)]))
        if base == "A01":
            return dict(label="chain A01: P* (= P02) uniform local, direct", fam="local matching", comps=("local",), role="ABLATION",
                        canon="P02 Uniform Local Direct")
        if base == "FUSE-A01":
            return dict(label="R14 + A01 local fusion (chain diagnostic)", fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"),
                        role="DIAGNOSTIC", comp=dict(LOCAL, fusion_method="top-10 RRF", rrf_k=60), extra=dict(candidate_top_k=10, candidate_generator="R14"))
        if base == "A05":
            return dict(label="chain A05: R14 + P02 uniform local, top-10 RRF", fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"),
                        role="MAIN_METHOD", comp=dict(LOCAL, query_roi_method="P02", reference_roi_method="P02", fusion_method="top-10 RRF", rrf_k=60,
                                                      local_patch_matching="symmetric NN, uniform (S00)"),
                        extra=dict(candidate_top_k=10, candidate_generator="R14"))
        if base == "A05-FT02":
            return dict(canon="SurgIR-MG-v1", comps=("i2i", "i2t", "local", "cand"), role="MAIN_METHOD")
        if base == "A05-FA07":
            return dict(label="F-A07 + P02 uniform local, top-10 RRF", fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"),
                        role="ABLATION", comp=dict(LOCAL, query_roi_method="P02", reference_roi_method="P02", fusion_method="top-10 RRF", rrf_k=60),
                        extra=dict(candidate_top_k=10, candidate_generator="F-A07"))
        if base == "CHAIN":
            return dict(label="chain local (P02 uniform) on one reference form", fam="local matching", comps=("local",), role="DIAGNOSTIC")
    if phase == "P10B0":
        t = {"T01": dict(canon="SigLIP2 I2I + rotation (R12b)", comps=("i2i",), role="BASELINE"),
             "T02": dict(canon="SigLIP2 I2T KB v1 texts (R13)", comps=("i2t",), role="BASELINE"),
             "T03": dict(canon="SurgIR-R (R14)", comps=("i2i", "i2t"), role="BASELINE"),
             "T04": dict(canon="Name + Alias I2T (T02)", comps=("i2t",), role="ABLATION"),
             "T05": dict(canon="Name + Alias Global RRF (F-T02)", comps=("i2i", "i2t"), role="BASELINE"),
             "T06": dict(canon="P02 Uniform Local Direct", comps=("local",), role="ABLATION"),
             "T07": dict(canon="SurgIR-MG-v1", comps=("i2i", "i2t", "local", "cand"), role="MAIN_METHOD"),
             "T08": dict(canon="F-T02 + P00 Uniform Local RRF", comps=("i2i", "i2t", "local", "cand"), role="ABLATION"),
             "T09": dict(canon="F-T02 + P02 Global RRF", comps=("i2i", "i2t", "cand"), role="ABLATION"),
             "T06-P00": dict(label="uniform local direct without the crop (P00, = 10A L04)", fam="local matching", comps=("local",),
                             role="ABLATION", comp=dict(LOCAL, query_roi_method="none (P00)", **lp)),
             "T06-P02G": dict(label="P02 crop, global embedding direct", fam="global retrieval", comps=("i2i",), role="ABLATION",
                              comp=dict(SIGLIP2, query_roi_method="P02", reference_roi_method="P02", **R12B_COMP)),
             "T00": dict(canon="SigLIP2 Zero-shot", comps=("i2t",), role="BASELINE")}
        return t[base]
    if phase == "P10B1":
        bmap = {"B-R12b": "SigLIP2 I2I + rotation (R12b)", "B-R13": "SigLIP2 I2T KB v1 texts (R13)", "B-R14": "SurgIR-R (R14)",
                "B-T02": "Name + Alias I2T (T02)", "B-FT02": "Name + Alias Global RRF (F-T02)", "B-P02L": "P02 Uniform Local Direct",
                "B-MGv1": "SurgIR-MG-v1", "B-FT02+P00L": "F-T02 + P00 Uniform Local RRF", "B-FT02+P02G": "F-T02 + P02 Global RRF",
                "G0": "Name + Alias Global RRF (F-T02)"}
        if base in bmap:
            comps = {"B-R12b": ("i2i",), "B-R13": ("i2t",), "B-T02": ("i2t",), "B-P02L": ("local",)}.get(base, ("i2i", "i2t", "local", "cand"))
            if base in ("B-R14", "B-FT02", "G0"):
                comps = ("i2i", "i2t")
            return dict(canon=bmap[base], comps=comps, role="BASELINE")
        if base == "B-P00L":
            return dict(label="uniform local direct, full image (P00)", fam="local matching", comps=("local",), role="BASELINE",
                        comp=dict(LOCAL, query_roi_method="none (P00)", **lp))
        if base == "B-P02G":
            return dict(label="P02 crop, global embedding direct", fam="global retrieval", comps=("i2i",), role="BASELINE",
                        comp=dict(SIGLIP2, query_roi_method="P02", reference_roi_method="P02", **R12B_COMP))
        locz = {"R00": "R00 full image", "R01": "R01 fixed centre crop (80%)", "R02": "R02 frozen P02 (query side only, UFG-specific control)",
                "R03": "R03 generic foreground ROI (gfg_v2, label-free)", "R04": "R04 SigLIP2 saliency ROI (sal_v1)",
                "R05": "R05 SAM ViT-B non-background ROI (seg_v1)", "AMC-R03": "area-matched centre crop of R03",
                "AMC-R04": "area-matched centre crop of R04", "AMC-R05": "area-matched centre crop of R05"}
        m = re.match(r"^(Q|G1|G2)-((?:AMC-)?R0[0-5])(?:-([GL]))?$", base)
        if m:
            kind, lz, gl = m.groups()
            neg = lz in ("R04", "R05")
            if kind == "Q":
                sig = "global embedding" if gl == "G" else "uniform local (S00)"
                return dict(label=f"query ROI {locz[lz]}, {sig}, direct (reference full image)", fam="local matching" if gl == "L" else "global retrieval",
                            comps=("local",) if gl == "L" else ("i2i",), role="NEGATIVE_RESULT" if neg else ("MAIN_METHOD" if lz == "R03" and gl == "L" else "ABLATION"),
                            comp=dict(LOCAL, query_roi_method=locz[lz], reference_roi_method="none (full image)",
                                      **(lp if gl == "L" else R12B_COMP)))
            sig = "ROI global" if kind == "G1" else "ROI local (S00)"
            return dict(label=f"F-T02 (original image) + query {locz[lz]} {sig}, top-10 RRF", fam="global-local fusion",
                        comps=("i2i", "i2t", "local", "cand"), role="NEGATIVE_RESULT" if neg else ("MAIN_METHOD" if lz == "R03" and kind == "G2" else "ABLATION"),
                        comp=dict(LOCAL, query_roi_method=locz[lz], reference_roi_method="none (full image)", fusion_method="top-10 RRF with F-T02",
                                  rrf_k=60), extra=dict(candidate_top_k=10, candidate_generator="F-T02 (G0, single view when @top)"))
        same = {"A04-FL": ("SurgIR-MG-v1", ("i2i", "i2t", "local", "cand")), "A04-L": ("P02 Uniform Local Direct", ("local",)),
                "A04-FG": ("F-T02 + P02 Global RRF", ("i2i", "i2t", "cand")), "A00-FL": ("F-T02 + P00 Uniform Local RRF", ("i2i", "i2t", "local", "cand")),
                "A00-G": ("SigLIP2 I2I + rotation (R12b)", ("i2i",))}
        if base in same:   # protocol: A04 = the historical two-sided P02 (A04-FL must equal SurgIR-MG-v1), A00 = full images
            return dict(canon=same[base][0], comps=same[base][1], role="BASELINE")
        m = re.match(r"^A0([0-4])-(G|L|FG|FL)$", base)
        if m:
            qr = {"0": ("full image", "full image"), "1": ("R03 generic ROI", "full image"), "2": ("full image", "R03 generic ROI"),
                  "3": ("R03 generic ROI", "R03 generic ROI"), "4": ("frozen P02", "frozen P02")}[m.group(1)]
            sig = {"G": "global direct", "L": "local direct", "FG": "F-T02 + ROI global RRF", "FL": "F-T02 + ROI local RRF"}[m.group(2)]
            fused = m.group(2).startswith("F")
            role = "ABLATION" if m.group(1) in ("0", "1", "4") else "NEGATIVE_RESULT"
            return dict(label=f"reference-ROI ablation: query {qr[0]} / reference {qr[1]}, {sig}", fam="global-local fusion" if fused else "local matching",
                        comps=("i2i", "i2t", "local", "cand") if fused else ("local",), role=role,
                        comp=dict(LOCAL, query_roi_method=qr[0], reference_roi_method=qr[1]),
                        extra=dict(candidate_top_k=10, candidate_generator="F-T02") if fused else {})
    if phase == "P10B2":
        bb = {"B00": dict(canon="SigLIP2 Zero-shot", comps=("i2t",)), "B01": dict(canon="SigLIP2 I2I + rotation (R12b)", comps=("i2i",)),
              "B02": dict(canon="SigLIP2 I2T KB v1 texts (R13)", comps=("i2t",)), "B03": dict(canon="SurgIR-R (R14)", comps=("i2i", "i2t")),
              "B04": dict(canon="Name + Alias Global RRF (F-T02)", comps=("i2i", "i2t")), "B05": dict(canon="SurgIR-MG-v1", comps=("i2i", "i2t", "local", "cand")),
              "T02": dict(canon="Name + Alias I2T (T02)", comps=("i2t",))}
        if base in bb:
            return dict(bb[base], role="BASELINE")
        r03 = dict(LOCAL, query_roi_method="R03 generic foreground ROI (gfg_v2), query side only", reference_roi_method="none (full image)")
        if base in ("B06", "B07"):
            return dict(label=f"R03 ROI {'global' if base == 'B06' else 'local (S00)'} direct (= 10B.1 Q-R03-{'G' if base == 'B06' else 'L'})",
                        fam="local matching" if base == "B07" else "global retrieval", comps=("local",) if base == "B07" else ("i2i",), role="BASELINE", comp=r03)
        if base in ("B08", "B09"):
            return dict(label=f"F-T02 + R03 ROI {'global' if base == 'B08' else 'local'} RRF (= 10B.1 G{'1' if base == 'B08' else '2'}-R03)",
                        fam="global-local fusion", comps=("i2i", "i2t", "local", "cand"), role="BASELINE",
                        comp=dict(r03, fusion_method="top-10 RRF", rrf_k=60), extra=dict(candidate_top_k=10, candidate_generator="F-T02 (TopCam)"))
        m = re.match(r"^(D|RR|FH)-(G|L)-H0([0-3])(\*?)$", base)
        if m:
            mode, br, h, star = m.groups()
            hdesc = {"0": "H00 class max (no correction)", "1": "H01 KB-only cross-class background prior correction (lambda 0.5), class max",
                     "2": "H02 top-2 independent-group mean", "3": "H03 = H01 correction + H02"}[h]
            if star:
                hdesc = hdesc.replace("lambda 0.5", "lambda 1.0 (sensitivity)")
            mdesc = {"D": "direct 94-type recognition", "RR": "visual-only re-ranking inside the F-T02 top 10",
                     "FH": "F-T02 + corrected branch RRF (k = 60)"}[mode]
            role = "SENSITIVITY" if star else ("BASELINE" if h == "0" else ("MAIN_METHOD" if (h == "1" and br == "G") else "ABLATION"))
            return dict(label=f"R03 ROI {'global' if br == 'G' else 'local'}, {hdesc}, {mdesc}", fam="reference discriminability correction",
                        comps=("i2i", "i2t", "local", "cand") if mode != "D" else (("i2i",) if br == "G" else ("local",)), role=role,
                        comp=dict(r03, reference_discriminability_correction=hdesc, reference_aggregation=hdesc,
                                  fusion_method=("RRF with F-T02" if mode == "FH" else None), rrf_k=(60 if mode == "FH" else None),
                                  reranking_method=("visual score inside F-T02 top 10" if mode == "RR" else None)),
                        extra=(dict(candidate_top_k=10, candidate_generator="F-T02 (TopCam)") if mode != "D" else {}))
        fdef = {"F00": "F-T02 original ranking (control)", "F01": "1/(60+r_B)+1/(60+r_G) (reproduces B08)",
                "F02": "1/(60+r_B)+1/(60+r_L) (reproduces B09)", "F03": "three-branch RRF B + G + L",
                "F04": "B + ROI group rank (G+L RRF inside top 10)", "F05": "B + 0.5 G + 0.5 L",
                "F06-G": "B + 2 G (duplicated global evidence control)", "F06-L": "B + 2 L (duplicated local evidence control)",
                "E00": "consensus rule: output F-T02", "E01": "= F02", "E02": "= F03",
                "E03": "move g to rank 1 only if g = l != b", "E04": "move F04 top-1 a to rank 1 if G(a) > G(b) and L(a) > L(b)",
                "E05": "E04 + family condition"}
        if base in fdef:
            role = "BASELINE" if base in ("F00", "E00") else ("DIAGNOSTIC" if base in ("F01", "F02", "E01", "E02", "F06-G", "F06-L") else "NEGATIVE_RESULT")
            return dict(label=f"{base}: {fdef[base]}", fam="evidence-aware fusion", comps=("i2i", "i2t", "local", "cand"), role=role,
                        comp=dict(r03, fusion_method=fdef[base], rrf_k=60), extra=dict(candidate_top_k=10, candidate_generator="F-T02 (TopCam)"))
    return dict(label=f"{base} (definition: see protocol)", fam="other", comps=(), role="DIAGNOSTIC")


def _add_arm(ctx, phase, key, blk, dsname, *, src, jkey, default_view="dual", per_sample=None, transitions=None,
             comparisons=None, extra_note=None, verification=None, status=None, dsover=None):
    m = SPLIT_KEY.match(key)
    if not m:
        return None
    base, v, form = m.group("base"), m.group("view"), m.group("form")
    meta = _arm(phase, base)
    vk = {"top": "top", "side": "side"}.get(v, default_view)
    vw = view(vk, meta.get("comps", ()))
    if vk == "dual" and meta.get("view_agg"):
        vw["view_aggregation_method"] = meta["view_agg"]
    dsp = ds(dsname, **(dsover or {}))
    if vk in ("top", "side") and dsname == "dev_v2":
        dsp["n_unique_images"] = 94
    fields: dict = {}
    canon = meta.get("canon")
    parts = []
    if canon is None:
        fields.update(canonical_method_name=f"{phase} {base}: {meta['label']}", method_family=meta["fam"],
                      method_description=meta["label"], **meta.get("extra", {}))
        comp = {k: v_ for k, v_ in (meta.get("comp") or {}).items() if v_ is not None}
        parts = [comp, kb("v1_r14" if any(c in meta.get("comps", ()) for c in ("i2t",)) else "v1_visual"), train("free"), cand("kb94_eval")]
        fields["uses_vlm"] = False
        fields["uses_llm"] = False
    role = meta.get("role", "DIAGNOSTIC")
    notes = []
    if form:
        fdesc = {"photo": "reference set restricted to photographs", "illus": "reference set restricted to line drawings",
                 "photo_m": "photographs only, records of types with both forms", "illus_m": "line drawings only, records of types with both forms"}.get(form, form)
        fields["canonical_method_name"] = f"{fields.get('canonical_method_name') or canon} [{fdesc}]"
        fields["kb_version"] = f"KB v1 ({fdesc.split(',')[0]})"
        role = "DIAGNOSTIC"
        notes.append(fdesc)
        if form.endswith("_m"):
            dsp["subset_name"] = "types with both reference forms"
    mets = MX.flat(blk)
    if blk.get("unique_pairs") and dsname == "dev_v2" and vk in ("top", "side"):
        pass
    ph = pred_hash(per_sample)
    if transitions:
        fields.update(corrected=num(transitions.get("corrected")), corrupted=num(transitions.get("corrupted")),
                      net_correction=num(transitions.get("net")), corruption_rate=num(transitions.get("corruption_rate")),
                      conditional_correction_rate=num(transitions.get("correction_rate")), comparison_baseline_id=transitions.get("_ref"))
    if comparisons:
        fields.update(p_value=num(comparisons.get("p_mcnemar")), adjusted_p_value=num(comparisons.get("holm_p")),
                      l2_ci_low=dig(comparisons, "dL2_ci_dup", 0), l2_ci_high=dig(comparisons, "dL2_ci_dup", 1))
        if fields.get("comparison_baseline_id") is None:
            fields["comparison_baseline_id"] = comparisons.get("_ref")
        mets.setdefault("extra_metrics", {})["dL2_vs_baseline"] = comparisons.get("dL2")
    if extra_note:
        notes.append(extra_note)
    if status:
        fields["status"] = status
    if verification:
        fields["verification_status"] = verification
    return ctx.add(phase, key, *parts, dsp, vw, canon=canon, metrics=mets, src=src, key=jkey, experiment_role=role,
                   metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                   evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                   evaluator_version="phase8/10 unified evaluator", prediction_file=(f"{src}#per_sample/{key}" if ph else None),
                   prediction_sha256=ph, notes="; ".join(notes) if notes else None, **fields)


def _index_pairs(d: dict | None) -> dict:
    """'A-vs-B' -> {A: block with _ref=B}; first comparison per arm wins."""
    out = {}
    for k, v in (d or {}).items():
        if not isinstance(v, dict) or "-vs-" not in k:
            continue
        a, _, b = k.partition("-vs-")
        if a not in out:
            vv = dict(v)
            vv["_ref"] = b
            out[a] = vv
    return out


def ingest(ctx) -> None:
    _p10a(ctx)
    _p10ap(ctx)
    _p10b0(ctx)
    _p10b1(ctx)
    _p10b2(ctx)


def _p10a(ctx):
    src = _loc("P10A", "reports/phase10a_eval.json")
    o = ctx.json(src, "P10A")
    if not o:
        return
    cmp_ = _index_pairs({**dig(o, "comparisons", "primary"), **dig(o, "comparisons", "secondary")})
    tr = {}
    for k, v in (o.get("transitions") or {}).items():
        if "-vs-" in k:
            continue
        vv = dict(v)
        vv["_ref"] = "generator / R14 (see source)"
        tr[k] = vv
    tr.update(_index_pairs(o.get("transitions")))
    for key, blk in o["summaries"].items():
        base = SPLIT_KEY.match(key).group("base")
        _add_arm(ctx, "P10A", key, blk, "dev_v2", src=src, jkey=f"summaries/{key}", per_sample=dig(o, "per_sample", key),
                 transitions=tr.get(key), comparisons=cmp_.get(key) if key == base else None)
    for k in ("L08-U", "L08-F", "L08-H"):  # L08 arms appear only in subsets / per_sample / transitions
        if k in o["summaries"]:
            continue
        blk = dig(o, "subsets", "all", k)
        if num(blk) is not None:
            blk = {"L2_acc": blk}
        if isinstance(blk, dict):
            _add_arm(ctx, "P10A", k, dict(blk, n=124), "dev_v2", src=src, jkey=f"subsets/all/{k}", per_sample=dig(o, "per_sample", k),
                     transitions=tr.get(k), comparisons=cmp_.get(k))
    # timing
    t = dig(o, "efficiency", "timing", "native") or {}
    for r in ctx.records:
        if r["phase"] == "P10A" and r["method_family"] in ("local matching", "global-local fusion", "local re-ranking"):
            r["local_matching_ms_per_record"] = (t.get("full_94_match_s_per_record") or 0) * 1000 if "direct" in (r["method_description"] or "") else (
                (t.get("top10_match_s_per_record") or 0) * 1000 if t.get("top10_match_s_per_record") else None)
            r["hardware"] = "Apple M-series (MPS)"
            r["uses_precomputed_cache"] = True
            r["timing_notes"] = "median over 10 records; reference tokens pre-encoded and cached"


def _p10ap(ctx):
    src = _loc("P10AP", "reports/phase10aplus_eval.json")
    o = ctx.json(src, "P10AP")
    if not o:
        return
    prim = o.get("primary") or {}
    cmp_ = _index_pairs({**(prim if isinstance(prim, dict) else {}), **(o.get("secondary") or {})})
    tr = _index_pairs(o.get("transitions"))
    for k, v in (o.get("transitions") or {}).items():
        if "-vs-" not in k and isinstance(v, dict) and k not in tr:
            vv = dict(v)
            vv["_ref"] = "generator (see source)"
            tr[k] = vv
    for key, blk in o["summaries"].items():
        base = SPLIT_KEY.match(key).group("base")
        _add_arm(ctx, "P10AP", key, blk, "dev_v2", src=src, jkey=f"summaries/{key}", per_sample=dig(o, "per_sample", key),
                 transitions=tr.get(key), comparisons=cmp_.get(key) if key == base else None)


def _p10b0(ctx):
    src = _loc("P10B0", "reports/phase10b0_test_eval.json")
    o = ctx.json(src, "P10B0")
    if o:
        cmp_ = _index_pairs({**(o.get("primary") or {}), **(o.get("secondary") or {})})
        tr = _index_pairs(o.get("transitions"))
        for key, blk in o["table_A"].items():
            b = dict(blk)
            note = b.pop("note", None)
            _add_arm(ctx, "P10B0", key, b, "test_v2", src=src, jkey=f"table_A/{key}", per_sample=dig(o, "per_sample", key),
                     transitions=tr.get(key), comparisons=cmp_.get(key), extra_note=note)
        for key, blk in (o.get("single_view") or {}).items():
            for v in ("top", "side"):
                if num(blk.get(v)) is None:
                    continue
                mets = {"L2_acc": blk[v]}
                if num(dig(o, "single_view_mrr", key, v)) is not None:
                    mets["MRR"] = o["single_view_mrr"][key][v]
                _add_arm(ctx, "P10B0", f"{key}@{v}", mets, "test_v2", src=src, jkey=f"single_view/{key}/{v}",
                         transitions=tr.get(f"{key}@{v}"), comparisons=cmp_.get(f"{key}@{v}"),
                         extra_note="single-view secondary diagnostic recomputed from the first stage (no dual-view candidates); only L2 / MRR recorded")
        eff = o.get("efficiency", {})
        tm = dig(eff, "timing") or {}
        for r in ctx.records:
            if r["phase"] == "P10B0" and r["original_method_id"] == "T07":
                r["online_inference_ms_per_record"] = (tm.get("total_top10_path_s") or 0) * 1000 or None
                r["local_matching_ms_per_record"] = (tm.get("local_top10_only_s") or 0) * 1000 or None
                r["hardware"] = "Apple M-series (MPS)"
                r["uses_precomputed_cache"] = True
                r["timing_notes"] = tm.get("note")
    dsrc = _loc("P10B0", "reports/phase10b0_dev_eval.json")
    d = ctx.json(dsrc, "P10B0")
    if d:
        for key, blk in (d.get("metrics") or {}).items():
            now = blk.get("now") or {}
            _add_arm(ctx, "P10B0", key, now, "dev_v2", src=dsrc, jkey=f"metrics/{key}/now",
                     extra_note=f"dev_v2 regression of the frozen pipeline (reproduces Phase 10A+ {blk.get('phase10aplus_arm')}: equal={blk.get('equal')})")
        for key, val in (d.get("single_view") or {}).items():
            if num(val) is not None:
                _add_arm(ctx, "P10B0", key, {"L2_acc": val}, "dev_v2", src=dsrc, jkey=f"single_view/{key}",
                         extra_note="dev_v2 single-view regression (L2 only)")
    for r in ctx.records:
        if r["phase"] == "P10B0" and r["dataset_group"] == "dev_v2" and r["experiment_role"] not in ("BASELINE",):
            r["experiment_role"] = "DIAGNOSTIC"


def _p10b1(ctx):
    src = _loc("P10B1", "reports/phase10b1_eval.json")
    o = ctx.json(src, "P10B1")
    if not o:
        return
    cmp_ = _index_pairs({**(o.get("primary") or {}), **(o.get("secondary") or {})})
    tr = _index_pairs(o.get("transitions"))
    for key, blk in o["metrics"].items():
        _add_arm(ctx, "P10B1", key, blk, "dev_v2", src=src, jkey=f"metrics/{key}", per_sample=dig(o, "per_sample", key),
                 transitions=tr.get(key), comparisons=cmp_.get(key))
    for key in ("G0", "G0@top", "G0@side"):
        if key not in o["metrics"] and isinstance(dig(o, "per_sample", key), dict):
            ctx.note("P10B1", f"{key}: per-sample block only (no metric block); = F-T02 (B-FT02) per protocol")
    # oracle (candidate-restricted) - ORACLE records
    for lz, blk in (o.get("oracle") or {}).items():
        if not isinstance(blk, dict):
            continue
        for branch, sb in blk.items():
            if not isinstance(sb, dict) or num(sb.get("oracle_L2")) is None:
                continue
            tag = re.sub(r"[^A-Za-z0-9]+", "", branch.replace("F-T02 + ROI ", ""))
            ctx.add("P10B1", f"ORACLE-{lz}-{tag}@top", ds("dev_v2", n_unique_images=94), view("top", ("i2i", "i2t", "local", "cand")),
                    kb("v1_r14"), train("free"), cand("kb94_eval"),
                    metrics={"l2_accuracy": sb["oracle_L2"], "extra_metrics": {"oracle_L2_in_candidates": sb.get("oracle_L2_in_candidates"),
                                                                             "actual_arm": sb.get("actual"), "actual_L2": sb.get("actual_L2"),
                                                                             "baseline_L2": sb.get("baseline_L2")}},
                    src=src, key=f"oracle/{lz}/{branch}", experiment_role="ORACLE", is_oracle=True,
                    canonical_method_name=f"P10B1 oracle: best of F-T02 or {branch} ({lz})", method_family="oracle",
                    metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                    evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                    leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE (uses GT to pick the branch)")


def _p10b2(ctx):
    src = _loc("P10B2", "reports/phase10b2_eval.json")
    o = ctx.json(src, "P10B2")
    if not o:
        return
    cmp_ = _index_pairs({**(o.get("primary") or {}), **(o.get("secondary") or {})})
    tr = _index_pairs(o.get("transitions"))
    for k, v in (o.get("transitions_vs_MGv1") or {}).items():
        pass
    for key, blk in o["metrics"].items():
        k2 = key + "@top"  # every 10B.2 arm is TopCam-only
        b = dict(blk)
        b.setdefault("n", 124)
        _add_arm(ctx, "P10B2", k2, b, "dev_v2", src=src, jkey=f"metrics/{key}", per_sample=dig(o, "per_sample", key),
                 transitions=tr.get(key), comparisons=cmp_.get(key), default_view="top")
    tm = o.get("timing") or {}
    for r in ctx.records:
        if r["phase"] == "P10B2":
            r["hardware"] = "Apple M-series (MPS)"
            r["uses_precomputed_cache"] = True
    ob = o.get("oracle") or {}
    for name, blk in ob.items():
        if name in ("breakdown", "actual") or not isinstance(blk, dict):
            continue
        val = blk.get("oracle_unrestricted")
        if num(val) is None:
            continue
        ctx.add("P10B2", f"ORACLE-{name.replace(',', '+')}@top", ds("dev_v2", n_unique_images=94), view("top", ("i2i", "i2t", "local", "cand")),
                kb("v1_r14"), train("free"), cand("kb94_eval"),
                metrics={"l2_accuracy": val, "extra_metrics": {"oracle_in_candidates": blk.get("oracle_in_candidates")}}, src=src, key=f"oracle/{name}",
                experiment_role="ORACLE", is_oracle=True, canonical_method_name=f"P10B2 oracle: best of branches {{{name}}}",
                method_family="oracle", metric_level="RECORD", metric_type_basis="EVAL_TYPE",
                evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)", evaluation_mode="UNIFIED",
                leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE (uses GT to pick the branch)")
