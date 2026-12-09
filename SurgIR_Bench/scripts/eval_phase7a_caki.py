#!/usr/bin/env python3
"""Phase 7A - CAKI, evaluation side: the only Phase 7A script that reads the dev ground truth.

  python scripts/eval_phase7a_caki.py baseline coverage diagnostics      # after `phase7a_caki.py evidence`; writes the gate
  python scripts/eval_phase7a_caki.py fusion robustness table             # after `phase7a_caki.py fusion` / `robustness`

Reports (local, git-ignored): reports/phase7a_{baseline_reproduction, oracle_analysis, kb_coverage, intervention_diagnostics,
reliability_results, fusion_results, robustness_results}.{md,json} (+ csv), reports/phase7a_gate.json and
reports/phase7a_results_table.md. Unified L1 / L2 (bp1_taxonomy_v1), duplicate-group cluster bootstrap (10,000, seed 0).
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import read_json, read_jsonl, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.bp1.unified import holm  # noqa: E402
from surgir_bench.phase7a_caki import assets as A  # noqa: E402
from surgir_bench.phase7a_caki import evaluation as EV  # noqa: E402
from surgir_bench.phase7a_caki import evidence as ev  # noqa: E402
from surgir_bench.phase7a_caki import pipeline as P  # noqa: E402
from surgir_bench.phase7a_caki import variants as V  # noqa: E402

BASE = {"CAKI-B0": ("I2I (R12b)", "CAKI-B0_I2I"), "CAKI-B1": ("I2T (R13)", "CAKI-B1_I2T"), "CAKI-B2": ("Frozen R14", "CAKI-B2_R14")}
TABLE = ["CAKI-01", "CAKI-02", "CAKI-03", "CAKI-04", "CAKI-05", "CAKI-06", "CAKI-07", "CAKI-08"]


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def f3(x) -> str:
    return "-" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"


def cis(c) -> str:
    return "-" if not c or c[0] is None else f"[{c[0]:.3f}, {c[1]:.3f}]"


def pci(c) -> str:
    return "-" if not c or c[0] is None else f"[{100 * c[0]:+.1f}, {100 * c[1]:+.1f}]"


class Ctx:
    def __init__(self, a):
        self.cfg = A.load_config(a.config)
        self.out = resolve_path(a.out)
        self.rep = resolve_path(a.reports)
        self.rep.mkdir(parents=True, exist_ok=True)
        self.man = read_json(self.out / "manifest_evidence.json")
        self.ids = [r["sample_id"] for r in read_jsonl(self.out / "rankings" / "CAKI-B2_R14.jsonl")]
        self.gt = EV.GT(self.cfg, self.ids, resolve_path)
        self.base = {k: P.read_rankings(self.out / "rankings" / f"{f}.jsonl") for k, (_, f) in BASE.items()}
        self.sig = read_jsonl(self.out / "signals.jsonl")
        self.E = P.load_evidence(self.out / "evidence.npz")
        self.row_of = P.row_index(self.E)
        self.types = sorted({t for r in self.base["CAKI-B2"].values() for t in r})
        self.tix = {t: j for j, t in enumerate(self.types)}
        self.boot = self.cfg["diagnostics"]["bootstrap"]

    def write(self, name: str, md: list[str], js: dict):
        (self.rep / f"{name}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        write_json(self.rep / f"{name}.json", {"created_at": utc_now(), "ground_truth": self.gt.manifest["sha256"], **js})
        print(f"written: reports/{name}.md")


def strip(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "correct"}


# ---------------------------------------------------------------------------------------------------- baseline + oracle
def cmd_baseline(c: Ctx):
    res = {k: c.gt.metrics(c.base[k]) for k in BASE}
    md = ["# Phase 7A - baseline reproduction (dev_v2, 124 records / 94 unique pairs)", "",
          f"Reproduction of the frozen rankings from the cached SigLIP2 embeddings: {c.man['reproduction']}", "",
          "| ID | Method | L1 Acc | L1 F1 | L2 Acc | L2 F1 | L2 Acc (unique pairs) | R@1 | R@3 | R@5 | R@10 | R@20 | MRR | KB-type R@1 | KB-type R@5 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, (name, _) in BASE.items():
        m = res[k]
        r, rk = m["retrieval"]["eval_type"], m["retrieval"]["kb_type"]
        md.append(f"| {k} | {name} | {pct(m['L1_acc'])} | {f3(m['L1_macro_f1'])} | {pct(m['L2_acc'])} | {f3(m['L2_macro_f1'])} | {pct(m['L2_acc_unique'])} | "
                  f"{pct(r['R@1'])} | {pct(r['R@3'])} | {pct(r['R@5'])} | {pct(r['R@10'])} | {pct(r['R@20'])} | {f3(r['MRR'])} | {pct(rk['R@1'])} | {pct(rk['R@5'])} |")
    md += ["", "R@K / MRR over evaluation types (the unified L2 level); KB-type R@K is the historical level (R14 R@1 34.7%)."]
    c.write("phase7a_baseline_reproduction", md, {"metrics": {k: strip(v) for k, v in res.items()}, "reproduction": c.man["reproduction"]})
    # oracle
    c1, c2, c3 = (np.array(res[k]["correct"], dtype=bool) for k in ("CAKI-B0", "CAKI-B1", "CAKI-B2"))
    reps = sorted({u: i for i, u in reversed(list(enumerate(c.gt.unit)))}.values())
    r = res["CAKI-B2"]["retrieval"]["eval_type"]

    def block(ix):
        a, b, d = c1[ix], c2[ix], c3[ix]
        n = len(ix)
        return {"n": n, "I2I": round(float(a.mean()), 6), "I2T": round(float(b.mean()), 6), "R14": round(float(d.mean()), 6),
                "oracle_I2I_I2T": round(float((a | b).mean()), 6), "oracle_I2I_I2T_R14": round(float((a | b | d).mean()), 6),
                "I2I_only": int((a & ~b).sum()), "I2T_only": int((~a & b).sum()), "both": int((a & b).sum()), "neither": int((~a & ~b).sum()),
                "neither_but_R14": int((~a & ~b & d).sum()), "any_but_not_R14": int(((a | b) & ~d).sum()),
                "recoverable_error_rate": round(float(((a | b) & ~d).sum() / n), 6)}
    W = EV.unit_weights(c.gt.unit, c.boot["n_resamples"], c.boot["seed"])
    rec = ((c1 | c2) & ~c3).astype(float)
    orc = {"records": block(np.arange(len(c.ids))), "unique_pairs": block(np.array(reps)),
           "recoverable_error_rate_ci": EV.ci(EV.boot_mean(rec, W)),
           "R14_candidate_ceiling": {k: r[k] for k in ("R@5", "R@10", "R@20")}}
    o = orc["records"]
    md = ["# Phase 7A - oracle analysis (evaluation side only; never used for inference)", "",
          "| Quantity | Records (124) | Unique pairs (94) |", "|---|---:|---:|"]
    for k, lab in (("I2I", "I2I top-1 L2"), ("I2T", "I2T top-1 L2"), ("R14", "R14 top-1 L2"), ("oracle_I2I_I2T", "Oracle(I2I, I2T)"),
                   ("oracle_I2I_I2T_R14", "Oracle(I2I, I2T, R14)")):
        md.append(f"| {lab} | {pct(o[k])} | {pct(orc['unique_pairs'][k])} |")
    for k, lab in (("both", "both correct"), ("I2I_only", "I2I correct, I2T wrong"), ("I2T_only", "I2T correct, I2I wrong"), ("neither", "both wrong"),
                   ("neither_but_R14", "both wrong but R14 correct"), ("any_but_not_R14", "at least one modality correct but R14 wrong")):
        md.append(f"| {lab} | {o[k]} | {orc['unique_pairs'][k]} |")
    md += [f"| Recoverable error rate | {pct(o['recoverable_error_rate'])} {pci(orc['recoverable_error_rate_ci'])} | {pct(orc['unique_pairs']['recoverable_error_rate'])} |",
           f"| R14 candidate ceiling R@5 / R@10 / R@20 | {pct(r['R@5'])} / {pct(r['R@10'])} / {pct(r['R@20'])} | |", "",
           "Recoverable error rate = N(any single modality correct AND R14 wrong) / N; interval: duplicate-group cluster bootstrap."]
    c.write("phase7a_oracle_analysis", md, orc)


# ---------------------------------------------------------------------------------------------------- KB coverage
def cmd_coverage(c: Ctx):
    cov = read_json(c.out / "coverage_audit.json")
    dup = read_json(c.out / "duplicate_groups.json")
    av = read_json(c.out / "pair_availability.json")
    meta = read_jsonl(c.out / "reference_metadata.jsonl")
    k = int(c.cfg["candidates"]["k"])
    # GT-containing pairs (evaluation side)
    rows = []
    for qi, s in enumerate(c.ids):
        g = c.gt.lab[s]["kb_type"]
        top = c.base["CAKI-B2"][s][:k]
        if g not in top:
            continue
        for t in top:
            if t != g and c.gt.eval_type(t) != c.gt.lab[s]["type"]:
                a, b = c.tix[g], c.tix[t]
                rows.append(c.row_of[(qi, min(a, b), max(a, b))])
    cnt = c.E["counts"][rows]
    gtc = {}
    for f in ("MFR", "RG", "REP", "BAL", "RND", "SRC", "TXT"):
        _, _, Vf, Ef = ev.family_stats(cnt[:, ev.FAM[f]])
        gtc[f] = {"valid_share": round(float((Vf > 0).mean()), 6), "missing_share": round(float((cnt[:, ev.FAM[f], ev.MIS] > 0).mean()), 6)}
    by_t = defaultdict(list)
    for m in meta:
        by_t[m["class_id"]].append(m)
    gt_kb = [c.gt.lab[s]["kb_type"] for s in c.ids]
    gt_stats = {"records": len(gt_kb), "gt_types": len(set(gt_kb)),
                "records_gt_single_manufacturer": sum(len({m["manufacturer"] for m in by_t[t]}) == 1 for t in gt_kb),
                "records_gt_single_group": sum(len({m["duplicate_group_id"] for m in by_t[t]}) == 1 for t in gt_kb),
                "records_gt_one_representation": sum(len({m["representation_type"] for m in by_t[t]}) == 1 for t in gt_kb)}
    mc = defaultdict(int)
    for t in set(gt_kb):
        mc[len({m["manufacturer"] for m in by_t[t]})] += 1
    gt_stats["gt_types_manufacturer_count"] = dict(sorted(mc.items()))
    md = ["# Phase 7A - knowledge-base coverage audit (FineG KB v1, 373 references)", "",
          "| Metric | Value |", "|---|---:|"]
    for key, lab in (("n_l2_types", "Number of L2 (KB) types"), ("n_reference_images", "Number of reference images"),
                     ("n_unique_reference_groups", "Number of unique reference groups"),
                     ("types_ge2_independent_references", "Types with >= 2 independent references"),
                     ("types_ge3_independent_references", "Types with >= 3 independent references"),
                     ("types_ge2_manufacturers", "Types with >= 2 manufacturers"), ("types_ge3_manufacturers", "Types with >= 3 manufacturers"),
                     ("types_photo_and_illustration", "Types with both photographs and illustrations"),
                     ("types_with_source_provenanced_descriptions", "Types with source-provenanced descriptions"),
                     ("types_with_multiple_textual_representations", "Types with multiple textual representations (>= 2 texts)"),
                     ("types_with_all_three_text_fields", "Types with name, family and attribute texts")):
        md.append(f"| {lab} | {cov[key]} |")
    md += ["", f"Manufacturers: {cov['manufacturers']}; sources (KB folders): {cov['sources']}; representations: {cov['representations']}; "
               f"manufacturer / folder mismatches: {cov['manufacturer_folder_mismatch']}.",
           f"Reference count per type: {cov['reference_count_distribution']}; independent groups per type: {cov['independent_group_count_distribution']}.",
           "", "## Near duplicates", "",
           f"Rule: minimum-rotation 4096-bit dHash <= {dup['rule']['max_hamming']}: {len(dup['edges'])} edges, {dup['n_groups']} groups, "
           f"{dup['cross_type_groups']} groups span two KB types, {dup['cross_manufacturer_groups']} span manufacturers.",
           f"Sensitivity (benchmark 200-bit rule): {dup['sensitivity']['max_hamming_200']}; pairs at <= 50/100/150/200 bits: {dup['sensitivity']['pairs_le']}.",
           "Since no group spans manufacturers, duplicate-group-aware manufacturer removal is identical to plain manufacturer removal.",
           "", f"## Intervention availability on the R14 top-{k} candidate pairs (no GT; {av['n_pairs']} query-pair rows)", "",
           "| Family | Valid (>= 1 SUPPORT / CONFLICT / TIE) | Eligible | MISSING present | NO_OP only | GT-containing pairs: valid | GT-containing pairs: MISSING |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for f in ("MFR", "RG", "REP", "BAL", "RND", "SRC", "TXT"):
        x = av[f]
        md.append(f"| {f} | {pct(x['valid_share'])} | {pct(x['eligible_share'])} | {pct(x['missing_share'])} | {pct(x['noop_only_share'])} | "
                  f"{pct(gtc[f]['valid_share'])} | {pct(gtc[f]['missing_share'])} |")
    md += [f"| any structured (MFR/RG/REP/BAL) | {pct(av['any_structured_valid_share'])} | | | | | |",
           f"| none | {pct(av['no_structured_valid_share'])} | | | | | |", "",
           f"GT-containing pairs (evaluation side): {len(rows)} pairs. GT types: {gt_stats}.",
           "SRC is a baseline (each manufacturer alone), not an intervention; TXT is a text-field intervention, not a source intervention."]
    c.write("phase7a_kb_coverage", md, {"coverage": cov, "duplicates": {k2: v for k2, v in dup.items()}, "pair_availability": av,
                                         "gt_containing_pairs": {"n": len(rows), "families": gtc}, "gt_types": gt_stats})
    with open(c.rep / "phase7a_class_x_manufacturer.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        ms = sorted(cov["manufacturers"])
        w.writerow(["type", *ms, "photo", "illustration", "groups"])
        groups = defaultdict(set)
        for m in meta:
            groups[m["class_id"]].add(m["duplicate_group_id"])
        for t in c.types:
            w.writerow([t, *[cov["class_x_manufacturer"][t][m] for m in ms], *[cov["class_x_representation"][t][p] for p in ("photo", "illustration")],
                        len(groups[t])])


# ---------------------------------------------------------------------------------------------------- diagnostics
def extra_top1(c: Ctx) -> dict:
    """Further I2I top-1 signals from the evidence (per family, and the missing-evidence controls)."""
    out = {"i2i": {}}
    specs = {**{f"family_{f}": ([f], 2.0, True, "ignore") for f in V.STRUCT},
             "naive_missing_as_conflict": (V.STRUCT, 2.0, False, "conflict"), "ignore_missing_no_shrink": (V.STRUCT, 2.0, False, "ignore")}
    for name, (fams, nu, shrink, missing) in specs.items():
        r = ev.reliability(c.E["counts"], fams, nu, shrink, missing)
        vals = []
        for qi, s in enumerate(c.sig):
            o = [c.tix[t] for t in s["i2i"]["top10"]]
            rows = [c.row_of[(qi, min(o[0], y), max(o[0], y))] for y in o[1:]]
            vals.append(float(np.mean([r["R_eff"][i] for i in rows])))
        out["i2i"][name] = vals
    return out


def cmd_diagnostics(c: Ctx):
    edges = c.cfg["diagnostics"]["reliability_bins"]
    diag = EV.top1_diagnostics(c.gt, c.sig, extra_top1(c), c.boot, edges)
    rel = {"i2i": ev.reliability(c.E["counts"], V.STRUCT, 2.0), "i2t": ev.reliability(c.E["counts"], ["TXT"], 2.0)}
    pw = EV.pairwise_correctness(c.gt, c.E, c.row_of, c.base["CAKI-B2"], c.types, int(c.cfg["candidates"]["k"]), rel, c.boot)
    # margin percentiles (label-free) for the margin routing baseline
    marg = {"i2i": [], "i2t": []}
    tops = {"i2i": np.array([s["i2i"]["margin"] for s in c.sig]), "i2t": np.array([s["i2t"]["margin"] for s in c.sig])}
    for qi, s in enumerate(c.ids):
        A_, B_ = c.base["CAKI-B0"][s][0], c.base["CAKI-B1"][s][0]
        a, b = c.tix[A_], c.tix[B_]
        if a == b:
            marg["i2i"].append(1.0)
            marg["i2t"].append(1.0)
            continue
        i = c.row_of[(qi, min(a, b), max(a, b))]
        d1 = c.E["d0"][i, 0] * (1 if a < b else -1)          # I2I score(A) - score(B)
        d2 = -c.E["d0"][i, 1] * (1 if a < b else -1)         # I2T score(B) - score(A)
        marg["i2i"].append(float((tops["i2i"] <= d1).mean()))
        marg["i2t"].append(float((tops["i2t"] <= d2).mean()))
    base = {"i2i": c.base["CAKI-B0"], "i2t": c.base["CAKI-B1"], "r14": c.base["CAKI-B2"]}
    routing = EV.conflict_routing(c.gt, c.E, c.row_of, base, c.types, rel["i2i"], None, marg, c.boot)
    g = EV.gate(diag, routing, c.sig, c.cfg["diagnostics"]["gate"])
    write_json(c.rep / "phase7a_gate.json", {"created_at": utc_now(), **g, "protocol": "docs/phase7a_caki_protocol.md section 8",
                                              "evidence_sha256": c.man["evidence"]["sha256"]})
    # diagnostics report: states, margins, RND matching
    rows10 = [c.row_of[(qi, min(c.tix[x], c.tix[y]), max(c.tix[x], c.tix[y]))] for qi, s in enumerate(c.ids)
              for i, x in enumerate(c.base["CAKI-B2"][s][:10]) for y in c.base["CAKI-B2"][s][i + 1:10]]
    states = EV.state_summary(c.E, rows10)
    mg = c.E["margins"][rows10]
    md = ["# Phase 7A - knowledge-intervention diagnostics (R14 top-10 candidate pairs, all 124 records)", "",
          "| Family | " + " | ".join(ev.STATES) + " |", "|---|" + "---:|" * len(ev.STATES)]
    for f, st in states.items():
        md.append(f"| {f} | " + " | ".join(str(st[s]) for s in ev.STATES) + " |")
    rnd = c.man["evidence"]["rnd_matched_group_counts"]
    md += ["", f"RND matched removal: identical removal counts by construction; equal remaining independent-group counts in "
               f"{rnd['matched']} of {rnd['total']} controls ({pct(rnd['matched'] / max(rnd['total'], 1))}).",
           "", "Aligned margins after structured interventions (sign(Delta_0) * Delta_j, cosine units; per pair, then summarised over pairs):", "",
           "| Statistic | median over pairs | IQR over pairs |", "|---|---:|---:|"]
    for j, lab in enumerate(("median signed margin", "minimum signed margin", "margin IQR", "relative margin degradation")):
        x = mg[:, j][np.isfinite(mg[:, j])]
        md.append(f"| {lab} | {f3(float(np.median(x))) if x.size else '-'} | {f3(float(np.percentile(x, 75) - np.percentile(x, 25))) if x.size else '-'} |")
    rr = rel["i2i"]
    md += ["", f"I2I structured reliability on these pairs: R available {pct(float(rr['available'][rows10].mean()))}; "
               f"mean R {f3(float(np.nanmean(rr['R'][rows10])))}; mean Q {f3(float(np.nanmean(rr['Q'][rows10])))}; "
               f"mean R_eff {f3(float(np.mean(rr['R_eff'][rows10])))}; share R_eff > 0.5: {pct(float((rr['R_eff'][rows10] > 0.5).mean()))}; "
               f"< 0.5: {pct(float((rr['R_eff'][rows10] < 0.5).mean()))}."]
    c.write("phase7a_intervention_diagnostics", md, {"states_top10_pairs": states, "rnd_match": rnd})
    # reliability results
    md = ["# Phase 7A - reliability diagnostics and go / no-go (dev_v2, exploratory)", "",
          f"**Gate decision: {g['decision']}** (protocol section 8: GO iff (a) and ((b) or (c))).", "",
          f"- (a) coverage: {pct(g['a_coverage']['share'])} of records have a valid structured intervention for the I2I top-1 (threshold 50%) -> "
          f"{'pass' if g['a_coverage']['pass'] else 'fail'}",
          f"- (b) incremental signal: AUROC(coverage-aware) - AUROC({g['b_signal']['best_ordinary']}) = {f3(g['b_signal']['vs_ordinary']['diff'])} "
          f"{cis(g['b_signal']['vs_ordinary']['ci'])}; - AUROC(matched random) = {f3(g['b_signal']['vs_random']['diff'])} {cis(g['b_signal']['vs_random']['ci'])} -> "
          f"{'pass' if g['b_signal']['pass'] else 'fail'}",
          f"- (c) routing: accuracy {pct(g['c_routing']['routing_accuracy'])} {cis(g['c_routing']['ci'])} vs R14 order {pct(g['c_routing']['r14_on_routed'])} -> "
          f"{'pass' if g['c_routing']['pass'] else 'fail'}", ""]
    for m in ("i2i", "i2t"):
        d = diag[m]
        md += [f"## Top-1 correctness prediction - {m.upper()} (top-1 L2 accuracy {pct(d['top1_accuracy'])}, n = {d['n']})", "",
               "| Signal | Available | AUROC [95% CI] | AUPRC | Mean (correct) | Mean (wrong) |", "|---|---:|---:|---:|---:|---:|"]
        for k, s in d["signals"].items():
            if not s.get("available"):
                md.append(f"| {k} | 0 | - | - | - | - |")
                continue
            md.append(f"| {k} | {s['available']} | {f3(s['auroc'])} {cis(s['auroc_ci'])} | {f3(s['auprc'])} (base {f3(s['base_rate_available'])}) | "
                      f"{f3(s['mean_correct'])} | {f3(s['mean_incorrect'])} |")
        b = d["signals"].get("coverage_aware", {}).get("bins")
        if b:
            md += ["", "Reliability bins of the coverage-aware signal: " + "; ".join(f"[{x['bin'][0]}, {x['bin'][1]}]: n = {x['n']}, acc {pct(x['accuracy'])}" for x in b)]
        md.append("")
    contrasts = {m: [EV.auroc_diff(diag[m], a_, b_) for a_, b_ in
                     ([("coverage_aware", x) for x in ("max_sim", "margin", "confidence", "rotation", "source_agreement", "random_removal",
                                                       "naive_missing_as_conflict", "ignore_missing_no_shrink")]
                      + [("family_MFR", "random_removal"), ("intervention_R", "random_removal")] if m == "i2i" else
                      [("coverage_aware", x) for x in ("max_sim", "margin", "confidence", "rotation")])
                     if a_ in diag[m]["_boots"] and b_ in diag[m]["_boots"]] for m in ("i2i", "i2t")}
    md += ["## AUROC contrasts (descriptive; paired duplicate-group bootstrap)", "", "| Modality | Signal A | Signal B | AUROC(A) - AUROC(B) | 95% CI |",
           "|---|---|---|---:|---:|"]
    for m, rows_c in contrasts.items():
        md += [f"| {m.upper()} | {x['a']} | {x['b']} | {f3(x['diff'])} | {cis(x['ci'])} |" for x in rows_c]
    md += ["", "## Pairwise correctness (GT-containing pairs of the R14 top 10)", "",
           "| Modality | Pairs | Records | Direction correct | AUROC(R_eff) [CI] | AUROC(R, available) | R available | Stable (R = 1) but wrong | Unstable (R < 0.5) but correct |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ("i2i", "i2t"):
        x = pw[m]
        md.append(f"| {m.upper()} | {x['pairs']} | {x['records']} | {pct(x['direction_correct'])} | {f3(x['auroc_R_eff'])} {cis(x['auroc_R_eff_ci'])} | "
                  f"{f3(x['auroc_R_available'])} | {pct(x['R_available_share'])} | {pct(x['stable_but_wrong_share'])} ({x['stable_but_wrong_n']}/{x['wrong_with_R']}) | "
                  f"{pct(x['unstable_but_correct_share'])} ({x['unstable_but_correct_n']}/{x['correct_with_R']}) |")
    pm = pw["pair_modality_conflicts"]
    md += ["", f"Pair-level modality conflicts (I2I and I2T prefer different members of a GT-containing pair): {pm['n']}; routed by I2I reliability "
               f"(I2T neutral): {pm['routed']}, routing accuracy {pct(pm['routing_accuracy'])}; I2I right in {pct(pm['i2i_right_share'])} of them.", "",
           "I2T rows use the TXT text-field intervention (not a knowledge-source intervention).", "",
           "## Modality-conflict routing (record level)", ""]
    if routing.get("eligible"):
        md += [f"- eligible conflict records (I2I top-1 != I2T top-1, GT in either): {routing['eligible']} ({routing['eligible_unique']} unique pairs); "
               f"GT is the I2I top-1 in {pct(routing['gt_is_i2i_share'])}",
               f"- routed {routing['routed']} (fallback rate {pct(routing['fallback_rate'])}); routing accuracy {pct(routing['routing_accuracy'])} "
               f"{cis(routing['routing_accuracy_ci'])}; R14 order on the same records {pct(routing['r14_accuracy_on_routed'])}; "
               f"margin-percentile routing {pct(routing['margin_accuracy_on_routed'])}",
               f"- all eligible records: intervention routing with R14 fallback {pct(routing['overall_with_fallback'])}; R14 order {pct(routing['r14_accuracy_all'])}; "
               f"margin routing {pct(routing['margin_accuracy_all'])}",
               f"- matched coverage (I2I structured R available): n = {routing['matched_coverage']['n']}, routing {pct(routing['matched_coverage']['routing_accuracy'])}, "
               f"R14 {pct(routing['matched_coverage']['r14_accuracy'])}, margin {pct(routing['matched_coverage']['margin_accuracy'])}"]
    md += ["", "Intervals: duplicate-group cluster bootstrap (10,000, seed 0). R is a stability score, not a calibrated probability."]
    js = {"gate": g, "top1": {m: {k: v for k, v in d.items() if not k.startswith("_")} for m, d in diag.items()}, "pairwise": pw, "contrasts": contrasts,
          "routing": {k: v for k, v in routing.items() if k != "records"}, "routing_records": routing.get("records")}
    c.write("phase7a_reliability_results", md, js)
    print(f"gate: {g['decision']}")


# ---------------------------------------------------------------------------------------------------- failure analysis
def unchanged_margins(c: Ctx, pairs: list[tuple[int, int, int]]) -> dict:
    """Recompute the structured interventions of the given (query, a, b) rows (GT-free) and count, per row, the valid
    interventions whose margin is exactly the full-KB margin (|Delta_j - Delta_0| < 1e-12): under max aggregation
    removing a non-maximal reference cannot change a class score."""
    from surgir_bench.phase7a_caki import interventions as iv
    from surgir_bench.phase7a_caki import reference_metadata as rm
    a_ = A.load_assets(c.cfg, resolve_path(".."))
    comp, _, _ = P.reference_groups(a_, c.cfg, c.out)
    meta = rm.build(a_.refs, a_.cards, comp, "k")
    gal, txt = P.galleries(a_, meta, comp)
    e = c.cfg["evidence"]
    eng = ev.Engine(gal, txt, a_.types, e["tie_eps"], e["coverage_min_groups"], e["bal_subsets"], e["rnd_replicates"], e["text_fields"])
    by_pair = defaultdict(list)
    for k, (qi, x, y) in enumerate(pairs):
        by_pair[(x, y)].append((k, qi))
    valid = np.zeros(len(pairs))
    same = np.zeros(len(pairs))
    for (x, y), items in by_pair.items():
        A_, B_ = gal.by_type[x], gal.by_type[y]
        d0 = eng.s_i2i(A_) - eng.s_i2i(B_)
        for itv in iv.i2i(gal, a_.types, x, y, e["bal_subsets"], e["rnd_replicates"]):
            if itv.family not in V.STRUCT:
                continue
            st = eng.states("i2i", A_, B_, itv, d0)
            if st[0] in (ev.NOP, ev.MIS):
                continue
            d = eng.s_i2i(itv.a) - eng.s_i2i(itv.b)
            ok = np.isin(st, (ev.SUP, ev.CON, ev.TIE))
            un = ok & (np.abs(d - d0) < 1e-12)
            for k, qi in items:
                valid[k] += ok[qi]
                same[k] += un[qi]
    return {"valid": valid, "unchanged": same}


def cmd_failures(c: Ctx):
    k = int(c.cfg["candidates"]["k"])
    rel = ev.reliability(c.E["counts"], V.STRUCT, 2.0)
    meta = read_jsonl(c.out / "reference_metadata.jsonl")
    by_t = defaultdict(list)
    for m in meta:
        by_t[m["class_id"]].append(m)
    n_m = {t: len({m["manufacturer"] for m in v}) for t, v in by_t.items()}
    n_g = {t: len({m["duplicate_group_id"] for m in v}) for t, v in by_t.items()}
    l1 = c.gt.tax["type_l1"]
    recs = []
    for qi, s in enumerate(c.ids):
        g = c.gt.lab[s]["kb_type"]
        top = c.base["CAKI-B2"][s][:k]
        if g not in top:
            continue
        for t in top:
            if t == g or c.gt.eval_type(t) == c.gt.lab[s]["type"]:
                continue
            a, b = c.tix[g], c.tix[t]
            i = c.row_of[(qi, min(a, b), max(a, b))]
            d = c.E["d0"][i, 0] * (1 if a < b else -1)
            if abs(d) < 1e-4:
                continue
            recs.append({"qi": qi, "row": i, "gt": g, "comp": t, "right": bool(d > 0), "R": float(rel["R"][i]), "R_eff": float(rel["R_eff"][i]),
                         "same_L1": bool(l1.get(c.gt.eval_type(t)) == c.gt.lab[s]["L1"]), "gt_mfr": n_m.get(g, 0), "comp_mfr": n_m.get(t, 0),
                         "gt_groups": n_g.get(g, 0), "comp_groups": n_g.get(t, 0), "N": float(rel["N"][i])})
    um = unchanged_margins(c, [(r["qi"], min(c.tix[r["gt"]], c.tix[r["comp"]]), max(c.tix[r["gt"]], c.tix[r["comp"]])) for r in recs])
    for j, r in enumerate(recs):
        r["valid"], r["unchanged"] = float(um["valid"][j]), float(um["unchanged"][j])
    sbw = [r for r in recs if not r["right"] and r["R"] == 1.0]
    wrong = [r for r in recs if not r["right"]]
    right = [r for r in recs if r["right"]]

    def share(rs, f):
        return round(float(np.mean([f(r) for r in rs])), 6) if rs else None

    def mean(rs, f):
        return round(float(np.mean([f(r) for r in rs])), 4) if rs else None
    unchanged = lambda r: r["unchanged"] / r["valid"] if r["valid"] else np.nan  # noqa: E731
    comp_count = defaultdict(int)
    for r in sbw:
        comp_count[(r["gt"], r["comp"])] += 1
    cov_rows = []
    sig = {s["sample_id"]: s for s in c.sig}
    for nm in (1, 2, 3):
        ix = [i for i, s in enumerate(c.ids) if n_m.get(c.gt.lab[s]["kb_type"], 0) == nm]
        y = [int(c.gt.eval_type(sig[c.ids[i]]["i2i"]["top1"]) == c.gt.lab[c.ids[i]]["type"]) for i in ix]
        rs = [r for r in recs if r["gt_mfr"] == nm]
        cov_rows.append({"gt_manufacturers": nm, "records": len(ix), "i2i_top1_acc": round(float(np.mean(y)), 6) if y else None,
                         "gt_pairs": len(rs), "gt_pairs_mfr_missing": share(rs, lambda r: bool(c.E["counts"][r["row"], ev.FAM["MFR"], ev.MIS] > 0)),
                         "gt_pairs_direction_right": share(rs, lambda r: r["right"])})
    outside = [s for s in c.ids if c.gt.lab[s]["kb_type"] not in c.base["CAKI-B2"][s][:k]]
    md = ["# Phase 7A - failure analysis after NO-GO (stable-but-wrong evidence, insufficient coverage, scale mismatch)", "",
          f"GT-containing I2I pairs of the R14 top {k} with a full-KB direction: {len(recs)} ({len(right)} right, {len(wrong)} wrong).", "",
          "## Stable but wrong (I2I prefers the competitor and every valid structured intervention keeps that preference, R = 1)", "",
          f"- pairs: {len(sbw)} of {len(wrong)} wrong pairs ({pct(len(sbw) / max(len(wrong), 1))}); records: {len({r['qi'] for r in sbw})}; "
          f"unique pairs: {len({c.gt.unit[r['qi']] for r in sbw})}",
          f"- competitor in the same GT family (L1): {pct(share(sbw, lambda r: r['same_L1']))} (all wrong pairs: {pct(share(wrong, lambda r: r['same_L1']))})",
          f"- mean independent groups GT / competitor: {mean(sbw, lambda r: r['gt_groups'])} / {mean(sbw, lambda r: r['comp_groups'])}; "
          f"manufacturers GT / competitor: {mean(sbw, lambda r: r['gt_mfr'])} / {mean(sbw, lambda r: r['comp_mfr'])}",
          f"- valid structured interventions per pair: {mean(sbw, lambda r: r['valid'])}; share whose margin is exactly unchanged: "
          f"{pct(float(np.nanmean([unchanged(r) for r in sbw])) if sbw else None)}",
          "- most frequent (GT, competitor) pairs: " + "; ".join(f"{g.split(':')[1]} vs {t.split(':')[1]} ({n})" for (g, t), n in sorted(comp_count.items(), key=lambda x: -x[1])[:8]),
          "", "## Why stability tracks little more than random removal", "",
          f"- share of valid structured interventions that leave the pair's I2I margin exactly unchanged: right pairs "
          f"{pct(float(np.nanmean([unchanged(r) for r in right])))}, wrong pairs {pct(float(np.nanmean([unchanged(r) for r in wrong])))}.",
          "  The class score is the best reference per view (frozen R12b aggregation), so removing any non-maximal reference is a SUPPORT by construction;",
          "  R mostly records whether the one or two maximal references survive - which a matched random removal of the same size probes just as well.",
          f"- I2I R_eff on the R14 top-{k} pairs is above 0.5 for most pairs (see the intervention diagnostics), so with I2T neutral (one-sided design) the",
          "  reliability weight favours I2I almost everywhere: in I2I / I2T conflicts the intervention routing picks I2I in every record, although I2I is the weaker modality.",
          "", "## Insufficient coverage", "",
          "| GT manufacturers | Records | I2I top-1 L2 | GT pairs | GT pairs with a MISSING manufacturer intervention | GT pairs with the right I2I direction |",
          "|---:|---:|---:|---:|---:|---:|"]
    for r in cov_rows:
        md.append(f"| {r['gt_manufacturers']} | {r['records']} | {pct(r['i2i_top1_acc'])} | {r['gt_pairs']} | {pct(r['gt_pairs_mfr_missing'])} | {pct(r['gt_pairs_direction_right'])} |")
    md += ["", f"Records whose GT KB type is outside the R14 top {k} (no candidate-level evidence can help): {len(outside)}.",
           "Coverage was not the bottleneck: a valid structured intervention exists for 99.4% of the top-10 pairs and for the I2I top-1 of every record."]
    c.write("phase7a_failure_analysis", md, {"stable_but_wrong": [{k2: v for k2, v in r.items() if k2 != "row"} for r in sbw],
                                              "unchanged_share": {"right": float(np.nanmean([unchanged(r) for r in right])),
                                                                  "wrong": float(np.nanmean([unchanged(r) for r in wrong])),
                                                                  "stable_but_wrong": float(np.nanmean([unchanged(r) for r in sbw])) if sbw else None},
                                              "coverage_by_gt_manufacturers": cov_rows, "gt_outside_top_k": len(outside)})


# ---------------------------------------------------------------------------------------------------- fusion
def cmd_fusion(c: Ctx):
    mf = read_json(c.out / "manifest_fusion.json")
    runs = {"CAKI-B0": c.base["CAKI-B0"], "CAKI-B1": c.base["CAKI-B1"]}
    for vid, info in mf["variants"].items():
        if info["status"] == "ok":
            runs[vid] = P.read_rankings(c.out / "variants" / f"{vid}.jsonl")
    res = {k: c.gt.metrics(v) for k, v in runs.items()}
    ref = res["CAKI-00"]["correct"]
    r14r = res["CAKI-00"]["retrieval"]["eval_type"]
    checks = {}
    for vid, m in res.items():
        if vid in ("CAKI-B0", "CAKI-B1"):
            continue
        kk = V.VARIANTS[vid].get("k", 10)
        checks[vid] = all(m["retrieval"]["eval_type"][f"R@{x}"] == r14r[f"R@{x}"] for x in (10, 20) if x >= kk) and \
            all(set(runs[vid][s][:kk]) == set(runs["CAKI-00"][s][:kk]) for s in c.ids)
    prim = {}
    for a_, b_ in V.PRIMARY:
        if a_ in res and b_ in res:
            prim[f"{a_} - {b_}"] = EV.compare_primary(c.gt, res[b_]["correct"], res[a_]["correct"], c.boot)
    ph = holm({k: v["p_mcnemar"] for k, v in prim.items() if v.get("p_mcnemar") is not None})
    for k in prim:
        prim[k]["p_holm"] = ph.get(k)
    md = ["# Phase 7A - fusion results (dev_v2, exploratory; all variants re-order the frozen R14 top-K only)", "",
          f"Gate: {mf['gate']['decision']}" + (f" (owner override: {mf['gate'].get('override_reason')})" if mf["gate"]["decision"] == "OVERRIDE" else ""), "",
          "| ID | Method | L1 Acc | L1 F1 | L2 Acc | L2 F1 | Unique-pair L2 | R@1 | R@5 | R@10 | R@20 | MRR | C→I | I→C | Net | Candidate set kept |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for vid, m in res.items():
        name = BASE[vid][0] if vid in BASE else V.VARIANTS[vid]["name"]
        t = EV.transitions(ref, m["correct"])
        r = m["retrieval"]["eval_type"]
        md.append(f"| {vid} | {name} | {pct(m['L1_acc'])} | {f3(m['L1_macro_f1'])} | {pct(m['L2_acc'])} | {f3(m['L2_macro_f1'])} | {pct(m['L2_acc_unique'])} | "
                  f"{pct(r['R@1'])} | {pct(r['R@5'])} | {pct(r['R@10'])} | {pct(r['R@20'])} | {f3(r['MRR'])} | {t['correct_to_incorrect']} | "
                  f"{t['incorrect_to_correct']} | {t['net_correction']:+d} | {checks.get(vid, '-')} |")
    for vid, info in mf["variants"].items():
        if info["status"] != "ok":
            md.append(f"| {vid} | {V.VARIANTS[vid]['name']} | blocked: {info['reason']} |" + " |" * 13)
    md += ["", "C→I / I→C / Net: record-level transitions of the top-1 L2 against frozen R14 (CAKI-00). KI-05 = CC-3 = CAKI-08.", "",
           "## Primary comparisons (strict unified L2 accuracy; Holm over the three)", "",
           "| Comparison | Difference | 95% CI (duplicate groups) | 95% CI (classes) | Unique gained / lost | McNemar p | Holm p |", "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in prim.items():
        md.append(f"| {k} | {100 * v['diff']:+.1f} | {pci(v['ci_dup'])} | {pci(v['ci_class'])} | {v.get('unique_gained')} / {v.get('unique_lost')} | "
                  f"{f3(v.get('p_mcnemar'))} | {f3(v.get('p_holm'))} |")
    fam = sorted({f for m in res.values() for f in m["per_family_L2_acc"]})
    md += ["", "## L2 accuracy per GT family (L1)", "", "| ID | " + " | ".join(f"{f} (n={res['CAKI-00']['per_family_L2_acc'][f]['n']})" for f in fam) + " |",
           "|---|" + "---:|" * len(fam)]
    for vid in ("CAKI-B0", "CAKI-B1", "CAKI-00", "CAKI-06", "CAKI-07", "CAKI-08"):
        if vid in res:
            md.append(f"| {vid} | " + " | ".join(pct(res[vid]["per_family_L2_acc"].get(f, {}).get("acc")) for f in fam) + " |")
    cyc = {vid: info.get("queries_with_3_cycles") for vid, info in mf["variants"].items() if "queries_with_3_cycles" in info}
    md += ["", f"Pairwise preference 3-cycles among the candidates (queries affected): {cyc}", "",
           f"Re-ranking cost (ms per query, on top of the evidence stage's {c.man['timing']['evidence_ms_per_query']} ms): {mf['rerank_ms_per_query']}"]
    corr = {}
    for vid in ("CAKI-06", "CAKI-08"):
        if vid in res:
            corr[vid] = {"corrected": [s for s, a_, b_ in zip(c.ids, ref, res[vid]["correct"]) if not a_ and b_],
                         "degraded": [s for s, a_, b_ in zip(c.ids, ref, res[vid]["correct"]) if a_ and not b_]}
    c.write("phase7a_fusion_results", md, {"metrics": {k: strip(v) for k, v in res.items()}, "primary": prim, "candidate_set_checks": checks,
                                            "transitions": {k: EV.transitions(ref, v["correct"]) for k, v in res.items()}, "corrections": corr,
                                            "gate": mf["gate"], "cycles": cyc})
    with open(c.rep / "phase7a_fusion_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "L1_acc", "L1_f1", "L2_acc", "L2_f1", "R@5", "R@20", "MRR", "net_correction"])
        for vid, m in res.items():
            r = m["retrieval"]["eval_type"]
            w.writerow([vid, m["L1_acc"], m["L1_macro_f1"], m["L2_acc"], m["L2_macro_f1"], r["R@5"], r["R@20"], r["MRR"],
                        EV.transitions(ref, m["correct"])["net_correction"]])


# ---------------------------------------------------------------------------------------------------- robustness
def cmd_robustness(c: Ctx):
    desc = read_json(c.out / "robustness" / "conditions.json")
    meta = read_jsonl(c.out / "reference_metadata.jsonl")
    ref_type = {m["reference_id"]: m["class_id"] for m in meta}
    methods = ["CAKI-B0_I2I", "CAKI-B1_I2T", "CAKI-00", "CAKI-06", "CAKI-08"]
    rows, o0 = [], {}
    for d in desc:
        removed = set(d["removed_reference_ids"])
        covered_types = {t for r, t in ref_type.items() if r not in removed}
        cov = np.array([c.gt.lab[s]["kb_type"] in covered_types for s in c.ids])
        res = {}
        for m in methods:
            rk = P.read_rankings(c.out / "robustness" / d["key"] / f"{m}.jsonl")
            mt = c.gt.metrics(rk)
            cor = np.array(mt["correct"])
            sub = [s for s, ok in zip(c.ids, cov) if ok]
            l2 = EV.U.metrics([c.gt.lab[s]["type"] for s in sub], [c.gt.predict(rk[s])["pred_type"] for s in sub]) if sub else {}
            res[m] = {"L2_acc": mt["L2_acc"], "L2_acc_covered": round(float(cor[cov].mean()), 6) if cov.any() else None,
                      "L2_f1_covered": l2.get("macro_f1"), "L2_acc_uncovered": round(float(cor[~cov].mean()), 6) if (~cov).any() else None,
                      "R@10": mt["retrieval"]["eval_type"]["R@10"], "correct": mt["correct"]}
        t = EV.transitions(res["CAKI-00"]["correct"], res["CAKI-08"]["correct"])
        t6 = EV.transitions(res["CAKI-00"]["correct"], res["CAKI-06"]["correct"])
        row = {"key": d["key"], "id": d["id"], "seed": d["seed"], "coverage": round(float(cov.mean()), 6), "n_references": d["n_references"],
               "types_without_references": d["types_without_references"], "reliability_available": d["reliability_available_share"],
               **{f"{m}:{k}": v for m in methods for k, v in res[m].items() if k != "correct"},
               "CAKI-08_vs_R14_corrected": t["incorrect_to_correct"], "CAKI-08_vs_R14_degraded": t["correct_to_incorrect"],
               "CAKI-06_vs_R14_net": t6["net_correction"]}
        if d["id"] == "O0":
            o0 = row
        rows.append(row)
    for r in rows:
        for m in methods:
            r[f"{m}:degradation_vs_O0"] = round(r[f"{m}:L2_acc"] - o0[f"{m}:L2_acc"], 6)
    agg = defaultdict(list)
    for r in rows:
        agg[r["id"]].append(r)
    md = ["# Phase 7A - knowledge-base robustness stress test (dev_v2; mean over seeds / manufacturers)", "",
          "| Condition | n | Coverage | R14 R@10 | I2I L2 | I2T L2 | R14 L2 | CAKI-06 L2 | CAKI-08 L2 | R14 covered | CAKI-08 covered | CAKI-08 - R14 | corrected / degraded | Reliability available |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    summ = {}
    for cid, rs in agg.items():
        mean = lambda k: float(np.mean([r[k] for r in rs if r[k] is not None])) if any(r[k] is not None for r in rs) else None  # noqa: E731
        summ[cid] = {k: mean(k) for k in rs[0] if isinstance(rs[0][k], (int, float)) and k not in ("seed",)}
        s = summ[cid]
        md.append(f"| {cid} {rs[0]['key'].split('_')[0] if cid != 'O3' else '(per manufacturer)'} | {len(rs)} | {pct(s['coverage'])} | {pct(s['CAKI-00:R@10'])} | "
                  f"{pct(s['CAKI-B0_I2I:L2_acc'])} | {pct(s['CAKI-B1_I2T:L2_acc'])} | {pct(s['CAKI-00:L2_acc'])} | {pct(s['CAKI-06:L2_acc'])} | "
                  f"{pct(s['CAKI-08:L2_acc'])} | {pct(s['CAKI-00:L2_acc_covered'])} | {pct(s['CAKI-08:L2_acc_covered'])} | "
                  f"{100 * (s['CAKI-08:L2_acc'] - s['CAKI-00:L2_acc']):+.1f} | {s['CAKI-08_vs_R14_corrected']:.1f} / {s['CAKI-08_vs_R14_degraded']:.1f} | "
                  f"{pct(s['reliability_available'])} |")
    md += ["", "## Per condition", "", "| Key | Coverage | R14 L2 | CAKI-08 L2 | R14 covered | CAKI-08 covered | R14 uncovered | Δ vs O0 (R14 / CAKI-08) |",
           "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        md.append(f"| {r['key']} | {pct(r['coverage'])} | {pct(r['CAKI-00:L2_acc'])} | {pct(r['CAKI-08:L2_acc'])} | {pct(r['CAKI-00:L2_acc_covered'])} | "
                  f"{pct(r['CAKI-08:L2_acc_covered'])} | {pct(r['CAKI-00:L2_acc_uncovered'])} | "
                  f"{100 * r['CAKI-00:degradation_vs_O0']:+.1f} / {100 * r['CAKI-08:degradation_vs_O0']:+.1f} |")
    md += ["", "Coverage = records whose GT KB type keeps at least one reference image in the condition (evaluation side). "
               "O4 (exact duplicates) must equal O0 exactly under max aggregation."]
    c.write("phase7a_robustness_results", md, {"rows": rows, "summary": summ})
    with open(c.rep / "phase7a_robustness_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_table(c: Ctx):
    js = read_json(c.rep / "phase7a_fusion_results.json") if (c.rep / "phase7a_fusion_results.json").exists() else None
    base = read_json(c.rep / "phase7a_baseline_reproduction.json")["metrics"]
    md = ["| Method | L1 Acc | L2 Acc | L2 F1 | R@5 | R@20 | MRR | Net Correction |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [("I2I", "CAKI-B0"), ("I2T", "CAKI-B1"), ("Frozen R14", "CAKI-B2")] + [(V.VARIANTS[v]["name"], v) for v in TABLE]
    for name, vid in rows:
        m = (js["metrics"].get(vid) if js else None) or (base.get(vid) if vid in base else None)
        if m is None:
            md.append(f"| {name} | - | - | - | - | - | - | - |")
            continue
        r = m["retrieval"]["eval_type"]
        net = js["transitions"][vid]["net_correction"] if js and vid in js["transitions"] else (0 if vid == "CAKI-B2" else None)
        md.append(f"| {name} | {pct(m['L1_acc'])} | {pct(m['L2_acc'])} | {f3(m['L2_macro_f1'])} | {pct(r['R@5'])} | {pct(r['R@20'])} | {f3(r['MRR'])} | "
                  f"{'-' if net is None else f'{net:+d}'} |")
    (c.rep / "phase7a_results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("written: reports/phase7a_results_table.md")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", choices=["baseline", "coverage", "diagnostics", "failures", "fusion", "robustness", "table"])
    ap.add_argument("--config", default=A.CONFIG)
    ap.add_argument("--out", default=P.OUT)
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    c = Ctx(a)
    for s in a.steps:
        {"baseline": cmd_baseline, "coverage": cmd_coverage, "diagnostics": cmd_diagnostics, "failures": cmd_failures, "fusion": cmd_fusion,
         "robustness": cmd_robustness, "table": cmd_table}[s](c)
    return 0


if __name__ == "__main__":
    sys.exit(main())
