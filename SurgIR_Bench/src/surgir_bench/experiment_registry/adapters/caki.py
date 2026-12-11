"""Phase 7A CAKI (coverage-aware knowledge intervention), dev_v2 only. The pre-declared gate was NO-GO, so fusion,
ablations and robustness were not run (protocol stop). Outputs are git-ignored files of the main checkout."""
from __future__ import annotations

from .. import metrics as MX
from ..common import SIGLIP2, SIGLIP2_TEXT, cand, ds, kb, train, view
from . import dig, num

R = "main:SurgIR_Bench/reports/"
DOC = "git:research/phase7a-caki:SurgIR_Bench/docs/phase7a_caki_results.md"
EVAL = dict(metric_level="RECORD", metric_type_basis="EVAL_TYPE", evaluation_protocol="unified_type_v1 (eval types, bp1_taxonomy_v1)",
            evaluation_mode="UNIFIED", evaluator_version="eval_phase7a_caki")


def ingest(ctx) -> None:
    src = R + "phase7a_baseline_reproduction.json"
    o = ctx.json(src, "P7A")
    canon = {"CAKI-B0": ("SigLIP2 I2I + rotation (R12b)", ("i2i",)), "CAKI-B1": ("SigLIP2 I2T KB v1 texts (R13)", ("i2t",)),
             "CAKI-B2": ("SurgIR-R (R14)", ("i2i", "i2t"))}
    if o:
        for arm, blk in o.get("metrics", {}).items():
            c, comps = canon[arm]
            mets = MX.merge(MX.flat(blk), MX.ranking(dig(blk, "retrieval", "eval_type")))
            ctx.add("P7A", arm, ds("dev_v2"), view("dual", comps), canon=c, metrics=mets, src=src, key=f"metrics/{arm}",
                    experiment_role="BASELINE", more_sources=[(DOC, None)], notes="frozen baseline reproduction (identical rankings 124/124)", **EVAL)
    src = R + "phase7a_reliability_results.json"
    o = ctx.json(src, "P7A")
    gate = ctx.json(R + "phase7a_gate.json", "P7A") or {}
    if o:
        r = o.get("routing") or {}
        comp = dict(SIGLIP2, **SIGLIP2_TEXT, fusion_method="one-sided routing I2I vs I2T by coverage-aware stability",
                    reranking_method="CAKI routing")
        ctx.add("P7A", "CAKI-routing", ds("dev_v2", subset_name=f"routing-eligible records ({r.get('eligible')})", n_records=num(r.get("eligible")),
                                         n_unique_image_pairs=num(r.get("eligible_unique"))),
                view("dual", ("i2i", "i2t")), comp, kb("v1_r14"), train("free"), cand("kb94_eval"),
                canonical_method_name="CAKI one-sided coverage-aware routing (I2I vs I2T)", method_family="reliability routing",
                method_description="route each eligible record to the I2I or the I2T ranking by a coverage-aware stability estimate",
                metrics={"l2_accuracy": r.get("routing_accuracy"),
                         "extra_metrics": {"r14_accuracy_on_routed": r.get("r14_accuracy_on_routed"),
                                           "margin_accuracy_on_routed": r.get("margin_accuracy_on_routed"),
                                           "gt_is_i2i_share": r.get("gt_is_i2i_share"),
                                           "gate_b_signal": dig(gate, "b_signal"), "gate_decision": gate.get("decision")}},
                l2_ci_low=dig(r, "routing_accuracy_ci", 0), l2_ci_high=dig(r, "routing_accuracy_ci", 1),
                comparison_baseline_id="R14 order on the same routed records", src=src, key="routing",
                experiment_role="NEGATIVE_RESULT", status="COMPLETED", more_sources=[(R + "phase7a_gate.json", "c_routing"), (DOC, None)],
                notes="pre-declared gate NO-GO: routing 41.9% vs R14 81.4% on the routed records; CI is of the routing accuracy itself",
                leaderboard_eligible=False, leaderboard_exclusion_reason="subset of 43 routing-eligible records (not a full-dataset result)",
                **EVAL)
    src = R + "phase7a_oracle_analysis.json"
    o = ctx.json(src, "P7A")
    if o:
        rec = o.get("records") or {}
        for k in ("oracle_I2I_I2T", "oracle_I2I_I2T_R14"):
            if num(rec.get(k)) is None:
                continue
            ctx.add("P7A", f"ORACLE-{k[7:]}", ds("dev_v2"), view("dual", ("i2i", "i2t")), dict(SIGLIP2), kb("v1_r14"), train("free"),
                    cand("kb94_eval"), canonical_method_name=f"CAKI oracle: best of {k[7:].replace('_', ' / ')}", method_family="oracle",
                    metrics={"l2_accuracy": rec[k], "unique_pair_l2_accuracy": dig(o, "unique_pairs", k)}, src=src, key=f"records/{k}",
                    experiment_role="ORACLE", is_oracle=True, leaderboard_eligible=False, leaderboard_exclusion_reason="ORACLE", **EVAL)
    for arm, desc in (("CAKI-fusion", "CAKI fusion of the routed rankings"), ("CAKI-ablations", "CAKI ablations"),
                      ("CAKI-robustness", "CAKI robustness checks")):
        ctx.placeholder("P7A", arm, ds("dev_v2"), view("dual", ("i2i", "i2t")), status="GATE_NOT_PASSED",
                        why="not run: the pre-declared Phase 7A gate was NO-GO (protocol stop); the owner may run fusion descriptively with --override-gate.",
                        canonical_method_name=desc, method_family="reliability routing", experiment_role="ABLATION")
