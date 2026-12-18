#!/usr/bin/env python3
"""Phase 11A.2 evaluation: availability of discriminative visual evidence per input condition (human observations; Mac).

  python scripts/eval_phase11a2_visibility.py --review phase11a2_multiview_review_P03.json phase11a2_multiview_review_P05.json

E01 = TopCam original (the 11A.1 AI-assisted human review, reused), E02 = TopCam crop, E03 = SideView, E04 = TopCam + SideView.
Writes ../reports/phase11a2_visibility.{json,md} (aggregates) and reports/phase11a2_visibility_local.json (per item).
No answer key is read. A crop cannot add information that the original image does not contain.
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BENCH / "src"))
sys.path.insert(0, str(BENCH / "scripts"))

from surgir_bench.common import read_json, resolve_path, utc_now, write_json  # noqa: E402
from surgir_bench.kave import evaluate as E  # noqa: E402
from surgir_bench.kave import knowledge as K  # noqa: E402
from surgir_bench.kave.rules import check_observation  # noqa: E402
import eval_phase11b as EV  # noqa: E402
import phase11a2_prepare as PP  # noqa: E402

CONDS = ("E01", "E02", "E03", "E04")
PAIRS_OF_CONDS = [("E01", "E02"), ("E01", "E03"), ("E02", "E03"), ("E01", "E04"), ("E03", "E04")]


def state(attrs: dict, aid: str, rec: dict | None) -> dict:
    if not rec or aid not in (rec.get("obs") or {}):
        return {"present": False}
    o, st = rec["obs"][aid], rec.get("states") or {}
    viol = check_observation(attrs[aid], o, st)
    dfn = not viol and o.get("value") not in (None, "unknown")
    return {"present": True, "definitive": dfn, "value": o.get("value") if dfn else "unknown", "reason": o.get("unknown_reason"),
            "violations": viol, "jaw_state": st.get("jaw_state")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", nargs="+", required=True)
    ap.add_argument("--out-public", default="../reports/phase11a2_visibility.json")
    ap.add_argument("--out-local", default="reports/phase11a2_visibility_local.json")
    a = ap.parse_args()
    c = PP.cfg()
    cards, ver = PP.load_v12(c)
    attrs = K.attr_index(list(cards.values()))
    man = read_json(resolve_path(c["outputs"]["manifest"]))
    folder = {r["id"]: r["independent_folder"] for r in read_json(resolve_path(c["outputs"]["input_audit_local"]))["items"]}
    human = EV.human_records(c, a.review)
    per, stats = {}, defaultdict(lambda: defaultdict(list))
    reasons = defaultdict(Counter)
    jaw = defaultdict(Counter)
    for it in man["items"]:
        iid, pr = it["id"], it["pair"]
        view = K.pilot_view(cards[pr], it["candidates"]["A"]["eval_type"])
        per[iid] = {}
        for cn in CONDS:
            rec = human.get(cn, {}).get(iid)
            if rec:
                jaw[cn][(rec.get("states") or {}).get("jaw_state")] += 1
        for at in view["attributes"]:
            aid = at["attribute_id"]
            s = {cn: state(attrs, aid, human.get(cn, {}).get(iid)) for cn in CONDS}
            per[iid][aid] = s
            for cn in CONDS:
                if s[cn]["present"]:
                    for grp in ("all", pr, aid, f"folder:{folder[iid]}"):
                        stats[grp][f"{cn}.observable"].append(s[cn]["definitive"])
                    if not s[cn]["definitive"]:
                        reasons[cn][E.REASON_GROUP.get(s[cn]["reason"], s[cn]["reason"] or "invalid")] += 1
            for x, y in PAIRS_OF_CONDS:
                if s[x]["present"] and s[y]["present"]:
                    for grp in ("all", pr, aid):
                        stats[grp][f"{x}->{y}.unknown_to_definitive"].append(s[y]["definitive"]) if not s[x]["definitive"] else None
                        stats[grp][f"{x}|{y}.complementary"].append(s[x]["definitive"] != s[y]["definitive"])
                        stats[grp][f"{x}|{y}.union_observable"].append(s[x]["definitive"] or s[y]["definitive"])
                        if s[x]["definitive"] and s[y]["definitive"]:
                            stats[grp][f"{x}|{y}.conflict"].append(s[x]["value"] != s[y]["value"])
    agg = {g: {k: E._rate(v) for k, v in sorted(d.items())} for g, d in stats.items()}
    import hashlib
    exports = {Path(p).name: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in a.review}
    pub = {"schema": "phase11a2-visibility/v1", "created_at": utc_now(), "knowledge_version_hash": ver["knowledge_version_hash"],
           "review_exports_sha256": exports, "note_order": "computed before any Phase 11B inference: freezes the human-visible subsets",
           "conditions": {"E01": "TopCam original (11A.1 AI-assisted human review)", "E02": "TopCam working-end crop", "E03": "SideView original",
                          "E04": "TopCam + SideView"},
           "conditions_available": {cn: len(human.get(cn, {})) for cn in CONDS}, "metrics": agg,
           "unknown_reason_groups": {cn: dict(v) for cn, v in reasons.items()}, "jaw_state": {cn: {str(k): n for k, n in v.items()} for cn, v in jaw.items()},
           "reason_groups": E.REASON_GROUP,
           "note": "human observations only; model-side input-resolution limits are measured in Phase 11B (AO1-AO4 vs these records)"}
    write_json(resolve_path(a.out_public), pub)
    write_json(resolve_path(a.out_local), {"created_at": utc_now(), "per_item": per})
    md = ["# Phase 11A.2 visual-evidence availability (human observations)", "",
          "| group | " + " | ".join(f"{cn} observable" for cn in CONDS) + " |", "|---|" + "---|" * len(CONDS)]
    for g in sorted(agg, key=lambda x: (x.startswith("folder"), x)):
        md.append(f"| {g} | " + " | ".join(f"{agg[g].get(f'{cn}.observable', {}).get('k', '-')}/{agg[g].get(f'{cn}.observable', {}).get('n', '-')}" for cn in CONDS) + " |")
    md += ["", "| (all) | value |", "|---|---|"]
    for k, v in agg["all"].items():
        if "observable" not in k or "union" in k:
            md.append(f"| {k} | {v['k']}/{v['n']} |")
    md += ["", "UNKNOWN reasons: " + "; ".join(f"{cn}: {dict(v)}" for cn, v in reasons.items())]
    resolve_path(a.out_public).with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
