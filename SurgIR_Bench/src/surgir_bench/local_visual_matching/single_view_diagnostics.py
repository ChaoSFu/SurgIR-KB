"""Phase 10B.2 evaluation-side diagnostics (see GT-derived correctness; docs/phase10b2_protocol.md section 9)."""
from __future__ import annotations


def interventions(base_ok: dict[str, bool], new_ok: dict[str, bool], intervened: dict[str, bool], ids: list[str]) -> dict:
    """Selective reranking: what happened where the rule changed the Top-1, and where it did not."""
    iv = [s for s in ids if intervened[s]]
    no = [s for s in ids if not intervened[s]]
    good = sum(new_ok[s] and not base_ok[s] for s in iv)
    harm = sum(base_ok[s] and not new_ok[s] for s in iv)
    w2w = sum(not base_ok[s] and not new_ok[s] for s in iv)
    r2r = sum(base_ok[s] and new_ok[s] for s in iv)                 # cannot happen for a Top-1 change of eval type; kept as a check
    return {"n": len(ids), "interventions": len(iv), "intervention_rate": round(len(iv) / len(ids), 6) if ids else None,
            "correct_intervention": good, "harmful_intervention": harm, "wrong_to_wrong": w2w, "right_to_right": r2r,
            "unchanged_correct": sum(base_ok[s] for s in no), "unchanged_wrong": sum(not base_ok[s] for s in no),
            "intervention_precision": round(good / len(iv), 6) if iv else None}


def oracle_breakdown(b: dict[str, bool], g: dict[str, bool], l_: dict[str, bool], ids: list[str]) -> dict:
    """b / g / l: correct within the candidate set (B Top-1, G and L Top-1 among the same candidates)."""
    out = {"only_B": 0, "only_G": 0, "only_L": 0, "G_and_L_while_B_wrong": 0, "B_while_both_ROI_wrong": 0, "all_wrong": 0, "all_correct": 0}
    for s in ids:
        x, y, z = b[s], g[s], l_[s]
        out["only_B"] += x and not y and not z
        out["only_G"] += y and not x and not z
        out["only_L"] += z and not x and not y
        out["G_and_L_while_B_wrong"] += y and z and not x
        out["B_while_both_ROI_wrong"] += x and not y and not z
        out["all_wrong"] += not (x or y or z)
        out["all_correct"] += x and y and z
    out["n"] = len(ids)
    return out
