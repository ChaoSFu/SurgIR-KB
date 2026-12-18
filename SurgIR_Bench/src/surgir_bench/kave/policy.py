"""KAVE modules 4 and 5: evidence per view, fusion across views, adaptive acquisition and knowledge-grounded verification
with re-ranking. Everything here is deterministic and frozen in configs/phase11b.yaml; nothing reads a label."""
from __future__ import annotations

from .rules import is_definitive


def view_evidence(parsed: dict, attrs: list[dict]) -> dict:
    """Per attribute of one observed input: value, definitive flag, rule violations and the UNKNOWN reason."""
    states = {"jaw_state": (parsed.get("jaw_state") or {}).get("value") or "unknown"}
    out = {}
    for a in attrs:
        o = parsed["attributes"].get(a["short_id"]) or {"value": "unknown", "visibility": None, "unknown_reason": "other", "reason_text": "missing"}
        ok, viol = is_definitive(a, {k: o.get(k) for k in ("value", "visibility", "unknown_reason", "reason_text")}, states)
        reason = o.get("unknown_reason") if o.get("value") == "unknown" else None
        if viol and o.get("value") not in ("unknown", None):
            reason = "invalid_observation"
        if parsed.get("status") == "parse_error":
            reason = "parse_error"
        out[a["short_id"]] = {"value": o.get("value"), "visibility": o.get("visibility"), "definitive": ok, "violations": viol,
                              "reason": reason, "jaw_state": states["jaw_state"], "enum_ok": o.get("enum_ok")}
    return out


def fuse(evidence: list[tuple[str, dict]], attrs: list[dict]) -> dict:
    """evidence: [(view, view_evidence)] in acquisition order. Definitive values of different views must agree."""
    out = {}
    for a in attrs:
        sid = a["short_id"]
        defs = [(v, e[sid]["value"]) for v, e in evidence if e[sid]["definitive"]]
        vals = {x for _, x in defs}
        reasons = [(v, e[sid]["reason"]) for v, e in evidence if not e[sid]["definitive"]]
        out[sid] = {"value": next(iter(vals)) if len(vals) == 1 else None, "definitive": len(vals) == 1, "conflict": len(vals) > 1,
                    "sources": [v for v, _ in defs], "definitive_values": defs, "unresolved_reasons": reasons}
    return out


def verify(fused: dict, attrs: list[dict]) -> dict:
    """SUPPORT / CONTRADICT / UNKNOWN per decision attribute and candidate; a decision only when exactly one candidate is
    supported, nothing contradicts it and no attribute has an unexplained cross-view conflict."""
    per, support, contra = {}, {"A": [], "B": []}, {"A": [], "B": []}
    conflict_attrs = []
    for a in attrs:
        if a["decision_use"] == "none":
            continue
        sid, f = a["short_id"], fused[a["short_id"]]
        st = {"A": "UNKNOWN", "B": "UNKNOWN"}
        note = ""
        if f["conflict"]:
            conflict_attrs.append(sid)
            note = "cross-view conflict"
        elif f["definitive"]:
            v = f["value"]
            cand = a["value_to_candidate"].get(v)
            if v in a["observation_only_values"] or cand is None:
                note = "observation only (no candidate mapping)"
            else:
                st[cand] = "SUPPORT"
                support[cand].append(sid)
                if a["decision_use"] == "two_sided":
                    other = "B" if cand == "A" else "A"
                    st[other] = "CONTRADICT"
                    contra[other].append(sid)
        else:
            note = "not observed"
        per[sid] = {"value": f["value"], **st, "role": a["role"], "rule_strength": (a["rule_strength"] or {}).get(f["value"]), "note": note}
    supported = [c for c in ("A", "B") if support[c]]
    decision, why = None, ""
    if conflict_attrs:
        why = "unexplained cross-view conflict"
    elif len(supported) == 2:
        why = "both candidates supported"
    elif len(supported) == 1 and contra[supported[0]]:
        why = "the supported candidate is also contradicted"
    elif len(supported) == 1:
        decision, why = supported[0], "exactly one candidate supported"
    else:
        why = "no decisive evidence"
    return {"attributes": per, "support": support, "contradict": contra, "conflict_attributes": conflict_attrs,
            "decision": decision, "why": why}


def next_view(fused: dict, attrs: list[dict], used: list[str], available: dict, acq: dict, mode: str) -> tuple[str | None, str]:
    """Module 4: the next input to observe, or None (stop). Each input is observed at most once."""
    if len(used) >= int(acq["max_observation_calls"]):
        return None, "call budget reached"
    dec = [a for a in attrs if a["decision_use"] != "none"]
    if verify(fused, dec)["decision"]:
        return None, "evidence sufficient"
    unresolved = [a["short_id"] for a in dec if not fused[a["short_id"]]["definitive"]]
    if not unresolved:
        return None, "all decision attributes observed; no decisive evidence"
    left = [v for v in acq["modes"][mode] if available.get(v) and v not in used]
    if not left:
        return None, "no further input available"
    latest = []
    for sid in unresolved:
        rs = fused[sid]["unresolved_reasons"]
        latest.append(rs[-1][1] if rs else "cross_view_conflict")
    if "crop" in left and any(r in acq["want_crop"] for r in latest):
        return "crop", f"detail needed ({', '.join(sorted(set(latest)))})"
    if "side" in left and any(r in acq["want_side"] for r in latest):
        return "side", f"other view needed ({', '.join(sorted(set(latest)))})"
    for v in acq["generic_order"]:
        if v in left:
            return v, f"generic order ({', '.join(sorted(set(latest)))})"
    return None, "no further input available"


def final_choice(decision: str | None, baseline_order: list[str]) -> dict:
    """Re-ranking: an evidence decision moves its candidate to the top; otherwise the frozen F-T02 order is kept."""
    if decision:
        return {"choice": decision, "source": "evidence", "ranking": [decision, "B" if decision == "A" else "A"], "abstain_choice": decision}
    return {"choice": baseline_order[0], "source": "fallback", "ranking": list(baseline_order), "abstain_choice": "UNKNOWN"}
