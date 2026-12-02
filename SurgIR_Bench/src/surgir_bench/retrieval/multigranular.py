"""Multi-granular type texts and view-aware text retrieval (multimodal retrieval study, phase 1), KB v1 only.

Knowledge: exactly the R13 inventory (retrieval/type_text.py, type_text_v1). That is the canonical name, the verified
aliases and the family from the KB v1 type cards and name dictionary, plus the 19 visually checkable attributes
(attributes all documenting products agree on, then variant-dependent ones with their 3 most frequent values). Nothing
is added, rewritten or selected per sample. Only the representation changes:

  identity              canonical name, verified aliases, family: the R13 name / family texts, verbatim
  global_morphology     curvature, angle_deg, jaw_to_shank_length_ratio: the shape of the whole instrument
  handle_joint_locking  handle_design, locking_mechanism
  working_end           every other R13 visual attribute (jaws, tips, teeth, serrations, prongs, blade)

The three morphology groups use name-free texts, "a photo of a surgical instrument with {attribute}: {value}.", so a
structure text carries no instrument name, alias or family. The mapping was fixed before any run. The KB's own part
schema (configs/text_kb/attributes.yaml) puts curvature on the working end, which would leave global_morphology empty
for every type. curvature, angle and the jaw-to-shank ratio describe the whole instrument as it lies in the top view
(the ADR configuration marks them whole_view), so they form global_morphology (user decision, 2026-12-02).

Scoring (fixed rules, no weight search):
  * within a group: mean of the L2-normalised text embeddings, L2-normalised again (as R13 within a type); the
    diagnostic "best" variant takes instead the best single text per group, with every alternative value of a
    variant-dependent attribute as its own text;
  * across groups: per query and per view, z-score every channel over the types that have it (as R3 in diag.py),
    then the equal-weight mean of the group channels; a type without a group takes the z-score of the original
    type-text channel (T0 = R13) in that slot, so missing knowledge is never counted against a type;
  * across views: the mean of the top-view and side-view scores (as R13).
Post-hoc diagnostic (added after the first dev run showed types without morphology knowledge taking most top-1 places
under T3 / T4): a missing group scores 0, the channel mean, instead of the T0 channel. Not used to pick a method.
"""
from __future__ import annotations

import numpy as np

from . import diag, type_text

MG_VERSION = "mg_text_v1"
GROUPS = ("identity", "global_morphology", "handle_joint_locking", "working_end")
MORPH_GROUPS = GROUPS[1:]
ATTRIBUTE_GROUP = {
    "curvature": "global_morphology", "angle_deg": "global_morphology", "jaw_to_shank_length_ratio": "global_morphology",
    "handle_design": "handle_joint_locking", "locking_mechanism": "handle_joint_locking",
    "working_end_type": "working_end", "jaw_surface": "working_end", "jaw_design": "working_end", "toothed": "working_end",
    "teeth_pattern": "working_end", "serration_pattern": "working_end", "serration_extent": "working_end",
    "tip_profile": "working_end", "prong_count": "working_end", "prong_tip": "working_end", "blade_edge": "working_end",
    "fenestrated": "working_end", "tying_platform": "working_end", "jaw_width_qualitative": "working_end",
}
SUBJECT = "surgical instrument"            # "a photo of a surgical instrument with ..."
# view-aware rule (T4): which groups each query view is matched against
VIEW_GROUPS = {"topCam": ("identity", "global_morphology", "handle_joint_locking"), "sideView": ("working_end",)}


def attribute_values(card: dict) -> list[dict]:
    """The R13 attribute inventory of one card, in R13 order: [{attribute, values, evidence}] (same rule as type_text)."""
    out, seen = [], set()
    for a in card.get("common_attributes") or []:
        if a["attribute"] in type_text.VISUAL_ATTRIBUTES and a["attribute"] not in seen:
            seen.add(a["attribute"])
            out.append({"attribute": a["attribute"], "values": [a["value"]], "evidence": "all documenting products agree"})
    for a in card.get("variable_attributes") or []:
        if a["attribute"] in type_text.VISUAL_ATTRIBUTES and a["attribute"] not in seen:
            seen.add(a["attribute"])
            vals = [k for k, _ in sorted((a.get("values") or {}).items(), key=lambda kv: (-kv[1], kv[0]))][:3]
            if vals:
                out.append({"attribute": a["attribute"], "values": vals, "evidence": "variant-dependent"})
    return out


def attribute_text(subject: str, attribute: str, values: list) -> str:
    return f"a photo of a {subject} with {type_text._label(attribute)}: {' or '.join(type_text._value(v) for v in values)}."


def mg_texts(card: dict, verified_aliases: list[str]) -> list[dict]:
    """-> [{"text", "group", "kind", ...}] for one card: the R13 identity texts and name-free morphology texts.
    Variant-dependent attributes keep their R13 'x or y' text and list each value as an alternative text."""
    out = [{**x, "group": "identity"} for x in type_text.type_texts(card, verified_aliases) if x["kind"] in ("name", "family")]
    for a in attribute_values(card):
        x = {"text": attribute_text(SUBJECT, a["attribute"], a["values"]), "group": ATTRIBUTE_GROUP[a["attribute"]], "kind": "attribute",
             "attribute": a["attribute"], "values": [type_text._value(v) for v in a["values"]], "evidence": a["evidence"]}
        if len(a["values"]) > 1:
            x["alternatives"] = [attribute_text(SUBJECT, a["attribute"], [v]) for v in a["values"]]
        out.append(x)
    return out


def build(cards: list[dict], name_dictionary: list[dict], types: list[str]) -> tuple[dict[str, list[dict]], dict]:
    """-> ({type_id: texts}, coverage) for the gallery types (ids in 'type:x' or 'type.x' form)."""
    norm = lambda t: t.replace("type.", "type:", 1)  # noqa: E731
    by_card = {norm(c["instrument_type_id"]): c for c in cards}
    aliases = {norm(d["instrument_type_id"]): d.get("verified_aliases") or [] for d in name_dictionary}
    texts = {t: mg_texts(by_card[t], aliases.get(t, [])) for t in types if t in by_card}
    has = {g: sorted(t for t, v in texts.items() if any(x["group"] == g for x in v)) for g in GROUPS}
    cov = {"version": MG_VERSION, "types": len(types), "types_with_card": len(texts),
           "types_without_card": sorted(set(types) - set(texts)),
           "types_per_group": {g: len(v) for g, v in has.items()},
           "types_missing_group": {g: sorted(set(texts) - set(v)) for g, v in has.items()},
           "types_without_morphology": sorted(t for t in texts if not any(t in has[g] for g in MORPH_GROUPS)),
           "texts_per_group": {g: sum(x["group"] == g for v in texts.values() for x in v) for g in GROUPS},
           "distinct_text_sets_per_group": {g: len({tuple(sorted(x["text"].lower() for x in texts[t] if x["group"] == g)) for t in v})
                                            for g, v in has.items()},
           "types_with_alternatives": sum(1 for v in texts.values() if any(x.get("alternatives") for x in v))}
    return texts, cov


def channel_texts(texts: dict[str, list[dict]], channel: str, best: bool = False) -> dict[str, list[str]]:
    """Texts of one channel per type. channel: a group name, 'T1' (= identity) or 'T2' (all morphology groups).
    best=True expands variant-dependent attributes into their single-value alternatives."""
    want = {"T1": ("identity",), "T2": MORPH_GROUPS}.get(channel, (channel,))
    out = {}
    for t, xs in texts.items():
        s = []
        for x in xs:
            if x["group"] in want:
                s += x.get("alternatives", [x["text"]]) if best else [x["text"]]
        if s:
            out[t] = s
    return out


def mean_vectors(E: dict[str, np.ndarray], per_type: dict[str, list[str]], types: list[str]) -> np.ndarray:
    """[types, dim] mean of the (already L2-normalised) text embeddings per type, L2-normalised; nan rows where a type
    has no text. E maps the lower-cased text to its embedding."""
    dim = len(next(iter(E.values())))
    V = np.full((len(types), dim), np.nan, dtype=np.float32)
    for j, t in enumerate(types):
        if per_type.get(t):
            m = np.mean([E[s.lower()] for s in per_type[t]], axis=0)
            V[j] = m / max(float(np.linalg.norm(m)), 1e-12)
    return V


def cosine(Q: np.ndarray, V: np.ndarray) -> np.ndarray:
    """[queries, dim] x [types, dim] -> [queries, types]; nan for the types without a vector."""
    ok = ~np.isnan(V[:, 0])
    S = Q @ np.nan_to_num(V).T
    return np.where(ok[None, :], S, np.nan)


def best_text(E: dict[str, np.ndarray], Q: np.ndarray, per_type: dict[str, list[str]], types: list[str]) -> np.ndarray:
    """[queries, types] best single-text cosine per type (nan where a type has no text)."""
    out = np.full((Q.shape[0], len(types)), np.nan)
    for j, t in enumerate(types):
        if per_type.get(t):
            out[:, j] = (Q @ np.stack([E[s.lower()] for s in per_type[t]]).T).max(axis=1)
    return out


def zfuse(channels: list[np.ndarray], fallback: np.ndarray, neutral: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Equal-weight mean of per-query z-scored channels ([queries, types], nan = type has no such knowledge); a nan slot
    takes the z-score of `fallback` (finite everywhere), or 0 (the channel mean) when neutral=True (post-hoc diagnostic).
    -> (fused, number of fallback slots per type)."""
    zf = np.zeros_like(fallback, dtype=np.float64) if neutral else diag.zrows(fallback)
    zs = []
    n_fb = np.zeros(fallback.shape[1], dtype=np.int64)
    for C in channels:
        missing = ~np.isfinite(C).any(axis=0)
        n_fb += missing
        zs.append(np.where(missing[None, :], zf, diag.zrows(C)))
    return np.mean(zs, axis=0), n_fb


def full_order(scores: np.ndarray, types: list[str]) -> tuple[list[str], int]:
    """One query's scores -> all types: the scored ones best first (ties by type id), then the unscored ones (nan / -inf)
    by type id, so a ranking always spans the full type space. -> (ranking, number of scored types)."""
    ranked = diag.order(scores, types)
    rest = sorted(set(types) - set(ranked))
    return ranked + rest, len(ranked)


def rankings(scores: np.ndarray, types: list[str], sample_ids: list[str], digits: int = 6) -> list[dict]:
    pos = {t: j for j, t in enumerate(types)}
    out = []
    for i, sid in enumerate(sample_ids):
        o, n = full_order(scores[i], types)
        out.append({"sample_id": sid, "ranking": o, "n_scored": n,
                    "scores": [round(float(scores[i, pos[t]]), digits) if k < n else None for k, t in enumerate(o)]})
    return out
