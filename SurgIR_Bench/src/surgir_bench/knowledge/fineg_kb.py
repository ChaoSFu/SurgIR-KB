"""FineG-RAG fine-grained visual-language knowledge database, built from SurgIR-KB only.

Re-implementation of FineG-RAG (Jin et al., IEEE TCSVT 36(6), 2026, Sec. III-B), adapted to SurgIR-KB:

* category ("subcategory" in the paper) = SurgIR-KB canonical instrument type (instrument_type_cards);
* visual image sampling: for every type, k-means++ (K=5, paper default) on the frozen DINOv2 vectors of
  its whole-instrument KB images; per cluster the image closest (Euclidean) to the centre is kept as a
  representative image. Types with <= K usable images keep all of them. Images linked to several types,
  untyped images and pHash near-duplicates (one image kept per near-duplicate group) are excluded first;
* multi-perspective descriptions (hierarchical / appearance / category-specific): the paper uses
  expert-written text; here every sentence is generated deterministically from documented SurgIR-KB
  facts (type cards + discriminative cards) - no LLM, no added knowledge.

Isolation: reads SurgIR-KB data only (official manufacturer material). No benchmark image, label or
result is read or written. The output folder contains manufacturer images/text (copyright: local
research use only) and is git-ignored.
"""
from __future__ import annotations

import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import read_jsonl, sha256_file, sha256_text, utc_now, write_json, write_jsonl

BUILDER_VERSION = "fineg_kb_builder_v1.1"   # v1.1: optional catalogue example names; visual_hash in the manifest
PERSPECTIVES = ("hierarchical", "appearance", "category_specific")

# attribute -> (label, unit) for human-readable descriptions (units as stored in SurgIR-KB)
ATTR = {
    "overall_length": ("overall length", "mm"), "jaw_or_blade_width": ("jaw/blade width", "mm"),
    "jaw_or_blade_depth": ("jaw/blade depth", "mm"), "tip_width": ("tip width", "mm"), "angle_deg": ("angle", "deg"),
    "figure_size": ("figure size", ""), "prong_count": ("number of prongs", ""), "handle_number": ("handle number", ""),
    "teeth_size": ("teeth size", ""), "teeth_pattern": ("teeth pattern", ""), "toothed": ("toothed", ""),
    "curvature": ("curvature", ""), "tip_profile": ("tip profile", ""), "handle_design": ("handle design", ""),
    "locking_mechanism": ("locking mechanism", ""), "jaw_surface": ("jaw surface", ""),
    "tungsten_carbide_inserts": ("tungsten carbide inserts", ""), "pattern_weight": ("pattern", ""),
    "serration_pattern": ("serration pattern", ""), "working_end_type": ("working end", ""), "jaw_design": ("jaw design", ""),
    "tying_platform": ("tying platform", ""), "fenestrated": ("fenestrated", ""), "serration_extent": ("serration extent", ""),
    "jaw_width_qualitative": ("jaw width", ""), "jaw_to_shank_length_ratio": ("jaw-to-shank length ratio", ""),
    "blade_edge": ("blade edge", ""), "prong_tip": ("prong tips", ""), "prong_pattern": ("prong pattern", ""), "gauge": ("gauge", ""),
}
SPECIALTY = {"general_surgery": "general surgery", "ophthalmology": "ophthalmology", "microsurgery": "microsurgery",
             "orthopaedics": "orthopaedics", "cardiovascular": "cardiovascular / thoracic surgery", "gynaecology": "gynaecology",
             "plastic_surgery": "plastic surgery", "neurosurgery": "neurosurgery"}


# ----------------------------------------------------------------------------------------- k-means++
def kmeans_pp(X: np.ndarray, k: int, seed: int = 42, n_init: int = 10, iters: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic k-means with k-means++ initialisation (best of n_init by inertia). Returns (labels, centres)."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        centres = [X[rng.integers(len(X))]]
        for _ in range(1, k):
            d2 = np.min(((X[:, None, :] - np.asarray(centres)[None]) ** 2).sum(-1), axis=1)
            p = d2 / d2.sum() if d2.sum() > 0 else np.full(len(X), 1 / len(X))
            centres.append(X[rng.choice(len(X), p=p)])
        C = np.asarray(centres, dtype=np.float64)
        for _ in range(iters):
            lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
            newC = np.stack([X[lab == j].mean(0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(newC, C):
                break
            C = newC
        lab = np.argmin(((X[:, None, :] - C[None]) ** 2).sum(-1), axis=1)
        inertia = float(((X - C[lab]) ** 2).sum())
        if best is None or inertia < best[0] - 1e-12:
            best = (inertia, lab, C)
    return best[1], best[2]


def dedupe_near_duplicates(rows: list[dict]) -> list[dict]:
    """Keep one image per near-duplicate group (union of near_duplicate_of links), smallest image_id first."""
    ids = {r["image_id"] for r in rows}
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in rows:
        for n in r.get("near_duplicate_of") or []:
            if n in ids:
                a, b = find(r["image_id"]), find(n)
                if a != b:
                    parent[max(a, b)] = min(a, b)
    keep, seen = [], set()
    for r in sorted(rows, key=lambda r: r["image_id"]):
        g = find(r["image_id"])
        if g not in seen:
            seen.add(g)
            keep.append(r)
    return keep


def select_representatives(rows: list[dict], vecs: np.ndarray, k: int, seed: int, modalities: list[str] | None) -> list[dict]:
    """rows aligned with vecs (KB global_rows / global_vectors). Returns representative rows with cluster info."""
    by_type = defaultdict(list)
    for i, r in enumerate(rows):
        if len(r.get("type_ids") or []) != 1:
            continue
        if modalities and r.get("modality") not in modalities:
            continue
        by_type[r["type_ids"][0]].append({**r, "_vec_index": i})
    reps = []
    for t in sorted(by_type):
        cand = dedupe_near_duplicates(by_type[t])
        X = vecs[[c["_vec_index"] for c in cand]].astype(np.float64)
        if len(cand) <= k:
            chosen = [(c, j, 1, 0.0) for j, c in enumerate(cand)]
        else:
            lab, C = kmeans_pp(X, k, seed=seed)
            chosen = []
            for j in range(k):
                members = np.nonzero(lab == j)[0]
                d = np.linalg.norm(X[members] - C[j], axis=1)
                m = members[int(np.argmin(d))]
                chosen.append((cand[m], j, len(members), float(d.min())))
        for rank, (c, j, size, dist) in enumerate(sorted(chosen, key=lambda x: -x[2])):
            reps.append({"type_id": t, "image_id": c["image_id"], "rank_in_type": rank, "cluster": int(j), "cluster_size": int(size),
                         "dist_to_centre": round(dist, 6), "n_type_images": len(cand), "modality": c.get("modality"),
                         "source_type": c.get("source_type"), "product_ids": c.get("product_ids") or [],
                         "kb_local_path": c["local_path"], "_vec_index": c["_vec_index"]})
    return reps


# ----------------------------------------------------------------------------------------- descriptions
def _fmt_value(attr: str, v) -> str:
    if isinstance(v, bool) or str(v) in ("True", "False"):
        return "yes" if str(v) == "True" else "no"
    unit = ATTR.get(attr, ("", ""))[1]
    try:
        x = float(v)
        s = f"{x:g}"
        if unit == "mm":
            return f"{s} mm"
        if unit == "deg":
            return f"{s} deg"
        return s
    except (TypeError, ValueError):
        return str(v).replace("_", " ")


def _label(attr: str) -> str:
    return ATTR.get(attr, (attr.replace("_", " "), ""))[0]


def _length_range(values: dict) -> str | None:
    try:
        mm = sorted(float(v) for v in values)
    except ValueError:
        return None
    lo, hi = mm[0], mm[-1]
    if lo == hi:
        return f"{lo:g} mm ({lo / 25.4:.1f} in)"
    return f"{lo:g}-{hi:g} mm ({lo / 25.4:.1f}-{hi / 25.4:.1f} in)"


def describe_type(card: dict, names: dict[str, str], disc_cards: list[dict], max_contrasts: int = 3,
                  catalogue_examples: bool = True) -> dict:
    """Three perspectives, each built only from KB facts of this type card and its discriminative cards."""
    t = card["instrument_type_id"]
    aliases = [a for a in card.get("aliases") or [] if a.lower() != card["canonical_name"].lower()]
    specs = [SPECIALTY.get(s, s.replace("_", " ")) for s in card.get("specialties") or []]

    # hierarchical: family -> type, then documented differences to similar types of the KB
    h = f"Family: {card.get('family_name')}. Type: {card['canonical_name']}"
    h += f" (also called {', '.join(aliases)})." if aliases else "."
    contrasts = []
    ranked = sorted(disc_cards, key=lambda d: (not any(r.startswith("visual_similarity") for r in d.get("generation_reasons", [])),
                                               -len(d.get("discriminative_attributes") or []), d["discrimination_id"]))
    for d in ranked:
        other = next((c for c in d["candidate_type_ids"] if c != t), None)
        if not other:
            continue
        parts = []
        for a in d.get("discriminative_attributes") or []:
            if a["attribute"] == "overall_length":
                continue                                    # lengths overlap across types: not a type cue
            vals = {cv["candidate"]: cv["values"] for cv in a["candidate_values"]}
            if t in vals and other in vals:
                mine = " / ".join(_fmt_value(a["attribute"], v) for v in vals[t])
                theirs = " / ".join(_fmt_value(a["attribute"], v) for v in vals[other])
                parts.append(f"{_label(a['attribute'])} {mine} (vs {theirs})")
        if parts:
            contrasts.append(f"compared with {names.get(other, other)}: " + "; ".join(parts[:2]))
        if len(contrasts) >= max_contrasts:
            break
    if contrasts:
        h += " Documented differences from similar types: " + " | ".join(contrasts) + "."

    # appearance: attributes common to all documented products + catalogue variant ranges
    common, seen_attr = [], set()
    for a in card.get("common_attributes") or []:
        if a["attribute"] == "overall_length" or a["attribute"] in seen_attr:
            continue
        seen_attr.add(a["attribute"])
        common.append(f"{_label(a['attribute'])}: {_fmt_value(a['attribute'], a['value'])}")
    a_txt = ("Appearance: " + "; ".join(common) + ".") if common else ""
    var = []
    for a in card.get("variable_attributes") or []:
        vals = a.get("values") or {}
        if a["attribute"] == "overall_length":
            r = _length_range(vals)
            if r:
                var.append(f"overall length {r}")
        else:
            top = sorted(vals.items(), key=lambda kv: -kv[1])[:5]
            var.append(f"{_label(a['attribute'])}: " + " or ".join(_fmt_value(a["attribute"], v) for v, _ in top))
    if not any(v.startswith("overall length") for v in var):
        lens = [a["value"] for a in card.get("common_attributes") or [] if a["attribute"] == "overall_length"]
        if lens:
            var.append(f"overall length {_length_range({str(lens[0]): 1})}")
    if var:
        a_txt += (" " if a_txt else "") + "Catalogue variants: " + "; ".join(var) + "."
    if not a_txt:
        a_txt = "Appearance: no structured appearance attributes documented in the knowledge base."

    # category-specific: clinical specialty + manufacturer-specific design features
    c_txt = f"Used in {', '.join(specs)}." if specs else ""
    mfr = defaultdict(list)
    for a in card.get("manufacturer_specific_attributes") or []:
        if a["attribute"] in ("overall_length", "curvature") or a["attribute"] in seen_attr:
            continue                                    # already stated under appearance
        vals = " / ".join(_fmt_value(a["attribute"], v) for v in a.get("values") or [])
        mfr[a["manufacturer"]].append(f"{_label(a['attribute'])} {vals}")
    if mfr:
        c_txt += " Manufacturer-specific designs: " + "; ".join(f"{m}: {', '.join(v[:4])}" for m, v in sorted(mfr.items())) + "."
    # catalogue example names carry SKU-level sizes (e.g. "... - 5-1/2, Curved"); dev30 showed the VLM copying them into L3,
    # so they can be switched off (catalogue_examples=False) for a category-level description as in the paper
    names_obs = sorted({n for n in card.get("observed_names") or [] if len(n) <= 90}, key=len)[:2] if catalogue_examples else []
    if names_obs:
        c_txt += " Example catalogue names: " + "; ".join(f'"{n}"' for n in names_obs) + "."
    return {"hierarchical": h.strip(), "appearance": a_txt.strip(), "category_specific": c_txt.strip() or "No category-specific facts documented."}


# ----------------------------------------------------------------------------------------- build
def build_fineg_kb(kb_root: Path, out: Path, k: int = 5, seed: int = 42, modalities: list[str] | None = None,
                   copy_images: bool = True, catalogue_examples: bool = True) -> dict:
    cards_p = kb_root / "data/knowledge_cards/instrument_type_cards.jsonl"
    disc_p = kb_root / "data/knowledge_cards/discriminative_cards.jsonl"
    vis = kb_root / "data/processed/vision"
    for p in (cards_p, disc_p, vis / "global_rows.jsonl", vis / "global_vectors.npy", vis / "meta.json"):
        if not p.exists():
            raise FileNotFoundError(f"SurgIR-KB file missing: {p} (build the KB and its vision index first)")
    cards = read_jsonl(cards_p)
    names = {c["instrument_type_id"]: c["canonical_name"] for c in cards}
    disc_by_type = defaultdict(list)
    for d in read_jsonl(disc_p):
        if d.get("level") == "type_vs_type":
            for t in d["candidate_type_ids"]:
                disc_by_type[t].append(d)
    rows = read_jsonl(vis / "global_rows.jsonl")
    vecs = np.load(vis / "global_vectors.npy").astype(np.float32)
    if len(rows) != len(vecs):
        raise ValueError("global_rows.jsonl and global_vectors.npy are not aligned")
    vmeta = json.loads((vis / "meta.json").read_text())

    reps = select_representatives(rows, vecs, k, seed, modalities)
    out.mkdir(parents=True, exist_ok=True)
    if copy_images:
        (out / "images").mkdir(exist_ok=True)
    for r in reps:
        src = kb_root / r["kb_local_path"]
        if copy_images:
            dst = out / "images" / f"{r['image_id'].replace(':', '_')}{src.suffix.lower()}"
            if not dst.exists():
                shutil.copy2(src, dst)
            r["file"] = dst.relative_to(out).as_posix()
        else:
            r["file"] = None
        r["sha256"] = sha256_file(src)
    rep_vecs = np.stack([vecs[r.pop("_vec_index")] for r in reps]) if reps else np.zeros((0, vecs.shape[1]), np.float32)
    n_rep = defaultdict(int)
    for r in reps:
        n_rep[r["type_id"]] += 1
    descs = []
    for c in sorted(cards, key=lambda c: c["instrument_type_id"]):
        t = c["instrument_type_id"]
        descs.append({"type_id": t, "canonical_name": c["canonical_name"], "aliases": c.get("aliases") or [],
                      "family": c.get("family"), "family_name": c.get("family_name"), "specialties": c.get("specialties") or [],
                      "perspectives": describe_type(c, names, disc_by_type.get(t, []), catalogue_examples=catalogue_examples),
                      "n_representatives": n_rep.get(t, 0),
                      "kb_review_status": c.get("review_status")})
    write_jsonl(out / "representatives.jsonl", reps)
    np.save(out / "vectors.npy", rep_vecs.astype(np.float32))
    write_jsonl(out / "descriptions.jsonl", descs)
    files = {n: sha256_file(out / n) for n in ("representatives.jsonl", "vectors.npy", "descriptions.jsonl")}
    manifest = {
        "fineg_kb_id": out.name, "builder_version": BUILDER_VERSION, "created_at": utc_now(),
        "method": "FineG-RAG knowledge database (Jin et al., IEEE TCSVT 2026, Sec. III-B), re-implemented on SurgIR-KB",
        "params": {"k_clusters": k, "seed": seed, "kmeans": "k-means++ init, best of 10 by inertia, Euclidean on L2-normalised vectors",
                   "selection": "image nearest to each cluster centre", "modalities": modalities or ["photo", "illustration"],
                   "exclusions": ["images linked to more than one type", "untyped images", "pHash near-duplicates (one kept per group)"],
                   "descriptions": "deterministic templates over SurgIR-KB facts (no LLM)", "perspectives": list(PERSPECTIVES),
                   "catalogue_example_names": catalogue_examples},
        "encoder": {k2: vmeta.get(k2) for k2 in ("model_id", "revision", "image_size", "preprocess_version", "feature")},
        "kb_sources": {"instrument_type_cards": sha256_file(cards_p), "discriminative_cards": sha256_file(disc_p),
                       "global_rows": sha256_file(vis / "global_rows.jsonl"), "global_vectors": sha256_file(vis / "global_vectors.npy")},
        "counts": {"types": len(cards), "types_with_representatives": len(n_rep), "representative_images": len(reps),
                   "per_type_histogram": {str(n): sum(1 for v in n_rep.values() if v == n) for n in sorted(set(n_rep.values()))},
                   "modality": {m: sum(1 for r in reps if r["modality"] == m) for m in sorted({r["modality"] for r in reps})}},
        "files": files, "content_hash": sha256_text("".join(files[n] for n in sorted(files))),
        "visual_hash": sha256_text(files["representatives.jsonl"] + files["vectors.npy"]),   # what retrieval depends on
        "rights": "manufacturer images/text: copyright, local non-commercial research use only - never publish",
    }
    write_json(out / "fineg_kb_manifest.json", manifest)
    return manifest
