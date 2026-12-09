"""Reference metadata and independent reference groups of the frozen FineG KB v1 gallery (KB data only).

ReferenceMetadata per representative image:
  reference_id, class_id (KB type), family_id (KB type card), manufacturer (product_ids prefix, checked against the KB
  image folder), source_id (KB image folder: a manufacturer website or catalogue PDF), representation_type (FineG
  modality: photo / illustration), original_image_id (rotations are derived at encoding time and map to the original),
  duplicate_group_id, image_hash, embedding_key, provenance. Anything that cannot be established is "unknown".
Independent reference groups: exact duplicates (same SHA-256) and near duplicates - the minimum over the four right-angle
rotations of the 4096-bit dHash (dataset/audit.py) Hamming distance <= max_hamming (frozen: 100) - joined into connected
components over the whole gallery. A component may span two KB types (the same drawing filed under both).
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..common import sha256_text, stable_hash
from ..retrieval import stage2

FOLDER_MANUFACTURER = {"aesculap": "aesculap", "kls_martin": "klsmartin", "kls_martin_pdf": "klsmartin", "sklar": "sklar"}
REPRESENTATIONS = ("photo", "illustration")


def manufacturer_of(rep: dict) -> tuple[str, bool]:
    """-> (manufacturer, consistent with the KB folder)."""
    pref = {p.split(":", 1)[0] for p in rep.get("product_ids") or [] if ":" in p}
    m = next(iter(pref)) if len(pref) == 1 else "unknown"
    folder = source_of(rep)
    return m, FOLDER_MANUFACTURER.get(folder) == m


def source_of(rep: dict) -> str:
    parts = Path(rep.get("kb_local_path") or "").parts
    return parts[2] if len(parts) > 3 and parts[0] == "data" and parts[1] == "images" else "unknown"


def dhash_bits(images) -> np.ndarray:
    """images: iterable of PIL images -> [n, 4 rotations, 4096] bool."""
    from ..dataset.audit import dhash
    out = []
    for im in images:
        out.append([np.unpackbits(np.frombuffer(bytes.fromhex(dhash(stage2.rotate(im, a))), dtype=np.uint8)).astype(bool)
                    for a in (0, 90, 180, 270)])
    return np.array(out)


def min_rotation_hamming(bits: np.ndarray) -> np.ndarray:
    """[n, 4, B] -> [n, n] minimum Hamming distance between image i (0 degrees) and any rotation of image j (symmetrised)."""
    n = bits.shape[0]
    D = np.full((n, n), np.iinfo(np.int64).max, dtype=np.int64)
    b0 = bits[:, 0].astype(np.float64)
    for a in range(bits.shape[1]):
        ba = bits[:, a].astype(np.float64)                     # |x xor y| = |x| + |y| - 2 x.y for 0/1 vectors
        h = b0.sum(1)[:, None] + ba.sum(1)[None, :] - 2.0 * (b0 @ ba.T)
        D = np.minimum(D, np.rint(h).astype(np.int64))
    return np.minimum(D, D.T)


def components(n: int, edges) -> np.ndarray:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    roots = [find(i) for i in range(n)]
    relabel = {r: k for k, r in enumerate(sorted(set(roots)))}
    return np.array([relabel[r] for r in roots])


def duplicate_groups(refs: list[dict], D: np.ndarray, max_hamming: int) -> tuple[np.ndarray, list[dict]]:
    """-> (component id per reference, the duplicate edges with their distance)."""
    n = len(refs)
    edges = []
    sha = defaultdict(list)
    for i, r in enumerate(refs):
        sha[r["sha256"]].append(i)
    for v in sha.values():
        edges += [(v[0], j, 0, "exact") for j in v[1:]]
    iu = np.triu_indices(n, 1)
    near = D[iu] <= max_hamming
    edges += [(int(i), int(j), int(D[i, j]), "near") for i, j in zip(iu[0][near], iu[1][near])]
    comp = components(n, [(i, j) for i, j, _, _ in edges])
    return comp, [{"a": refs[i]["image_id"], "b": refs[j]["image_id"], "hamming": d, "kind": k,
                   "same_type": refs[i]["type_id"] == refs[j]["type_id"]} for i, j, d, k in edges]


def build(refs: list[dict], cards: dict[str, dict], comp: np.ndarray, embedding_key: str) -> list[dict]:
    out = []
    for i, r in enumerate(refs):
        m, ok = manufacturer_of(r)
        card = cards.get(r["type_id"]) or {}
        out.append({"reference_id": r["image_id"], "class_id": r["type_id"], "family_id": card.get("family") or "unknown",
                    "manufacturer": m, "manufacturer_matches_folder": ok, "source_id": source_of(r),
                    "representation_type": r.get("modality") if r.get("modality") in REPRESENTATIONS else "unknown",
                    "original_image_id": r["image_id"], "duplicate_group_id": f"g{int(comp[i]):04d}", "image_hash": r["sha256"],
                    "embedding_key": f"{embedding_key}[{i}]", "provenance": {"source_type": r.get("source_type") or "unknown",
                                                                           "product_ids": list(r.get("product_ids") or [])}})
    return out


def metadata_hash(meta: list[dict]) -> str:
    return sha256_text("\n".join(stable_hash(m) for m in meta))


def coverage_stats(meta: list[dict], types: list[str], texts: list[dict]) -> dict:
    """Section 5.3 counts and matrices (KB data only)."""
    by_type = defaultdict(list)
    for m in meta:
        by_type[m["class_id"]].append(m)
    groups = {t: {m["duplicate_group_id"] for m in v} for t, v in by_type.items()}
    mfrs = {t: {m["manufacturer"] for m in v if m["manufacturer"] != "unknown"} for t, v in by_type.items()}
    reps = {t: {m["representation_type"] for m in v if m["representation_type"] != "unknown"} for t, v in by_type.items()}
    n_text = Counter(x["type"] for x in texts)
    kinds = defaultdict(set)
    for x in texts:
        kinds[x["type"]].add(x["kind"])
    all_m = sorted({m["manufacturer"] for m in meta})
    return {
        "n_l2_types": len(types), "n_reference_images": len(meta), "n_unique_reference_groups": len({m["duplicate_group_id"] for m in meta}),
        "n_type_group_memberships": sum(len(g) for g in groups.values()),
        "types_ge2_independent_references": sum(len(groups.get(t, ())) >= 2 for t in types),
        "types_ge3_independent_references": sum(len(groups.get(t, ())) >= 3 for t in types),
        "types_ge2_manufacturers": sum(len(mfrs.get(t, ())) >= 2 for t in types),
        "types_ge3_manufacturers": sum(len(mfrs.get(t, ())) >= 3 for t in types),
        "types_photo_and_illustration": sum(len(reps.get(t, ())) == 2 for t in types),
        "types_with_source_provenanced_descriptions": 0,
        "types_with_multiple_textual_representations": sum(n_text[t] >= 2 for t in types),
        "types_with_all_three_text_fields": sum(len(kinds[t]) == 3 for t in types),
        "manufacturers": dict(Counter(m["manufacturer"] for m in meta)),
        "sources": dict(Counter(m["source_id"] for m in meta)),
        "representations": dict(Counter(m["representation_type"] for m in meta)),
        "manufacturer_folder_mismatch": sum(not m["manufacturer_matches_folder"] for m in meta),
        "reference_count_distribution": dict(sorted(Counter(len(by_type.get(t, ())) for t in types).items())),
        "independent_group_count_distribution": dict(sorted(Counter(len(groups.get(t, ())) for t in types).items())),
        "class_x_manufacturer": {t: {m: sum(x["manufacturer"] == m for x in by_type.get(t, ())) for m in all_m} for t in types},
        "class_x_representation": {t: {p: sum(x["representation_type"] == p for x in by_type.get(t, ())) for p in REPRESENTATIONS} for t in types},
        "text_fields_per_type": {t: sorted(kinds[t]) for t in types},
    }
