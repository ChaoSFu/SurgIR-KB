"""KB inventory for Next Generation phase 2 (KB-only cross-product matching). Read-only on SurgIR-KB; no benchmark data.

Eligible images (fixed rules):
* part image: a SurgIR-KB part view (official working-end close-up: jaws / blades / blade / tips / working end) with
  exactly one KB type, and that type is one of the 94 candidate types;
* global image: a SurgIR-KB whole-instrument view with exactly one KB type among the 94.
A product is eligible when it has at least one eligible part image and one eligible global image of the same type.
Products that share any eligible image (one catalogue drawing or photo serving several SKUs) are merged into one
product group: a group is the unit of the KB-only evaluation, so a shared image never counts as another product.

Two images are related (never query and reference of each other) when any of these holds:
* same bytes (SHA-256) or a SurgIR-KB pHash near-duplicate link (Hamming <= 4, the KB's own calibrated rule);
* same source: the same PDF catalogue page, or the same official web page (the page part of the source reference id);
* DINOv2 near-identity: cosine >= DUP_COS between the stored SurgIR-KB DINOv2 vectors of two images of the same set.
"""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

from ..common import read_json, read_jsonl, sha256_file

INVENTORY_VERSION = "ng2_kb_inventory_v1"
DUP_COS = 0.97
PART_NAMES = {"jaws", "blades", "blade", "tips", "working_end"}


def brand(product_id: str) -> str:
    return product_id.split(":", 1)[0]


def source_key(img: dict) -> str | None:
    url = img.get("source_url") or ""
    if "#page=" in url:
        return "pdf:" + url.split("/")[-1]
    ref = img.get("source_ref_id") or ""
    parts = ref.split(":")
    return f"web:{parts[1]}:{parts[2]}" if len(parts) >= 3 else None


class Inventory:
    def __init__(self, kb_root: Path, types: dict[str, dict]):
        """types: {type_id: candidate-KB type record (family, family_name, canonical_name)} - the 94-type space."""
        self.kb_root = Path(kb_root)
        vis = self.kb_root / "data/processed/vision"
        self.images = {r["image_id"]: r for r in read_jsonl(self.kb_root / "data/manifests/images.jsonl")}
        self.cards = {r["part_id"]: r for r in read_jsonl(self.kb_root / "data/knowledge_cards/part_visual_cards.jsonl")}
        self.types = types
        g_rows, p_rows = read_jsonl(vis / "global_rows.jsonl"), read_jsonl(vis / "part_rows.jsonl")
        self.vis_meta = read_json(vis / "meta.json")
        g_vec, p_vec = np.load(vis / "global_vectors.npy").astype(np.float32), np.load(vis / "part_vectors.npy").astype(np.float32)
        self.sources = {k: sha256_file(vis / k) for k in ("global_rows.jsonl", "part_rows.jsonl", "global_vectors.npy", "part_vectors.npy")}
        self.sources["images.jsonl"] = sha256_file(self.kb_root / "data/manifests/images.jsonl")
        self.sources["part_visual_cards.jsonl"] = sha256_file(self.kb_root / "data/knowledge_cards/part_visual_cards.jsonl")

        def ok(r):
            return len(r.get("type_ids") or []) == 1 and r["type_ids"][0] in types

        self.global_rows = {r["image_id"]: r for r in g_rows if ok(r)}
        self.part_rows = {r["image_id"]: r for r in p_rows if ok(r) and set(r.get("part_names") or []) <= PART_NAMES}
        self.dino = {}
        for rows, V in ((g_rows, g_vec), (p_rows, p_vec)):
            for i, r in enumerate(rows):
                if r["image_id"] in self.global_rows or r["image_id"] in self.part_rows:
                    self.dino[r["image_id"]] = V[i] / max(float(np.linalg.norm(V[i])), 1e-12)

        g_by, p_by = defaultdict(set), defaultdict(set)
        for r in self.global_rows.values():
            for x in r["product_ids"]:
                g_by[x].add(r["image_id"])
        for r in self.part_rows.values():
            for x in r["product_ids"]:
                p_by[x].add(r["image_id"])
        prods = {}
        for x in sorted(set(g_by) & set(p_by)):
            tg = {self.global_rows[i]["type_ids"][0] for i in g_by[x]}
            tp = {self.part_rows[i]["type_ids"][0] for i in p_by[x]}
            if len(tg | tp) == 1:
                prods[x] = {"type_id": next(iter(tg)), "global": sorted(g_by[x]), "part": sorted(p_by[x])}
        self.products = prods
        # product groups: products sharing any eligible image
        parent = {x: x for x in prods}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        owner = defaultdict(list)
        for x, p in prods.items():
            for i in p["global"] + p["part"]:
                owner[i].append(x)
        for xs in owner.values():
            for y in xs[1:]:
                parent[find(y)] = find(xs[0])
        groups = defaultdict(list)
        for x in prods:
            groups[find(x)].append(x)
        self.groups = {}
        for members in groups.values():
            members = sorted(members)
            gid = members[0]
            self.groups[gid] = {"group_id": gid, "products": members, "type_id": prods[members[0]]["type_id"],
                                "brands": sorted({brand(x) for x in members}),
                                "global": sorted({i for x in members for i in prods[x]["global"]}),
                                "part": sorted({i for x in members for i in prods[x]["part"]})}

    # ------------------------------------------------------------------ image facts
    def modality(self, image_id: str) -> str:
        r = self.global_rows.get(image_id) or self.part_rows.get(image_id)
        return r["modality"]

    def path(self, image_id: str) -> Path:
        r = self.global_rows.get(image_id) or self.part_rows.get(image_id)
        return self.kb_root / r["local_path"]

    def family(self, type_id: str) -> str:
        return self.types[type_id]["family"]

    def related(self, a: str, b: str) -> list[str]:
        """Why two images must not be query and reference of each other (empty list: unrelated)."""
        ia, ib = self.images[a], self.images[b]
        why = []
        if a == b or ia["sha256"] == ib["sha256"]:
            why.append("same_bytes")
        if b in (ia.get("near_duplicate_of") or []) or a in (ib.get("near_duplicate_of") or []):
            why.append("phash_near_duplicate")
        ka, kb = source_key(ia), source_key(ib)
        if ka is not None and ka == kb:
            why.append("same_source")
        same_set = (a in self.global_rows) == (b in self.global_rows)
        if same_set and a in self.dino and b in self.dino and float(self.dino[a] @ self.dino[b]) >= DUP_COS:
            why.append("dinov2_near_identical")
        return why
