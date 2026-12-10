"""Dev-only inputs of Phase 10A (never the ground truth; test splits refused).

Query images are de-duplicated by (view, sha256): dev_v2 has 124 records but 94 unique topCam / sideView image pairs
(duplicate records share their images); every record points at one topCam row and one sideView row.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from ..common import read_json, read_jsonl, sha256_file

VIEWS = ("topCam", "sideView")


def refuse_test(path: Path, sl) -> None:
    name = str(sl.get("name", "")) if isinstance(sl, dict) else ""
    if "test" in name.lower() or "test" in path.name.lower():
        raise SystemExit(f"{path} is a test split: Phase 10A runs on dev_v2 only")


def dev_ids(sample_list: Path) -> tuple[list[str], dict]:
    sl = read_json(sample_list)
    refuse_test(sample_list, sl)
    if not isinstance(sl, dict) or sl.get("name") != "dev_v2":
        raise SystemExit("Phase 10A expects the frozen dev_v2 sample list")
    return list(sl["sample_ids"]), sl


def query_index(questions: Path, ids: list[str]) -> dict:
    """-> {"images": [{"view", "sha256", "path"}], "top_rows": [...], "side_rows": [...]} (rows per record, id order)."""
    want = set(ids)
    qs = {}
    for q in read_jsonl(questions):                    # questions only (image paths), never answers
        if q["sample_id"] in want:
            qs[q["sample_id"]] = q
    missing = sorted(want - set(qs))
    if missing:
        raise SystemExit(f"{len(missing)} dev samples missing from questions.jsonl")
    images, row = [], {}
    rows = {v: [] for v in VIEWS}
    for s in ids:
        for v in VIEWS:
            meta = next(i for i in qs[s]["images"] if i["view"] == v)
            key = (v, meta["sha256"])
            if key not in row:
                row[key] = len(images)
                images.append({"view": v, "sha256": meta["sha256"], "path": meta["path"]})
            rows[v].append(row[key])
    return {"images": images, "top_rows": rows["topCam"], "side_rows": rows["sideView"]}


def load_query_image(root: Path, meta: dict, check_sha: bool = True) -> Image.Image:
    p = root / meta["path"]
    if check_sha and sha256_file(p) != meta["sha256"]:
        raise SystemExit(f"image does not match the benchmark: {meta['path']}")
    with Image.open(p) as im:
        im.load()
        return im.convert("RGB")


def load_reference(fkb, r: dict) -> Image.Image:
    with Image.open(fkb.root / r["file"]) as im:
        im.load()
        return im.copy()
