#!/usr/bin/env python3
"""HOSPI phase 0: local page for the image-level review of the G1 / G2 frames (mixed multi-instrument frames).

  python scripts/hospi_image_review_page.py      # -> reports/hospi_image_review.html (embeds images: local only)

Click a thumbnail to mark the frame "other instrument type visible" (red). Frames with several instruments of the folder's
own type stay in. "Export" downloads image_exclusions.json; save it as configs/hospi_external/image_exclusions.json and
re-run scripts/build_hospi_taxonomy.py. The frames marked in the visual sample check start marked.
"""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from surgir_bench.common import load_yaml, read_json, read_jsonl, resolve_path  # noqa: E402

PROTOCOL = "configs/hospi_external/protocol.yaml"


def thumb(path: Path, size: int) -> str:
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.thumbnail((size, size))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=65)
    return base64.b64encode(buf.getvalue()).decode()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--protocol", default=PROTOCOL)
    ap.add_argument("--dataset-root", default=os.environ.get("SURGIR_HOSPI_ROOT"))
    ap.add_argument("--groups", nargs="+", default=["G1", "G2"])
    ap.add_argument("--size", type=int, default=180)
    a = ap.parse_args()
    proto = load_yaml(resolve_path(a.protocol))
    root = resolve_path(a.dataset_root or proto["dataset"]["root"])
    man = resolve_path(proto["outputs"]["manifests"])
    rows = [r for r in read_jsonl(man / "hospi_inventory.jsonl") if r["experiment_group"] in a.groups]
    pre = set()
    vs = man / "hospi_visual_sample_review.json"
    if vs.exists():
        pre = {x["sample_id"] for x in read_json(vs)["items"] if x["frame"] == "other_type_visible"}
    ex_path = resolve_path(proto["taxonomy"]["image_exclusions"])
    if ex_path.exists():
        pre |= {x["sample_id"] for x in read_json(ex_path)["excluded"]}
    by = defaultdict(list)
    for r in rows:
        by[r["raw_label_path"]].append(r)
    parts = []
    for f in sorted(by):
        rs = sorted(by[f], key=lambda r: (r["file_seq"] is None, r["file_seq"] or 0, r["sample_id"]))
        cells = "".join(f"<img data-id='{r['sample_id']}' class='{'x' if r['sample_id'] in pre else ''}' src='data:image/jpeg;base64,{thumb(root / r['image_path'], a.size)}'>"
                        for r in rs)
        parts.append(f"<h3>{html.escape(f)} ({len(rs)}; {html.escape(str(rs[0]['canonical_l2']))})</h3><div>{cells}</div>")
    page = f"""<!doctype html><html><head><meta charset='utf-8'><title>HOSPI image review</title><style>
body{{font-family:sans-serif;font-size:13px;margin:12px}} img{{margin:2px;border:3px solid transparent;cursor:pointer;max-height:{a.size}px}}
img.x{{border-color:#d00;opacity:.55}} #bar{{position:sticky;top:0;background:#fff;padding:6px;border-bottom:1px solid #ccc}}</style></head><body>
<div id='bar'><b>HOSPI G1/G2 image review</b> - click a frame that shows an instrument of another type (red = excluded). Several instruments of the
folder's own type stay in. <button onclick='exp()'>Export image_exclusions.json</button> <span id='n'></span></div>
{''.join(parts)}
<script>
function upd(){{document.getElementById('n').textContent=document.querySelectorAll('img.x').length+' marked';}}
document.querySelectorAll('img').forEach(i=>i.onclick=()=>{{i.classList.toggle('x');upd();}});upd();
function exp(){{const ids=[...document.querySelectorAll('img.x')].map(i=>({{sample_id:i.dataset.id,reason:'other_type_visible'}}));
const blob=new Blob([JSON.stringify({{version:'hospi_image_exclusions_v1',reviewer:prompt('Reviewer name or initials')||null,
created_at:new Date().toISOString(),scope:{json.dumps(a.groups)},excluded:ids}},null,1)],{{type:'application/json'}});
const l=document.createElement('a');l.href=URL.createObjectURL(blob);l.download='image_exclusions.json';l.click();}}
</script></body></html>"""
    out = resolve_path(proto["outputs"]["reports"]) / "hospi_image_review.html"
    out.write_text(page, encoding="utf-8")
    print(f"{len(rows)} frames in {len(by)} folders, {len(pre)} pre-marked -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
