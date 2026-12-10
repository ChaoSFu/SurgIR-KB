#!/usr/bin/env python3
"""HOSPI G3 single-instrument screening, the G1 amendment-1 procedure applied to the G3 pool (Phase 9B).

Fixed before any G3 recognition computation; no model prediction, label or folder name is used:
  sheets  : sorted G3 pool sample ids, random.Random(SEED).shuffle -> contact sheets of 6 x 5 frames, 200 x 134 px
            thumbnails (EXIF-corrected, aspect kept), each tile labelled with its frame index in the shuffled order only.
  record  : append the reviewer's multi-instrument frame indices of one sheet (append-only review log).
  freeze  : write the G3 single-instrument amendment (excluded sample ids + procedure + counts) once every sheet is reviewed.

Criterion (G1 amendment 1, unchanged): exclude every frame that shows more than one instrument (whole or partial, any type,
including several of the same type); the ruler, background, hands and the instrument's own cable or parts are not
instruments. Clarification for the orthopaedic trays, fixed before the review: an instrument with its own attached or
inserted component (tip, shaft, sleeve, handle) is one instrument; implants (screws, plates, wires, pins) are not
instruments; a second separate instrument or a separate detached component of another instrument counts.
Outputs (git-ignored): retrieval/hospi_g3/single_instrument/ ; the frozen amendment goes to configs/hospi_external/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1]
POOL = BENCH / "data" / "manifests" / "hospi_g3_pool.jsonl"
IMAGES = BENCH / "Hospitools_Dataset_DSLR"
OUT = BENCH / "retrieval" / "hospi_g3" / "single_instrument"
AMENDMENT = BENCH / "configs" / "hospi_external" / "amendment_g3_single_instrument.json"
SEED = 20261210
COLS, ROWS, TW, TH = 6, 5, 200, 134
CRITERION = ("exclude every G3 frame that shows more than one instrument (whole or partial, any type, including several of the "
             "same type); the ruler, background, hands and the instrument's own cable or parts are not instruments")
CLARIFICATION = ("an instrument with its own attached or inserted component (tip, shaft, sleeve, handle) is one instrument; implants "
                 "(screws, plates, wires, pins) are not instruments; a second separate instrument or a separate detached component "
                 "of another instrument counts")


def _rows() -> list[dict]:
    return [json.loads(l) for l in POOL.read_text().splitlines() if l.strip()]


def order() -> tuple[list[str], str]:
    ids = sorted(r["sample_id"] for r in _rows())
    random.Random(SEED).shuffle(ids)
    return ids, hashlib.sha256("\n".join(ids).encode()).hexdigest()


def sheets() -> dict:
    from PIL import Image, ImageDraw, ImageOps
    rows = {r["sample_id"]: r for r in _rows()}
    ids, osha = order()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sheets").mkdir(exist_ok=True)
    per = COLS * ROWS
    index = []
    for s in range(0, len(ids), per):
        sheet = Image.new("RGB", (COLS * (TW + 4) + 4, ROWS * (TH + 4) + 4), "white")
        d = ImageDraw.Draw(sheet)
        for k, sid in enumerate(ids[s:s + per]):
            fi = s + k
            with Image.open(IMAGES / rows[sid]["image_path"]) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                im.thumbnail((TW, TH))
            x, y = 4 + (k % COLS) * (TW + 4), 4 + (k // COLS) * (TH + 4)
            sheet.paste(im, (x + (TW - im.width) // 2, y + (TH - im.height) // 2))
            d.rectangle([x, y, x + 34, y + 12], fill="yellow")
            d.text((x + 2, y + 1), str(fi), fill="black")
            index.append({"frame": fi, "sheet": s // per, "slot": k, "sample_id": sid})
        sheet.save(OUT / "sheets" / f"sheet_{s // per:03d}.jpg", quality=92)
    (OUT / "frame_index.jsonl").write_text("".join(json.dumps(r) + "\n" for r in index))
    meta = {"seed": SEED, "order_sha256": osha, "frames": len(ids), "sheets": (len(ids) + per - 1) // per, "layout": f"{COLS} x {ROWS}",
            "thumbnail": f"{TW} x {TH} px", "labels_shown": "frame index only", "criterion": CRITERION, "clarification": CLARIFICATION}
    (OUT / "sheets_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def record(sheet: int, frames: list[int]) -> dict:
    per = COLS * ROWS
    lo, hi = sheet * per, sheet * per + per - 1
    bad = [f for f in frames if not lo <= f <= hi]
    if bad:
        raise SystemExit(f"frames {bad} are not on sheet {sheet} ({lo}-{hi})")
    log = OUT / "review_log.jsonl"
    done = {json.loads(l)["sheet"] for l in log.read_text().splitlines()} if log.exists() else set()
    if sheet in done:
        raise SystemExit(f"sheet {sheet} already recorded (append-only log)")
    row = {"sheet": sheet, "multi_instrument_frames": sorted(set(frames))}
    with log.open("a") as f:
        f.write(json.dumps(row) + "\n")
    return row


def freeze(reviewer: str) -> dict:
    meta = json.loads((OUT / "sheets_meta.json").read_text())
    ids, osha = order()
    if osha != meta["order_sha256"]:
        raise SystemExit("frame order changed since the sheets were made")
    log = [json.loads(l) for l in (OUT / "review_log.jsonl").read_text().splitlines()]
    seen = sorted(r["sheet"] for r in log)
    if seen != list(range(meta["sheets"])):
        raise SystemExit(f"sheets not reviewed: {sorted(set(range(meta['sheets'])) - set(seen))}")
    if AMENDMENT.exists():
        raise SystemExit(f"{AMENDMENT} exists: the amendment is frozen")
    multi = sorted({f for r in log for f in r["multi_instrument_frames"]})
    excluded = [{"sample_id": ids[f], "reason": "multiple_instruments"} for f in multi]
    am = {"version": "hospi_amendment_g3_single_instrument_v1",
          "decided": "Phase 9B, before any G3 recognition computation; owner instruction: the G1 single-instrument standard",
          "criterion": CRITERION, "clarification": CLARIFICATION, "reviewer": reviewer,
          "procedure": {"frames": meta["frames"], "order": f"random.Random({SEED}).shuffle of the sorted G3 pool sample ids "
                        "(labels, folders and predictions not shown)", "sheets": f"{meta['sheets']} contact sheets of {meta['layout']} frames, "
                        f"{meta['thumbnail']} thumbnails, frame index only", "order_sha256": osha,
                        "review_log_sha256": hashlib.sha256((OUT / "review_log.jsonl").read_bytes()).hexdigest()},
          "counts": {"excluded": len(excluded), "kept": meta["frames"] - len(excluded)}, "excluded": excluded}
    AMENDMENT.write_text(json.dumps(am, indent=1) + "\n")
    return {k: v for k, v in am.items() if k != "excluded"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sheets", "record", "freeze"])
    ap.add_argument("--sheet", type=int)
    ap.add_argument("--frames", default="", help="comma-separated multi-instrument frame indices of the sheet (empty = none)")
    ap.add_argument("--reviewer", default="assistant (Claude) visual review, not an expert annotation")
    a = ap.parse_args()
    if a.step == "sheets":
        print(json.dumps(sheets(), indent=1))
    elif a.step == "record":
        print(json.dumps(record(a.sheet, [int(x) for x in a.frames.split(",") if x.strip()])))
    else:
        print(json.dumps(freeze(a.reviewer), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
