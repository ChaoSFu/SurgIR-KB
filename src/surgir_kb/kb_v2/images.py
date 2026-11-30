"""Embedded-image acquisition and the educational image manifest.

Only images inside the parsed content container (figures, captioned images, tip tables) or the PDF's own image blocks
are taken: no logos, icons, avatars, adverts or linked pages. Each record keeps the source, URL or PDF page + bbox,
original hash, the caption / credit / licence link, the association basis and the entity candidates. image_type is a
colour-statistics heuristic (photograph vs illustration), marked as such. No image is activated as evidence here:
review_status stays pending and activation needs review.
"""
from __future__ import annotations

from pathlib import Path

from ..common.core import sha256_bytes
from . import registry

MIN_SIDE = 64            # images whose LONGER side is smaller are icons / bullets (thin tip drawings are kept)


def image_type_heuristic(path: Path) -> str:
    try:
        from PIL import Image
        with Image.open(path) as im:
            im = im.convert("RGB")
            im.thumbnail((256, 256))
            px = list(im.getdata())
    except Exception:  # noqa: BLE001
        return "unknown"
    n = len(px)
    distinct = len(set((r // 16, g // 16, b // 16) for r, g, b in px))
    white = sum(1 for r, g, b in px if r > 235 and g > 235 and b > 235) / max(1, n)
    return "illustration" if distinct < 40 or (white > 0.6 and distinct < 120) else "photograph"


def download(reg: dict, sid: str, imgs: list[dict]) -> list[dict]:
    from ..common.fetcher import PolicyBlocked, PolicyDeferred
    f = registry.make_fetcher(reg, sid)
    for im in imgs:
        if im.get("local_path") or not im.get("url"):
            continue
        try:
            r = f.fetch(im["url"], kind="img")
            if not (200 <= r.status < 300):
                im["download_status"] = f"http_{r.status}"
                continue
            im.update(download_status="ok", sha256=r.sha256, local_path=str(Path(r.raw_path).relative_to(registry.PROJECT_ROOT)), bytes=len(r.content))
        except (PolicyBlocked, PolicyDeferred) as e:
            im["download_status"] = f"blocked: {e}"
        except Exception as e:  # noqa: BLE001
            im["download_status"] = f"error: {type(e).__name__}: {e}"
    return imgs


def finalise(reg: dict, sid: str, imgs: list[dict]) -> list[dict]:
    """Size filter, hashes, heuristic type, licence per image; ids are content hashes."""
    from PIL import Image
    src = reg["sources"][sid]
    out = []
    for im in imgs:
        lp = im.get("local_path")
        p = (registry.PROJECT_ROOT / lp) if lp and not Path(lp).is_absolute() else (Path(lp) if lp else None)
        if p is None or not p.exists():
            out.append(dict(im, image_id=None, kept=False, drop_reason=im.get("download_status") or "not_downloaded"))
            continue
        b = p.read_bytes()
        sha = im.get("sha256") or sha256_bytes(b)
        try:
            with Image.open(p) as x:
                w, h = x.size
        except Exception:  # noqa: BLE001
            w = h = 0
        try:
            lp_rel = str(p.resolve().relative_to(registry.PROJECT_ROOT.resolve()))
        except ValueError:
            lp_rel = str(p)
        rec = dict(im, image_id=f"eimg:{sha[:20]}", original_image_hash=sha, pixel_size=[w, h], local_path=lp_rel)
        if max(w, h) < MIN_SIDE:
            out.append(dict(rec, kept=False, drop_reason=f"too_small_{w}x{h}"))
            continue
        lic = im.get("credit_licence")
        rec.update(kept=True, image_type=image_type_heuristic(p), image_type_origin="heuristic_colour_statistics",
                   licence_status=(f"open:{lic['licence']}" if lic else f"source_terms:{registry.licence(src, 'local_research')}"),
                   third_party_credit=im.get("credit"), local_research_permitted=registry.licence(src, "local_research") != "not_allowed",
                   redistribution_permitted=bool(lic and ("CC BY" in lic["licence"] or "public domain" in lic["licence"])),
                   review_status="pending", activated=False)
        out.append(rec)
    return out
