"""Draw PDF image<->SKU associations on rendered pages (visual verification aid)."""
import sys, json, random
import pymupdf
sys.path.insert(0, 'src')
from surgir_kb.common.core import read_jsonl, PROJECT_ROOT
pdf = sys.argv[1]; out = sys.argv[2]; pages = [int(x) for x in sys.argv[3].split(',')]
rows = [r for r in read_jsonl(PROJECT_ROOT / 'data/manifests/pdf_associations.jsonl')]
doc = pymupdf.open(pdf)
for p in pages:
    pg = doc[p - 1]
    for r in [r for r in rows if r['page'] == p]:
        col = {'auto_geometric': (0, .6, 0), 'needs_review_ambiguous': (1, .5, 0)}.get(r['status'], (.6, .6, .6))
        rect = pymupdf.Rect(r['bbox']); pg.draw_rect(rect, color=col, width=1.2)
        lab = (r['kind'][:4] + ':' + ','.join(s[-8:] for s in r['skus'][:3])) if r['skus'] else r['status'][:10]
        pg.insert_text((rect.x0, rect.y0 - 2), lab, fontsize=5.5, color=(0.8, 0, 0))
    pg.get_pixmap(dpi=75).save(f"{out}/overlay_p{p}.png")
print('ok')
