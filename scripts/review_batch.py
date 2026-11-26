"""Render a review sheet of UNREVIEWED images (frozen id list) for visual role labelling.
usage: review_batch.py <out.png> <product-id filter> <batch_index> [per_sheet=36]"""
import json, sys
from PIL import Image, ImageDraw
sys.path.insert(0, 'src')
from surgir_kb.common.core import read_jsonl, PROJECT_ROOT
out, flt, bi = sys.argv[1], sys.argv[2], int(sys.argv[3])
per = int(sys.argv[4]) if len(sys.argv) > 4 else 36
reviewed = {r['image_id'] for r in read_jsonl(PROJECT_ROOT / 'data/manifests/image_role_reviews.jsonl')}
rows = [r for r in read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')
        if flt in (r.get('product_id') or '') and r['source_type'].startswith('official_web') and r['image_id'] not in reviewed]
rows = rows[bi * per:(bi + 1) * per]
cw, ch, cols = 300, 200, 6
sheet = Image.new('RGB', (cw * cols, ch * ((len(rows) + cols - 1) // cols)), 'white')
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    im = Image.open(PROJECT_ROOT / r['local_path']).convert('RGB'); im.thumbnail((cw - 10, ch - 34))
    x, y = (i % cols) * cw, (i // cols) * ch
    sheet.paste(im, (x + 5, y + 5))
    d.rectangle([x + 2, y + 2, x + cw - 3, y + ch - 3], outline=(220, 220, 220))
    d.text((x + 5, y + ch - 28), f"{i}: {r['product_id'][-10:]} {r['width']}x{r['height']}", fill='black')
    d.text((x + 5, y + ch - 15), f"heur={r['heuristic_role']}", fill='blue')
sheet.save(out)
json.dump([r['image_id'] for r in rows], open(out + '.ids.json', 'w'))
print(len(rows))
