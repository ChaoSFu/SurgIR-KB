"""Render a labelled contact sheet of images in the manifest (for visual spot checks)."""
import sys, json
from PIL import Image, ImageDraw
sys.path.insert(0, 'src')
from surgir_kb.common.core import read_jsonl, PROJECT_ROOT
rows = read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')
flt = sys.argv[2] if len(sys.argv) > 2 else ''
rows = [r for r in rows if flt in (r.get('product_id') or '') and r['source_type'].startswith('official_web')]
start = int(sys.argv[3]) if len(sys.argv) > 3 else 0
ids_file = sys.argv[4] if len(sys.argv) > 4 else None
if ids_file:
    want = _ids = __import__('json').load(open(ids_file)); byid = {r['image_id']: r for r in read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')}; rows = [byid[i] for i in want if i in byid]
else:
    rows = rows[start:start + 30]
cw, ch = 300, 230
sheet = Image.new('RGB', (cw * 6, ch * ((len(rows) + 5) // 6)), 'white')
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    im = Image.open(PROJECT_ROOT / r['local_path']).convert('RGB'); im.thumbnail((cw - 10, ch - 50))
    x, y = (i % 6) * cw, (i // 6) * ch
    sheet.paste(im, (x + 5, y + 5))
    hint = ','.join(sorted({str(h.get('hint') or h.get('position')) for h in r.get('_hints', [])}))
    d.text((x + 5, y + ch - 44), f"{i+start}:{r['product_id'][:22]} {r['width']}x{r['height']}", fill='black')
    d.text((x + 5, y + ch - 30), f"{r['image_role']} h={hint}", fill='blue')
    d.text((x + 5, y + ch - 16), f"g{r['_features'].get('gray_levels_fg')} s{r['_features'].get('smooth_grad_frac')} t{r['_features'].get('sides_touched')}", fill='gray')
sheet.save(sys.argv[1])
import json as _j
open(sys.argv[1] + '.ids.json', 'w').write(_j.dumps([r['image_id'] for r in rows]))
print(len(rows))
