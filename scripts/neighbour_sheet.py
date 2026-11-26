"""Render query image + top-k FAISS neighbours (visual sanity check). usage: neighbour_sheet.py out.png global|part view_id [view_id ...]"""
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, 'src')
from surgir_kb.common.core import PROJECT_ROOT
from surgir_kb.vision.embed import out_dir, vision_config
from surgir_kb.vision.index import load_rows, search
out, name, qids = sys.argv[1], sys.argv[2], sys.argv[3:]
rows = load_rows(name); ids = [r['view_id'] for r in rows]
vecs = np.load(out_dir(vision_config()) / f'{name}_vectors.npy')
cw, ch, k = 250, 170, 6
sheet = Image.new('RGB', (cw * (k + 1), ch * len(qids)), 'white'); d = ImageDraw.Draw(sheet)
for qi, q in enumerate(qids):
    res = search(name, vecs[ids.index(q)], k + 1)[0]
    for j, (i, s) in enumerate(res[:k + 1]):
        r = rows[i]
        im = Image.open(PROJECT_ROOT / r['local_path']).convert('RGB')
        if r.get('bbox_xyxy'): im = im.crop(tuple(int(v) for v in r['bbox_xyxy']))
        im.thumbnail((cw - 10, ch - 36)); x, y = j * cw, qi * ch
        sheet.paste(im, (x + 5, y + 5))
        d.text((x + 5, y + ch - 30), ('QUERY ' if j == 0 else f'{s:.3f} ') + ','.join(t[5:25] for t in r['type_ids'])[:38], fill='red' if j == 0 else 'black')
        d.text((x + 5, y + ch - 16), ','.join(p.split(':')[1] for p in r['product_ids'][:2])[:38], fill='gray')
sheet.save(out); print('ok')
