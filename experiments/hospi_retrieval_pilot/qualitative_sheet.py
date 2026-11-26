"""Query photo + top-5 retrieved official views (evaluation analysis only; output stays in results/)."""
import json, sys
from pathlib import Path
from PIL import Image, ImageDraw
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from surgir_kb.common.core import read_jsonl
variant = sys.argv[3] if len(sys.argv) > 3 else 'pad'
res = read_jsonl(Path(__file__).parent / f'results/{variant}/predictions.jsonl')
rows = {r['view_id']: r for r in read_jsonl(ROOT / 'data/processed/vision/global_rows.jsonl')}
start, n = int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 10
sel = res[start:start + n]
cw, ch = 240, 165
sheet = Image.new('RGB', (cw * 6, ch * len(sel)), 'white'); d = ImageDraw.Draw(sheet)
for qi, r in enumerate(sel):
    qp = Path(__file__).parent / f"results/{variant}/{r['query_id']}_crop.png"
    ims = [(qp if qp.exists() else ROOT / r['path'], f"Q {r['label'][:26]}", f"pred: {(r['all_references']['pred_type'] or '')[5:30]}", 'red')]
    for e in r['all_references']['evidence'][:5]:
        ims.append((ROOT / rows[e['view_id']]['local_path'], f"{e['sim']:.3f} {','.join(t[5:24] for t in e['type_ids'])}", (e['products'] or [''])[0][:34], 'black'))
    for j, (p, a, b, col) in enumerate(ims):
        im = Image.open(p).convert('RGB'); im.thumbnail((cw - 10, ch - 36))
        sheet.paste(im, (j * cw + 5, qi * ch + 5))
        d.text((j * cw + 5, qi * ch + ch - 30), a, fill=col); d.text((j * cw + 5, qi * ch + ch - 16), b, fill='gray')
out = Path(__file__).parent / f'results/{variant}/qualitative_{start:02d}.png'; sheet.save(out); print(out)
