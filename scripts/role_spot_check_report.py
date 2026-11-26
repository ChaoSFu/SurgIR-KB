"""Accuracy of the image-role heuristic against the recorded visual reviews -> reports/image_role_spot_check.md"""
import sys
from collections import Counter, defaultdict
sys.path.insert(0, 'src')
from surgir_kb.common.core import PROJECT_ROOT, read_jsonl

man = {r['image_id']: r for r in read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')}
rev = read_jsonl(PROJECT_ROOT / 'data/manifests/image_role_reviews.jsonl')
by_src = defaultdict(list)
full_aes = []
for r in rev:
    m = man.get(r['image_id'])
    if not m:
        continue
    if r['sample'].startswith('roles_'):
        by_src[r['sample'].split('#')[0].replace('roles_', '')].append((r['reviewed_role'], m['heuristic_role']))
    if 'aesculap' in (m.get('product_id') or ''):
        full_aes.append((r['reviewed_role'], m['heuristic_role']))
lines = ['# Image-role heuristic: visual spot check', '',
         'Sample: 30 web images per manufacturer (first 30 by content-hash order = pseudo-random), labelled by visual',
         'inspection (`assistant_spot_checked`; not an expert annotation). Reviewed labels override the heuristic in',
         '`data/manifests/images.jsonl`; all other images keep `auto_heuristic_unreviewed`. Sheets: `reports/review_samples/`.', '',
         '| source | n | exact role acc. | global-vs-part acc. | photo-vs-illustration acc. (on images that are either) |', '|---|---|---|---|---|']
allp = []
for src, pairs in sorted(by_src.items()):
    allp += pairs
    def gp(x): return x.split('_')[0] if '_' in x else x
    def kind(x): return x.split('_')[1] if x.split('_')[0] in ('global', 'part') else None
    ex = sum(a == b for a, b in pairs) / len(pairs)
    g = sum(gp(a) == gp(b) for a, b in pairs) / len(pairs)
    k_pairs = [(a, b) for a, b in pairs if kind(a) and kind(b)]
    k = sum(kind(a) == kind(b) for a, b in k_pairs) / max(len(k_pairs), 1)
    lines.append(f'| {src} | {len(pairs)} | {ex:.2f} | {g:.2f} | {k:.2f} |')
ex = sum(a == b for a, b in allp) / len(allp)
lines += [f'| **all** | {len(allp)} | **{ex:.2f}** | | |', '',
          f'**Full Aesculap pass:** every downloaded Aesculap image with a review ({len(full_aes)} images) - heuristic exact-role accuracy '
          f'{sum(a == b for a, b in full_aes) / max(len(full_aes), 1):.2f}. Reviewed roles: '
          + ', '.join(f'{k} {v}' for k, v in Counter(a for a, b in full_aes).most_common()) + '.', '',
          '## Confusion on the random sample (reviewed -> heuristic)', '', '| reviewed | heuristic | n |', '|---|---|---|']
for (a, b), n in sorted(Counter(allp).items(), key=lambda kv: -kv[1]):
    lines.append(f'| {a} | {b} | {n} |')
lines += ['', '## Findings', '',
          '* KLS Martin: the file-suffix convention (`_h_` overall rendering, `_n_` working-end drawing) is reliable; errors come from',
          '  images without suffix (system-assembly scenes, side profiles, 3D renderings).',
          '* Aesculap: tightly cropped whole-instrument photos vs. working-end drawings and close-ups are hard to separate with pixel',
          '  statistics (thin outline drawings, high-contrast serration renders). Therefore ALL Aesculap images were reviewed visually',
          '  (sheets `reports/review_samples/aes_review_*.png`, frozen id lists next to them); reviewed roles override the heuristic.',
          '* Sklar: catalogue drawings vs. photos are mostly separable; studio-grey backgrounds and discontinued banners handled in v3.',
          '* Recommended next step: `surgir-kb llm --task parts` / a VLM role pass (dry-run implemented), then review.']
(PROJECT_ROOT / 'reports/image_role_spot_check.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines[6:12]))
