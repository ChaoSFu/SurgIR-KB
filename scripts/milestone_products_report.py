"""Write reports/milestone1_products.md: the first batch of real products with SKU, type, key specs, images, source."""
import sys
from collections import Counter
sys.path.insert(0, 'src')
from surgir_kb.common.core import PROJECT_ROOT, read_jsonl, utc_now

ts = sys.argv[1] if len(sys.argv) > 1 else 'milestone1'
sel = []
for s in ('aesculap', 'sklar', 'kls_martin'):
    sel += [r for r in read_jsonl(PROJECT_ROOT / f'data/manifests/selected_{s}.jsonl') if ts in r.get('target_sets', [r.get('target_set')])]
allc = read_jsonl(PROJECT_ROOT / 'data/knowledge_cards/product_cards.jsonl')
cards = {c['product_url']: c for c in allc}
by_sku = {c['sku'].upper(): c for c in allc}
imgs = {i['image_id']: i for i in read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')}
KEY = ['curvature', 'overall_length', 'tip_profile', 'teeth_pattern', 'jaw_surface', 'locking_mechanism', 'jaw_or_blade_width', 'jaw_or_blade_depth', 'tip_width', 'teeth_size']
rows, miss = [], 0
for r in sel:
    c = cards.get(r['url']) or (by_sku.get(str(r.get('sku_hint') or r['url'].rstrip('/').split('/')[-1]).upper()))
    if not c:
        miss += 1
        continue
    facts = {}
    for f in c['source_facts']:
        if f['attribute'] in KEY and f.get('scope', 'sku') == 'sku' and f['attribute'] not in facts:
            facts[f['attribute']] = f"{f['value']}{f.get('unit') or ''}" + ('(!)' if f['evidence_status'] == 'conflicting' else '')
    roles = Counter(imgs[i]['image_role'] for i in c['global_images'] + [o['image_id'] for o in c['other_images']] if i in imgs)
    rows.append((c['manufacturer'], c['sku'], c['original_name'], (c['canonical_type_id'] or '-').replace('type:', ''),
                 (c['type_mapping'] or {}).get('confidence'), '; '.join(f'{k}={v}' for k, v in facts.items()),
                 ', '.join(f'{k}:{n}' for k, n in roles.items()), len(c['parts']), c['product_url']))
out = [f'# First batch of real products ({ts})', '', f'Generated {utc_now()} from `data/knowledge_cards/product_cards.jsonl`. '
       f'{len(rows)} products acquired from the official websites; {miss} selected URLs without a card.', '',
       '`(!)` = conflicting official values (kept, flagged). Image roles: reviewed or heuristic (see image_role_spot_check.md).', '',
       '| manufacturer | SKU | official name | canonical type | conf. | key documented specs | images | parts | source |', '|---|---|---|---|---|---|---|---|---|']
for m, sku, n, t, cf, fs, im, pt, url in sorted(rows):
    out.append(f'| {m} | {sku} | {n} | {t} | {cf} | {fs} | {im} | {pt} | [link]({url}) |')
(PROJECT_ROOT / f'reports/{ts}_products.md').write_text('\n'.join(out) + '\n')
print(len(rows), miss)
