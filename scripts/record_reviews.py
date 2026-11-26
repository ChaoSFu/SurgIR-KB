"""Append visual role labels for a frozen review batch.  usage: record_reviews.py <ids.json> "<codes...>" [note]"""
import json, sys
sys.path.insert(0, 'src')
from surgir_kb.common.core import PROJECT_ROOT, read_jsonl, utc_now, write_jsonl
M = {'gp': 'global_photo', 'gi': 'global_illustration', 'pp': 'part_photo', 'pi': 'part_illustration',
     'un': 'unrelated', 'uk': 'unknown', 'pk': 'packaging', 'td': 'technical_drawing', 'dd': 'dimension_diagram'}
ids = json.load(open(sys.argv[1])); codes = sys.argv[2].split()
assert len(ids) == len(codes), (len(ids), len(codes))
path = PROJECT_ROOT / 'data/manifests/image_role_reviews.jsonl'
rows = {r['image_id']: r for r in read_jsonl(path)}
man = {r['image_id']: r for r in read_jsonl(PROJECT_ROOT / 'data/manifests/images.jsonl')}
for i, (iid, c) in enumerate(zip(ids, codes)):
    rows[iid] = {'image_id': iid, 'reviewed_role': M[c], 'review_status': 'assistant_spot_checked', 'reviewer': 'assistant_visual_inspection',
                 'sample': f"{sys.argv[1].rsplit('/', 1)[-1].replace('.png.ids.json', '')}#{i}", 'note': sys.argv[3] if len(sys.argv) > 3 else None,
                 'reviewed_at': utc_now(), 'heuristic_role_at_review': man.get(iid, {}).get('heuristic_role')}
write_jsonl(path, rows.values(), sort_key='image_id')
print('reviews total', len(rows))
