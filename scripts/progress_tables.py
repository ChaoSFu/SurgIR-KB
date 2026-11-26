"""Print the PROGRESS.md data tables from the generated reports (avoids hand-copied numbers)."""
import json, sys
sys.path.insert(0, 'src')
from surgir_kb.common.core import PROJECT_ROOT
q = json.load(open(PROJECT_ROOT / 'reports/quality_report.json'))
a = json.load(open(PROJECT_ROOT / 'reports/audit/summary.json'))
print('| group | n | type | length | curvature | visual attr. | global img | part img |\n|---|---|---|---|---|---|---|---|')
for k, v in q['field_completeness'].items():
    print(f"| {k} | {v['n_products']} | {v['canonical_type']:.2f} | {v['overall_length']:.2f} | {v['curvature']:.2f} | {v['any_visual_attribute']:.2f} | {v['global_image']:.2f} | {v['part_image']:.2f} |")
print('\n| dataset / subset | in scope | FULL | PARTIAL | APPROX. | MISSING | UNVERIF. | OUT_OF_SCOPE | type cov. | spec cov. | global img | global photo | part img | discrim. |')
print('|---|---|---|---|---|---|---|---|---|---|---|---|---|---|')
def row(name, m):
    c = m['status_counts']
    print(f"| {name} | {m['n_in_scope']} | {c.get('FULL',0)} | {c.get('PARTIAL',0)} | {c.get('APPROXIMATE',0)} | {c.get('MISSING',0)} | {c.get('UNVERIFIED',0)} | {c.get('OUT_OF_SCOPE',0)} | "
          f"{m['instrument_type_coverage']:.2f} | {m['specification_coverage']:.2f} | {m['global_visual_coverage']:.2f} | {m.get('global_photo_coverage',0):.2f} | {m['part_level_visual_coverage']:.2f} | {m['discriminative_knowledge_coverage']:.2f} |")
for ds, m in a.items():
    row(f'**{ds}** (all)', m)
    for g, mm in m.get('by_subset', {}).items():
        row(f'— {g}', mm)
k = q['knowledge']; im = q['images']
print('\nproducts', q['scale'], '\nfacts', k['facts'], k['facts_by_evidence_status'], k['facts_by_scope'])
print('types', k['canonical_types_with_products'], 'multi-mfr', k['types_multi_manufacturer'], 'mapping conf', k['type_mapping_confidence'])
print('images', im['n_images'], im['by_source_type'], im['by_role'], im['by_quality'], 'shared', im['shared_by_multiple_skus'], 'nd', im['with_near_duplicates'])
print('parts', k['part_visual_cards'], 'disc', k['discriminative_cards'], k['discriminative_cards_by_level'], 'with diff', k['discriminative_cards_with_documented_difference'])
print('fetch', q['fetch']['stats'], 'non2xx', q['fetch']['non_2xx'], 'deferred', q['fetch']['deferred_pending'])
print('validation', q['validation']['n_errors'], q['validation']['n_warnings'], q['validation']['by_check'])
from surgir_kb.common.core import read_jsonl
n = read_jsonl(PROJECT_ROOT / 'data/processed/normalized_products.jsonl')
print('typed products', sum(1 for x in n if x['canonical_type_id']), '/', len(n), '| family-only', sum(1 for x in n if not x['canonical_type_id'] and x['family']),
      '| unmapped', sum(1 for x in n if not x['canonical_type_id'] and not x['family']))
