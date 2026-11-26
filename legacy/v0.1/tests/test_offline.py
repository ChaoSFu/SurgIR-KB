import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from build_kb import unit_mm,product_sku,build_card,parse_html,read_jsonl,ROOT
class TestKB(unittest.TestCase):
 def test_units(self):
  self.assertEqual(unit_mm('3-1/4 inches'),82.55);self.assertEqual(unit_mm('18 cm'),180);self.assertIsNone(unit_mm('95'))
 def test_sku(self):
  self.assertEqual(product_sku('https://surgical-instruments.bbraun.com/en-01/p/BC606R/foo'),'BC606R');self.assertIsNone(product_sku('https://surgical-instruments.bbraun.com/en-01/p/PRID00012265/scissors'))
 def test_seed(self):
  cards=[build_card(x) for x in read_jsonl(ROOT/'data/verified_products.jsonl')];self.assertEqual(len({x['product_id'] for x in cards}),9);self.assertTrue(all(x['source']['url'] for x in cards));self.assertTrue(all(not x['part_annotations'] for x in cards))
 def test_fixture(self):
  html='<h1>Art. No. 11-285-18-07</h1><h2>Metzenbaum scissors</h2><table><tr><td>Total length</td><td>18 cm</td></tr></table>'
  row=parse_html(html,'https://www.klsmartin.com/shop/en/products/product/11-285-18-07/');self.assertEqual(build_card(row)['attributes'][0]['normalized']['value'],180)
if __name__=='__main__':unittest.main()
