"""Adapter parsing on SYNTHETIC fixtures that reproduce each site's verified markup (test data only;
no catalogue content is stored in the repository)."""
import json

from surgir_kb.collectors import get_adapter
from surgir_kb.common.core import load_config
from surgir_kb.common.fetcher import FetchResult

CFG = load_config()


def _res(url, html):
    return FetchResult(url=url, final_url=url, status=200, content=html.encode(), content_type="text/html", sha256="0" * 64,
                       raw_path="/tmp/x.html", fetched_at="2026-01-01T00:00:00+00:00", from_cache=True, source_ref_id="src:test:1")


AES = """<html><script type="application/ld+json">{"@context":"https://schema.org","@type":"Product","name":"TESTNAME Dissecting Scissors, curved, 180 mm (7\\")","sku":"ZZ999R","image":["https://ecatalog.bbraun.com/eDoc/QUJD"]}</script>
<img src="/_next/image?url=https%3A%2F%2Fecatalog.bbraun.com%2FeDoc%2FQUJD&amp;w=828&amp;q=75">
<h3>Scissors</h3><dl><dt>Geometry</dt><dd>curved</dd><dt>Length</dt><dd>180 mm</dd><dt>Standard Version</dt><dd>ZZ998R</dd></dl></html>"""

SKLAR = """<html><script type="application/ld+json">{"@context":"https://schema.org","@graph":[{"@type":"Product","name":"Test Tying Forceps","sku":"00-0000","description":"Synthetic.","image":{"@id":"#img"}},{"@id":"#img","@type":"ImageObject","contentUrl":"https://cdn.swell.store/x/y"}]}</script>
<div class="card-body"><div class="row"><div><strong>Curvature</strong></div><div><span>angled</span></div></div></div>
<script type="application/json" id="__NUXT_DATA__">[["ShallowReactive",1],{"data":2},["ShallowReactive",3],{"fetchProduct-00-0000":4},{"sku":5,"attributes":6,"meta_description":8,"images":9},"00-0000",{"instrument_curvature":7,"competitor_skus":10},"angled","Test Tying Forceps Angled 0.3mm Tip",["https://cdn.swell.store/x/y","/images/no-image.png"],["XX-1"]]</script></html>"""

KLS = """<html><div class="product-detail-swiper"><div class="gallery-top"><img src="https://www.klsmartin.com/shop/?eID=akeneo-asset&amp;mediaCode=a_00_000_00_00_h_50.tif"><img src="https://www.klsmartin.com/shop/?eID=akeneo-asset&amp;mediaCode=b_00_000_00_00_n_100.tif"></div></div>
<h1 class="product-serial-number">Art. No. 00-000-00-00</h1><h2 class="product-name">Test scissors, acc. to Testname, curved, length 18 cm</h2>
<div class="product-select-dropdown"><span class="product-select-dropdown-title">Total length:</span><button class="product-select-dropdown-button">18 cm</button>
<ul class="product-select-dropdown-dropdown"><li><a class="catalog-products-list-item" href="/shop/en/products/product/00-000-14-00/">14.5 cm</a></li></ul></div>
<div class="tab-panel" id="tabpanel-measurements"><table><tr><th>Total length</th><td>18 cm</td></tr></table></div></html>"""


def test_aesculap_parse():
    a = get_adapter("aesculap", CFG)
    p = a.parse_product(AES, _res("https://surgical-instruments.bbraun.com/en-01/p/ZZ999R/x", AES))
    assert p.sku == "ZZ999R" and p.product_id == "aesculap:ZZ999R"
    assert ("Geometry", "curved") in [(s.label, s.value) for s in p.specs]
    assert p.images[0].download_url.startswith("https://surgical-instruments.bbraun.com/_next/image?url=")
    assert p.variants[0].relation == "standard_version"


def test_sklar_parse_skips_placeholders_and_competitor_skus():
    a = get_adapter("sklar", CFG)
    p = a.parse_product(SKLAR, _res("https://www.sklarcorp.com/p/x/00-0000", SKLAR))
    labels = {s.label for s in p.specs}
    assert "instrument_curvature" in labels and "competitor_skus" not in labels and "spec_title" in labels
    assert [i.url for i in p.images] == ["https://cdn.swell.store/x/y"]


def test_kls_parse_variants_and_image_hints():
    a = get_adapter("kls_martin", CFG)
    p = a.parse_product(KLS, _res("https://www.klsmartin.com/shop/en/products/product/00-000-00-00/", KLS))
    assert p.sku == "00-000-00-00"
    assert [i.hint for i in p.images] == ["_h_50", "_n_100"]
    assert p.variants[0].sku == "00-000-14-00" and p.variants[0].relation == "option:Total length"
