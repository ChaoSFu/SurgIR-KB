#!/usr/bin/env python3
"""Bounded, permission-aware catalog ingestion. No model training or test images."""
import argparse, hashlib, json, re, time, csv, urllib.robotparser
from pathlib import Path
from urllib.parse import urlparse, urljoin, urldefrag
from urllib.request import Request, urlopen
from fractions import Fraction
from datetime import datetime, timezone
from collections import deque

ROOT=Path(__file__).resolve().parent
UA='SurgIR-KB-Research/0.1'
HOSTS={'surgical-instruments.bbraun.com':'Aesculap','www.sklarcorp.com':'Sklar','www.klsmartin.com':'KLS Martin'}
ASSETS=set(HOSTS)|{'cdn.swell.store'}
FAMILIES=[('McPherson Tying Forceps','forceps',r'mcpherson.*tying|tying.*mcpherson'),('Castroviejo Suture Forceps','forceps',r'castroviejo.*sutur'),('Metzenbaum Scissors','scissors',r'metzenbaum'),('Mayo-Hegar Needle Holder','needle_holder',r'mayo[- ]hegar'),('Babcock Tissue Forceps','clamp',r'babcock'),('Crile Hemostatic Forceps','clamp',r'crile'),('Periosteal Elevator','elevator',r'periosteal elevator'),('Kelly Hemostatic Forceps','clamp',r'kelly'),('Kocher Forceps','clamp',r'kocher'),('Bonney Forceps','forceps',r'bonney'),('Langenbeck Retractor','retractor',r'langenbeck|langebeck'),('Deaver Retractor','retractor',r'deaver'),('Westcott Scissors','scissors',r'westcott|wescott'),('Mayo Scissors','scissors',r'mayo.*scissors|scissors.*mayo'),('Surgical Scissors','scissors',r'surgical scissors')]

def now(): return datetime.now(timezone.utc).isoformat()
def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def jsonl(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def read_jsonl(p): return [json.loads(l) for l in Path(p).read_text().splitlines() if l.strip()]
def clean(s): return re.sub(r'\s+',' ',s or '').strip()
def norm_url(u): return urldefrag(u)[0]
def brand(u): return HOSTS.get(urlparse(u).hostname)
def product_sku(u):
    p=urlparse(u).path.rstrip('/'); b=brand(u)
    if b=='Aesculap':
        m=re.search(r'/p/([A-Z]{1,4}\d+[A-Z0-9]*)\b',p); return m[1] if m and not m[1].startswith('PRID') else None
    if b=='Sklar':
        m=re.search(r'/p/[^/]+/([A-Za-z0-9-]+)$',p); return m[1] if m else None
    if b=='KLS Martin':
        m=re.search(r'/products/product/([\d-]+)$',p); return m[1] if m else None

def unit_mm(raw):
    s=clean(raw).lower().replace('″','"').replace('–','-')
    m=re.fullmatch(r'(\d+(?:\.\d+)?)(?:[- ](\d+/\d+))?\s*(mm|cm|inches|inch|in|\")',s)
    if not m: return None
    val=float(m[1])+(float(Fraction(m[2])) if m[2] else 0)
    return round(val*{'mm':1,'cm':10,'inch':25.4,'inches':25.4,'in':25.4,'"':25.4}[m[3]],4)

def build_card(row):
    name=row['product_name']; facts=row.get('facts',[]); typ=None; family=None
    for canonical,fam,pat in FAMILIES:
        if re.search(pat,name,re.I): typ,family=canonical,fam;break
    attributes=[]
    for f in facts:
        a=dict(f); val=unit_mm(str(f['value']))
        if val is not None: a['normalized']={'value':val,'unit':'mm'}
        attributes.append(a)
    return {'schema_version':'0.1','product_id':row['manufacturer'].lower().replace(' ','_')+':'+row['sku'],
        'manufacturer':row['manufacturer'],'sku':row['sku'],'product_name':name,'canonical_type':typ,'family':family,
        'aliases':[typ] if typ and typ.casefold()!=name.casefold() else [],'taxonomy_status':'rule_candidate' if typ else 'unmapped',
        'source':{'url':row['source_url'],'accessed_at':row.get('accessed_at'),'method':row.get('method','unknown'),'snapshot_sha256':row.get('snapshot_sha256')},
        'attributes':attributes,'images':row.get('images',[]),'part_annotations':[], 'discriminative_attributes':[],
        'review_status':'pending_expert_review','rights_status':'not_confirmed_for_redistribution'}

def parse_html(html,url):
    from bs4 import BeautifulSoup
    s=BeautifulSoup(html,'html.parser'); b=brand(url); sku=product_sku(url)
    if not b or not sku: raise ValueError('not an allowed SKU URL')
    # Prefer product headings and structured fields; refuse missing headings instead of fabricating.
    heads=[clean(x.get_text(' ',strip=True)) for x in s.select('h1,h2')]
    if b=='KLS Martin':
        h=next((x for x in s.select('h1') if sku in x.get_text()),None)
        h=h.find_next('h2') if h else None
        name=clean(h.get_text(' ',strip=True)) if h else ''
    else: name=next((x for x in heads if x and x not in ('Products','Product','Specifications') and x!=sku and not re.search(r'newsletter|contact|cookie|cart',x,re.I)),'')
    if not name: raise ValueError('product name missing')
    pairs={}
    for dt in s.select('dt'):
        dd=dt.find_next_sibling('dd')
        if dd: pairs[clean(dt.get_text(' ',strip=True))]=clean(dd.get_text(' ',strip=True))
    for tr in s.select('tr'):
        cells=tr.find_all(['td','th'],recursive=False)
        if len(cells)==2: pairs[clean(cells[0].get_text(' ',strip=True))]=clean(cells[1].get_text(' ',strip=True))
    # Some product pages use sibling divs. Capture only recognized label/value pairs.
    known={'sku','item number','curvature','material','working edge style','surname','related specialties','geometry','shape working end','length','length (inch)','total length','jaw profile','tip profile','handle design','product search type','product category','altern. product name','end of working width below','working ends top','instrument tip below','scissor tip','scissor type','author','discipline','article text','tungsten carbide'}
    for node in s.find_all(['div','span','p','label','strong']):
        k=clean(node.get_text(' ',strip=True))
        if k.casefold() not in known: continue
        sib=node.find_next_sibling()
        if sib:
            v=clean(sib.get_text(' ',strip=True))
            if v and len(v)<600: pairs.setdefault(k,v)
    # Capture the product description where the page exposes a labelled section.
    for node in s.find_all(['h2','h3','h4','div','span','p','strong']):
        if clean(node.get_text(' ',strip=True)).casefold()!='description': continue
        sib=node.find_next_sibling()
        if sib:
            v=clean(sib.get_text(' ',strip=True))
            if 25<=len(v)<=3000: pairs.setdefault('Description',v); break
    fieldmap={'geometry':'curvature','curvature':'curvature','total length':'overall_length','length':'overall_length','length (inch)':'overall_length_imperial','tip profile':'tip_profile','jaw profile':'jaw_profile','working edge style':'working_edge','handle design':'handle_type','scissor tip':'curvature','end of working width below':'working_end_width','description':'description'}
    facts=[{'name':fieldmap.get(k.casefold(),re.sub(r'[^a-z0-9]+','_',k.casefold()).strip('_')),'value':v,'source_field':k,'status':'extracted_unreviewed'} for k,v in pairs.items() if k and v and len(k)<100 and len(v)<3000]
    images=[]; seen=set()
    # Product media candidates only: SKU match, known product-media selectors, or structured product image.
    for im in s.select('img'):
        alt=clean(im.get('alt')); src=im.get('data-src') or im.get('src') or ''
        if not src or src.startswith('data:'):continue
        u=urljoin(url,src)
        if urlparse(u).hostname not in ASSETS: continue
        if not (sku.lower() in (alt+' '+u).lower() or 'featured img' in alt.lower()):continue
        if u not in seen: images.append({'url':u,'role':'unverified','status':'url_only','alt':alt});seen.add(u)
    if not facts: raise ValueError('no structured fields; review saved HTML and adapt parser')
    return {'manufacturer':b,'sku':sku,'product_name':name,'source_url':url,'accessed_at':now(),'method':'html_parser','snapshot_sha256':hashlib.sha256(html.encode()).hexdigest(),'facts':facts,'images':images}

class Policy:
    def __init__(self): self.cache={}
    def allowed(self,u):
        p=urlparse(u)
        if p.scheme!='https' or p.hostname not in ASSETS: return False
        root=f'{p.scheme}://{p.netloc}'
        if root not in self.cache:
            rp=urllib.robotparser.RobotFileParser(); rp.set_url(root+'/robots.txt')
            try:
                with urlopen(Request(rp.url,headers={'User-Agent':UA}),timeout=15) as r: rp.parse(r.read().decode(errors='replace').splitlines())
                self.cache[root]=rp
            except Exception: self.cache[root]=None
        rp=self.cache[root];return bool(rp and rp.can_fetch(UA,u))

def network(args):
    from playwright.sync_api import sync_playwright
    from bs4 import BeautifulSoup
    if not args.authorized: raise SystemExit('Review site terms and permissions first; pass --authorized only if allowed.')
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True);policy=Policy()
    seeds=[norm_url(l.strip()) for l in Path(args.urls).read_text().splitlines() if l.strip() and not l.startswith('#')]
    queue=deque((u,0) for u in seeds); seen=set(); products={}; errors=[]; visited=0
    with sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True); page=browser.new_page(user_agent=UA)
        while queue and visited<args.limit:
            u,depth=queue.popleft()
            if u in seen:continue
            seen.add(u)
            if not brand(u) or not policy.allowed(u): errors.append({'url':u,'error':'robots unavailable or disallowed / out of scope'});continue
            if args.command=='discover' and product_sku(u):products[(brand(u),product_sku(u))]=u;continue
            visited+=1
            try:
                resp=page.goto(u,wait_until='domcontentloaded',timeout=45000)
                if not resp or resp.status>=400: raise RuntimeError(f'HTTP {resp.status if resp else None}')
                if not brand(page.url) or not policy.allowed(page.url):raise RuntimeError('redirect out of scope or disallowed')
                page.wait_for_timeout(1800); html=page.content(); key=hashlib.sha256(u.encode()).hexdigest()[:20]
                p=out/'raw'/f'{key}.html';p.parent.mkdir(exist_ok=True);p.write_text(html)
                dump(p.with_suffix('.json'),{'url':u,'final_url':page.url,'accessed_at':now(),'sha256':hashlib.sha256(html.encode()).hexdigest()})
                if args.command=='discover':
                    soup=BeautifulSoup(html,'html.parser')
                    for a in soup.select('a[href]'):
                        link=norm_url(urljoin(page.url,a['href'])); label=clean(a.get_text(' ',strip=True)); path=urlparse(link).path
                        if brand(link)!=brand(u):continue
                        sku=product_sku(link)
                        if sku:products[(brand(link),sku)]=link;continue
                        # Only explicitly relevant category links and next-page navigation.
                        relevant=re.search(r'scissor|forceps|clamp|retractor|needle holder|ophthalm|eye|microsurg|general surgery|bone surgery|orthop|elevator|dissector|scalpel|specul|hook|probe|cannula|next',label,re.I)
                        category=('/c/' in path or '/products/' in path or '/p/PRID' in path or '/categories/' in path or '/category/' in path)
                        if depth<args.depth and relevant and category and link not in seen:queue.append((link,depth+1))
                else:
                    row=parse_html(html,u);dump(out/'products'/f'{key}.json',row)
            except Exception as e:errors.append({'url':u,'error':str(e)})
            finally:time.sleep(max(2,args.delay))
        browser.close()
    if args.command=='discover':(out/'product_urls.txt').write_text('\n'.join(sorted(products.values()))+'\n')
    jsonl(out/f'{args.command}_errors.jsonl',errors)
    print(f'visited={visited}, discovered={len(products)}, errors={len(errors)}')

def download_images(args):
    from PIL import Image
    import io
    if not args.authorized:raise SystemExit('Review image permission before downloading; pass --authorized only if allowed.')
    policy=Policy();out=Path(args.out);rows=read_jsonl(args.cards); cache={}
    for card in rows:
        for im in card['images']:
            u=im['url']
            if u in cache: im.update(cache[u]);continue
            try:
                if not policy.allowed(u):raise RuntimeError('robots unavailable/disallowed')
                with urlopen(Request(u,headers={'User-Agent':UA}),timeout=30) as r:
                    if not policy.allowed(r.url):raise RuntimeError('redirect not allowed')
                    blob=r.read(25*1024*1024+1)
                if len(blob)>25*1024*1024:raise ValueError('image >25MB')
                img=Image.open(io.BytesIO(blob));img.load();h=hashlib.sha256(blob).hexdigest();ext={'JPEG':'jpg','PNG':'png','TIFF':'tif','WEBP':'webp','GIF':'gif'}.get(img.format)
                if not ext:raise ValueError('unsupported raster type')
                p=out/'images'/f'{h}.{ext}';p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob)
                result={'status':'downloaded_unreviewed','local_path':str(p.relative_to(out)),'sha256':h,'width':img.width,'height':img.height}
            except Exception as e:result={'status':'download_failed','error':str(e)}
            cache[u]=result;im.update(result);time.sleep(2)
    jsonl(out/'cards_with_images.jsonl',rows)

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    for cmd in ('discover','fetch'):
        a=sub.add_parser(cmd);a.add_argument('--urls',required=True);a.add_argument('--out',default='work');a.add_argument('--limit',type=int,default=30);a.add_argument('--depth',type=int,default=2);a.add_argument('--delay',type=float,default=2);a.add_argument('--authorized',action='store_true')
    a=sub.add_parser('normalize');a.add_argument('--seed',default=str(ROOT/'data'/'verified_products.jsonl'));a.add_argument('--raw-dir');a.add_argument('--out',default='work/cards.jsonl')
    a=sub.add_parser('images');a.add_argument('--cards',required=True);a.add_argument('--out',default='work');a.add_argument('--authorized',action='store_true')
    args=p.parse_args()
    if args.command in ('discover','fetch'):network(args)
    elif args.command=='images':download_images(args)
    else:
        rows=read_jsonl(args.seed) if args.seed else []
        if args.raw_dir:rows.extend(json.loads(f.read_text()) for f in sorted(Path(args.raw_dir).glob('*.json')))
        cards={}
        for r in rows:
            c=build_card(r);cards[c['product_id']]=c
        jsonl(Path(args.out),list(cards.values()));print(f'Normalized {len(cards)} products')
if __name__=='__main__':main()
