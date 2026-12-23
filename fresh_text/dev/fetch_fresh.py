#!/usr/bin/env python3
"""fetch_fresh.py OUT_DIR DOMAINS (stdlib only; 2026-12-12). Builds the dev split of the fresh-text set.

fresh_bpb_v2: a larger, wider FRESH set than v1. Every document was CREATED ON OR AFTER 2026-12-05 (after v1 froze, after every
training-corpus snapshot and after every data addition to the Odyssey mix, the latest being 12-10 and built only from older corpora).
"Unseen" is checked again after the fetch (paragraph lookup in the training-data dedup Bloom filter, cross-domain and v1 overlap).
Domains (target counts; a domain can come out smaller if fewer qualifying documents exist in the window):
  en_wiki          600  English Wikipedia articles created >= 12-05 (recentchanges rctype=new, ns 0), new length >= 6000 bytes,
                        plain text >= 2500 chars, no lists / disambiguations, digit share <= 0.15 (drops results / statistics tables)
  zh_wiki          400  Chinese Wikipedia, same (simplified, zh-cn), new length >= 4000 bytes, text >= 1200 chars
  en_news          300  English Wikinews articles in Category:Published, created >= 12-05 (CC BY 2.5); small volume expected
  arxiv_sci        600  arXiv titles + abstracts, submitted >= 12-05, outside math: cs, physics (all archives), q-bio, q-fin, stat,
                        econ, eess; at most 80 per top-level group so no field dominates
  arxiv_math       300  arXiv math.* titles + abstracts, submitted >= 12-05
  se_tech          600  StackExchange questions created >= 12-05, score >= 1, with the top answer (score >= 1), on 12 sites (physics,
                        stats, cs, chemistry, biology, english, history, philosophy, economics, softwareengineering, unix, electronics);
                        at most 80 per site; question + answer >= 600 chars; HTML -> text, LaTeX kept
  math_se          300  Math StackExchange, same rule
  code             400  GitHub repos created >= 12-05, not forks, >= 3 stars, MIT / Apache-2.0 / BSD; 8 languages x 50 files;
                        1.5-40 KB source files, no tests / vendor / generated / minified, <= 2 files per repo, lines <= 400 chars
Every record: id, domain, source, url, created, license, text (<= 24000 chars; the scorer uses the first 4096 tokens), plus lang for code
and sub (site / arXiv group) where it applies. Generic User-Agent, polite delays; GitHub via the local gh CLI (read-only public data).
StackExchange is called without an API key (300 requests / day / IP): this fetch uses about 60."""
import calendar, html, json, os, re, subprocess, sys, time, urllib.parse, urllib.request, collections
OUT, WHICH = sys.argv[1], sys.argv[2].split(',')
os.makedirs(OUT, exist_ok=True); UA = {'User-Agent': 'fresh-bpb-eval/2.0'}
CUT = os.environ.get('CUT', '2026-12-05'); CUT_TS = calendar.timegm(time.strptime(CUT, '%Y-%m-%d'))   # 00:00 UTC on CUT
# 12-12 14:45: StackExchange has too few answered questions in a 7-day window (12-05..12: 75 tech, 60 math), so SE uses
# SE_CUT = 2026-11-01 (still after every training corpus snapshot; the Bloom check verifies) and skips the v1 math_se questions.
SE_CUT = os.environ.get('SE_CUT', CUT); SE_TS = calendar.timegm(time.strptime(SE_CUT, '%Y-%m-%d'))
V1_SE = set()
_v1 = os.environ.get('V1_SE_FILE', '')
if os.path.exists(_v1): V1_SE = {json.loads(l)['id'].split(':')[-1] for l in open(_v1)}
def get(url, tries=4, hdr=None):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(hdr or {})}), timeout=60) as r:
                return r.read().decode('utf-8', 'replace')
        except Exception as e:
            print('retry', url[:100], repr(e)[:80], flush=True); time.sleep(30 * (i + 1))
    return None
from html.parser import HTMLParser
class _WT(HTMLParser):
    """Wikipedia / Wikinews REST html -> plain text (same rules as v1): paragraphs, headings, list items; drops tables, infoboxes,
    navboxes, references, footnote markers, figures, math fallback images, style/script."""
    SKIP = {'table', 'style', 'script', 'sup', 'figure', 'math', 'noscript'}
    VOID = {'img', 'br', 'hr', 'meta', 'link', 'wbr', 'input', 'source', 'track', 'area', 'base', 'col', 'embed', 'param'}
    def __init__(s):
        super().__init__(); s.out, s.skip, s.cur = [], 0, []
    def handle_starttag(s, tag, a):
        if tag in s.VOID: return
        a = dict(a); cls = a.get('class') or ''
        if s.skip or tag in s.SKIP or any(c in cls for c in ('reflist', 'references', 'navbox', 'infobox', 'hatnote', 'mw-empty-elt', 'thumb', 'gallery', 'mw-ref', 'metadata', 'ambox', 'sidebar', 'sister', 'noprint')) or a.get('role') == 'navigation':
            s.skip += 1; return
        if tag in ('p', 'li', 'h2', 'h3', 'h4', 'dd', 'dt'): s.cur = []
    def handle_startendtag(s, tag, a):
        return
    def handle_endtag(s, tag):
        if tag in s.VOID: return
        if s.skip:
            s.skip -= 1; return
        if tag in ('p', 'li', 'dd', 'dt'):
            t = re.sub(r'\s+', ' ', ''.join(s.cur)).strip()
            if t: s.out.append(('- ' if tag == 'li' else '') + t)
            s.cur = []
        elif tag in ('h2', 'h3', 'h4'):
            t = re.sub(r'\s+', ' ', ''.join(s.cur)).strip()
            if t: s.out.append('== ' + t + ' ==')
            s.cur = []
    def handle_data(s, d):
        if not s.skip: s.cur.append(d)
END = re.compile(r'^== (References|External links|See also|Further reading|Notes|Sources|Bibliography|Citations|Footnotes|Related news|参考资料|参考文献|外部链接|参见|注释|延伸阅读|脚注|相关条目) ==$')
def wiki_text(h):
    p = _WT(); p.feed(h); out = p.out
    for k, l in enumerate(out):
        if END.match(l): out = out[:k]; break
    while out and out[-1].startswith('== '): out.pop()
    return re.sub(r'\n{3,}', '\n\n', '\n\n'.join(out)).strip()
def digit_share(t):
    return sum(c.isdigit() for c in t) / max(1, len(t))
def save(name, recs):
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for r in recs: f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('SAVED', name, len(recs), 'docs', sum(len(r['text']) for r in recs), 'chars', flush=True)
def rest_html(host, title, hdr):
    url = f'https://{host}/api/rest_v1/page/html/' + urllib.parse.quote(title.replace(' ', '_'), safe='')
    for k in range(4):                         # 429: wait and retry (30/60/90 s); other errors: skip the title
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **hdr}), timeout=60) as r: return url, r.read().decode('utf-8', 'replace')
        except Exception as e:
            if '429' not in repr(e): print('skip', title[:40], repr(e)[:60], flush=True); return url, None
            print('wait429', title[:40], flush=True); time.sleep(30 * (k + 1))
    return url, None
def wiki(lang, n, newlen, minc, name):
    api = f'https://{lang}.wikipedia.org/w/api.php'; cand, cont = [], {}
    while True:                                 # every new article since CUT (recentchanges keeps 30 days)
        q = dict(action='query', list='recentchanges', rctype='new', rcnamespace=0, rclimit=500, rcprop='title|timestamp|sizes',
                 rcend=CUT + 'T00:00:00Z', format='json', **cont)
        d = json.loads(get(api + '?' + urllib.parse.urlencode(q)) or '{}')
        cand += [(c['title'], c['timestamp']) for c in d.get('query', {}).get('recentchanges', []) if c.get('newlen', 0) >= newlen and c['timestamp'] >= CUT]
        if 'continue' not in d: break
        cont = d['continue']; time.sleep(0.5)
    cand = [t for t in cand if not re.search(r'^(List of|Lists of)|\(disambiguation\)|列表$|消歧义|一览', t[0])]
    print(name, 'candidates', len(cand), flush=True)
    recs, seen = [], set(); hdr = {'Accept-Language': 'zh-cn'} if lang == 'zh' else {}
    for t, ts in cand:                          # oldest-first is not needed: recentchanges is newest-first, both ends are >= CUT
        if t in seen or len(recs) >= n: continue
        url, h = rest_html(f'{lang}.wikipedia.org', t, hdr); time.sleep(3.0)
        if h is None: continue
        tx = wiki_text(h)
        if len(tx) >= minc and digit_share(tx) <= 0.15:
            seen.add(t); recs.append(dict(id=f'{name}:{t}', domain=name, source=f'{lang}.wikipedia new article (REST html)', url=url.replace('/api/rest_v1/page/html/', '/wiki/'),
                                          created=ts, license='CC BY-SA 4.0', text=(t + '\n\n' + tx)[:24000]))
            if len(recs) % 25 == 0: print('progress', name, len(recs), flush=True)
    save(name, recs)
def news(n):
    api = 'https://en.wikinews.org/w/api.php'; cand, cont = [], {}
    while True:                                 # published articles, newest first, created since CUT
        q = dict(action='query', list='categorymembers', cmtitle='Category:Published', cmsort='timestamp', cmdir='desc', cmlimit=500,
                 cmprop='title|timestamp', cmnamespace=0, format='json', **cont)
        d = json.loads(get(api + '?' + urllib.parse.urlencode(q)) or '{}')
        items = d.get('query', {}).get('categorymembers', []); cand += [(c['title'], c['timestamp']) for c in items if c['timestamp'] >= CUT]
        if not items or items[-1]['timestamp'] < CUT or 'continue' not in d: break
        cont = d['continue']; time.sleep(0.5)
    print('en_news candidates', len(cand), flush=True); recs = []
    for t, ts in cand[:n * 2]:
        url, h = rest_html('en.wikinews.org', t, {}); time.sleep(2.0)
        if h is None: continue
        tx = wiki_text(h)
        tx = re.sub(r'^.*?\b(Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday), \w+ \d+, 20\d\d\s*', '', tx, count=1, flags=re.S) if len(tx) > 400 else tx
        if len(tx) >= 700:
            recs.append(dict(id=f'en_news:{t}', domain='en_news', source='en.wikinews published article', url=url.replace('/api/rest_v1/page/html/', '/wiki/'),
                             created=ts, license='CC BY 2.5', text=(t + '\n\n' + tx)[:24000]))
        if len(recs) >= n: break
    save('en_news', recs)
ARX = {'cs': 'cat:cs.*', 'physics': 'cat:physics.* OR cat:astro-ph* OR cat:cond-mat* OR cat:hep-* OR cat:quant-ph OR cat:gr-qc OR cat:nucl-* OR cat:nlin.*',
       'q-bio': 'cat:q-bio.*', 'q-fin': 'cat:q-fin.*', 'stat': 'cat:stat.*', 'econ': 'cat:econ.*', 'eess': 'cat:eess.*'}
def arxiv_query(qry, n):
    rng = f'submittedDate:[{CUT.replace("-", "")}0000 TO 209912312359]'
    q = urllib.parse.urlencode(dict(search_query=f'({qry}) AND {rng}', sortBy='submittedDate', sortOrder='descending', max_results=n))
    x = get('https://export.arxiv.org/api/query?' + q) or ''; out = []
    for e in re.findall(r'<entry>(.*?)</entry>', x, flags=re.S):
        g = lambda t: html.unescape(re.sub(r'\s+', ' ', (re.search(f'<{t}>(.*?)</{t}>', e, flags=re.S) or [None, ''])[1])).strip()
        if g('published') < CUT: continue
        out.append((g('id'), g('published')[:10], g('title'), g('summary')))
    time.sleep(4); return out
def arxiv(n_sci, n_math):
    recs, seen = [], set(); per = -(-n_sci // len(ARX))
    for grp, qry in ARX.items():
        k = 0
        for i, pub, ti, ab in arxiv_query(qry, per * 3):
            aid = i.rsplit('/abs/', 1)[-1]
            if aid in seen or len(ab) < 300 or k >= min(per, 80): continue
            seen.add(aid); k += 1
            recs.append(dict(id='arxiv_sci:' + aid, domain='arxiv_sci', sub=grp, source=f'arXiv {grp} (title + abstract)', url=i, created=pub, license='CC0 1.0 (arXiv metadata)', text=ti + '\n\n' + ab))
        print('arxiv', grp, k, flush=True)
    save('arxiv_sci', recs); m = []
    for i, pub, ti, ab in arxiv_query('cat:math.*', n_math * 2):
        aid = i.rsplit('/abs/', 1)[-1]
        if aid in seen or len(ab) < 300 or len(m) >= n_math: continue
        seen.add(aid); m.append(dict(id='arxiv_math:' + aid, domain='arxiv_math', source='arXiv math (title + abstract)', url=i, created=pub, license='CC0 1.0 (arXiv metadata)', text=ti + '\n\n' + ab))
    save('arxiv_math', m)
def h2t(s):
    s = re.sub(r'<pre><code>(.*?)</code></pre>', lambda m: '\n' + m.group(1) + '\n', s, flags=re.S)
    s = re.sub(r'<br\s*/?>|</p>|</li>|</h\d>', '\n', s); s = re.sub(r'<li>', '- ', s); s = re.sub(r'<[^>]+>', '', s)
    return re.sub(r'\n{3,}', '\n\n', html.unescape(s)).strip()
SE_SITES = ['physics', 'stats', 'cs', 'chemistry', 'biology', 'english', 'history', 'philosophy', 'economics', 'softwareengineering', 'unix', 'electronics']
def se_site(site, cap, domain):
    base = 'https://api.stackexchange.com/2.3'; qs, page = [], 1
    while len(qs) < cap * 2 and page <= int(os.environ.get('SE_PAGES', '5')):
        d = json.loads(get(f'{base}/questions?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', fromdate=SE_TS, pagesize=100, page=page))) or '{}')
        qs += [q for q in d.get('items', []) if q['score'] >= 1 and q.get('answer_count', 0) > 0 and q['creation_date'] >= SE_TS and str(q['question_id']) not in V1_SE]; page += 1; time.sleep(1.5)
        if d.get('backoff'): time.sleep(d['backoff'] + 1)
        if not d.get('has_more'): break
    recs = []
    for i in range(0, len(qs), 100):
        ids = ';'.join(str(q['question_id']) for q in qs[i:i + 100])
        d = json.loads(get(f'{base}/questions/{ids}/answers?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', pagesize=100))) or '{}')
        best = {}
        for a in d.get('items', []):
            if a['score'] >= 1 and (a['question_id'] not in best or a['score'] > best[a['question_id']]['score']): best[a['question_id']] = a
        for q in qs[i:i + 100]:
            a = best.get(q['question_id'])
            if not a or len(recs) >= cap: continue
            tx = html.unescape(q['title']) + '\n\n' + h2t(q['body']) + '\n\nAnswer:\n' + h2t(a['body'])
            if len(tx) >= 600:
                recs.append(dict(id=f'{domain}:{site}:{q["question_id"]}', domain=domain, sub=site, source=f'{site}.stackexchange.com', url=q['link'],
                                 created=time.strftime('%Y-%m-%d', time.gmtime(q['creation_date'])), license='CC BY-SA 4.0', text=tx[:24000]))
        time.sleep(1.5)
        if d.get('backoff'): time.sleep(d['backoff'] + 1)
    print('se', site, len(recs), flush=True); return recs
def se(n_tech, n_math):
    recs = []
    for s in SE_SITES: recs += se_site(s, min(80, -(-n_tech // len(SE_SITES)) * 2), 'se_tech')
    save('se_tech', recs[:n_tech] if len(recs) <= n_tech else balanced(recs, n_tech))
    save('math_se', se_site('math', n_math, 'math_se'))
def balanced(recs, n):                          # round-robin over sites so no site dominates when there are more than n
    by = collections.defaultdict(list)
    for r in recs: by[r['sub']].append(r)
    out = []
    while len(out) < n and any(by.values()):
        for k in list(by):
            if by[k] and len(out) < n: out.append(by[k].pop(0))
    return out
EXT = {'Python': ('.py',), 'TypeScript': ('.ts',), 'JavaScript': ('.js',), 'Go': ('.go',), 'Rust': ('.rs',), 'Java': ('.java',), 'C++': ('.cpp', '.cc', '.hpp'), 'C': ('.c', '.h')}
BAD = re.compile(r'(^|/)(test|tests|__tests__|spec|vendor|node_modules|dist|build|third_party|generated|examples?|migrations)(/|$)|\.min\.|_pb2|\.d\.ts$|test_|_test\.|\.spec\.', re.I)
def gh(path):
    r = subprocess.run(['gh', 'api', '-X', 'GET', path], capture_output=True, text=True, timeout=120)
    if r.returncode: print('gh fail', path[:100], r.stderr[:120], flush=True); return None
    return json.loads(r.stdout)
def code(n):
    per = -(-n // len(EXT)); recs = []
    for lang, exts in EXT.items():
        items = []
        for lic in ('mit', 'apache-2.0', 'bsd-3-clause'):
            q = urllib.parse.quote(f'created:>={CUT} fork:false stars:>=3 language:"{lang}" license:{lic}')
            items += (gh(f'search/repositories?q={q}&sort=stars&order=desc&per_page=60') or {'items': []})['items']; time.sleep(2.5)
        got = 0
        for repo in sorted(items, key=lambda r: -r['stargazers_count']):
            if got >= per: break
            if repo['created_at'][:10] < CUT: continue
            t = gh(f'repos/{repo["full_name"]}/git/trees/{repo["default_branch"]}?recursive=1')
            if not t: continue
            files = [x for x in t.get('tree', []) if x['type'] == 'blob' and x['path'].endswith(exts) and 1500 <= x.get('size', 0) <= 40000 and not BAD.search(x['path'])]
            for f in sorted(files, key=lambda x: -x['size'])[:2]:
                if got >= per: break
                raw = f'https://raw.githubusercontent.com/{repo["full_name"]}/{repo["default_branch"]}/{urllib.parse.quote(f["path"])}'
                tx = get(raw)
                if not tx or tx.count('\n') < 30 or max(len(l) for l in tx.split('\n')) > 400: continue
                c = '# ' if lang == 'Python' else '// '
                recs.append(dict(id=f'code:{repo["full_name"]}:{f["path"]}', domain='code', source=f'github {lang}', url=raw, created=repo['created_at'][:10],
                                 license=(repo.get('license') or {}).get('spdx_id', '?'), lang=lang, sub=lang, text=c + f['path'] + '\n' + tx[:24000]))
                got += 1; time.sleep(0.3)
        print('code', lang, got, flush=True)
    save('code', recs)
if 'en_wiki' in WHICH: wiki('en', 600, 6000, 2500, 'en_wiki')
if 'zh_wiki' in WHICH: wiki('zh', 400, 4000, 1200, 'zh_wiki')
if 'en_news' in WHICH: news(300)
# 2026-12-12: two more modes, so that every domain has at least about 50 documents and reasoning-heavy text is covered.
#   se_extra: knowledge fields that came out with < 50 documents, plus new fields, each capped at 60, window SE_CUT (2026-10-01 for this run,
#             still after every training snapshot; unseen_check.py verifies) -> domain se_knowledge;
#             reasoning-heavy sites (research maths, theoretical CS, puzzles, operations research, scientific computing) -> domain reason.
#   arxiv_topup: arXiv fields that came out with < 80 abstracts, submitted >= ARX_CUT (2026-11-15), not already in arxiv_sci.jsonl.
SE_KNOW = ['chemistry', 'biology', 'economics', 'history', 'law', 'medicalsciences', 'astronomy', 'earthscience', 'linguistics', 'politics', 'money', 'quant']
SE_REASON = ['mathoverflow.net', 'cstheory', 'cs', 'puzzling', 'or', 'scicomp']
def se_extra():
    k, r = [], []
    for st in SE_KNOW: k += se_site(st, 60, 'se_knowledge')
    save('se_knowledge', k)
    for st in SE_REASON: r += se_site(st, 60, 'reason')
    save('reason', r)
def arxiv_topup():
    global CUT
    have = set()
    if os.path.exists(f'{OUT}/arxiv_sci.jsonl'): have = {json.loads(l)['id'].split(':', 1)[1] for l in open(f'{OUT}/arxiv_sci.jsonl')}
    CUT = os.environ.get('ARX_CUT', CUT); recs = []
    for grp in ('q-fin', 'econ', 'cs', 'q-bio'):
        k = 0
        for i, pub, ti, ab in arxiv_query(ARX[grp], 300):
            aid = i.rsplit('/abs/', 1)[-1]
            if aid in have or len(ab) < 300 or k >= 60: continue
            have.add(aid); k += 1
            recs.append(dict(id='arxiv_sci:' + aid, domain='arxiv_sci', sub=grp, source=f'arXiv {grp} (title + abstract)', url=i, created=pub, license='CC0 1.0 (arXiv metadata)', text=ti + '\n\n' + ab))
        print('arxiv topup', grp, k, flush=True)
    save('arxiv_sci_topup', recs)
# 2026-12-12: se_fill = the sparse StackExchange fields, window SE_CUT = 2026-03-01 (still after every training
# corpus snapshot, all <= 2025; unseen_check.py verifies), skipping every question already in se_tech / se_knowledge / reason / math_se,
# up to 60 new questions per site -> domain se_fill (sub = site); analysis groups fields across domains.
SE_FILL = ['chemistry', 'history', 'cstheory', 'cs', 'or', 'scicomp', 'unix', 'english', 'politics', 'biology', 'money', 'astronomy',
           'earthscience', 'linguistics', 'quant', 'economics']
def se_fill():
    have = set()
    for f in ('se_tech', 'se_knowledge', 'reason', 'math_se'):
        if os.path.exists(f'{OUT}/{f}.jsonl'): have |= {json.loads(l)['id'].split(':')[-1] for l in open(f'{OUT}/{f}.jsonl')}
    V1_SE.update(have); recs = []
    for st in SE_FILL: recs += se_site(st, 60, 'se_fill')
    save('se_fill', recs)
if 'se_fill' in WHICH: se_fill()
if 'se_extra' in WHICH: se_extra()
if 'arxiv_topup' in WHICH: arxiv_topup()
if 'arxiv' in WHICH: arxiv(600, 300)
if 'se' in WHICH: se(600, 300)
if 'code' in WHICH: code(400)
print('FETCH_DONE', WHICH, flush=True)
