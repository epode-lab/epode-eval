#!/usr/bin/env python3
"""fetch_world.py OUT_DIR PART[,PART...] EXCLUDE_IDS — "world_v1" (2026-12-21): a large held-out BPB set that covers as much of real-world
text as open sources allow. Stdlib only. Built on fetch_disc.py (same cleaning for arXiv / Wikipedia / StackExchange / GitHub), with more
domains, many more documents and new sources. Fairness rule: every document was first published after SINCE (default 2026-11-01; code
repos and StackExchange questions 2026-10-01), i.e. after the training data of every model compared, ours included; ids of dev_v1 and the
sealed set (EXCLUDE_IDS) are skipped. The creation date is stored, so a stricter cut can be applied at scoring time.

Parts (each can run as its own process; one process per host keeps the request rate polite)
  arxiv   LaTeX bodies, CC BY / BY-SA / CC0 only: math, cs, physics, stat, q-bio, eess, econ + q-fin -> arxiv_math, arxiv_cs, arxiv_phys,
          arxiv_stat, arxiv_qbio, arxiv_eess, arxiv_econfin
  se      StackExchange question + best answer, 60 sites -> se_math, se_sci, se_tech, se_human, se_life, se_reason
  code    GitHub repos created since 2026-10-01 (MIT / Apache-2.0 / BSD-3), 16 languages -> code
  pmc     Europe PMC open-access research articles (CC BY / CC0), JATS body text -> med_bio
  fedreg  US Federal Register rules, proposed rules, notices, presidential documents (public domain) -> gov_legal
  hn      Hacker News discussion threads (story + nested comments, no user names; internal evaluation only) -> discussion
  news    The Conversation (CC BY-ND), Global Voices en / zh (CC BY), NASA news (public domain) -> news_en, news_zh, sci_news
  wiki_en / wiki_zh / wiki_old   new Wikipedia articles (30-day window) and the pre-2018 memorisation control -> en_wiki, zh_wiki, en_wiki_old
Record: id, domain, sub, source, url, created, license, text (UTF-8, cut to <= 16,000 bytes at a line boundary)."""
import calendar, collections, gzip, html, io, json, os, re, sys, tarfile, time, urllib.parse, urllib.request, zipfile
OUT, PARTS, EXCL = sys.argv[1], sys.argv[2].split(','), sys.argv[3]
os.makedirs(OUT, exist_ok=True)
UA = {'User-Agent': 'heldout-bpb-eval/3.0'}
CAP = 16000
EXCLUDE = {l.strip() for l in open(EXCL) if l.strip()}


def get(url, tries=6, binary=False, hdr=None, timeout=90):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={**UA, **(hdr or {})}), timeout=timeout) as r:
                b = r.read()
                return b if binary else b.decode('utf-8', 'replace')
        except Exception as e:
            msg = repr(e)[:90]
            if '404' in msg or '403' in msg and 'rate' not in msg.lower():
                return None
            print('retry', url[:90], msg, flush=True); time.sleep((90 if '429' in msg else 20) * (i + 1))   # 429: back off for minutes
    return None


def cut(t, cap=CAP):
    b = t.encode('utf-8')
    if len(b) <= cap:
        return t
    t = b[:cap].decode('utf-8', 'ignore')
    k = t.rfind('\n')
    return t[:k] if k > cap * 0.6 else t


def save(name, recs):
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('SAVED', name, len(recs), 'docs', sum(len(r['text'].encode()) for r in recs), 'bytes', flush=True)


# ------------------------------------------------------------------ arXiv full text
LIC_OK = re.compile(r'creativecommons\.org/(licenses/(by|by-sa)/|publicdomain/zero)')
def oai(setname, start, end, need):
    url = ('https://export.arxiv.org/oai2?' + urllib.parse.urlencode(dict(verb='ListRecords', metadataPrefix='arXiv', set=setname,
                                                                             **{'from': start, 'until': end})))
    recs = []
    while url and len(recs) < need:
        x = get(url, timeout=180) or ''
        for m in re.findall(r'<arXiv [^>]*>(.*?)</arXiv>', x, flags=re.S):
            g = lambda t: html.unescape(re.sub(r'\s+', ' ', (re.search(f'<{t}>(.*?)</{t}>', m, flags=re.S) or [None, ''])[1])).strip()
            recs.append(dict(id=g('id'), created=g('created'), cats=g('categories'), license=g('license'), title=g('title')))
        tok = re.search(r'<resumptionToken[^>]*>([^<]+)</resumptionToken>', x)
        url = ('https://export.arxiv.org/oai2?' + urllib.parse.urlencode(dict(verb='ListRecords', resumptionToken=tok.group(1)))) if tok else None
        print('oai', setname, len(recs), flush=True); time.sleep(20)
    return recs


def strip_tex(src):
    src = re.sub(r'(?<!\\)%.*', '', src)                                         # comments
    m = re.search(r'\\begin\{document\}', src)
    if m:
        src = src[m.end():]
    src = re.split(r'\\end\{document\}', src)[0]
    for env in ('figure', 'figure\\*', 'table', 'table\\*', 'thebibliography', 'tikzpicture', 'algorithm', 'algorithm\\*', 'wrapfigure'):
        src = re.sub(r'\\begin\{' + env + r'\}.*?\\end\{' + env + r'\}', '', src, flags=re.S)
    src = re.sub(r'\\(bibliography|bibliographystyle|includegraphics|label|maketitle|tableofcontents|vspace|hspace|newpage|clearpage)\*?(\[[^\]]*\])?(\{[^}]*\})?', '', src)
    src = re.sub(r'\\(cite[pt]?|citep|citet|citeauthor|citeyear)\*?(\[[^\]]*\])*\{[^}]*\}', '', src)
    src = re.sub(r'\\(eqref|ref|cref|Cref|autoref)\{[^}]*\}', '[ref]', src)
    src = re.sub(r'\n[ \t]+', '\n', src)
    return re.sub(r'\n{3,}', '\n\n', src).strip()


def main_tex(blob):
    files = {}
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode='r:*') as tf:
            for mem in tf.getmembers():
                if mem.isfile() and mem.name.endswith('.tex') and mem.size < 3_000_000:
                    files[mem.name] = tf.extractfile(mem).read().decode('utf-8', 'replace')
    except Exception:
        try:
            files['main.tex'] = gzip.decompress(blob).decode('utf-8', 'replace')
        except Exception:
            files['main.tex'] = blob.decode('utf-8', 'replace')
    mains = [k for k, v in files.items() if '\\documentclass' in v and '\\begin{document}' in v]
    if not mains:
        return None
    main = max(mains, key=lambda k: len(files[k])); src = files[main]
    def inc(m):                                                                 # one level of \input / \include of local files
        n = m.group(2).strip(); n = n if n.endswith('.tex') else n + '.tex'
        for k in files:
            if k.endswith(n):
                return files[k]
        return ''
    return re.sub(r'\\(input|include)\{([^}]*)\}', inc, src)


def arxiv():
    spec = [('math', 'arxiv_math', 220), ('cs', 'arxiv_cs', 170), ('physics', 'arxiv_phys', 170)]
    for setname, dom, n in spec:
        meta = [r for r in oai(setname, '2026-11-01', '2026-12-19', 3000) if LIC_OK.search(r['license'] or '')]
        print(dom, 'cc-licensed candidates', len(meta), flush=True)
        per_cat, recs = collections.Counter(), []
        for r in sorted(meta, key=lambda r: r['id'], reverse=True):
            if len(recs) >= n:
                break
            prim = r['cats'].split()[0]
            if f'arxiv:{r["id"]}' in EXCLUDE or per_cat[prim] >= max(6, n // 12) or r['created'] < '2026-11-01':
                continue
            blob = get(f'https://export.arxiv.org/e-print/{r["id"]}', binary=True, timeout=180); time.sleep(3.5)
            if not blob:
                continue
            src = main_tex(blob)
            if not src:
                continue
            body = strip_tex(src)
            if len(body.encode()) < 8000 or body.count('\\') / max(1, len(body)) > 0.08:     # too short, or mostly macro soup
                continue
            per_cat[prim] += 1
            recs.append(dict(id=f'{dom}:{r["id"]}', domain=dom, sub=prim, source=f'arXiv {prim} (LaTeX body)', url=f'https://arxiv.org/abs/{r["id"]}',
                             created=r['created'], license=r['license'], text=cut(r['title'] + '\n\n' + body)))
            if len(recs) % 20 == 0:
                print('progress', dom, len(recs), flush=True)
        save(dom, recs)


# ------------------------------------------------------------------ Wikipedia
from html.parser import HTMLParser
class _WT(HTMLParser):
    SKIP = {'table', 'style', 'script', 'sup', 'figure', 'math', 'noscript'}
    VOID = {'img', 'br', 'hr', 'meta', 'link', 'wbr', 'input', 'source', 'track', 'area', 'base', 'col', 'embed', 'param'}
    def __init__(s):
        super().__init__(); s.out, s.skip, s.cur = [], 0, []
    def handle_starttag(s, tag, a):
        if tag in s.VOID:
            return
        a = dict(a); cls = a.get('class') or ''
        if s.skip or tag in s.SKIP or any(c in cls for c in ('reflist', 'references', 'navbox', 'infobox', 'hatnote', 'mw-empty-elt', 'thumb', 'gallery', 'mw-ref', 'metadata', 'ambox', 'sidebar', 'sister', 'noprint')) or a.get('role') == 'navigation':
            s.skip += 1; return
        if tag in ('p', 'li', 'h2', 'h3', 'h4', 'dd', 'dt'):
            s.cur = []
    def handle_endtag(s, tag):
        if tag in s.VOID:
            return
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
        if not s.skip:
            s.cur.append(d)
END = re.compile(r'^== (References|External links|See also|Further reading|Notes|Sources|Bibliography|Citations|Footnotes|参考资料|参考文献|外部链接|参见|注释|延伸阅读|脚注|相关条目) ==$')
def wiki_text(h):
    p = _WT(); p.feed(h); out = p.out
    for k, l in enumerate(out):
        if END.match(l):
            out = out[:k]; break
    while out and out[-1].startswith('== '):
        out.pop()
    return re.sub(r'\n{3,}', '\n\n', '\n\n'.join(out)).strip()
def digit_share(t):
    return sum(c.isdigit() for c in t) / max(1, len(t))
def rest_html(host, title, hdr):
    url = f'https://{host}/api/rest_v1/page/html/' + urllib.parse.quote(title.replace(' ', '_'), safe='')
    return url, get(url, hdr=hdr)
BADT = re.compile(r'^(List of|Lists of)|\(disambiguation\)|\d{4} in |列表$|消歧义|一览|年表')
def wiki_new(lang, n, newlen, minc, name, since='2026-11-21'):
    api = f'https://{lang}.wikipedia.org/w/api.php'; cand, cont = [], {}
    while True:
        q = dict(action='query', list='recentchanges', rctype='new', rcnamespace=0, rclimit=500, rcprop='title|timestamp|sizes',
                 rcend=since + 'T00:00:00Z', format='json', **cont)
        d = json.loads(get(api + '?' + urllib.parse.urlencode(q)) or '{}')
        cand += [(c['title'], c['timestamp']) for c in d.get('query', {}).get('recentchanges', []) if c.get('newlen', 0) >= newlen]
        if 'continue' not in d:
            break
        cont = d['continue']; time.sleep(3)
    cand = [c for c in cand if not BADT.search(c[0])]
    print(name, 'candidates', len(cand), flush=True)
    hdr = {'Accept-Language': 'zh-cn'} if lang == 'zh' else {}; recs, seen = [], set()
    for t, ts in cand:
        if len(recs) >= n:
            break
        if t in seen or f'{lang}_wiki:{t}' in EXCLUDE:
            continue
        url, h = rest_html(f'{lang}.wikipedia.org', t, hdr); time.sleep(float(os.environ.get('DELAY', 6)))
        if not h:
            continue
        tx = wiki_text(h)
        if len(tx) >= minc and digit_share(tx) <= 0.15:
            seen.add(t)
            recs.append(dict(id=f'{name}:{t}', domain=name, sub=lang, source=f'{lang}.wikipedia new article', url=url.replace('/api/rest_v1/page/html/', '/wiki/'),
                             created=ts[:10], license='CC BY-SA 4.0', text=cut(t + '\n\n' + tx)))
            if len(recs) % 10 == 0:
                print('progress', name, len(recs), flush=True); save(name, recs)          # saved as it goes
    save(name, recs)
def wiki_old(n):
    api = 'https://en.wikipedia.org/w/api.php'; recs, seen = [], set()
    while len(recs) < n:
        d = json.loads(get(api + '?' + urllib.parse.urlencode(dict(action='query', list='random', rnnamespace=0, rnlimit=500, format='json'))) or '{}')
        ids = [str(p['id']) for p in d.get('query', {}).get('random', [])]
        for i in range(0, len(ids), 50):
            info = json.loads(get(api + '?' + urllib.parse.urlencode(dict(action='query', prop='info', pageids='|'.join(ids[i:i + 50]), format='json'))) or '{}')
            big = [p for p in info.get('query', {}).get('pages', {}).values() if p.get('length', 0) >= 10000 and 'redirect' not in p]
            for p in big:
                if len(recs) >= n or p['title'] in seen or BADT.search(p['title']):
                    continue
                r = json.loads(get(api + '?' + urllib.parse.urlencode(dict(action='query', prop='revisions', pageids=p['pageid'], rvdir='newer', rvlimit=1, rvprop='timestamp', format='json'))) or '{}')
                ts = list(r.get('query', {}).get('pages', {}).values())[0].get('revisions', [{}])[0].get('timestamp', '9999')
                time.sleep(0.5)
                if ts >= '2018-01-01':
                    continue
                url, h = rest_html('en.wikipedia.org', p['title'], {}); time.sleep(float(os.environ.get('DELAY', 6)))
                tx = wiki_text(h or '')
                if len(tx) >= 4000 and digit_share(tx) <= 0.15:
                    seen.add(p['title'])
                    recs.append(dict(id=f'en_wiki_old:{p["title"]}', domain='en_wiki_old', sub='en', source='en.wikipedia article created before 2018 (current text)',
                                     url=url.replace('/api/rest_v1/page/html/', '/wiki/'), created=ts[:10], license='CC BY-SA 4.0', text=cut(p['title'] + '\n\n' + tx)))
        print('progress en_wiki_old', len(recs), flush=True); save('en_wiki_old', recs)
    save('en_wiki_old', recs)


# ------------------------------------------------------------------ StackExchange
def h2t(s):
    s = re.sub(r'<pre><code>(.*?)</code></pre>', lambda m: '\n' + m.group(1) + '\n', s, flags=re.S)
    s = re.sub(r'<br\s*/?>|</p>|</li>|</h\d>', '\n', s); s = re.sub(r'<li>', '- ', s); s = re.sub(r'<[^>]+>', '', s)
    return re.sub(r'\n{3,}', '\n\n', html.unescape(s)).strip()
def se_site(site, cap, domain, since, minscore=2):
    base = 'https://api.stackexchange.com/2.3'; ts0 = calendar.timegm(time.strptime(since, '%Y-%m-%d')); qs, page = [], 1
    while len(qs) < cap * 2 and page <= 6:
        d = json.loads(get(f'{base}/questions?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', fromdate=ts0, pagesize=100, page=page))) or '{}')
        qs += [q for q in d.get('items', []) if q['score'] >= minscore and q.get('answer_count', 0) > 0 and f'se:{site}:{q["question_id"]}' not in EXCLUDE]
        page += 1; time.sleep(1.5)
        if d.get('backoff'): time.sleep(d['backoff'] + 1)
        if not d.get('has_more'): break
    recs = []
    for i in range(0, len(qs), 100):
        ids = ';'.join(str(q['question_id']) for q in qs[i:i + 100])
        d = json.loads(get(f'{base}/questions/{ids}/answers?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', pagesize=100))) or '{}')
        best = {}
        for a in d.get('items', []):
            if a['score'] >= 1 and (a['question_id'] not in best or a['score'] > best[a['question_id']]['score']):
                best[a['question_id']] = a
        for q in qs[i:i + 100]:
            a = best.get(q['question_id'])
            if not a or len(recs) >= cap:
                continue
            tx = html.unescape(q['title']) + '\n\n' + h2t(q['body']) + '\n\nAnswer:\n' + h2t(a['body'])
            if len(tx.encode()) >= 1500:
                recs.append(dict(id=f'{domain}:{site}:{q["question_id"]}', domain=domain, sub=site, source=f'{site} StackExchange', url=q['link'],
                                 created=time.strftime('%Y-%m-%d', time.gmtime(q['creation_date'])), license='CC BY-SA 4.0', text=cut(tx)))
        time.sleep(1.5)
        if d.get('backoff'): time.sleep(d['backoff'] + 1)
    print('se', site, len(recs), flush=True)
    return recs
def se():
    save('se_math', se_site('math', 170, 'se_math', '2026-06-01', 3) + se_site('mathoverflow.net', 90, 'se_math', '2026-03-01', 2))
    sci = []
    for s in ('physics', 'stats', 'cs', 'cstheory', 'chemistry', 'biology'):
        sci += se_site(s, 50, 'se_sci', '2026-06-01', 2)
    save('se_sci', sci)


# ------------------------------------------------------------------ code
EXT = {'Python': ('.py',), 'TypeScript': ('.ts',), 'JavaScript': ('.js',), 'Go': ('.go',), 'Rust': ('.rs',), 'Java': ('.java',), 'C++': ('.cpp', '.cc', '.hpp'), 'C': ('.c', '.h')}
BADP = re.compile(r'(^|/)(test|tests|__tests__|spec|vendor|node_modules|dist|build|third_party|generated|examples?|migrations|docs?)(/|$)|\.min\.|_pb2|\.d\.ts$|test_|_test\.|\.spec\.|\.config\.', re.I)
def code(per=40):
    recs = []
    for lang, exts in EXT.items():
        items = []
        for lic in ('mit', 'apache-2.0', 'bsd-3-clause'):
            q = f'created:2026-10-01..2026-12-19 fork:false stars:>=10 size:<20000 language:"{lang}" license:{lic}'
            d = json.loads(get('https://api.github.com/search/repositories?' + urllib.parse.urlencode(dict(q=q, sort='stars', order='desc', per_page=50)),
                               hdr={'Accept': 'application/vnd.github+json'}) or '{}')
            items += d.get('items', []); time.sleep(7)
        got = 0
        for repo in sorted({r['full_name']: r for r in items}.values(), key=lambda r: -r['stargazers_count']):
            if got >= per:
                break
            if any(e.startswith(f'code:{repo["full_name"]}:') for e in ()) or f'repo:{repo["full_name"]}' in EXCLUDE:
                continue
            blob = get(f'https://codeload.github.com/{repo["full_name"]}/zip/refs/heads/{repo["default_branch"]}', binary=True, timeout=180); time.sleep(1)
            if not blob:
                continue
            try:
                z = zipfile.ZipFile(io.BytesIO(blob))
            except Exception:
                continue
            files = [i for i in z.infolist() if not i.is_dir() and i.filename.endswith(exts) and 3000 <= i.file_size <= 60000
                     and not BADP.search(i.filename.split('/', 1)[-1])]
            k = 0
            for f in sorted(files, key=lambda i: -i.file_size):
                if k >= 2 or got >= per:
                    break
                tx = z.read(f).decode('utf-8', 'replace')
                ls = tx.split('\n')
                if len(ls) < 60 or max(len(l) for l in ls) > 300 or tx.count('\ufffd') > 5:
                    continue
                path = f.filename.split('/', 1)[-1]; c = '# ' if lang == 'Python' else '// '
                recs.append(dict(id=f'code:{repo["full_name"]}:{path}', domain='code', sub=lang, source=f'github {lang}', url=f'{repo["html_url"]}/blob/{repo["default_branch"]}/{path}',
                                 created=repo['created_at'][:10], license=(repo.get('license') or {}).get('spdx_id', '?'), text=cut(c + path + '\n' + tx)))
                k += 1; got += 1
        print('code', lang, got, flush=True)
    save('code', recs)




# ================================================================== world_v1 additions (2026-12-21)
import email.utils
SINCE = os.environ.get('SINCE', '2026-11-01'); SINCE_OLD = os.environ.get('SINCE_OLD', '2026-10-01'); UNTIL = os.environ.get('UNTIL', '2026-12-21')
SCALE = float(os.environ.get('SCALE', 1))
def S(n):
    return max(2, int(n * SCALE))
def jget(url, **kw):
    try:
        return json.loads(get(url, **kw) or '{}')
    except Exception:
        return {}
def nbytes(t):
    return len(t.encode('utf-8'))


# ---- arXiv, more sets
def arxiv_world():
    spec = [('math', 'arxiv_math', 500), ('cs', 'arxiv_cs', 500), ('physics', 'arxiv_phys', 500), ('stat', 'arxiv_stat', 250),
            ('q-bio', 'arxiv_qbio', 200), ('eess', 'arxiv_eess', 250), ('econ', 'arxiv_econfin', 120), ('q-fin', 'arxiv_econfin', 130)]
    doms, seen = collections.defaultdict(list), set()
    for setname, dom, n in spec:
        n = S(n)
        meta = [r for r in oai(setname, SINCE, UNTIL, 12000 if SCALE >= 1 else 1000) if LIC_OK.search(r['license'] or '')]
        print(dom, setname, 'cc-licensed candidates', len(meta), flush=True)
        per_cat, got = collections.Counter(), 0
        for r in sorted(meta, key=lambda r: r['id'], reverse=True):
            if got >= n:
                break
            prim = r['cats'].split()[0]
            if r['id'] in seen or f'arxiv:{r["id"]}' in EXCLUDE or per_cat[prim] >= max(6, n // 10) or r['created'] < SINCE:
                continue
            blob = get(f'https://export.arxiv.org/e-print/{r["id"]}', binary=True, timeout=180); time.sleep(3.5)
            src = main_tex(blob) if blob else None
            if not src:
                continue
            body = strip_tex(src)
            if nbytes(body) < 8000 or body.count('\\') / max(1, len(body)) > 0.08:
                continue
            per_cat[prim] += 1; got += 1; seen.add(r['id'])
            doms[dom].append(dict(id=f'{dom}:{r["id"]}', domain=dom, sub=prim, source=f'arXiv {prim} (LaTeX body)', url=f'https://arxiv.org/abs/{r["id"]}',
                                  created=r['created'], license=r['license'], text=cut(r['title'] + '\n\n' + body)))
            if got % 25 == 0:
                print('progress', dom, setname, got, flush=True); save(dom, doms[dom])
        save(dom, doms[dom])


# ---- StackExchange, 60 sites in six groups (anonymous quota: 300 requests a day for one address)
SE_GROUPS = {
    'se_math': [('math', 400, 3), ('mathoverflow.net', 150, 2)],
    'se_sci': [(s, 70, 2) for s in ('physics', 'stats', 'cs', 'cstheory', 'chemistry', 'biology', 'astronomy', 'earthscience', 'datascience', 'ai', 'quantumcomputing')],
    'se_tech': [('stackoverflow', 300, 2)] + [(s, 55, 2) for s in ('serverfault', 'superuser', 'unix', 'dba', 'security', 'softwareengineering', 'codereview', 'tex',
                                                                    'askubuntu', 'networkengineering', 'devops', 'electronics')],
    'se_human': [(s, 55, 2) for s in ('history', 'philosophy', 'linguistics', 'english', 'literature', 'law', 'politics', 'economics', 'skeptics', 'academia', 'writing', 'music')],
    'se_life': [(s, 45, 2) for s in ('cooking', 'travel', 'diy', 'money', 'workplace', 'parenting', 'interpersonal', 'fitness', 'gardening', 'mechanics', 'pets',
                                    'outdoors', 'bicycles', 'photo')],
    'se_reason': [(s, 60, 2) for s in ('puzzling', 'worldbuilding', 'rpg', 'scifi', 'chess', 'boardgames')]}
def se_site2(site, cap, domain, since, minscore):
    base = 'https://api.stackexchange.com/2.3'; ts0 = calendar.timegm(time.strptime(since, '%Y-%m-%d')); qs, page, quota = [], 1, 999
    while len(qs) < cap * 1.6 and page <= max(2, cap // 60):
        d = jget(f'{base}/questions?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', fromdate=ts0, pagesize=100, page=page)))
        quota = d.get('quota_remaining', quota)
        qs += [q for q in d.get('items', []) if q['score'] >= minscore and q.get('answer_count', 0) > 0 and f'se:{site}:{q["question_id"]}' not in EXCLUDE]
        page += 1; time.sleep(2 + d.get('backoff', 0))
        if not d.get('has_more') or quota < 8:
            break
    recs = []
    for i in range(0, len(qs), 100):
        if quota < 8 or len(recs) >= cap:
            break
        ids = ';'.join(str(q['question_id']) for q in qs[i:i + 100])
        d = jget(f'{base}/questions/{ids}/answers?' + urllib.parse.urlencode(dict(order='desc', sort='votes', site=site, filter='withbody', pagesize=100)))
        quota = d.get('quota_remaining', quota); best = {}
        for a in d.get('items', []):
            if a['score'] >= 1 and (a['question_id'] not in best or a['score'] > best[a['question_id']]['score']):
                best[a['question_id']] = a
        for q in qs[i:i + 100]:
            a = best.get(q['question_id'])
            if not a or len(recs) >= cap:
                continue
            tx = html.unescape(q['title']) + '\n\n' + h2t(q['body']) + '\n\nAnswer:\n' + h2t(a['body'])
            if nbytes(tx) >= 1500:
                recs.append(dict(id=f'{domain}:{site}:{q["question_id"]}', domain=domain, sub=site, source=f'{site} StackExchange', url=q['link'],
                                 created=time.strftime('%Y-%m-%d', time.gmtime(q['creation_date'])), license='CC BY-SA 4.0', text=cut(tx)))
        time.sleep(2 + d.get('backoff', 0))
    print('se', site, len(recs), 'quota left', quota, flush=True)
    return recs, quota
def se_world():
    for dom, sites in SE_GROUPS.items():
        recs = []
        for site, cap, ms in sites:
            r, quota = se_site2(site, S(cap), dom, SINCE_OLD, ms); recs += r; save(dom, recs)
            if quota < 8:
                print('SE QUOTA EXHAUSTED at', dom, site, '- rerun this part tomorrow for the remaining sites', flush=True); return


def se_fill():
    """Second pass for sites that got far fewer documents than their target: question score >= 1 instead of 2 or 3; merged into the saved files."""
    for dom, sites in SE_GROUPS.items():
        p = f'{OUT}/{dom}.jsonl'; recs = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
        have = collections.Counter(r['sub'] for r in recs); ids = {r['id'] for r in recs}
        for site, cap, ms in sites:
            cap = S(cap)
            if have[site] >= 0.7 * cap or ms <= 1:
                continue
            r, quota = se_site2(site, cap, dom, SINCE_OLD, 1)
            new = [x for x in r if x['id'] not in ids][:cap - have[site]]
            recs += new; ids |= {x['id'] for x in new}; save(dom, recs)
            print('se_fill', site, 'had', have[site], 'added', len(new), flush=True)
            if quota < 8:
                print('SE QUOTA EXHAUSTED in se_fill at', dom, site, flush=True); return


# ---- GitHub code, 16 languages
EXT2 = {'Python': (('.py',), '# '), 'TypeScript': (('.ts', '.tsx'), '// '), 'JavaScript': (('.js', '.jsx'), '// '), 'Go': (('.go',), '// '), 'Rust': (('.rs',), '// '),
        'Java': (('.java',), '// '), 'C++': (('.cpp', '.cc', '.hpp'), '// '), 'C': (('.c', '.h'), '// '), 'C#': (('.cs',), '// '), 'Ruby': (('.rb',), '# '),
        'Swift': (('.swift',), '// '), 'Kotlin': (('.kt',), '// '), 'PHP': (('.php',), '// '), 'Shell': (('.sh',), '# '), 'Scala': (('.scala',), '// '), 'Lean': (('.lean',), '-- ')}
def code_world(per=130):
    recs, per = [], S(per)
    for lang, (exts, c) in EXT2.items():
        items, stars = [], (3 if lang in ('Scala', 'Lean', 'Shell', 'PHP', 'Ruby', 'Swift', 'Kotlin', 'C#') else 10)
        for lic in ('mit', 'apache-2.0', 'bsd-3-clause'):
            q = f'created:{SINCE_OLD}..{UNTIL} fork:false stars:>={stars} size:<20000 language:"{lang}" license:{lic}'
            d = jget('https://api.github.com/search/repositories?' + urllib.parse.urlencode(dict(q=q, sort='stars', order='desc', per_page=60 if SCALE >= 1 else 5)),
                     hdr={'Accept': 'application/vnd.github+json'})
            items += d.get('items', []); time.sleep(8)
        got = 0
        for repo in sorted({r['full_name']: r for r in items}.values(), key=lambda r: -r['stargazers_count']):
            if got >= per:
                break
            if f'repo:{repo["full_name"]}' in EXCLUDE:
                continue
            blob = get(f'https://codeload.github.com/{repo["full_name"]}/zip/refs/heads/{repo["default_branch"]}', binary=True, timeout=180, tries=2); time.sleep(1)
            try:
                z = zipfile.ZipFile(io.BytesIO(blob))
            except Exception:
                continue
            files = [i for i in z.infolist() if not i.is_dir() and i.filename.endswith(exts) and 3000 <= i.file_size <= 60000
                     and not BADP.search(i.filename.split('/', 1)[-1])]
            k = 0
            for f in sorted(files, key=lambda i: -i.file_size):
                if k >= 2 or got >= per:
                    break
                tx = z.read(f).decode('utf-8', 'replace'); ls = tx.split('\n')
                if len(ls) < 60 or max(len(l) for l in ls) > 300 or tx.count('\ufffd') > 5:
                    continue
                path = f.filename.split('/', 1)[-1]
                recs.append(dict(id=f'code:{repo["full_name"]}:{path}', domain='code', sub=lang, source=f'github {lang}', url=f'{repo["html_url"]}/blob/{repo["default_branch"]}/{path}',
                                 created=repo['created_at'][:10], license=(repo.get('license') or {}).get('spdx_id', '?'), text=cut(c + path + '\n' + tx)))
                k += 1; got += 1
        print('code', lang, got, flush=True); save('code', recs)


# ---- Europe PMC open-access full text
def jats_text(x):
    m = re.search(r'<body[^>]*>(.*)</body>', x, flags=re.S)
    if not m:
        return ''
    b = m.group(1)
    for tag in ('table-wrap', 'fig', 'supplementary-material', 'ref-list', 'fn-group', 'ack', 'boxed-text', 'media', 'table-wrap-foot'):
        b = re.sub(rf'<{tag}[ >].*?</{tag}>', '', b, flags=re.S)
    b = re.sub(r'<(disp-formula|inline-formula)[ >].*?</\1>', ' [formula] ', b, flags=re.S)
    b = re.sub(r'<xref[^>]*>.*?</xref>', '', b, flags=re.S)
    b = re.sub(r'<title[^>]*>(.*?)</title>', lambda m: '\n\n== ' + re.sub(r'<[^>]+>', '', m.group(1)).strip() + ' ==\n\n', b, flags=re.S)
    b = re.sub(r'</p>', '\n\n', b); b = re.sub(r'<[^>]+>', '', b); b = html.unescape(b)
    b = re.sub(r'[\[(]\s*([,;–-]\s*)*[\])]', '', b); b = re.sub(r'[ \t]+', ' ', b); b = re.sub(r' +([,.;:])', r'\1', b)
    b = '\n'.join(l.strip() for l in b.split('\n'))
    return re.sub(r'\n{3,}', '\n\n', b).strip()
def pmc(n=700):
    n = S(int(os.environ.get('N_PMC', n))); base = 'https://www.ebi.ac.uk/europepmc/webservices/rest'; cur, cand = '*', []
    q = f'OPEN_ACCESS:y AND HAS_FT:y AND FIRST_PDATE:[{SINCE} TO {UNTIL}] AND (LICENSE:"cc by" OR LICENSE:"cc0") AND PUB_TYPE:"research-article"'
    while len(cand) < n * 8:
        d = jget(f'{base}/search?' + urllib.parse.urlencode(dict(query=q, format='json', pageSize=1000 if SCALE >= 1 else 50, cursorMark=cur, resultType='lite')))
        rs = d.get('resultList', {}).get('result', [])
        cand += [r for r in rs if r.get('pmcid')]
        nxt = d.get('nextCursorMark')
        print('pmc candidates', len(cand), flush=True)
        if not rs or not nxt or nxt == cur:
            break
        cur = nxt; time.sleep(1)
    recs, per_j = [], collections.Counter()
    for r in cand:
        if len(recs) >= n:
            break
        j = r.get('journalTitle') or '?'
        if per_j[j] >= 4 or f'pmc:{r["pmcid"]}' in EXCLUDE or (r.get('firstPublicationDate') or '0') < SINCE:
            continue
        # 12-21: Europe PMC's fullTextXML failed on ~40 % of calls (each failure cost a 20 s back-off); the same JATS comes from NCBI
        x = get('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&rettype=xml&id=' + r['pmcid'][3:], tries=2); time.sleep(0.45)
        tx = jats_text(x or '')
        if nbytes(tx) < 8000 or digit_share(tx) > 0.12:
            continue
        per_j[j] += 1
        recs.append(dict(id=f'med_bio:{r["pmcid"]}', domain='med_bio', sub=j[:60], source='Europe PMC open-access article (body text)',
                         url=f'https://europepmc.org/article/PMC/{r["pmcid"]}', created=r['firstPublicationDate'], license='CC BY / CC0 (Europe PMC licence filter)',
                         text=cut((r.get('title') or '') + '\n\n' + tx)))
        if len(recs) % 25 == 0:
            print('progress med_bio', len(recs), flush=True); save(os.environ.get('PMC_OUT', 'med_bio'), recs)
    save(os.environ.get('PMC_OUT', 'med_bio'), recs)


# ---- US Federal Register (public domain)
def fedreg(n=600):
    n = S(n); recs = []
    for typ, share in (('RULE', 0.3), ('PRORULE', 0.25), ('NOTICE', 0.35), ('PRESDOCU', 0.1)):
        q = [('per_page', 1000 if SCALE >= 1 else 40), ('order', 'newest'), ('conditions[publication_date][gte]', SINCE), ('conditions[type][]', typ)] + \
            [('fields[]', f) for f in ('document_number', 'title', 'raw_text_url', 'publication_date', 'type', 'agency_names', 'page_length', 'html_url')]
        d = jget('https://www.federalregister.gov/api/v1/documents.json?' + urllib.parse.urlencode(q)); per_a, got = collections.Counter(), 0
        for r in d.get('results', []):
            if got >= int(n * share) + 1:
                break
            ag = (r.get('agency_names') or ['?'])[0]
            if (r.get('page_length') or 0) < 3 or per_a[ag] >= max(4, int(n * share) // 12) or not r.get('raw_text_url'):
                continue
            x = get(r['raw_text_url'], tries=3); time.sleep(2)
            tx = html.unescape(re.sub(r'<[^>]+>', '', x or ''))
            tx = '\n'.join(l.rstrip() for l in tx.split('\n') if not re.match(r'^\s*(\[\[Page \d+\]\]|\[Federal Register|\[Rules and Regulations\]|\[Proposed Rules\]|\[Notices\]|\[Presidential Documents\]|\[Pages? \d|\[FR Doc|From the Federal Register Online)', l))
            tx = re.sub(r'\n{3,}', '\n\n', tx).strip()
            if nbytes(tx) < 6000 or digit_share(tx) > 0.15:
                continue
            per_a[ag] += 1; got += 1
            recs.append(dict(id=f'gov_legal:{r["document_number"]}', domain='gov_legal', sub=typ, source=f'US Federal Register {typ} ({ag})', url=r.get('html_url'),
                             created=r['publication_date'], license='public domain (US government work)', text=cut(tx)))
        print('fedreg', typ, got, flush=True); save('gov_legal', recs)


# ---- Hacker News threads (Algolia API)
def hn_render(item):
    hh = lambda t: h2t(re.sub(r'<p>', '\n\n', re.sub(r'<a href="([^"]+)"[^>]*>.*?</a>', r'\1', t, flags=re.S)))
    out = [item.get('title') or '']
    if item.get('text'):
        out.append(hh(item['text']))
    def walk(c, depth):
        if c.get('text'):
            out.append(('  ' * depth) + '- ' + hh(c['text']).replace('\n', '\n' + '  ' * depth + '  '))
        if depth < 3:
            for ch in c.get('children') or []:
                walk(ch, depth + 1)
    for c in item.get('children') or []:
        walk(c, 0)
    return '\n\n'.join(out)
def hn(n=700):
    n = S(n); t0 = calendar.timegm(time.strptime(SINCE, '%Y-%m-%d')); t1 = calendar.timegm(time.strptime(UNTIL, '%Y-%m-%d')); hits = []
    for w in range(t0, t1, 7 * 86400):
        for page in range(3 if SCALE >= 1 else 1):
            d = jget('https://hn.algolia.com/api/v1/search_by_date?' + urllib.parse.urlencode(dict(tags='story', hitsPerPage=100, page=page,
                     numericFilters=f'created_at_i>={w},created_at_i<{w + 7 * 86400},points>=120,num_comments>=60')))
            hits += d.get('hits', []); time.sleep(0.6)
            if len(d.get('hits', [])) < 100:
                break
    print('hn candidates', len(hits), flush=True); recs = []
    for h in sorted(hits, key=lambda h: -(h.get('points') or 0)):
        if len(recs) >= n:
            break
        it = jget(f'https://hn.algolia.com/api/v1/items/{h["objectID"]}', tries=2); time.sleep(0.5)
        tx = hn_render(it) if it else ''
        if nbytes(tx) < 6000:
            continue
        recs.append(dict(id=f'discussion:hn:{h["objectID"]}', domain='discussion', sub='hn', source='Hacker News thread (story + nested comments, no user names)',
                         url=f'https://news.ycombinator.com/item?id={h["objectID"]}', created=(h.get('created_at') or '')[:10],
                         license='user content, internal evaluation only (not redistributed)', text=cut(tx)))
        if len(recs) % 50 == 0:
            print('progress discussion', len(recs), flush=True); save('discussion', recs)
    save('discussion', recs)


# ---- news and analysis feeds
def feed_items(x):
    out = []
    for e in re.findall(r'<(?:item|entry)[ >].*?</(?:item|entry)>', x or '', flags=re.S):
        g = lambda pat: (re.search(pat, e, flags=re.S) or [None, ''])[1]
        body = g(r'<content:encoded>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</content:encoded>') or g(r'<content[^>]*>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</content>')
        if '&lt;p' in body[:4000]:
            body = html.unescape(body)
        title = html.unescape(re.sub(r'<!\[CDATA\[|\]\]>|<[^>]+>', '', g(r'<title[^>]*>(.*?)</title>'))).strip()
        link = g(r'<link[^>]*rel="alternate"[^>]*href="([^"]+)"') or g(r'<link[^>]*href="([^"]+)"') or g(r'<link>\s*(.*?)\s*</link>')
        date = g(r'<published>(.*?)</published>') or g(r'<pubDate>(.*?)</pubDate>') or g(r'<updated>(.*?)</updated>')
        try:
            day = date[:10] if re.match(r'\d{4}-\d\d-\d\d', date) else email.utils.parsedate_to_datetime(date).strftime('%Y-%m-%d')
        except Exception:
            day = ''
        out.append((title, link.strip(), day, body))
    return out
def clean_article(body):
    body = re.sub(r'<(figure|script|style|iframe|aside|table)[ >].*?</\1>', '', body, flags=re.S)
    t = h2t(re.sub(r'</h\d>', '\n\n', body))
    t = '\n'.join(l.strip() for l in t.split('\n') if not re.match(r'^(The post .* appeared first on|This article is republished from|Read more:|延伸閱讀|延伸阅读|作者 \(|.{0,80} does not work for, consult, own shares in)', l.strip()) and '經授權使用' not in l and '经授权使用' not in l)
    return re.sub(r'\n{3,}', '\n\n', t).strip()
def news():
    doms, seen = collections.defaultdict(list), set()
    def take(dom, sub, src, lic, items, minb=3000):
        k = 0
        for title, link, day, body in items:
            if not link or link in seen or not day or day < SINCE:
                continue
            tx = clean_article(body)
            if nbytes(tx) < minb:
                continue
            seen.add(link); k += 1
            doms[dom].append(dict(id=f'{dom}:{link}', domain=dom, sub=sub, source=src, url=link, created=day, license=lic, text=cut(title + '\n\n' + tx)))
        return k
    eds = ('us', 'uk', 'au', 'ca', 'global', 'africa') if SCALE >= 1 else ('us',)
    topics = ('', 'arts', 'business', 'economy', 'education', 'environment', 'health', 'politics', 'science', 'technology', 'ethics', 'world', 'cities', 'society') if SCALE >= 1 else ('', 'health')
    for ed in eds:
        for tp in topics:
            x = get(f'https://theconversation.com/{ed}/{tp + "/" if tp else ""}articles.atom', tries=2); time.sleep(2)
            k = take('news_en', f'conversation-{tp or "front"}', 'The Conversation', 'CC BY-ND 4.0', feed_items(x))
            print('conversation', ed, tp, k, flush=True)
        save('news_en', doms['news_en'])
    for host, dom, sub, src, lic, pages in (('globalvoices.org', 'news_en', 'globalvoices', 'Global Voices', 'CC BY 3.0', 40),
                                            ('zh.globalvoices.org', 'news_zh', 'globalvoices-zh', 'Global Voices 中文', 'CC BY 3.0', 60),
                                            ('www.nasa.gov', 'sci_news', 'nasa', 'NASA news', 'public domain (US government work)', 60)):
        for p in range(1, (pages if SCALE >= 1 else 2) + 1):
            its = feed_items(get(f'https://{host}/feed/?paged={p}', tries=2)); time.sleep(2)
            k = take(dom, sub, src, lic, its, 1500 if dom == 'news_zh' else 3000)
            print(host, 'page', p, 'items', len(its), 'kept', k, flush=True)
            if not its or all(d and d < SINCE for _, _, d, _ in its):
                break
        save(dom, doms[dom])


N = lambda k, d: S(int(os.environ.get(k, d)))
if 'arxiv' in PARTS: arxiv_world()
if 'se' in PARTS: se_world()
if 'se_fill' in PARTS: se_fill()
if 'code' in PARTS: code_world()
if 'pmc' in PARTS: pmc()
if 'fedreg' in PARTS: fedreg()
if 'hn' in PARTS: hn()
if 'news' in PARTS: news()
if 'wiki_en' in PARTS: wiki_new('en', N('N_EN', 600), 10000, 4000, 'en_wiki', os.environ.get('WIKI_SINCE', '2026-11-21'))
if 'wiki_zh' in PARTS: wiki_new('zh', N('N_ZH', 400), 6000, 1500, 'zh_wiki', os.environ.get('WIKI_SINCE', '2026-11-21'))
if 'wiki_old' in PARTS: wiki_old(N('N_OLD', 150))
print('FETCH_DONE', PARTS, flush=True)
