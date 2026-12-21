# Shared code for the revision experiments. Feature, tier and threshold code is copied
# unchanged from code/01_main_experiment.ipynb (Cells 5, 6, 8, 9) and 03/04 add-on cells.
import os, re, math, time, urllib.parse
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

# WORK: folder for data, caches and results. On Colab point it at Google Drive, e.g.
# os.environ['WORK'] = '/content/drive/MyDrive/ICACS_inline/revision'
WORK = os.environ.get('WORK', os.path.abspath('work'))
DATA = os.path.join(WORK, '.cache', 'data')
RESULTS = os.path.join(WORK, 'results')
os.makedirs(DATA, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
FPR_TARGETS = [0.001, 0.01]
SEEDS = [42, 1, 2]

# ---------------------------------------------------------------- CSIC parsing (Cell 5)
REQ_LINE = re.compile(r'^(GET|POST|PUT|DELETE|HEAD)\s+(\S+)\s+HTTP/1\.[01]$')
def parse_csic(path, label):
    recs = []
    with open(path, 'r', encoding='latin-1') as f:
        lines = f.read().split('\n')
    i, n = 0, len(lines)
    while i < n:
        m = REQ_LINE.match(lines[i].strip())
        if not m:
            i += 1; continue
        method, url = m.group(1), m.group(2)
        headers, j = {}, i + 1
        while j < n and lines[j].strip() != '':
            if ':' in lines[j]:
                k, v = lines[j].split(':', 1); headers[k.strip().lower()] = v.strip()
            j += 1
        body = ''
        if int(headers.get('content-length', 0) or 0) > 0:
            k = j + 1
            while k < n and lines[k].strip() == '': k += 1
            if k < n: body, j = lines[k], k
        recs.append({'method': method, 'url': url, 'body': body, 'n_headers': len(headers), 'label': label})
        i = j + 1
    return recs

# ---------------------------------------------------------------- ECML/PKDD 2007 parsing
# Blocks: "Start - Id: N / class: C / request line / headers / blank / body or null / End - Id: N".
# Attacks sit in the query, the body and the Cookie header, so the cookie value is appended
# to the body; the feature code itself is unchanged.
ECML_REQ = re.compile(r'^([A-Z]+)\s+(\S.*?)\s+HTTP/\d\.\d\s*$')
def parse_ecml(path):
    txt = open(path, 'r', encoding='latin-1').read()
    recs = []
    for blk in re.split(r'\nEnd - Id: \d+\n?', txt):
        mc = re.search(r'^class: (\S+)', blk, re.M)
        if not mc: continue
        lines = blk.split('\n')
        k = next(i for i, l in enumerate(lines) if l.startswith('class:')) + 1
        m = ECML_REQ.match(lines[k].strip())
        if not m: continue
        method, url = m.group(1), m.group(2).replace(' ', '+')
        headers, j = {}, k + 1
        while j < len(lines) and lines[j].strip() != '':
            if ':' in lines[j]:
                a, b = lines[j].split(':', 1); headers[a.strip().lower()] = b.strip()
            j += 1
        body = '\n'.join(l for l in lines[j + 1:] if l.strip() != '').strip()
        if body == 'null': body = ''
        ck = headers.get('cookie', '')
        if ck: body = (body + '&' if body else '') + ck
        recs.append({'method': method, 'url': url, 'body': body, 'n_headers': len(headers),
                     'label': int(mc.group(1) != 'Valid'), 'cls': mc.group(1)})
    return recs

# ---------------------------------------------------------------- features (Cell 6, unchanged)
SPECIALS = "%'\"<>;()=&/\\.-+ "
SQL_KW  = ['select','union','drop','insert','update','delete','from','where','or 1','--',';--','exec','waitfor']
XSS_KW  = ['<script','javascript:','onerror','onload','alert(','<img','<iframe','document.cookie']
TRAV_KW = ['../','..\\','/etc/','c:\\','%2e%2e','/bin/']
def entropy(s):
    if not s: return 0.0
    counts = {}
    for ch in s: counts[ch] = counts.get(ch, 0) + 1
    n = len(s)
    return -sum((v/n) * math.log2(v/n) for v in counts.values())
def feats_cheap(r):
    url, body = r['url'], r['body']
    path, q = (url.split('?', 1) + [''])[:2]
    raw = q + '&' + body
    d = {'is_post': float(r['method'] == 'POST'), 'is_put': float(r['method'] == 'PUT'),
         'len_path': len(path), 'len_query': len(q), 'len_body': len(body),
         'n_params': raw.count('='), 'n_amp': raw.count('&'),
         'n_headers': r['n_headers'], 'has_body': float(bool(body)),
         'depth_path': path.count('/'), 'ent_raw': entropy(raw),
         'digit_ratio': sum(c.isdigit() for c in raw) / (len(raw) + 1),
         'alpha_ratio': sum(c.isalpha() for c in raw) / (len(raw) + 1),
         'nonascii': sum(ord(c) > 127 for c in raw),
         'max_param_len': max([len(p) for p in raw.split('&')] + [0])}
    for ch in SPECIALS: d['c_' + str(ord(ch))] = raw.count(ch)
    return d
def feats_expensive(r):
    url, body = r['url'], r['body']
    q = url.split('?', 1)[1] if '?' in url else ''
    raw = q + '&' + body
    dec1 = urllib.parse.unquote_plus(raw); dec2 = urllib.parse.unquote_plus(dec1); low = dec2.lower()
    return {'dec_gain': len(raw) - len(dec1), 'double_dec_gain': len(dec1) - len(dec2),
            'n_sql': sum(low.count(k) for k in SQL_KW), 'n_xss': sum(low.count(k) for k in XSS_KW),
            'n_trav': sum(low.count(k) for k in TRAV_KW),
            'has_quote_dec': float("'" in dec2 or '"' in dec2), 'has_angle_dec': float('<' in dec2 or '>' in dec2),
            'has_null': float('\x00' in dec2), 'ent_dec': entropy(dec2), 'n_space_dec': dec2.count(' '),
            'rx_sqli': float(bool(re.search(r"(\bor\b|\band\b)\s+\d+\s*=\s*\d+", low))),
            'rx_cmd': float(bool(re.search(r"[;|`]\s*(cat|ls|wget|curl|nc)\b", low)))}
def payload_text(r):
    q = r['url'].split('?', 1)[1] if '?' in r['url'] else ''
    return urllib.parse.unquote_plus(q) + ' ' + urllib.parse.unquote_plus(r['body'])
EXP_COLS = ['dec_gain','double_dec_gain','n_sql','n_xss','n_trav','has_quote_dec',
            'has_angle_dec','has_null','ent_dec','n_space_dec','rx_sqli','rx_cmd']

def build(df):
    recs = df.to_dict('records')
    F = pd.concat([pd.DataFrame([feats_cheap(r) for r in recs]),
                   pd.DataFrame([feats_expensive(r) for r in recs])], axis=1)
    cheap = [c for c in F.columns if c not in EXP_COLS]
    texts = [payload_text(r) for r in recs]
    key = (df.method + ' ' + df.url + ' ' + df.body).values
    return recs, F, cheap, list(F.columns), texts, key

# ---------------------------------------------------------------- tiers (Cell 8, full mode)
TIERS = [
    dict(name='LR',       kind='lr',    featset='cheap', params={}),
    dict(name='DT',       kind='dt',    featset='cheap', params=dict(max_depth=4)),
    dict(name='GBDT-S',   kind='lgb',   featset='cheap', params=dict(n_estimators=50,  num_leaves=8,   learning_rate=0.2)),
    dict(name='GBDT-M',   kind='lgb',   featset='cheap', params=dict(n_estimators=200, num_leaves=31,  learning_rate=0.1)),
    dict(name='GBDT-M+',  kind='lgb',   featset='full',  params=dict(n_estimators=200, num_leaves=31,  learning_rate=0.1)),
    dict(name='GBDT-L',   kind='lgb',   featset='cheap', params=dict(n_estimators=800, num_leaves=127, learning_rate=0.05)),
    dict(name='TFIDF-LR', kind='tfidf', featset='text',  params=dict(max_features=20000, ngram_range=(2, 4), min_df=5)),
]

def node_visits_lgb(model, X):
    leaf = np.atleast_2d(model.predict(X, pred_leaf=True))
    dump = model.booster_.dump_model()
    dms = []
    for tree in dump['tree_info']:
        dm, stack = {}, [(tree['tree_structure'], 0)]
        while stack:
            nd, d = stack.pop()
            if 'leaf_index' in nd: dm[nd['leaf_index']] = d
            else: stack += [(nd['left_child'], d + 1), (nd['right_child'], d + 1)]
        dms.append(dm)
    step = max(1, len(leaf) // 500)
    return float(np.mean([sum(dms[t].get(int(leaf[i, t]), 0) for t in range(leaf.shape[1]))
                          for i in range(0, len(leaf), step)]))

def fit_tier(t, D, tr, va, te, seed, sw=None, extra=None, return_model=False):
    """Same fitting as 03/04 add-on cells. sw: optional sample weights. extra: optional extra index set to score."""
    F, cheap, full, texts, y = D['F'], D['cheap'], D['full'], D['texts'], D['y']
    sets = [va, te] + ([extra] if extra is not None else [])
    if t['featset'] == 'text':
        vec = TfidfVectorizer(analyzer='char_wb', lowercase=True, **t['params'])
        clf = LogisticRegression(max_iter=3000, C=10).fit(vec.fit_transform([texts[i] for i in tr]), y[tr], sample_weight=sw)
        out = [clf.predict_proba(vec.transform([texts[i] for i in s]))[:, 1] for s in sets]
        model = (vec, clf); nv = 0.0
    else:
        cols = cheap if t['featset'] == 'cheap' else full
        Xtr = F.iloc[tr][cols]
        if t['kind'] == 'lr':
            sc = StandardScaler().fit(Xtr)
            clf = LogisticRegression(max_iter=2000).fit(sc.transform(Xtr), y[tr], sample_weight=sw)
            out = [clf.predict_proba(sc.transform(F.iloc[s][cols]))[:, 1] for s in sets]
            model = (sc, clf, cols); nv = 0.0
        elif t['kind'] == 'dt':
            clf = DecisionTreeClassifier(random_state=seed, **t['params']).fit(Xtr, y[tr], sample_weight=sw)
            out = [clf.predict_proba(F.iloc[s][cols])[:, 1] for s in sets]
            nv = float(clf.decision_path(F.iloc[te][cols]).sum() / len(te)); model = (clf, cols)
        else:
            clf = lgb.LGBMClassifier(random_state=seed, n_jobs=1, verbose=-1, **t['params']).fit(Xtr, y[tr], sample_weight=sw)
            out = [clf.predict_proba(F.iloc[s][cols])[:, 1] for s in sets]
            nv = node_visits_lgb(clf, F.iloc[te][cols].values); model = (clf, cols)
    return (out, nv, model) if return_model else (out, nv)

def split_random(pool, y, seed):
    tr, tmp = train_test_split(pool, test_size=0.4, random_state=seed, stratify=y[pool])
    va, te = train_test_split(tmp, test_size=0.5, random_state=seed, stratify=y[tmp])
    return tr, va, te

def threshold(pv, yva, target):
    return float(np.quantile(pv[yva == 0], 1 - target))
