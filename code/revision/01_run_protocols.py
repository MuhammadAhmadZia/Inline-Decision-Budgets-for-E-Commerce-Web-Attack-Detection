# Revision experiments: achieved FPR (R1.1), duplicate controls (R1.2), second corpus (R1.5, R2).
import os, sys, pickle, json, numpy as np, pandas as pd
from scipy.stats import beta
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_rev as C
WORK = C.WORK
os.chdir(C.RESULTS)   # every CSV and JSON is written to WORK/results
from sklearn.metrics import roc_auc_score

def cp(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a/2, k, n-k+1)
    hi = 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k)
    return lo, hi

def run(dsname, D, protocols, out_csv, hits_pkl):
    y, key, n_main = D['y'], D['key'], D['n_main']
    main = np.arange(n_main)
    kser = pd.Series(key[:n_main])
    uniq = np.where(~kser.duplicated().values)[0]
    mult = kser.map(kser.value_counts()).values           # multiplicity of each request in the full pool
    # extra normal pool (CSIC only): unique normal-test requests never seen in the 61,065-row pool
    ext = None
    if len(y) > n_main:
        ke = pd.Series(key[n_main:])
        keep = (~ke.duplicated()) & (~ke.isin(set(kser)))
        ext = n_main + np.where(keep.values)[0]
    rows, HITS = [], {}
    if os.path.exists(out_csv):
        prev = pd.read_csv(out_csv); rows = prev.to_dict('records')
        HITS = pickle.load(open(hits_pkl, 'rb')) if os.path.exists(hits_pkl) else {}
    done = {(r['protocol'], r['seed'], r['tier']) for r in rows}
    # endpoint list as in 04_leakage_and_deployment.py
    path = np.array([u.split('?')[0] for u in D['df'].url.values[:n_main]])
    ps = pd.DataFrame({'p': path[uniq], 'y': y[uniq]}).groupby('p').y.agg(['mean', 'size'])
    ENDPOINTS = ps[(ps['mean'] > 0.05) & (ps['mean'] < 0.95) & (ps['size'] >= 300)].index.tolist()
    for proto in protocols:
        reps = list(range(len(ENDPOINTS))) if proto == 'endpoint_heldout' else C.SEEDS
        for seed in reps:
            if proto == 'endpoint_heldout':
                ine = path[uniq] == ENDPOINTS[seed]
                te, rest = uniq[ine], uniq[~ine]
                tr, va = C.train_test_split(rest, test_size=0.25, random_state=42, stratify=y[rest]); sw = None
            elif proto == 'random':
                tr, va, te = C.split_random(main, y, seed); sw = None
            elif proto == 'exact_dedup':
                tr, va, te = C.split_random(uniq, y, seed); sw = None
            elif proto == 'dedup_weighted':
                tr, va, te = C.split_random(uniq, y, seed); sw = mult[tr].astype(float)
            elif proto == 'random_matched':
                # random split WITH duplicates, subsampled to the deduplicated size and class balance
                rs = np.random.RandomState(1000 + seed)
                n_a = int(round(len(uniq) * y[uniq].mean())); n_n = len(uniq) - n_a
                pool = np.concatenate([rs.choice(main[y[main] == 1], n_a, replace=False),
                                       rs.choice(main[y[main] == 0], n_n, replace=False)])
                tr, va, te = C.split_random(pool, y, seed); sw = None
            seen = pd.Series(key[te]).isin(set(key[tr])).values
            for t in C.TIERS:
                if (proto, seed, t['name']) in done: continue
                (pv, pt, *pe), nv = C.fit_tier(t, D, tr, va, te, seed, sw=sw, extra=ext)
                yva, yte = y[va], y[te]
                r = {'dataset': dsname, 'protocol': proto, 'seed': seed, 'tier': t['name'],
                     'n_train': len(tr), 'n_test': len(te), 'n_test_normal': int((yte == 0).sum()),
                     'n_test_attack': int((yte == 1).sum()), 'n_val_normal': int((yva == 0).sum()),
                     'test_attack_share': round(float(yte.mean()), 4), 'exact_overlap': round(float(seen.mean()), 4),
                     'auc': round(float(roc_auc_score(yte, pt)), 4), 'node_visits': round(nv, 1)}
                for tg in C.FPR_TARGETS:
                    thr = C.threshold(pv, yva, tg)
                    pred = pt >= thr
                    hits = pred[yte == 1].astype(np.uint8)
                    fp = int(pred[yte == 0].sum()); nn = int((yte == 0).sum())
                    lo, hi = cp(fp, nn)
                    k = int(hits.sum()); na = len(hits); rlo, rhi = cp(k, na)
                    r.update({f'recall@{tg}': round(k/na, 4), f'recall_lo@{tg}': round(rlo, 4), f'recall_hi@{tg}': round(rhi, 4),
                              f'fp@{tg}': fp, f'fpr@{tg}': round(fp/nn, 5), f'fpr_lo@{tg}': round(lo, 5), f'fpr_hi@{tg}': round(hi, 5)})
                    # leakage attribution inside one split: same model, same threshold
                    ms = seen[yte == 1]
                    r[f'recall_seen@{tg}'] = round(float(hits[ms].mean()), 4) if ms.any() else np.nan
                    r[f'recall_unseen@{tg}'] = round(float(hits[~ms].mean()), 4) if (~ms).any() else np.nan
                    if ext is not None:
                        fpe = int((pe[0] >= thr).sum()); ne = len(ext); elo, ehi = cp(fpe, ne)
                        r.update({f'ext_fp@{tg}': fpe, f'ext_n': ne, f'ext_fpr@{tg}': round(fpe/ne, 5),
                                  f'ext_fpr_lo@{tg}': round(elo, 5), f'ext_fpr_hi@{tg}': round(ehi, 5)})
                    HITS[(proto, seed, t['name'], tg)] = hits
                rows.append(r)
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                pickle.dump(HITS, open(hits_pkl, 'wb'))
                print(dsname, proto, seed, t['name'], 'auc', r['auc'], 'rec.1%', r['recall@0.001'], 'fp', r['fp@0.001'], '/', r['n_test_normal'],
                      'rec1%', r['recall@0.01'], 'fp', r['fp@0.01'], flush=True)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    which = sys.argv[1]
    d = pickle.load(open(os.path.join(WORK, '.cache', 'rev_data.pkl'), 'rb'))
    if which == 'csic_endpoint':
        run('CSIC2010', d['CS'], ['endpoint_heldout'], 'rev_csic_endpoint.csv',
            os.path.join(WORK, '.cache', 'hits_csic_ep.pkl'))
    elif which == 'csic':
        run('CSIC2010', d['CS'], ['exact_dedup', 'random', 'random_matched', 'dedup_weighted'],
            'rev_csic_protocols.csv', os.path.join(WORK, '.cache', 'hits_csic.pkl'))
    else:
        run('ECML2007', d['EC'], ['exact_dedup', 'random'],
            'rev_ecml_protocols.csv', os.path.join(WORK, '.cache', 'hits_ecml.pkl'))
