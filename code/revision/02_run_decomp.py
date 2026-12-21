# R1.2: where does the random-split advantage come from? Same random-split models, three readings:
#  (a) as reported: threshold from all validation normals, recall on all test attacks
#  (b) threshold from validation normals that are unique and not in train (normal-side leakage removed)
#  (c) as (b), recall only on test attacks not in train (attack-side leakage removed too)
import os, sys, pickle, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_rev as C
WORK = C.WORK
os.chdir(C.RESULTS)   # every CSV and JSON is written to WORK/results
d = pickle.load(open(os.path.join(WORK, '.cache', 'rev_data.pkl'), 'rb'))
which = sys.argv[1]
D = d['CS'] if which == 'csic' else d['EC']
y, key, n = D['y'], D['key'], D['n_main']
main = np.arange(n)
rows = []
for seed in C.SEEDS:
    tr, va, te = C.split_random(main, y, seed)
    ktr = set(key[tr])
    va_n = va[y[va] == 0]
    va_n_clean = va_n[(~pd.Series(key[va_n]).duplicated().values) & (~pd.Series(key[va_n]).isin(ktr).values)]
    te_a = y[te] == 1
    unseen_att = (~pd.Series(key[te]).isin(ktr).values) & te_a
    for t in C.TIERS:
        (pv, pt), nv = C.fit_tier(t, D, tr, va, te, seed)
        pos_va = {i: j for j, i in enumerate(va)}
        pv_clean = pv[[pos_va[i] for i in va_n_clean]]
        r = {'dataset': which, 'seed': seed, 'tier': t['name'], 'n_val_normal': len(va_n), 'n_val_normal_clean': len(va_n_clean)}
        for tg in C.FPR_TARGETS:
            thr_a = float(np.quantile(pv[y[va] == 0], 1 - tg)); thr_b = float(np.quantile(pv_clean, 1 - tg))
            r[f'a_reported@{tg}'] = round(float((pt[te_a] >= thr_a).mean()), 4)
            r[f'b_clean_threshold@{tg}'] = round(float((pt[te_a] >= thr_b).mean()), 4)
            r[f'c_clean_both@{tg}'] = round(float((pt[unseen_att] >= thr_b).mean()), 4)
        rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(f'rev_{which}_leakage_decomposition.csv', index=False)
