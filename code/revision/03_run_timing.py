# Revision timing (R1.3, R1.4): every repeat kept, feature extraction and scoring timed separately
# for every tier, models trained on the deduplicated split (seed 42) that Table II reports.
import os, sys, pickle, time, json, platform, subprocess, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_rev as C
WORK = C.WORK
os.chdir(C.RESULTS)   # every CSV and JSON is written to WORK/results
import lightgbm, sklearn, warnings
warnings.filterwarnings('ignore')   # as in the original notebook (Cell 3)

d = pickle.load(open(os.path.join(WORK, '.cache', 'rev_data.pkl'), 'rb'))['CS']
y, n_main = d['y'], d['n_main']
kser = pd.Series(d['key'][:n_main]); uniq = np.where(~kser.duplicated().values)[0]
tr, va, te = C.split_random(uniq, y, 42)
recs = d['recs']

N_REQ, REPS, SWEEPS = 3000, 7, 5
sample = [recs[i] for i in te[:N_REQ]]

paths, work = {}, {}
for t in C.TIERS:
    (pv, pt), nv, model = C.fit_tier(t, d, tr, va, te, 42, return_model=True)
    if t['featset'] == 'text':
        vec, clf = model
        an = vec.build_analyzer()
        texts = [C.payload_text(r) for r in sample]
        ngr = float(np.mean([len(an(s)) for s in texts])); nnz = float(vec.transform(texts).getnnz(axis=1).mean())
        work[t['name']] = dict(model_work=round(nnz), model_unit='multiply-adds', extra_lookups=round(ngr))
        paths[t['name']] = (lambda r, vec=vec: vec.transform([C.payload_text(r)]),
                            lambda x, clf=clf: clf.predict_proba(x)[0, 1])
    elif t['kind'] == 'lr':
        sc, clf, cols = model
        work[t['name']] = dict(model_work=len(cols), model_unit='multiply-adds')
        paths[t['name']] = (lambda r, cols=cols: (lambda f: np.array([[f[c] for c in cols]]))(C.feats_cheap(r)),
                            lambda x, sc=sc, clf=clf: clf.predict_proba(sc.transform(x))[0, 1])
    elif t['kind'] == 'dt':
        clf, cols = model
        work[t['name']] = dict(model_work=round(nv, 1), model_unit='node visits')
        paths[t['name']] = (lambda r, cols=cols: (lambda f: np.array([[f[c] for c in cols]]))(C.feats_cheap(r)),
                            lambda x, clf=clf: clf.predict_proba(x)[0, 1])
    else:
        clf, cols = model; booster = clf.booster_; full = t['featset'] == 'full'
        work[t['name']] = dict(model_work=round(nv, 1), model_unit='node visits')
        def ext(r, cols=cols, full=full):
            f = C.feats_cheap(r)
            if full: f.update(C.feats_expensive(r))
            return np.array([[f[c] for c in cols]])
        paths[t['name']] = (ext, lambda x, b=booster: b.predict(x)[0])
    print('trained', t['name'], work[t['name']], flush=True)

for fe, sc in paths.values():                       # warm every path
    for r in sample[:50]: sc(fe(r))

rng = np.random.RandomState(42)
raw = {n: np.empty((SWEEPS, N_REQ, REPS, 2)) for n in paths}   # [sweep, request, repeat, (extract, score)]
pc = time.perf_counter_ns
for s in range(SWEEPS):
    order = list(paths); rng.shuffle(order)
    for n in order:
        fe, sc = paths[n]; A = raw[n]
        for k, r in enumerate(sample):
            for j in range(REPS):
                t0 = pc(); x = fe(r); t1 = pc(); sc(x); t2 = pc()
                A[s, k, j, 0] = (t1 - t0) / 1000.0; A[s, k, j, 1] = (t2 - t1) / 1000.0
    print('sweep', s + 1, 'done', flush=True)

np.savez_compressed(os.path.join(WORK, '.cache', 'timing_raw_sessionC.npz'), **{k.replace('+', 'plus'): v for k, v in raw.items()})
rows = []
for n, A in raw.items():
    tot = A.sum(axis=3)
    allv = tot.ravel(); first = tot[:, :, 0].ravel(); mn = tot.min(axis=2).ravel()
    rows.append({'tier': n, **work[n],
                 'extract_p50_us': round(float(np.median(A[..., 0])), 1), 'score_p50_us': round(float(np.median(A[..., 1])), 1),
                 'all_p50_us': round(float(np.percentile(allv, 50)), 1), 'all_p99_us': round(float(np.percentile(allv, 99)), 1),
                 'all_mean_us': round(float(allv.mean()), 1),
                 'first_p50_us': round(float(np.percentile(first, 50)), 1), 'first_p99_us': round(float(np.percentile(first, 99)), 1),
                 'min_p50_us': round(float(np.percentile(mn, 50)), 1), 'min_p99_us': round(float(np.percentile(mn, 99)), 1),
                 'all_over_250us_pct': round(100 * float((allv > 250).mean()), 2), 'all_over_1ms_pct': round(100 * float((allv > 1000).mean()), 3),
                 'sweep_p99_min_us': round(float(min(np.percentile(tot[s], 99) for s in range(SWEEPS))), 1),
                 'sweep_p99_max_us': round(float(max(np.percentile(tot[s], 99) for s in range(SWEEPS))), 1)})
T = pd.DataFrame(rows); T.to_csv('rev_timing_sessionC.csv', index=False)
lscpu = subprocess.run(['lscpu'], capture_output=True, text=True).stdout
hw = {'cpu_model': [l.split(':', 1)[1].strip() for l in lscpu.splitlines() if l.startswith('Model name')][0],
      'cpus': os.cpu_count(), 'python': platform.python_version(), 'lightgbm': lightgbm.__version__,
      'sklearn': sklearn.__version__, 'numpy': np.__version__, 'requests_timed': N_REQ, 'repeats': REPS, 'sweeps': SWEEPS,
      'threads': 'single (OMP_NUM_THREADS=1)', 'platform': platform.platform()}
json.dump(hw, open('rev_timing_sessionC_hardware.json', 'w'), indent=2)
print(json.dumps(hw, indent=1)); print(T.to_string())
