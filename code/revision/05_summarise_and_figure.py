# Last step of the revision runs: the revised paper's tables, claim-stability checks and Fig. 3,
# all from the CSVs in WORK/results (run after run_protocols.py, run_decomp.py and run_timing.py).
import os, sys, pickle, numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_rev as C
os.chdir(C.RESULTS)
order = ['LR', 'DT', 'GBDT-S', 'GBDT-M', 'GBDT-M+', 'GBDT-L', 'TFIDF-LR']
cs = pd.read_csv('rev_csic_protocols.csv'); ec = pd.read_csv('rev_ecml_protocols.csv')

def tab(d, p):
    g = d[d.protocol == p].groupby('tier')
    return pd.DataFrame({'auc': g.auc.mean(), 'r1': g['recall@0.01'].mean(), 'r1sd': g['recall@0.01'].std(),
        'fp1': g['fp@0.01'].apply(lambda s: '/'.join(map(str, s))), 'r01': g['recall@0.001'].mean(), 'r01sd': g['recall@0.001'].std(),
        'fp01': g['fp@0.001'].apply(lambda s: '/'.join(map(str, s))), 'nv': g.node_visits.mean(), 'nnorm': g.n_test_normal.mean()}).loc[order]
tab(cs, 'exact_dedup').round(4).to_csv('rev_table2_csic_dedup.csv')     # paper Table II
tab(ec, 'exact_dedup').round(4).to_csv('rev_table_ecml_dedup.csv')      # paper Table IV

def stab(hp, proto, pairs, B=1000):       # paired bootstrap of the recall difference within each seed
    H = pickle.load(open(hp, 'rb')); out = []
    for tg in [0.001, 0.01]:
        for a, b in pairs:
            diffs, sig = [], []
            for s in [42, 1, 2]:
                ha, hb = H[(proto, s, a, tg)], H[(proto, s, b, tg)]
                rs = np.random.RandomState(s + 97); bi = rs.randint(0, len(ha), size=(B, len(ha)))
                dlt = ha[bi].mean(1) - hb[bi].mean(1); lo, hi = np.percentile(dlt, [2.5, 97.5])
                diffs.append(round(float(ha.mean() - hb.mean()), 4)); sig.append('+' if lo > 0 else ('-' if hi < 0 else '0'))
            out.append({'fpr': tg, 'a': a, 'b': b, 'diffs': diffs, 'pattern': ''.join(sig)})
    return pd.DataFrame(out)
pairs = [('GBDT-M', 'GBDT-L'), ('GBDT-M', 'GBDT-M+'), ('GBDT-M', 'TFIDF-LR'), ('GBDT-M', 'GBDT-S')]
cache = os.path.join(C.WORK, '.cache')
s1 = stab(f'{cache}/hits_csic.pkl', 'exact_dedup', pairs); s1.insert(0, 'dataset', 'CSIC')
s2 = stab(f'{cache}/hits_ecml.pkl', 'exact_dedup', pairs + [('GBDT-M+', 'TFIDF-LR')]); s2.insert(0, 'dataset', 'ECML')
pd.concat([s1, s2]).to_csv('rev_claim_stability.csv', index=False)

# Fig. 3 of the revised paper: recall at 0.1% FPR under four CSIC split protocols
plt.rcParams.update({'font.family': 'serif', 'font.size': 8, 'savefig.dpi': 600, 'pdf.fonttype': 42,
                     'axes.spines.top': False, 'axes.spines.right': False})
def m(p): return cs[cs.protocol == p].groupby('tier')['recall@0.001'].mean().loc[order]
def s(p): return cs[cs.protocol == p].groupby('tier')['recall@0.001'].std().loc[order]
P = [('random', 'Random split, duplicates kept', '#C9C9C9', None),
     ('random_matched', 'Random, size and balance matched', '#7F7F7F', None),
     ('exact_dedup', 'Exact deduplication', '#1F5A96', None),
     ('dedup_weighted', 'Deduplicated, copy-count weights', '#D9822B', '////')]
fig, ax = plt.subplots(figsize=(3.45, 2.2))
x = np.arange(len(order)); bw = 0.2
for k, (p, lab, c, h) in enumerate(P):
    ax.bar(x + (k - 1.5) * bw, m(p), bw, yerr=s(p), color=c, label=lab, hatch=h, edgecolor='white', linewidth=0.3,
           capsize=1.2, error_kw=dict(elinewidth=0.5, capthick=0.5))
ax.set_xticks(x); ax.set_xticklabels(order, rotation=28, ha='right')
ax.set_ylabel('Recall at 0.1% FPR'); ax.set_ylim(0, 1.02)
ax.legend(loc='upper left', frameon=False, ncol=2, handlelength=1.2, borderaxespad=0.05, columnspacing=0.8, fontsize=6.6)
ax.yaxis.grid(True, lw=0.3, color='#DDDDDD'); ax.set_axisbelow(True)
fig.savefig('fig3_split_protocols.pdf', bbox_inches='tight'); fig.savefig('fig3_split_protocols.png', bbox_inches='tight')
print('tables, claim stability and Fig. 3 written to', C.RESULTS)
