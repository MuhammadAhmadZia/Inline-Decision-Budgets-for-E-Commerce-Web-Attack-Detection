# Step 0 of the revision runs: download CSIC 2010 and ECML/PKDD 2007 from the public GitHub
# mirror (no account needed), parse both, compute features once and cache them in WORK/.cache.
import os, sys, pickle, urllib.request, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core_rev as C

BASE = 'https://raw.githubusercontent.com/msudol/Web-Application-Attack-Datasets/master/OriginalDataSets'
FILES = ['csic_2010/normalTrafficTraining.txt', 'csic_2010/normalTrafficTest.txt', 'csic_2010/anomalousTrafficTest.txt',
         'ecml_pkdd/dataset_ecml_pkdd_train_test/xml_train.txt', 'ecml_pkdd/dataset_ecml_pkdd_train_test/xml_test.txt']
for f in FILES:
    dest = os.path.join(C.DATA, f.split('/')[-1])
    if not os.path.exists(dest):
        urllib.request.urlretrieve(f'{BASE}/{f}', dest)
    print(f, os.path.getsize(dest))

# CSIC: 36,000 normal training + 25,065 anomalous (the paper's pool), then the unused normal test file
cs = pd.DataFrame(C.parse_csic(f'{C.DATA}/normalTrafficTraining.txt', 0) + C.parse_csic(f'{C.DATA}/anomalousTrafficTest.txt', 1))
assert (cs.label == 0).sum() == 36000 and (cs.label == 1).sum() == 25065
ext = pd.DataFrame(C.parse_csic(f'{C.DATA}/normalTrafficTest.txt', 0))
allcs = pd.concat([cs, ext], ignore_index=True)          # rows 61,065 onward are the extra normal file
recs, F, cheap, full, texts, key = C.build(allcs)
CS = dict(df=allcs, F=F, cheap=cheap, full=full, texts=texts, key=key, y=allcs.label.values, recs=recs, n_main=len(cs))

ec = pd.DataFrame(C.parse_ecml(f'{C.DATA}/xml_train.txt') + C.parse_ecml(f'{C.DATA}/xml_test.txt'))
assert len(ec) == 50116
recs2, F2, cheap2, full2, texts2, key2 = C.build(ec)
EC = dict(df=ec, F=F2, cheap=cheap2, full=full2, texts=texts2, key=key2, y=ec.label.values, recs=recs2, n_main=len(ec))

k = pd.Series(key[:len(cs)]); k2 = pd.Series(key2)
print('CSIC duplicates %.3f, ECML duplicates %.4f' % (1 - k.nunique() / len(cs), 1 - k2.nunique() / len(ec)))
pickle.dump({'CS': CS, 'EC': EC}, open(os.path.join(C.WORK, '.cache', 'rev_data.pkl'), 'wb'))
print('cache written to', os.path.join(C.WORK, '.cache', 'rev_data.pkl'))
