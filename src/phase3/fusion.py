from base import *
import numpy as np, pandas as pd, time
from scipy.sparse import load_npz, hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import SGDClassifier
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import confusion_matrix

def prepare():
    from join import y, u, b, f, K, q
    ts, r, v, photos, w, c, s, p, t, letters = q['data'].T
    assert np.isin(r, [1, 2, 3, 4, 5]).all() and np.isin(v, [0, 1]).all() and (min(photos) >= 0)
    M = np.c_[np.eye(5)[r - 1], v, photos > 0]
    S = np.c_[w, p, np.where(t < 0, np.nan, t), w / np.where(s > 0, s, np.nan), letters / np.where(w > 0, w, np.nan)]
    masks = []
    audit = []
    for j in range(10):
        va = f == j
        tr = ~va
        for k in K:
            tr &= ~((k > 0) & np.isin(k, k[va]))
        overlaps = [len(np.intersect1d(a[tr], a[va])) for a in [u, b]] + [len(np.intersect1d(k[tr & (k > 0)], k[va])) for k in K]
        assert not any(overlaps)
        audit.append([j + 1, va.sum(), (~va).sum(), tr.sum(), (~va & ~tr).sum(), *overlaps])
        masks.append(tr)
    ref = pd.read_csv('ref.csv')
    assert np.array_equal(ref.values, audit)
    pd.DataFrame(audit, columns=ref.columns).to_csv('fusion_audit.csv', index=False)
    np.savez('inputs.npz', m=masks, y=y, f=f, M=M, S=S)

def setup():
    global X, d
    d = dict(np.load('inputs.npz'))
    X = load_npz('word.npz')
    print(X.shape, X.nnz, flush=True)
    assert X.shape == (307891, 290955) and X.nnz == 38635756

def fit(j):
    start = time.time()
    y = d['y']
    tr = np.flatnonzero(d['m'][j])
    va = np.flatnonzero(d['f'] == j)
    df = np.bincount(X[tr].indices, minlength=X.shape[1])
    ids = np.flatnonzero((df >= 5) & (df <= 0.98 * len(tr)))
    keep = np.sort(ids[np.argsort(-df[ids], kind='stable')[:30000]])
    tf = TfidfTransformer(sublinear_tf=True)
    A = tf.fit_transform(X[:, keep][tr].astype('f'))
    V = tf.transform(X[va][:, keep].astype('f'))
    assert len(keep) == 30000 and np.allclose(tf.idf_, np.log((1 + len(tr)) / (1 + df[keep])) + 1, rtol=1e-05)
    wt = (len(tr) / (7 * np.bincount(y[tr])))[y[tr]].astype('f')
    assert np.allclose(np.bincount(y[tr], weights=wt), len(tr) / 7)
    m = d['M'].astype('f') * 0.1
    z = SimpleImputer(strategy='median').fit(d['S'][tr]).transform(d['S'])
    z = StandardScaler().fit(z[tr]).transform(z).astype('f') * 0.1
    out = []
    for group in ['Meta', 'Word', 'Word+Meta', 'Word+Meta+Structure']:
        if group == 'Meta':
            T, H = (csr_matrix(m[tr]), csr_matrix(m[va]))
        elif group == 'Word':
            T, H = (A, V)
        else:
            extra = m if group == 'Word+Meta' else z
            T = hstack([T, csr_matrix(extra[tr])], format='csr')
            H = hstack([H, csr_matrix(extra[va])], format='csr')
        for name, loss in [('SVM', 'hinge'), ('Logistic', 'log_loss')]:
            for bal in [0, 1]:
                path = Path(f'part{j}_{group}_{name}_{bal}.npy')
                if path.exists():
                    cm = np.load(path)
                    out.extend(([j + 1, group, name, bal, a, b, cm[a, b]] for a, b in np.ndindex(7, 7)))
                    continue
                clf = SGDClassifier(loss=loss, alpha=1e-05, average=True, random_state=601, max_iter=8, tol=None, n_jobs=1)
                clf.fit(T, y[tr], sample_weight=wt if bal else None)
                pred = clf.predict(H)
                cm = confusion_matrix(y[va], pred, labels=range(7))
                np.save('tmp' + str(j) + '.npy', cm)
                Path('tmp' + str(j) + '.npy').replace(path)
                assert cm.sum() == len(va) and np.isfinite(clf.coef_).all()
                out.extend(([j + 1, group, name, bal, a, b, cm[a, b]] for a, b in np.ndindex(7, 7)))
        print(j, group, round(time.time() - start, 1), flush=True)
    pd.DataFrame(out, columns='fold group model bal actual predicted n'.split()).to_csv(f'cm{j}.csv', index=False)
if __name__ == '__main__':
    prepare()
    with ProcessPoolExecutor(max_workers=3, initializer=setup) as ex:
        list(ex.map(fit, range(10)))
