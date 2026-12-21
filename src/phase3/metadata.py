from join import *
import warnings, time, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, balanced_accuracy_score
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1, user_api='blas')
R, V, I = q['data'].T[1:4]
assert np.all((R >= 1) & (R <= 5)) and set(V) == {0, 1} and (min(I) >= 0)
X = np.c_[R, V, (I > 0).astype(int)]
comb, ids = np.unique(X, axis=0, return_inverse=True)
ids = ids.ravel()
assert len(comb) == 20
print(sklearn.__version__, len(y), np.bincount(ids), flush=True)
O = np.c_[np.eye(5)[R - 1], X[:, 1:]]
assert (comb[ids] == X).all()
baseline = 'Majority'

def new(m):
    if m == 'Logistic':
        return LogisticRegression(C=1, solver='lbfgs', random_state=601, max_iter=500, tol=1e-08)
    if m == 'Tree':
        return DecisionTreeClassifier(random_state=601, criterion='gini', min_samples_leaf=10)
    if m == 'Forest':
        return RandomForestClassifier(n_estimators=100, random_state=601, n_jobs=3, min_samples_leaf=10, max_features='sqrt')
    if m == 'MLP':
        return MLPClassifier(hidden_layer_sizes=(32,), learning_rate_init=0.001, batch_size=2048, max_iter=100, random_state=601, tol=1e-05, n_iter_no_change=8, early_stopping=False)
configs = [(baseline, 0)] + [(m, w) for m in ('Logistic', 'Tree', 'Forest', 'MLP') for w in [0, 1]]

def metrics(a, p):
    return dict(accuracy=accuracy_score(a, p), macro=f1_score(a, p, average='macro', zero_division=0), balanced=balanced_accuracy_score(a, p), weighted=f1_score(a, p, average='weighted', zero_division=0))
refs = pd.read_csv('ref.csv')
scores = []
aud = []
profiles = []
trainweights = []
oof = np.full((len(configs), len(y)), -1, int)
for j in range(10):
    va = f == j
    tr = ~va
    for k in K:
        tr &= ~((k > 0) & np.isin(k, k[va]))
    checks = []
    for i, k in enumerate([u, b, q['hashes'], *K]):
        checks.append(len(np.intersect1d(k[tr], k[va])) if i < 3 else len(np.intersect1d(k[tr & (k > 0)], k[va & (k > 0)])))
    assert not any(checks) and tr.sum() == refs.train_screened[j] and (va.sum() == refs.valid[j])
    aud.append([j + 1, va.sum(), tr.sum(), (~va & ~tr).sum(), *checks])
    a = y[tr]
    cnt = np.bincount(a)
    weights = len(a) / (7 * cnt)
    assert np.allclose(np.bincount(a, weights=weights[a]), len(a) / 7)
    trainweights.append([j + 1, *weights])
    assert len(np.unique(ids[tr])) == 20
    for h, (m, w) in enumerate(configs):
        tick = time.time()
        it = 0
        alerts = []
        if m == baseline:
            pred = np.full(va.sum(), cnt.argmax())
            allp = np.full(20, cnt.argmax())
        else:
            Z = O if m in ['Logistic', 'MLP'] else X
            clf = new(m)
            with warnings.catch_warnings(record=True) as wa:
                warnings.simplefilter('always')
                clf.fit(Z[tr], a, sample_weight=weights[a] if w else None)
            alerts = list(set((str(x.message) for x in wa)))
            grid = np.c_[np.eye(5)[comb[:, 0] - 1], comb[:, 1:]] if Z is O else comb
            allp = clf.predict(grid)
            pred = allp[ids[va]]
            assert np.array_equal(clf.predict(Z[va]), pred)
            it = int(np.max(getattr(clf, 'n_iter_', 0)))
            del clf
        assert (oof[h, va] == -1).all()
        oof[h, va] = pred
        key1 = dict(model=m, weighted_classes=w)
        row = dict(**key1, fold=j + 1, **metrics(y[va], pred), iterations=it, warnings=' | '.join(alerts), seconds=time.time() - tick)
        scores.append(row)
        profiles.extend([[m, w, j + 1, *r, G[l]] for r, l in zip(comb, allp)])
        print(j + 1, m, w, round(row['macro'], 4), it, len(alerts), round(row['seconds'], 1), flush=True)
assert (oof >= 0).all()
folds = pd.DataFrame(scores)
save(folds, 'folds')
save(pd.DataFrame(aud, columns=['fold', 'valid', 'train', 'purged', 'users', 'books', 'text_hash', 'isbn', 'author_title']), 'metadata_audit')
save(pd.DataFrame(profiles, columns=['model', 'weighted_classes', 'fold', 'rating', 'verified', 'photo', 'prediction']), 'rules')
save(pd.DataFrame(trainweights, columns=['fold', *G]), 'weights')
s = []
cls = []
cm = []
delta = []
for h, (m, w) in enumerate(configs):
    key1 = dict(model=m, weighted_classes=w)
    p = oof[h]
    c = confusion_matrix(y, p)
    a = c.diagonal()
    t = c.sum(1)
    z0 = c.sum(0)
    assert c.sum() == len(y) and np.array_equal(t, ref['perclass'])
    sc = metrics(y, p)
    assert abs(sc['macro'] - np.mean(2 * a / (t + z0))) < 1e-10
    row = folds[(folds.model == m) & (folds.weighted_classes == w)]
    s.append(dict(**key1, **sc, macro_mean=row.macro.mean(), macro_sd=row.macro.std(), accuracy_sd=row.accuracy.std(), correct=c.trace(), predicted_classes=sum(z0 > 0), warnings=sum(row.warnings != '')))
    if w:
        other = folds[(folds.model == m) & (folds.weighted_classes == 0)]
        delta.append(dict(model=m, wins=sum(row.macro.values > other.macro.values), **{k: sc[k] - s[-2][k] for k in sc}))
    for i, g in enumerate(G):
        cls.append(dict(**key1, genre=g, n=t[i], pred=z0[i], correct=a[i], precision=a[i] / max(1, z0[i]), recall=a[i] / t[i], f1=2 * a[i] / (t[i] + z0[i])))
        cm.append(dict(**key1, actual=g, **dict(zip(G, c[i]))))
for n, arr in [('classes', cls), ('summary', s), ('confusion', cm), ('gains', delta)]:
    save(pd.DataFrame(arr), n)
tab = pd.crosstab(ids, y).to_numpy()
save(pd.DataFrame(np.c_[comb, tab], columns=['rating', 'verified', 'photo', *G]), 'profiles')
print(pd.DataFrame(s).to_string(index=False))
