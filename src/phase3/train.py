from net import *
import csv, hashlib, json, gc
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import pandas as pd
z = np.load('setup.npz')
m, y, f = (z['m'], z['y'], z['f'])
u, b = [np.load('labels.npz')[k] for k in ['u', 'b']]
X = load_npz('word.npz')
assert X.shape == (307891, 290955) and X.nnz == 38635756

def features(tr, va, cap, fold, outer):
    assert not np.intersect1d(u[tr], u[va]).size and (not np.intersect1d(b[tr], b[va]).size)
    T = X[tr]
    df = np.bincount(T.indices, minlength=X.shape[1])
    ids = np.flatnonzero((df >= 5) & (df <= 0.98 * len(tr)))
    keep = np.sort(ids[np.argsort(-df[ids], kind='stable')[:cap]])
    A = T[:, keep].astype('f')
    del T
    V = X[va][:, keep].astype('f')
    tf = TfidfTransformer(sublinear_tf=True)
    A = tf.fit_transform(A)
    V = tf.transform(V)
    assert np.allclose(tf.idf_, np.log((1 + len(tr)) / (1 + df[keep])) + 1, rtol=1e-05)
    assert min(V.getnnz(axis=1)) > 0
    return (A, V, hashlib.sha256(tf.idf_.tobytes()).hexdigest())
batch = 4096

def generate(d):
    torch.manual_seed(601)
    model = Net(d)
    return (model, optimizer(model), np.random.default_rng(601))

def epoch(A, t, net, opt, rng, weights):
    net.train()
    order = rng.permutation(len(t))
    s = 0
    for i in range(0, len(t), batch):
        ix = order[i:i + batch]
        opt.zero_grad(set_to_none=True)
        logits = net(A[ix])
        if weights is None:
            loss = nn.functional.cross_entropy(logits, t[ix])
        else:
            loss = nn.functional.cross_entropy(logits, t[ix], weight=weights, reduction='sum') / len(ix)
        loss.backward()
        opt.step()
        s += loss.item() * len(ix)
    assert np.isfinite(s)
    return s / len(t)

@torch.no_grad()
def score(net, V, t):
    net.eval()
    logits = torch.cat([net(V[i:i + batch]) for i in range(0, len(t), batch)])
    assert torch.isfinite(logits).all()
    pred = logits.argmax(1).numpy()
    return (dict(loss=nn.functional.cross_entropy(logits, torch.from_numpy(t)).item(), accuracy=accuracy_score(t, pred), macro=f1_score(t, pred, average='macro')), pred)

def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False))
    tmp.replace(path)
from sklearn.linear_model import SGDClassifier

def read(p):
    return json.loads(Path(p).read_text())

def weights(tr, q):
    counts = np.bincount(y[tr])
    w = (len(tr) / (7 * counts)) ** (q / 4)
    w /= np.average(w, weights=counts)
    assert np.isclose(np.mean(w[y[tr]]), 1)
    if q == 4:
        assert np.allclose(counts * w, len(tr) / 7)
    return w.astype('f')

def run(j, outer):
    sides = [j] if outer else [j, j + 1]
    tr = np.flatnonzero(m[j] if outer else m[j] & m[j + 1])
    va = [np.flatnonzero(f == a if outer else m[a] & (f == a ^ 1)) for a in sides]
    A, V, h = features(tr, np.concatenate(va), 75000, j, outer)
    vs = [V] if outer else [V[:len(va[0])], V[len(va[0]):]]
    tag = ('outer' if outer else 'inner') + str(j)
    for q in range(5):
        path = Path(f'{tag}_{q}.json')
        if path.exists():
            continue
        start = time.time()
        w = weights(tr, q)
        results = [dict(fold=a + 1, outer=outer, power=q / 4, weights=w.tolist(), counts=np.bincount(y[tr]).tolist(), train=len(tr), valid=len(va[k]), idf=h, features=A.shape[1]) for k, a in enumerate(sides)]
        clf = SGDClassifier(loss='hinge', alpha=1e-05, average=True, random_state=601, max_iter=8, tol=None, n_jobs=1)
        clf.fit(A, y[tr], sample_weight=w[y[tr]] if q else None)
        for k, r in enumerate(results):
            pred = clf.predict(vs[k])
            t = y[va[k]]
            r.update(svm_macro=f1_score(t, pred, average='macro'), svm_accuracy=accuracy_score(t, pred), svm_cm=confusion_matrix(t, pred).tolist())
        net, opt, rng = generate(A.shape[1])
        target = torch.from_numpy(y[tr])
        wt = torch.from_numpy(w) if q else None
        if outer:
            r = results[0]
            r['epochs'] = read(f'inner{j // 2 * 2}_{q}.json')[j % 2]['epochs']
            r['refit'] = [epoch(A, target, net, opt, rng, wt) for i in range(r['epochs'])]
            met, pred = score(net, V, y[va[0]])
            r['deep_cm'] = confusion_matrix(y[va[0]], pred).tolist()
        else:
            best = [np.inf] * 2
            done = [False] * 2
            for r in results:
                r.update(history=[], epochs=0)
            for i in range(1, 31):
                loss = epoch(A, target, net, opt, rng, wt)
                for k, r in enumerate(results):
                    if done[k]:
                        continue
                    val, _ = score(net, vs[k], y[va[k]])
                    r['history'].append(dict(epoch=i, train_loss=loss, **val))
                    if val['loss'] < best[k] - 0.0001:
                        best[k] = val['loss']
                        r['epochs'] = i
                    elif i - r['epochs'] >= 2:
                        done[k] = True
                if all(done):
                    break
        dump(path, results)
        print(tag, q / 4, [r['epochs'] for r in results], round(time.time() - start), flush=True)
        del net, opt, clf
        gc.collect()
if __name__ == '__main__':
    for j in range(0, 10, 2):
        run(j, False)
        for k in (0, 1):
            vals = [read(f'inner{j}_{q}.json')[k] for q in range(5)]
            assert all((r['fold'] == j + k + 1 for r in vals))
            deep = [r['history'][r['epochs'] - 1]['macro'] for r in vals]
            svm = [r['svm_macro'] for r in vals]
            pick = dict(Deep=int(np.argmax(deep)), SVM=int(np.argmax(svm)))
            dump(Path(f'choice{j + k}.json'), pick)
            print('choice', j + k + 1, pick, flush=True)
        for a in [j, j + 1]:
            run(a, True)
