from base import *
import numpy as np, pandas as pd, json
G = ['Thriller', 'Mystery', 'Romance', 'Science', 'Science Fiction', 'Fantasy', 'Philosophy']

def read(p):
    return json.loads(Path(p).read_text())

def save(df, n):
    df.to_csv(n + '.csv', index=False)

def metrics(x):
    p = x.sum(0)
    t = x.sum(1)
    a = x.diagonal()
    return [int(a.sum()), a.sum() / x.sum(), (2 * a / (p + t)).mean(), (a / t).mean(), int(x[1, 0]), int(x[0, 1]), int(x[1, 0] + x[0, 1]), int((t - a)[:2].sum())]
cols = 'correct accuracy macro balanced M_to_T T_to_M pair_errors all_errors_on_TM'.split()
assert pd.read_csv('audit.csv').iloc[:, -4:].values.max() == 0
inner = []
folds = []
weights = []
summary = []
classes = []
conf = []
hist = []
for model in ['SVM', 'Deep']:
    arrays = []
    for j in range(10):
        row = []
        scores = []
        pick = read(f'choice{j}.json')[model]
        org = read(f'outer{j}_0.json')[0]
        inner_ref = read(f'inner{j // 2 * 2}_0.json')[j % 2]
        for q in range(5):
            r = read(f'outer{j}_{q}.json')[0]
            h = read(f'inner{j // 2 * 2}_{q}.json')[j % 2]
            assert r['fold'] == h['fold'] == j + 1 and r['power'] == h['power'] == q / 4
            assert r['epochs'] == h['epochs'] and r['idf'] == org['idf'] and (h['idf'] == inner_ref['idf'])
            if model == 'Deep':
                for z in [r, h]:
                    assert np.isclose(np.average(z['weights'], weights=z['counts']), 1)
                    weights.append([j + 1, z['outer'], q / 4, *z['weights']])
                for e in h['history']:
                    hist.append(dict(fold=j + 1, power=q / 4, **e))
            mat = np.array(r[model.lower() + '_cm'])
            assert np.array_equal(mat.sum(1), np.sum(org['deep_cm'], axis=1))
            row.append(mat)
            if model == 'SVM':
                assert np.allclose(metrics(mat)[1:3], [r['svm_accuracy'], r['svm_macro']])
                val = h['svm_macro']
            else:
                val = h['history'][h['epochs'] - 1]['macro']
            scores.append(val)
            inner.append([model, j + 1, q / 4, val, q == pick, h['epochs'] if model == 'Deep' else 8])
        assert pick == np.argmax(scores)
        row.append(row[pick])
        arrays.append(row)
    x = np.array(arrays)
    for k, label in enumerate(['0', '0.25', '0.50', '0.75', '1', 'selected']):
        c = x[:, k].sum(0)
        assert c.sum(1).tolist() == [121582, 46913, 30645, 28197, 31552, 42570, 6432]
        ms = np.array([metrics(a) for a in x[:, k]])
        ref = np.array([metrics(a) for a in x[:, 0]])
        folds.extend(([model, label, j + 1, *metrics(a)] for j, a in enumerate(x[:, k])))
        summary.append([model, label, *metrics(c), ms[:, 2].std(ddof=1), int((ms[:, 2] > ref[:, 2]).sum()), int((ms[:, 2] == ref[:, 2]).sum()), int((ms[:, 6] < ref[:, 6]).sum())])
        for i, g in enumerate(G):
            a = c[i, i]
            n = c[i].sum()
            p = c[:, i].sum()
            classes.append([model, label, g, n, p, a, a / p, a / n, 2 * a / (n + p)])
            conf.append([model, label, g, *c[i]])
S = pd.DataFrame(summary, columns=['model', 'power', *cols, 'sd_macro', 'wins', 'ties', 'wins_pair'])
assert all(S.correct.between(0, 307891))
save(S, 'summary')
save(pd.DataFrame(classes, columns='model power genre actual predicted correct precision recall f1'.split()), 'classes')
save(pd.DataFrame(conf, columns=['model', 'power', 'actual', *G]), 'confusion')
save(pd.DataFrame(folds, columns=['model', 'power', 'fold', *cols]), 'folds')
save(pd.DataFrame(weights, columns=['fold', 'outer', 'power', *G]), 'weights')
save(pd.DataFrame(hist), 'history')
H = pd.DataFrame(inner, columns='model fold power macro selected epochs'.split())
save(H, 'internal')
print(S.round(5).to_string(index=False))
print(H[H.selected].to_string(index=False))
