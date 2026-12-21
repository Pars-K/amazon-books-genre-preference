from base import *
import numpy as np, pandas as pd
G = ['Thriller', 'Mystery', 'Romance', 'Science', 'Science Fiction', 'Fantasy', 'Philosophy']
C = pd.concat([pd.read_csv(f'cm{j}.csv') for j in range(10)])
C.to_csv('confusion.csv', index=False)

def score(cm):
    n = cm.sum(1)
    p = cm.sum(0)
    a = cm.diagonal()
    return ([a.sum() / n.sum(), (2 * a / (n + p)).mean(), (a / n).mean()], 2 * a / (n + p), a / n, a / np.maximum(1, p))
rows = []
folds = []
cls = []
keys = ['group', 'model', 'bal']
for k, h in C.groupby(keys):
    c = h.n.values.reshape(10, 7, 7)
    assert np.array_equal(c.sum(2).sum(0), [121582, 46913, 30645, 28197, 31552, 42570, 6432])
    assert np.array_equal(c.sum((1, 2)), pd.read_csv('fusion_audit.csv').valid)
    r, F, R, P = score(c.sum(0))
    fs = np.array([score(x)[0] for x in c])
    rows.append([*k, *r, *fs.std(0, ddof=1)])
    folds.extend(([*k, i + 1, *v] for i, v in enumerate(fs)))
    cls.extend(([*k, g, a, b, d] for g, a, b, d in zip(G, F, R, P)))
cols = ['accuracy', 'macro', 'balanced']
summary = pd.DataFrame(rows, columns=keys + cols + [i + '_sd' for i in cols])
folds = pd.DataFrame(folds, columns=keys + ['fold'] + cols)
classes = pd.DataFrame(cls, columns=keys + ['genre', 'f1', 'recall', 'precision'])
out = []
for (m, b), h in summary.groupby(['model', 'bal']):
    x = h.set_index('group')
    t = folds[(folds.model == m) & (folds.bal == b)].pivot(index='fold', columns='group', values='macro')
    for a, d in [('Word', 'Word+Meta'), ('Word+Meta', 'Word+Meta+Structure'), ('Word', 'Word+Meta+Structure')]:
        delta = t[d] - t[a]
        out.append([m, b, a, d, x.accuracy[d] - x.accuracy[a], x.macro[d] - x.macro[a], (delta > 0).sum(), delta.min(), delta.max()])
diff = pd.DataFrame(out, columns=['model', 'bal', 'before', 'after', 'accuracy_delta', 'macro_delta', 'wins', 'min', 'max'])
for n in ['summary', 'folds', 'classes', 'diff']:
    globals()[n].to_csv(n + '.csv', index=False)
print(summary.round(5).to_string(index=False), diff.round(5).to_string(index=False), sep='\n')
