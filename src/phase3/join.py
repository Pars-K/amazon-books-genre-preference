from base import *
import pandas as pd, numpy as np, csv, json, re, unicodedata
from collections import defaultdict
G = ['Thriller', 'Mystery', 'Romance', 'Science', 'Science Fiction', 'Fantasy', 'Philosophy']

def save(t, n):
    t.to_csv(n + '.csv', encoding='utf-8-sig', index=False, float_format='%.8g')

def norm(x):
    return ' '.join(re.findall('\\w+', unicodedata.normalize('NFKC', str(x or '')).casefold()))
z = np.load('labels.npz')
q = np.load('joint.npz')
y, u, b, f = [z[k] for k in ['y', 'u', 'b', 'fold']]
ref = json.loads(Path('ref.json').read_text())
assert (len(y), len(np.unique(u)), len(np.unique(b)), len(np.unique(q['hashes'])), len(np.unique(7 * u + y))) == (307891, 264642, 137272, 307891, 307891)
assert np.bincount(y).tolist() == ref['perclass'] and np.bincount(f).tolist() == [a[0] for a in ref['folds']]
key, idx, rev = np.unique(q['book'], return_index=True, return_inverse=True)
rev = rev.ravel()
assert np.array_equal(f[idx][rev], f)
ids = dict(zip(key, range(len(key))))
seen = set()
codes = [{}, {}]
K = np.zeros((2, len(key)), int)
for row in open('catalog.jsonl', encoding='utf8'):
    k, d, a, _, t, _ = json.loads(row)
    if k not in ids:
        continue
    assert k not in seen
    seen.add(k)
    i = ids[k]
    s = re.sub('\\D', '', str(d.get('ISBN 13', '')))
    valid = len(s) == 13 and s[:3] in ('978', '979') and (sum((int(x) * (1 if j % 2 == 0 else 3) for j, x in enumerate(s))) % 10 == 0)
    for h, v in enumerate([s if valid else '', (norm(t), norm(a)) if norm(t) and norm(a) else '']):
        if v:
            K[h, i] = codes[h].setdefault(v, len(codes[h]) + 1)
assert len(seen) == 137272
K = K[:, rev]
