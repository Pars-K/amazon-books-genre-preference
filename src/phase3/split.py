from data import *
from time import perf_counter as clock
z = np.load('pool.npz')
u0, b0, g0 = (z['u'], z['b'], z['g'])
ok = ~z['close']
U, B = (u0.max() + 1, b0.max() + 1)
pop = np.bincount(b0)
cut = np.quantile(pop, 0.9, method='higher')
u, b, g = (u0[ok], b0[ok], g0[ok])
key = 7 * u + g
kv, p = np.unique(key, return_inverse=True)
p = p.reshape(-1)
user = kv // 7
genre = kv % 7
N = len(kv)
K = 10
print('N', N, 'users', len(np.unique(user)), 'books', len(np.unique(b)), 'popcut', cut, 'genres', np.bincount(genre), flush=True)

def bookfold(r, base):
    freq = np.bincount(b[base], minlength=B)
    gg = np.zeros(B, int)
    gg[b] = g
    assigned = r.integers(K, size=B)
    load = np.zeros((7, K), int)
    order = r.permutation(np.flatnonzero(freq))
    order = order[(-freq[order]).argsort(kind='stable')]
    for book in order:
        row = load[gg[book]]
        j = row.argmin()
        assigned[book] = j
        row[j] += freq[book]
    return assigned

def select(allowed):
    idx = np.full(N, len(p), int)
    np.minimum.at(idx, p[allowed], priority[allowed])
    return np.where(idx == len(p), -1, order[np.minimum(idx, len(p) - 1)])

def joint(r):
    bf = bookfold(r, base)
    previous = -1
    for step in range(12):
        mask = np.zeros((N, K), np.int8)
        mask[p, bf[b]] = 1
        counts = np.zeros((U, K), np.int8)
        np.add.at(counts, user, mask)
        if step == 0:
            uf = (counts + r.random((U, K), dtype='f')).argmax(1)
        else:
            change = counts.max(1) > counts[np.arange(U), uf]
            uf[change] = counts[change].argmax(1)
        selected = select(uf[u] == bf[b])
        good = selected >= 0
        assert good.sum() >= previous
        if good.sum() == previous:
            break
        previous = good.sum()
        locked = np.bincount(b[selected[good]], minlength=B) > 0
        eligible = ~locked[b] & ~good[p]
        votes = np.bincount(K * b[eligible] + uf[u[eligible]], minlength=B * K).reshape(B, K)
        change = votes.max(1) > 0
        bf[change] = votes[change].argmax(1)
    return (selected, uf[user])

def profile(ix):
    assert len(ix) > 0 and np.bincount(p[ix], minlength=N).max() == 1
    us = np.bincount(u[ix], minlength=U)
    bs = np.bincount(b[ix], minlength=B)
    gn = np.bincount(g[ix], minlength=7)
    return (us, bs, gn)
seed = 601
rng = np.random.default_rng(seed)
order = rng.permutation(len(p))
priority = np.empty_like(order)
priority[order] = np.arange(len(p))
base = select(np.ones(len(p), bool))
sel, fold = joint(np.random.default_rng(seed + 31))
f = fold[sel >= 0]
ix = sel[sel >= 0]
us, bs, gn = profile(ix)
assert len(ix) == 307891
for j in range(K):
    t, h, tg = profile(ix[f != j])
    v, d, vg = profile(ix[f == j])
    assert not (t * v).any() and (not (h * d).any()) and (vg.min() > 0)
print(len(ix), sum(us > 0), sum(bs > 0), gn, np.bincount(f))
a, _, _, _, raw = load()
idx = raw[ok][ix]
np.savez('labels.npz', fold=f, y=g[ix], u=u[ix], b=b[ix])
dates = np.loadtxt('raw.txt', dtype='i8')[idx]
np.savez('joint.npz', book=a['b'][ok][ix], data=dates, hashes=a['h'][ok][ix])
assert len(np.unique(a['b'][ok][ix])) == 137272
mapping = dict(zip(idx, range(len(ix))))
with open('body.txt', encoding='utf8') as src, open('selected.txt', 'w', encoding='utf8') as dst:
    for i, line in enumerate(src):
        if i in mapping:
            dst.write(str(mapping[i]) + '\t' + line)
assert i == 779227
