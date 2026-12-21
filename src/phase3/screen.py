from join import *
masks = []
for j in range(10):
    tr = f != j
    for k in K:
        tr &= ~((k > 0) & np.isin(k, k[f == j]))
    masks.append(tr)
m = np.array(masks)
assert np.array_equal(m.sum(1), pd.read_csv('ref.csv').train_screened)
out = []
for j in range(10):
    h = j ^ 1
    a = m[j] & m[h]
    v = m[j] & (f == h)
    o = f == j
    for left, right, name in [(a, v, 'inner'), (a | v, o, 'combined_vs_outer'), (m[j], o, 'outer')]:
        share = [len(np.intersect1d(k[left], k[right])) for k in (u, b)] + [len(np.intersect1d(k[left & (k > 0)], k[right])) for k in K]
        assert not any(share) and (not (left & right).any())
        out.append([j + 1, h + 1, name, left.sum(), right.sum(), *share])
save(pd.DataFrame(out, columns='fold inner split train valid user book isbn title_author'.split()), 'audit')
np.savez('setup.npz', f=f, y=y, m=m)
