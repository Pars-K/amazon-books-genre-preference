from scan2 import *
import numpy as np
from scipy.sparse import csr_matrix

def load():
    a = np.fromfile('counts.bin', dtype=[('u', 'V16'), ('b', '<u4'), ('n', '<u4'), ('g', 'u1'), ('h', 'V16')])
    uid = np.unique(a['u'], return_inverse=True)[1].reshape(-1)
    p = uid.astype('uint64') * 500000 + a['b']
    ix = np.lexsort((-a['n'].astype('i8'), p))
    z = ix[np.r_[True, np.diff(p[ix]) != 0]]
    _, i, c = np.unique(a['h'][z], return_inverse=True, return_counts=True)
    ix = z[c[i.reshape(-1)] == 1]
    a = a[ix]
    u = np.unique(a['u'], return_inverse=True)[1].reshape(-1)
    b = np.unique(a['b'], return_inverse=True)[1].reshape(-1)
    assert (len(a), u.max() + 1, b.max() + 1) == (766995, 264826, 221890)
    return (a, u, b, a['g'].astype(int), ix)

def prepare():
    a, u, b, g, ix = load()
    sig = np.fromfile('feat.bin', dtype='<u4').reshape(-1, 16)[ix]
    assert len(np.unique(a['h'])) == len(u)
    ok = sig[:, -1] > 0
    print('short signatures', (~ok).sum())
    vals, cols, c = np.unique(sig[ok].ravel(), return_inverse=True, return_counts=True)
    print('max', c.max(), 'candidates', np.sum(c.astype('i8') ** 2), flush=True)
    cols = cols.reshape(-1, 16)
    ind = np.flatnonzero(ok)
    mat = csr_matrix((np.ones(cols.size, np.int8), cols.ravel(), np.arange(0, cols.size + 1, 16)), shape=(len(ind), len(vals)))
    other = mat.T.tocsr()
    close = ~ok
    n = 0
    for j in range(0, len(ind), 3000):
        co = (mat[j:j + 3000] @ other).tocoo()
        ids = (co.data >= 12) & (co.row + j < co.col)
        close[ind[co.row[ids] + j]] = True
        close[ind[co.col[ids]]] = True
        n += ids.sum()
    print('near pairs', n, 'removed', close.sum())
    print('before', len(np.unique(7 * u + g)))
    assert len(np.unique(7 * u + g)) == 338287
    np.savez('pool.npz', u=u, b=b, g=g, close=close, n=a['n'], pairs=n)
if __name__ == '__main__':
    prepare()
