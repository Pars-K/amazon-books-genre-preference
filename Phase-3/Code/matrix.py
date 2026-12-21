from base import *
import numpy as np, re, time
from scipy.sparse import csr_matrix, save_npz
from array import array
from collections import Counter
from phase2_patterns import URL
from audit import WORD

def wordgrams(s):
    return WORD.findall(URL.sub(' ', s).casefold())
if __name__ == '__main__':
    name = sys.argv[1]
    n = 307891
    ids = []
    cols = array('i')
    v = array('i')
    ptr = [0]
    code = {}
    gen = wordgrams
    t = time.time()
    with open('selected.txt', encoding='utf8') as src:
        for row in src:
            i, doc = row.split('\t', 1)
            ids.append(int(i))
            c = Counter(gen(doc))
            cols.extend((code.setdefault(w, len(code)) for w in c))
            v.extend(c.values())
            ptr.append(len(v))
            if len(ids) % 100000 == 0:
                print(len(ids), len(v), time.time() - t)
    assert sorted(ids) == list(range(n))
    idx = np.empty(len(code), np.int32)
    for j, k in enumerate(sorted(code)):
        idx[code[k]] = j
    x = csr_matrix((np.frombuffer(v, dtype='i'), idx[np.frombuffer(cols, dtype='i')], np.array(ptr)), shape=(n, len(code)))[np.argsort(ids)]
    x.sort_indices()
    print(name, x.shape, x.nnz, (x.getnnz(1) == 0).sum(), time.time() - t)
    save_npz(name + '.npz', x, compressed=False)
