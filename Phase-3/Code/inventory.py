from scan2 import *
from collections import Counter
mp = {r['parent_asin'].encode(): i for i, r in enumerate(csv.DictReader(open(D / 'genre_coverage/book_genres.csv', encoding='utf8')))}
keys = Counter()
mark = b'"parent_asin": "'
with gzip.open(D / 'raw/meta_Books.jsonl.gz', 'rb') as f, open('catalog.jsonl', 'w', encoding='utf8') as dst:
    for n, row in enumerate(f, 1):
        if n % 500000 == 0:
            print(n, flush=True)
        j = row.rfind(mark)
        if j >= 0:
            j += len(mark)
            b = row[j:row.index(b'"', j)]
        else:
            b = json.loads(row)['parent_asin'].encode()
        if b not in mp:
            continue
        a = json.loads(row)
        assert a['parent_asin'].encode() == b
        d = a.get('details') or {}
        keys.update(d.keys())
        name = (a.get('author') or {}).get('name', '') if isinstance(a.get('author'), dict) else ''
        print(json.dumps([mp[b], {k: v for k, v in d.items() if len(str(v)) < 350 and 'rank' not in k.lower()}, name, a.get('store'), a.get('title'), [k for k, v in a.items() if v]]), file=dst)
print(keys.most_common(38))
