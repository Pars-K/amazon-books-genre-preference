import sys, gzip, json, csv, time, struct, hashlib, unicodedata
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from base import root
from audit import WORD
from freeze_analysis_data import assign_split
from writing_style import clean_body, sentence_parts
from phase2_patterns import URL
rules = json.loads((root / 'reports/phase2/data_v1_rules.json').read_text(encoding='utf8'))
D = root / 'data'
G = ['Thriller', 'Mystery', 'Romance', 'Science', 'Science Fiction', 'Fantasy', 'Philosophy']
fmt = struct.Struct('<16sIIB16s')

def process(chunk):
    out = bytearray()
    fe = bytearray()
    counts = [0] * 7
    txt = []
    for row, b, ix, g in chunk:
        a = json.loads(row)
        assert a['parent_asin'].encode() == b
        u = a['user_id']
        assert isinstance(u, str) and u.strip()
        key = hashlib.blake2b(u.encode(), digest_size=16).digest()
        tr = assign_split(key.hex(), rules) == 'train'
        counts[g] += 1
        if not tr:
            continue
        s = a['text'] if isinstance(a.get('text'), str) else ''
        n = len(WORD.findall(s))
        h = bytes(16)
        if n < 100:
            continue
        if tr:
            norm = ' '.join(unicodedata.normalize('NFKC', clean_body(s)[0]).casefold().split())
            h = hashlib.sha256(norm.encode()).digest()[:16]
        out.extend(fmt.pack(key, ix, n, g, h))
        body = URL.sub(' ', unicodedata.normalize('NFKC', clean_body(s)[0]))
        words = WORD.findall(body)
        sentences = sum((bool(WORD.search(t)) for t, _ in sentence_parts(body)))
        paragraphs = sum((bool(WORD.search(t)) for t in body.splitlines()))
        tt = a.get('title')
        title = len(WORD.findall(URL.sub(' ', clean_body(tt)[0]))) if isinstance(tt, str) else -1
        images = a.get('images')
        photos = len(images) if isinstance(images, list) else -1
        verified = a.get('verified_purchase')
        r = a.get('rating')
        vals = [a.get('timestamp') or 0, int(r) if r in (1, 2, 3, 4, 5) else -1, int(verified) if isinstance(verified, bool) else -1, photos, len(words), len(' '.join(body.split())), sentences, paragraphs, title, sum(map(len, words))]
        txt.append((' '.join(map(str, vals)), unicodedata.normalize('NFKC', clean_body(s)[0]).replace(chr(10), ' ').replace(chr(13), ' ')))
        w = WORD.findall(norm)
        sig = sorted({hash(q) & 4294967295 for q in zip(w, w[1:], w[2:], w[3:], w[4:])})[:16]
        fe.extend(struct.pack('<16I', *sig + [0] * (16 - len(sig))))
    return (out, fe, counts, txt)

def main():
    import os
    assert os.environ.get('PYTHONHASHSEED') == '619'
    t = time.monotonic()
    mp = {}
    with (D / 'genre_coverage/book_genres.csv').open(encoding='utf8') as f:
        for i, a in enumerate(csv.DictReader(f)):
            b = a['parent_asin'].encode()
            assert b not in mp
            mp[b] = (i, G.index(a['genre']))
    exp = json.loads((D / 'genre_coverage/reviews_summary.json').read_text(encoding='utf8'))['reviews']
    print(len(mp), sum(exp.values()), flush=True)
    mark = b'"parent_asin": "'

    def stream():
        batch = []
        with gzip.open(D / 'raw/Books.jsonl.gz', 'rb') as f:
            for n, line in enumerate(f, 1):
                j = line.rfind(mark)
                if j >= 0:
                    j += len(mark)
                    b = line[j:line.index(b'"', j)]
                else:
                    b = json.loads(line)['parent_asin'].encode()
                v = mp.get(b)
                if v is not None:
                    batch.append((line, b, *v))
                    if len(batch) >= 4000:
                        yield batch
                        batch = []
                if n % 3000000 == 0:
                    print(n, round(time.monotonic() - t), flush=True)
        assert n == rules['expected_source_rows']
        if batch:
            yield batch
    out = bytearray()
    ff = bytearray()
    cc = [0] * 7
    with ProcessPoolExecutor(max_workers=5) as ex:
        with open('raw.txt', 'w', encoding='utf8') as fh, open('body.txt', 'w', encoding='utf8') as ft:
            for r, fe, co, txt in ex.map(process, stream(), buffersize=12):
                ft.writelines((v + chr(10) for _, v in txt))
                fh.writelines((v + chr(10) for v, _ in txt))
                out.extend(r)
                ff.extend(fe)
                cc = [x + y for x, y in zip(co, cc)]
    assert cc == [exp[g] for g in G] and len(out) == 779228 * fmt.size
    Path('counts.bin').write_bytes(out)
    Path('feat.bin').write_bytes(ff)
    print(len(ff) // 64, round(time.monotonic() - t))
if __name__ == '__main__':
    main()
