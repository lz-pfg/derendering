"""Real kinetic typography from MMLottie-2M (OmniLottie, open HF dataset): download the 34 Lottie shards and keep files that
animate text letter by letter. Designers' After Effects text is usually converted to shapes on export, so a candidate is a
file whose description says it shows text/letters/words AND has >= 3 layers (or shape groups) with keyframed transforms.
python datasets/mmlottie_scan.py [--shards 0-33] -> data/mmlottie_kt/<shard>_<row>.json + data/mmlottie_kt/candidates.json"""
import os
import json
import re
import argparse
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'data', 'mmlottie'); OUT = os.path.join(HERE, '..', 'data', 'mmlottie_kt')
MOT = re.compile(r"(letters?|characters?|words?|text|typograph\w*)\b[^.]{0,100}\b(appear\w*|animat\w*|slid\w*|drop\w*|bounc\w*|fad\w*|pop\w*|"
                 r"reveal\w*|scal\w*|rotat\w*|fl[yi]\w*|mov\w*|assembl\w*|one by one|sequential\w*)", re.I)
Q = re.compile(r"['\"\u2018\u201c]([A-Za-z0-9][A-Za-z0-9 !?.,&'-]{2,30})['\"\u2019\u201d]")


def animated(tr):
    return any(isinstance(tr.get(k), dict) and tr[k].get('a') == 1 for k in ('p', 's', 'r', 'o', 'a'))


def unit_paths(L):
    """animated units: layers with keyframed transforms - in the main comp, or inside one precomp (After Effects exports often
    put per-letter layers in a precomp) - or animated groups of one shape layer; the largest set wins.
    Paths: ('L', i) main layer, ('A', asset, i) precomp layer, ('G', i, j) group j of main shape layer i."""
    sets = [[('L', i) for i, l in enumerate(L.get('layers', [])) if animated(l.get('ks', {}))]]
    for ai, a in enumerate(L.get('assets', []) or []):
        if a.get('layers'):
            sets.append([('A', ai, i) for i, l in enumerate(a['layers']) if animated(l.get('ks', {}))])
    for i, l in enumerate(L.get('layers', [])):
        if l.get('ty') == 4:
            sets.append([('G', i, j) for j, it in enumerate(l.get('shapes', [])) if it.get('ty') == 'gr' and
                         any(animated(x) for x in it.get('it', []) if x.get('ty') == 'tr')])
    return max(sets, key=len)


def units(L):
    return len(unit_paths(L))


def scan(shard):
    fn = f'data/Lottie/Lottie-{shard:05d}-of-00034.parquet'
    p = hf_hub_download('OmniLottie/MMLottie-2M', fn, repo_type='dataset', local_dir=D)
    t = pq.read_table(p, columns=['id', 'desc_en', 'motion_caption', 'keywords_en', 'lottie_json'])
    rows = []
    for i, (fid, de, mc, kw, j) in enumerate(zip(*(t.column(c).to_pylist() for c in ('id', 'desc_en', 'motion_caption', 'keywords_en', 'lottie_json')))):
        s = f'{de} {mc}'
        q = [x for x in Q.findall(s) if sum(c.isalnum() for c in x) >= 3]
        if not (MOT.search(s) and q):
            continue
        nl = max(sum(c.isalnum() for c in x) for x in q)
        try:
            L = json.loads(j)
        except Exception:
            continue
        u = units(L)
        if not max(3, 0.6 * nl) <= u <= 2 * nl + 4:          # about one animated unit per letter
            continue
        k = f'{shard:02d}_{i:05d}'
        open(os.path.join(OUT, k + '.json'), 'w').write(j)
        rows.append(dict(key=k, id=str(fid), units=u, w=L.get('w'), h=L.get('h'), fr=L.get('fr'), op=L.get('op'), ip=L.get('ip'),
                         n_layers=len(L.get('layers', [])), text=q, desc=str(de)[:400], motion=str(mc)[:400]))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--shards', default='0-33'); a = ap.parse_args()
    lo, hi = map(int, a.shards.split('-'))
    os.makedirs(OUT, exist_ok=True)
    cp = os.path.join(OUT, 'candidates.json')
    cand = json.load(open(cp)) if os.path.exists(cp) else {}
    for s in range(lo, hi + 1):
        if any(k.startswith(f'{s:02d}_') for k in cand) or str(s) in cand.get('_done', []):
            continue
        try:
            rows = scan(s)
        except Exception as e:
            print('shard', s, 'failed', str(e)[:200], flush=True); continue
        for r in rows:
            cand[r['key']] = r
        cand.setdefault('_done', []).append(str(s))
        json.dump(cand, open(cp, 'w'), indent=1)
        print('shard', s, 'candidates', len(rows), 'total', len(cand) - 1, flush=True)
