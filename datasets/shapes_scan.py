"""Real staggered SHAPE animations from MMLottie-2M (local shards, data/mmlottie). Two steps:
 scan   - files whose caption says objects enter one by one / in sequence, that show no text (no text layer, no letter / word /
          text in the description) and have 3-16 animated units (datasets/mmlottie_scan.unit_paths) -> data/mmlottie_shapes/<key>.json
 stage2 - render with rlottie; every unit hidden in turn -> ink box at its most visible frame; keep files with >= 3 visible
          units that hold most of the moving ink and whose boxes barely overlap (one sprite per unit) -> stage2.json
python datasets/shapes_scan.py scan [--procs 12] ; python datasets/shapes_scan.py stage2 [--procs 24] [--max 4000]"""
import os, sys, json, re, argparse
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from mmlottie_scan import unit_paths
D = os.path.join(HERE, '..', 'data', 'mmlottie'); OUT = os.path.join(HERE, '..', 'data', 'mmlottie_shapes')
SEQ = re.compile(r"\b(one by one|one after (the )?another|sequential\w*|in sequence|stagger\w*|successive\w*|in succession|"
                 r"consecutive\w*|in turn|cascad\w*)\b", re.I)
TXT = re.compile(r"\b(letters?|characters?|words?|text|typograph\w*|title|caption|logo ?type|font|alphabet|numbers?|digits?)\b", re.I)


def has_text_layer(L):
    if any(l.get('ty') == 5 for l in L.get('layers', [])):
        return True
    return any(l.get('ty') == 5 for a in (L.get('assets') or []) for l in (a.get('layers') or []))


def scan(shard):
    import pyarrow.parquet as pq
    t = pq.read_table(os.path.join(D, 'data', 'Lottie', f'Lottie-{shard:05d}-of-00034.parquet'), columns=['id', 'desc_en', 'motion_caption', 'lottie_json'])
    rows = []
    for i, (fid, de, mc, j) in enumerate(zip(*(t.column(c).to_pylist() for c in ('id', 'desc_en', 'motion_caption', 'lottie_json')))):
        s = f'{de} {mc}'
        if not SEQ.search(s) or TXT.search(s):
            continue
        try:
            L = json.loads(j)
        except Exception:
            continue
        if has_text_layer(L):
            continue
        u = len(unit_paths(L))
        if not 3 <= u <= 16:
            continue
        k = f'{shard:02d}_{i:05d}'
        open(os.path.join(OUT, k + '.json'), 'w').write(j)
        rows.append(dict(key=k, id=str(fid), units=u, w=L.get('w'), h=L.get('h'), fr=L.get('fr'), desc=str(de)[:300], motion=str(mc)[:300]))
    return shard, rows


def stage2(k):
    from render_lottie import load
    from rlottie_python import LottieAnimation
    from mmlottie_stage2 import frames, hide
    try:
        L = load(os.path.join(OUT, k + '.json'))
        tot = LottieAnimation.from_data(json.dumps(L)).lottie_animation_get_totalframe()
        if tot < 12:
            return k, dict(ok=False, why='short')
        idx = np.linspace(0, tot - 1, min(tot, 24)).round().astype(int)
        full, _ = frames(L, idx)
        boxes = []
        for u in unit_paths(L)[:16]:
            B, _ = frames(hide(L, u), idx)
            d = np.abs(full - B)
            f = int(d.reshape(len(idx), -1).sum(1).argmax())
            ys, xs = np.nonzero(d[f] > 0.2)
            if len(ys) < 16:
                continue
            boxes.append(dict(u=list(u), f=int(idx[f]), x0=int(xs.min()), x1=int(xs.max()), y0=int(ys.min()), y1=int(ys.max()), ink=float(d[f].sum())))
        if len(boxes) < 3:
            return k, dict(ok=False, why='few units', n=len(boxes))
        area = lambda b: (b['x1'] - b['x0'] + 1) * (b['y1'] - b['y0'] + 1)
        def ov(a, b):
            w = max(0, min(a['x1'], b['x1']) - max(a['x0'], b['x0'])); h = max(0, min(a['y1'], b['y1']) - max(a['y0'], b['y0']))
            return w * h / max(1, min(area(a), area(b)))
        pairs = [(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:]]
        nov = sum(ov(a, b) > 0.3 for a, b in pairs)
        dom = sum(b['ink'] for b in boxes) / max(float(full.reshape(len(idx), -1).sum(1).max()), 1e-6)
        ok = nov <= len(pairs) // 10 and dom > 0.5
        return k, dict(ok=bool(ok), n=len(boxes), overlap=int(nov), dom=float(dom), tot=int(tot), boxes=boxes)
    except Exception as e:
        return k, dict(ok=False, why=str(e)[:120])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('step', choices=['scan', 'stage2']); ap.add_argument('--procs', type=int, default=12)
    ap.add_argument('--max', type=int, default=4000)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    cp = os.path.join(OUT, 'candidates.json')
    if a.step == 'scan':
        cand = {}
        with Pool(a.procs) as p:
            for s, rows in p.imap_unordered(scan, range(34)):
                cand.update({r['key']: r for r in rows}); print('shard', s, len(rows), 'total', len(cand), flush=True)
                json.dump(cand, open(cp, 'w'), indent=1)
    else:
        C = json.load(open(cp)); sp = os.path.join(OUT, 'stage2.json'); S = json.load(open(sp)) if os.path.exists(sp) else {}
        todo = [k for k in sorted(C) if k not in S][:a.max]
        with Pool(a.procs) as p:
            for i, (k, r) in enumerate(p.imap_unordered(stage2, todo)):
                S[k] = r
                if i % 100 == 0:
                    json.dump(S, open(sp, 'w'))
        json.dump(S, open(sp, 'w'))
        print(len(S), 'scored; pass', sum(v.get('ok', False) for v in S.values()))
