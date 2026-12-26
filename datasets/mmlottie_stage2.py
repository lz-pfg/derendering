"""Stage 2 of the real kinetic-typography set from MMLottie (after datasets/mmlottie_scan.py): keep files whose animated units are
glyphs in a row. Per candidate: render with rlottie; for every animated unit (top-level layer with keyframed transform, or
animated group of a shape layer) render the file with only that unit visible at its most-visible frame -> ink bbox. A file
passes if >= 3 units have glyph-like boxes (similar heights) whose centres lie on one line, ordered without big overlaps,
and these units hold most of the moving ink. Writes data/mmlottie_kt/stage2.json and a contact sheet per passing file."""
import os, sys, json, copy, argparse
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottie import load
from rlottie_python import LottieAnimation
from mmlottie_scan import unit_paths
D = os.path.join(HERE, '..', 'data', 'mmlottie_kt')


def frames(L, idx):
    a = LottieAnimation.from_data(json.dumps(L))
    tot = a.lottie_animation_get_totalframe()
    out = []
    for f in idx:
        im = np.asarray(a.render_pillow_frame(frame_num=int(min(f, tot - 1))).convert('RGBA'))
        out.append(im[..., 3].astype(np.float32) / 255.)
    return np.stack(out), tot


def hide(L, u):
    M = copy.deepcopy(L)
    if u[0] == 'L':
        M['layers'][u[1]]['hd'] = True
    elif u[0] == 'A':
        M['assets'][u[1]]['layers'][u[2]]['hd'] = True
    else:
        M['layers'][u[1]]['shapes'][u[2]]['hd'] = True
    return M


def work(k):
    try:
        L = load(os.path.join(D, k + '.json'))
        tot = LottieAnimation.from_data(json.dumps(L)).lottie_animation_get_totalframe()
        idx = np.linspace(0, tot - 1, min(tot, 24)).round().astype(int)
        U = unit_paths(L)[:60]
        boxes = []
        full, _ = frames(L, idx)
        for u in U:
            B, _ = frames(hide(L, u), idx)
            d = np.abs(full - B)
            f = int(d.reshape(len(idx), -1).sum(1).argmax())
            ys, xs = np.nonzero(d[f] > 0.2)
            if len(ys) < 8:
                continue
            boxes.append(dict(u=list(u), f=int(idx[f]), x0=int(xs.min()), x1=int(xs.max()), y0=int(ys.min()), y1=int(ys.max()), ink=float(d[f].sum())))
        if len(boxes) < 3:
            return k, dict(ok=False, why='few units', n=len(boxes))
        h = np.array([b['y1'] - b['y0'] + 1 for b in boxes], float); cy = np.array([(b['y0'] + b['y1']) / 2 for b in boxes])
        w = np.array([b['x1'] - b['x0'] + 1 for b in boxes], float)
        H = np.median(h)
        row = (np.abs(cy - np.median(cy)) < 0.35 * H) & (h > 0.4 * H) & (h < 2.2 * H) & (w < 2.5 * H)
        rb = sorted([b for b, r in zip(boxes, row) if r], key=lambda b: b['x0'])
        ov = sum(max(0, min(a['x1'], b['x1']) - max(a['x0'], b['x0'])) / max(1, min(a['x1'] - a['x0'], b['x1'] - b['x0'])) > 0.5 for a, b in zip(rb, rb[1:]))
        share = sum(b['ink'] for b in rb) / max(sum(b['ink'] for b in boxes), 1e-6)
        dom = sum(b['ink'] for b in rb) / max(float(full.reshape(len(idx), -1).sum(1).max()), 1e-6)   # text is the subject
        ok = len(rb) >= 3 and ov <= len(rb) // 4 and share > 0.6 and dom > 0.5
        return k, dict(ok=bool(ok), n=len(boxes), row=len(rb), overlap=int(ov), share=float(share), dom=float(dom), H=float(H), tot=int(tot), boxes=rb)
    except Exception as e:
        return k, dict(ok=False, why=str(e)[:120])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=24); ap.add_argument('--prefix', default='')
    a = ap.parse_args()
    C = {k: v for k, v in json.load(open(os.path.join(D, 'candidates.json'))).items() if k != '_done' and k.startswith(a.prefix)}
    sp = os.path.join(D, 'stage2.json'); S = json.load(open(sp)) if os.path.exists(sp) else {}
    todo = [k for k in C if k not in S]
    with Pool(a.procs) as p:
        for i, (k, r) in enumerate(p.imap_unordered(work, todo)):
            S[k] = r
            if i % 50 == 0:
                json.dump(S, open(sp, 'w'))
    json.dump(S, open(sp, 'w'))
    print(len(S), 'scored; pass', sum(v.get('ok', False) for v in S.values()))
