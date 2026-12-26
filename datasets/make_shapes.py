"""Real staggered SHAPE animations (MMLottie, datasets/shapes_scan.py stage2 passes), cut like datasets/make_real.py:
24 fps, 48-frame window ending 6 frames after the whole animation first comes to rest, crop to the ink (12% margin) scaled
into 256x256 on white, H.264 CRF 23 -> data/kt_shapes/clip_XXX.mp4 + clean frames + rest masks of the units (oracle
segmentation) clip_XXX.npz; per unit: ink centroid per frame, start / end of its motion -> clip_XXX.json.
python datasets/make_shapes.py [--n 120] [--procs 24]"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottie import load
from rlottie_python import LottieAnimation
from mmlottie_stage2 import hide
from make_real import rgba
from kt_app import h264_write
SRC = os.path.join(HERE, '..', 'data', 'mmlottie_shapes'); OUT = os.path.join(HERE, '..', 'data', 'kt_shapes')
W, H, T, FPS = 256, 256, 48, 24


def make(args):
    i, k = args
    try:
        L = load(os.path.join(SRC, k + '.json'))
        a = LottieAnimation.from_data(json.dumps(L)); tot = a.lottie_animation_get_totalframe(); fr = float(L.get('fr', 30))
        src_idx = np.minimum(np.round(np.arange(0, tot * 24 / fr) * fr / 24).astype(int), tot - 1)
        A = rgba(L, src_idx)
        ink = A[..., 3].reshape(len(A), -1).sum(1); mot = np.r_[np.inf, np.abs(np.diff(A[..., 3], axis=0)).reshape(len(A) - 1, -1).sum(1)]
        ok = (ink >= 0.97 * ink.max()) & (mot <= 0.01 * ink.max())
        still = [t for t in range(len(A) - 3) if ok[t:t + 3].all()]
        if not still:
            return k, None
        e = min(still[0] + 6, len(A) - 1)
        sel = [src_idx[max(t, 0)] for t in range(e - T + 1, e + 1)]
        A = rgba(L, sel)
        ys, xs = np.nonzero(A[..., 3].max(0) > 0.1)
        if not len(ys):
            return k, None
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        mw, mh = 0.12 * (x1 - x0) + 2, 0.12 * (y1 - y0) + 2
        x0, x1, y0, y1 = int(max(0, x0 - mw)), int(min(A.shape[2], x1 + mw)), int(max(0, y0 - mh)), int(min(A.shape[1], y1 + mh))
        s = min(W * 0.92 / (x1 - x0), H * 0.92 / (y1 - y0))
        def place(img):
            c = cv2.resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_AREA)
            c = c.reshape(c.shape[:2] + img.shape[2:])
            out = np.zeros((H, W) + img.shape[2:], np.float32); oy, ox = (H - c.shape[0]) // 2, (W - c.shape[1]) // 2
            out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
            return out
        P = np.stack([place(f) for f in A])
        clean = ((P[..., :3] * P[..., 3:] + (1 - P[..., 3:])) * 255).round().astype(np.uint8)
        st = json.load(open(os.path.join(SRC, 'stage2.json')))[k]
        units, masks = [], []
        yy, xx = np.mgrid[:H, :W]
        for b in st['boxes']:
            B = rgba(hide(L, tuple(b['u'])), sel)
            d = np.stack([place(np.abs(A[t, ..., 3] - B[t, ..., 3])[..., None])[..., 0] for t in range(T)])
            m = d.reshape(T, -1).sum(1)
            if m[-1] <= 8:                                    # not visible at rest in this window
                continue
            cx = [(float((d[t] * xx).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
            cy = [(float((d[t] * yy).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
            diff = [float(np.abs(d[t] - d[-1]).sum() / max(d[-1].sum(), 1)) for t in range(T)]
            vis = [t for t in range(T) if m[t] >= 0.05 * max(m[-1], 1)]
            moving = [t for t in range(T) if diff[t] > 0.05]
            start = next((t for t in moving if t in vis), vis[0] if vis and moving else None)
            units.append(dict(u=[str(v) for v in b['u']], cx=cx, cy=cy, ink=[float(v) for v in m], appear=(vis[0] if vis else None),
                              start=start, end=(moving[-1] + 1 if moving else None)))
            masks.append(d[-1] > 0.2)
        moving_units = [u for u in units if u['start'] is not None]
        if len(moving_units) < 3:
            return k, None
        key = f'clip_{i:03d}'; os.makedirs(OUT, exist_ok=True)
        h264_write(clean, FPS, 23, os.path.join(OUT, key + '.mp4'))
        np.savez_compressed(os.path.join(OUT, key + '.npz'), frames=clean, masks=np.stack(masks))
        meta = json.load(open(os.path.join(SRC, 'candidates.json')))[k]
        json.dump(dict(source=k, mmlottie_id=meta['id'], desc=meta.get('desc'), motion=meta.get('motion'), fps=FPS, T=T, canvas=[W, H],
                       window_src=[int(x) for x in sel], crop=[x0, y0, x1, y1], scale=s, codec=dict(name='libx264', crf=23), units=units,
                       renderer='rlottie'), open(os.path.join(OUT, key + '.json'), 'w'))
        return k, key
    except Exception as ex:
        return k, dict(err=str(ex)[:150])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=120); ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args()
    S = json.load(open(os.path.join(SRC, 'stage2.json')))
    acc = sorted(k for k, v in S.items() if v.get('ok'))
    rng = np.random.default_rng(0); acc = [acc[j] for j in rng.permutation(len(acc))]       # random sample across shards
    res, made, i = {}, 0, 0
    with Pool(a.procs) as p:
        while made < a.n and i < len(acc):
            batch = acc[i:i + a.procs * 2]
            for k, v in p.imap(make, [(i + j, kk) for j, kk in enumerate(batch)]):
                res[k] = v; made += isinstance(v, str)
            i += len(batch)
    os.makedirs(OUT, exist_ok=True); json.dump(res, open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
    print(len(res), 'tried', made, 'made')
