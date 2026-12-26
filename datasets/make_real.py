"""REAL test set: designer kinetic typography from MMLottie-2M (accepted after datasets/mmlottie_stage2.py + review by eye,
data/mmlottie_kt/review.json), rendered by rlottie, cut to the program format of the benchmark:
 - resample to 24 fps; window of 48 frames ending a few frames after the text first comes to rest (complete, still)
 - crop to the text (union of ink over the window, 12% margin), scale into 384x160 on white
 - H.264 (libx264 CRF 23, yuv420p) -> data/kt_real/clip_XXX.mp4; clean frames -> clip_XXX.npz (for scoring)
 - ground truth per letter (animated unit): ink centroid per frame and start / end frame of its motion -> clip_XXX.json
python datasets/make_real.py"""
import os
import sys
import json
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottie import load
from rlottie_python import LottieAnimation
from mmlottie_stage2 import hide
from kt_app import h264_write
SRC = os.path.join(HERE, '..', 'data', 'mmlottie_kt'); OUT = os.path.join(HERE, '..', 'data', 'kt_real')
W, H, T, FPS = 384, 160, 48, 24


def rgba(L, idx):
    a = LottieAnimation.from_data(json.dumps(L))
    return np.stack([np.asarray(a.render_pillow_frame(frame_num=int(f)).convert('RGBA')).astype(np.float32) / 255. for f in idx])


def make(args):
    i, k = args
    L = load(os.path.join(SRC, k + '.json'))
    a = LottieAnimation.from_data(json.dumps(L)); tot = a.lottie_animation_get_totalframe(); fr = float(L.get('fr', 30))
    src_idx = np.minimum(np.round(np.arange(0, tot * 24 / fr) * fr / 24).astype(int), tot - 1)   # 24 fps timeline
    A = rgba(L, src_idx)
    ink = A[..., 3].reshape(len(A), -1).sum(1); mot = np.r_[np.inf, np.abs(np.diff(A[..., 3], axis=0)).reshape(len(A) - 1, -1).sum(1)]
    ok = (ink >= 0.97 * ink.max()) & (mot <= 0.01 * ink.max())
    still = [t for t in range(len(A) - 3) if ok[t:t + 3].all()]
    if not still:
        return k, None
    e = min(still[0] + 6, len(A) - 1)                       # a few rest frames at the end (the rest pose is visible)
    win = list(range(e - T + 1, e + 1))
    sel = [src_idx[max(t, 0)] for t in win]                 # before the start: hold frame 0
    A = rgba(L, sel)
    ys, xs = np.nonzero(A[..., 3].max(0) > 0.1)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    mw, mh = 0.12 * (x1 - x0), 0.12 * (y1 - y0) + 4
    x0, x1, y0, y1 = int(max(0, x0 - mw)), int(min(A.shape[2], x1 + mw)), int(max(0, y0 - mh)), int(min(A.shape[1], y1 + mh))
    s = min(W * 0.92 / (x1 - x0), H * 0.92 / (y1 - y0))
    def place(img):                                         # crop -> scale -> centre on the canvas
        c = cv2.resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_AREA)
        c = c.reshape(c.shape[:2] + img.shape[2:])
        out = np.zeros((H, W) + img.shape[2:], np.float32); oy, ox = (H - c.shape[0]) // 2, (W - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        return out
    P = np.stack([place(f) for f in A])
    rgb = P[..., :3] * P[..., 3:] + (1 - P[..., 3:])        # on white
    clean = (rgb * 255).round().astype(np.uint8)
    key = f'clip_{i:03d}'; os.makedirs(OUT, exist_ok=True)
    h264_write(clean, FPS, 23, os.path.join(OUT, key + '.mp4'))
    np.savez_compressed(os.path.join(OUT, key + '.npz'), frames=clean)
    # per-letter ground truth: ink of each animated unit = full render minus render without it
    st = json.load(open(os.path.join(SRC, 'stage2.json')))[k]
    units = []
    for b in st['boxes']:
        B = rgba(hide(L, tuple(b['u'])), sel)
        d = np.stack([place(np.abs(A[t, ..., 3] - B[t, ..., 3])[..., None])[..., 0] for t in range(T)])
        m = d.reshape(T, -1).sum(1)
        yy, xx = np.mgrid[:H, :W]
        cx = [(float((d[t] * xx).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
        cy = [(float((d[t] * yy).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
        rest = d[-1] > 0.2
        diff = [float(np.abs(d[t] - d[-1]).sum() / max(d[-1].sum(), 1)) for t in range(T)]     # 0 = at rest
        vis = [t for t in range(T) if m[t] >= 0.05 * max(m[-1], 1)]                              # letter visible
        moving = [t for t in range(T) if diff[t] > 0.05]
        start = next((t for t in moving if t in vis), vis[0] if vis and moving else None)       # motion of a visible letter
        units.append(dict(cx=cx, cy=cy, ink=[float(v) for v in m], appear=(vis[0] if vis else None), start=start,
                          end=(moving[-1] + 1 if moving else None), x_rest=cx[-1]))
    units.sort(key=lambda u: (u['x_rest'] if u['x_rest'] is not None else 1e9))
    if not any(u['start'] is not None for u in units):        # no letter moves in the window: not an entrance animation
        for e in ('.mp4', '.npz'):
            os.remove(os.path.join(OUT, key + e))
        return k, None
    meta = json.load(open(os.path.join(SRC, 'candidates.json')))[k]
    gt = dict(source=k, mmlottie_id=meta['id'], text_hint=meta.get('text'), fps=FPS, T=T, canvas=[W, H], window_src=[int(x) for x in sel],
              crop=[x0, y0, x1, y1], scale=s, codec=dict(name='libx264', crf=23), units=units, renderer='rlottie')
    json.dump(gt, open(os.path.join(OUT, key + '.json'), 'w'))
    return k, key


if __name__ == '__main__':
    acc = json.load(open(os.path.join(SRC, 'review.json')))['accepted']
    with Pool(24) as p:
        res = dict(p.imap_unordered(make, list(enumerate(acc))))
    json.dump(res, open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
    print(len(res), 'made', sum(v is not None for v in res.values()))
