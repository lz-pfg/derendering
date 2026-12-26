"""Background plates of the REAL sets: every
clip re-rendered from its Lottie file with ALL animated text units hidden (same window, crop, scale and background as
datasets/make_real.py / datasets/make_real_lf.py) -> <set>/plate_XXX.npz (frames uint8 [T,H,W,3]): the decorations and other layers alone.
python datasets/make_plates.py mm|lf [--procs 8]"""
import os, sys, json, ast, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from mmlottie_stage2 import hide
W, H = 384, 160
_R = None


def unit(u):
    """stored unit (strings) -> the tuple hide / hide_unit take"""
    if u[0] == 'C':
        return ('C', ast.literal_eval(u[1]), int(u[2]))
    return tuple(int(v) if str(v).lstrip('-').isdigit() else v for v in u)


def plate_mm(key):
    from render_lottie import load
    from make_real import rgba
    D = os.path.join(HERE, '..', 'data', 'kt_real'); g = json.load(open(os.path.join(D, key + '.json')))
    L = load(os.path.join(HERE, '..', 'data', 'mmlottie_kt', g['source'] + '.json'))
    for b in json.load(open(os.path.join(HERE, '..', 'data', 'mmlottie_kt', 'stage2.json')))[g['source']]['boxes']:
        L = hide(L, tuple(b['u']))
    A = rgba(L, g['window_src'])
    x0, y0, x1, y1 = g['crop']; s = g['scale']
    def place(img):                                         # as datasets/make_real.py
        c = cv2.resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_AREA)
        c = c.reshape(c.shape[:2] + img.shape[2:])
        out = np.zeros((H, W) + img.shape[2:], np.float32); oy, ox = (H - c.shape[0]) // 2, (W - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        return out
    P = np.stack([place(f) for f in A])
    return D, (P[..., :3] * P[..., 3:] + (1 - P[..., 3:]))


def plate_lf(key):
    global _R
    from render_lottieweb import LW
    from make_real_lf import hide_unit
    if _R is None:
        _R = LW()
    D = os.path.join(HERE, '..', 'data', 'kt_real_lf'); g = json.load(open(os.path.join(D, key + '.json')))
    L = json.load(open(os.path.join(HERE, '..', 'data', 'lottie_real', 'json', g['lottiefiles_id'] + '.json')))
    units = ast.literal_eval(g['units']) if isinstance(g['units'], str) else g['units']
    for u in units:
        L = hide_unit(L, unit(u['u']))
    s = g['scale']; cx0, cy0, cx1, cy1 = g['crop']
    F = _R.frames(L, g['window_src'], s)
    X0, Y0 = int(round((cx0 + cx1) / 2 * s - W / 2)), int(round((cy0 + cy1) / 2 * s - H / 2))
    def place(img):                                         # as datasets/make_real_lf.py
        yi = np.clip(np.arange(Y0, Y0 + H), 0, img.shape[0] - 1); xi = np.clip(np.arange(X0, X0 + W), 0, img.shape[1] - 1)
        return img[yi][:, xi].astype(np.float32)
    P = np.stack([place(f) for f in F])
    return D, (P[..., :3] * P[..., 3:] + g['bg'] * (1 - P[..., 3:]))


def work(args):
    which, key = args
    try:
        D, rgb = (plate_mm if which == 'mm' else plate_lf)(key)
        pl = (rgb * 255).round().astype(np.uint8)
        np.savez_compressed(os.path.join(D, key.replace('clip', 'plate') + '.npz'), frames=pl)
        clean = np.load(os.path.join(D, key + '.npz'))['frames'].astype(np.float32)
        bg = np.median(np.concatenate([clean[-1, :4].reshape(-1, 3), clean[-1, -4:].reshape(-1, 3)]), 0)
        deco = np.abs(pl.astype(np.float32) - bg).max(-1) > 24             # plate pixels that are not plain background
        txt = np.abs(pl.astype(np.float32) - clean).max(-1) > 24           # pixels the text changes
        return key, dict(deco=float(deco.mean()), deco_last=float(deco[-1].mean()), text_last=float(txt[-1].mean()),
                         deco_moves=float(np.abs(np.diff(pl.astype(np.float32), axis=0)).max(-1).__gt__(24).mean()))
    except Exception as ex:
        return key, dict(err=str(ex)[:200])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('which', choices=['mm', 'lf']); ap.add_argument('--procs', type=int, default=8)
    a = ap.parse_args()
    D = os.path.join(HERE, '..', 'data', 'kt_real' if a.which == 'mm' else 'kt_real_lf')
    keys = sorted(f[:-4] for f in os.listdir(D) if f.startswith('clip_') and f.endswith('.npz'))
    with Pool(a.procs) as p:
        res = dict(p.imap_unordered(work, [(a.which, k) for k in keys]))
    json.dump(res, open(os.path.join(D, 'plates.json'), 'w'), indent=1)
    ok = [v for v in res.values() if 'err' in v]
    m = lambda f: float(np.mean([v[f] for v in res.values() if f in v]))
    print(a.which, len(res), 'errors', len(ok), {f: round(m(f), 4) for f in ('deco', 'deco_last', 'text_last', 'deco_moves')},
          'clips with decorations', sum(v.get('deco_last', 0) > 0.005 for v in res.values()))
