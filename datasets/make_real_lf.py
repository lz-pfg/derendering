"""REAL test set, part 2: designer kinetic typography from LottieFiles (official MCP search, data/lottie_real; accepted by eye in
data/lottie_real/review.json), rendered by lottie-web (renderer/render_lottieweb.py: AE text animators need it), cut to the same clip
format and ground truth as datasets/make_real.py (MMLottie part):
 - animated units: (text files) every visible character of every text layer, isolated by an extra text animator that sets only
   that character's opacity to 0 (index range selector); (shape files) the glyph units of data/lottie_real/stage2.json
 - text region = union of unit ink at 24 probe frames; resample to 24 fps; window of 48 frames ending 6 frames after the text
   region first comes to rest
 - render at the scale that fits the region (12% margin) into 384x160; transparent parts composited on white (on near-black
   when the text is light); H.264 CRF 23 -> data/kt_real_lf/clip_XXX.mp4 + clean clip_XXX.npz
 - per unit: ink centroid per frame, start / end of its motion, rest x -> clip_XXX.json (same keys as data/kt_real)
python datasets/make_real_lf.py [--procs 6]"""
import os, sys, json, copy, argparse
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottieweb import LW
from mmlottie_stage2 import hide
from kt_app import h264_write
SRC = os.path.join(HERE, '..', 'data', 'lottie_real'); OUT = os.path.join(HERE, '..', 'data', 'kt_real_lf')
W, H, T, FPS = 384, 160, 48, 24
_R = None


def text_units(L):
    out = []
    comps = [('L', None, L.get('layers', []))] + [('A', a, A.get('layers', []) or []) for a, A in enumerate(L.get('assets', []))]
    for kind, a, layers in comps:
        for i, l in enumerate(layers):
            if l.get('ty') != 5:
                continue
            txt = (l.get('t', {}).get('d', {}).get('k') or [{}])[0].get('s', {}).get('t', '')
            out += [(('L', i) if kind == 'L' else ('A', a, i), c) for c, ch in enumerate(txt) if not ch.isspace() and ch != '\x03']
    return out


def _char(L, u):
    """character of a text unit stored as strings ['C', "('L', i)" or "('A', a, i)", "c"]"""
    import ast
    path, c = ast.literal_eval(u[1]), int(u[2])
    l = L['layers'][path[1]] if path[0] == 'L' else L['assets'][path[1]]['layers'][path[2]]
    return l['t']['d']['k'][0]['s']['t'][c]


def hide_unit(L, u):
    if u[0] != 'C':
        return hide(L, tuple(u))
    _, path, c = u
    M = copy.deepcopy(L)
    l = M['layers'][path[1]] if path[0] == 'L' else M['assets'][path[1]]['layers'][path[2]]
    sel = {"t": 0, "xe": {"a": 0, "k": 0}, "ne": {"a": 0, "k": 0}, "a": {"a": 0, "k": 100}, "b": 1, "rn": 0, "sh": 1,
           "s": {"a": 0, "k": c}, "e": {"a": 0, "k": c + 1}, "o": {"a": 0, "k": 0}, "r": 2, "sm": {"a": 0, "k": 100}}
    l['t'].setdefault('a', []).append({"nm": "hide", "s": sel, "a": {"o": {"a": 0, "k": 0}}})
    return M


def delta(A, B):
    """per-pixel change between two RGBA renders (premultiplied colour and alpha; works over opaque background layers)"""
    return np.maximum(np.abs(A[..., :3] * A[..., 3:] - B[..., :3] * B[..., 3:]).max(-1), np.abs(A[..., 3] - B[..., 3]))


def _set_out(o):
    global OUT
    OUT = o


def make(args):
    global _R
    i, k, kind = args
    try:
        if _R is None:
            _R = LW()
        r = _R
        L = json.load(open(os.path.join(SRC, 'json', k + '.json')))
        fr = float(L.get('fr', 30)); s0 = 240. / L['w']
        tot = int(r.load(L, s0))
        if kind == 'text':
            U = [('C', p, c) for p, c in text_units(L)][:80]
        else:
            U = [tuple(b['u']) for b in json.load(open(os.path.join(SRC, 'stage2.json')))[k]['boxes']]
        probe = np.linspace(0, tot - 1, min(tot, 24)).round()
        full = r.frames(L, probe, s0)
        reg = np.zeros(full.shape[1:3], bool); keep = []
        for u in U:
            d = delta(full, r.frames(hide_unit(L, u), probe, s0))
            if (d > 0.2).sum() >= 4:
                keep.append(u); reg |= d.max(0) > 0.2
        if len(keep) < 3:
            return k, dict(err='few visible units', n=len(keep))
        ys, xs = np.nonzero(reg)
        bx = np.array([xs.min(), xs.max() + 1, ys.min(), ys.max() + 1]) / s0          # text region, composition px
        src_idx = np.minimum(np.round(np.arange(0, tot * FPS / fr) * fr / FPS), tot - 1)
        A = r.frames(L, src_idx, s0)
        y0, y1, x0, x1 = [int(v * s0) for v in (bx[2], bx[3], bx[0], bx[1])]
        reg_a = A[:, y0:y1 + 1, x0:x1 + 1]
        ink = np.array([delta(f, reg_a[0]).sum() for f in reg_a])            # text ink = change from the first frame
        mot = np.r_[np.inf, [delta(reg_a[t], reg_a[t - 1]).sum() for t in range(1, len(A))]]
        scale = max(float(ink.max()), 1.0)
        ok = (ink >= 0.9 * scale) & (mot <= 0.02 * scale)
        still = [t for t in range(1, len(A) - 1) if ok[t:t + 3].all()]      # the last 2 frames count (short files settle at the end)
        if not still:
            return k, dict(err='never at rest')
        e = min(still[0] + 6, len(A) - 1)
        sel = [src_idx[max(t, 0)] for t in range(e - T + 1, e + 1)]
        mw, mh = 0.12 * (bx[1] - bx[0]), 0.12 * (bx[3] - bx[2]) + 4 / s0
        cx0, cx1, cy0, cy1 = max(0, bx[0] - mw), min(L['w'], bx[1] + mw), max(0, bx[2] - mh), min(L['h'], bx[3] + mh)
        s = min(W * 0.92 / (cx1 - cx0), H * 0.92 / (cy1 - cy0), 3.0)
        F = r.frames(L, sel, s)
        X0, Y0 = int(round((cx0 + cx1) / 2 * s - W / 2)), int(round((cy0 + cy1) / 2 * s - H / 2))
        def place(img):                                      # window of the s-scaled render centred on the region; outside the
            yi = np.clip(np.arange(Y0, Y0 + H), 0, img.shape[0] - 1)   # composition its border pixels are extended (solid backgrounds)
            xi = np.clip(np.arange(X0, X0 + W), 0, img.shape[1] - 1)
            return img[yi][:, xi].astype(np.float32)
        P = np.stack([place(f) for f in F])
        a = P[-1, ..., 3:]; lum = float((P[-1, ..., :3].mean(-1, keepdims=True) * a).sum() / max(a.sum(), 1))
        bg = 1.0 if lum < 0.6 else 0.08
        rgb = P[..., :3] * P[..., 3:] + bg * (1 - P[..., 3:])
        clean = (rgb * 255).round().astype(np.uint8)
        key = f'clip_{i:03d}'; os.makedirs(OUT, exist_ok=True)
        h264_write(clean, FPS, 23, os.path.join(OUT, key + '.mp4'))
        np.savez_compressed(os.path.join(OUT, key + '.npz'), frames=clean)
        units = []; yy, xx = np.mgrid[:H, :W]
        for u in keep:
            B = r.frames(hide_unit(L, u), sel, s)
            d = np.stack([place(delta(F[t], B[t])[..., None])[..., 0] for t in range(T)])
            m = d.reshape(T, -1).sum(1)
            if m[-1] <= 1:                                   # not part of the text at rest in this window
                continue
            cx = [(float((d[t] * xx).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
            cy = [(float((d[t] * yy).sum() / m[t]) if m[t] > 1 else None) for t in range(T)]
            diff = [float(np.abs(d[t] - d[-1]).sum() / max(d[-1].sum(), 1)) for t in range(T)]
            vis = [t for t in range(T) if m[t] >= 0.05 * max(m[-1], 1)]                          # letter visible
            moving = [t for t in range(T) if diff[t] > 0.05]
            start = next((t for t in moving if t in vis), vis[0] if vis and moving else None)   # motion of a visible letter
            units.append(dict(u=[str(v) for v in u], cx=cx, cy=cy, ink=[float(v) for v in m], appear=(vis[0] if vis else None),
                              start=start, end=(moving[-1] + 1 if moving else None), x_rest=cx[-1]))
        units.sort(key=lambda u: (u['x_rest'] if u['x_rest'] is not None else 1e9))
        if not any(u['start'] is not None for u in units):   # no letter moves in the window: not an entrance animation
            for ext in ('.mp4', '.npz'):
                os.remove(os.path.join(OUT, key + ext))
            return k, dict(err='no letter motion in window')
        meta = json.load(open(os.path.join(SRC, 'meta.json'))).get(k, {})
        hint = None
        if kind == 'text':                                   # the visible string: kept characters left to right
            hint = ''.join(_char(L, u['u']) for u in units)
        gt = dict(source='lottiefiles', lottiefiles_id=k, name=meta.get('name'), text_hint=hint or meta.get('name'), kind=kind, fps=FPS, T=T, canvas=[W, H],
                  window_src=[float(x) for x in sel], crop=[float(cx0), float(cy0), float(cx1), float(cy1)], scale=float(s), bg=bg,
                  codec=dict(name='libx264', crf=23), units=units, renderer='lottie-web 5 canvas')
        json.dump(gt, open(os.path.join(OUT, key + '.json'), 'w'))
        return k, key
    except Exception as ex:
        return k, dict(err=str(ex)[:150])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=6); ap.add_argument('--only', default='')
    ap.add_argument('--out', default=OUT); a = ap.parse_args(); OUT = a.out
    rv = json.load(open(os.path.join(SRC, 'review.json')))
    drop = rv.get('dropped_after_build', {})
    jobs = [(k, 'text') for k in rv['accepted_text'] if k not in drop] + [(k, 'shape') for k in rv['accepted_shape'] if k not in drop]
    A = json.load(open(os.path.join(SRC, 'textanim.json')))
    jobs += [(k, 'text' if k in A else 'shape') for k in rv.get('accepted_round2', []) if k not in drop]   # appended: old numbers stay
    jobs = [(i, k, t) for i, (k, t) in enumerate(jobs) if not a.only or k in a.only.split(',')]
    with Pool(a.procs, initializer=_set_out, initargs=(OUT,)) as p:
        res = dict(p.imap_unordered(make, jobs))
    ip = os.path.join(OUT, 'index.json'); old = json.load(open(ip)) if os.path.exists(ip) else {}
    old.update(res); os.makedirs(OUT, exist_ok=True); json.dump(old, open(ip, 'w'), indent=1)
    print(len(res), 'made', sum(isinstance(v, str) for v in res.values()), {k: v for k, v in res.items() if not isinstance(v, str)})
