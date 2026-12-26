"""Is per-letter timing identifiable on REAL designer clips from an exact base?
Base: every letter (animated unit) as its exact rest-pose RGBA sprite, rendered from the Lottie file with all other units
hidden and un-mixed against the render with all units hidden (rlottie for MMLottie, lottie-web for LottieFiles; same window,
crop and scale as datasets/make_real.py / datasets/make_real_lf.py); background = the true per-frame plate (datasets/make_plates.py).
The sprites are the true letters, so starts are scored 1:1 against the true starts (no glyph-to-letter mapping).
Tracks: kt_fit.track on the H.264 clip. Estimators on the same tracks (as experiments/absorb_law.py / track_delays.py):
 U uniform program, Dimg per-letter starts picked by re-render error, Dtrk per-letter starts from rest-relative tracks only,
 onset (first frame a track leaves its own rest value).
Conditions: O2 exact sprites + plate (primary) | O3d1, O3d2 = O2 with the layout scaled by a size error of 1 / 2 px about
the text centre | O1 exact sprites + flat background.
python experiments/oracle_timing.py sprites mm|lf [--procs n]          (CPU) -> outputs/crit3/osprites/<set>_<clip>.npz
python experiments/oracle_timing.py run mm|lf [--shard i --nshard n]   (GPU) -> outputs/crit3/oracle_<set>_s<i>.json + tracks
python experiments/oracle_timing.py summary"""
import os
import sys
import json
import glob
import re
import argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
OUT = os.path.join(ROOT, 'outputs', 'crit3'); SPR = os.path.join(OUT, 'osprites')
SETS = dict(mm=os.path.join(ROOT, 'data', 'kt_real'), lf=os.path.join(ROOT, 'data', 'kt_real_lf'), shapes=os.path.join(ROOT, 'data', 'kt_shapes'),
            ft=os.path.join(ROOT, 'data', 'kt_footage'))                   # LottieFiles text over DAVIS footage
CONDS = (('O2', True, 0), ('O3d1', True, 1), ('O3d2', True, 2), ('O1', False, 0),      # name, plate, size error (px)
         ('O3r1', True, 'r1'), ('O3r2', True, 'r2'))   # relative error, 1 / 2 px of a HTXT-high text block
HTXT = 61.0                                             # median block height of the exact-base text clips (MM + LF, n 109)
W, H = 384, 160
_R = None


def unmix(O, P):
    """O: RGBA of the unit over the rest (others hidden), P: RGBA with all units hidden -> the unit's straight RGBA"""
    Pa, Oa = P[..., 3:], O[..., 3:]
    a = np.clip((Oa - Pa) / np.clip(1 - Pa, 1e-3, None), 0, 1)
    c = np.clip((O[..., :3] * Oa - P[..., :3] * Pa * (1 - a)) / np.clip(a, 1e-3, None), 0, 1)
    a = np.where(a < 0.01, 0, a)
    return np.concatenate([c * (a > 0), a], -1)


def sprites_mm(key):
    from render_lottie import load
    from make_real import rgba
    from mmlottie_stage2 import hide
    D = SETS['mm']; g = json.load(open(os.path.join(D, key + '.json')))
    L = load(os.path.join(ROOT, 'data', 'mmlottie_kt', g['source'] + '.json'))
    boxes = json.load(open(os.path.join(ROOT, 'data', 'mmlottie_kt', 'stage2.json')))[g['source']]['boxes']
    x0, y0, x1, y1 = g['crop']; s = g['scale']; last = [g['window_src'][-1]]
    def place(img):                                         # as datasets/make_real.py
        c = __import__('cv2').resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))),
                                     interpolation=__import__('cv2').INTER_AREA)
        c = c.reshape(c.shape[:2] + img.shape[2:])
        out = np.zeros((H, W) + img.shape[2:], np.float32); oy, ox = (H - c.shape[0]) // 2, (W - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        return out
    def hide_all(M, keep):
        for j, b in enumerate(boxes):
            if j != keep:
                M = hide(M, tuple(b['u']))
        return M
    full = place(rgba(L, last)[0]); P = place(rgba(hide_all(L, -1), last)[0])
    yy, xx = np.mgrid[:H, :W]; units = []
    for j, b in enumerate(boxes):
        d = np.abs(full[..., 3] - place(rgba(hide(L, tuple(b['u'])), last)[0])[..., 3]); m = d.sum()
        units.append((float((d * xx).sum() / m) if m > 1 else None, unmix(place(rgba(hide_all(L, j), last)[0]), P)))
    units.sort(key=lambda u: u[0] if u[0] is not None else 1e9)                       # the order of datasets/make_real.py
    return g, [u[0] for u in units], np.stack([u[1] for u in units]), P[..., :3] * P[..., 3:] + (1 - P[..., 3:])


def sprites_lf(key):
    global _R
    from render_lottieweb import LW
    from make_real_lf import hide_unit
    from make_plates import unit
    if _R is None:
        _R = LW()
    D = SETS['lf']; g = json.load(open(os.path.join(D, key + '.json')))
    L = json.load(open(os.path.join(ROOT, 'data', 'lottie_real', 'json', g['lottiefiles_id'] + '.json')))
    U = [unit(u['u']) for u in g['units']]
    s = g['scale']; cx0, cy0, cx1, cy1 = g['crop']; last = [g['window_src'][-1]]
    X0, Y0 = int(round((cx0 + cx1) / 2 * s - W / 2)), int(round((cy0 + cy1) / 2 * s - H / 2))
    def place(img):                                         # as datasets/make_real_lf.py
        yi = np.clip(np.arange(Y0, Y0 + H), 0, img.shape[0] - 1); xi = np.clip(np.arange(X0, X0 + W), 0, img.shape[1] - 1)
        return img[yi][:, xi].astype(np.float32)
    def hide_all(keep):
        M = L
        for j, u in enumerate(U):
            if j != keep:
                M = hide_unit(M, u)
        return M
    P = place(_R.frames(hide_all(-1), last, s)[0]); yy, xx = np.mgrid[:H, :W]; xr, S = [], []
    for j in range(len(U)):
        sp = unmix(place(_R.frames(hide_all(j), last, s)[0]), P); m = sp[..., 3].sum()
        xr.append(float((sp[..., 3] * xx).sum() / m) if m > 1 else None); S.append(sp)
    return g, xr, np.stack(S), P[..., :3] * P[..., 3:] + g['bg'] * (1 - P[..., 3:])


def sprites_shapes(key):
    """Exact per-unit sprites of the real shape animations (data/kt_shapes, datasets/make_shapes.py), as sprites_mm;
    also writes the true per-frame plate (all units hidden) next to the clip."""
    import cv2
    from render_lottie import load
    from make_real import rgba
    from mmlottie_stage2 import hide
    D = SETS['shapes']; g = json.load(open(os.path.join(D, key + '.json'))); src = os.path.join(ROOT, 'data', 'mmlottie_shapes')
    L = load(os.path.join(src, g['source'] + '.json'))
    boxes = json.load(open(os.path.join(src, 'stage2.json')))[g['source']]['boxes']
    x0, y0, x1, y1 = g['crop']; s = g['scale']; sel = list(g['window_src']); Hs, Ws = g['canvas'][1], g['canvas'][0]
    def place(img):                                         # as datasets/make_shapes.py
        c = cv2.resize(img[y0:y1, x0:x1], (max(1, int(round((x1 - x0) * s))), max(1, int(round((y1 - y0) * s)))), interpolation=cv2.INTER_AREA)
        c = c.reshape(c.shape[:2] + img.shape[2:])
        out = np.zeros((Hs, Ws) + img.shape[2:], np.float32); oy, ox = (Hs - c.shape[0]) // 2, (Ws - c.shape[1]) // 2
        out[oy:oy + c.shape[0], ox:ox + c.shape[1]] = c
        return out
    def hide_all(keep):
        M = L
        for b in boxes:
            if tuple(str(v) for v in b['u']) != keep:
                M = hide(M, tuple(b['u']))
        return M
    Lp = hide_all(None)
    pf = os.path.join(D, key.replace('clip', 'plate') + '.npz')
    if not os.path.exists(pf):
        Pt = np.stack([place(f) for f in rgba(Lp, sel)])
        np.savez_compressed(pf, frames=((Pt[..., :3] * Pt[..., 3:] + (1 - Pt[..., 3:])) * 255).round().astype(np.uint8))
    P = place(rgba(Lp, [sel[-1]])[0]); xx = np.arange(Ws)[None]; xr, S = [], []
    for u in g['units']:
        sp = unmix(place(rgba(hide_all(tuple(u['u'])), [sel[-1]])[0]), P); m = sp[..., 3].sum()
        xr.append(float((sp[..., 3] * xx).sum() / m) if m > 1 else None); S.append(sp)
    return g, xr, np.stack(S), P[..., :3] * P[..., 3:] + (1 - P[..., 3:])


def zorder(S, plate, clean):
    """bottom-to-top drawing order of the units: for every pair that overlaps at rest, the order that reproduces the clean
    rest frame on the overlap (Lottie layer order is not the left-to-right unit order, e.g. stacked duplicate text layers)"""
    n, a = len(S), S[..., 3]; above = {j: set() for j in range(n)}         # above[j]: units drawn after (on top of) j
    over = lambda top, bot: top[..., :3] * top[..., 3:] + (bot[..., :3] * bot[..., 3:] + plate * (1 - bot[..., 3:])) * (1 - top[..., 3:])
    for i in range(n):
        for j in range(i + 1, n):
            ov = (a[i] > 0.05) & (a[j] > 0.05)
            if ov.sum() < 5:
                continue
            e_ij = np.abs(over(S[i], S[j]) - clean)[ov].sum(); e_ji = np.abs(over(S[j], S[i]) - clean)[ov].sum()
            (above[j].add(i) if e_ij < e_ji else above[i].add(j))
    order, left = [], set(range(n))
    while left:                                             # topological sort, lowest index first; a cycle falls back to index order
        free = [j for j in sorted(left) if not any(j in above[k] for k in left)]
        j = free[0] if free else min(left)
        order.append(j); left.remove(j)
    return order


def sprite_work(args):
    which, key = args
    try:
        g, xr, S, plate_rest = dict(mm=sprites_mm, lf=sprites_lf, shapes=sprites_shapes)[which](key)
        clean = np.load(os.path.join(SETS[which], key + '.npz'))['frames'][-1].astype(np.float32) / 255.
        z = zorder(S, plate_rest, clean)
        comp = plate_rest.copy()
        for sp in S[z]:                                     # the oracle base at rest vs the clean rest frame
            comp = sp[..., :3] * sp[..., 3:] + comp * (1 - sp[..., 3:])
        mse = float(((comp - clean) ** 2).mean())
        gx = [u['x_rest'] if 'x_rest' in u else u['cx'][-1] for u in g['units']]
        dx = max((abs(a - b) for a, b in zip(xr, gx) if a is not None and b is not None), default=0.)
        np.savez_compressed(os.path.join(SPR, f'{which}_{key}.npz'), rgba=S.astype(np.float16), z=np.array(z), x_rest=np.array([np.nan if v is None else v for v in xr]))
        return key, dict(n=len(S), psnr_rest=float(10 * np.log10(1 / max(mse, 1e-10))), max_dx=float(dx), n_gt=len(gx))
    except Exception as ex:
        return key, dict(err=str(ex)[:200])


class OracleRenderer:
    """kt_fit.Renderer with given RGBA sprites [N,H,W,4] (exact letters), optional per-frame plate, layout scaled by a size error"""
    def __init__(self, rgba, dev, plate=None, bg=(1., 1., 1.), delta=0, z=None):
        import torch, torch.nn.functional as F
        import kt_fit as K
        self.__class__ = type('OR', (K.Renderer,), dict(render=lambda s, th: K.Renderer.render(s, th[:, s.zidx])))
        self.dev, self.H, self.W = dev, rgba.shape[1], rgba.shape[2]
        self.prog = dict(glow=None, shadow=None, canvas=[self.W, self.H])
        v, u = torch.meshgrid(torch.arange(self.H, device=dev, dtype=torch.float32), torch.arange(self.W, device=dev, dtype=torch.float32), indexing='ij')
        self.uv = torch.stack([u, v], -1)
        self.bg = torch.tensor(bg, dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        if plate is not None:
            self.plate = plate
        A = rgba[..., 3].max(0)
        ys, xs = np.nonzero(A > 0.1)
        if len(ys) == 0:                                    # no letter visible at rest (failed isolation): nothing to track
            self.sprites, self.centres, self.keep, self.N, self.zidx = [], [], [], 0, torch.zeros(0, dtype=torch.long, device=dev)
            return
        h = ys.max() + 1 - ys.min(); Xc, Yc = (xs.min() + xs.max() + 1) / 2, (ys.min() + ys.max() + 1) / 2
        f = (h + delta) / h
        self.sprites, self.centres, self.keep = [], [], []
        for i, sp in enumerate(rgba):
            ys, xs = np.nonzero(sp[..., 3] > 0.02)
            if len(ys) < 4:
                continue
            a0, a1, r0, r1 = max(0, xs.min() - 4), min(self.W, xs.max() + 5), max(0, ys.min() - 4), min(self.H, ys.max() + 5)
            t = torch.tensor(np.ascontiguousarray(sp[r0:r1, a0:a1]), dtype=torch.float32, device=dev).permute(2, 0, 1)
            if delta:
                t = F.interpolate(t[None], scale_factor=f, mode='bilinear', align_corners=False)[0].clamp(0, 1)
            X, Y = (a0 + a1) / 2, (r0 + r1) / 2
            self.sprites.append(t); self.centres.append((Xc + (X - Xc) * f, Yc + (Y - Yc) * f)); self.keep.append(i)
        self.N = len(self.sprites)
        zk = [self.keep.index(i) for i in (range(len(rgba)) if z is None else z) if i in self.keep]     # drawn bottom to top
        self.sprites, self.centres = [self.sprites[k] for k in zk], [self.centres[k] for k in zk]
        self.zidx = torch.tensor(zk, device=dev)


def video_base(mode, F, P, rgba):
    """Per-letter sprites built from the video's rest frame F (HxWx3, [0,1]).
    v1: exact per-letter alpha (Lottie render) + colour from F, un-mixed with the true plate P;
    v2: alpha + segmentation from F against the true plate (connected components, each given to the nearest true letter by x);
    v3: v2 against a plate estimated from F (text inpainted; ink = distance to the border colour). -> rgba [N,H,W,4], plate"""
    import cv2
    N, H, W = rgba.shape[:3]
    if mode == 'v3':
        bd = np.concatenate([F[:4].reshape(-1, 3), F[-4:].reshape(-1, 3), F[:, :4].reshape(-1, 3), F[:, -4:].reshape(-1, 3)])
        ink = np.linalg.norm(F - np.median(bd, 0), axis=-1) > 0.12
        ink = cv2.dilate(ink.astype(np.uint8), np.ones((7, 7), np.uint8))
        P = cv2.inpaint((F * 255).astype(np.uint8), ink, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.
    if mode == 'v1':
        return unmix_video(F, P, rgba[..., 3].astype(np.float32)), P
    xr = []                                                                                     # true rest x of each letter (for scoring)
    for i in range(N):
        xs = np.nonzero(rgba[i, ..., 3] > 0.02)[1]; xr.append(xs.mean() if len(xs) else np.inf)
    return unmix_video(F, P, segment(F, P, xr)), P


def segment(F, P, xr):
    """per-letter alpha [N,H,W] from the rest frame F against a plate P: connected components of |F - P|, each given to the
    letter whose rest x (xr) is nearest"""
    import cv2
    d = np.linalg.norm(F - P, axis=-1); q = np.percentile(d[d > 0.1], 95) if (d > 0.1).any() else 1.
    ah = np.clip(d / max(q, 1e-3), 0, 1)
    n, lab = cv2.connectedComponents((ah > 0.3).astype(np.uint8), connectivity=8)
    A = np.zeros((len(xr),) + F.shape[:2], np.float32)
    for c in range(1, n):
        m = lab == c
        if m.sum() < 15:
            continue
        i = int(np.argmin(np.abs(np.array(xr) - np.nonzero(m)[1].mean())))
        reg = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        A[i] = np.maximum(A[i], ah * reg)
    return A


def unmix_video(F, P, A):
    out = np.zeros(A.shape + (4,), np.float32)
    for i in range(len(A)):
        a = A[i][..., None]
        out[i, ..., :3] = np.clip((F - (1 - a) * P) / np.clip(a, 0.05, None), 0, 1) * (a > 0.02)
        out[i, ..., 3] = A[i] * (A[i] > 0.02)
    return out


def temporal_plate(Vn, cov, F, P0, thr=0.02):
    """Background plate from the video itself - per pixel the median of the frames in which no tracked letter
    covers it (coverage cov [T,H,W] from a first tracking pass, dilated by 2 px); pixels never uncovered keep P0 (inpainted)."""
    import cv2
    k = np.ones((5, 5), np.uint8)
    free = np.stack([cv2.dilate((c > thr).astype(np.uint8), k) == 0 for c in cov])           # [T,H,W]
    vals = np.where(free[..., None], Vn, np.nan)
    with np.errstate(all='ignore'):
        import warnings; warnings.simplefilter('ignore')
        P = np.nanmedian(vals, 0)
    return np.where(free.any(0)[..., None], P, P0).astype(np.float32)


def perframe_plate(Vn, cov, P, thr=0.02, w=8):
    """Background per frame - the median of the frames within +-w in which no tracked letter covers the pixel;
    the static temporal plate P where none is uncovered in the window (moving backgrounds)."""
    import cv2, warnings
    k = np.ones((5, 5), np.uint8)
    free = np.stack([cv2.dilate((c > thr).astype(np.uint8), k) == 0 for c in cov])
    out = np.empty_like(Vn)
    for t in range(len(Vn)):
        a, b = max(0, t - w), min(len(Vn), t + w + 1)
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter('ignore')
            m = np.nanmedian(np.where(free[a:b, ..., None], Vn[a:b], np.nan), 0)
        out[t] = np.where(free[a:b].any(0)[..., None], m, P)
    return out.astype(np.float32)


def our_centres(which, key, dev):
    """rest x of the glyphs of our final program F (the method's own layout; no Lottie file)"""
    import kt_fit as K
    from eval_premise import sanitize
    from eval_real import BASE
    fn = os.path.join(ROOT, 'outputs', 'fitF_realmcd.json' if which == 'mm' else 'fitF_real_lf.json')
    global _FIT
    if '_FIT' not in globals() or _FIT[0] != fn:
        _FIT = (fn, json.load(open(fn)))
    p = sanitize((_FIT[1].get(key) or {}).get('program') or {}, BASE); p['canvas'] = [W, H]
    return [c[0] for c in K.Renderer(p, dev).centres]


def done_elsewhere(pattern, key, cond=None):
    """key (and condition) already finished in any shard file of this run (shards can be re-split while running)"""
    for p in glob.glob(os.path.join(OUT, pattern)):
        if not re.search(r'_s\d+\.json$', p):
            continue
        try:
            r = json.load(open(p)).get(key)
        except Exception:
            continue
        if r is not None and (cond in r if cond else ('psnr' in r or r.get('v') == 1)):
            return True
    return False


def run_layered(which, shard, nshard, mode, only=''):
    """Layered base from the video alone - letters cut from the rest frame over a temporal plate (two
    tracking passes: inpainted plate, then the plate from uncovered frames). Letters are grouped by the true letter x (v4,
    comparable with v3) or by the glyphs of our own program F (v5, no Lottie / ground truth used). All clips of the set.
    Per clip: uniform program (as in the exact-base test), onset, Dtrk, and whole-video PSNR vs the clean frames of the program, of the
    per-frame tracks (motion-vectorization motion model) and of the static rest frame."""
    import torch
    import kt_fit as K
    from absorb_law import onset
    from track_delays import track_starts
    from eval_premise import psnr
    dev = torch.device('cuda'); D = SETS[which]
    out = os.path.join(OUT, f'layered_{which}_{mode}_s{shard}.json')
    res = json.load(open(out)) if os.path.exists(out) else {}
    keys = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(D, 'clip_*.json')))]
    keys = [k for k in keys if not only or k in only.split(',')]
    for j, key in enumerate(keys):
        if j % nshard != shard or (key in res and ('psnr' in res[key] or res[key].get('v') == 1)) or \
                done_elsewhere(f'layered_{which}_{mode}_s*.json', key):
            continue
        g = json.load(open(os.path.join(D, key + '.json'))); clean = np.load(os.path.join(D, key + '.npz'))['frames']
        Vn = K.load_video(os.path.join(D, key + '.mp4')).astype(np.float32) / 255.
        V = torch.tensor(Vn, device=dev).permute(0, 3, 1, 2); T = V.shape[0]; F = Vn[-1]
        bg = (1., 1., 1.) if which == 'mm' else (g['bg'],) * 3
        sp = os.path.join(SPR, f'{which}_{key}.npz')
        if mode in ('v4', 'v6'):                                                                # oracle sprite x, else the true rest x
            xr = [u['x_rest'] if u['x_rest'] is not None else np.inf for u in g['units']]
            if os.path.exists(sp):
                rg = np.load(sp)['rgba'].astype(np.float32)
                xr = [(np.nonzero(a > 0.02)[1].mean() if (a > 0.02).any() else x) for a, x in zip(rg[..., 3], xr)]
        else:
            xr = our_centres(which, key, dev)
        _, P0 = video_base('v3', F, None, np.zeros((1, H, W, 4), np.float32))                  # pass 1: inpainted plate
        P = P0
        for pas in (1, 2):
            rgba = unmix_video(F, P, segment(F, P, xr))
            pl = torch.tensor(P, device=dev).permute(2, 0, 1)[None].repeat(T, 1, 1, 1)
            if mode == 'v6' and pas == 2:                                                       # per-frame plate (moving backgrounds)
                pl = torch.tensor(Pt, device=dev).permute(0, 3, 1, 2)
            S = OracleRenderer(rgba, dev, pl, bg, 0, list(range(len(rgba))))
            if S.N < 2:
                break
            th, _ = K.track(S, V)
            if pas == 1:                                                                        # coverage of the tracked letters
                wh = rgba.copy(); wh[..., :3] = (wh[..., 3:] > 0)
                C = OracleRenderer(wh, dev, torch.zeros_like(pl), (0., 0., 0.), 0, list(range(len(rgba))))
                with torch.no_grad():
                    cov = C.render(th)[:, 0].cpu().numpy()
                P = temporal_plate(Vn, cov, F, P0)
                if mode == 'v6':
                    Pt = perframe_plate(Vn, cov, P); P = Pt[-1]
        r = dict(n_letters=len(xr), v=1)
        if S.N >= 2:
            K.DELAY = False
            best, _ = K.verify(S, V, K.fit_program(th))
            with torch.no_grad():
                xp = S.render(K.program_theta(S, T, best['easing'], best['stagger'], best['dur'], best['c'], dev)[0]).clamp(0, 1)
                xt = S.render(th).clamp(0, 1)
            fr = lambda x: (x.permute(0, 2, 3, 1).cpu().numpy() * 255.)
            if mode in ('v4', 'v6'):
                keep = list(S.keep)
            else:                                                                               # our glyph -> nearest true letter (scoring only)
                ux = [u['x_rest'] if u['x_rest'] is not None else np.inf for u in g['units']]
                cx = [float((rgba[i, ..., 3] * np.arange(W)[None]).sum() / max(rgba[i, ..., 3].sum(), 1e-6)) for i in S.keep]
                mass = [float(rgba[i, ..., 3].sum()) for i in S.keep]
                near = [int(np.argmin(np.abs(np.array(ux) - x))) for x in cx]
                keep = [u if mass[n] == max(mass[m] for m in range(len(near)) if near[m] == u) else -1 for n, u in enumerate(near)]
            r.update(keep=keep, U=dict(starts=[i * float(best['stagger']) for i in range(S.N)], img=float(best['img']),
                                       easing=best['easing'], stagger=best['stagger'], dur=best['dur'], c=[float(x) for x in best['c']]),
                     onset=dict(starts=onset(th)), psnr=dict(prog=psnr(clean, fr(xp)), tracks=psnr(clean, fr(xt)),
                     static=psnr(clean, np.repeat(clean[-1:], len(clean), 0)), plate=psnr(clean, np.repeat((P[None] * 255.), len(clean), 0))),
                     n_prog=8, n_tracks=int(5 * S.N * T))
            st, nonuni = track_starts(th); r['Dtrk'] = dict(starts=[float(x) for x in st], nonuni=nonuni)
            torch.save(dict(th=th.cpu(), keep=keep, P=P), os.path.join(OUT, 'tracks', f'layered_{which}_{mode}_{key}.pt'))
        res[key] = r
        json.dump(res, open(out, 'w'), indent=1)
        print(which, mode, key, S.N, r.get('psnr'), flush=True)


def run(which, shard, nshard, only='', conds='', tag='', src=''):
    import torch
    import kt_fit as K
    from absorb_law import onset
    from track_delays import track_starts
    dev = torch.device('cuda'); D = SETS[which]
    out = os.path.join(OUT, f'oracle_{which}{tag}_s{shard}.json'); os.makedirs(os.path.join(OUT, 'tracks'), exist_ok=True)
    res = json.load(open(out)) if os.path.exists(out) else {}
    keys = [os.path.basename(p)[len(which) + 1:-4] for p in sorted(glob.glob(os.path.join(SPR, f'{which}_clip_*.npz')))]
    keys = [k for k in keys if not only or k in only.split(',')]
    if src:                                                                                 # video-built bases run on the exact-base clips only
        idx_ = json.load(open(os.path.join(SPR, f'{which}_index.json'))); keys = [k for k in keys if idx_.get(k, {}).get('psnr_rest', 0) >= 30]
    for cond, use_plate, delta in [c for c in CONDS if not conds or c[0] in conds.split(',')]:                    # condition-major: the primary condition finishes first
        for j, key in enumerate(keys):
            if j % nshard != shard or cond in res.get(key, {}) or done_elsewhere(f'oracle_{which}{tag}_s*.json', key, cond):
                continue
            g = json.load(open(os.path.join(D, key + '.json')))
            V = torch.tensor(K.load_video(os.path.join(D, key + '.mp4')), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
            pl = torch.tensor(np.load(os.path.join(D, key.replace('clip', 'plate') + '.npz'))['frames'], dtype=torch.float32,
                              device=dev).permute(0, 3, 1, 2) / 255. if use_plate else None
            bg = (g['bg'],) * 3 if which == 'lf' else (1., 1., 1.)
            z = np.load(os.path.join(SPR, f'{which}_{key}.npz')); rgba, zo = z['rgba'].astype(np.float32), list(z['z'])
            if src:                                                                         # base built from the video
                F = V[-1].permute(1, 2, 0).cpu().numpy()
                P = np.load(os.path.join(D, key.replace('clip', 'plate') + '.npz'))['frames'][-1].astype(np.float32) / 255.
                rgba, P = video_base(src, F, P, rgba)
                pl = torch.tensor(P, dtype=torch.float32, device=dev).permute(2, 0, 1)[None].repeat(V.shape[0], 1, 1, 1) if src == 'v3' else pl
                zo = zo if src == 'v1' else list(range(len(rgba)))
            if isinstance(delta, str):                                                      # same relative scale error as text
                ys = np.nonzero(rgba[..., 3].max(0) > 0.1)[0]
                delta = int(delta[1:]) * (ys.max() + 1 - ys.min()) / HTXT if len(ys) else 0
            S = OracleRenderer(rgba, dev, pl, bg, delta, zo)
            r = dict(keep=S.keep, delta=float(delta))
            if S.N >= 2:
                th, _ = K.track(S, V)
                torch.save(dict(th=th.cpu(), keep=S.keep), os.path.join(OUT, 'tracks', f'{which}{tag}_{key}_{cond}.pt'))
                for name, flag in ((('U', False),) if src else (('U', False), ('Dimg', True))):
                    K.DELAY, K.DELAY_ALPHA, K.DELAY_IMG, K.DELAY_TRACK, K.DELAY_GLYPH = flag, True, True, True, True
                    best, _ = K.verify(S, V, K.fit_program(th))
                    K.DELAY = False
                    st = best.get('delays') or [i * best['stagger'] for i in range(S.N)]
                    r[name] = dict(starts=[float(x) for x in st], img=float(best['img']), easing=best['easing'], stagger=best['stagger'], dur=best['dur'])
                st, nonuni = track_starts(th); r['Dtrk'] = dict(starts=[float(x) for x in st], nonuni=nonuni)
                r['onset'] = dict(starts=onset(th))
            res.setdefault(key, {})[cond] = r
            json.dump(res, open(out, 'w'), indent=1)
            print(which, key, cond, S.N, {m: r[m].get('img') for m in ('U', 'Dimg') if m in r}, flush=True)


def pattern(st, ts):
    d = np.array(st, float) - np.array(ts, float)
    return float(np.abs(d - np.median(d)).mean())


def boot(d, n=5000):
    rng = np.random.default_rng(0); return np.percentile([rng.choice(d, len(d)).mean() for _ in range(n)], [2.5, 97.5])


def summary():
    rows = {}
    for which, D in SETS.items():
        R = {k: v for p in sorted(glob.glob(os.path.join(OUT, f'oracle_{which}_s*.json'))) for k, v in json.load(open(p)).items()}
        idx_ = json.load(open(os.path.join(SPR, f'{which}_index.json')))
        exact = {k for k, v in idx_.items() if v.get('psnr_rest', 0) >= 30}            # amendment 11:50: exact base at rest
        for cond, _, _ in CONDS:
            out = []
            for key, rc in sorted(R.items()):
                r = rc.get(cond)
                if not r or 'U' not in r:
                    continue
                U = json.load(open(os.path.join(D, key + '.json')))['units']
                idx = [n for n, i in enumerate(r['keep']) if U[i]['start'] is not None]
                if len(idx) < 2:
                    continue
                ts = [U[r['keep'][n]]['start'] for n in idx]
                e = {m: pattern([r[m]['starts'][n] for n in idx], ts) for m in ('U', 'Dimg', 'Dtrk')}
                on = np.array([np.nan if r['onset']['starts'][n] is None else r['onset']['starts'][n] for n in idx], float)
                uni = np.array([r['U']['starts'][n] for n in idx], float); ok = ~np.isnan(on)
                # as experiments/real_thr.py: undetected letters take the uniform start with the onset's median offset (all letters scored)
                e['onset'] = pattern(np.where(ok, on, uni + np.nanmedian(on - uni)), ts) if ok.sum() >= 2 else e['U']
                out.append(dict(key=key, n=len(idx), exact=key in exact, nonuni=r['Dtrk']['nonuni'], detected=float(ok.mean()),
                                dimg_nonuni=r['Dimg']['starts'] != r['U']['starts'], **e))
            for sub, S in (('exact', [x for x in out if x['exact']]), ('all', out)):
                if len(S) < 2:
                    continue
                line = [f"{which} {cond} {sub}: n {len(S)} U {np.mean([x['U'] for x in S]):.2f}"]
                for m in ('Dimg', 'Dtrk', 'onset'):
                    d = np.array([x[m] - x['U'] for x in S]); b = boot(d)
                    line.append(f"{m} {np.mean([x[m] for x in S]):.2f} diff {d.mean():+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] "
                                f"lower {np.mean(d < 0):.2f} higher {np.mean(d > 0):.2f}")
                line.append(f"Dimg non-uniform {np.mean([x['dimg_nonuni'] for x in S]):.2f}")
                print(' | '.join(line))
            rows[f'{which}_{cond}'] = out
    rows['swap'] = swap(rows); rows['law'] = law(rows); rows['law_rel'] = law(rows, ('O2', 'O3r1', 'O3r2'))
    json.dump(rows, open(os.path.join(OUT, 'oracle_summary.json'), 'w'), indent=1)


def law(rows, conds=('O2', 'O3d1', 'O3d2')):
    """O3: slope (frames per px of size error, delta 0/1/2) per estimator on clips present in O2, O3d1 and O3d2, bootstrap over clips.
    conds O2, O3r1, O3r2: per text-equivalent px of relative size error."""
    res = {}
    for which in [w for w in SETS if all(f'{w}_{c}' in rows for c in conds)]:
        C = [{x['key']: x for x in rows[f'{which}_{c}'] if x['exact']} for c in conds]
        ks = sorted(set(C[0]) & set(C[1]) & set(C[2]))
        if len(ks) < 3:
            continue
        res[which] = dict(n=len(ks))
        for m in ('U', 'Dimg', 'Dtrk', 'onset', 'Dimg-U'):
            v = lambda c, k: c[k]['Dimg'] - c[k]['U'] if m == 'Dimg-U' else c[k][m]
            Y = np.array([[v(c, k) for c in C] for k in ks])                     # clips x delta
            sl = lambda y: float(np.polyfit([0, 1, 2], y.mean(0), 1)[0])
            rng = np.random.default_rng(0); b = np.percentile([sl(Y[rng.integers(0, len(ks), len(ks))]) for _ in range(5000)], [2.5, 97.5])
            res[which][m] = dict(mean=[float(x) for x in Y.mean(0)], slope=sl(Y), ci=[float(b[0]), float(b[1])])
            print(f"law {conds[-1]} {which} n {len(ks)} {m}: {' '.join(f'{x:.2f}' for x in Y.mean(0))} slope {sl(Y):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}]")
    return res


def swap(rows):
    """Base swap, paired per clip: the same estimators on our method's sprites vs the exact base (O2)."""
    from real_thr import summary as thr_summary
    res = {}
    for which, set_, fit in (('mm', 'kt_real', 'fitF_realmcd.json'), ('lf', 'kt_real_lf', 'fitF_real_lf.json')):
        O = {x['key']: x for x in thr_summary(os.path.join(ROOT, 'data', set_), os.path.join(ROOT, 'outputs', fit),
                                              sorted(glob.glob(os.path.join(ROOT, 'outputs', 'crit2', f'thr_{which}_s*.json'))))}
        T = {x['key']: x for x in json.load(open(os.path.join(ROOT, 'outputs', 'crit2', f'track_delays_{set_}.json')))}
        E = {x['key']: x for x in rows[f'{which}_O2'] if x['exact']}
        ks = sorted(set(E) & set(O) & set(T))
        pairs = dict(uniform=([O[k]['uniform'] for k in ks], [E[k]['U'] for k in ks]),
                     onset=([O[k]['onset'] for k in ks], [E[k]['onset'] for k in ks]),
                     track=([T[k]['track'] for k in ks], [E[k]['Dtrk'] for k in ks]))
        res[which] = dict(n=len(ks))
        for m, (a, b) in pairs.items():
            d = np.array(b) - np.array(a); ci = boot(d)
            res[which][m] = dict(ours=float(np.mean(a)), exact=float(np.mean(b)), diff=float(d.mean()), ci=[float(ci[0]), float(ci[1])],
                                 lower=float(np.mean(d < 0)))
            print(f"swap {which} n {len(ks)} {m}: ours {np.mean(a):.2f} -> exact {np.mean(b):.2f} diff {d.mean():+.2f} "
                  f"[{ci[0]:+.2f}, {ci[1]:+.2f}] lower {np.mean(d < 0):.2f}")
    return res


def vsummary():
    """Onset vs uniform program with bases built from the video (v1, v2, v3), scored as the exact-base condition O2 on the same
    exact-base clips; letters without a sprite are not scored (coverage reported)."""
    import re
    out = {}
    for which, D in SETS.items():
        ref = {x['key']: x for x in json.load(open(os.path.join(OUT, 'oracle_summary.json')))[f'{which}_O2'] if x['exact']}
        for src in ('v3', 'v1', 'v2'):
            fs = [p for p in glob.glob(os.path.join(OUT, f'oracle_{which}_{src}_s*.json')) if re.search(rf'_{src}_s\d+\.json$', p)]
            R = {k: v for p in sorted(fs) for k, v in json.load(open(p)).items()}
            rows = []
            for key, rc in sorted(R.items()):
                r = rc.get('O2')
                if not r or 'U' not in r or key not in ref:
                    continue
                U = json.load(open(os.path.join(D, key + '.json')))['units']
                idx = [n for n, i in enumerate(r['keep']) if U[i]['start'] is not None]
                if len(idx) < 2:
                    continue
                ts = [U[r['keep'][n]]['start'] for n in idx]
                eu = pattern([r['U']['starts'][n] for n in idx], ts)
                on = np.array([np.nan if r['onset']['starts'][n] is None else r['onset']['starts'][n] for n in idx], float)
                uni = np.array([r['U']['starts'][n] for n in idx], float); ok = ~np.isnan(on)
                eo = pattern(np.where(ok, on, uni + np.nanmedian(on - uni)), ts) if ok.sum() >= 2 else eu
                nl = sum(U[i]['start'] is not None for i in range(len(U)) if i < len(ref[key].get('keep', [])) or True)
                rows.append(dict(key=key, U=eu, onset=eo, n=len(idx), oracle_onset=ref[key]['onset'], oracle_U=ref[key]['U']))
            if len(rows) < 2:
                continue
            d = np.array([x['onset'] - x['U'] for x in rows]); b = boot(d)
            dv = np.array([x['onset'] - x['oracle_onset'] for x in rows]); bv = boot(dv)
            out[f'{which}_{src}'] = dict(n=len(rows), U=float(np.mean([x['U'] for x in rows])), onset=float(np.mean([x['onset'] for x in rows])),
                                        diff=float(d.mean()), ci=[float(b[0]), float(b[1])], lower=float(np.mean(d < 0)),
                                        oracle_onset=float(np.mean([x['oracle_onset'] for x in rows])), vs_oracle=float(dv.mean()),
                                        vs_oracle_ci=[float(bv[0]), float(bv[1])], letters=float(np.mean([x['n'] for x in rows])), rows=rows)
            o = out[f'{which}_{src}']
            print(f"{which} {src}: n {o['n']} U {o['U']:.2f} onset {o['onset']:.2f} diff {o['diff']:+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] "
                  f"lower {o['lower']:.2f} | oracle onset {o['oracle_onset']:.2f}, onset - oracle {o['vs_oracle']:+.2f} [{bv[0]:+.2f}, {bv[1]:+.2f}] "
                  f"| letters scored {o['letters']:.1f}")
    json.dump(out, open(os.path.join(OUT, 'video_base_summary.json'), 'w'), indent=1)


def lsummary():
    """Layered video-only base (run_layered), per set and grouping (v4 true x, v5 our glyphs).
    PSNR (whole video vs clean frames): program, per-frame tracks, static, plate, and our font program F (tab_real files),
    paired on the same clips; timing: onset vs uniform program on the exact-base subset (as v3) and on all clips."""
    import re
    evf = dict(mm='eval_realmcd.json', lf='eval_real_lf.json'); out = {}
    for which in ('mm', 'lf'):
        Fp = {r['key']: r['psnr'] for r in json.load(open(os.path.join(ROOT, 'outputs', evf[which])))['Fmc' if which == 'mm' else 'F']['rows']}
        idx_ = json.load(open(os.path.join(SPR, f'{which}_index.json')))
        exact = {k for k, v in idx_.items() if v.get('psnr_rest', 0) >= 30}
        v3 = {x['key']: x for x in json.load(open(os.path.join(OUT, 'video_base_summary.json'))).get(f'{which}_v3', {}).get('rows', [])}
        for mode in ('v4', 'v5'):
            fs = [p for p in glob.glob(os.path.join(OUT, f'layered_{which}_{mode}_s*.json')) if re.search(r'_s\d+\.json$', p)]
            R = {k: v for p in sorted(fs) for k, v in json.load(open(p)).items() if 'psnr' in v}
            if not R:
                continue
            ks = sorted(k for k in R if k in Fp)
            P = {m: np.array([R[k]['psnr'][m] for k in ks]) for m in ('prog', 'tracks', 'static', 'plate')}; P['F'] = np.array([Fp[k] for k in ks])
            o = dict(n=len(ks), median={m: float(np.median(v)) for m, v in P.items()},
                     prog_minus_static=float(np.median(P['prog'] - P['static'])), mean_prog_minus_static=float(np.mean(P['prog'] - P['static'])),
                     ci_mean_prog_minus_static=[float(x) for x in boot(P['prog'] - P['static'])],
                     prog_gt_static=float(np.mean(P['prog'] > P['static'])), F_gt_static=float(np.mean(P['F'] > P['static'])),
                     prog_minus_F=float(np.median(P['prog'] - P['F'])), prog_gt_F=float(np.mean(P['prog'] > P['F'])),
                     tracks_minus_prog=float(np.median(P['tracks'] - P['prog'])), tracks_gt_static=float(np.mean(P['tracks'] > P['static'])),
                     numbers=dict(prog=8, tracks=float(np.median([R[k]['n_tracks'] for k in ks]))))
            D = SETS[which]; rows = []
            for key in sorted(R):
                r = R[key]; U = json.load(open(os.path.join(D, key + '.json')))['units']
                idx = [n for n, i in enumerate(r['keep']) if i >= 0 and U[i]['start'] is not None]
                if len(idx) < 2:
                    continue
                ts = [U[r['keep'][n]]['start'] for n in idx]
                eu = pattern([r['U']['starts'][n] for n in idx], ts)
                on = np.array([np.nan if r['onset']['starts'][n] is None else r['onset']['starts'][n] for n in idx], float)
                uni = np.array([r['U']['starts'][n] for n in idx], float); ok = ~np.isnan(on)
                eo = pattern(np.where(ok, on, uni + np.nanmedian(on - uni)), ts) if ok.sum() >= 2 else eu
                rows.append(dict(key=key, U=eu, onset=eo, exact=key in exact, n=len(idx)))
            for sub, S in (('exact', [x for x in rows if x['exact']]), ('all', rows), ('v3clips', [x for x in rows if x['key'] in v3])):
                if len(S) < 2:
                    continue
                d = np.array([x['onset'] - x['U'] for x in S]); b = boot(d)
                o[f'timing_{sub}'] = dict(n=len(S), U=float(np.mean([x['U'] for x in S])), onset=float(np.mean([x['onset'] for x in S])),
                                          diff=float(d.mean()), ci=[float(b[0]), float(b[1])], lower=float(np.mean(d < 0)))
            o['rows'] = rows; out[f'{which}_{mode}'] = o
            print(f"{which} {mode}: n {o['n']} PSNR med prog {o['median']['prog']:.2f} tracks {o['median']['tracks']:.2f} static {o['median']['static']:.2f} "
                  f"plate {o['median']['plate']:.2f} F {o['median']['F']:.2f} | prog-static med {o['prog_minus_static']:+.2f} mean {o['mean_prog_minus_static']:+.2f} [{o['ci_mean_prog_minus_static'][0]:+.2f}, {o['ci_mean_prog_minus_static'][1]:+.2f}] "
                  f"> static {o['prog_gt_static']:.2f} (F {o['F_gt_static']:.2f}) | prog-F {o['prog_minus_F']:+.2f} | tracks numbers {o['numbers']['tracks']:.0f}")
            for sub in ('exact', 'v3clips', 'all'):
                if f'timing_{sub}' in o:
                    t = o[f'timing_{sub}']
                    print(f"   timing {sub}: n {t['n']} U {t['U']:.2f} onset {t['onset']:.2f} diff {t['diff']:+.2f} [{t['ci'][0]:+.2f}, {t['ci'][1]:+.2f}] lower {t['lower']:.2f}")
    json.dump(out, open(os.path.join(OUT, 'layered_summary.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('which', nargs='?')
    ap.add_argument('--procs', type=int, default=6); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--only', default=''); ap.add_argument('--conds', default=''); ap.add_argument('--tag', default=''); ap.add_argument('--src', default='')
    a = ap.parse_args()
    os.makedirs(SPR, exist_ok=True)
    if a.cmd == 'sprites':
        from multiprocessing import Pool
        keys = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(SETS[a.which], 'clip_*.json')))]
        keys = [k for k in keys if not a.only or k in a.only.split(',')]
        with Pool(a.procs) as p:
            res = dict(p.imap_unordered(sprite_work, [(a.which, k) for k in keys]))
        old = os.path.join(SPR, f'{a.which}_index.json')
        res = {**(json.load(open(old)) if os.path.exists(old) else {}), **res}
        json.dump(res, open(old, 'w'), indent=1)
        ok = [v for v in res.values() if 'err' not in v]
        print(f"{a.which}: {len(ok)}/{len(res)} clips; rest PSNR of the oracle base median {np.median([v['psnr_rest'] for v in ok]):.1f} dB "
              f"(min {min(v['psnr_rest'] for v in ok):.1f}); max |x_rest - true| median {np.median([v['max_dx'] for v in ok]):.2f} px")
        for k, v in sorted(res.items()):
            if 'err' in v or v['psnr_rest'] < 30 or v['max_dx'] > 1.5:
                print(' ', k, v)
    elif a.cmd == 'run':
        run(a.which, a.shard, a.nshard, a.only, a.conds, a.tag, a.src)
    elif a.cmd == 'vsummary':
        vsummary()
    elif a.cmd == 'lsummary':
        lsummary()
    elif a.cmd == 'layered':
        os.makedirs(os.path.join(OUT, 'tracks'), exist_ok=True)
        run_layered(a.which, a.shard, a.nshard, a.src, a.only)
    else:
        summary()
