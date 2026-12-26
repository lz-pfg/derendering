"""The exact program search beyond text - staggered SHAPE animations (data/kt_shapes, real MMLottie files).
Sprites are cut from the rest frame (last frame) like method/kt_sprite.py, one per object:
  --seg oracle : the true rest mask of every animated unit (segmentation given, timing not)
  --seg cc     : connected components of the rest frame's ink (no ground truth)
Objects have no reading order, so the shared program (easing, onset o, stagger S, duration D, start values) is searched
exactly over 8 orders (x, -x, y, -y, out from / in to the centre, clockwise, anticlockwise) and every onset 0-30: object k of
the order starts at o + k*S; closed-form start values per (easing, o, S, D) as kt_fit.fit_program, verified on the re-render.
Per-object start times (kt_fit.fit_delays + image refinement) are the second program. What does not move is kept as a
static background layer (rest frame outside the objects). Baselines: the per-frame tracks
themselves (motion-vectorization style, 5 numbers per object per frame) and start times read off the tracks by threshold.
python method/kt_shapes.py --clips data/kt_shapes --seg oracle --out outputs/n5/shapes_oracle.json [--shard i --nshard n]"""
import os, sys, json, glob, time, math, argparse, copy
import numpy as np
import torch
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K

ONSETS = np.arange(0, 31)
OBJ = False                                                 # per-object start values (shared timing only)
PLATE = True                                                # what does not move stays as a background layer


class ShapeSprites(K.Renderer):
    def __init__(self, frame, masks, dev, pad=6):
        """frame [3,H,W] 0-1 at rest; masks: list of bool arrays [H,W] (one per object)."""
        self.dev, self.prog = dev, dict(glow=None, shadow=None)
        self.H, self.W = frame.shape[1:]
        border = torch.cat([frame[:, :4].reshape(3, -1), frame[:, -4:].reshape(3, -1), frame[:, :, :4].reshape(3, -1), frame[:, :, -4:].reshape(3, -1)], 1)
        bg = border.median(1).values
        self.bg = bg.view(1, 3, 1, 1)
        diff = frame - bg[:, None, None]; dn = diff.norm(dim=0)
        self.sprites, self.centres = [], []
        for m in masks:
            md = torch.tensor(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0, device=dev)
            ref = dn[torch.tensor(m, device=dev)].quantile(0.9).clamp(min=0.1) if m.any() else torch.tensor(0.5, device=dev)
            alpha = (dn / ref).clamp(0, 1) * md
            alpha = torch.where(alpha < 0.04, torch.zeros_like(alpha), alpha)
            fg = (bg[:, None, None] + diff / alpha.clamp(min=0.05)).clamp(0, 1)
            ys, xs = torch.nonzero(md, as_tuple=True)
            r0, r1 = max(0, int(ys.min()) - pad), min(self.H, int(ys.max()) + 1 + pad)
            a0, a1 = max(0, int(xs.min()) - pad), min(self.W, int(xs.max()) + 1 + pad)
            self.sprites.append(torch.cat([fg[:, r0:r1, a0:a1], alpha[None, r0:r1, a0:a1]], 0))
            self.centres.append(((a0 + a1) / 2, (r0 + r1) / 2))
        self.N = len(self.sprites)
        v, u = torch.meshgrid(torch.arange(self.H, device=dev, dtype=torch.float32), torch.arange(self.W, device=dev, dtype=torch.float32), indexing='ij')
        self.uv = torch.stack([u, v], -1)

    def permuted(self, perm):
        S = copy.copy(self)
        S.sprites, S.centres = [self.sprites[j] for j in perm], [self.centres[j] for j in perm]
        return S


def cc_masks(frame, max_n=24, min_px=30):
    """objects without ground truth: connected components of the rest frame's ink"""
    f = frame.permute(1, 2, 0).cpu().numpy()
    border = np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)])
    ink = np.linalg.norm(f - np.median(border, 0), axis=-1) > 0.15
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = [i for i in np.argsort(-st[:, cv2.CC_STAT_AREA]) if i > 0 and st[i, cv2.CC_STAT_AREA] >= min_px][:max_n]
    return [lab == i for i in keep]


def orders(centres, W, H):
    X, Y = np.array([c[0] for c in centres]), np.array([c[1] for c in centres])
    r, ang = np.hypot(X - W / 2, Y - H / 2), np.arctan2(Y - H / 2, X - W / 2)
    keys = dict(x=X + 1e-3 * Y, xr=-X + 1e-3 * Y, y=Y + 1e-3 * X, yr=-Y + 1e-3 * X, out=r, inw=-r, cw=ang, ccw=-ang)
    out = {}
    for n, v in keys.items():
        p = tuple(int(j) for j in np.argsort(v, kind='stable'))
        if p not in out.values():
            out[n] = p
    return out


def fit_onset(th, topk=6, obj=False):
    """kt_fit.fit_program with an onset axis: object k starts at o + k*S. Closed-form start values per (easing, o, S, D);
    obj: every object has its own start values (shared timing only), still closed form per object."""
    dev = th.device
    T, N = th.shape[:2]
    obs = torch.stack([th[..., 0], th[..., 1], th[..., 2] - 1, th[..., 3]], -1)
    sig = torch.tensor([2.0, 2.0, 0.05, 3.0], device=dev)
    wg = ((th[..., 4] > 0.2) & (th[..., 2] > 0.05)).float(); wa = (th[..., 2] > 0.05).float()
    f = torch.arange(T, device=dev, dtype=torch.float32); i = torch.arange(N, device=dev, dtype=torch.float32)
    O_ = torch.tensor(ONSETS, device=dev, dtype=torch.float32); S_ = torch.tensor(K.STAGGERS, device=dev, dtype=torch.float32)
    D_ = torch.tensor(K.DURS, device=dev, dtype=torch.float32)
    st = O_[:, None, None] + i[None, None] * S_[None, :, None]                                        # [O,S,N]
    t = ((f[None, None, None, :, None] - st[:, :, None, None]) / D_[None, None, :, None, None]).clamp(0, 1)   # [O,S,D,T,N]
    ya = th[..., 4] - 1; qa = 1 - t
    ax = (-2,) if obj else (-1, -2)                                  # sum over frames (per object) or frames and objects
    ex = (lambda x: x[..., None, :]) if obj else (lambda x: x[..., None, None])
    ca = (wa * qa * ya).sum(ax) / (wa * qa ** 2).sum(ax).clamp(min=1e-6)
    ra = (wa * (ya - ex(ca) * qa) ** 2).sum((-1, -2)) / 0.05 ** 2
    best = []
    for e in K.EASINGS:
        q = 1 - K.ease_t(e, t)
        den = (wg * q ** 2).sum(ax).clamp(min=1e-6)
        c = torch.stack([(wg * q * obs[..., k]).sum(ax) / den for k in range(4)], -1)
        r = sum((wg * (obs[..., k] - ex(c[..., k]) * q) ** 2).sum((-1, -2)) / sig[k] ** 2 for k in range(4)) + ra
        v, idx = torch.topk(-r.flatten(), topk)
        for vv, ii in zip(v.tolist(), idx.tolist()):
            o, sd = divmod(ii, len(K.STAGGERS) * len(K.DURS)); s, d = divmod(sd, len(K.DURS))
            cc, a0 = c[o, s, d], ca[o, s, d]
            cv = ([cc[..., 0].tolist(), cc[..., 1].tolist(), (cc[..., 2] + 1).tolist(), cc[..., 3].tolist(), (a0 + 1).tolist()] if obj else
                  [float(cc[0]), float(cc[1]), float(cc[2] + 1), float(cc[3]), float(a0 + 1)])
            best.append(dict(easing=e, onset=int(ONSETS[o]), stagger=int(K.STAGGERS[s]), dur=int(K.DURS[d]),
                             delays=[int(ONSETS[o] + k * K.STAGGERS[s]) for k in range(N)], track_cost=-vv, c=cv))
    best.sort(key=lambda z: z['track_cost'])
    return best[:topk * 2]


def verify_obj(R, V, cands, refine_top=3, steps=((2, 20, .5), (0, 20, .2))):
    """kt_fit.verify for per-object start values (c = 5 lists): re-render, refine the start values of the best few on the image."""
    T, dev = V.shape[0], R.dev
    for cd in cands:
        with torch.no_grad():
            cd['img'] = K._score(R, V, cd, T, dev)
    cands = sorted(cands, key=lambda x: x['img'])
    sc = torch.tensor([10.0, 10.0, 0.1, 10.0, 0.1], device=dev)[:, None]
    for cd in cands[:refine_top]:
        Z = (torch.tensor(cd['c'], device=dev) / sc).requires_grad_(True)
        opt = torch.optim.Adam([Z], lr=0.1)
        for sig, n, lr in steps:
            for g in opt.param_groups: g['lr'] = lr
            tgt = K.blur(V, sig)
            for _ in range(n):
                c = Z * sc
                c = torch.stack([c[0], c[1], c[2].clamp(min=0), c[3], c[4].clamp(0, 1)])
                f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]
                st = torch.tensor(cd['delays'], device=dev, dtype=torch.float32)[None]
                tt = ((f - st) / max(cd['dur'], 1)).clamp(0, 1); p = K.ease_t(cd['easing'], tt)
                th = torch.stack([c[0] * (1 - p), c[1] * (1 - p), c[2] + (1 - c[2]) * p, c[3] * (1 - p), c[4] + (1 - c[4]) * tt], -1)
                loss = ((K.blur(R.render(th), sig) - tgt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            c = Z * sc
            c = [c[0].tolist(), c[1].tolist(), c[2].clamp(min=0).tolist(), c[3].tolist(), c[4].clamp(0, 1).tolist()]
            img = K._score(R, V, dict(cd, c=c), T, dev)
        if img < cd['img']:
            cd['c'], cd['img'] = c, img
    return min(cands, key=lambda x: x['img']), cands


def track_starts(th, thr=(1.0, 1.0, 0.02, 2.0, 0.05)):
    """baseline: start frame read off each object's per-frame track = first frame at which it is visible and differs from rest
    (the definition of the ground truth applied to the tracks)"""
    d = ((th - torch.tensor([0, 0, 1, 0, 1.0], device=th.device)).abs() > torch.tensor(thr, device=th.device)).any(-1)
    vis = (th[..., 4] > 0.2) & (th[..., 2] > 0.05)
    out = []
    for n in range(th.shape[1]):
        f = torch.nonzero(d[:, n] & vis[:, n]).flatten()
        out.append(int(f[0]) if len(f) else None)
    return out


def entered(th0):
    """an object takes part in the entrance if at the first frame it is hidden, small or away from its rest pose"""
    dx, dy, s, r, a = [float(v) for v in th0]
    return a < 0.5 or s < 0.5 or abs(s - 1) > 0.1 or abs(dx) > 3 or abs(dy) > 3 or abs(r) > 5


def psnr(a, b):
    m = float(((a - b) ** 2).mean())
    return 10 * math.log10(1 / max(m, 1e-10))


def run_clip(V, clean, masks, units, dev):
    T, H, W = V.shape[0], V.shape[2], V.shape[3]
    def sprites(ms):
        S = ShapeSprites(V[-1], ms, dev)
        if PLATE:                                           # static background layer: the rest frame outside the objects
            cover = np.any([cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0 for m in ms], 0)
            S.plate = torch.where(torch.tensor(cover, device=dev)[None], S.bg[0], V[-1])[None].expand(T, -1, -1, -1)
        return S
    S0 = sprites(masks)
    th0, _ = K.track(S0, V)
    with torch.no_grad():
        ps_track = psnr(S0.render(th0), clean)
    ps_static = psnr(clean[-1:].expand_as(clean), clean)
    part = [n for n in range(len(masks)) if entered(th0[0, n])]
    if len(part) < 2:
        part = list(range(len(masks)))
    S = sprites([masks[n] for n in part]); th = th0[:, part]                # objects that do not enter stay in the background
    K.DELAY = False
    best_u = None
    for name, perm in orders(S.centres, W, H).items():
        Sp = S.permuted(perm)
        b, _ = (verify_obj(Sp, V, fit_onset(th[:, list(perm)], obj=True)) if OBJ else K.verify(Sp, V, fit_onset(th[:, list(perm)])))
        if best_u is None or b['img'] < best_u['img']:
            best_u = dict(b, order=name, perm=list(perm))
    perm = best_u['perm']; Sp = S.permuted(perm)
    K.DELAY, K.DELAY_ALPHA, K.DELAY_IMG, K.DELAY_TRACK, K.DELAY_GLYPH = True, True, True, True, True
    if OBJ:                                                 # per-object starts: image refinement from the best shared timing
        best_d = K.refine_delays_img(Sp, V, {k: v for k, v in best_u.items() if k not in ('order', 'perm')})
    else:
        cd = K.fit_delays(*_track_terms(th[:, perm]))
        best_d, _ = K.verify(Sp, V, cd + [{k: v for k, v in best_u.items() if k not in ('order', 'perm', 'img')}])
    K.DELAY = False
    out = dict(n_obj=len(masks), part=part, psnr_track=ps_track, psnr_static=ps_static, order=best_u['order'], params_track=5 * T * len(masks))
    for tag, b in (('uni', best_u), ('del', best_d)):
        dl = b.get('delays') or [k * b['stagger'] for k in range(S.N)]
        st = np.zeros(S.N); st[perm] = dl                                                         # back to object index
        start = [None] * len(masks)
        for j, n in enumerate(part):
            start[n] = float(st[j])
        with torch.no_grad():
            ps = psnr(Sp.render(K.program_theta(Sp, T, b['easing'], b['stagger'], b['dur'], b['c'], dev, dl)[0]), clean)
        out[tag] = dict(easing=b['easing'], stagger=b['stagger'], dur=b['dur'], onset=b.get('onset'), psnr=ps, starts=start,
                        params=(4 + 5 * S.N if OBJ else 10) + (S.N if tag == 'del' else 0), c=b['c'])
    out['thr'] = dict(starts=track_starts(th0))
    return out


def _track_terms(th):
    """kt_fit.fit_delays inputs for tracks th (same weights as fit_program)"""
    dev = th.device
    obs = torch.stack([th[..., 0], th[..., 1], th[..., 2] - 1, th[..., 3]], -1)
    sig = torch.tensor([2.0, 2.0, 0.05, 3.0], device=dev)
    wg = ((th[..., 4] > 0.2) & (th[..., 2] > 0.05)).float(); wa = (th[..., 2] > 0.05).float()
    T, N = th.shape[:2]
    f = torch.arange(T, device=dev, dtype=torch.float32); i = torch.arange(N, device=dev, dtype=torch.float32)
    S_ = torch.tensor(K.STAGGERS, device=dev, dtype=torch.float32); D_ = torch.tensor(K.DURS, device=dev, dtype=torch.float32)
    t = ((f[None, None, :, None] - i[None, None, None] * S_[:, None, None, None]) / D_[None, :, None, None]).clamp(0, 1)
    ya = th[..., 4] - 1
    ca = (wa * (1 - t) * ya).sum((-1, -2)) / (wa * (1 - t) ** 2).sum((-1, -2)).clamp(min=1e-6)
    ra = (wa * (ya - ca[..., None, None] * (1 - t)) ** 2).sum((-1, -2)) / 0.05 ** 2
    tot = []
    for e in K.EASINGS:
        q = 1 - K.ease_t(e, t)
        den = (wg * q ** 2).sum((-1, -2)).clamp(min=1e-6)
        c = torch.stack([(wg * q * obs[..., k]).sum((-1, -2)) / den for k in range(4)], -1)
        tot.append(sum((wg * (obs[..., k] - c[..., k, None, None] * q) ** 2).sum((-1, -2)) / sig[k] ** 2 for k in range(4)) + ra)
    return obs, ya, wg, wa, sig, torch.stack(tot)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seg', default='oracle', choices=['oracle', 'cc'])
    ap.add_argument('--plate', type=int, default=1, help='0: plain background colour behind the objects')
    ap.add_argument('--obj', type=int, default=0, help='1: per-object start values, shared timing (easing, onset, stagger, dur)')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    global PLATE, OBJ
    PLATE, OBJ = bool(a.plate), bool(a.obj)
    dev = torch.device('cuda')
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res:
            continue
        t0 = time.time()
        g = json.load(open(c[:-4] + '.json')); z = np.load(c[:-4] + '.npz')
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        clean = torch.tensor(z['frames'], dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        masks = list(z['masks']) if a.seg == 'oracle' else cc_masks(V[-1])
        if not masks:
            res[key] = dict(err='no objects'); continue
        r = run_clip(V, clean, masks, g['units'], dev)
        if a.seg == 'cc':                                   # true unit -> the component it overlaps most
            r['unit_obj'] = [int(np.argmax([(m & um).sum() for m in masks])) if um.any() else None for um in z['masks']]
        r['sec'] = time.time() - t0
        res[key] = r
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, f"{r['sec']:.0f}s n {r['n_obj']} track {r['psnr_track']:.1f} uni {r['uni']['psnr']:.1f} del {r['del']['psnr']:.1f} "
              f"static {r['psnr_static']:.1f} order {r['order']}", flush=True)


if __name__ == '__main__':
    main()
