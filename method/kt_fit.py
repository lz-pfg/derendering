"""Kinetic-typography program recovery by glyph tracking + program search + render verification.

Given the appearance (string, font, size, colours, effects) - from ground truth (oracle, isolates motion) or from a
predictor - recover the animation program:
 1. differentiable renderer (torch): every glyph sprite is warped by its own (dx, dy, s, rot, alpha) and composited
    like renderer/kt_render.py (glow, shadow, text layer)
 2. backward glyph tracking: start from the rest pose at the last frame and walk back in time; per frame, fit all glyphs'
    transforms by gradient descent on a coarse-to-fine blurred image loss, initialised by constant-velocity extrapolation
 3. program search: every glyph shares one program, so for each (easing, stagger, dur) the track start values have a
    closed-form weighted least-squares solution; all 7 x 13 x 48 combos are scored on the tracks
 4. verification: the top-K programs are re-rendered for all 48 frames, start values refined by gradient descent on the
    image loss, and the lowest image error wins
"""
import os, sys, json, glob, math, time, argparse, copy
import numpy as np, torch, torch.nn.functional as F, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import _glyph_layers, fit_size, EASINGS, load_font

STAGGERS = np.arange(0, 13)
DURS = np.arange(1, 49)


def load_video(path):
    cap, fr = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f[..., ::-1])
    return np.stack(fr)


def blur(x, sigma):
    """Separable Gaussian blur of [B,C,H,W]."""
    if sigma <= 0:
        return x
    r = int(math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


class Renderer:
    def __init__(self, prog, dev):
        prog = fit_size(copy.deepcopy(prog))
        self.prog, self.dev = prog, dev
        W, H = prog['canvas']
        self.W, self.H = W, H
        layers, tw, th = _glyph_layers(prog)
        ox, oy = (W - tw) / 2, (H - th) / 2
        self.sprites = [torch.tensor(np.asarray(L['im']), dtype=torch.float32, device=dev).permute(2, 0, 1) / 255. for L in layers]
        self.centres = [(ox + L['cx'], oy + L['cy']) for L in layers]
        self.N = len(layers)
        v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
        self.uv = torch.stack([u, v], -1)                                                   # [H,W,2]
        self.bg = torch.tensor(prog['bg'], dtype=torch.float32, device=dev).view(1, 3, 1, 1) / 255.

    def render(self, th):
        """th [B,N,5] = (dx, dy, s, rot_deg, alpha) per glyph -> frames [B,3,H,W] in [0,1]."""
        B = th.shape[0]
        Cp = torch.zeros(B, 3, self.H, self.W, device=self.dev); A = torch.zeros(B, 1, self.H, self.W, device=self.dev)
        for i, (sp, (X, Y)) in enumerate(zip(self.sprites, self.centres)):
            dx, dy, s, r, al = th[:, i, 0], th[:, i, 1], th[:, i, 2].clamp(min=1e-3), th[:, i, 3] * math.pi / 180, th[:, i, 4]
            gh, gw = sp.shape[1:]
            c, sn = torch.cos(r), torch.sin(r)
            d = self.uv[None] - torch.stack([X + dx, Y + dy], -1)[:, None, None]             # [B,H,W,2]
            # inverse of cv2.getRotationMatrix2D (angle counter-clockwise, y down): src = (1/s) [[c,-sn],[sn,c]] d + centre
            x = (c[:, None, None] * d[..., 0] - sn[:, None, None] * d[..., 1]) / s[:, None, None] + gw / 2
            y = (sn[:, None, None] * d[..., 0] + c[:, None, None] * d[..., 1]) / s[:, None, None] + gh / 2
            grid = torch.stack([2 * x / (gw - 1) - 1, 2 * y / (gh - 1) - 1], -1)
            g = F.grid_sample(sp[None].expand(B, -1, -1, -1), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
            a = g[:, 3:4] * al.view(B, 1, 1, 1) * ((s > 0.01) & (al > 0.01)).float().view(B, 1, 1, 1)
            Cp = g[:, :3] * a + Cp * (1 - a); A = a + A * (1 - a)
        C = Cp / A.clamp(min=1e-4)
        pl = getattr(self, 'plate', None)                    # per-frame background layer [T,3,H,W] (hybrid program + background)
        out = self.bg.expand(B, -1, self.H, self.W) if pl is None else (pl if B == pl.shape[0] else pl[self.f0:self.f0 + B])
        p = self.prog
        if p['glow']:
            gb = blur(torch.cat([C * (A > 0).float(), A], 1), p['glow']['r'])
            ga = gb[:, 3:4] * p['glow']['alpha']
            out = gb[:, :3] * ga + out * (1 - ga)
        if p['shadow']:
            sh = p['shadow']
            sa = blur(A * sh['alpha'], sh['blur']) if sh['blur'] > 0 else A * sh['alpha']
            sa = torch.roll(sa, shifts=(sh['dy'], sh['dx']), dims=(2, 3))
            if sh['dy'] > 0: sa[:, :, :sh['dy']] = 0
            if sh['dy'] < 0: sa[:, :, sh['dy']:] = 0
            if sh['dx'] > 0: sa[:, :, :, :sh['dx']] = 0
            if sh['dx'] < 0: sa[:, :, :, sh['dx']:] = 0
            out = out * (1 - sa)
        return Cp + out * (1 - A)


def ease_t(name, t):
    """Torch version of kt_render.ease (t already clamped to [0,1])."""
    if name.startswith('bz:'):                      # cubic-bezier timing: table lookup, linear interpolation
        from kt_render import bezier_table
        tab = torch.tensor(bezier_table(name), dtype=t.dtype, device=t.device)
        x = t * (len(tab) - 1); i0 = x.floor().long().clamp(0, len(tab) - 2); w = x - i0
        return tab[i0] * (1 - w) + tab[i0 + 1] * w
    if name == 'linear': return t
    if name == 'in_quad': return t * t
    if name == 'out_cubic': return 1 - (1 - t) ** 3
    if name == 'in_out_cubic': return torch.where(t < .5, 4 * t ** 3, 1 - (-2 * t + 2) ** 3 / 2)
    if name == 'out_back':
        k = 1.70158
        return 1 + (k + 1) * (t - 1) ** 3 + k * (t - 1) ** 2
    if name == 'out_bounce':
        n, d = 7.5625, 2.75
        return torch.where(t < 1 / d, n * t * t, torch.where(t < 2 / d, n * (t - 1.5 / d) ** 2 + .75,
                           torch.where(t < 2.5 / d, n * (t - 2.25 / d) ** 2 + .9375, n * (t - 2.625 / d) ** 2 + .984375)))
    if name == 'out_elastic':
        e = 2 ** (-10 * t) * torch.sin((t * 10 - .75) * (2 * math.pi) / 3) + 1
        return torch.where((t == 0) | (t == 1), t, e)
    raise ValueError(name)


SCALE = torch.tensor([1.0, 1.0, 0.05, 2.0, 0.2])          # per-parameter step size: px, px, log-scale, deg, alpha logit


def _theta(P):
    return torch.stack([P[..., 0], P[..., 1], P[..., 2].exp(), P[..., 3], torch.sigmoid(P[..., 4])], -1)


def track(R, V, levels=((8, 25, 1.0), (4, 20, .5), (2, 15, .25), (0, 15, .1))):
    """Backward glyph tracking from the rest pose. V [T,3,H,W] -> th [T,N,5] (dx, dy, s, rot, alpha), loss [T]."""
    T, N, dev = V.shape[0], R.N, R.dev
    sc = SCALE.to(dev)
    out, losses = torch.zeros(T, N, 5, device=dev), torch.zeros(T, device=dev)
    prev = torch.tensor([0., 0., 0., 0., 4.0], device=dev).repeat(N, 1)                     # (dx, dy, log s, rot, logit a)
    vel = torch.zeros_like(prev)
    for f in range(T - 1, -1, -1):
        R.f0 = f
        init = prev + 0.8 * vel
        init[:, 2] = init[:, 2].clamp(-4, 1.5); init[:, 4] = init[:, 4].clamp(-6, 6)
        Z = (init / sc).requires_grad_(True)
        opt = torch.optim.Adam([Z], lr=1.0)
        for sig, n, lr in levels:
            for g in opt.param_groups: g['lr'] = lr
            tgt = blur(V[f:f + 1], sig)
            for _ in range(n):
                loss = ((blur(R.render(_theta(Z * sc)[None]), sig) - tgt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            cur = Z.detach() * sc
            vel, prev = cur - prev, cur
            out[f] = _theta(cur); losses[f] = loss.detach()
    return out, losses


def program_theta(R, T, easing, S, D, c, dev, delays=None):
    """Per-frame glyph transforms of a program. c = (dx0, dy0, s0, r0, a0) tensors [K] or floats -> [K,T,N,5].
    delays: per-glyph start frames (replace i*S)."""
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]
    i = torch.arange(R.N, device=dev, dtype=torch.float32)[None]
    st = torch.tensor(delays, device=dev, dtype=torch.float32)[None] if delays is not None else i * S
    t = ((f - st) / max(D, 1)).clamp(0, 1)
    p = ease_t(easing, t)
    sh = (1, 1, -1) if isinstance(c[0], (list, tuple)) else (-1, 1, 1)      # c as 5 lists: per-object start values [1,T,N,5]
    dx0, dy0, s0, r0, a0 = [torch.as_tensor(x, device=dev, dtype=torch.float32).reshape(sh) for x in c]
    return torch.stack([dx0 * (1 - p), dy0 * (1 - p), s0 + (1 - s0) * p, r0 * (1 - p), a0 + (1 - a0) * t], -1)


def fit_program(th, topk=10):
    """Closed-form start values for every (easing, stagger, dur); returns the topk by weighted track residual."""
    dev = th.device
    T, N = th.shape[:2]
    obs = torch.stack([th[..., 0], th[..., 1], th[..., 2] - 1, th[..., 3]], -1)            # geometric tracks, rest = 0
    sig = torch.tensor([2.0, 2.0, 0.05, 3.0], device=dev)
    wg = ((th[..., 4] > 0.2) & (th[..., 2] > 0.05)).float()                                 # geometry visible
    wa = (th[..., 2] > 0.05).float()                                                        # alpha observable
    f = torch.arange(T, device=dev, dtype=torch.float32)
    i = torch.arange(N, device=dev, dtype=torch.float32)
    S_ = torch.tensor(STAGGERS, device=dev, dtype=torch.float32)
    D_ = torch.tensor(DURS, device=dev, dtype=torch.float32)
    t = ((f[None, None, :, None] - i[None, None, None] * S_[:, None, None, None]) / D_[None, :, None, None]).clamp(0, 1)  # [S,D,T,N]
    q_a = 1 - t
    ya = th[..., 4] - 1
    ca = (wa * q_a * ya).sum((-1, -2)) / (wa * q_a ** 2).sum((-1, -2)).clamp(min=1e-6)
    ra = (wa * (ya - ca[..., None, None] * q_a) ** 2).sum((-1, -2)) / 0.05 ** 2
    res = []
    for e in EASINGS:
        q = 1 - ease_t(e, t)                                                                # [S,D,T,N]
        den = (wg * q ** 2).sum((-1, -2)).clamp(min=1e-6)
        c = torch.stack([(wg * q * obs[..., k]).sum((-1, -2)) / den for k in range(4)], -1)   # [S,D,4]
        r = sum((wg * (obs[..., k] - c[..., k, None, None] * q) ** 2).sum((-1, -2)) / sig[k] ** 2 for k in range(4))
        res.append((r + ra, c))
    tot = torch.stack([r for r, _ in res])                                                  # [E,S,D]
    C = torch.stack([c for _, c in res])                                                    # [E,S,D,4]
    best = torch.topk(-tot.flatten(), topk).indices
    out = []
    for b in best.tolist():
        e, sd = divmod(b, len(STAGGERS) * len(DURS)); s, d = divmod(sd, len(DURS))
        cc = C[e, s, d]
        out.append(dict(easing=EASINGS[e], stagger=int(STAGGERS[s]), dur=int(DURS[d]),
                        c=[float(cc[0]), float(cc[1]), float(cc[2] + 1), float(cc[3]), float(ca[s, d] + 1)],
                        track_cost=float(tot[e, s, d])))
    if BEZ:
        out += fit_bezier(t, obs, wg, sig, ra, ca, topk)
    if DELAY and DELAY_TRACK:
        out += fit_delays(obs, ya, wg, wa if DELAY_ALPHA else torch.zeros_like(wa), sig, tot if DELAY_ALPHA else tot - ra[None])
    return out


DELAY = False                                               # also per-glyph start times (generalised stagger), see fit_delays
DELAY_ALPHA = True                                          # the opacity track counts in the start-time search
DELAY_IMG = True                                            # verification refines the start times on the re-render error
DELAY_TRACK = True                                          # start-time candidates from the tracks (fit_delays)
DELAY_GLYPH = True                                          # refine_delays_img moves single glyphs (False: common onset + duration only)


def fit_delays(obs, ya, wg, wa, sig, tot, rounds=4):
    """Per-glyph start frames with one shared curve (easing, dur, start values). From the best uniform stagger of every
    (easing, dur), alternating exact steps: given the start values, each glyph's start by exhaustive search over every frame
    (ties -> its uniform start); given the starts, the start values in closed form. A delayed program becomes a candidate only
    if its track cost (chi2) is below the best uniform one by more than the BIC price of the n-1 extra starts; the best one
    per easing goes on to the image verification."""
    dev = obs.device
    T, N = wg.shape
    f = torch.arange(T, device=dev, dtype=torch.float32)
    price = (N - 1) * math.log(max(float(4 * wg.sum() + wa.sum()), 2.0))
    best_uni, res = float(tot.min()), []
    for ei, e in enumerate(EASINGS):
        for di, D in enumerate(DURS.tolist()):
            s0 = int(tot[ei, :, di].argmin())
            uni = torch.arange(N, device=dev, dtype=torch.float32) * float(STAGGERS[s0])
            M = torch.arange(-D, T, device=dev, dtype=torch.float32)                          # every start frame
            tm = ((f[None] - M[:, None]) / D).clamp(0, 1)                                    # [M,T]
            qm, qam = 1 - ease_t(e, tm), 1 - tm
            st = uni.clone()
            for r in range(rounds + 1):
                tt = ((f[:, None] - st[None]) / D).clamp(0, 1)                               # [T,N]
                q, qa = 1 - ease_t(e, tt), 1 - tt
                c = torch.stack([(wg * q * obs[..., k]).sum() / (wg * q ** 2).sum().clamp(min=1e-6) for k in range(4)])
                ca = (wa * qa * ya).sum() / (wa * qa ** 2).sum().clamp(min=1e-6)
                if r == rounds:
                    break
                cost = sum(torch.einsum('tn,mtn->mn', wg, (obs[None, ..., k] - c[k] * qm[..., None]) ** 2) / sig[k] ** 2 for k in range(4)) \
                    + torch.einsum('tn,mtn->mn', wa, (ya[None] - ca * qam[..., None]) ** 2) / 0.05 ** 2      # [M,N]
                st = M[(cost + 1e-6 * (M[:, None] - uni[None]).abs()).argmin(0)]
            cost = sum((wg * (obs[..., k] - c[k] * q) ** 2).sum() / sig[k] ** 2 for k in range(4)) + (wa * (ya - ca * qa) ** 2).sum() / 0.05 ** 2
            res.append((float(cost), e, int(STAGGERS[s0]), D, st, c, ca))
    best = {}
    for z in res:
        if z[0] < best.get(z[1], (np.inf,))[0]:
            best[z[1]] = z
    return [dict(easing=e, stagger=s0, dur=D, delays=[int(x) for x in st.tolist()], track_cost=cost, delay=True,
                 c=[float(c[0]), float(c[1]), float(c[2] + 1), float(c[3]), float(ca + 1)])
            for cost, e, s0, D, st, c, ca in best.values() if best_uni - cost > price]


BEZ = False                                                 # also search every cubic-bezier easing (CSS / After Effects timing)
XB = [round(x, 2) for x in np.linspace(0, 1, 11)]


def fit_bezier(t, obs, wg, sig, ra, ca, topk):
    """Closed form over ALL cubic-bezier easings: for fixed (x1, x2) the track is linear in (a, b, c) = (v, v*y1, v*y2) with
    basis [1-u^3, -3(1-u)^2 u, -3(1-u) u^2], u = x^-1(t); per track 3x3 normal equations, then y1, y2 shared by all tracks
    (weighted least squares over the per-track (a, b, c)), start values re-fitted with that curve. Grid 11 x 11 over (x1, x2)."""
    best = []
    U = torch.linspace(0, 1, 4001, device=t.device)
    for x1 in XB:
        for x2 in XB:
            X = 3 * (1 - U) ** 2 * U * x1 + 3 * (1 - U) * U ** 2 * x2 + U ** 3
            idx = torch.searchsorted(X, t.contiguous().clamp(0, 1)).clamp(1, len(U) - 1)
            x0, xa = X[idx - 1], X[idx]; u = U[idx - 1] + (t - x0) / (xa - x0).clamp(min=1e-9) * (U[idx] - U[idx - 1])
            Bs = torch.stack([1 - u ** 3, -3 * (1 - u) ** 2 * u, -3 * (1 - u) * u ** 2], -1)          # [S,D,T,N,3]
            G = torch.einsum('sdtni,sdtnj,tn->sdij', Bs, Bs, wg) + 1e-6 * torch.eye(3, device=t.device)
            num = den = 0
            for k in range(4):
                h = torch.einsum('sdtni,tn->sdi', Bs, wg * obs[..., k])
                abc = torch.linalg.solve(G, h)                                                     # [S,D,3]
                wk = 1 / sig[k] ** 2
                num = num + wk * abc[..., 0:1] * abc[..., 1:]; den = den + wk * abc[..., 0:1] ** 2
            y = (num / den.clamp(min=1e-9)).clamp(-1.5, 2.5)                                       # shared (y1, y2) [S,D,2]
            q = 1 - (Bs[..., 1] * -1 * y[..., 0, None, None] + Bs[..., 2] * -1 * y[..., 1, None, None] + u ** 3)   # 1 - y(u)
            den2 = (wg * q ** 2).sum((-1, -2)).clamp(min=1e-6)
            c = torch.stack([(wg * q * obs[..., k]).sum((-1, -2)) / den2 for k in range(4)], -1)
            r = sum((wg * (obs[..., k] - c[..., k, None, None] * q) ** 2).sum((-1, -2)) / sig[k] ** 2 for k in range(4)) + ra
            v, i = torch.topk(-r.flatten(), min(topk, r.numel()))
            for vv, ii in zip(v.tolist(), i.tolist()):
                s, d = divmod(ii, len(DURS))
                best.append((-vv, x1, x2, s, d, [float(y[s, d, 0]), float(y[s, d, 1])], c[s, d]))
    best.sort(key=lambda z: z[0])
    out = []
    for cost, x1, x2, s, d, (y1, y2), cc in best[:topk]:
        out.append(dict(easing=f'bz:{x1:.2f},{y1:.3f},{x2:.2f},{y2:.3f}', stagger=int(STAGGERS[s]), dur=int(DURS[d]),
                        c=[float(cc[0]), float(cc[1]), float(cc[2] + 1), float(cc[3]), float(ca[s, d] + 1)], track_cost=float(cost)))
    return out


def rest_offsets(th, cand):
    """Per-glyph rest offsets (x, scale) for one program: tracks = start*(1-p) + b_i, closed form with the shared start
    value. Large b_i mean the assumed layout (size / letter spacing) is off."""
    dev = th.device
    T, N = th.shape[:2]
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]
    i = torch.arange(N, device=dev, dtype=torch.float32)[None]
    q = 1 - ease_t(cand['easing'], ((f - i * cand['stagger']) / max(cand['dur'], 1)).clamp(0, 1))
    w = ((th[..., 4] > 0.2) & (th[..., 2] > 0.05)).float()
    out = []
    for y in (th[..., 0], th[..., 2] - 1):
        W = w.sum(0).clamp(min=1e-6)
        qb, yb = (w * q).sum(0) / W, (w * y).sum(0) / W
        c = (w * (q - qb) * (y - yb)).sum() / (w * (q - qb) ** 2).sum().clamp(min=1e-6)
        out.append(yb - c * qb)
    rest_w = (w * (q < 0.05).float()).sum(0)                                              # frames seen at rest
    return out[0], out[1], rest_w


def glyph_x(app, size, ls):
    """Rest x-centres of the non-space glyphs for a given size / letter spacing (layout of kt_render)."""
    font = load_font(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'fonts', app['font']), size)
    xs, x = [], 0
    for ch in app['text']:
        w = font.getlength(ch)
        if ch != ' ':
            xs.append(x + w / 2)
        x += w + ls
    return (app['canvas'][0] - x) / 2 + np.array(xs)


def layout_search(R, th, cand, ds=range(-10, 11), dls=range(-5, 6)):
    """Pick size / letter spacing whose glyph centres best match the tracked rest positions."""
    bx, bs, rw = rest_offsets(th, cand)
    bx, bs, rw = bx.cpu().numpy(), bs.cpu().numpy(), rw.cpu().numpy()
    if rw.sum() < 1:
        return R.prog, None
    app = R.prog
    X = np.array([c[0] for c in R.centres]) + bx
    k = float(np.sum(rw * (1 + bs)) / rw.sum())                                           # apparent scale ratio
    best = None
    for d in ds:
        sz = app['size'] + d
        if sz < 10:
            continue
        for dl in dls:
            Xc = glyph_x(app, sz, app['letter_spacing'] + dl)
            err = float(np.sum(rw * (Xc - X) ** 2) / rw.sum()) + 4.0 * ((sz / app['size'] - k) * 20) ** 2
            if best is None or err < best[0]:
                best = (err, sz, app['letter_spacing'] + dl)
    a2 = dict(copy.deepcopy(app), size=int(best[1]), letter_spacing=int(best[2]))
    return a2, dict(layout_err=best[0], scale_ratio=k, size=best[1], ls=best[2])


SEL_SIGMA = 0.0                                           # blur used when ranking candidates (robust to appearance error)


def _score(R, V, cd, T, dev):
    x = R.render(program_theta(R, T, cd['easing'], cd['stagger'], cd['dur'], cd['c'], dev, cd.get('delays'))[0])
    return float(((blur(x, SEL_SIGMA) - blur(V, SEL_SIGMA)) ** 2).mean())


def verify(R, V, cands, refine_top=3, steps=((2, 20, .5), (0, 20, .2))):
    """Re-render each candidate program; refine the start values of the best few on the image loss; pick the best."""
    T, dev = V.shape[0], R.dev
    for cd in cands:
        with torch.no_grad():
            cd['img'] = _score(R, V, cd, T, dev)
    cands = sorted(cands, key=lambda x: x['img'])
    sc = torch.tensor([10.0, 10.0, 0.1, 10.0, 0.1], device=dev)
    for cd in cands[:refine_top]:
        Z = (torch.tensor(cd['c'], device=dev) / sc).requires_grad_(True)
        opt = torch.optim.Adam([Z], lr=0.1)
        for sig, n, lr in steps:
            for g in opt.param_groups: g['lr'] = lr
            tgt = blur(V, sig)
            for _ in range(n):
                c = Z * sc
                c = torch.stack([c[0], c[1], c[2].clamp(min=0), c[3], c[4].clamp(0, 1)])
                loss = ((blur(R.render(program_theta(R, T, cd['easing'], cd['stagger'], cd['dur'], c, dev, cd.get('delays'))[0]), sig) - tgt) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            c = Z * sc
            c = [float(c[0]), float(c[1]), max(float(c[2]), 0.0), float(c[3]), min(max(float(c[4]), 0.0), 1.0)]
            img = _score(R, V, dict(cd, c=c), T, dev)
        if img < cd['img']:
            cd['c'], cd['img'] = c, img
    best = min(cands, key=lambda x: x['img'])
    if DELAY and DELAY_IMG:
        best = refine_delays_img(R, V, best)
    return best, cands


@torch.no_grad()
def refine_delays_img(R, V, cd, steps=(4, 2, 1), sweeps=4):
    """Start frames refined on the re-render error (analysis by synthesis: tracks are noisy where glyphs are faint, and real
    opacity and position need not share one timing). A uniform program starts from delays = i*stagger. At each step size:
    the best of a common shift of all starts and the duration +-step, then each glyph's start +-step; repeated while the error
    drops. The result stays uniform (no delays) when the starts end at i*stagger."""
    T, dev = V.shape[0], R.dev
    cd = dict(cd, delays=list(cd['delays']) if cd.get('delays') is not None else [i * cd['stagger'] for i in range(R.N)])
    for h in steps:
        for _ in range(sweeps):
            moved = False
            qs = [dict(cd, delays=[d + sh for d in cd['delays']]) for sh in (-h, h)] + [dict(cd, dur=cd['dur'] + sh) for sh in (-h, h) if 1 <= cd['dur'] + sh <= 48]
            for q in qs:
                q['img'] = _score(R, V, q, T, dev)
            q = min(qs, key=lambda x: x['img'])
            if q['img'] < cd['img']:
                cd, moved = q, True
            for i in range(R.N if DELAY_GLYPH else 0):
                for sh in (-h, h):
                    q = dict(cd, delays=cd['delays'][:i] + [cd['delays'][i] + sh] + cd['delays'][i + 1:])
                    q['img'] = _score(R, V, q, T, dev)
                    if q['img'] < cd['img']:
                        cd, moved = q, True
                        break
            if not moved:
                break
    if cd['delays'] == [i * cd['stagger'] for i in range(R.N)]:
        cd = {k: v for k, v in cd.items() if k != 'delays'}
    return cd


@torch.no_grad()
def refine_font(app, V, best, fonts_list, dsize=(-6, -4, -2, 0, 2, 4, 6)):
    """Font + size search by re-rendering the whole clip with the fitted motion program."""
    T, dev = V.shape[0], V.device
    scores = []
    for fo in fonts_list:
        for ds in dsize:
            a2 = dict(copy.deepcopy(app), font=fo, size=int(max(12, app['size'] + ds)))
            R = Renderer(a2, dev)
            if R.N == 0:
                continue
            img = float(((R.render(program_theta(R, T, best['easing'], best['stagger'], best['dur'], best['c'], dev, best.get('delays'))[0]) - V) ** 2).mean())
            scores.append((img, fo, a2['size']))
    img, fo, sz = min(scores)
    return dict(copy.deepcopy(app), font=fo, size=sz), img


def pred_candidate(pr):
    """The predictor's own animation program as a verification candidate (None if unusable)."""
    an = (pr or {}).get('anim') or {}
    tr = an.get('tracks') or {}
    try:
        return dict(easing=an['easing'] if an.get('easing') in EASINGS else 'linear',
                    stagger=int(max(0, min(12, an.get('stagger', 0)))), dur=int(max(1, min(48, an.get('dur', 12)))),
                    c=[float(tr.get('dx', 0) or 0), float(tr.get('dy', 0) or 0), float(tr.get('scale0', 1) if tr.get('scale0') is not None else 1),
                       float(tr.get('rot0', 0) or 0), float(tr.get('alpha0', 1) if tr.get('alpha0') is not None else 1)],
                    track_cost=-1.0, from_pred=True)
    except Exception:
        return None


def to_program(app, best):
    dx0, dy0, s0, r0, a0 = best['c']
    s0, a0 = max(s0, 0.0), min(max(a0, 0.0), 1.0)
    tr = {}
    if abs(dx0) > 4: tr['dx'] = round(dx0, 1)
    if abs(dy0) > 4: tr['dy'] = round(dy0, 1)
    if abs(s0 - 1) > 0.1: tr['scale0'] = round(s0, 3)
    if abs(r0) > 5: tr['rot0'] = round(r0, 1)
    tr['alpha0'] = round(a0, 2)
    p = copy.deepcopy(app)
    p['anim'] = dict(stagger=best['stagger'], dur=best['dur'], easing=best['easing'], tracks=tr)
    if best.get('delays') is not None:
        p['anim']['delays'] = [int(x) for x in best['delays']]
        p['anim']['stagger'] = median_gap(p['anim']['delays'], best['stagger'])
    return p


def median_gap(delays, default):
    """stagger summary of per-glyph starts: the median gap between consecutive starts."""
    return int(min(max(round(float(np.median(np.diff(delays)))), 0), 12)) if len(delays) > 1 else default


APP_KEYS = ('text', 'font', 'size', 'color', 'bg', 'stroke', 'shadow', 'glow', 'letter_spacing')


def appearance(pred, fonts_list):
    """Renderable appearance from a predicted program, neutral defaults for missing/invalid fields (no ground truth used)."""
    d = dict(text='A', font=fonts_list[0], size=48, color=[255, 255, 255], bg=[0, 0, 0], stroke=None, shadow=None, glow=None,
             letter_spacing=0, canvas=[384, 160], fps=24, T=48)
    for k in APP_KEYS:
        if k in pred and pred[k] is not None or k in ('stroke', 'shadow', 'glow'):
            d[k] = pred.get(k, d[k])
    try:
        d['text'] = str(d['text']) or 'A'
        if d['font'] not in fonts_list: d['font'] = fonts_list[0]
        d['size'] = int(max(10, min(96, d['size']))); d['letter_spacing'] = int(max(-5, min(20, d['letter_spacing'])))
        d['color'] = [int(max(0, min(255, c))) for c in d['color']][:3]; d['bg'] = [int(max(0, min(255, c))) for c in d['bg']][:3]
        if not isinstance(d['stroke'], dict): d['stroke'] = None
        if not isinstance(d['shadow'], dict): d['shadow'] = None
        if not isinstance(d['glow'], dict): d['glow'] = None
        if d['stroke']: d['stroke'] = dict(w=int(max(1, min(6, d['stroke'].get('w', 1)))), color=[int(max(0, min(255, c))) for c in d['stroke'].get('color', [0, 0, 0])][:3])
        if d['shadow']: d['shadow'] = dict(dx=int(d['shadow'].get('dx', 2)), dy=int(d['shadow'].get('dy', 2)), blur=float(max(0, d['shadow'].get('blur', 1))), alpha=float(max(0, min(1, d['shadow'].get('alpha', .5)))))
        if d['glow']: d['glow'] = dict(r=float(max(.5, d['glow'].get('r', 3))), alpha=float(max(0, min(1, d['glow'].get('alpha', .5)))))
    except Exception:
        d.update(stroke=None, shadow=None, glow=None)
    return d


def main():
    from kt_render import fonts
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True)
    ap.add_argument('--appearance', default='gt', help="'gt' (oracle) or a prediction json {key: {program: ...}}")
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--refine_font', type=int, default=0)
    ap.add_argument('--sel_sigma', type=float, default=0.0)
    ap.add_argument('--guard', type=int, default=0, help='fall back to the predictor motion if the fit collapses (dur >= 0.8 T)')
    ap.add_argument('--layout', type=int, default=0, help='rest-offset layout correction (size / letter spacing)')
    ap.add_argument('--pred_cand', type=int, default=1, help='add the predictor program as a verification candidate')
    a = ap.parse_args()
    global SEL_SIGMA
    SEL_SIGMA = a.sel_sigma
    dev = torch.device('cuda')
    fl = [os.path.basename(x) for x in fonts()]
    pred = None if a.appearance == 'gt' else json.load(open(a.appearance))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    clips = sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))[:a.n]
    for j, c in enumerate(clips):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res:
            continue
        t0 = time.time()
        gt = json.load(open(c[:-4] + '.json'))
        app = {k: gt[k] for k in APP_KEYS + ('canvas', 'fps', 'T')} if pred is None else appearance((pred.get(key) or {}).get('program') or {}, fl)
        V = torch.tensor(load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = Renderer(app, dev)
        if R.N == 0:
            res[key] = dict(raw='', program=to_program(app, dict(easing='linear', stagger=0, dur=12, c=[0, 0, 1, 0, 1])), fit=dict(err='no glyphs'))
        else:
            th, tl = track(R, V)
            pc = pred_candidate((pred.get(key) or {}).get('program')) if pred is not None and a.pred_cand else None
            best, cands = verify(R, V, fit_program(th) + ([dict(pc, c=list(pc['c']))] if pc else []))
            fit_info = {}
            if a.layout:
                app1, lay = layout_search(R, th, best)
                fit_info['layout'] = lay
                if (app1['size'], app1['letter_spacing']) != (R.prog['size'], R.prog['letter_spacing']):
                    R1 = Renderer(app1, dev)
                    th1, tl1 = track(R1, V)
                    best1, cands1 = verify(R1, V, fit_program(th1) + ([dict(pc, c=list(pc['c']))] if pc else []))
                    fit_info['img_layout'] = best1['img']; fit_info['img_before_layout'] = best['img']
                    if best1['img'] < best['img']:
                        R, th, best, cands, tl = R1, th1, best1, cands1, tl1
            prog0 = to_program(R.prog, best)
            if a.refine_font:
                app2, img2 = refine_font(R.prog, V, best, fl)
                fit_info.update(font0=R.prog['font'], size0=R.prog['size'], font1=app2['font'], size1=app2['size'], img_font=img2)
                if (app2['font'], app2['size']) != (R.prog['font'], R.prog['size']):
                    R2 = Renderer(app2, dev)
                    th2, tl2 = track(R2, V)
                    best2, cands2 = verify(R2, V, fit_program(th2) + ([dict(pc, c=list(pc['c']))] if pc else []))
                    fit_info['img_refit'] = best2['img']
                    if best2['img'] < best['img']:
                        R, best, cands, tl = R2, best2, cands2, tl2
            if a.guard and pc and best['dur'] >= 0.8 * V.shape[0] and pc['dur'] < 0.8 * V.shape[0]:
                fit_info['guard'] = dict(easing=best['easing'], stagger=best['stagger'], dur=best['dur'])
                best = dict(pc, img=_score(R, V, pc, V.shape[0], dev))             # collapse -> predictor's motion
            res[key] = dict(raw='', program=to_program(R.prog, best), program_norefine=prog0, refine=fit_info,
                            fit=dict(img=best['img'], track_loss=float(tl.mean()), sec=time.time() - t0,
                                     cands=[{k: cd.get(k) for k in ('easing', 'stagger', 'dur', 'track_cost', 'img', 'from_pred')} for cd in cands], best_from_pred=bool(best.get('from_pred'))))
        json.dump(res, open(a.out, 'w'), indent=1)
        g = gt['anim']; b = res[key]['program']['anim']
        print(f"{key} {time.time() - t0:.1f}s gt {g['easing']}/{g['stagger']}/{g['dur']} pred {b['easing']}/{b['stagger']}/{b['dur']}", flush=True)


if __name__ == '__main__':
    main()
