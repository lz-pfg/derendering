"""Full appearance fit by re-rendering, on top of a fitted motion program (method/kt_fit.py output).

 1. glyph sprites are linear in the two inks (PIL pastes fill / stroke ink through coverage masks), so every glyph is
    stored as coverage maps (fill weight, stroke weight, alpha) and fill / stroke / background colours are differentiable
 2. shadow (sub-pixel offset, Gaussian sigma, alpha) and glow (radius, alpha) are continuous; the discrete structure
    (stroke width 0-4, shadow on/off, glow on/off) is enumerated and the lowest penalised image error wins
 3. font / size / letter spacing searched by re-rendering the whole clip with the fitted appearance and motion
 4. motion re-tracked with the new appearance (kt_fit track -> program search -> verification), old program kept as a
    candidate; the final program is accepted only if its re-render error beats the input program's
"""
import os, sys, json, glob, math, time, argparse, copy
import numpy as np, torch, torch.nn.functional as F, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_render
from kt_render import _glyph_layers, fit_size, fonts
VAR0 = kt_render.VARIATION                          # variable-font instancing when the input program names none
import kt_fit as K
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)

SC = dict(cf=0.1, cs=0.1, bg=0.1, sh=torch.tensor([2.0, 2.0, 1.0, 0.2]), gl=torch.tensor([2.0, 0.2]))
PEN = 0.01                                     # relative image-error penalty per extra effect (stroke / shadow / glow)
CF_PRIOR = None                                # (fill colour 0-1 [3] from the predictor, weight): keeps a hidden fill colour


def blur_t(x, sigma):
    """Separable Gaussian blur of [B,C,H,W], differentiable in sigma (tensor)."""
    r = int(math.ceil(3 * float(sigma))) + 1
    ar = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (ar / sigma) ** 2)
    k = k / k.sum()
    C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def shift_t(x, dx, dy):
    """out(u, v) = x(u - dx, v - dy), bilinear, zeros outside; exact for integer shifts."""
    B, C, H, W = x.shape
    gx = (torch.arange(W, device=x.device, dtype=x.dtype) - dx) / (W - 1) * 2 - 1
    gy = (torch.arange(H, device=x.device, dtype=x.dtype) - dy) / (H - 1) * 2 - 1
    grid = torch.stack(torch.broadcast_tensors(gx[None, :], gy[:, None]), -1)[None].expand(B, -1, -1, -1)
    return F.grid_sample(x, grid, mode='bilinear', padding_mode='zeros', align_corners=True)


class AppRenderer:
    """kt_fit.Renderer with the appearance as tensors: P = dict(cf, cs, bg [3] in 0-1, sh [dx, dy, sigma, alpha] | None,
    gl [r, alpha] | None). Geometry (font, size, letter spacing, stroke width) fixed at construction."""

    def __init__(self, prog, w, dev):
        prog = fit_size(copy.deepcopy(prog))
        self.prog, self.w, self.dev = prog, w, dev
        W, H = prog['canvas']
        self.W, self.H = W, H
        p1 = dict(prog, color=[255, 0, 0], stroke=dict(w=w, color=[0, 255, 0]) if w else None)
        layers, tw, th = _glyph_layers(p1)
        ox, oy = (W - tw) / 2, (H - th) / 2
        self.maps = []
        for L in layers:
            m = torch.tensor(np.asarray(L['im']), dtype=torch.float32, device=dev).permute(2, 0, 1) / 255.
            self.maps.append(torch.stack([m[0], m[1], m[3]]))                                 # fill w, stroke w, alpha
        self.centres = [(ox + L['cx'], oy + L['cy']) for L in layers]
        self.N = len(layers)
        v, u = torch.meshgrid(torch.arange(H, device=dev, dtype=torch.float32), torch.arange(W, device=dev, dtype=torch.float32), indexing='ij')
        self.uv = torch.stack([u, v], -1)

    def render(self, th, P):
        B = th.shape[0]
        Cp = torch.zeros(B, 3, self.H, self.W, device=self.dev); A = torch.zeros(B, 1, self.H, self.W, device=self.dev)
        cf, cs = P['cf'].clamp(0, 1).view(1, 3, 1, 1), P['cs'].clamp(0, 1).view(1, 3, 1, 1)
        for i, (mp, (X, Y)) in enumerate(zip(self.maps, self.centres)):
            dx, dy, s, r, al = th[:, i, 0], th[:, i, 1], th[:, i, 2].clamp(min=1e-3), th[:, i, 3] * math.pi / 180, th[:, i, 4]
            gh, gw = mp.shape[1:]
            c, sn = torch.cos(r), torch.sin(r)
            d = self.uv[None] - torch.stack([X + dx, Y + dy], -1)[:, None, None]
            x = (c[:, None, None] * d[..., 0] - sn[:, None, None] * d[..., 1]) / s[:, None, None] + gw / 2
            y = (sn[:, None, None] * d[..., 0] + c[:, None, None] * d[..., 1]) / s[:, None, None] + gh / 2
            grid = torch.stack([2 * x / (gw - 1) - 1, 2 * y / (gh - 1) - 1], -1)
            g = F.grid_sample(mp[None].expand(B, -1, -1, -1), grid, mode='bilinear', padding_mode='zeros', align_corners=True)
            rgb = cf * g[:, 0:1] + cs * g[:, 1:2]
            a = g[:, 2:3] * al.view(B, 1, 1, 1) * ((s > 0.01) & (al > 0.01)).float().view(B, 1, 1, 1)
            Cp = rgb * a + Cp * (1 - a); A = a + A * (1 - a)
        C = Cp / A.clamp(min=1e-4)
        out = P['bg'].clamp(0, 1).view(1, 3, 1, 1).expand(B, -1, self.H, self.W)
        if P.get('gl') is not None:
            gb = blur_t(torch.cat([C * (A > 0).float(), A], 1), P['gl'][0].clamp(0.5, 12))
            ga = gb[:, 3:4] * P['gl'][1].clamp(0, 1)
            out = gb[:, :3] * ga + out * (1 - ga)
        if P.get('sh') is not None:
            sh = P['sh']
            sa = shift_t(blur_t(A * sh[3].clamp(0, 1), sh[2].clamp(0.3, 6)), sh[0], sh[1])
            out = out * (1 - sa)
        return Cp + out * (1 - A)


def init_params(prog, sh_on, gl_on, dev):
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)
    P = dict(cf=t(prog['color']) / 255, cs=t(prog['stroke']['color'] if prog['stroke'] else [0, 0, 0]) / 255, bg=t(prog['bg']) / 255)
    if sh_on:
        s = prog['shadow']
        P['sh'] = t([s['dx'], s['dy'], max(s['blur'], 0.3), s['alpha']] if s else [2.0, 3.0, 1.5, 0.5])
    if gl_on:
        g = prog['glow']
        P['gl'] = t([g['r'], g['alpha']] if g else [4.0, 0.5])
    return P


def img_loss(AR, th, V, P):
    return float(((AR.render(th, P) - V) ** 2).mean())


@torch.no_grad()
def init_effects(AR, th, V, P, prog):
    """Coarse starts for the non-convex effect parameters: shadow integer offset grid, glow radius."""
    if 'sh' in P and not prog['shadow']:
        best = None
        for dx in range(-6, 7):
            for dy in range(-6, 7):
                Q = dict(P, sh=torch.tensor([dx, dy, 1.5, 0.5], device=V.device))
                l = img_loss(AR, th, V, Q)
                if best is None or l < best[0]:
                    best = (l, Q['sh'])
        P['sh'] = best[1]
    if 'gl' in P and not prog['glow']:
        P['gl'] = min(((img_loss(AR, th, V, dict(P, gl=torch.tensor([r, 0.5], device=V.device))), torch.tensor([r, 0.5], device=V.device))
                       for r in (2.0, 4.0, 7.0)), key=lambda x: x[0])[1]
    return P


def fit_cont(AR, th, V, P0, steps=((0.1, 60), (0.03, 40))):
    """Adam on the continuous appearance parameters with motion fixed."""
    sc = {k: (SC[k].to(V.device) if torch.is_tensor(SC[k]) else SC[k]) for k in P0}
    Z = {k: (P0[k] / sc[k]).clone().requires_grad_(True) for k in P0}
    opt = torch.optim.Adam(list(Z.values()), lr=0.1)
    for lr, n in steps:
        for g in opt.param_groups: g['lr'] = lr
        for _ in range(n):
            loss = ((AR.render(th, {k: Z[k] * sc[k] for k in Z}) - V) ** 2).mean()
            if CF_PRIOR is not None:
                loss = loss + CF_PRIOR[1] * ((Z['cf'] * sc['cf'] - CF_PRIOR[0]) ** 2).sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return {k: (Z[k] * sc[k]).detach() for k in Z}


def to_app(prog, w, P):
    """Rounded appearance (program format) from the fitted tensors."""
    c = lambda x: [int(round(float(v) * 255)) for v in x.clamp(0, 1)]
    p = copy.deepcopy(prog)
    p['color'], p['bg'] = c(P['cf']), c(P['bg'])
    p['stroke'] = dict(w=int(w), color=c(P['cs'])) if w else None
    if 'sh' in P:
        s = P['sh']
        p['shadow'] = dict(dx=int(round(float(s[0]))), dy=int(round(float(s[1]))), blur=round(max(float(s[2]), 0.0), 2), alpha=round(min(max(float(s[3]), 0.0), 1.0), 3))
    else:
        p['shadow'] = None
    p['glow'] = dict(r=round(min(max(float(P['gl'][0]), 0.5), 12.0), 2), alpha=round(min(max(float(P['gl'][1]), 0.0), 1.0), 3)) if 'gl' in P else None
    return p


def motion_theta(prog, N, T, dev):
    an, tr = prog['anim'], prog['anim']['tracks']
    c = [tr.get('dx', 0.0), tr.get('dy', 0.0), tr.get('scale0', 1.0), tr.get('rot0', 0.0), tr.get('alpha0', 1.0)]
    R = type('R', (), {'N': N})
    return K.program_theta(R, T, an['easing'], an['stagger'], an['dur'], c, dev, an.get('delays'))[0], \
        dict(easing=an['easing'], stagger=an['stagger'], dur=an['dur'], c=[float(x) for x in c], delays=an.get('delays'))


TMP = os.path.join(KT_TMP, 'kt_app')


H264 = ('avc1', 'h264', 'H264', 'x264')


def h264_write(fr, fps, crf, path):
    """frames [T,H,W,3] uint8 -> libx264 file at this CRF; returns the file size in bytes."""
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(path, (fr.shape[2], fr.shape[1]), fps=fps, codec='libx264', quality=None, macro_block_size=1,
                                    output_params=['-crf', str(crf), '-pix_fmt', 'yuv420p', '-preset', 'medium'])
    w.send(None)
    for f in fr:
        w.send(np.ascontiguousarray(f))
    w.close()
    return os.path.getsize(path)


VSIZE = None                                        # H.264 rate matching: size in bytes of the video file (None = off)


@torch.no_grad()
def rate_crf(x, codec, crfs=tuple(range(14, 40, 2))):
    """Unknown H.264 quality from the bitrate: the CRF at which this render encodes to the video file's size (bisection,
    sizes fall with CRF). Unlike the pixel error it does not need an exact render - a render that is slightly off
    always prefers the lowest CRF by error, but still has the video's complexity."""
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f'rate_{os.uname().nodename}_{os.getpid()}.mp4')
    fr = (x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    sz = {}
    size = lambda i: sz.setdefault(i, h264_write(fr, codec[1], crfs[i], path))
    lo, hi = 0, len(crfs) - 1
    if size(lo) <= VSIZE:
        return crfs[lo]
    if size(hi) >= VSIZE:
        return crfs[hi]
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if size(mid) > VSIZE else (lo, mid)
    return crfs[lo] if abs(math.log(size(lo) / VSIZE)) < abs(math.log(size(hi) / VSIZE)) else crfs[hi]


@torch.no_grad()
def codec_err(x, V, codec, sub=None):
    """MSE between the video and the render after the render goes through the video's own codec (fourcc, fps[, crf]):
    effects that only imitate compression blur stop paying off, the true appearance re-encodes to nearly the video
    itself. H.264 goes through libx264 at codec[2] (CRF, estimated per clip by calibrate_crf)."""
    os.makedirs(TMP, exist_ok=True)
    path = os.path.join(TMP, f'codec_{os.uname().nodename}_{os.getpid()}.mp4')
    fr = (x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
    if codec[0] in H264:
        h264_write(fr, codec[1], codec[2], path)
    else:
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec[0]), codec[1], (fr.shape[2], fr.shape[1]))
        for f in fr:
            vw.write(np.ascontiguousarray(f[..., ::-1]))
        vw.release()
    y = torch.tensor(K.load_video(path), dtype=torch.float32, device=V.device).permute(0, 3, 1, 2) / 255.
    return float(((y - V) ** 2).mean()) if sub is None else float(((y[sub] - V[sub]) ** 2).mean())   # sub: frame subset


ENGINE = 'pil'                                      # 'css': effect structure + CRF chosen on Chromium renders (the video's engine)


def engine_render(prog, dev):
    """The program rendered by the target engine (headless Chromium, renderer/kt_css) -> [T,3,H,W] in 0-1."""
    from kt_css import render_css
    return torch.tensor(render_css(prog), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.


def rest_frames(prog, T, kmin=4):
    """Frames in which every glyph is at rest (after the last glyph's animation ends); at least the last kmin."""
    n, a = sum(c != ' ' for c in prog['text']), prog['anim']
    end = max(a['delays']) + a['dur'] if a.get('delays') else (n - 1) * a['stagger'] + a['dur']
    return list(range(min(max(int(math.ceil(end)), 0), T - kmin), T))


def engine_rest(prog, dev):
    """Rest pose of the program in the target engine -> [3,H,W]."""
    return engine_render(dict(prog, T=1, anim=dict(stagger=0, dur=1, easing='linear', tracks={})), dev)[0]


def refine_fx(prog, target, dev, steps=((1, .5, .1, 1., .1), (1, .25, .05, .5, .05))):
    """Shadow / glow parameters tuned in the engine itself: coordinate search on the rest frame (target [3,H,W]).
    The proxy's blur and alpha do not transfer exactly to the browser's text-shadow. Returns (program, error, evals)."""
    p = copy.deepcopy(prog)
    err = lambda q: float(((engine_rest(q, dev) - target) ** 2).mean())
    best, n = err(p), 1
    for dxy, bl, al, r, ga in steps:
        par = ([('shadow', 'dx', dxy, -8, 8), ('shadow', 'dy', dxy, -8, 8), ('shadow', 'blur', bl, 0., 4.), ('shadow', 'alpha', al, .05, 1.)] if p['shadow'] else []) + \
              ([('glow', 'r', r, .5, 12.), ('glow', 'alpha', ga, .05, 1.)] if p['glow'] else [])
        for _ in range(2):                          # sweeps at this step size
            moved = False
            for e, k, st, lo, hi in par:
                for d in (st, -st):
                    v = min(max(p[e][k] + d, lo), hi)
                    if v == p[e][k]:
                        continue
                    q = copy.deepcopy(p); q[e][k] = v
                    l = err(q); n += 1
                    if l < best:
                        best, p, moved = l, q, True
                        break
            if not moved:
                break
    return p, best, n


GENERIC_FX = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))


def refine_fx_multi(prog, target, dev):
    """refine_fx from the proxy's parameters and from generic ones (a proxy fit that ended at alpha ~ 0 is a dead start)."""
    starts = [prog]
    for sh in (GENERIC_FX['shadow'] if prog['shadow'] else (None,)):
        starts.append(dict(prog, shadow=copy.deepcopy(sh), glow=copy.deepcopy(GENERIC_FX['glow'][0]) if prog['glow'] else None))
    return min((refine_fx(q, target, dev) for q in starts), key=lambda t: t[1])[0]


GLOW_RMIN = 1.0                                     # a glow narrower than this (px) cannot be told from edge / codec blur


def invisible(p):
    """Effects of a program that cannot be seen: an outline in the background colour, a shadow hidden behind its glyph
    (no offset, no blur) or transparent, a transparent glow or one narrower than GLOW_RMIN. Such a candidate is the simpler
    structure."""
    out = []
    if p['stroke'] and float(np.linalg.norm(np.array(p['stroke']['color'], float) - np.array(p['bg'], float))) < 12:
        out.append('stroke')
    sh, gl = p['shadow'], p['glow']
    if sh and (sh['alpha'] < .1 or math.hypot(sh['dx'], sh['dy']) + sh['blur'] < 1.5):
        out.append('shadow')
    if gl and (gl['alpha'] < .1 or gl['r'] < GLOW_RMIN):
        out.append('glow')
    return out


def pil_rest(prog, dev):
    """Rest pose of the program in the PIL proxy -> [3,H,W]."""
    R = K.Renderer(prog, dev)
    return R.render(torch.tensor([0., 0., 1., 0., 1.], device=dev).repeat(1, R.N, 1))[0]


@torch.no_grad()
def refine_layout(prog, target, dev, extra=(), d=(-2, -1, 0, 1, 2), engine='css'):
    """Font (among the measured candidates), size and letter spacing re-chosen in the engine on the rest frame: the
    proxy's glyph positions differ from the browser's by up to 2 px, which hides a size error of 1.
    Returns (program, rest error)."""
    rest = engine_rest if engine == 'css' else pil_rest
    err = lambda q: float(((rest(q, dev) - target) ** 2).mean())
    base = min([prog] + [dict(prog, font=e[0], size=int(e[1]), letter_spacing=int(e[2])) for e in extra], key=err)
    return min(((q, err(q)) for q in (dict(base, size=int(max(12, base['size'] + a)), letter_spacing=int(base['letter_spacing'] + b)) for a in d for b in d)), key=lambda t: t[1])


def calibrate_crf(x, V, codec, crfs=(18, 22, 26, 30, 34)):
    """Unknown H.264 quality: the CRF whose re-encoding of the current best render is closest to the video."""
    if codec is None or codec[0] not in H264:
        return codec
    return (codec[0], codec[1], min(crfs, key=lambda c: codec_err(x, V, (codec[0], codec[1], c))))


JOINT = False                                       # H.264: CRF chosen per effect structure (each candidate gets its best CRF)
STRUCT = 'greedy'                                   # structure search: 'greedy' | 'full' (all 20) | 'forward' (from no effects)
                                                    # | 'local' (from the predictor's structure, one change at a time)
SEL_REST = False                                    # structure chosen on the error of the rest frames only (no motion residual)
REFINE = False                                      # css engine: shadow / glow parameters tuned in the engine (refine_fx)
REFINE_LAYOUT = False                               # css engine: font / size / letter spacing re-chosen in the engine at rest
VISIBLE = False                                     # a candidate with an invisible effect counts as the simpler structure
FX_MULTI = True                                     # engine tuning from the proxy fit and generic starts (False: proxy fit only)
LAY = None                                          # per clip: font / size / letter spacing of the OUTPUT program when the engine
                                                    # re-chose them; the proxy keeps its own layout (its glyphs sit up to 2 px
                                                    # away from the browser's, so its best size is not the browser's)
AUTO = False                                        # engine picked per clip: the one whose render of the program is closer


def joint_crf(x, V, codec, crfs=(18, 22, 26, 30, 34)):
    """(error, CRF) of the best re-encoding of this render: coarse grid, then +-2 around its best."""
    e = {c: codec_err(x, V, (codec[0], codec[1], c)) for c in crfs}
    b = min(e, key=e.get)
    for c in (b - 2, b + 2):
        e[c] = codec_err(x, V, (codec[0], codec[1], c))
    b = min(e, key=e.get)
    return e[b], b


def fit_structure(prog, V, Vs, fs, dev, ws=(0, 1, 2, 3, 4), prior=None, codec=None):
    """Stroke width with shadow + glow on (richest model), then try dropping shadow / glow at the best width;
    continuous params fitted on a frame subset, lowest penalised error wins. prior = (w, sh, gl) of the predictor: the
    penalty then counts departures from it (and that structure is always tried) instead of counting effects.
    codec = (fourcc, fps): select on the error after re-encoding the render with the video's codec."""
    ARs, res = {}, []
    rest = rest_frames(prog, V.shape[0])
    sub = rest if SEL_REST else None
    target = V[rest].mean(0)

    def one(w, sh_on, gl_on):
        if w not in ARs:
            ARs[w] = AppRenderer(prog, w, dev)
        AR = ARs[w]
        thf = motion_theta(prog, AR.N, V.shape[0], dev)[0]
        th = thf[fs]
        P = fit_cont(AR, th, Vs, init_effects(AR, th, Vs, init_params(prog, sh_on, gl_on, dev), prog))
        with torch.no_grad():
            l = img_loss(AR, th, Vs, P)
            fxp = None
            pc = dict(to_app(prog, w, P), anim=prog['anim'], **(LAY or {}))
            if ENGINE == 'css':
                if REFINE and (sh_on or gl_on):
                    pc = refine_fx_multi(pc, target, dev) if FX_MULTI else refine_fx(pc, target, dev)[0]
                    fxp = (pc['shadow'], pc['glow'])
                x = engine_render(pc, dev)
            else:
                x = AR.render(thf, P)
            drop = invisible(pc) if VISIBLE else []
            crf = None
            if codec and VSIZE and codec[0] in H264:
                crf = rate_crf(x, codec)
                ls = codec_err(x, V, (codec[0], codec[1], crf), sub)
            elif codec and JOINT and codec[0] in H264:
                ls, crf = joint_crf(x, V, codec)
            else:
                ls = codec_err(x, V, codec, sub) if codec else (float(((x - V) ** 2).mean()) if ENGINE == 'css' else l)
        n = ((w != prior[0]) + (sh_on != prior[1]) + (gl_on != prior[2])) if prior else ((w > 0) + sh_on + gl_on)
        r = dict(w=w, sh=sh_on, gl=gl_on, loss=l, sel=ls, pen=ls * (1 + PEN * n) if not drop else float('inf'), P=P, crf=crf, fxp=fxp, drop=drop)
        res.append(r)
        return r
    if AppRenderer(prog, 0, dev).N == 0:
        return None
    if STRUCT == 'full':                            # all 20 structures
        for w in ws:
            for sh_on, gl_on in ((1, 1), (0, 1), (1, 0), (0, 0)):
                one(w, sh_on, gl_on)
    elif STRUCT == 'forward':                       # plain text first; add the effect that pays most, while one still pays
        cur = one(0, 0, 0)
        while True:
            nb = [(w, cur['sh'], cur['gl']) for w in ws if w > 0] if cur['w'] == 0 else []
            nb += [(cur['w'], 1, cur['gl'])] if not cur['sh'] else []
            nb += [(cur['w'], cur['sh'], 1)] if not cur['gl'] else []
            b = min((one(*c) for c in nb), key=lambda r: r['pen']) if nb else None
            if b is None or b['pen'] >= cur['pen']:
                break
            cur = b
    elif STRUCT == 'local':                         # the predictor's structure first; one change at a time while it pays
        done = {}

        def ev(c):
            if c not in done:
                r = one(*c)
                if r['drop']:                           # invisible effects: this candidate is the simpler structure
                    r = ev((0 if 'stroke' in r['drop'] else c[0], 0 if 'shadow' in r['drop'] else c[1], 0 if 'glow' in r['drop'] else c[2]))
                done[c] = r
            return done[c]
        cur = ev(tuple(prior) if prior else (0, 0, 0))
        while True:
            c = (cur['w'], cur['sh'], cur['gl'])
            nb = [(w, c[1], c[2]) for w in ws if w != c[0]] + [(c[0], 1 - c[1], c[2]), (c[0], c[1], 1 - c[2])]
            b = min((ev(x) for x in nb), key=lambda r: r['pen'])
            if b['pen'] >= cur['pen']:
                break
            cur = b
    else:
        bw = min((one(w, 1, 1) for w in ws), key=lambda r: r['pen'])['w']
        for sh_on, gl_on in ((0, 1), (1, 0), (0, 0)):
            one(bw, sh_on, gl_on)
    if prior and not any((r['w'], r['sh'], r['gl']) == tuple(prior) for r in res):
        one(*prior)
    if min(r['pen'] for r in res) == float('inf'):
        one(0, 0, 0)
    return min(res, key=lambda r: r['pen']), [{k: r[k] for k in ('w', 'sh', 'gl', 'loss', 'sel', 'crf', 'drop')} for r in res]


@torch.no_grad()
def layout_search(prog, w, P, V, dev, fl, dsz=(-4, -2, 0, 2, 4), dsz2=(-2, -1, 0, 1, 2), dls=(-3, -2, -1, 0, 1, 2, 3), extra=None):
    """Font x size, then size x letter spacing, by re-rendering the whole clip with the fitted appearance + motion.
    extra = (font, size, letter_spacing) measured from the rest frame (kt_font), or a list of them: more candidates, same score."""
    def score(p):
        AR = AppRenderer(p, w, dev)
        if AR.N == 0:
            return 1e9
        return img_loss(AR, motion_theta(p, AR.N, V.shape[0], dev)[0], V, P)
    best = (score(prog), prog)
    for e in ([extra] if extra and not isinstance(extra[0], (list, tuple)) else extra or []):
        pe = dict(copy.deepcopy(prog), font=e[0], size=int(e[1]), letter_spacing=int(e[2]))
        best = min(best, (score(pe), pe), key=lambda x: x[0])
    for fo in fl:
        for d in dsz:
            p = dict(copy.deepcopy(prog), font=fo, size=int(max(12, prog['size'] + d)))
            l = score(p)
            if l < best[0]:
                best = (l, p)
    base = best[1]
    for d in dsz2:
        for dl in dls:
            p = dict(copy.deepcopy(base), size=int(max(12, base['size'] + d)), letter_spacing=int(base['letter_spacing'] + dl))
            l = score(p)
            if l < best[0]:
                best = (l, p)
    return best[1]


def run_clip(prog_in, V, dev, fl, retrack=True):
    t0 = time.time()
    T = V.shape[0]
    fs = torch.arange(0, T, 2, device=dev)
    Vs = V[fs]
    info = {}
    R0 = K.Renderer(prog_in, dev)
    if R0.N == 0:
        return prog_in, dict(err='no glyphs')
    _, cand0 = motion_theta(prog_in, R0.N, T, dev)
    with torch.no_grad():
        img_in = K._score(R0, V, cand0, T, dev)
    info['img_in'] = img_in
    # 1. structure + continuous appearance
    st = fit_structure(prog_in, V, Vs, fs, dev)
    if st is None:
        return prog_in, dict(err='no glyphs')
    b, info['configs'] = st
    info['t_struct'] = time.time() - t0
    prog = dict(to_app(prog_in, b['w'], b['P']), anim=prog_in['anim'])
    # 2. layout search with the fitted appearance, then re-fit continuous params
    prog2 = layout_search(prog, b['w'], b['P'], V, dev, fl)
    info['layout'] = dict(font=[prog_in['font'], prog2['font']], size=[prog_in['size'], prog2['size']], ls=[prog_in['letter_spacing'], prog2['letter_spacing']])
    AR = AppRenderer(prog2, b['w'], dev)
    th = motion_theta(prog2, AR.N, T, dev)[0]
    P = fit_cont(AR, th, V, b['P'], steps=((0.05, 40), (0.02, 20)))
    prog = dict(to_app(prog2, b['w'], P), anim=prog_in['anim'])
    info['t_layout'] = time.time() - t0
    # 3. motion re-track with the new appearance; previous program stays a candidate
    if retrack:
        R = K.Renderer(prog, dev)
        thr, tl = K.track(R, V)
        best, _ = K.verify(R, V, K.fit_program(thr) + [dict(cand0, c=list(cand0['c']), from_prev=True)])
        info['retrack'] = dict(easing=best['easing'], stagger=best['stagger'], dur=best['dur'], from_prev=bool(best.get('from_prev')), img=best['img'])
        prog = K.to_program(prog, best)
        # 4. final appearance polish with the new motion
        AR = AppRenderer(prog, b['w'], dev)
        th = motion_theta(prog, AR.N, T, dev)[0]
        P = fit_cont(AR, th, V, P, steps=((0.03, 30),))
        prog = dict(to_app(prog, b['w'], P), anim=prog['anim'])
    R1 = K.Renderer(prog, dev)
    with torch.no_grad():
        img_out = K._score(R1, V, motion_theta(prog, R1.N, T, dev)[1], T, dev)
    info.update(img_out=img_out, accepted=img_out < img_in, sec=time.time() - t0)
    return (prog if img_out < img_in else prog_in), info


def run_clip_late(prog_in, V, dev, fl, prior=False, codec=None, extra=None, sprite=False):
    """Effects chosen after the motion re-track: colours with the input effects -> layout -> re-track -> stroke / shadow /
    glow structure -> polish. Chosen before the motion is right, a thin glow / stroke stands in for the blur of slightly
    misplaced glyphs (false-positive effects). sprite: the re-track uses glyph sprites cut from the rest frame (kt_sprite),
    so a font that is only close does not bend the motion."""
    global ENGINE, LAY
    LAY = None
    kt_render.VARIATION = prog_in.get('variation', VAR0)   # instance retrieved with the font (kt_font --index2)
    t0 = time.time()
    T = V.shape[0]
    fs = torch.arange(0, T, 2, device=dev)
    Vs = V[fs]
    info = {}
    R0 = K.Renderer(prog_in, dev)
    if R0.N == 0:
        return prog_in, dict(err='no glyphs')
    _, cand0 = motion_theta(prog_in, R0.N, T, dev)
    with torch.no_grad():
        img_in = K._score(R0, V, cand0, T, dev)
    info['img_in'] = img_in
    # 1. continuous appearance with the input structure
    w0 = prog_in['stroke']['w'] if prog_in['stroke'] else 0
    AR = AppRenderer(prog_in, w0, dev)
    th = motion_theta(prog_in, AR.N, T, dev)[0][fs]
    P = fit_cont(AR, th, Vs, init_params(prog_in, bool(prog_in['shadow']), bool(prog_in['glow']), dev))
    prog = dict(to_app(prog_in, w0, P), anim=prog_in['anim'])
    # 2. layout search
    prog2 = layout_search(prog, w0, P, V, dev, fl, extra=extra)
    info['layout'] = dict(font=[prog_in['font'], prog2['font']], size=[prog_in['size'], prog2['size']], ls=[prog_in['letter_spacing'], prog2['letter_spacing']])
    if AUTO or (REFINE_LAYOUT and ENGINE == 'css'):
        tgt = V[rest_frames(prog2, T)].mean(0)
        ex = [extra] if extra and not isinstance(extra[0], (list, tuple)) else extra or []
        cand = {}
        if AUTO:                                    # which engine drew this video: each re-chooses size / spacing on the
            cand = {g: refine_layout(prog2, tgt, dev, ex, engine=g) for g in ('pil', 'css')}     # rest frame; lower error wins
            ENGINE = min(cand, key=lambda g: cand[g][1])
            info['engine'] = dict(pil=cand['pil'][1], css=cand['css'][1], pick=ENGINE)
        if REFINE_LAYOUT and ENGINE == 'css':
            q = (cand.get('css') or refine_layout(prog2, tgt, dev, ex))[0]
            LAY = dict(font=q['font'], size=q['size'], letter_spacing=q['letter_spacing'])
            info['layout_engine'] = dict(font=[prog2['font'], q['font']], size=[prog2['size'], q['size']], ls=[prog2['letter_spacing'], q['letter_spacing']])
    # 3. motion re-track; previous program stays a candidate
    R = K.Renderer(prog2, dev)
    cands = []
    if sprite:                                      # 1: sprites only; 2: sprites and the font, verified with the font
        from kt_sprite import SpriteRenderer
        S = SpriteRenderer(R, V[-1])
        cands += K.fit_program(K.track(S, V)[0])
    if sprite != 1:
        cands += K.fit_program(K.track(R, V)[0])
    best, _ = K.verify(S if sprite == 1 else R, V, cands + [dict(cand0, c=list(cand0['c']), from_prev=True)])
    info['retrack'] = dict(easing=best['easing'], stagger=best['stagger'], dur=best['dur'], from_prev=bool(best.get('from_prev')), img=best['img'],
                           delays=best.get('delays'))
    prog = K.to_program(prog2, best)
    # 4. stroke / shadow / glow structure with the re-tracked motion
    if codec is not None and codec[0] in H264 and not JOINT and not VSIZE:
        R = K.Renderer(prog, dev)
        with torch.no_grad():
            codec = calibrate_crf(engine_render(prog, dev) if ENGINE == 'css' else R.render(motion_theta(prog, R.N, T, dev)[0]), V, codec)
        info['crf'] = codec[2]
    b, info['configs'] = fit_structure(prog, V, Vs, fs, dev, prior=(w0, int(bool(prog_in['shadow'])), int(bool(prog_in['glow']))) if prior else None, codec=codec)
    if b.get('crf') is not None:
        info['crf'] = b['crf']
    # 5. polish on all frames
    AR = AppRenderer(prog, b['w'], dev)
    th = motion_theta(prog, AR.N, T, dev)[0]
    P = fit_cont(AR, th, V, b['P'], steps=((0.03, 30),))
    prog = dict(to_app(prog, b['w'], P), anim=prog['anim'])
    R1 = K.Renderer(prog, dev)
    with torch.no_grad():
        img_out = K._score(R1, V, motion_theta(prog, R1.N, T, dev)[1], T, dev)
    ok = img_out < img_in
    if b.get('fxp'):                                # shadow / glow as tuned in the engine
        prog = dict(prog, shadow=b['fxp'][0], glow=b['fxp'][1])
    if LAY:
        prog = dict(prog, **LAY)
    if ENGINE == 'css' and (LAY or b.get('fxp')):   # the output differs from what the proxy scored: accept in the engine
        with torch.no_grad():
            e = [float(((engine_render(q, dev) - V) ** 2).mean()) for q in (prog_in, prog)]
        info.update(eng_in=e[0], eng_out=e[1])
        ok = e[1] < e[0]
    info.update(img_out=img_out, accepted=ok, sec=time.time() - t0)
    return (prog if ok else prog_in), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True)
    ap.add_argument('--inp', required=True, help='kt_fit output json {key: {program}}')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--retrack', type=int, default=1)
    ap.add_argument('--order', type=int, default=0, help='1 = choose effects after the motion re-track (run_clip_late)')
    ap.add_argument('--pen', type=float, default=0.01, help='relative image-error penalty per extra effect')
    ap.add_argument('--prior', type=int, default=0, help='order 1: penalise departures from the predictor structure')
    ap.add_argument('--layout_cands', default=None, help='kt_font output json: measured font / size / letter spacing as an extra layout candidate')
    ap.add_argument('--col_prior', type=float, default=0.0, help='weight of the pull of the fill colour to the input colour')
    ap.add_argument('--codec', type=int, default=0, help="order 1: select effects on the error after re-encoding with the video's codec")
    ap.add_argument('--sprite_track', type=int, default=0, help='order 1: re-track with glyph sprites from the rest frame (2: with sprites and with the font, verified with the font)')
    ap.add_argument('--fonts', default='known', choices=['known', 'none'], help="layout search over the 17 known fonts, or only the input / measured candidates")
    ap.add_argument('--engine', default='pil', choices=['pil', 'css', 'auto'], help="order 1: effect structure and CRF chosen on renders by this engine (auto: per clip)")
    ap.add_argument('--sel_rest', type=int, default=0, help='effect structure chosen on the rest frames only')
    ap.add_argument('--refine_fx', type=int, default=0, help='css engine: tune shadow / glow parameters in the engine on the rest frame')
    ap.add_argument('--refine_layout', type=int, default=0, help='css engine: re-choose font / size / letter spacing in the engine on the rest frame')
    ap.add_argument('--visible', type=int, default=0, help='a candidate whose effect cannot be seen counts as the simpler structure')
    ap.add_argument('--glow_rmin', type=float, default=1.0, help='--visible: a glow with a smaller radius (px) counts as invisible')
    ap.add_argument('--font_conf', type=float, default=0.0, help='--sprite_track 2: only when the retrieval error (kt_font cands) is below this; else 1')
    ap.add_argument('--bezier', type=int, default=0, help='re-track program search also over all cubic-bezier easings')
    ap.add_argument('--delays', type=int, default=0, help='re-track program search also over per-glyph start times (kt_fit.fit_delays)')
    ap.add_argument('--fx_multi', type=int, default=1, help='--refine_fx: also start the engine tuning from generic shadow / glow parameters')
    ap.add_argument('--crf_joint', type=int, default=0, help='H.264: CRF chosen per effect structure instead of once before the search')
    ap.add_argument('--crf_rate', type=int, default=0, help="H.264: CRF per effect structure from the bitrate (render encoded to the video file's size)")
    ap.add_argument('--struct', default='greedy', choices=['greedy', 'full', 'forward', 'local'], help='effect structure search')
    ap.add_argument('--reverse', type=int, default=0, help="duplicate of a running shard: its clips from the end")
    ap.add_argument('--skip', default=None, help='json written by the other copy of this shard: clips done there are skipped '
                                                 '(default for a forward run <prefix>_s<k>.json: its duplicate <prefix>_r_s<k>.json)')
    a = ap.parse_args()
    if a.skip is None and not a.reverse and a.out.endswith(f'_s{a.shard}.json'):
        a.skip = a.out[:-len(f'_s{a.shard}.json')] + f'_r_s{a.shard}.json'
    global PEN, CF_PRIOR, ENGINE, JOINT, STRUCT, VSIZE, SEL_REST, REFINE, AUTO, REFINE_LAYOUT, VISIBLE, GLOW_RMIN, FX_MULTI
    PEN, ENGINE, JOINT, STRUCT = a.pen, a.engine, bool(a.crf_joint), a.struct
    SEL_REST, REFINE, AUTO = bool(a.sel_rest), bool(a.refine_fx), a.engine == 'auto'
    REFINE_LAYOUT, VISIBLE = bool(a.refine_layout), bool(a.visible)
    GLOW_RMIN, FX_MULTI = a.glow_rmin, bool(a.fx_multi)
    K.BEZ, K.DELAY = bool(a.bezier), bool(a.delays)
    dev = torch.device('cuda')
    fl = [os.path.basename(x) for x in fonts()] if a.fonts == 'known' else []
    inp = json.load(open(a.inp))
    lc = json.load(open(a.layout_cands)) if a.layout_cands else {}
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    clips = sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))[:a.n]
    for j, c in (reversed(list(enumerate(clips))) if a.reverse else enumerate(clips)):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res or key not in inp:
            continue
        if a.skip and os.path.exists(a.skip):
            try:
                if key in json.load(open(a.skip)):
                    continue
            except ValueError:                                              # being written right now
                pass
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        CF_PRIOR = (torch.tensor(inp[key]['program']['color'], dtype=torch.float32, device=dev) / 255., a.col_prior) if a.col_prior > 0 else None
        VSIZE = os.path.getsize(c) if a.crf_rate else None
        cap = cv2.VideoCapture(c)
        fcc, fps = int(cap.get(cv2.CAP_PROP_FOURCC)), cap.get(cv2.CAP_PROP_FPS)
        codec = (''.join(chr((fcc >> 8 * i) & 255) for i in range(4)), fps) if a.codec else None
        m = (lc.get(key) or {}).get('program')
        extra = (m['font'], m['size'], m['letter_spacing']) if m else None
        if m and lc[key].get('font_id', {}).get('cands'):                 # kt_font top-3 fonts with their measured layouts
            extra = [tuple(c[:3]) for c in lc[key]['font_id']['cands']]
        st = a.sprite_track
        if st == 2 and a.font_conf > 0:            # verify motion with the font only when its retrieval match is confident
            c = (inp[key].get('font_id') or {}).get('cands')
            st = 2 if c and c[0][3] < a.font_conf else 1
        prog, info = run_clip_late(inp[key]['program'], V, dev, fl, bool(a.prior), codec, extra, st) if a.order else run_clip(inp[key]['program'], V, dev, fl, bool(a.retrack))
        res[key] = dict(raw='', program=prog, app=info)
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, f"{info.get('sec', 0):.0f}s img {info.get('img_in', 0):.2e} -> {info.get('img_out', 0):.2e}", flush=True)


if __name__ == '__main__':
    main()
