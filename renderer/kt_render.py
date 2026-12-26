"""Kinetic-typography renderer with exact ground-truth programs.

A program is a JSON-able dict:
  text, font, size, color, stroke, shadow, glow, letter_spacing, canvas, fps, T,
  anim: per-glyph entrance — stagger (frames between glyph starts), dur (frames), easing (family + params),
        tracks: dx, dy (start offset, px), scale0, rot0 (deg), alpha0  -> all ease to identity
        optional delays: start frame of every non-space glyph (replaces i*stagger)
Every glyph i starts at frame i*stagger (or delays[i]), runs `dur` frames, and eases each track from its start value to rest.
Rendering a new string with the same program = retargeting.
"""
import math
import os
import glob
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageFilter

FONT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'fonts')
VARIATION = os.environ.get('KT_VARIATION', 'default')   # 'browser': variable fonts at the instance Chromium draws for an
                                                        # @font-face without descriptors (wght 400, opsz = px size)


def load_font(path, size):
    font = ImageFont.truetype(path, size)
    if VARIATION == 'browser' or VARIATION.startswith('wght:'):        # 'wght:550' = browser instance at an explicit weight
        try:
            axes = font.get_variation_axes()
        except Exception:                               # static font
            return font
        wt = float(VARIATION[5:]) if VARIATION.startswith('wght:') else 400
        v = [wt if a['name'].lower() == b'weight' else size if a['name'].lower() == b'optical size' else a['default'] for a in axes]
        font.set_variation_by_axes([min(max(x, a['minimum']), a['maximum']) for x, a in zip(v, axes)])
    return font


_BZ = {}


def bezier_table(name):
    """'bz:x1,y1,x2,y2' (CSS / After Effects cubic-bezier timing) -> y on a 2001-point grid of t (x(u) inverted numerically)."""
    if name not in _BZ:
        x1, y1, x2, y2 = [float(v) for v in name[3:].split(',')]
        u = np.linspace(0, 1, 40001)
        b = lambda p1, p2: 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3
        _BZ[name] = np.interp(np.linspace(0, 1, 2001), b(x1, x2), b(y1, y2))
    return _BZ[name]


def ease(name, t, k=1.70158):
    t = min(max(t, 0.0), 1.0)
    if name.startswith('bz:'):
        return float(np.interp(t, np.linspace(0, 1, 2001), bezier_table(name)))
    if name == 'linear':
        return t
    if name == 'in_quad':
        return t * t
    if name == 'out_cubic':
        return 1 - (1 - t) ** 3
    if name == 'in_out_cubic':
        return 4 * t ** 3 if t < .5 else 1 - (-2 * t + 2) ** 3 / 2
    if name == 'out_back':
        return 1 + (k + 1) * (t - 1) ** 3 + k * (t - 1) ** 2
    if name == 'out_bounce':
        n, d = 7.5625, 2.75
        if t < 1 / d: return n * t * t
        if t < 2 / d: t -= 1.5 / d; return n * t * t + .75
        if t < 2.5 / d: t -= 2.25 / d; return n * t * t + .9375
        t -= 2.625 / d; return n * t * t + .984375
    if name == 'out_elastic':
        if t in (0, 1): return t
        return 2 ** (-10 * t) * math.sin((t * 10 - .75) * (2 * math.pi) / 3) + 1
    raise ValueError(name)


EASINGS = ['linear', 'in_quad', 'out_cubic', 'in_out_cubic', 'out_back', 'out_bounce', 'out_elastic']


def glyph_starts(a, n):
    """Start frame of each of n glyphs: delays (resampled by relative position for another string, i.e. retargeting) or i*stagger."""
    d = a.get('delays')
    if d:
        return list(d) if len(d) == n else [d[int(round(j * (len(d) - 1) / max(n - 1, 1)))] for j in range(n)]
    return [i * a['stagger'] for i in range(n)]


def fonts():
    return sorted(glob.glob(os.path.join(FONT_DIR, '*.[ot]tf')))


def sample_program(rng, text):
    fl = fonts()
    tracks = {}
    kind = rng.choice(['slide', 'drop', 'pop', 'spin', 'fade', 'mixed'])
    if kind in ('slide', 'mixed'): tracks['dx'] = float(rng.choice([-1, 1]) * rng.uniform(20, 80))
    if kind in ('drop', 'mixed'): tracks['dy'] = float(rng.choice([-1, 1]) * rng.uniform(20, 60))
    if kind in ('pop', 'mixed'): tracks['scale0'] = float(rng.choice([rng.uniform(0, .5), rng.uniform(1.5, 3)]))
    if kind == 'spin' or (kind == 'mixed' and rng.random() < .5): tracks['rot0'] = float(rng.uniform(-180, 180))
    tracks['alpha0'] = float(rng.choice([0.0, 0.0, 1.0]))
    if len(tracks) == 1:                     # fade-only programs must actually fade
        tracks['alpha0'] = 0.0
    col = [int(c) for c in rng.integers(80, 256, 3)]
    return dict(text=text, font=os.path.basename(str(rng.choice(fl))), size=int(rng.integers(36, 64)), color=col,
                stroke=dict(w=int(rng.integers(1, 4)), color=[int(c) for c in rng.integers(0, 80, 3)]) if rng.random() < .4 else None,
                shadow=dict(dx=int(rng.integers(-4, 5)), dy=int(rng.integers(1, 6)), blur=float(rng.uniform(0, 3)), alpha=float(rng.uniform(.3, .8))) if rng.random() < .4 else None,
                glow=dict(r=float(rng.uniform(2, 8)), alpha=float(rng.uniform(.3, .9))) if rng.random() < .2 else None,
                letter_spacing=int(rng.integers(-2, 8)), canvas=[384, 160], bg=[int(c) for c in rng.integers(0, 60, 3)],
                fps=24, T=48,
                anim=dict(stagger=int(rng.integers(0, 6)), dur=int(rng.integers(6, 24)), easing=str(rng.choice(EASINGS)),
                          tracks=tracks))


def _glyph_layers(prog):
    font = load_font(os.path.join(FONT_DIR, prog['font']), prog['size'])
    layers, x = [], 0
    asc, desc = font.getmetrics()
    for ch in prog['text']:
        w = font.getlength(ch)
        if ch != ' ':
            pad = 12
            im = Image.new('RGBA', (int(w) + 2 * pad, asc + desc + 2 * pad), (0, 0, 0, 0))
            d = ImageDraw.Draw(im)
            st = prog['stroke']
            d.text((pad, pad), ch, font=font, fill=tuple(prog['color']) + (255,),
                   stroke_width=st['w'] if st else 0, stroke_fill=tuple(st['color']) + (255,) if st else None)
            layers.append(dict(im=im, cx=x + w / 2, cy=(asc + desc) / 2, pad=pad))
        x += w + prog['letter_spacing']
    return layers, x, asc + desc


def fit_size(prog, margin=0.85):
    """Shrink the font size until the string fits the canvas width."""
    W = prog['canvas'][0]
    while prog['size'] > 12:
        font = load_font(os.path.join(FONT_DIR, prog['font']), prog['size'])
        tw = sum(font.getlength(c) + prog['letter_spacing'] for c in prog['text'])
        if tw <= margin * W:
            break
        prog['size'] -= 2
    return prog


def render(prog):
    W, H = prog['canvas']
    prog = fit_size(prog)
    layers, tw, th = _glyph_layers(prog)
    ox, oy = (W - tw) / 2, (H - th) / 2
    a, tr = prog['anim'], prog['anim']['tracks']
    frames = []
    for f in range(prog['T']):
        canvas = Image.new('RGBA', (W, H), tuple(prog['bg']) + (255,))
        text_layer = Image.new('RGBA', (W, H), (0, 0, 0, 0))
        starts = glyph_starts(a, len(layers))
        for i, L in enumerate(layers):
            s0 = starts[i]
            p = ease(a['easing'], (f - s0) / max(a['dur'], 1))
            s = tr.get('scale0', 1.0) + (1 - tr.get('scale0', 1.0)) * p
            r = tr.get('rot0', 0.0) * (1 - p)
            dx, dy = tr.get('dx', 0.0) * (1 - p), tr.get('dy', 0.0) * (1 - p)
            al = tr.get('alpha0', 1.0) + (1 - tr.get('alpha0', 1.0)) * min(max((f - s0) / max(a['dur'], 1), 0), 1)
            if s <= 0.01 or al <= 0.01:
                continue
            g = L['im']
            gw, gh = g.size
            M = cv2.getRotationMatrix2D((gw / 2, gh / 2), r, s)
            M[0, 2] += ox + L['cx'] + dx - gw / 2
            M[1, 2] += oy + L['cy'] + dy - gh / 2
            arr = cv2.warpAffine(np.asarray(g), M, (W, H), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0, 0))
            arr = arr.astype(np.float32); arr[..., 3] *= al
            text_layer = Image.alpha_composite(text_layer, Image.fromarray(arr.astype(np.uint8)))
        if prog['glow']:
            gl = text_layer.filter(ImageFilter.GaussianBlur(prog['glow']['r']))
            ga = np.asarray(gl).astype(np.float32); ga[..., 3] *= prog['glow']['alpha']
            canvas = Image.alpha_composite(canvas, Image.fromarray(ga.astype(np.uint8)))
        if prog['shadow']:
            sh = prog['shadow']
            sa = np.zeros((H, W, 4), np.float32); sa[..., 3] = np.asarray(text_layer)[..., 3] * sh['alpha']
            shi = Image.fromarray(sa.astype(np.uint8)).filter(ImageFilter.GaussianBlur(sh['blur'])) if sh['blur'] > 0 else Image.fromarray(sa.astype(np.uint8))
            shi = shi.transform((W, H), Image.AFFINE, (1, 0, -sh['dx'], 0, 1, -sh['dy']))
            canvas = Image.alpha_composite(canvas, shi)
        canvas = Image.alpha_composite(canvas, text_layer)
        frames.append(np.asarray(canvas.convert('RGB')))
    return np.stack(frames)
