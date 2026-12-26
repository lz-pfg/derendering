"""Why do browser (Chromium) glyphs match PIL best at a smaller size? Renderer-vs-renderer check on the wild GT programs,
no motion, no effects, no codec: the Chromium rest frame is matched against PIL renders over size x letter-spacing
(same soft alpha MSE as kt_font re-rank). Two PIL modes:
  default : the font file's default instance (what kt_render / kt_font index use)
  browser : variable fonts set like Chromium does without a font-weight descriptor (wght 400, opsz = font size in px)
Output: best (dsize, dls) per clip, grouped by font kind (static / variable default 400 / variable default != 400)."""
import os, sys, json, glob, copy, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_render
from kt_render import FONT_DIR
from PIL import ImageFont
import kt_font as KF

_truetype = ImageFont.truetype


def browser_instance(path, size):
    """Variation values Chromium uses for an @font-face without descriptors: wght 400, opsz = px size (clamped)."""
    f = _truetype(path, size)
    try:
        axes = f.get_variation_axes()
    except Exception:
        return f, None
    v = []
    for a in axes:
        n = a['name'].lower()
        x = 400 if n == b'weight' else size if n == b'optical size' else a['default']
        v.append(min(max(x, a['minimum']), a['maximum']))
    f.set_variation_by_axes(v)
    return f, v


class _Shim:
    mode = 'default'

    @staticmethod
    def truetype(path, size):
        return browser_instance(path, size)[0] if _Shim.mode == 'browser' else _truetype(path, size)


kt_render.ImageFont = _Shim                     # _glyph_layers / fit_size resolve fonts through this


def kind(path):
    f = _truetype(path, 40)
    try:
        axes = f.get_variation_axes()
    except Exception:
        return 'static'
    d = {a['name'].lower(): a['default'] for a in axes}
    return 'var400' if d.get(b'weight', 400) == 400 and b'optical size' not in d else 'var_other'


def best_shift(prog, a, mode, rng=range(-4, 5)):
    _Shim.mode = mode
    errs = {}
    for d in rng:
        for dl in rng:
            p = dict(copy.deepcopy(prog), size=prog['size'] + d, letter_spacing=prog['letter_spacing'] + dl)
            m, sz = KF.text_mask(p)
            if sz != prog['size'] + d:                  # fit_size shrank it: not this candidate
                continue
            errs[(d, dl)] = float(((cv2.GaussianBlur(m, (0, 0), 0.5) - a) ** 2).mean()) * 100
    b = min(errs, key=errs.get)
    return b, errs[b], errs.get((0, 0))


SETTING, PRED = 'clean', {}


def work(g):
    from kt_css import render_css
    prog = json.load(open(g))
    prog.pop('renderer', None); prog.pop('codec', None)
    rest = dict(prog, T=1, anim=dict(stagger=0, dur=1, easing='linear', tracks={}))
    if SETTING == 'clean':                              # no effects, uncompressed
        prog = rest = dict(rest, stroke=None, shadow=None, glow=None)
    fr = render_css(rest)[0] if SETTING in ('clean', 'fx') else KF.K.load_video(g[:-5] + '.mp4')[-1]
    col = PRED[os.path.basename(g)[:-5]]['program']['color'] if SETTING == 'video_predcol' else prog['color']
    a = KF.rest_alpha(fr, col)
    ys, xs = np.nonzero(a > 0.5)
    _Shim.mode = 'default'
    m0, _ = KF.text_mask(prog)
    y0, x0 = np.nonzero(m0 > 0.5)
    out = dict(clip=os.path.basename(g)[:-5], font=prog['font'], kind=kind(os.path.join(FONT_DIR, prog['font'])), size=prog['size'],
               h_css=int(ys.max() - ys.min() + 1), w_css=int(xs.max() - xs.min() + 1), h_pil=int(y0.max() - y0.min() + 1),
               w_pil=int(x0.max() - x0.min() + 1), ink_css=float(a.sum()), ink_pil=float(m0.sum()))
    for mode in ('default', 'browser'):
        b, e, e0 = best_shift(prog, a, mode)
        out[mode] = dict(d=b[0], dl=b[1], err=e, err0=e0)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=os.path.join(HERE, '..', 'data', 'kt_wild_prog'))
    ap.add_argument('--out', default=os.path.join(HERE, '..', 'results', 'size_bias.json'))
    ap.add_argument('--procs', type=int, default=16)
    ap.add_argument('--setting', default='clean', help='clean | fx (effects kept) | video (H.264 last frame) | video_predcol (+ predicted colour)')
    ap.add_argument('--pred', default=os.path.join(HERE, '..', 'outputs', 'fontsoft_wild_prog.json'))
    a = ap.parse_args()
    SETTING = a.setting
    PRED = json.load(open(a.pred)) if a.setting == 'video_predcol' else {}
    gs = sorted(glob.glob(os.path.join(a.src, 'clip_*.json')))
    with Pool(a.procs) as p:
        rows = list(p.imap_unordered(work, gs))
    json.dump(rows, open(a.out, 'w'), indent=1)
    for k in ('static', 'var400', 'var_other', 'all'):
        R = [r for r in rows if k == 'all' or r['kind'] == k]
        if not R:
            continue
        s = f'{k:9s} n={len(R):3d}'
        for mode in ('default', 'browser'):
            d = np.array([r[mode]['d'] for r in R]); dl = np.array([r[mode]['dl'] for r in R])
            s += f" | {mode}: dsize med {np.median(d):+.1f} mean {d.mean():+.2f} exact {np.mean(d == 0):.2f} ; dls med {np.median(dl):+.1f} exact {np.mean(dl == 0):.2f}"
        s += f" | h css/pil {np.median([r['h_css'] / r['h_pil'] for r in R]):.3f} w {np.median([r['w_css'] / r['w_pil'] for r in R]):.3f} ink {np.median([r['ink_css'] / r['ink_pil'] for r in R]):.3f}"
        print(s)
