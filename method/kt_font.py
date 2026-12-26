"""Retrieval over a font library with the glyphs seen at rest.

 1. index (--build): every library font renders the 65 characters once; each glyph -> tight ink box, aspect-preserving
    32x32 alpha image, aspect h/w, ink height / font size. Missing glyphs (rendered as .notdef) are flagged.
 2. query: the last frame (glyphs at rest) is un-mixed against the flat background (alpha = colour distance / text
    colour distance); glyphs are column segments of the ink mask (fallback: cells between the input layout's centres).
 3. coarse: all fonts at once - mean glyph image MSE + aspect + relative-height (x-height vs cap-height) terms.
 4. re-rank: the top-K fonts render the whole string over a size x letter-spacing grid (size from ink heights, spacing
    from ink width); 1 - IoU of the >0.5 ink masks picks font, size and letter spacing (= measured layout).
CPU only. Output: input programs with font / size / letter_spacing replaced (motion and colours kept).
"""
import os, sys, json, glob, argparse, copy, re
from multiprocessing import Pool
import numpy as np, cv2
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_render
from kt_render import _glyph_layers, fit_size, FONT_DIR, load_font
import kt_fit as K

CHARS = ' .0123456789:ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz'
S = 32


def stem(path):
    """Font identity independent of folder / variable-axis suffix: 'ofl/x/Montserrat[wght].ttf' -> 'montserrat'."""
    return re.sub(r'\[.*\]', '', os.path.splitext(os.path.basename(path))[0]).lower()


def norm_glyph(a):
    ys, xs = np.nonzero(a > 0.5)
    if len(ys) == 0:
        return None
    c = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1].astype(np.float32)
    h, w = c.shape
    k = S / max(h, w)
    r = cv2.resize(c, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)
    out = np.zeros((S, S), np.float32)
    y0, x0 = (S - r.shape[0]) // 2, (S - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out, h / w, h


def _render_char(font, ch, size=64):
    im = Image.new('L', (size * 3, size * 3), 0)
    ImageDraw.Draw(im).text((size, size // 2), ch, font=font, fill=255)
    return np.asarray(im) / 255.


def _index_one(path):
    try:
        font = load_font(path, 64)
        notdef = _render_char(font, '\U000F0000')
        imgs, asp, hrel, ok = np.zeros((len(CHARS), S, S), np.uint8), np.zeros(len(CHARS)), np.zeros(len(CHARS)), np.zeros(len(CHARS), bool)
        for j, ch in enumerate(CHARS):
            if ch == ' ':
                continue
            a = _render_char(font, ch)
            g = norm_glyph(a)
            if g is None or (notdef.sum() > 0 and np.abs(a - notdef).sum() < 1e-3 * notdef.sum()):
                continue
            imgs[j], asp[j], hrel[j], ok[j] = (g[0] * 255).astype(np.uint8), g[1], g[2] / 64., True
        return path, imgs, asp, hrel, ok
    except Exception:
        return path, None, None, None, None


def build(paths, out, procs=48):
    rows = []
    with Pool(procs) as p:
        for r in p.imap_unordered(_index_one, paths, chunksize=8):
            if r[1] is not None and r[4][[CHARS.index(c) for c in 'AaZz09']].all():
                rows.append(r)
    rows.sort(key=lambda r: r[0])
    np.savez_compressed(out, paths=np.array([os.path.relpath(r[0], FONT_DIR) for r in rows]), imgs=np.stack([r[1] for r in rows]),
                        asp=np.stack([r[2] for r in rows]), hrel=np.stack([r[3] for r in rows]), ok=np.stack([r[4] for r in rows]))
    print('indexed', len(rows), 'of', len(paths))


def border_bg(f):
    """flat background colour of a frame [H,W,3] in 0-1 (median of the 4-px border)."""
    return np.median(np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)]), 0)


def colour_alpha(f, bg, color):
    """alpha = colour distance to the background / text-colour distance (a dark stroke near the background is not ink)."""
    c = np.array(color, np.float32) / 255.
    a = np.clip(np.linalg.norm(f - bg, axis=2) / max(np.linalg.norm(c - bg), 0.1), 0, 1)
    a[a < 0.04] = 0
    return a


def rest_alpha(frame, color):
    """frame [H,W,3] uint8 at rest, text colour [3] -> alpha map from the flat background."""
    f = frame.astype(np.float32) / 255.
    return colour_alpha(f, border_bg(f), color)


def segments(a, n, centres):
    """n glyph column ranges: ink column runs if they count n, else cells between the input layout's centres."""
    col = (a > 0.5).any(0)
    runs, x = [], 0
    while x < len(col):
        if col[x]:
            x0 = x
            while x < len(col) and col[x]:
                x += 1
            runs.append((x0, x))
        x += 1
    if len(runs) == n:
        return runs, 'ink'
    X = np.array(centres)
    mid = np.concatenate([[0], (X[1:] + X[:-1]) / 2, [a.shape[1]]])
    return [(int(mid[i]), int(mid[i + 1])) for i in range(n)], 'cells'


FAMILY = False                                      # --exclude_family: drop every file in the library folder of an excluded font


class Index:
    def __init__(self, path, exclude=()):
        d = np.load(path)
        keep = np.array([stem(p) not in exclude for p in d['paths']])
        if FAMILY and exclude:
            fam = {os.path.dirname(str(p)) for p, k in zip(d['paths'], keep) if not k}
            keep &= np.array([os.path.dirname(str(p)) not in fam for p in d['paths']])
        self.paths = d['paths'][keep]
        self.imgs, self.asp, self.hrel, self.ok = d['imgs'][keep].astype(np.float32) / 255., d['asp'][keep], d['hrel'][keep], d['ok'][keep]

    def coarse(self, q, chars, k=10):
        """q: list of (img, aspect, height) per glyph; chars: their characters -> top-k font indices."""
        idx = [CHARS.index(c) for c in chars]
        valid = self.ok[:, idx].all(1)
        qi = np.stack([g[0] for g in q]); qa = np.log([g[1] for g in q]); qh = np.log([g[2] for g in q])
        Li, La, Lh = self.imgs[:, idx], np.log(np.maximum(self.asp[:, idx], 1e-3)), np.log(np.maximum(self.hrel[:, idx], 1e-3))
        d_img = ((Li - qi[None]) ** 2).mean((2, 3)).mean(1)
        d_asp = ((La - qa[None]) ** 2).mean(1)
        d_h = (((Lh - np.median(Lh, 1, keepdims=True)) - (qh - np.median(qh))[None]) ** 2).mean(1)
        score = d_img + 0.05 * d_asp + 0.05 * d_h
        score[~valid] = np.inf
        order = np.argsort(score)[:k]
        return [(int(i), float(score[i])) for i in order], valid.sum()


INK = 'colour'                                          # 'alpha' = layer alpha (counts the stroke as ink; old behaviour)


def text_mask(prog):
    """Whole-string alpha of a program at rest, laid out like kt_render (fit_size, centred). INK 'colour': measured like
    the query (fill + stroke composited on the background, then colour distance), so a dark stroke is not ink."""
    p = fit_size(copy.deepcopy(prog))
    W, H = p['canvas']
    layers, tw, th = _glyph_layers(p)
    ox, oy = (W - tw) / 2, (H - th) / 2
    m = np.zeros((H, W), np.float32)
    bg = np.array(p['bg'], np.float32) / 255.
    img = np.tile(bg, (H, W, 1))
    for L in layers:
        g = np.asarray(L['im']).astype(np.float32) / 255.
        x0, y0 = int(round(ox + L['cx'] - g.shape[1] / 2)), int(round(oy + L['cy'] - g.shape[0] / 2))
        xs, ys = max(0, x0), max(0, y0)
        xe, ye = min(W, x0 + g.shape[1]), min(H, y0 + g.shape[0])
        if xe > xs and ye > ys:
            gg = g[ys - y0:ye - y0, xs - x0:xe - x0]
            m[ys:ye, xs:xe] = np.maximum(m[ys:ye, xs:xe], gg[..., 3])
            img[ys:ye, xs:xe] = gg[..., :3] * gg[..., 3:] + img[ys:ye, xs:xe] * (1 - gg[..., 3:])
    if INK == 'colour':
        m = colour_alpha(img, bg, p['color'])
    return m, p['size']


SOFT = 0.0                                              # > 0: re-rank by soft alpha MSE (candidate blurred by SOFT px)
WGHT = False                                            # also search the weight axis of variable fonts


def rerank(prog, a, cands, index, q, chars, dsz=range(-3, 4), dls=range(-3, 4)):
    qm = a > 0.5
    ys, xs = np.nonzero(qm)
    wq = xs.max() - xs.min() + 1 if len(xs) else 0
    per = {}
    for fi, _ in cands:
        fpath = str(index.paths[fi])
        idx = [CHARS.index(c) for c in chars]
        s0 = int(round(np.median([g[2] for g in q] / np.maximum(index.hrel[fi, idx], 1e-3))))
        base = dict(copy.deepcopy(prog), font=fpath, size=max(10, s0), letter_spacing=0)
        m0, _ = text_mask(base)
        x0 = np.nonzero((m0 > 0.5).any(0))[0]
        w0 = x0.max() - x0.min() + 1 if len(x0) else 0
        n = max(len(prog['text']) - 1, 1)
        ls0 = int(round((wq - w0) / n))
        for d in dsz:
            for dl in dls:
                p = dict(base, size=max(10, s0 + d), letter_spacing=ls0 + dl)
                m, sz = text_mask(p)
                if SOFT > 0:                                # anti-aliased / codec-softened edges: no threshold
                    err = float(((cv2.GaussianBlur(m, (0, 0), SOFT) - a) ** 2).mean()) * 100
                else:
                    pm = m > 0.5
                    err = 1 - (pm & qm).sum() / max((pm | qm).sum(), 1)
                if fpath not in per or err < per[fpath][0]:
                    per[fpath] = (err, fpath, sz, ls0 + dl)
    return sorted(per.values())


def identify(prog, frame, index, k=10):
    """index: one Index, or a list of (Index, variable-font instancing) searched together: font and instance are retrieved
    jointly (a variable font drawn at its default instance by one engine and at weight 400 by another)."""
    f = frame.astype(np.float32) / 255.
    bg = border_bg(f)
    a = colour_alpha(f, bg, prog['color'])
    chars = [c for c in prog['text'] if c != ' ']
    if not chars or any(c not in CHARS for c in chars):
        return None, dict(err='chars')
    segs, how = segments(a, len(chars), _centres(prog))
    q = []
    for x0, x1 in segs:
        g = norm_glyph(a[:, x0:x1])
        if g is None:
            return None, dict(err='empty glyph', how=how)
        q.append(g)
    rr, top = [], []
    for ix, var in (index if isinstance(index, list) else [(index, None)]):
        if var:
            kt_render.VARIATION = var
        cands, nvalid = ix.coarse(q, chars, k)
        rr += [r + (var,) for r in rerank(dict(prog, bg=[int(round(255 * x)) for x in bg]), a, cands, ix, q, chars)]
        top += [stem(str(ix.paths[i])) for i, _ in cands[:5]]
    rr.sort(key=lambda r: r[0])
    rr = [r for i, r in enumerate(rr) if r[1:4] not in [x[1:4] for x in rr[:i]]]     # a static font is found in both indexes
    if WGHT:                                            # continuous weight axis of the top variable fonts (browser instance)
        ix0 = index[0][0] if isinstance(index, list) else index
        pos = {str(p): i for i, p in enumerate(ix0.paths)}
        for f in list(dict.fromkeys(r[1] for r in rr))[:3]:
            try:
                ax = [x for x in load_font(os.path.join(FONT_DIR, f), 40).get_variation_axes() if x['name'].lower() == b'weight']
            except Exception:
                ax = []
            if not ax or f not in pos:
                continue
            for w in range(100, 901, 50):
                if not ax[0]['minimum'] <= w <= ax[0]['maximum']:
                    continue
                kt_render.VARIATION = f'wght:{w}'
                rr += [r + (f'wght:{w}',) for r in rerank(dict(prog, bg=[int(round(255 * x)) for x in bg]), a, [(pos[f], 0.0)], ix0, q, chars)]
        rr.sort(key=lambda r: r[0])
    b = rr[0]
    p = dict(copy.deepcopy(prog), font=b[1], size=int(b[2]), letter_spacing=int(b[3]), **({'variation': b[4]} if b[4] else {}))
    return p, dict(seg=how, nvalid=int(nvalid), top=top, iou=1 - b[0],
                   cands=[[f, int(sz), int(ls), float(e)] + ([v] if v else []) for e, f, sz, ls, v in rr[:3]])


def _centres(prog):
    p = fit_size(copy.deepcopy(prog))
    W, H = p['canvas']
    layers, tw, th = _glyph_layers(p)
    return [(W - tw) / 2 + L['cx'] for L in layers]


def _work(args):
    k, prog, clip, index_path, exclude = args
    global _IDX
    if _IDX is None:
        _IDX = [(Index(p, exclude), v) for p, v in index_path] if isinstance(index_path, list) else Index(index_path, exclude)
    fr = K.load_video(clip)[-1]
    try:
        p, info = identify(prog, fr, _IDX)
    except Exception as e:
        p, info = None, dict(err=str(e)[:200])
    return k, p, info


_IDX = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', nargs='*', help='font folders to index (recursive *.ttf)')
    ap.add_argument('--index', default=os.path.join(HERE, '..', 'data', 'gfonts', 'index.npz'))
    ap.add_argument('--clips')
    ap.add_argument('--inp')
    ap.add_argument('--out')
    ap.add_argument('--exclude', default='', help='folder whose font stems are removed from the library (held-out test)')
    ap.add_argument('--exclude_family', type=int, default=0, help='--exclude: also remove the other files of each excluded font family')
    ap.add_argument('--procs', type=int, default=24)
    ap.add_argument('--soft', type=float, default=0.0, help='re-rank by soft alpha MSE with this candidate blur (px)')
    ap.add_argument('--ink', default='colour', choices=['colour', 'alpha'], help="candidate ink like the query ('colour') or layer alpha (old)")
    ap.add_argument('--index2', default=None, help='second index of the same library at another variable-font instancing')
    ap.add_argument('--vars', default='default,browser', help='instancing of --index and --index2 (with --index2)')
    ap.add_argument('--wght', type=int, default=0, help='continuous weight-axis search for the top variable fonts')
    a = ap.parse_args()
    global SOFT, INK, WGHT, FAMILY
    SOFT, INK, WGHT, FAMILY = a.soft, a.ink, bool(a.wght), bool(a.exclude_family)
    if a.build:
        paths = sorted(set(p for d in a.build for p in glob.glob(os.path.join(d, '**', '*.[ot]tf'), recursive=True)))
        build(paths, a.index)
        return
    exclude = tuple(stem(p) for p in glob.glob(os.path.join(a.exclude, '*.ttf'))) if a.exclude else ()
    inp = json.load(open(a.inp))
    ix = list(zip([a.index, a.index2], a.vars.split(','))) if a.index2 else a.index
    jobs = [(k, v['program'], os.path.join(a.clips, k + '.mp4'), ix, exclude) for k, v in inp.items()]
    res = {}
    with Pool(a.procs) as pool:
        for k, p, info in pool.imap_unordered(_work, jobs):
            res[k] = dict(inp[k], program=p if p is not None else inp[k]['program'], font_id=info)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(a.out, len(res), 'errors', sum('err' in v['font_id'] for v in res.values()))


if __name__ == '__main__':
    main()
