"""Controlled absorption tests beyond a font-size residual (extends experiments/absorption.py; same 60 wild development clips,
true program drawn by Chromium and H.264-encoded at CRF 20 / 40).
Residual of the base program (pert, level):
  size  d  : font size + d px (as absorption.py)            ls    d : letter spacing + d px
  trans d  : the whole text displaced by d px horizontally (the video is shifted against the true program; edge replicated)
  col   d  : fill colour + d levels on every channel (0-255)
Modes:
  fixed    : the base is held fixed; ratio = err(base + best engine-tuned fake) / err(base) for absent effects,
             err(base) / err(base without it) for present ones (accepted if < 0.95), as absorption.py
  joint    : the layout is searched with every structure: size x spacing +-2 px around the perturbed base (size, ls) or the
             displacement -2..2 px (trans), chosen per structure on the rest frame in the engine; ratio of the two minima
  rule     : the method's structure rule (kt_app.fit_structure with the paper's flags: engine-tuned effects, rest frames,
             codec in the loop with the bitrate CRF, visibility, prior lambda 0.10 centred on the proposer's structure) on the
             perturbed base, colours fitted as in the method
  rulelay  : as rule, after the method's in-engine layout re-choice (kt_app.refine_layout, size and spacing +-2 px)
python experiments/absorption_ext.py <clips_dir> <proposer.json> <n_clips> <out.json> <spec> [procs] [shard nshard]
  spec: comma list of pert:level:mode, e.g. trans:1:fixed,ls:2:joint,size:1:rule
python experiments/absorption_ext.py summary <out.json>[,<more.json>] -> balanced accuracy / effect accuracy per condition"""
import os, sys, json, copy, glob, time
import numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))
CRFS, TH, FX = (20, 40), 0.95, ('stroke', 'shadow', 'glow')


def shift_video(V, d):
    """content moved d px to the right (d < 0: left), exposed columns replicate the edge (flat background)."""
    if d == 0:
        return V
    out = torch.roll(V, d, dims=-1)
    if d > 0:
        out[..., :d] = V[..., :1]
    else:
        out[..., d:] = V[..., -1:]
    return out


def perturb(g, pert, lv):
    if pert == 'size':
        return dict(copy.deepcopy(g), size=g['size'] + lv)
    if pert == 'ls':
        return dict(copy.deepcopy(g), letter_spacing=g['letter_spacing'] + lv)
    if pert == 'col':
        return dict(copy.deepcopy(g), color=[int(min(255, max(0, c + lv))) for c in g['color']])
    return copy.deepcopy(g)                                   # trans: the video is shifted instead


def work(args):
    path, prior, specs = args
    torch.set_num_threads(1)
    import kt_app as A, kt_fit as K
    A.ENGINE, A.SEL_REST, A.REFINE, A.VISIBLE, A.GLOW_RMIN, A.STRUCT, A.PEN = 'css', True, True, True, 2.5, 'local', 0.10
    g = json.load(open(path)); g.pop('codec', None); g.pop('renderer', None)
    clip = os.path.basename(path)[:-5]
    dev = torch.device('cpu'); rows = []
    clean = A.engine_render(g, dev)
    rest = A.rest_frames(g, clean.shape[0])
    truth = dict(stroke=g['stroke'] is not None, shadow=g['shadow'] is not None, glow=g['glow'] is not None)
    for c in CRFS:
        tmp = os.path.join(A.TMP, f'absext_{os.uname().nodename}_{os.getpid()}.mp4'); os.makedirs(A.TMP, exist_ok=True)
        fr = (clean.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        vsize = A.h264_write(fr, g['fps'], c, tmp)
        V0 = torch.tensor(K.load_video(tmp), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
        codec = ('avc1', g['fps'], c)
        for pert, lv, mode in specs:
            t0 = time.time()
            V = shift_video(V0, lv) if pert == 'trans' else V0
            target = V[rest].mean(0)
            b = perturb(g, pert, lv)
            key = dict(clip=clip, crf=c, pert=pert, level=lv, mode=mode)
            if mode in ('fixed', 'joint'):
                if mode == 'fixed' or pert == 'col':
                    lays = [(lambda p: p, 0)]
                elif pert == 'trans':
                    lays = [(lambda p: p, s) for s in range(-2, 3)]
                else:
                    lays = [(lambda p, a=a, d=d: dict(p, size=int(p['size'] + a), letter_spacing=int(p['letter_spacing'] + d)), 0)
                            for a in range(-2, 3) for d in range(-2, 3)]

                def best(p):                                  # layout chosen on the rest frame, then the clip error
                    if len(lays) == 1:
                        f, s = lays[0]
                        return A.codec_err(A.engine_render(f(p), dev), shift_video(V, -s), codec, rest)
                    rp = A.engine_rest(p, dev)
                    rerr = lambda L: float((((A.engine_rest(L[0](p), dev) if L[0](p) is not p else rp)
                                             - shift_video(V, -L[1])[rest].mean(0)) ** 2).mean())
                    f, s = min(lays, key=rerr)
                    return A.codec_err(A.engine_render(f(p), dev), shift_video(V, -s), codec, rest)
                rest_err = lambda p: float(((A.engine_rest(p, dev) - target) ** 2).mean())
                eb = best(b)
                for e in FX:
                    if g[e] is not None:
                        rows.append(dict(key, fx=e, present=True, ratio=eb / max(best(dict(b, **{e: None})), 1e-12)))
                        continue
                    if e == 'stroke':
                        cols = [g['bg'], [0, 0, 0], [int(x * .5) for x in g['color']], [int(x * .6) for x in g['bg']]]
                        q = min((dict(b, stroke=dict(w=w, color=cc)) for w in (1, 2) for cc in cols), key=rest_err)
                    else:
                        q = min((A.refine_fx(dict(b, **{e: copy.deepcopy(s)}), target, dev) for s in GENERIC[e]), key=lambda t: t[1])[0]
                    rows.append(dict(key, fx=e, present=False, ratio=best(q) / max(eb, 1e-12), base_err=eb))
            else:                                             # rule / rulelay: the method's own decision
                if mode == 'rulelay' and pert in ('size', 'ls'):
                    b = A.refine_layout(b, target, dev)[0]
                A.VSIZE = vsize
                T = V.shape[0]
                fs = torch.arange(0, T, 2)
                r, _ = A.fit_structure(b, V, V[fs], fs, dev, prior=prior, codec=('avc1', g['fps']))
                pick = dict(stroke=r['w'] > 0, shadow=bool(r['sh']), glow=bool(r['gl']))
                for e in FX:
                    rows.append(dict(key, fx=e, present=truth[e], picked=pick[e], size=b['size'], ls=b['letter_spacing'],
                                     size0=g['size'], ls0=g['letter_spacing']))
            print(clip, c, pert, lv, mode, f'{time.time() - t0:.0f}s', flush=True)
    return rows


def summary(paths):
    R = [r for p in paths.split(',') for r in json.load(open(p))]
    bal = lambda y, acc: 0.5 * (np.mean(acc[y]) + np.mean(~acc[~y]))
    out = {}
    for k in sorted({(r['pert'], r['level'], r['mode']) for r in R}):
        S = [r for r in R if (r['pert'], r['level'], r['mode']) == k]
        y = np.array([r['present'] for r in S])
        if 'ratio' in S[0]:
            x = np.array([r['ratio'] for r in S])
            ts = np.r_[np.unique(x), x.max() + 1]
            b = [bal(y, x < t) for t in ts]
            acc = x < TH
            d = dict(n_pos=int(y.sum()), n_neg=int((~y).sum()), bal_095=float(bal(y, acc)), fake_accept_095=float(np.mean(acc[~y])),
                     true_kept_095=float(np.mean(acc[y])), oracle_bal=float(max(b)))
        else:
            acc = np.array([r['picked'] == r['present'] for r in S])
            d = dict(n=len(S), fx_acc=float(acc.mean()), bal=float(bal(y, np.array([r['picked'] for r in S]))),
                     fake_accept=float(np.mean([r['picked'] for r in S if not r['present']])),
                     true_kept=float(np.mean([r['picked'] for r in S if r['present']])),
                     layout_back=float(np.mean([r['size'] == r['size0'] and r['ls'] == r['ls0'] for r in S])))
        out[':'.join(map(str, k))] = d
        print(':'.join(map(str, k)), json.dumps({a: round(v, 3) if isinstance(v, float) else v for a, v in d.items()}))
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        o = summary(sys.argv[2])
        if len(sys.argv) > 3:
            json.dump(o, open(sys.argv[3], 'w'), indent=1)
        sys.exit()
    src, prop, n, out, spec = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
    procs = int(sys.argv[6]) if len(sys.argv) > 6 else 16
    sh, nsh = (int(sys.argv[7]), int(sys.argv[8])) if len(sys.argv) > 8 else (0, 1)
    specs = [(p, int(l), m) for p, l, m in (s.split(':') for s in spec.split(','))]
    P = json.load(open(prop))
    files = sorted(glob.glob(os.path.join(src, 'clip_*.json')))[:n][sh::nsh]
    pri = lambda k: (lambda q: ((q['stroke'] or {}).get('w', 0) if q.get('stroke') else 0, int(bool(q.get('shadow'))), int(bool(q.get('glow')))))(P[k]['program'])
    with Pool(procs) as p:
        R = [r for rr in p.imap(work, [(f, pri(os.path.basename(f)[:-5]), specs) for f in files]) for r in rr]
    json.dump(R, open(out, 'w'), indent=1)
    summary(out)
