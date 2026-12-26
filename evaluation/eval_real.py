"""Score programs on the REAL set (data/kt_real: designer Lottie kinetic typography, no program of our space exists):
 - full re-render PSNR: the program rendered by Chromium (KT_RENDERER=pil: the proxy) vs the clean clip frames (clip_XXX.npz);
   static = the true last frame held for all frames
 - letter timing vs the true per-letter motion (animated units of the Lottie file, ordered left to right): mean |start error|
   (frames), the same after removing the median offset (start_err_rel: the per-letter pattern), stagger error (true stagger =
   median difference of consecutive starts), duration error (true = median motion length).
   Predicted glyph i starts at i*stagger (or delays[i]) and moves for dur frames; true units are mapped to glyphs by relative position.
python evaluation/eval_real.py <out.json> name=pred.json ..."""
import os, sys, json, copy
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from eval_premise import sanitize, psnr, render
D = os.environ.get('KT_REAL_DIR', os.path.join(HERE, '..', 'data', 'kt_real'))   # KT_REAL_DIR=data/kt_real_lf: LottieFiles part
BASE = dict(text='TEXT', font='DejaVuSans-Bold.ttf', size=40, color=[0, 0, 0], bg=[255, 255, 255], stroke=None, shadow=None, glow=None,
            letter_spacing=0, canvas=[384, 160], fps=24, T=48, anim=dict(stagger=0, dur=12, easing='linear', tracks={}))


def row(args):
    k, pr = args
    g = json.load(open(os.path.join(D, k + '.json'))); clean = np.load(os.path.join(D, k + '.npz'))['frames']
    p = sanitize((pr or {}).get('program') or {}, BASE)
    fr = render(copy.deepcopy(p))
    st = np.repeat(clean[-1:], len(clean), 0)
    U = [u for u in g['units'] if u['start'] is not None]
    a = p['anim']; n = max(1, sum(c != ' ' for c in p['text']))
    ts = np.array([u['start'] for u in U], float); te = np.array([u['end'] for u in U], float)
    gs = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    j = np.round(np.linspace(0, n - 1, len(U))).astype(int) if len(U) > 1 else np.zeros(len(U), int)
    ps = np.array(a['delays'])[j] if a.get('delays') else j * a['stagger']
    return dict(key=k, psnr=psnr(clean, fr), psnr_static=psnr(clean, st), start_err=float(np.mean(np.abs(ps - ts))) if len(U) else None,
                start_err_rel=float(np.mean(np.abs(ps - ts - np.median(ps - ts)))) if len(U) else None,
                stagger_err=abs(a['stagger'] - gs), dur_err=float(abs(a['dur'] - np.median(te - ts))) if len(U) else None,
                n_units=len(g['units']), n_glyphs=n, text=p['text'], hint=g['text_hint'])


if __name__ == '__main__':
    out = sys.argv[1]; res = {}
    keys = sorted(os.path.basename(f)[:-4] for f in os.listdir(D) if f.startswith('clip_') and f.endswith('.npz'))
    for arg in sys.argv[2:]:
        n, pth = arg.split('=')
        P = json.load(open(pth))
        with Pool(int(os.environ.get('KT_PROCS', 8))) as pool:
            R = list(pool.imap(row, [(k, P.get(k)) for k in keys]))
        m = lambda f: float(np.median([r[f] for r in R if r[f] is not None]))
        mean = lambda f: float(np.mean([r[f] for r in R if r[f] is not None]))
        res[n] = dict(summary=dict(n=len(R), psnr_median=m('psnr'), psnr_static_median=m('psnr_static'), start_err=mean('start_err'),
                                   start_err_rel=mean('start_err_rel'),
                                   stagger_err=mean('stagger_err'), dur_err=mean('dur_err'),
                                   better_than_static=float(np.mean([r['psnr'] > r['psnr_static'] for r in R]))), rows=R)
        s = res[n]['summary']
        print(f"{n:10s} n {s['n']} PSNR med {s['psnr_median']:.2f} (static {s['psnr_static_median']:.2f}, > static {s['better_than_static']:.2f}) "
              f"| start err {s['start_err']:.2f} (pattern {s['start_err_rel']:.2f}) stagger err {s['stagger_err']:.2f} dur err {s['dur_err']:.2f}", flush=True)
    json.dump(res, open(out, 'w'), indent=1)
