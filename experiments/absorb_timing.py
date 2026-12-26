"""Is the induced non-identifiability general - does it hold for TIMING as it does for effects? Controlled, like
experiments/absorption.py: validation programs (true appearance known) rendered by PIL + mp4v with glyph starts either uniform
(i*stagger, J=0) or jittered (i*stagger + U{-J..J}, J=3); the fit gets the true appearance with its font size off by
delta = 0 / 1 / 2 px (a pure layout residual). Same tracks, two fits: uniform program, and per-glyph start times (fit_delays +
image refinement, the setting that failed on the real sets). Per condition: how often non-uniform starts are accepted
(fake on J=0), the per-glyph start pattern error (after the median offset) and motion-only PSNR (true appearance, fitted motion).
python experiments/absorb_timing.py <out.json> <n_clips> [--shard i --nshard n]"""
import os, sys, json, copy, glob, argparse
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import render
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)

DELTAS, JS = (0, 1, 2), (0, 3)


def psnr(a, b):
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2), 1e-6)))


def nonuniform(st):
    """mean distance of the starts from their best straight line (frames)"""
    i = np.arange(len(st)); A = np.stack([np.ones_like(i), i], 1).astype(float)
    x, *_ = np.linalg.lstsq(A, np.array(st, float), rcond=None)
    return float(np.abs(A @ x - st).mean())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('n', type=int)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    dev = torch.device('cuda')
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'kt_val', 'clip_*.json')))
    files = [f for f in files if sum(c != ' ' for c in json.load(open(f))['text']) >= 4][:a.n]
    tmp = f'{KT_TMP}/absorb_timing_{os.uname().nodename}_{os.getpid()}.mp4'
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, fpath in enumerate(files):
        key = os.path.basename(fpath)[:-5]
        if j % a.nshard != a.shard or key in res:
            continue
        g0 = json.load(open(fpath)); g0.pop('renderer', None); g0.pop('codec', None)
        n = sum(c != ' ' for c in g0['text']); rng = np.random.default_rng(j)
        rows = []
        for J in JS:
            g = copy.deepcopy(g0); an = g['anim']
            true = [i * an['stagger'] + (int(rng.integers(-J, J + 1)) if J else 0) for i in range(n)]
            if J:
                an['delays'] = true
            fr = render(copy.deepcopy(g))
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), g['fps'], (fr.shape[2], fr.shape[1]))
            for f in fr:
                vw.write(np.ascontiguousarray(f[..., ::-1]))
            vw.release()
            V = torch.tensor(K.load_video(tmp), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
            for dl in DELTAS:
                app = {k: g[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}; app['size'] = g['size'] + dl
                R = K.Renderer(app, dev)
                th, _ = K.track(R, V)
                row = dict(J=J, delta=dl, true=true)
                for name, flag in (('uniform', False), ('delays', True)):
                    K.DELAY, K.DELAY_ALPHA, K.DELAY_IMG, K.DELAY_TRACK, K.DELAY_GLYPH = flag, True, True, True, True
                    best, _ = K.verify(R, V, K.fit_program(th))
                    K.DELAY = False
                    st = best.get('delays') or [i * best['stagger'] for i in range(n)]
                    d = np.array(st, float) - np.array(true, float)
                    p = K.to_program(g, best); p['size'] = g['size']                         # motion-only: true appearance
                    for k in ('text', 'font', 'color', 'bg', 'stroke', 'shadow', 'glow', 'letter_spacing'):
                        p[k] = g[k]
                    row[name] = dict(pattern=float(np.abs(d - np.median(d)).mean()), start=float(np.abs(d).mean()),
                                     nonuni=nonuniform(st), psnr_motion=psnr(fr, render(copy.deepcopy(p))), starts=[int(x) for x in st])
                rows.append(row)
                print(key, 'J', J, 'delta', dl, {m: {q: round(row[m][q], 2) for q in ('pattern', 'nonuni', 'psnr_motion')} for m in ('uniform', 'delays')}, flush=True)
        res[key] = rows
        json.dump(res, open(a.out, 'w'), indent=1)
    if a.nshard == 1:
        summary(res)


def summary(res):
    R = [r for rows in res.values() for r in rows]
    for J in JS:
        for dl in DELTAS:
            S = [r for r in R if r['J'] == J and r['delta'] == dl]
            if not S:
                continue
            print(f"J {J} delta {dl} n {len(S)} | uniform pattern {np.mean([r['uniform']['pattern'] for r in S]):.2f} "
                  f"PSNR {np.median([r['uniform']['psnr_motion'] for r in S]):.1f} | delays pattern {np.mean([r['delays']['pattern'] for r in S]):.2f} "
                  f"PSNR {np.median([r['delays']['psnr_motion'] for r in S]):.1f} non-uniform accepted {np.mean([r['delays']['nonuni'] >= 0.5 for r in S]):.2f} "
                  f"| delays better {np.mean([r['delays']['pattern'] < r['uniform']['pattern'] for r in S]):.2f} worse {np.mean([r['delays']['pattern'] > r['uniform']['pattern'] for r in S]):.2f}")


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summary':
        summary({k: v for f in sys.argv[2:] for k, v in json.load(open(f)).items()})
    else:
        main()
