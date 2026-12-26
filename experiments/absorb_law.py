"""Identifiability phase diagram for per-glyph timing. As experiments/absorb_timing.py (validation programs,
PIL + mp4v, true appearance with the font size off by delta px), but over true jitter amplitude J in {0,1,2,3,5} frames x
delta in {0,1,2,3} px, and with a third estimator on the SAME tracks:
 uniform - the method's uniform program;  delays - per-glyph starts (track fit + image refinement, as in experiments/absorb_timing.py);
 onset   - residual-invariant: first frame at which a glyph's track leaves its OWN rest value (the last frame), so a constant
           layout offset cancels (thresholds of method/kt_shapes.track_starts).
python experiments/absorb_law.py <out.json> <n_clips> [--shard i --nshard n]  |  python experiments/absorb_law.py summary <files...>"""
import os, sys, json, copy, glob, argparse
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import render
from absorb_timing import psnr, nonuniform
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)

DELTAS, JS = (0, 1, 2, 3), (0, 1, 2, 3, 5)
THR = (1.0, 1.0, 0.02, 2.0, 0.05)


def onset(th):
    """per glyph: first frame whose track differs from the glyph's own rest (last frame) and is visible; None if never"""
    d = ((th - th[-1:]).abs() > torch.tensor(THR, device=th.device)).any(-1)
    vis = (th[..., 4] > 0.2) & (th[..., 2] > 0.05)
    out = []
    for n in range(th.shape[1]):
        f = torch.nonzero(d[:, n] & vis[:, n]).flatten()
        out.append(int(f[0]) if len(f) else None)
    return out


def scores(st, true):
    ok = [x is not None for x in st]
    if sum(ok) < 2:
        return dict(pattern=None, detected=float(np.mean(ok)), starts=st)
    d = np.array([s - t for s, t, o in zip(st, true, ok) if o], float)
    return dict(pattern=float(np.abs(d - np.median(d)).mean()), detected=float(np.mean(ok)),
                nonuni=nonuniform([s for s in st if s is not None]), starts=st)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('n', type=int)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    dev = torch.device('cuda')
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'kt_val', 'clip_*.json')))
    files = [f for f in files if sum(c != ' ' for c in json.load(open(f))['text']) >= 4][:a.n]
    tmp = f'{KT_TMP}/absorb_law_{os.uname().nodename}_{os.getpid()}.mp4'
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, fpath in enumerate(files):
        key = os.path.basename(fpath)[:-5]
        if j % a.nshard != a.shard or key in res:
            continue
        g0 = json.load(open(fpath)); g0.pop('renderer', None); g0.pop('codec', None)
        n = sum(c != ' ' for c in g0['text'])
        rows = []
        for J in JS:
            rng = np.random.default_rng(1000 * j + J)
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
                row = dict(J=J, delta=dl, true=true, onset=scores(onset(th), true))
                for name, flag in (('uniform', False), ('delays', True)):
                    K.DELAY, K.DELAY_ALPHA, K.DELAY_IMG, K.DELAY_TRACK, K.DELAY_GLYPH = flag, True, True, True, True
                    best, _ = K.verify(R, V, K.fit_program(th))
                    K.DELAY = False
                    st = best.get('delays') or [i * best['stagger'] for i in range(n)]
                    p = K.to_program(g, best); p['size'] = g['size']                         # motion-only: true appearance
                    for k in ('text', 'font', 'color', 'bg', 'stroke', 'shadow', 'glow', 'letter_spacing'):
                        p[k] = g[k]
                    row[name] = dict(scores([int(x) for x in st], true), psnr_motion=psnr(fr, render(copy.deepcopy(p))))
                rows.append(row)
                print(key, 'J', J, 'delta', dl, {m: round(row[m]['pattern'], 2) if row[m]['pattern'] is not None else None
                                                 for m in ('uniform', 'delays', 'onset')}, flush=True)
        res[key] = rows
        json.dump(res, open(a.out, 'w'), indent=1)


def summary(res):
    R = [r for rows in res.values() for r in rows]
    print(f'{len(res)} clips; pattern error (frames), mean over clips; [better than uniform %]')
    for dl in DELTAS:
        line = [f'delta {dl}px']
        for J in JS:
            S = [r for r in R if r['J'] == J and r['delta'] == dl]
            if not S:
                continue
            m = lambda e: np.mean([r[e]['pattern'] for r in S if r[e]['pattern'] is not None])
            b = lambda e: np.mean([r[e]['pattern'] < r['uniform']['pattern'] for r in S if r[e]['pattern'] is not None])
            line.append(f"J{J}: U {m('uniform'):.2f} D {m('delays'):.2f}[{100 * b('delays'):.0f}] O {m('onset'):.2f}[{100 * b('onset'):.0f}]")
        print(' | '.join(line))


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'summary':
        summary({k: v for f in sys.argv[2:] for k, v in json.load(open(f)).items()})
    else:
        main()
