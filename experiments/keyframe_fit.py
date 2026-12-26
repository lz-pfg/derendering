"""Shared-curve models on REAL designer letter paths (true per-letter tracks of the Lottie files in data/kt_real and data/kt_real_lf).
Fits, exactly over every discrete choice, models of increasing size to the per-letter features (dx, dy from the rest centroid,
50*(ink/ink_rest - 1) for scale / opacity), and reports RMS residual (px) vs number of parameters:
  P1    one shared program, 7 named easings: x = v (1 - e(tau))                                  (s, d, e) + 1 coef / feature
  P1B   one shared program, named + cubic-Bezier easings (11x11 grid of x1, x2)                (s, d, e) + 3 coefs / feature
  K2    NEW two-keyframe shared program: start value v0 -> key value v1 at fraction b of the duration -> rest, an easing per
        segment; linear in (v0, v1) for fixed (s, d, b, e1, e2), so the grid is searched exactly   (s, d, b, e1, e2) + 2 / feature
  PG    one program PER LETTER (no shared stagger): own start, duration, easing per letter       n * (3 + F)
  RAW   per-frame transforms (motion-vectorization style), error 0 on visible frames             n * T * F
BIC = N log(RSS/N) + k log N over visible samples picks the model per clip.
python experiments/keyframe_fit.py <out.json> [procs]"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import ease, EASINGS
from real_oracle_fit import features, NAMED, BEZ, TG

E = np.array([[ease(e, t) for t in TG] for e in EASINGS])                 # [7, 1001] progress curves e(t)
BETAS = np.round(np.arange(0.1, 0.95, 0.1), 2)


def lsq(cols, Y, W):
    """weighted least squares per feature; cols: list of [n, T] basis arrays; returns RSS summed over features."""
    P = np.stack([c.ravel() for c in cols], 1); rss = 0.0
    for f in range(Y.shape[-1]):
        w = W[..., f].ravel(); y = Y[..., f].ravel()
        G = (P * w[:, None]).T @ P + 1e-6 * np.eye(P.shape[1]); h = (P * w[:, None]).T @ y
        c = np.linalg.solve(G, h); r = y - P @ c; rss += float((w * r ** 2).sum())
    return rss


def fit_k2(Y, W, ranks, S=range(13), Dd=range(2, 49)):
    n, T, F = Y.shape; t = np.arange(T)[None, :]; best = (np.inf, None)
    for s in S:
        for d in Dd:
            tau = np.clip((t - ranks[:, None] * s) / d, 0, 1)
            for b in BETAS:
                pre = tau < b
                u = np.round(np.clip(tau / b, 0, 1) * 1000).astype(int); w_ = np.round(np.clip((tau - b) / (1 - b), 0, 1) * 1000).astype(int)
                for i1 in range(len(EASINGS)):
                    e1 = E[i1][u]
                    A = np.where(pre, 1 - e1, 0.0)
                    for i2 in range(len(EASINGS)):
                        Bc = np.where(pre, e1, 1 - E[i2][w_])
                        rss = lsq([A, Bc], Y, W)
                        if rss < best[0]:
                            best = (rss, (s, d, float(b), EASINGS[i1], EASINGS[i2]))
    return best


def fit_p1(Y, W, ranks, curves, S=range(13), Dd=range(1, 49)):
    n, T, F = Y.shape; t = np.arange(T)[None, :]; best = (np.inf, None)
    for s in S:
        for d in Dd:
            idx = np.round(np.clip((t - ranks[:, None] * s) / d, 0, 1) * 1000).astype(int)
            for ci, B in enumerate(curves):
                Phi = B[idx]
                rss = lsq([Phi[..., k] for k in range(Phi.shape[-1])], Y, W)
                if rss < best[0]:
                    best = (rss, (s, d, ci))
    return best


def fit_pg(Y, W):
    """per-letter programs: each letter its own start, duration and named easing (no shared stagger)."""
    rss = 0.0
    for i in range(Y.shape[0]):
        rss += min(fit_p1(Y[i:i + 1], W[i:i + 1], np.array([st]), NAMED, S=[1])[0] for st in range(Y.shape[1] - 1))
    return rss


def one(f):
    g = json.load(open(f)); Y, W, U = features(g)
    if len(U) < 2:
        return None
    n, T, F = Y.shape; N = float(W.sum()); lr = np.arange(n)
    out = dict(key=os.path.relpath(f, os.path.join(HERE, '..', 'data')), n=n, T=T, N=N)
    r = {}
    r['P1'] = (fit_p1(Y, W, lr, NAMED)[0], 3 + F)
    r['P1B'] = (fit_p1(Y, W, lr, NAMED + BEZ)[0], 3 + 3 * F)
    rk2 = fit_k2(Y, W, lr); r['K2'] = (rk2[0], 5 + 2 * F); out['K2_choice'] = rk2[1]
    r['PG'] = (fit_pg(Y, W), n * (3 + F))
    r['RAW'] = (0.0, n * T * F)
    for k, (rss, kpar) in r.items():
        out[k] = dict(rms=float(np.sqrt(rss / N)), k=kpar, bic=float(N * np.log(max(rss, 1e-6) / N) + kpar * np.log(N)) if k != 'RAW' else None)
    return out


if __name__ == '__main__':
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(HERE, '..', 'data', 'kt_real', 'clip_*.json'))) + \
        sorted(glob.glob(os.path.join(HERE, '..', 'data', 'kt_real_lf', 'clip_*.json')))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 16) as p:
        rows = [x for x in p.map(one, files) if x]
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
    for src in ('kt_real/', 'kt_real_lf/'):
        R = [x for x in rows if x['key'].startswith(src)]
        print(src, len(R), ' | '.join(f"{m} RMS med {np.median([x[m]['rms'] for x in R]):.2f} px, k med {np.median([x[m]['k'] for x in R]):.0f}"
                                     for m in ('P1', 'P1B', 'K2', 'PG', 'RAW')))
        print('   K2 < P1B on', np.mean([x['K2']['rms'] < x['P1B']['rms'] for x in R]).round(3), '| BIC picks K2 over P1B on',
              np.mean([x['K2']['bic'] < x['P1B']['bic'] for x in R]).round(3), '| K2 < PG on', np.mean([x['K2']['rms'] < x['PG']['rms'] for x in R]).round(3))
