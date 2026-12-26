"""Expressiveness on REAL designer animations (data/kt_real, true per-letter paths from the Lottie files).
Fit one shared program to the true letter trajectories (features per letter per frame: dx, dy from the rest centroid, and
50*(ink/ink_rest - 1) for scale / opacity), closed form per (easing curve, letter order, stagger, duration):
  named : the 7 named easings, one linear coefficient per feature (current method)
  bezier: + every cubic-bezier easing on an 11x11 grid of (x1, x2): basis [1-u^3, -3(1-u)^2 u, -3(1-u) u^2], u = Bx^-1(t)
          -> linear in 3 coefficients per feature (y1 = b/a, y2 = c/a, overshoot allowed)
  order : letter i starts at rank_i * stagger, ranks from the order the letters start moving (vs left to right)
Reports RMS residual (px) and start-time error (frames) per space."""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import ease, EASINGS
TG = np.linspace(0, 1, 1001)
NAMED = [np.array([1 - ease(e, t) for t in TG])[:, None] for e in EASINGS]           # [1001, 1]


def bez(p1, p2, u):
    return 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u ** 2 * p2 + u ** 3


def bezier_basis(x1, x2):
    U = np.linspace(0, 1, 20001); X = bez(x1, x2, U)                                   # x(u) monotone for x1,x2 in [0,1]
    u = np.interp(TG, X, U)
    return np.stack([1 - u ** 3, -3 * (1 - u) ** 2 * u, -3 * (1 - u) * u ** 2], 1)    # [1001, 3]


XS = np.linspace(0, 1, 11)
BEZ = [bezier_basis(a, b) for a in XS for b in XS]


def features(g):
    U = [u for u in g['units'] if u['start'] is not None]
    T = g['T']; Y = []; Wt = []
    for u in U:
        ink = np.array(u['ink']); r = ink / max(ink[-1], 1e-6)
        cx = np.array([np.nan if v is None else v for v in u['cx']]); cy = np.array([np.nan if v is None else v for v in u['cy']])
        vis = r > 0.2
        dx = np.where(vis, cx - cx[-1], 0); dy = np.where(vis, cy - cy[-1], 0)
        Y.append(np.stack([np.nan_to_num(dx), np.nan_to_num(dy), 50 * (r - 1)], 1)); Wt.append(np.stack([vis, vis, np.ones(T, bool)], 1))
    return np.stack(Y), np.stack(Wt).astype(float), U                                  # [n, T, 3]


def fit(Y, Wt, curves, ranks, S=range(13), Dd=range(1, 49)):
    n, T, F = Y.shape; best = (np.inf, None)
    t = np.arange(T)[None, :]
    for s in S:
        for d in Dd:
            tau = np.clip((t - ranks[:, None] * s) / d, 0, 1)                            # [n, T]
            idx = np.round(tau * 1000).astype(int)
            err = 0; 
            for ci, B in enumerate(curves):
                Phi = B[idx]                                                           # [n, T, K]
                e = 0.0
                for f in range(F):
                    w = Wt[..., f].ravel(); P = Phi.reshape(-1, Phi.shape[-1]); y = Y[..., f].ravel()
                    G = (P * w[:, None]).T @ P + 1e-6 * np.eye(P.shape[1]); h = (P * w[:, None]).T @ y
                    c = np.linalg.solve(G, h); r = y - P @ c; e += float((w * r ** 2).sum())
                if e < best[0]:
                    best = (e, (ci, s, d))
    return best


def one(f):
        g = json.load(open(f)); Y, Wt, U = features(g)
        if len(U) < 2:
            return None
        nW = Wt.sum()
        lr = np.arange(len(U)); st = np.array([u['start'] for u in U]); rk = np.argsort(np.argsort(st, kind='stable'))
        out = dict(key=os.path.basename(f)[:-5], n=len(U), lr_order=bool((rk == lr).all()))
        for name, curves, ranks in (('named', NAMED, lr), ('named+order', NAMED, rk), ('bezier', NAMED + BEZ, lr), ('bezier+order', NAMED + BEZ, rk)):
            e, (ci, s, d) = fit(Y, Wt, curves, ranks)
            out[name] = dict(rms=float(np.sqrt(e / nW)), start_err=float(np.mean(np.abs(ranks * s - st))), curve=ci, s=s, d=d)
        return out


if __name__ == '__main__':
    from multiprocessing import Pool
    with Pool(34) as p:
        rows = [r for r in p.map(one, sorted(glob.glob(os.path.join(HERE, '..', 'data', 'kt_real', 'clip_*.json')))) if r]
    json.dump(rows, open(os.path.join(HERE, '..', 'results', 'real_oracle_fit.json'), 'w'), indent=1)
    for k in ('named', 'named+order', 'bezier', 'bezier+order'):
        print(f"{k:13s} RMS median {np.median([r[k]['rms'] for r in rows]):.2f} px  mean {np.mean([r[k]['rms'] for r in rows]):.2f} | start err {np.mean([r[k]['start_err'] for r in rows]):.2f} fr")
    print('letters start left-to-right on', sum(r['lr_order'] for r in rows), 'of', len(rows))
