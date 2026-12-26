"""On real letter paths: ONE shared motion curve (easing e, duration d, start values v) with a free start
time per letter (generalised stagger), fit by alternating exact steps: given starts, v in closed form; given v, each letter's
start by exhaustive 1-D search; 4 rounds from the uniform-stagger optimum, for every (e, d). Compared with P1B / PG of
results/keyframe_fit.json.  python experiments/delay_fit.py <out.json> [procs]"""
import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from keyframe_fit import features, NAMED
from real_oracle_fit import bezier_basis
BEZ5 = [bezier_basis(x1, x2) for x1 in (0.0, 0.25, 0.5, 0.75, 1.0) for x2 in (0.0, 0.25, 0.5, 0.75, 1.0)]   # 5x5 grid (lighter than 11x11)

def solve_v(Y, W, B, st, d):
    t = np.arange(Y.shape[1])[None, :]
    idx = np.round(np.clip((t - st[:, None]) / d, 0, 1) * 1000).astype(int); Phi = B[idx]
    P = Phi.reshape(-1, Phi.shape[-1]); C = []; rss = 0.0
    for f in range(Y.shape[-1]):
        w = W[..., f].ravel(); y = Y[..., f].ravel()
        G = (P * w[:, None]).T @ P + 1e-6 * np.eye(P.shape[1]); c = np.linalg.solve(G, (P * w[:, None]).T @ y)
        C.append(c); rss += float((w * (y - P @ c) ** 2).sum())
    return np.stack(C), rss                                        # [F, K]

def letter_cost(Y, W, B, C, d, i, s):
    t = np.arange(Y.shape[1]); idx = np.round(np.clip((t - s) / d, 0, 1) * 1000).astype(int)
    pred = B[idx] @ C.T                                           # [T, F]
    return float((W[i] * (Y[i] - pred) ** 2).sum())

def fit_delay(Y, W, curves, rounds=4, durs=range(1, 49)):
    n, T, F = Y.shape; best = (np.inf, None)
    for ci, B in enumerate(curves):
        for d in durs:
            s0 = min(range(13), key=lambda s: solve_v(Y, W, B, np.arange(n) * s, d)[1])
            st = np.arange(n) * float(s0)
            for _ in range(rounds):
                C, rss = solve_v(Y, W, B, st, d)
                st = np.array([min(range(-d, T), key=lambda s: letter_cost(Y, W, B, C, d, i, s)) for i in range(n)], float)
            C, rss = solve_v(Y, W, B, st, d)
            if rss < best[0]:
                best = (rss, (ci, d, st.tolist()))
    return best

def one(f):
    g = json.load(open(f)); Y, W, U = features(g)
    if len(U) < 2:
        return None
    n, T, F = Y.shape; N = float(W.sum())
    out = dict(key=os.path.relpath(f, os.path.join(HERE, '..', 'data')), n=n, N=N)
    for name, curves, kc, durs in (('PD', NAMED, 1, range(1, 49)), ('PDB', NAMED + BEZ5, 3, range(2, 49, 2))):
        rss, (ci, d, st) = fit_delay(Y, W, curves, durs=durs)
        k = 2 + kc * F + n
        out[name] = dict(rms=float(np.sqrt(rss / N)), k=k, bic=float(N * np.log(max(rss, 1e-6) / N) + k * np.log(N)), d=d,
                         starts=st, true_starts=[u['start'] for u in U])
    return out

if __name__ == '__main__':
    from multiprocessing import Pool
    files = sorted(glob.glob(os.path.join(HERE, '..', 'data', 'kt_real', 'clip_*.json'))) + sorted(glob.glob(os.path.join(HERE, '..', 'data', 'kt_real_lf', 'clip_*.json')))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 16) as p:
        rows = [x for x in p.map(one, files) if x]
    json.dump(rows, open(sys.argv[1], 'w'), indent=1)
    K = {r['key']: r for r in json.load(open(os.path.join(HERE, '..', 'results', 'keyframe_fit.json')))}
    for src in ('kt_real/', 'kt_real_lf/'):
        R = [x for x in rows if x['key'].startswith(src)]
        med = lambda f: np.median([f(x) for x in R])
        print(src, len(R), f"P1B {med(lambda x: K[x['key']]['P1B']['rms']):.2f} | PD {med(lambda x: x['PD']['rms']):.2f} | PDB {med(lambda x: x['PDB']['rms']):.2f} | PG {med(lambda x: K[x['key']]['PG']['rms']):.2f} px;",
              f"k: PD {med(lambda x: x['PD']['k']):.0f}, PG {med(lambda x: K[x['key']]['PG']['k']):.0f};",
              'BIC PD<PG', np.mean([x['PD']['bic'] < K[x['key']]['PG']['bic'] for x in R]).round(3), 'PDB<P1B rms', np.mean([x['PDB']['rms'] < K[x['key']]['P1B']['rms'] for x in R]).round(3))
