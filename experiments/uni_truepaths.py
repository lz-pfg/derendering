"""Ceiling for the exact-base timing test (experiments/oracle_timing.py): on the TRUE letter paths, uniform-stagger shared program (named easings) vs free per-letter starts
(results/delay_fit.json PD), pattern error vs the true starts"""
import os
import sys
import json
import numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from delay_fit import solve_v, features, NAMED

def one(r):
    g = json.load(open(os.path.join('data', r['key']))); Y, W, U = features(g); n = Y.shape[0]
    best = (np.inf, 0)
    for B in NAMED:
        for d in range(1, 49):
            for s in range(13):
                rss = solve_v(Y, W, B, np.arange(n) * float(s), d)[1]
                if rss < best[0]:
                    best = (rss, s)
    return r['key'], [i * best[1] for i in range(n)]

if __name__ == '__main__':
    from multiprocessing import Pool
    D = json.load(open('results/delay_fit.json'))
    with Pool(24) as p:
        U = dict(p.map(one, D))
    json.dump(U, open('results/uni_truepaths.json', 'w'))
    pat = lambda a, b: float(np.abs(np.array(a, float) - b - np.median(np.array(a, float) - b)).mean())
    for s in ('kt_real/', 'kt_real_lf/'):
        R = [r for r in D if r['key'].startswith(s)]
        u = np.array([pat(U[r['key']], np.array(r['PD']['true_starts'], float)) for r in R])
        dd = np.array([pat(r['PD']['starts'], np.array(r['PD']['true_starts'], float)) for r in R])
        rng = np.random.default_rng(0); b = np.percentile([rng.choice(dd - u, len(u)).mean() for _ in range(5000)], [2.5, 97.5])
        print(s, len(R), f'uniform {u.mean():.2f} (median {np.median(u):.2f}) free starts {dd.mean():.2f} (median {np.median(dd):.2f}) '
              f'diff {np.mean(dd - u):+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] lower {np.mean(dd < u):.2f} higher {np.mean(dd > u):.2f}')
