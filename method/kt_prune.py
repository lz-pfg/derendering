"""A fitted track (dx, dy, scale, rotation, fade) is kept only if switching it off
raises the re-render error by more than tau (relative). Removes tracks fitted to codec blur or to glyphs while they are
invisible. Post-pass on any program output: --renderer sprite (kt_sprite) or font (kt_fit / kt_app).
"""
import os
import sys
import json
import argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_app import motion_theta
from kt_sprite import SpriteRenderer

NEUTRAL = (0.0, 0.0, 1.0, 0.0, 1.0)                     # dx, dy, scale0, rot0, alpha0


@torch.no_grad()
def prune(R, V, cand, tau):
    T = V.shape[0]
    base = K._score(R, V, cand, T, V.device)
    c = list(cand['c'])
    dropped = []
    for j in sorted(range(5), key=lambda j: -abs(c[j] - NEUTRAL[j])):
        if abs(c[j] - NEUTRAL[j]) < 1e-6:
            continue
        c2 = list(c); c2[j] = NEUTRAL[j]
        if K._score(R, V, dict(cand, c=c2), T, V.device) < base * (1 + tau):
            c = c2; dropped.append(j)
    return dict(cand, c=c), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True)
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--renderer', choices=['sprite', 'font'], default='sprite')
    ap.add_argument('--tau', type=float, default=0.02)
    a = ap.parse_args()
    dev = torch.device('cuda')
    inp = json.load(open(a.inp))
    res = {}
    for k, v in inp.items():
        p = v['program']
        V = torch.tensor(K.load_video(os.path.join(a.clips, k + '.mp4')), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = K.Renderer(p, dev)
        if R.N == 0:
            res[k] = v; continue
        if a.renderer == 'sprite':
            R = SpriteRenderer(R, V[-1])
        _, cand = motion_theta(p, R.N, V.shape[0], dev)
        c2, dropped = prune(R, V, cand, a.tau)
        res[k] = dict(v, program=K.to_program(p, c2), pruned=dropped)
    json.dump(res, open(a.out, 'w'), indent=1)
    print(a.out, len(res), 'tracks dropped', sum(len(v.get('pruned', [])) for v in res.values()))


if __name__ == '__main__':
    main()
