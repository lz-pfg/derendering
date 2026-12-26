"""End-to-end gradient optimisation of the animation program through the differentiable renderer (DiffVG-style
inverse rendering), with the same appearance as the motion stage (the proposer's) so that only the search differs.
Relaxations: stagger and duration continuous (sigmoid ramps instead of hard clamps), easing = softmax mixture of the 7 named
curves (argmax at the end), start values (dx, dy, scale, rot, alpha) continuous. Coarse-to-fine image loss (blur 8 -> 0 px),
Adam, several starts: the proposer's own program + 3 generic ones; the lowest final image error wins.
python method/kt_grad.py --clips data/kt_test --appearance outputs/ft3b_program.json --out outputs/grad_ft_s0.json --shard 0 --nshard 8 --n 100"""
import os
import sys
import json
import glob
import time
import argparse
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import fonts, EASINGS


def theta(R, T, wl, S, D, c, dev):
    """soft program -> per-frame glyph transforms [T,N,5]; wl: easing logits [7]; S, D, c: tensors."""
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]; i = torch.arange(R.N, device=dev, dtype=torch.float32)[None]
    t = ((f - i * S) / D.clamp(min=1.0)).clamp(0, 1)
    w = torch.softmax(wl, 0)
    p = sum(w[k] * K.ease_t(e, t) for k, e in enumerate(EASINGS))
    dx0, dy0, s0, r0, a0 = c
    return torch.stack([dx0 * (1 - p), dy0 * (1 - p), s0 + (1 - s0) * p, r0 * (1 - p), a0 + (1 - a0) * t], -1)


def optimise(R, V, init, dev, steps=((8, 60, .05), (4, 60, .03), (2, 60, .02), (0, 60, .01))):
    T = V.shape[0]
    wl = torch.zeros(len(EASINGS), device=dev); wl[EASINGS.index(init['easing'])] = 2.0
    P = dict(wl=wl.clone().requires_grad_(True), S=torch.tensor(float(init['stagger']), device=dev, requires_grad=True),
             D=torch.tensor(float(init['dur']), device=dev, requires_grad=True),
             c=torch.tensor([init['c'][0] / 10, init['c'][1] / 10, init['c'][2], init['c'][3] / 10, init['c'][4]], device=dev, requires_grad=True))
    opt = torch.optim.Adam(P.values(), lr=0.05)
    sc = torch.tensor([10., 10., 1., 10., 1.], device=dev)
    for sig, n, lr in steps:
        for g in opt.param_groups: g['lr'] = lr
        tgt = K.blur(V, sig) if sig > 0 else V
        for _ in range(n):
            c = P['c'] * sc
            c = torch.stack([c[0], c[1], c[2].clamp(min=0.01), c[3], c[4].clamp(0, 1)])
            x = R.render(theta(R, T, P['wl'], P['S'].clamp(0, 12), P['D'].clamp(1, 48), c, dev))
            loss = (((K.blur(x, sig) if sig > 0 else x) - tgt) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        c = (P['c'] * sc).tolist()
        best = dict(easing=EASINGS[int(P['wl'].argmax())], stagger=int(round(float(P['S'].clamp(0, 12)))), dur=int(round(float(P['D'].clamp(1, 48)))),
                    c=[c[0], c[1], max(c[2], 0.0), c[3], min(max(c[4], 0.0), 1.0)])
        best['img'] = K._score(R, V, best, T, dev)
    return best


def main():
    ap = argparse.ArgumentParser()
    for k in ('clips', 'appearance', 'out'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1); ap.add_argument('--n', type=int, default=None)
    a = ap.parse_args()
    dev = torch.device('cuda')
    fl = [os.path.basename(x) for x in fonts()]
    pred = None if a.appearance == 'gt' else json.load(open(a.appearance))     # 'gt': true appearance (isolates the search)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))[:a.n]):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res:
            continue
        t0 = time.time()
        if pred is None:
            gt = json.load(open(c[:-4] + '.json'))
            app = {k: gt[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}; pr = {}
        else:
            pr = (pred.get(key) or {}).get('program') or {}
            app = K.appearance(pr, fl)
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = K.Renderer(app, dev)
        if R.N == 0:
            res[key] = dict(raw='', program=K.to_program(app, dict(easing='linear', stagger=0, dur=12, c=[0, 0, 1, 0, 1])), grad=dict(err='no glyphs'))
        else:
            starts = [K.pred_candidate(pr)] + [dict(easing=e, stagger=s, dur=d, c=c0) for e, s, d, c0 in
                                               (('out_cubic', 2, 12, [0, 30, 1, 0, 0]), ('linear', 1, 18, [-40, 0, 1, 0, 0]), ('out_back', 3, 10, [0, 0, 0.3, 0, 0]))]
            outs = [optimise(R, V, s, dev) for s in starts if s is not None]
            best = min(outs, key=lambda b: b['img'])
            res[key] = dict(raw='', program=K.to_program(app, best), grad=dict(img=best['img'], starts=[o['img'] for o in outs], sec=time.time() - t0))
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, f"{time.time() - t0:.0f}s", res[key].get('grad'), flush=True)


if __name__ == '__main__':
    main()
