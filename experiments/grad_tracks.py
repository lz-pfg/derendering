"""Is it the EXACT search or the track decomposition? (critical check of tab_grad, which changes objective and solver at once.)
With the true appearance, glyphs are tracked once; then on the SAME track objective (kt_fit.fit_program's weighted residual):
 exact - the closed-form table over every (easing, stagger, duration), top 10 verified on the image (the method)
 grad  - the relaxed program (soft easing mixture, continuous stagger / duration / start values) optimised by Adam on that
         track objective from the four starts of method/kt_grad.py; the result is verified on the image the same way
Reports full re-render PSNR (PIL, true appearance), exact easing / stagger, duration error, and how close the gradient result
comes to the exact optimum of the track objective (cost ratio, same discrete cell found).
python experiments/grad_tracks.py <clips_dir> <n> <out.json> [--shard i --nshard n]"""
import os, sys, json, copy, glob, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import render, EASINGS

STARTS = (('linear', 0, 12, [0, 0, 1, 0, 1]), ('out_cubic', 2, 12, [0, 30, 1, 0, 0]), ('linear', 1, 18, [-40, 0, 1, 0, 0]),
          ('out_back', 3, 10, [0, 0, 0.3, 0, 0]))                    # kt_grad.py: pred_candidate({}) + 3 generic


def terms(th):
    dev = th.device
    obs = torch.stack([th[..., 0], th[..., 1], th[..., 2] - 1, th[..., 3]], -1)
    wg = ((th[..., 4] > 0.2) & (th[..., 2] > 0.05)).float(); wa = (th[..., 2] > 0.05).float()
    return obs, th[..., 4] - 1, wg, wa, torch.tensor([2.0, 2.0, 0.05, 3.0], device=dev)


def cost(obs, ya, wg, wa, sig, t, p, c):
    q, qa = 1 - p, 1 - t
    r = sum((wg * (obs[..., k] - c[k] * q) ** 2).sum() / sig[k] ** 2 for k in range(4))
    return r + (wa * (ya - (c[4] - 1) * qa) ** 2).sum() / 0.05 ** 2


def grad_fit(th, init, steps=((300, .05), (300, .01))):
    dev = th.device; T, N = th.shape[:2]
    obs, ya, wg, wa, sig = terms(th)
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]; i = torch.arange(N, device=dev, dtype=torch.float32)[None]
    e0, s0, d0, c0 = init
    wl = torch.zeros(len(EASINGS), device=dev); wl[EASINGS.index(e0)] = 2.0
    sc = torch.tensor([10., 10., 1., 10., 1.], device=dev)
    P = dict(wl=wl.requires_grad_(True), S=torch.tensor(float(s0), device=dev, requires_grad=True),
             D=torch.tensor(float(d0), device=dev, requires_grad=True), c=(torch.tensor(c0, dtype=torch.float32, device=dev) / sc).requires_grad_(True))
    opt = torch.optim.Adam(P.values(), lr=0.05)
    for n, lr in steps:
        for g in opt.param_groups: g['lr'] = lr
        for _ in range(n):
            t = ((f - i * P['S'].clamp(0, 12)) / P['D'].clamp(1, 48)).clamp(0, 1)
            w = torch.softmax(P['wl'], 0)
            p = sum(w[k] * K.ease_t(e, t) for k, e in enumerate(EASINGS))
            c = P['c'] * sc
            c = torch.stack([c[0], c[1], c[2].clamp(min=0.01) - 1, c[3], c[4].clamp(0, 1)])
            loss = cost(obs, ya, wg, wa, sig, t, p, c)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        c = (P['c'] * sc).tolist()
        return dict(easing=EASINGS[int(P['wl'].argmax())], stagger=int(round(float(P['S'].clamp(0, 12)))), dur=int(round(float(P['D'].clamp(1, 48)))),
                    c=[c[0], c[1], max(c[2], 0.0), c[3], min(max(c[4], 0.0), 1.0)], relaxed_cost=float(loss))


def cell_cost(th, e, s, d):
    """best track cost of one discrete cell (closed-form start values), as in the exact table"""
    dev = th.device; T, N = th.shape[:2]
    obs, ya, wg, wa, sig = terms(th)
    f = torch.arange(T, device=dev, dtype=torch.float32)[:, None]; i = torch.arange(N, device=dev, dtype=torch.float32)[None]
    t = ((f - i * s) / max(d, 1)).clamp(0, 1); q = 1 - K.ease_t(e, t)
    c = [float((wg * q * obs[..., k]).sum() / (wg * q ** 2).sum().clamp(min=1e-6)) for k in range(4)]
    ca = float((wa * (1 - t) * ya).sum() / (wa * (1 - t) ** 2).sum().clamp(min=1e-6))
    return float(cost(obs, ya, wg, wa, sig, t, 1 - q, c + [ca + 1]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('clips'); ap.add_argument('n', type=int); ap.add_argument('out')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    dev = torch.device('cuda')
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))[:a.n]):
        key = os.path.basename(c)[:-4]
        if j % a.nshard != a.shard or key in res:
            continue
        gt = json.load(open(c[:-4] + '.json')); gt.pop('renderer', None); gt.pop('codec', None)
        app = {k: gt[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = K.Renderer(app, dev)
        if R.N == 0:
            continue
        th, _ = K.track(R, V)
        clean = render(copy.deepcopy(gt)); ga = gt['anim']
        cands = K.fit_program(th)
        opt_cost = min(cd['track_cost'] for cd in cands)
        row = dict(true=[ga['easing'], ga['stagger'], ga['dur']], exact_cost=opt_cost)
        g = [grad_fit(th, s) for s in STARTS]
        gb = min(g, key=lambda x: x['relaxed_cost'])
        row['grad_cell_ratio'] = cell_cost(th, gb['easing'], gb['stagger'], gb['dur']) / max(opt_cost, 1e-9)
        row['grad_same_cell'] = (gb['easing'], gb['stagger'], gb['dur']) == (cands[0]['easing'], cands[0]['stagger'], cands[0]['dur'])
        for name, cs in (('exact', cands), ('grad', [dict(gb)])):
            best, _ = K.verify(R, V, [dict(x, c=list(x['c'])) for x in cs])
            p = K.to_program(gt, best)
            row[name] = dict(psnr=float(10 * np.log10(255 ** 2 / max(np.mean((render(copy.deepcopy(p)).astype(np.float32) - clean.astype(np.float32)) ** 2), 1e-6))),
                             easing=best['easing'] == ga['easing'], stagger=best['stagger'] == ga['stagger'], dur=abs(best['dur'] - ga['dur']))
        res[key] = row
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, {k: row[k] for k in ('grad_cell_ratio', 'grad_same_cell')}, row['exact']['psnr'], row['grad']['psnr'], flush=True)


if __name__ == '__main__':
    main()
