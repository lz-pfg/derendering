"""The motion-vectorization motion model (one sprite per object + a per-frame transform,
Zhang et al. TOG 2023; code not public) re-implemented on our own sprites, vs our program, on the known-font set (kt_test,
PIL renderer, ground-truth programs). Same appearance for both (our final program F's glyphs): the only difference is the
motion representation. Re-render: tracks (K.track on the clip) vs program. Retarget to the eval string 'NEW WORD 42':
program re-rendered with the new string vs tracks transferred to the new glyphs (clip: glyph j takes source track min(j, N-1);
interp: tracks interpolated over the letter index; shift: clip + glyphs past the source length delayed by the median onset gap
of the source tracks, i.e. a retiming rule inferred from the tracks). All vs the ground-truth program rendered with the string.
python experiments/mv_retarget.py run [--shard i --nshard n] -> outputs/crit5/mvr_s<i>.json ; python experiments/mv_retarget.py summary"""
import os, sys, json, glob, copy, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
OUT = os.path.join(ROOT, 'outputs', 'crit5'); D = os.path.join(ROOT, 'data', 'kt_test'); NEW = 'NEW WORD 42'


def transfer(th, n2, how, lag=0):
    import torch
    T, N = th.shape[:2]
    if how == 'interp':
        s = torch.linspace(0, N - 1, n2) if n2 > 1 else torch.zeros(1)
        i0 = s.floor().long().clamp(0, N - 1); i1 = (i0 + 1).clamp(max=N - 1); w = (s - i0).view(1, -1, 1).to(th)
        return th[:, i0] * (1 - w) + th[:, i1] * w
    out = th[:, [min(j, N - 1) for j in range(n2)]].clone()
    if how == 'shift':
        for j in range(N, n2):
            d = min(int(round((j - N + 1) * lag)), T)                      # never starts inside the clip
            if d > 0:
                out[d:, j] = th[:T - d, N - 1]; out[:d, j] = th[0, N - 1]
    return out


def run(shard, nshard):
    import torch
    import kt_fit as K
    from eval_premise import sanitize, render, psnr
    from absorb_law import onset
    dev = torch.device('cuda'); os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, f'mvr_s{shard}.json'); res = json.load(open(out)) if os.path.exists(out) else {}
    fit = json.load(open(os.path.join(ROOT, 'outputs', 'fitF_ft.json')))
    keys = sorted(k for k in fit if os.path.exists(os.path.join(D, k + '.json')))
    to8 = lambda x: x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.
    for j, key in enumerate(keys):
        if j % nshard != shard or key in res:
            continue
        gt = json.load(open(os.path.join(D, key + '.json'))); gt.pop('renderer', None); gt.pop('codec', None)
        p = sanitize(fit[key]['program'] or {}, gt)
        V = torch.tensor(K.load_video(os.path.join(D, key + '.mp4')), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = K.Renderer(copy.deepcopy(p), dev)
        if R.N < 1:
            res[key] = dict(err='no glyphs'); continue
        th, _ = K.track(R, V)
        gfr = render(copy.deepcopy(gt))
        with torch.no_grad():
            mv = to8(R.render(th))
        on = [x for x in onset(th) if x is not None]
        lag = float(np.median(np.diff(on))) if len(on) >= 2 else 0.
        g2, p2 = dict(copy.deepcopy(gt), text=NEW), dict(copy.deepcopy(p), text=NEW)
        gr = render(g2); R2 = K.Renderer(copy.deepcopy(p2), dev)
        r = dict(N=R.N, N2=R2.N, T=int(V.shape[0]), lag=lag, psnr=dict(prog=psnr(gfr, render(copy.deepcopy(p))), tracks=psnr(gfr, mv)),
                 retarget=dict(prog=psnr(gr, render(copy.deepcopy(p2)))), n_tracks=int(5 * R.N * V.shape[0]),
                 n_prog=int(3 + len((p.get('anim') or {}).get('tracks') or {})))
        for how in ('clip', 'interp', 'shift'):
            with torch.no_grad():
                r['retarget'][how] = psnr(gr, to8(R2.render(transfer(th, R2.N, how, lag))))
        res[key] = r
        json.dump(res, open(out, 'w'), indent=1)
        print(key, R.N, R2.N, {k: round(v, 1) for k, v in r['psnr'].items()}, {k: round(v, 1) for k, v in r['retarget'].items()}, flush=True)


def summary():
    R = {k: v for p in sorted(glob.glob(os.path.join(OUT, 'mvr_s*.json'))) for k, v in json.load(open(p)).items() if 'err' not in v}
    rng = np.random.default_rng(0)
    boot = lambda d: [float(x) for x in np.percentile([np.median(rng.choice(d, len(d))) for _ in range(5000)], [2.5, 97.5])]
    out = dict(n=len(R))
    for sub, S in (('all', list(R.values())), ('diff_len', [v for v in R.values() if v['N'] != v['N2']]), ('same_len', [v for v in R.values() if v['N'] == v['N2']])):
        if len(S) < 2:
            continue
        best = np.array([max(v['retarget'][h] for h in ('clip', 'interp')) for v in S]); prog = np.array([v['retarget']['prog'] for v in S])
        o = dict(n=len(S), rerender=dict(prog=float(np.median([v['psnr']['prog'] for v in S])), tracks=float(np.median([v['psnr']['tracks'] for v in S]))),
                 retarget={h: float(np.median([v['retarget'][h] for v in S])) for h in ('prog', 'clip', 'interp', 'shift')},
                 retarget_best_tracks=float(np.median(best)), diff_prog_minus_best=float(np.median(prog - best)), diff_ci=boot(prog - best),
                 prog_wins=float(np.mean(prog > best)), numbers=dict(prog=float(np.median([v['n_prog'] for v in S])), tracks=float(np.median([v['n_tracks'] for v in S]))))
        out[sub] = o
        print(sub, json.dumps(o))
    json.dump(out, open(os.path.join(ROOT, 'results', 'mv_retarget.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    run(a.shard, a.nshard) if a.cmd == 'run' else summary()
