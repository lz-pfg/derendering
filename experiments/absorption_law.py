"""Does the projection of the base residual onto an effect's image direction predict
whether a fake effect is accepted, without fitting the fake? Same controlled setting and rows as experiments/absorption.py
(true program drawn by Chromium, H.264 at CRF c, base = true program with size + delta px; absent effects only).
Per row: r = target rest frame - render(base) at rest; g = render(base + generic effect) - render(base) at rest (outline:
width 1, the 4 colours of absorption.py; shadow / glow: the generic starts); rho = max over starts of (r.g)^2 / (|r|^2 |g|^2)
= the share of the residual one scaled step along the effect can remove (first-order absorption). Scored against the
accepted / rejected labels of results/absorption.json (fitted fakes): AUC of rho, of the residual energy, and of
rho * |r|^2 / codec floor (absorbable energy over codec noise).
python experiments/absorption_law.py <clips_dir> <n_clips> <absorption.json> <out.json> [procs]"""
import os, sys, json, copy, glob
import numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from absorption import GENERIC, DELTAS, CRFS, TH


def work(path):
    torch.set_num_threads(1)
    import kt_app as A, kt_fit as K
    g = json.load(open(path)); g.pop('codec', None); g.pop('renderer', None)
    dev = torch.device('cpu'); rows = []
    clean = A.engine_render(g, dev)
    rest = A.rest_frames(g, clean.shape[0])
    for c in CRFS:
        tmp = os.path.join(A.TMP, f'absorblaw_{os.uname().nodename}_{os.getpid()}.mp4'); os.makedirs(A.TMP, exist_ok=True)
        fr = (clean.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        A.h264_write(fr, g['fps'], c, tmp)
        V = torch.tensor(K.load_video(tmp), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
        target = V[rest].mean(0)
        floor = float(((A.engine_rest(g, dev) - target) ** 2).mean())             # codec noise: true program vs its video
        for dl in DELTAS:
            b = dict(copy.deepcopy(g), size=g['size'] + dl)
            xb = A.engine_rest(b, dev); r = (target - xb).flatten(); rr = float(r @ r)
            for e in ('stroke', 'shadow', 'glow'):
                if g[e] is not None:
                    continue
                if e == 'stroke':
                    cols = [g['bg'], [0, 0, 0], [int(x * .5) for x in g['color']], [int(x * .6) for x in g['bg']]]
                    qs = [dict(b, stroke=dict(w=1, color=cc)) for cc in cols]
                else:
                    qs = [dict(b, **{e: copy.deepcopy(s)}) for s in GENERIC[e]]
                rho, gain1 = 0.0, -np.inf
                for q in qs:
                    d = (A.engine_rest(q, dev) - xb).flatten(); dd = float(d @ d)
                    if dd < 1e-12:
                        continue
                    rd = float(r @ d)
                    rho = max(rho, rd * rd / max(rr * dd, 1e-20) if rd > 0 else 0.0)
                    gain1 = max(gain1, (2 * rd - dd) / max(rr, 1e-20))            # the generic effect as is (unit step)
                rows.append(dict(clip=os.path.basename(path)[:-5], crf=c, delta=dl, fx=e, rho=rho, gain1=float(gain1),
                                 res=rr / r.numel(), floor=floor))
    return rows


def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float('nan')
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


if __name__ == '__main__':
    clips = sorted(glob.glob(os.path.join(sys.argv[1], 'clip_*.json')))[:int(sys.argv[2])]
    lab = {(r['clip'], r['crf'], r['delta'], r['fx']): r['ratio'] < TH for r in json.load(open(sys.argv[3])) if not r['present']}
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 16) as p:
        R = [r for rr in p.map(work, clips) for r in rr]
    for r in R:
        r['accepted'] = lab.get((r['clip'], r['crf'], r['delta'], r['fx']))
    R = [r for r in R if r['accepted'] is not None]
    feats = dict(rho=lambda r: r['rho'], residual=lambda r: r['res'], absorbable_over_floor=lambda r: r['rho'] * r['res'] / max(r['floor'], 1e-12),
                 generic_gain=lambda r: r['gain1'])
    out = dict(n=len(R), accepted=int(sum(r['accepted'] for r in R)), auc={}, by_fx={}, rule={})
    for n, f in feats.items():
        out['auc'][n] = auc([f(r) for r in R if r['accepted']], [f(r) for r in R if not r['accepted']])
        out['by_fx'][n] = {e: auc([f(r) for r in R if r['accepted'] and r['fx'] == e], [f(r) for r in R if not r['accepted'] and r['fx'] == e])
                           for e in ('stroke', 'shadow', 'glow')}
    for t in (0.02, 0.05, 0.1):                                                   # the law as a rule: rho > 1 - TH (+ margin)
        pred = [r['rho'] > t for r in R]
        out['rule'][str(t)] = dict(acc=float(np.mean([p == r['accepted'] for p, r in zip(pred, R)])),
                                   recall=float(np.mean([p for p, r in zip(pred, R) if r['accepted']])),
                                   false_alarm=float(np.mean([p for p, r in zip(pred, R) if not r['accepted']])))
    json.dump(dict(summary=out, rows=R), open(sys.argv[4], 'w'), indent=1)
    print(json.dumps(out, indent=1))
