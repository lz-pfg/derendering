"""Can a check that uses the measurements alone reject absorbed (fake) effects? Same control
grid as experiments/absorption.py (60 wild dev clips, Chromium + H.264 at CRF 20 / 40, base = truth with the font size off by
0 / 1 / 2 px, engine-tuned fakes). Two measurement-only checks, decision = keep the effect if it lowers the held-out error:
 cv      : held-out frames - the fake is fitted on the even rest frames and scored on the odd ones
 fission : data fission (Leiner et al. 2023; used for model checking by Sprunck et al., ICML 2026) - Gaussian noise Z with the
           clip's own frame-to-frame noise level s: the fake is fitted on f = X + sZ and scored on g = X - sZ (tau = 1)
Present effects keep their true parameters (as in absorption.py); ratio = err(with) / err(without) on the held-out data.
python experiments/fission_check.py <clips_dir> <n_clips> <out.json> [procs] ; python experiments/fission_check.py summary <out.json>"""
import os, sys, json, copy, glob
import numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from absorption import GENERIC, DELTAS, CRFS


def work(path):
    torch.set_num_threads(1)
    import kt_app as A, kt_fit as K
    g = json.load(open(path)); g.pop('codec', None); g.pop('renderer', None)
    dev = torch.device('cpu'); rows = []; rng = np.random.default_rng(int(os.path.basename(path)[5:-5]))
    clean = A.engine_render(g, dev)
    rest = A.rest_frames(g, clean.shape[0]); ra, rb = rest[0::2], rest[1::2]
    for c in CRFS:
        tmp = os.path.join(A.TMP, f'fission_{os.uname().nodename}_{os.getpid()}.mp4'); os.makedirs(A.TMP, exist_ok=True)
        fr = (clean.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        A.h264_write(fr, g['fps'], c, tmp)
        V = torch.tensor(K.load_video(tmp), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
        s = float(V[rest].std(0).pow(2).mean().sqrt())                     # frame-to-frame noise at rest
        Z = torch.tensor(rng.standard_normal(V.shape), dtype=torch.float32) * max(s, 1e-3)
        Vf, Vg = V + Z, V - Z
        codec = ('avc1', g['fps'], c)
        err = lambda p, X, sub: A.codec_err(A.engine_render(p, dev), X, codec, sub)
        ta, tf = V[ra].mean(0), Vf[rest].mean(0)
        rest_err = lambda p, t: float(((A.engine_rest(p, dev) - t) ** 2).mean())
        def fake(b, e, t):
            if e == 'stroke':
                cols = [g['bg'], [0, 0, 0], [int(x * .5) for x in g['color']], [int(x * .6) for x in g['bg']]]
                return min((dict(b, stroke=dict(w=w, color=cc)) for w in (1, 2) for cc in cols), key=lambda q: rest_err(q, t))
            return min((A.refine_fx(dict(b, **{e: copy.deepcopy(s0)}), t, dev) for s0 in GENERIC[e]), key=lambda x: x[1])[0]
        for dl in DELTAS:
            b = dict(copy.deepcopy(g), size=g['size'] + dl)
            eb_b, eb_g = err(b, V, rb), err(b, Vg, rest)
            for e in ('stroke', 'shadow', 'glow'):
                row = dict(clip=os.path.basename(path)[:-5], crf=c, delta=dl, fx=e, present=g[e] is not None, noise=s)
                if g[e] is not None:                                            # raw errors kept: ratio = with / without
                    w = dict(b, **{e: None})
                    row.update(cv_err=[eb_b, err(w, V, rb)], fission_err=[eb_g, err(w, Vg, rest)])
                else:
                    row.update(cv_err=[err(fake(b, e, ta), V, rb), eb_b], fission_err=[err(fake(b, e, tf), Vg, rest), eb_g])
                for m in ('cv', 'fission'):
                    row[m] = row[m + '_err'][0] / max(row[m + '_err'][1], 1e-12)
                rows.append(row)
    return rows


def summary(fn):
    def roc_auc_score(y, s):                                                  # P(score of a present > score of an absent)
        a, b = s[y][:, None], s[~y][None]
        return float((a > b).mean() + 0.5 * (a == b).mean())
    R = json.load(open(fn)); I = {(r['clip'], r['crf'], r['delta'], r['fx']): r['ratio'] for r in json.load(open(os.path.join(HERE, '..', 'results', 'absorption.json')))}
    out = {}
    bal = lambda y, acc: 0.5 * (np.mean(acc[y]) + np.mean(~acc[~y]))
    for dl in DELTAS:
        S = [r for r in R if r['delta'] == dl]; y = np.array([r['present'] for r in S])
        o = dict(n_pos=int(y.sum()), n_neg=int((~y).sum()))
        for m in ('cv', 'fission', 'insample'):
            x = np.array([I[(r['clip'], r['crf'], r['delta'], r['fx'])] if m == 'insample' else r[m] for r in S])
            acc = x < 1.0                                                         # keep the effect if it lowers the (held-out) error
            ts = np.unique(x); best = max(bal(y, x < t) for t in np.r_[ts, ts.max() + 1])
            o[m] = dict(bal_1=float(bal(y, acc)), fake_accept=float(np.mean(acc[~y])), true_kept=float(np.mean(acc[y])),
                        auc=float(roc_auc_score(y, -x)), oracle_bal=float(best))
        out[str(dl)] = o
        print(dl, json.dumps(o))
    json.dump(out, open(os.path.join(HERE, '..', 'results', 'fission_check.json'), 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summary(sys.argv[2]); sys.exit()
    clips = sorted(glob.glob(os.path.join(sys.argv[1], 'clip_*.json')))[:int(sys.argv[2])]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 16) as p:
        R = [r for rr in p.map(work, clips) for r in rr]
    json.dump(R, open(sys.argv[3], 'w'), indent=1)
