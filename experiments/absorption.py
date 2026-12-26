"""A fake effect is accepted because it absorbs the residual of an imperfect base
program, not because of the codec. For wild development clips (true program known): the 'video' is the true program drawn by
Chromium and H.264-encoded at CRF c; the base candidate is the true program with its font size changed by delta px (a pure
layout error). For every absent effect we fit the best fake (engine-tuned from generic starts; outlines: width 1-2 x 4 colours)
and compare rest-frame errors after re-encoding at the same CRF: ratio = err(base + fake) / err(base); accepted if < 0.95.
Absorbed energy share = 1 - ratio. Present effects: ratio = err(base) / err(base without it).
python experiments/absorption.py <clips_dir> <n_clips> <out.json> [procs]"""
import os, sys, json, copy, glob
import numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))
DELTAS, CRFS, TH = (0, 1, 2), (20, 40), 0.95
MISMATCH = int(os.environ.get('MISMATCH', 0))        # >0: exact layout, but candidates re-encoded at CRF - MISMATCH (codec residual only)
if MISMATCH:
    DELTAS = (0,)


def work(path):
    torch.set_num_threads(1)
    import kt_app as A, kt_fit as K
    g = json.load(open(path)); g.pop('codec', None); g.pop('renderer', None)
    dev = torch.device('cpu'); rows = []
    clean = A.engine_render(g, dev)
    rest = A.rest_frames(g, clean.shape[0])
    for c in CRFS:
        tmp = os.path.join(A.TMP, f'absorb_{os.uname().nodename}_{os.getpid()}.mp4'); os.makedirs(A.TMP, exist_ok=True)
        fr = (clean.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)
        A.h264_write(fr, g['fps'], c, tmp)
        V = torch.tensor(K.load_video(tmp), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
        target = V[rest].mean(0); codec = ('avc1', g['fps'], c - MISMATCH)
        err = lambda p: A.codec_err(A.engine_render(p, dev), V, codec, rest)
        rest_err = lambda p: float(((A.engine_rest(p, dev) - target) ** 2).mean())
        for dl in DELTAS:
            b = dict(copy.deepcopy(g), size=g['size'] + dl); eb = err(b)
            for e in ('stroke', 'shadow', 'glow'):
                if g[e] is not None:
                    rows.append(dict(clip=os.path.basename(path)[:-5], crf=c, delta=dl, fx=e, present=True,
                                     ratio=eb / max(err(dict(b, **{e: None})), 1e-12)))
                    continue
                if e == 'stroke':
                    cols = [g['bg'], [0, 0, 0], [int(x * .5) for x in g['color']], [int(x * .6) for x in g['bg']]]
                    q = min((dict(b, stroke=dict(w=w, color=cc)) for w in (1, 2) for cc in cols), key=rest_err)
                else:
                    q = min((A.refine_fx(dict(b, **{e: copy.deepcopy(s)}), target, dev) for s in GENERIC[e]), key=lambda t: t[1])[0]
                rows.append(dict(clip=os.path.basename(path)[:-5], crf=c, delta=dl, fx=e, present=False, ratio=err(q) / max(eb, 1e-12),
                                 base_err=eb))
    return rows


if __name__ == '__main__':
    clips = sorted(glob.glob(os.path.join(sys.argv[1], 'clip_*.json')))[:int(sys.argv[2])]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 16) as p:
        R = [r for rr in p.map(work, clips) for r in rr]
    json.dump(R, open(sys.argv[3], 'w'), indent=1)
    print('fake-effect acceptance (absent effects, ratio < %.2f) by layout error delta (px) and CRF:' % TH)
    for c in CRFS:
        for dl in DELTAS:
            S = [r for r in R if not r['present'] and r['crf'] == c and r['delta'] == dl]
            by = {e: np.mean([r['ratio'] < TH for r in S if r['fx'] == e]) for e in ('stroke', 'shadow', 'glow')}
            P = [r for r in R if r['present'] and r['crf'] == c and r['delta'] == dl]
            print(f"  CRF {c} delta {dl}: fake accepted {np.mean([r['ratio'] < TH for r in S]):.3f} (n {len(S)}) "
                  + ' '.join(f'{e} {v:.2f}' for e, v in by.items())
                  + f" | absorbed share median {np.median([1 - r['ratio'] for r in S]):.3f}"
                  + f" | present effects still identified {np.mean([r['ratio'] < TH for r in P]) if P else float('nan'):.2f}")
