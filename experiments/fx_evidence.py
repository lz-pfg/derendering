"""How much pixel evidence does each TRUE effect carry on browser H.264 video, and can it be recovered?
For every true effect e (stroke / shadow / glow) of a clip: A = predicted program with the true effects except e,
B = with all true effects (true parameters), C (shadow / glow) = e added with generic parameters, then tuned in the
engine on the rest frame (kt_app.refine_fx). Each is rendered by Chromium, encoded at its rate-matched CRF, and
compared with the video on all frames and on the rest frames only. ratio = err(with e) / err(without e).
python fx_evidence.py <clips> <pred.json> <out.json> [procs]"""
import os, sys, json, copy, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=dict(dx=2, dy=2, blur=1.0, alpha=0.5), glow=dict(r=4.0, alpha=0.5))


def work(a):
    import kt_app as A, kt_fit as K
    clip, v = a
    g = json.load(open(clip + '.json'))
    V = torch.tensor(K.load_video(clip + '.mp4'), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    A.VSIZE = os.path.getsize(clip + '.mp4')
    codec = ('avc1', g['fps'])
    base = v['program']
    rest = A.rest_frames(base, V.shape[0])
    target = V[rest].mean(0)

    def errs(p):
        x = A.engine_render(p, V.device)
        c = (codec[0], codec[1], A.rate_crf(x, codec))
        return A.codec_err(x, V, c), A.codec_err(x, V, c, rest)
    true = {k: g[k] for k in ('stroke', 'shadow', 'glow')}
    rows = []
    for e in ('stroke', 'shadow', 'glow'):
        if g[e] is None:
            continue
        pa = dict(base, **dict(true, **{e: None}))
        ea, eb = errs(pa), errs(dict(base, **true))
        r = dict(clip=os.path.basename(clip), fx=e, nrest=len(rest), plain=ea[0], all_true=eb[0] / ea[0], rest_true=eb[1] / ea[1],
                 found=base[e] is not None)
        if e != 'stroke':
            pc, _, n = A.refine_fx(dict(pa, **{e: copy.deepcopy(GENERIC[e])}), target, V.device)
            ec = errs(pc)
            r.update(all_ref=ec[0] / ea[0], rest_ref=ec[1] / ea[1], evals=n, ref=pc[e], gt=g[e])
        rows.append(r)
    for e in ('shadow', 'glow'):                    # absent effects: how much does a tuned FAKE one buy?
        if g[e] is not None:
            continue
        pa = dict(base, **true)
        ea = errs(pa)
        pc, _, n = A.refine_fx(dict(pa, **{e: copy.deepcopy(GENERIC[e])}), target, V.device)
        ec = errs(pc)
        rows.append(dict(clip=os.path.basename(clip), fx=e, absent=True, nrest=len(rest), plain=ea[0], all_ref=ec[0] / ea[0], rest_ref=ec[1] / ea[1], evals=n, ref=pc[e]))
    return rows


if __name__ == '__main__':
    clips, pred = sys.argv[1], json.load(open(sys.argv[2]))
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 10) as p:
        R = [r for rr in p.map(work, [(os.path.join(clips, k), v) for k, v in sorted(pred.items())]) for r in rr]
    json.dump(R, open(sys.argv[3], 'w'), indent=1)
    for e in ('shadow', 'glow'):                    # tuned-in-engine effect: present vs absent, best threshold
        P, N = [r for r in R if r['fx'] == e and not r.get('absent')], [r for r in R if r['fx'] == e and r.get('absent')]
        for key in ('all_ref', 'rest_ref'):
            best = max(((np.sum([r[key] < t for r in P]) + np.sum([r[key] >= t for r in N])) / max(len(P) + len(N), 1), t) for t in np.arange(.5, 1.001, .025))
            print(f"{e:6s} {key:8s} present n={len(P)} median {np.median([r[key] for r in P]):.2f} | absent n={len(N)} median {np.median([r[key] for r in N]):.2f}, fake <0.9: {np.mean([r[key] < .9 for r in N]):.2f} <0.85: {np.mean([r[key] < .85 for r in N]):.2f}"
                  f" | best threshold {best[1]:.3f} -> accuracy {best[0]:.3f} (recall {np.mean([r[key] < best[1] for r in P]):.2f}, false+ {np.mean([r[key] < best[1] for r in N]):.2f})")
    for e in ('stroke', 'shadow', 'glow'):
        S = [r for r in R if r['fx'] == e and not r.get('absent')]
        if not S:
            continue
        line = f"{e:6s} n={len(S):3d} | true params: all frames median ratio {np.median([r['all_true'] for r in S]):.2f}, <0.9: {np.mean([r['all_true'] < .9 for r in S]):.2f}, <0.85: {np.mean([r['all_true'] < .85 for r in S]):.2f}" \
               f" | REST frames median {np.median([r['rest_true'] for r in S]):.2f}, <0.9: {np.mean([r['rest_true'] < .9 for r in S]):.2f}, <0.85: {np.mean([r['rest_true'] < .85 for r in S]):.2f}"
        if e != 'stroke':
            line += f" | engine-refined: all <0.9: {np.mean([r['all_ref'] < .9 for r in S]):.2f}, rest median {np.median([r['rest_ref'] for r in S]):.2f} <0.9: {np.mean([r['rest_ref'] < .9 for r in S]):.2f} <0.85: {np.mean([r['rest_ref'] < .85 for r in S]):.2f}, evals {np.mean([r['evals'] for r in S]):.0f}"
        print(line)
