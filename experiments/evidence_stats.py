"""Which statistic separates present from absent effects on browser H.264 video (truth known, wild dev set)?
Base = the method's own output program (realistic residuals). For each effect e: C0 = base without e, C1 = base with e (its own
params if predicted, else a fake tuned in the engine from generic starts), both rendered by Chromium and re-encoded at the
rate-matched CRF; V = video. Statistics (rest frames unless noted):
  ratio      err(C1) / err(C0)                                    (current evidence)
  ratio_qp   same, pixels weighted by 1 / Qstep(QP)^2 from the video's own per-macroblock QP map
  mf_rest    matched filter t = <V-C0, C1-C0> / ||C1-C0||^2  (~1 if e is there, ~0 if not)
  mf_all     matched filter on all frames;  mf_qp  matched filter with QP weights
Reports AUC (present vs absent) per effect type and statistic.
python experiments/evidence_stats.py <clips> <pred.json> <out.json> [procs]"""
import os, sys, json, copy, re, subprocess, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))


def qp_map(path, W=384, H=160):
    """median per-macroblock QP over all frames (decode order; the rest pose dominates) -> per-pixel weight 1/Qstep^2"""
    import imageio_ffmpeg
    log = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-hide_banner', '-loglevel', 'debug', '-debug', 'qp', '-i', path, '-f', 'null', '-'],
                         capture_output=True, text=True).stderr
    mw, mh = W // 16, H // 16
    rows = [m.group(1) for m in re.finditer(r'\] (\d{%d})$' % (2 * mw), log, re.M)]
    n = len(rows) // mh
    Q = np.array([[int(r[2 * i:2 * i + 2]) for i in range(mw)] for r in rows[:n * mh]], float).reshape(n, mh, mw)
    q = np.median(Q, 0)
    qstep = 0.625 * 2 ** (q / 6)
    w = np.kron(1 / qstep ** 2, np.ones((16, 16)))
    return torch.tensor(w / w.mean(), dtype=torch.float32), q


def work(a):
    import kt_app as A, kt_fit as K
    clip, v = a
    g = json.load(open(clip + '.json'))
    V = torch.tensor(K.load_video(clip + '.mp4'), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    A.VSIZE = os.path.getsize(clip + '.mp4')
    base = v['program']; rest = A.rest_frames(base, V.shape[0]); target = V[rest].mean(0)
    Wq, q = qp_map(clip + '.mp4')

    def enc(p):
        x = A.engine_render(p, V.device)
        c = ('avc1', g['fps'], A.rate_crf(x, ('avc1', g['fps'])))
        path = os.path.join(A.TMP, f'ev_{os.getpid()}.mp4'); A.h264_write((x.clamp(0, 1).permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8), c[1], c[2], path)
        return torch.tensor(K.load_video(path), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    rows = []
    for e in ('stroke', 'shadow', 'glow'):
        p0 = dict(base, **{e: None})
        if base[e] is not None:
            p1 = base
        elif e == 'stroke':
            cols = [base['bg'], [0, 0, 0], [int(c * .5) for c in base['color']]]
            p1 = min((dict(base, stroke=dict(w=1, color=c)) for c in cols), key=lambda p: float(((A.engine_rest(p, V.device) - target) ** 2).mean()))
        else:
            p1 = min((A.refine_fx(dict(base, **{e: copy.deepcopy(s)}), target, V.device) for s in GENERIC[e]), key=lambda t: t[1])[0]
        C0, C1 = enc(p0), enc(p1)
        out = dict(clip=os.path.basename(clip), fx=e, present=g[e] is not None, predicted=base[e] is not None)
        for nm, idx in (('rest', rest), ('all', list(range(V.shape[0])))):
            v_, c0, c1 = V[idx], C0[idx], C1[idx]
            d = c1 - c0; r = v_ - c0
            for wn, w in (('', torch.ones_like(Wq)), ('_qp', Wq)):
                e1 = float((((v_ - c1) ** 2) * w).mean()); e0 = float((((v_ - c0) ** 2) * w).mean())
                out[f'ratio{wn}_{nm}'] = e1 / max(e0, 1e-12)
                out[f'mf{wn}_{nm}'] = float((r * d * w).sum() / max(float((d * d * w).sum()), 1e-12))
        rows.append(out)
    return rows


def auc(pos, neg):
    pos, neg = np.array(pos), np.array(neg)
    return float(np.mean([(p > n) + .5 * (p == n) for p in pos for n in neg])) if len(pos) and len(neg) else float('nan')


if __name__ == '__main__':
    clips, pred = sys.argv[1], json.load(open(sys.argv[2]))
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 12) as p:
        R = [r for rr in p.map(work, [(os.path.join(clips, k), v) for k, v in sorted(pred.items())]) for r in rr]
    json.dump(R, open(sys.argv[3], 'w'), indent=1)
    keys = [k for k in R[0] if k.startswith(('ratio', 'mf'))]
    for e in ('stroke', 'shadow', 'glow'):
        S = [r for r in R if r['fx'] == e]
        line = f'{e:6s} n+ {sum(r["present"] for r in S):3d} n- {sum(not r["present"] for r in S):3d} |'
        for k in keys:
            sgn = -1 if k.startswith('ratio') else 1                # low ratio / high t = present
            line += f' {k} {auc([sgn * r[k] for r in S if r["present"]], [sgn * r[k] for r in S if not r["present"]]):.2f}'
        print(line)
