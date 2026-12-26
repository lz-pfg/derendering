"""Static stylised text (one rest frame, the setting of De-rendering Stylized Texts) with the observation operator in the loop:
the true program's rest pose is drawn by Chromium and JPEG-compressed (quality 75); every candidate
is drawn by Chromium and JPEG-compressed the same way before it is compared with the image. Base = true program with the font
size off by 0, 1 or 2 px (true colours and effect parameters). Same decisions as the video test (experiments/absorption.py):
present effect: ratio = err(base) / err(base without it); absent effect: the best fake (outline width 1-2 in four colours;
shadow / glow tuned in the engine from generic starts) -> ratio = err(base + fake) / err(base); accepted if < 0.95.
python experiments/absorption_static.py <clips_dir> <n> <out.json> [procs]
python experiments/absorption_static.py summary <out.json>"""
import os, sys, json, copy, glob
import numpy as np, torch, cv2
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))
DELTAS, TH, Q = (0, 1, 2), 0.95, 75


def jpeg(x):
    """[3,H,W] in 0-1 -> JPEG(q 75) round trip -> [3,H,W]."""
    a = (x.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    ok, b = cv2.imencode('.jpg', np.ascontiguousarray(a[..., ::-1]), [cv2.IMWRITE_JPEG_QUALITY, Q])
    return torch.tensor(cv2.imdecode(b, cv2.IMREAD_COLOR)[..., ::-1].copy(), dtype=torch.float32).permute(2, 0, 1) / 255.


def work(path):
    torch.set_num_threads(1)
    import kt_app as A
    g = json.load(open(path)); g.pop('renderer', None); g.pop('codec', None)
    dev = torch.device('cpu'); rows = []
    img = jpeg(A.engine_rest(g, dev))
    err = lambda p: float(((jpeg(A.engine_rest(p, dev)) - img) ** 2).mean())
    rest_err = lambda p: float(((A.engine_rest(p, dev) - img) ** 2).mean())
    for dl in DELTAS:
        b = dict(copy.deepcopy(g), size=g['size'] + dl); eb = err(b)
        for e in ('stroke', 'shadow', 'glow'):
            if g[e] is not None:
                rows.append(dict(clip=os.path.basename(path)[:-5], delta=dl, fx=e, present=True, ratio=eb / max(err(dict(b, **{e: None})), 1e-12)))
                continue
            if e == 'stroke':
                cols = [g['bg'], [0, 0, 0], [int(x * .5) for x in g['color']], [int(x * .6) for x in g['bg']]]
                q = min((dict(b, stroke=dict(w=w, color=cc)) for w in (1, 2) for cc in cols), key=rest_err)
            else:
                q = min((A.refine_fx(dict(b, **{e: copy.deepcopy(s)}), img, dev) for s in GENERIC[e]), key=lambda t: t[1])[0]
            rows.append(dict(clip=os.path.basename(path)[:-5], delta=dl, fx=e, present=False, ratio=err(q) / max(eb, 1e-12)))
    return rows


def summary(path):
    R = json.load(open(path))
    bal = lambda y, acc: 0.5 * (np.mean(acc[y]) + np.mean(~acc[~y]))
    out = {}
    for dl in sorted({r['delta'] for r in R}):
        S = [r for r in R if r['delta'] == dl]
        y = np.array([r['present'] for r in S]); x = np.array([r['ratio'] for r in S])
        ts = np.r_[np.unique(x), x.max() + 1]
        acc = x < TH
        out[str(dl)] = dict(n_pos=int(y.sum()), n_neg=int((~y).sum()), bal_095=float(bal(y, acc)), oracle_bal=float(max(bal(y, x < t) for t in ts)),
                            fake_accept_095=float(np.mean(acc[~y])), true_kept_095=float(np.mean(acc[y])),
                            auc=float(((x[y][:, None] < x[~y][None]).mean() + 0.5 * (x[y][:, None] == x[~y][None]).mean())))
        print(dl, json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in out[str(dl)].items()}))
    return out


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        o = summary(sys.argv[2])
        if len(sys.argv) > 3:
            json.dump(o, open(sys.argv[3], 'w'), indent=1)
        sys.exit()
    src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob(os.path.join(src, 'clip_*.json')))[:n]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 16) as p:
        R = [r for rr in p.imap(work, files) for r in rr]
    json.dump(R, open(out, 'w'), indent=1)
    summary(out)
