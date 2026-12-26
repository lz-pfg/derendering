"""Layout-free colour ring. From the video's rest frame alone: fill core F = pixels close to the fill
colour; ring bands at distance 1..4 px outside F. Without an outline the ring is the anti-aliased mix of fill and background
(colours on the bg-fill segment, falling monotonically to bg); an outline puts a colour off that segment / a plateau or dip
on EVERY side; a shadow only on one side; a glow stays on the segment.
python experiments/ring2.py --clips data/kt_wild_dev2 --pred outputs/dev/Y9.json --out results/ring2_dev2.json"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_fit import load_video
from ring import rest_idx


def feats(Vr, fill):
    bg = np.median(np.concatenate([Vr[:3].reshape(-1, 3), Vr[-3:].reshape(-1, 3), Vr[:, :3].reshape(-1, 3), Vr[:, -3:].reshape(-1, 3)]), 0)
    u = fill - bg; L = np.linalg.norm(u) + 1e-6; u = u / L
    x = Vr - bg
    a = x @ u / L                                       # 0 = background, 1 = fill
    perp = np.linalg.norm(x - (x @ u)[..., None] * u, axis=-1)
    F = (np.linalg.norm(Vr - fill, axis=-1) < 0.3 * L).astype(np.uint8)
    F = cv2.morphologyEx(F, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    if F.sum() < 30:
        return None
    d, lab = cv2.distanceTransformWithLabels(1 - F, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    m = F == 1
    idx = np.zeros(lab.max() + 1, int); idx[lab[m]] = np.arange(m.sum())
    yy, xx = np.mgrid[:F.shape[0], :F.shape[1]]; ny, nx = np.nonzero(m); j = idx[lab]
    bins = ((np.arctan2(yy - ny[j], xx - nx[j]) + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    far = (d > 8) & (d <= 14)
    noise = float(np.median(perp[far])) if far.sum() > 20 else float(np.median(perp[d > 8]))
    out = dict(L=float(L), noise=noise, bg_lum=float(bg @ np.array([.299, .587, .114])))
    for k in range(1, 5):
        B = (d > k - 1) & (d <= k)
        if B.sum() < 10:
            return None
        per_p = [float(np.median(perp[B & (bins == b)])) for b in range(8) if (B & (bins == b)).sum() >= 4]
        per_a = [float(np.median(a[B & (bins == b)])) for b in range(8) if (B & (bins == b)).sum() >= 4]
        out[f'k{k}'] = dict(perp=float(np.median(perp[B])), perp_min=min(per_p), perp_q25=float(np.percentile(per_p, 25)),
                            a=float(np.median(a[B])), a_min=min(per_a), a_max=max(per_a), a_q75=float(np.percentile(per_a, 75)))
    return out


def work(args):
    k, clips, pv = args
    gt = json.load(open(os.path.join(clips, k + '.json')))
    V = load_video(os.path.join(clips, k + '.mp4')).astype(np.float32)
    q = pv['program']
    f = feats(V[rest_idx(q, len(V))].mean(0), np.array(q['color'], np.float32))
    if f is None:
        return None
    g = gt['stroke']
    return dict(key=k, gt=bool(g), gt_w=g['w'] if g else 0, pred=bool(q['stroke']), shadow=bool(gt['shadow']), glow=bool(gt['glow']), **f)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True); ap.add_argument('--pred', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=24)
    a = ap.parse_args()
    P = json.load(open(a.pred))
    with Pool(a.procs) as pool:
        rows = [r for r in pool.imap_unordered(work, [(k, a.clips, P[k]) for k in sorted(P)]) if r]
    json.dump(rows, open(a.out, 'w'), indent=1)
    print(len(rows), 'clips ->', a.out)
