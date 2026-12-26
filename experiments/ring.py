"""Can an outline be decided from the colour ring just outside the fill, instead of whole-image pixel error?
Per clip (wild dev sets, ground truth known), with the method's output program and detected engine:
  A  = fill-only rest render (white on black, no effects) -> fill alpha; d = distance (px) outside the fill
  N  = rest render of the output program WITHOUT its outline (shadow / glow / colours kept)
  Vr = mean of the video's rest frames
Ring features in bands d in (0.5,1.5], (1.5,2.5], (2.5,3.5] and a far band (4,8]: colour of the video vs the no-outline model,
per direction around the glyphs (an outline is on every side, a shadow on one, a mis-sized glyph is uneven).
python experiments/ring.py --clips data/kt_wild_dev2 --pred outputs/dev/Y9.json --ft outputs/fontB_wilddev2.json --out results/ring_dev2.json"""
import os, sys, json, copy, argparse
os.environ.setdefault('KT_VARIATION', 'browser')
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_render
from kt_fit import load_video

A_ = {}


def rest(prog):
    return dict(copy.deepcopy(prog), T=1, anim=dict(stagger=0, dur=1, easing='linear', tracks={}))


def draw(prog, engine):
    if engine == 'css':
        from kt_css import render_css
        return render_css(prog)[0].astype(np.float32)
    return kt_render.render(prog)[0].astype(np.float32)


def rest_idx(prog, T, kmin=4):
    n, a = sum(c != ' ' for c in prog['text']), prog['anim']
    return list(range(min(max(int(np.ceil((n - 1) * a['stagger'] + a['dur'])), 0), T - kmin), T))


def feats(Vr, prog, engine):
    p = rest(prog)
    A = draw(dict(p, color=[255, 255, 255], bg=[0, 0, 0], stroke=None, shadow=None, glow=None), engine)[..., 0] / 255.
    N = draw(dict(p, stroke=None), engine)
    inside = (A >= 0.5).astype(np.uint8)
    d, lab = cv2.distanceTransformWithLabels(1 - inside, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    idx = np.zeros(lab.max() + 1, int); m = (1 - inside) == 0           # direction to the nearest fill pixel
    idx[lab[m]] = np.arange(m.sum())
    yy, xx = np.mgrid[:A.shape[0], :A.shape[1]]
    ny, nx = np.nonzero(m)
    j = idx[lab]; ang = np.arctan2(yy - ny[j], xx - nx[j])
    bins = ((ang + np.pi) / (2 * np.pi) * 8).astype(int) % 8
    r = np.linalg.norm(Vr - N, axis=-1)                # colour residual vs the no-outline model
    lum = lambda x: x @ np.array([.299, .587, .114])
    dl = lum(Vr) - lum(N)
    bg = np.median(np.concatenate([Vr[:3].reshape(-1, 3), Vr[-3:].reshape(-1, 3)]), 0)
    out = dict(engine=engine)
    for k, (lo, hi) in enumerate(((0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (4, 8))):
        B = (d > lo) & (d <= hi)
        if B.sum() < 20:
            return None
        per = [np.median(r[B & (bins == b)]) for b in range(8) if (B & (bins == b)).sum() >= 5]
        C = np.median(Vr[B], 0)
        out[f'b{k}'] = dict(res=float(np.median(r[B])), res_mean=float(r[B].mean()), dlum=float(np.median(dl[B])),
                            dir_min=float(min(per)), dir_max=float(max(per)), dir_n=len(per),
                            c_bg=float(np.linalg.norm(C - bg)), spread=float(np.median(np.linalg.norm(Vr[B] - C, axis=-1))),
                            n_bg=float(np.linalg.norm(np.median(N[B], 0) - bg)))
    return out


def work(args):
    k, clips, pv, fv = args
    gt = json.load(open(os.path.join(clips, k + '.json')))
    V = load_video(os.path.join(clips, k + '.mp4')).astype(np.float32)
    q = pv['program']; eng = (pv.get('app', {}).get('engine') or {}).get('pick', 'css')
    Vr = V[rest_idx(q, len(V))].mean(0)
    f = feats(Vr, q, eng)
    if f is None:
        return None
    g = gt['stroke']
    return dict(key=k, gt=bool(g), gt_w=g['w'] if g else 0, gt_cbg=float(np.linalg.norm(np.array(g['color'], float) - gt['bg'])) if g else None,
                pred=bool(q['stroke']), pred_w=q['stroke']['w'] if q['stroke'] else 0,
                pred_cbg=float(np.linalg.norm(np.array(q['stroke']['color'], float) - q['bg'])) if q['stroke'] else None,
                ft=bool(fv['program']['stroke']), shadow=bool(gt['shadow']), glow=bool(gt['glow']), **f)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True); ap.add_argument('--pred', required=True); ap.add_argument('--ft', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--procs', type=int, default=16)
    a = ap.parse_args()
    P, Fi = json.load(open(a.pred)), json.load(open(a.ft))
    with Pool(a.procs) as pool:
        rows = [r for r in pool.imap_unordered(work, [(k, a.clips, P[k], Fi[k]) for k in sorted(P)]) if r]
    json.dump(rows, open(a.out, 'w'), indent=1)
    print(len(rows), 'clips ->', a.out)
