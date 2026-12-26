"""Where is the real-set re-render error of F? Per clip, the F program rendered by Chromium (as evaluation/eval_real.py),
plus its text alpha (renders over black and white), against the clean frames:
 - error share by region: text (pixels the text units change, clean vs plate), decorations (plate pixels that are not plain
   background), plain background
 - error share by time: rest frames (last 6: appearance only) vs moving frames
 - PSNR of F as scored, and of the hybrid F text composited over the TRUE background plate (oracle background layer)
python experiments/residual_split.py <out.json> <clips dir> <F json>   (KT_PROCS)"""
import os, sys, json, copy
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
os.environ['KT_RENDERER'] = 'css'
from eval_premise import sanitize, psnr, render
from eval_real import BASE
D = None


def row(args):
    k, pr = args
    clean = np.load(os.path.join(D, k + '.npz'))['frames'].astype(np.float32)
    plate = np.load(os.path.join(D, k.replace('clip', 'plate') + '.npz'))['frames'].astype(np.float32)
    p = sanitize((pr or {}).get('program') or {}, BASE)
    fr = render(copy.deepcopy(p)).astype(np.float32)
    rb = render(dict(copy.deepcopy(p), bg=[0, 0, 0])).astype(np.float32)
    rw = render(dict(copy.deepcopy(p), bg=[255, 255, 255])).astype(np.float32)
    a = np.clip(1 - (rw - rb).mean(-1, keepdims=True) / 255., 0, 1)
    hyb = np.clip(rb + (1 - a) * plate, 0, 255)
    bg = np.median(np.concatenate([clean[-1, :4].reshape(-1, 3), clean[-1, -4:].reshape(-1, 3)]), 0)
    txt = (np.abs(plate - clean).max(-1) > 24).any(0)
    deco = (np.abs(plate - bg).max(-1) > 24).any(0) & ~txt
    e = ((fr - clean) ** 2).mean(-1)                                       # [T,H,W]
    tot = e.sum()
    rest = e[-6:].mean(0).sum() * len(e)                                   # rest-frame error rate over all frames
    return dict(key=k, psnr=psnr(clean, fr), psnr_hybrid=psnr(clean, hyb), psnr_rest=psnr(clean[-6:], fr[-6:]),
                psnr_rest_hybrid=psnr(clean[-6:], hyb[-6:]),
                share_text=float(e[:, txt].sum() / tot), share_deco=float(e[:, deco].sum() / tot),
                share_plain=float(e[:, ~txt & ~deco].sum() / tot), share_rest_level=float(min(rest / tot, 1.0)),
                area_text=float(txt.mean()), area_deco=float(deco.mean()))


if __name__ == '__main__':
    out, D, fj = sys.argv[1:4]
    P = json.load(open(fj))
    keys = sorted(f[:-4] for f in os.listdir(D) if f.startswith('clip_') and f.endswith('.npz'))
    with Pool(int(os.environ.get('KT_PROCS', 8))) as pool:
        R = list(pool.imap(row, [(k, P.get(k)) for k in keys]))
    med = lambda f: float(np.median([r[f] for r in R])); mean = lambda f: float(np.mean([r[f] for r in R]))
    s = dict(n=len(R), psnr=med('psnr'), psnr_hybrid=med('psnr_hybrid'), psnr_rest=med('psnr_rest'), psnr_rest_hybrid=med('psnr_rest_hybrid'),
             share_text=mean('share_text'), share_deco=mean('share_deco'), share_plain=mean('share_plain'),
             share_rest_level=mean('share_rest_level'), area_text=mean('area_text'), area_deco=mean('area_deco'),
             hybrid_gain=float(np.median([r['psnr_hybrid'] - r['psnr'] for r in R])))
    json.dump(dict(summary=s, rows=R), open(out, 'w'), indent=1)
    print(os.path.basename(D), {k: round(v, 3) for k, v in s.items()})
