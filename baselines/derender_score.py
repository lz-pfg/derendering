"""Score De-rendering Stylized Texts (Shimoda et al. 2021; released model) on our static test images (outputs/cvmfix/static_jpg):
outline and shadow presence (its model has no glow) against the true program, per decision and balanced, plus text detection.
python baselines/derender_score.py -> outputs/cvmfix/derender_summary.json"""
import os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); C = os.path.join(HERE, '..', 'outputs', 'cvmfix')
gt = json.load(open(os.path.join(C, 'static_jpg', 'gt.json')))
P = {}
for f in glob.glob(os.path.join(C, 'derender_s[0-9].json')):
    P.update(json.load(open(f)))
out = dict(n=len(P), detected=float(np.mean([P[k]['blobs'] > 0 for k in P])))
bal = lambda y, p: 0.5 * (np.mean(p[y]) + np.mean(~p[~y]))
for e in ('stroke', 'shadow'):
    y = np.array([gt[k][e] for k in P]); p = np.array([bool(P[k].get(e, False)) for k in P])
    out[e] = dict(acc=float(np.mean(y == p)), bal=float(bal(y, p)), fake=float(np.mean(p[~y])), kept=float(np.mean(p[y])), n_pos=int(y.sum()))
y = np.concatenate([[gt[k][e] for k in P] for e in ('stroke', 'shadow')]); p = np.concatenate([[bool(P[k].get(e, False)) for k in P] for e in ('stroke', 'shadow')])
out['both'] = dict(acc=float(np.mean(y == p)), bal=float(bal(y, p)))
json.dump(out, open(os.path.join(C, 'derender_summary.json'), 'w'), indent=1)
print(json.dumps(out, indent=1))
