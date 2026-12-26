"""Measured colours for a proposer's programs: background = median of the last frame's 4-px border, text colour = median of the
pixels farthest from the background (top 15% by colour distance) in the last frame (glyphs at rest). Replaces the proposer's
bg / color, which follow its training prior (dark background, bright text) and fail on inverted designs.
python proposer/measure_colors.py <clips> <pred.json> <out.json>"""
import os, sys, json, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_fit import load_video

clips, pred, out = sys.argv[1:4]
P = json.load(open(pred)); R = {}
for k, v in P.items():
    f = load_video(os.path.join(clips, k + '.mp4'))[-1].astype(np.float32)
    bg = np.median(np.concatenate([f[:4].reshape(-1, 3), f[-4:].reshape(-1, 3), f[:, :4].reshape(-1, 3), f[:, -4:].reshape(-1, 3)]), 0)
    d = np.linalg.norm(f - bg, axis=-1)
    fg = np.median(f[d >= np.quantile(d, 0.985 if (d > 30).mean() < 0.15 else 0.85)].reshape(-1, 3), 0) if (d > 30).any() else 255 - bg
    pr = copy.deepcopy(v.get('program') or {})
    pr['bg'] = [int(round(x)) for x in bg]; pr['color'] = [int(round(x)) for x in fg]
    R[k] = dict(v, program=pr)
json.dump(R, open(out, 'w'), indent=1)
print(len(R), 'programs ->', out)
