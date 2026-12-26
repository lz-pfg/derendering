"""Same generator and appearance as datasets/make_testset.py, but motion parameters outside the
training ranges (dur 24-40 vs 6-23; |dx| 80-130 vs 20-80; |dy| 60-90 vs 20-60; scale0 3-5 vs 1.5-3; |rot0| 180-360 vs
0-180). Stagger is clipped so the last glyph still lands inside the 48 frames."""
import os, sys, json, argparse
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import sample_program, render
from textgen import random_text

ap = argparse.ArgumentParser()
ap.add_argument('--n', type=int, default=200)
ap.add_argument('--out', required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rng = np.random.default_rng(4041)
for i in range(a.n):
    t = random_text(rng)
    t = [t, t.lower(), t.title()][int(rng.integers(3))]
    prog = sample_program(rng, t)
    tr, an = prog['anim']['tracks'], prog['anim']
    sg = lambda: float(rng.choice([-1, 1]))
    if 'dx' in tr: tr['dx'] = sg() * float(rng.uniform(80, 130))
    if 'dy' in tr: tr['dy'] = sg() * float(rng.uniform(60, 90))
    if 'scale0' in tr and tr['scale0'] > 1: tr['scale0'] = float(rng.uniform(3, 5))
    if 'rot0' in tr: tr['rot0'] = sg() * float(rng.uniform(180, 360))
    an['dur'] = int(rng.integers(24, 41))
    n = sum(c != ' ' for c in t)
    an['stagger'] = int(min(an['stagger'], (46 - an['dur']) // max(n - 1, 1)))
    fr = render(prog)
    H, W = fr.shape[1:3]
    vw = cv2.VideoWriter(os.path.join(a.out, f'clip_{i:03d}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), prog['fps'], (W, H))
    for f in fr:
        vw.write(f[..., ::-1])
    vw.release()
    json.dump(prog, open(os.path.join(a.out, f'clip_{i:03d}.json'), 'w'), indent=1)
print('done', a.n)
