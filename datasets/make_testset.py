"""N synthetic kinetic-typography clips (mp4) + exact ground-truth programs (json)."""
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
rng = np.random.default_rng(2027)
for i in range(a.n):
    t = random_text(rng)
    t = [t, t.lower(), t.title()][int(rng.integers(3))]
    prog = sample_program(rng, t)
    fr = render(prog)
    H, W = fr.shape[1:3]
    vw = cv2.VideoWriter(os.path.join(a.out, f'clip_{i:03d}.mp4'), cv2.VideoWriter_fourcc(*'mp4v'), prog['fps'], (W, H))
    for f in fr:
        vw.write(f[..., ::-1])
    vw.release()
    json.dump(prog, open(os.path.join(a.out, f'clip_{i:03d}.json'), 'w'), indent=1)
print('done', a.n)
