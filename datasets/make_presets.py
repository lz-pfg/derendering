"""Real animate.css entrance presets (multi-keyframe curves, 3D flips, skew, custom
transform origins) applied per glyph with a stagger, rendered by Chromium. Outside the program space of both the
fine-tuned VLM and the method, so it measures how well a de-rendered program reproduces / retargets real animations."""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import sample_program, fit_size
from kt_css import render_css, PRESETS
from textgen import random_text


def make(args):
    out, i = args
    dst = os.path.join(out, f'clip_{i:03d}')
    if os.path.exists(dst + '.json'):
        return
    rng = np.random.default_rng([5051, i])
    t = random_text(rng)
    t = [t, t.lower(), t.title()][int(rng.integers(3))]
    prog = fit_size(sample_program(rng, t))
    dur = int(rng.integers(12, 31))
    n = sum(c != ' ' for c in t)
    prog['anim'] = dict(preset=str(rng.choice(PRESETS)), dur=dur, stagger=int(min(rng.integers(0, 6), (46 - dur) // max(n - 1, 1))),
                        easing=None, tracks={})
    fr = render_css(prog)
    H, W = fr.shape[1:3]
    vw = cv2.VideoWriter(dst + '.mp4', cv2.VideoWriter_fourcc(*'mp4v'), prog['fps'], (W, H))
    for f in fr:
        vw.write(f[..., ::-1])
    vw.release()
    json.dump(dict(prog, renderer='chromium-animate.css'), open(dst + '.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=200)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs) as p:
        list(p.imap_unordered(make, [(a.out, i) for i in range(a.n)]))
    print('done', a.n)
