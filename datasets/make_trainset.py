"""Same generator as datasets/make_testset.py, different seeds, parallel."""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import sample_program, render
from textgen import random_text


def make(args):
    out, seed, i = args
    dst = os.path.join(out, f'clip_{i:05d}')
    if os.path.exists(dst + '.json'):
        return
    rng = np.random.default_rng([seed, i])
    t = random_text(rng)
    t = [t, t.lower(), t.title()][int(rng.integers(3))]
    prog = sample_program(rng, t)
    fr = render(prog)
    H, W = fr.shape[1:3]
    vw = cv2.VideoWriter(dst + '.mp4', cv2.VideoWriter_fourcc(*'mp4v'), prog['fps'], (W, H))
    for f in fr:
        vw.write(f[..., ::-1])
    vw.release()
    json.dump(prog, open(dst + '.json', 'w'))       # render() applied fit_size, so the json holds the rendered size


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=48)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs) as p:
        for k, _ in enumerate(p.imap_unordered(make, [(a.out, a.seed, i) for i in range(a.n)], chunksize=16)):
            if k % 2000 == 0:
                print(k, flush=True)
    print('done', a.n)
