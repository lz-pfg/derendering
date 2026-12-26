"""Program-equivalence classes. A predicted animation field is EQUIVALENT to the truth if swapping it into the true program
changes the render less than the clip's own codec noise (PSNR(true render, swapped) >= PSNR(true render, the video)), i.e. no
video can tell them apart. Reports exact and equivalence-aware accuracy per field (easing, stagger, dur) and for the whole anim.
python evaluation/equiv.py <gt_dir> <pred.json> [--css]"""
import os, sys, json, copy, argparse
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from eval_premise import psnr, render, sanitize
from kt_fit import load_video
A = None


def work(k):
    g = json.load(open(os.path.join(A.gt, k + '.json'))); g.pop('renderer', None); g.pop('codec', None)
    q = sanitize((P[k] or {}).get('program') or {}, g); ga, qa = g['anim'], q['anim']
    base = render(copy.deepcopy(g))
    floor = psnr(base, load_video(os.path.join(A.gt, k + '.mp4'))[:len(base)])
    out = dict(key=k, floor=floor)
    for f in ('easing', 'stagger', 'dur'):
        ex = qa[f] == ga[f]
        if ex:
            out[f] = (True, True, 99.0)
            continue
        s = copy.deepcopy(g); s['anim'][f] = qa[f]
        d = psnr(base, render(s))
        out[f] = (False, d >= floor, d)
    s = copy.deepcopy(g); s['anim'] = dict(qa)               # the whole predicted animation on the true appearance
    d = psnr(base, render(s)); out['anim'] = (qa == ga, d >= floor, d)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('gt'); ap.add_argument('pred'); ap.add_argument('--procs', type=int, default=24)
    A = ap.parse_args()
    P = json.load(open(A.pred))
    with Pool(A.procs) as p:
        R = list(p.imap(work, sorted(P)))
    for f in ('easing', 'stagger', 'dur', 'anim'):
        ex = np.mean([r[f][0] for r in R]); eq = np.mean([r[f][0] or r[f][1] for r in R])
        print(f'{f:8s} exact {ex:.3f}  equivalence-aware {eq:.3f}  (wrong but equivalent {np.mean([(not r[f][0]) and r[f][1] for r in R]):.3f})')
    print('codec floor median %.1f dB' % np.median([r['floor'] for r in R]))
    json.dump(R, open(os.path.join(HERE, '..', 'results', f"equiv_{os.path.basename(A.pred)[:-5]}.json"), 'w'))
