"""Real kinetic typography from LottieFiles (data/lottie_real, downloaded by datasets/lottiefiles_collect.py).
Two routes per file:
 (A) AE text layers driven by text animators (ty 5 + t.a) -> listed in textanim.json (need the lottie-web renderer)
 (B) everything else -> per-unit glyph-row test of datasets/mmlottie_stage2.work (rlottie): animated units = glyph boxes in a row
     that dominate the moving ink -> stage2.json (+ resumable)
python datasets/lottiefiles_stage2.py [--procs 8]"""
import os, sys, json, glob, argparse
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import mmlottie_stage2 as s2
D = os.path.join(HERE, '..', 'data', 'lottie_real')
s2.D = os.path.join(D, 'json')
from lottiefiles_collect import text_stats


def route(p):
    try:
        st = text_stats(json.load(open(p)))
    except Exception as e:
        return os.path.basename(p)[:-5], dict(err=str(e)[:100])
    return os.path.basename(p)[:-5], st


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=8); a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(D, 'json', '*.json')))
    with Pool(a.procs) as p:
        R = dict(p.map(route, files))
    A = {k: v for k, v in R.items() if v.get('n_anim')}
    json.dump(A, open(os.path.join(D, 'textanim.json'), 'w'), indent=1)
    sp = os.path.join(D, 'stage2.json'); S = json.load(open(sp)) if os.path.exists(sp) else {}
    todo = [k for k, v in R.items() if k not in A and k not in S and 'err' not in v]
    with Pool(a.procs) as p:
        for i, (k, r) in enumerate(p.imap_unordered(s2.work, todo)):
            S[k] = r
            if i % 25 == 0:
                json.dump(S, open(sp, 'w'))
    json.dump(S, open(sp, 'w'))
    print(len(R), 'files |', len(A), 'with text animators |', len(S), 'unit-scored, pass', sum(v.get('ok', False) for v in S.values()),
          '| crashed', sum('why' in v and v['why'] != 'few units' for v in S.values()))
