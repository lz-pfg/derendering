"""The first 60 wild program clips (data/kt_wild_prog), re-rendered from their true programs by Chromium
and re-encoded at CRF 35 / 40 / 45 (libx264, yuv420p) -> data/kt_stress_crf<c>/clip_XXX.{mp4,json}. The appearance stage is then
run on these videos with the same upstream inputs (outputs/fontJ_wild_prog.json), with bitrate-matched CRF vs pixel-error CRF.
python datasets/make_stress.py"""
import os
import sys
import json
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
SRC = os.path.join(HERE, '..', 'data', 'kt_wild_prog')


def make(k):
    from kt_css import render_css
    from kt_app import h264_write
    g = json.load(open(os.path.join(SRC, k + '.json')))
    p = {kk: v for kk, v in g.items() if kk not in ('renderer', 'codec')}
    fr = render_css(p)
    for c in (35, 40, 45):
        d = os.path.join(HERE, '..', 'data', f'kt_stress_crf{c}'); os.makedirs(d, exist_ok=True)
        h264_write(fr, g['fps'], c, os.path.join(d, k + '.mp4'))
        json.dump(dict(g, codec=dict(name='libx264', crf=c)), open(os.path.join(d, k + '.json'), 'w'), indent=1)
    return k


if __name__ == '__main__':
    keys = sorted(f[:-5] for f in os.listdir(SRC) if f.endswith('.json'))[:60]
    with Pool(6) as p:
        print(len(p.map(make, keys)))
