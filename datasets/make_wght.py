"""Wild program clips whose (unseen) font is a variable font with a weight axis, re-rendered by Chromium at a
random weight (font-variation-settings 'wght' in [200, 800], clamped to the font's axis) and H.264 CRF 23 -> data/kt_wght.
python datasets/make_wght.py"""
import os, sys, json
import numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
SRC = os.path.join(HERE, '..', 'data', 'kt_wild_prog'); OUT = os.path.join(HERE, '..', 'data', 'kt_wght')


def wrange(path):
    from PIL import ImageFont
    try:
        ax = ImageFont.truetype(path, 40).get_variation_axes()
    except Exception:
        return None
    w = [a for a in ax if a['name'].lower() == b'weight']
    return (w[0]['minimum'], w[0]['maximum']) if w else None


def make(a):
    i, k, wt = a
    from kt_css import render_css
    from kt_app import h264_write
    g = json.load(open(os.path.join(SRC, k + '.json')))
    p = {kk: v for kk, v in g.items() if kk not in ('renderer', 'codec')}
    p['variation'] = f'wght:{wt}'
    os.makedirs(OUT, exist_ok=True)
    h264_write(render_css(p), g['fps'], 23, os.path.join(OUT, f'clip_{i:03d}.mp4'))
    json.dump(dict(p, renderer='chromium', codec=dict(name='libx264', crf=23), source=k), open(os.path.join(OUT, f'clip_{i:03d}.json'), 'w'), indent=1)
    return k


if __name__ == '__main__':
    from kt_render import FONT_DIR
    rng = np.random.default_rng(1211)
    keys = sorted(f[:-5] for f in os.listdir(SRC) if f.endswith('.json'))
    jobs = []
    for k in keys:
        g = json.load(open(os.path.join(SRC, k + '.json')))
        r = wrange(os.path.join(FONT_DIR, g['font']))
        if r and r[1] - r[0] >= 300:
            wt = int(round(np.clip(rng.uniform(200, 800), r[0], r[1]) / 10) * 10)
            jobs.append((len(jobs), k, wt))
    jobs = jobs[:40]
    with Pool(6) as p:
        print(len(p.map(make, jobs)), 'clips')
