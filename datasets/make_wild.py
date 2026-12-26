"""What real screen recordings of web / UI text animations have and the other sets do not -
fonts outside the 17 training fonts (41 Google Fonts, OFL), Chromium rendering, H.264 (libx264, CRF 20-30, yuv420p).
--mode prog   : programs from the training distribution (ground-truth motion metrics possible)
--mode preset : real animate.css entrance presets per glyph (scored by re-render / retarget only)"""
import os, sys, json, glob, argparse
from multiprocessing import Pool
import numpy as np, imageio_ffmpeg
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import sample_program, fit_size
from kt_css import render_css, PRESETS
from textgen import random_text

FONTS = os.environ.get('KT_WILD_FONTS', 'fonts_unseen')                  # fonts_unseen2: second, font-disjoint pool
UNSEEN = sorted(os.path.basename(f) for f in glob.glob(os.path.join(HERE, '..', 'data', FONTS, '*.ttf')))
SEED = int(os.environ.get('KT_WILD_SEED', 0))                             # 0: the original seed families 6061 / 7071


def make(args):
    out, mode, i = args
    dst = os.path.join(out, f'clip_{i:03d}')
    if os.path.exists(dst + '.json'):
        return
    rng = np.random.default_rng([SEED or 6061, i] if mode == 'prog' else [SEED + 1 if SEED else 7071, i])
    t = random_text(rng)
    t = [t, t.lower(), t.title()][int(rng.integers(3))]
    prog = sample_program(rng, t)
    prog['font'] = f'../{FONTS}/' + str(rng.choice(UNSEEN))          # resolved against data/fonts by both renderers
    prog = fit_size(prog)
    if mode == 'preset':
        dur = int(rng.integers(12, 31))
        n = sum(c != ' ' for c in t)
        prog['anim'] = dict(preset=str(rng.choice(PRESETS)), dur=dur, stagger=int(min(rng.integers(0, 6), (46 - dur) // max(n - 1, 1))),
                            easing=None, tracks={})
    crf = int(rng.integers(20, 31))
    fr = render_css(prog)
    H, W = fr.shape[1:3]
    w = imageio_ffmpeg.write_frames(dst + '.mp4', (W, H), fps=prog['fps'], codec='libx264', quality=None, macro_block_size=1,
                                    output_params=['-crf', str(crf), '-pix_fmt', 'yuv420p', '-preset', 'medium'])
    w.send(None)
    for f in fr:
        w.send(np.ascontiguousarray(f))
    w.close()
    json.dump(dict(prog, renderer='chromium', codec=dict(name='libx264', crf=crf)), open(dst + '.json', 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--start', type=int, default=0, help='first clip index (clips start..n-1; disjoint dev sets)')
    ap.add_argument('--mode', choices=['prog', 'preset'], required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--procs', type=int, default=12)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs) as p:
        list(p.imap_unordered(make, [(a.out, a.mode, i) for i in range(a.start, a.n)]))
    print('done', a.n, len(UNSEEN), 'fonts')
