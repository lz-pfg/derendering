"""H.264 quality from the bitrate: the predicted program is rendered (Chromium) and encoded with libx264 at each CRF; the
CRF whose file size is closest (log) to the video file's size is the estimate. Compared with the true CRF of the wild
clips. python crf_rate.py <clips_dir> <pred.json> [procs]"""
import os, sys, json, numpy as np
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import imageio_ffmpeg
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)
TMP = os.path.join(KT_TMP, 'crf_rate')
CRFS = list(range(14, 40, 2))


def size_at(fr, fps, crf, path):
    w = imageio_ffmpeg.write_frames(path, (fr.shape[2], fr.shape[1]), fps=fps, codec='libx264', quality=None, macro_block_size=1,
                                    output_params=['-crf', str(crf), '-pix_fmt', 'yuv420p', '-preset', 'medium'])
    w.send(None)
    for f in fr:
        w.send(np.ascontiguousarray(f))
    w.close()
    return os.path.getsize(path)


def work(a):
    from kt_css import render_css
    clip, prog = a
    os.makedirs(TMP, exist_ok=True)
    g = json.load(open(clip + '.json'))
    fr = render_css(prog)
    path = os.path.join(TMP, f'{os.uname().nodename}_{os.getpid()}.mp4')
    sz = np.array([size_at(fr, g['fps'], c, path) for c in CRFS], float)
    v = os.path.getsize(clip + '.mp4')
    est = float(np.interp(-np.log(v), -np.log(sz), CRFS))          # sizes fall with CRF
    return os.path.basename(clip), g['codec']['crf'], est, v, sz.tolist()


if __name__ == '__main__':
    clips, pred = sys.argv[1], json.load(open(sys.argv[2]))
    jobs = [(os.path.join(clips, k), v['program']) for k, v in sorted(pred.items())]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as p:
        R = p.map(work, jobs)
    t, e = np.array([r[1] for r in R]), np.array([r[2] for r in R])
    print(f'n {len(R)} | est - true: mean {np.mean(e - t):+.2f} median {np.median(e - t):+.2f} abs err mean {np.mean(abs(e - t)):.2f} '
          f'within 2: {np.mean(abs(e - t) <= 2):.2f} | corr {np.corrcoef(t, e)[0, 1]:.3f}')
    json.dump(R, open(os.path.join(TMP, 'last.json'), 'w'))
