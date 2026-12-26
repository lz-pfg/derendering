"""Is a missed shadow / glow a search problem or a parameter problem? For each clip: the output program, and the same
program with the TRUE effect structure + parameters (stroke / shadow / glow from the ground truth; motion, layout and
colours stay predicted), both rendered by Chromium, encoded at their rate-matched CRF and compared with the video.
python fx_oracle.py <clips> <pred.json> [procs]"""
import os, sys, json, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)


def work(a):
    import kt_app as A, kt_fit as K
    clip, v = a
    g = json.load(open(clip + '.json'))
    V = torch.tensor(K.load_video(clip + '.mp4'), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    A.VSIZE = os.path.getsize(clip + '.mp4')
    codec = ('avc1', g['fps'])
    out = {}
    for name, p in (('out', v['program']), ('true_fx', dict(v['program'], stroke=g['stroke'], shadow=g['shadow'], glow=g['glow']))):
        x = A.engine_render(p, V.device)
        crf = A.rate_crf(x, codec)
        out[name] = (A.codec_err(x, V, (codec[0], codec[1], crf)), crf, float(((x[-1] - V[-1]) ** 2).mean()))
    same = all((v['program'][k] is None) == (g[k] is None) for k in ('stroke', 'shadow', 'glow'))
    return os.path.basename(clip), same, out


if __name__ == '__main__':
    clips, pred = sys.argv[1], json.load(open(sys.argv[2]))
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 8) as p:
        R = p.map(work, [(os.path.join(clips, k), v) for k, v in sorted(pred.items())])
    for same in (True, False):
        S = [r for r in R if r[1] == same]
        ratio = np.array([r[2]['true_fx'][0] / r[2]['out'][0] for r in S])
        rest = np.array([r[2]['true_fx'][2] / r[2]['out'][2] for r in S])
        print(f"structure {'right' if same else 'WRONG'} n={len(S)}: err(true effects)/err(output) median {np.median(ratio):.2f}, true effects better on {np.mean(ratio < 1):.2f}"
              f" | rest frame, no codec: median {np.median(rest):.2f}, better on {np.mean(rest < 1):.2f}")
    json.dump(R, open(os.path.join(KT_TMP, 'fx_oracle.json'), 'w'))
