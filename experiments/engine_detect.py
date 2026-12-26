"""Engine detection + engine-side layout: for each clip the program's size / letter spacing is re-chosen on the rest frame
(+-2 grid) once with the PIL proxy and once with Chromium; the engine with the lower rest error is the detected one.
Reports detection accuracy and size / letter-spacing accuracy before and after the Chromium re-choice.
python engine_detect.py <clips> <pred.json> <true engine: pil|css> [procs]"""
import os, sys, json, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]


def work(a):
    import kt_app as A, kt_fit as K
    clip, v = a
    g = json.load(open(clip + '.json'))
    V = torch.tensor(K.load_video(clip + '.mp4'), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    p = v['program']
    target = V[A.rest_frames(p, V.shape[0])].mean(0)
    out = {}
    for eng in ('pil', 'css'):
        q, e = A.refine_layout(p, target, V.device, engine=eng)
        out[eng] = (e, q['size'], q['letter_spacing'])
    return dict(clip=os.path.basename(clip), pil=out['pil'], css=out['css'], size0=p['size'], ls0=p['letter_spacing'], size=g['size'], ls=g['letter_spacing'])


if __name__ == '__main__':
    clips, pred, true = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 10) as p:
        R = p.map(work, [(os.path.join(clips, k), v) for k, v in sorted(pred.items())])
    pick = ['pil' if r['pil'][0] < r['css'][0] else 'css' for r in R]
    print(f"n {len(R)} true engine {true}: detected right {np.mean([x == true for x in pick]):.3f} | error ratio true/other median {np.median([r[true][0] / r['css' if true == 'pil' else 'pil'][0] for r in R]):.2f}")
    print(f"size exact: before {np.mean([r['size0'] == r['size'] for r in R]):.3f} -> after {true} re-choice {np.mean([r[true][1] == r['size'] for r in R]):.3f}"
          f" | spacing exact: {np.mean([r['ls0'] == r['ls'] for r in R]):.3f} -> {np.mean([r[true][2] == r['ls'] for r in R]):.3f}")
