"""Score the released motion-vectorization pipeline (Zhang et al. 2023; default config) on known-font test clips: its
reconstruction (outputs/recon, one frame per frame its preprocessing kept; a skipped frame repeats the previous one, as the
preprocessing drops only frames that do not change) against the clean ground-truth render, PSNR over all 48 frames like our
'full' metric; next to our final program on the same clips (outputs/eval_fitF_ft.json). Retargeting is not possible: the program
transformation API is not released.
python baselines/mvec_score.py -> outputs/cvmfix/mvec_summary.json"""
import os, sys, json, glob
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_render
OUT = os.path.join(R, 'third_party', 'MotionVectorization', 'motion_vectorization', 'outputs')


def psnr(a, b):
    m = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float(10 * np.log10(255.0 ** 2 / max(m, 1e-10)))


def main():
    ours = {r['key']: r for r in (lambda e: e['rows'].get('vlm', e['rows']) if isinstance(e['rows'], dict) else e['rows'])(json.load(open(os.path.join(R, 'outputs', 'eval_fitF_ft.json'))))}
    res = {}
    for d in sorted(glob.glob(os.path.join(OUT, 'kt_*_None'))):
        i = os.path.basename(d).split('_')[1]; k = f'clip_{i}'
        rec = sorted(glob.glob(os.path.join(d, 'outputs', 'recon', '*.png')))
        if not os.path.exists(os.path.join(d, 'motion_file.json')) or not rec:
            continue
        g = json.load(open(os.path.join(R, 'data', 'kt_test', k + '.json'))); g.pop('codec', None); g.pop('renderer', None)
        gt = kt_render.render(g)                                            # [T,H,W,3] RGB uint8, clean
        frames = {int(os.path.basename(f)[:3]) - 1: cv2.imread(f)[..., ::-1] for f in rec}
        T = gt.shape[0]; cur = None; out = []
        for t in range(T):
            cur = frames.get(t, cur)
            out.append(cur if cur is not None else frames[min(frames)])
        out = np.stack(out)
        if out.shape[1:3] != gt.shape[1:3]:
            out = np.stack([cv2.resize(f, (gt.shape[2], gt.shape[1]), interpolation=cv2.INTER_AREA) for f in out])
        res[k] = dict(psnr=psnr(out, gt), frames_kept=len(frames), ours=ours[k]['psnr'] if k in ours else None,
                      n_motion=len(json.load(open(os.path.join(d, 'motion_file.json')))))
    p = np.array([v['psnr'] for v in res.values()]); o = np.array([v['ours'] for v in res.values()])
    S = dict(n=len(res), mvec_median=float(np.median(p)), ours_median=float(np.median(o)), mvec_mean=float(p.mean()), ours_mean=float(o.mean()),
             ours_better=float(np.mean(o > p)), clips=res)
    json.dump(S, open(os.path.join(R, 'outputs', 'cvmfix', 'mvec_summary.json'), 'w'), indent=1)
    print(json.dumps({k: v for k, v in S.items() if k != 'clips'}, indent=1))
    for k, v in res.items():
        print(k, f"mvec {v['psnr']:.1f} ours {v['ours']:.1f} kept {v['frames_kept']} layers {v['n_motion']}")


if __name__ == '__main__':
    main()
