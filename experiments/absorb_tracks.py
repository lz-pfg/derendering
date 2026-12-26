"""The tracks of every condition of experiments/absorb_law.py, saved for offline estimators. Same clips, jitter draws
and layout errors as experiments/absorb_law.py (validation programs, PIL + mp4v, size + delta); no program fit.
-> outputs/crit2/tracks/<clip>_J<J>_d<delta>.pt  {th [T,N,5], true starts}
python experiments/absorb_tracks.py <n_clips> [--shard i --nshard n]"""
import os, sys, json, copy, glob, argparse
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import render
from absorb_law import DELTAS, JS
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)

OUT = os.path.join(ROOT, 'outputs', 'crit2', 'tracks')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('n', type=int)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--reverse', type=int, default=0, help='1: last clips first (a helper that meets the shards in the middle)')
    a = ap.parse_args()
    dev = torch.device('cuda'); os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'kt_val', 'clip_*.json')))
    files = [f for f in files if sum(c != ' ' for c in json.load(open(f))['text']) >= 4][:a.n]
    tmp = f'{KT_TMP}/absorb_tracks_{os.uname().nodename}_{os.getpid()}.mp4'
    for j, fpath in (reversed(list(enumerate(files))) if a.reverse else enumerate(files)):
        key = os.path.basename(fpath)[:-5]
        if j % a.nshard != a.shard:
            continue
        g0 = json.load(open(fpath)); g0.pop('renderer', None); g0.pop('codec', None)
        n = sum(c != ' ' for c in g0['text'])
        for J in JS:
            if all(os.path.exists(os.path.join(OUT, f'{key}_J{J}_d{dl}.pt')) for dl in DELTAS):
                continue
            rng = np.random.default_rng(1000 * j + J)
            g = copy.deepcopy(g0); an = g['anim']
            true = [i * an['stagger'] + (int(rng.integers(-J, J + 1)) if J else 0) for i in range(n)]
            if J:
                an['delays'] = true
            fr = render(copy.deepcopy(g))
            vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), g['fps'], (fr.shape[2], fr.shape[1]))
            for f in fr:
                vw.write(np.ascontiguousarray(f[..., ::-1]))
            vw.release()
            V = torch.tensor(K.load_video(tmp), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
            for dl in DELTAS:
                app = {k: g[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}; app['size'] = g['size'] + dl
                th, _ = K.track(K.Renderer(app, dev), V)
                torch.save(dict(th=th.cpu(), true=true, stagger=an['stagger']), os.path.join(OUT, f'{key}_J{J}_d{dl}.pt'))
                print(key, J, dl, flush=True)


if __name__ == '__main__':
    main()
