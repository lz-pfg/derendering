"""Designer kinetic typography over REAL footage with known timing. The text layer of every
exact-base LottieFiles clip (data/kt_real_lf; per frame un-mixed from the lottie-web render with and without its letters, same
window / crop / scale) is composited over 48 frames of a DAVIS 2017 sequence (480p, resized to 384 wide, centre 160 rows; moving
camera and objects). The footage is the true per-frame plate; units, starts and rest x are those of the LF clip; the exact
per-letter sprites are the LF ones (background-free). H.264 CRF 23 as the other real sets.
python datasets/make_footage.py [--procs n] -> data/kt_footage/clip_XXX.{mp4,npz,json}, plate_XXX.npz, outputs/crit3/osprites/ft_*"""
import os, sys, json, glob, shutil, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
LF = os.path.join(ROOT, 'data', 'kt_real_lf'); OUT = os.path.join(ROOT, 'data', 'kt_footage'); SPR = os.path.join(ROOT, 'outputs', 'crit3', 'osprites')
DAV = os.path.join(ROOT, 'data', 'davis', 'x', 'DAVIS', 'JPEGImages', '480p'); W, H, T = 384, 160, 48
_R = None


def footage(seq):
    import cv2
    fs = sorted(glob.glob(os.path.join(DAV, seq, '*.jpg')))
    idx = list(range(len(fs))) + list(range(len(fs) - 2, 0, -1))                 # ping-pong if shorter than 48 frames
    out = []
    for t in range(T):
        im = cv2.imread(fs[idx[t % len(idx)]])[..., ::-1]
        im = cv2.resize(im, (W, int(round(im.shape[0] * W / im.shape[1]))), interpolation=cv2.INTER_AREA)
        y0 = (im.shape[0] - H) // 2
        out.append(im[y0:y0 + H])
    return np.stack(out)


def work(args):
    global _R
    i, key, seq = args
    try:
        from render_lottieweb import LW
        from make_real_lf import hide_unit
        from make_plates import unit
        from oracle_timing import unmix
        from kt_app import h264_write
        if _R is None:
            _R = LW()
        g = json.load(open(os.path.join(LF, key + '.json')))
        L = json.load(open(os.path.join(ROOT, 'data', 'lottie_real', 'json', g['lottiefiles_id'] + '.json')))
        s = g['scale']; cx0, cy0, cx1, cy1 = g['crop']; sel = g['window_src']
        X0, Y0 = int(round((cx0 + cx1) / 2 * s - W / 2)), int(round((cy0 + cy1) / 2 * s - H / 2))
        def place(img):
            yi = np.clip(np.arange(Y0, Y0 + H), 0, img.shape[0] - 1); xi = np.clip(np.arange(X0, X0 + W), 0, img.shape[1] - 1)
            return img[yi][:, xi].astype(np.float32)
        M = L
        for u in g['units']:
            M = hide_unit(M, unit(u['u']))
        full = np.stack([place(f) for f in _R.frames(L, sel, s)]); pl = np.stack([place(f) for f in _R.frames(M, sel, s)])
        txt = np.stack([unmix(full[t], pl[t]) for t in range(T)])                   # straight RGBA of the letters per frame
        bgv = footage(seq).astype(np.float32) / 255.
        rgb = txt[..., :3] * txt[..., 3:] + bgv * (1 - txt[..., 3:])
        clean = (rgb * 255).round().astype(np.uint8)
        os.makedirs(OUT, exist_ok=True)
        h264_write(clean, 24, 23, os.path.join(OUT, key + '.mp4'))
        np.savez_compressed(os.path.join(OUT, key + '.npz'), frames=clean)
        np.savez_compressed(os.path.join(OUT, key.replace('clip', 'plate') + '.npz'), frames=(bgv * 255).round().astype(np.uint8))
        json.dump(dict(g, source='lottiefiles+davis', footage=seq, codec=dict(name='libx264', crf=23)), open(os.path.join(OUT, key + '.json'), 'w'))
        shutil.copy(os.path.join(SPR, f'lf_{key}.npz'), os.path.join(SPR, f'ft_{key}.npz'))
        ink = float(txt[-1, ..., 3].sum())
        return key, dict(footage=seq, ink_rest=ink, text_vs_lf=float(np.abs(txt[-1, ..., 3] - 0).mean()))
    except Exception as ex:
        return key, dict(err=str(ex)[:200])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=8); a = ap.parse_args()
    idx = json.load(open(os.path.join(SPR, 'lf_index.json')))
    keys = sorted(k for k, v in idx.items() if v.get('psnr_rest', 0) >= 30)
    seqs = sorted(os.listdir(DAV))
    jobs = [(i, k, seqs[(7 * i) % len(seqs)]) for i, k in enumerate(keys)]       # fixed assignment, spread over the list
    from multiprocessing import Pool
    with Pool(a.procs) as p:
        res = dict(p.imap_unordered(work, jobs))
    json.dump(res, open(os.path.join(OUT, 'index.json'), 'w'), indent=1)
    json.dump({k: idx[k] for k in keys if 'err' not in res.get(k, {'err': 1})}, open(os.path.join(SPR, 'ft_index.json'), 'w'), indent=1)
    print(len(res), 'made', sum('err' not in v for v in res.values()), {k: v for k, v in res.items() if 'err' in v})
