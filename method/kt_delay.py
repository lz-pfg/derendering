"""Per-glyph start times as a last stage on a finished program (appearance fixed): the motion is re-tracked with glyph sprites
cut from the rest frame and with the font (as kt_app --sprite_track 2), the program search runs with or without
kt_fit.fit_delays, the verification picks by re-render error; the input program stays a candidate.
  --mode uniform   : no start times (control: re-track + search only)
  --mode track     : start times from the tracks (alternating exact steps, BIC gate), no image refinement
  --mode track_geo : same, position / scale / rotation tracks only (opacity left out: real opacity and motion need not share timing)
  --mode img       : start times also refined on the re-render error (kt_fit.refine_delays_img)
  --mode onset     : uniform stagger kept; one common onset shift and the duration refined on the re-render error
  --plate 1        : hybrid: the program's text over the clip's true background layer (plate_XXX.npz), sprites un-mixed against it
python method/kt_delay.py --clips data/kt_real_lf --inp outputs/fitF_real_lf.json --fonts outputs/fontJ_real_lf.json --mode track_geo --out ..."""
import os, sys, json, glob, time, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
import kt_app as A
from kt_sprite import SpriteRenderer


def run_clip(prog, V, dev, font_ok, plate=None):
    t0 = time.time()
    A.kt_render.VARIATION = prog.get('variation', A.VAR0)
    R = K.Renderer(prog, dev)
    if R.N == 0:
        return prog, dict(err='no glyphs')
    T = V.shape[0]
    _, cand0 = A.motion_theta(prog, R.N, T, dev)
    if plate is not None:                                   # hybrid: text program over a per-frame background layer
        R.plate = plate
    S = SpriteRenderer(R, V[-1], bgimg=None if plate is None else plate[-1])
    cands = K.fit_program(K.track(S, V)[0]) + (K.fit_program(K.track(R, V)[0]) if font_ok else [])
    best, cands = K.verify(R if font_ok else S, V, cands + [dict(cand0, c=list(cand0['c']), from_prev=True)])
    info = dict(easing=best['easing'], stagger=best['stagger'], dur=best['dur'], delays=best.get('delays'), img=best['img'],
                from_prev=bool(best.get('from_prev')), n_delay_cands=sum(bool(c.get('delay')) for c in cands), sec=time.time() - t0)
    return K.to_program(prog, best), info


def main():
    ap = argparse.ArgumentParser()
    for k in ('clips', 'inp', 'out', 'fonts'):
        ap.add_argument('--' + k, required=True)
    ap.add_argument('--mode', default='track_geo', choices=['uniform', 'track', 'track_geo', 'img', 'onset'])
    ap.add_argument('--font_conf', type=float, default=0.5, help='verify with the font only when its retrieval error is below this')
    ap.add_argument('--plate', type=int, default=0, help='1: background layer = the true plate (clips/plate_XXX.npz, oracle)')
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    K.DELAY, K.DELAY_ALPHA, K.DELAY_IMG = a.mode != 'uniform', a.mode in ('track', 'img'), a.mode in ('img', 'onset')
    K.DELAY_TRACK, K.DELAY_GLYPH = a.mode != 'onset', a.mode != 'onset'
    dev = torch.device('cuda')
    inp, fj = json.load(open(a.inp)), json.load(open(a.fonts))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res or key not in inp:
            continue
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        fc = (fj.get(key, {}).get('font_id') or {}).get('cands')
        pl = None
        if a.plate:
            pl = torch.tensor(np.load(os.path.join(a.clips, key.replace('clip', 'plate') + '.npz'))['frames'], dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        prog, info = run_clip(inp[key]['program'], V, dev, bool(fc) and fc[0][3] < a.font_conf, pl)
        res[key] = dict(raw='', program=prog, delay_stage=info)
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, f"{info.get('sec', 0):.0f}s", {k: info.get(k) for k in ('dur', 'delays', 'img', 'from_prev')}, flush=True)


if __name__ == '__main__':
    main()
