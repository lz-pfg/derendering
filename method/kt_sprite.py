"""Glyph sprites cut from the video instead of rendered from a font file.

Entrance animations end at rest, so the last frame shows every glyph in its exact (possibly unseen) font with its
stroke / shadow / glow. Each glyph's sprite = the rest frame un-mixed against the flat background (alpha from the colour
distance to the background, foreground colour = background + difference / alpha), restricted to the glyph's column cell
(midpoints between the layout's glyph centres). The motion is then re-tracked and re-fitted with these sprites
(kt_fit track -> program search -> verification, input program kept as a candidate); the appearance of the input
program (nearest known font) is kept for the editable output.
"""
import os
import sys
import json
import glob
import time
import argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_app import motion_theta


class SpriteRenderer(K.Renderer):
    def __init__(self, R, frame, pad=12, bgimg=None):
        """R: font renderer of the input program (glyph centres); frame [3,H,W] in 0-1, glyphs at rest.
        bgimg [3,H,W]: background layer to un-mix against (default: the flat border colour)."""
        self.__dict__.update(R.__dict__)
        self.prog = dict(R.prog, glow=None, shadow=None)                  # effects are baked into the sprites
        H, W = frame.shape[1:]
        border = torch.cat([frame[:, :4].reshape(3, -1), frame[:, -4:].reshape(3, -1), frame[:, :, :4].reshape(3, -1), frame[:, :, -4:].reshape(3, -1)], 1)
        bg = border.median(1).values
        self.bg = bg.view(1, 3, 1, 1)
        c = torch.tensor(R.prog['color'], dtype=torch.float32, device=frame.device) / 255.
        base = bg[:, None, None] if bgimg is None else bgimg
        diff = frame - base
        alpha = (diff.norm(dim=0) / (c - bg).norm().clamp(min=0.1)).clamp(0, 1)
        alpha = torch.where(alpha < 0.04, torch.zeros_like(alpha), alpha)      # codec noise on the background
        fg = (base + diff / alpha.clamp(min=0.05)).clamp(0, 1)
        rows = torch.nonzero(alpha.max(1).values > 0.1).flatten()
        y0, y1 = (int(rows.min()), int(rows.max()) + 1) if len(rows) else (0, H)
        X = np.array([cx for cx, _ in R.centres])
        mid = np.concatenate([[-1e9], (X[1:] + X[:-1]) / 2, [1e9]])
        cy = (y0 + y1) / 2
        self.sprites, self.centres = [], []
        for i in range(len(X)):
            a0, a1 = max(0, int(np.floor(mid[i]))), min(W, int(np.ceil(mid[i + 1])))
            a0, a1 = max(a0, int(X[i] - 0.75 * (y1 - y0) - pad)), min(a1, int(X[i] + 0.75 * (y1 - y0) + pad))   # no huge cells at the ends
            r0, r1 = max(0, y0 - pad), min(H, y1 + pad)
            sp = torch.cat([fg[:, r0:r1, a0:a1], alpha[None, r0:r1, a0:a1]], 0)
            self.sprites.append(sp)
            self.centres.append(((a0 + a1) / 2, (r0 + r1) / 2))
        self.N = len(self.sprites)


def run_clip(prog_in, V, dev):
    t0 = time.time()
    T = V.shape[0]
    R = K.Renderer(prog_in, dev)
    if R.N == 0:
        return prog_in, dict(err='no glyphs')
    _, cand0 = motion_theta(prog_in, R.N, T, dev)
    S = SpriteRenderer(R, V[-1])
    with torch.no_grad():
        img_font = K._score(R, V, cand0, T, dev)
        img_in = K._score(S, V, cand0, T, dev)
    th, tl = K.track(S, V)
    best, _ = K.verify(S, V, K.fit_program(th) + [dict(cand0, c=list(cand0['c']), from_prev=True)])
    info = dict(img_font=img_font, img_sprite_in=img_in, img_sprite_out=best['img'], from_prev=bool(best.get('from_prev')),
                easing=best['easing'], stagger=best['stagger'], dur=best['dur'], sec=time.time() - t0)
    return K.to_program(prog_in, best), info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clips', required=True)
    ap.add_argument('--inp', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    ap.add_argument('--n', type=int, default=None)
    a = ap.parse_args()
    dev = torch.device('cuda')
    inp = json.load(open(a.inp))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))[:a.n]):
        key = os.path.splitext(os.path.basename(c))[0]
        if j % a.nshard != a.shard or key in res or key not in inp:
            continue
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        prog, info = run_clip(inp[key]['program'], V, dev)
        res[key] = dict(raw='', program=prog, sprite=info)
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, f"{info.get('sec', 0):.0f}s", {k: info.get(k) for k in ('img_font', 'img_sprite_in', 'img_sprite_out')}, flush=True)


if __name__ == '__main__':
    main()
