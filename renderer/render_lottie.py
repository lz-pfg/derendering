"""Render a Lottie JSON to RGB frames with rlottie (after normalising header fields to ints)."""
import json
import numpy as np
from rlottie_python import LottieAnimation


def load(path):
    d = json.load(open(path))
    for k in ('w', 'h', 'ip', 'op'):
        if k in d:
            d[k] = int(round(float(d[k])))
    def fix_layers(layers):
        for L in layers:
            for k in ('ip', 'op', 'st', 'ind'):
                if k in L and isinstance(L[k], float):
                    L[k] = int(round(L[k])) if k == 'ind' else L[k]
    fix_layers(d.get('layers', []))
    return d


def render_frames(path, n=None, bg=(0, 0, 0)):
    d = load(path)
    s = json.dumps(d)
    anim = LottieAnimation.from_data(s)
    total = anim.lottie_animation_get_totalframe()
    W, H = anim.lottie_animation_get_size()
    if total <= 0 or W <= 0:
        return None
    idx = range(total) if n is None else np.linspace(0, total - 1, n).round().astype(int)
    out = []
    for f in idx:
        im = np.asarray(anim.render_pillow_frame(frame_num=int(f)).convert('RGBA')).astype(np.float32) / 255.
        rgb = im[..., :3] * im[..., 3:] + np.array(bg, np.float32)[None, None] / 255. * (1 - im[..., 3:])
        out.append((rgb * 255).astype(np.uint8))
    return np.stack(out)
