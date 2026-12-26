"""Editing animated text with the de-rendered program vs a generative scene-text
editor applied per frame (AnyText, diffusers port, edit mode). Retarget to 'NEW WORD 42' as in the paper; reference = the true
program re-rendered with the new text (Chromium). python baselines/edit_baseline.py <n_clips> <out.json>
[shard nshard] (run with third_party/anytext/venv/bin/python, HF_HOME=third_party/anytext/hf, HF_HUB_OFFLINE=1)"""
import os, sys, json, copy, glob
import numpy as np, torch, cv2
if not hasattr(np, 'int0'):
    np.int0 = np.intp                                                                       # AnyText port uses the removed alias
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
sys.path.insert(0, os.path.join(ROOT, 'third_party', 'anytext', 'src'))
from eval_premise import sanitize, psnr
from kt_css import render_css
from kt_fit import load_video
from PIL import Image, ImageFont

NEW = 'NEW WORD 42'
D = os.path.join(ROOT, 'data', 'kt_wild_prog')


def ink(fr, bg):
    return np.abs(fr[..., :3].astype(int) - np.array(bg)).sum(-1) > 60


def load_pipe():
    from anytext import AnyTextPipeline
    from anytext_controlnet import AnyTextControlNetModel
    cn = AnyTextControlNetModel.from_pretrained('tolgacangoz/anytext-controlnet', torch_dtype=torch.float16, variant='fp16')
    font0 = glob.glob(os.path.join(ROOT, 'data', 'fonts_unseen', '*.ttf'))[0]
    pipe = AnyTextPipeline.from_pretrained('tolgacangoz/anytext', font_path=font0, controlnet=cn, torch_dtype=torch.float16,
                                           variant='fp16', safety_checker=None, requires_safety_checker=False).to('cuda')
    pipe.set_progress_bar_config(disable=True)
    return pipe


def set_font(pipe, path):
    from diffusers.configuration_utils import FrozenDict
    tem = pipe.text_embedding_module
    tem._internal_dict = FrozenDict({**tem._internal_dict, 'font': ImageFont.truetype(path, 60)})


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    sh, ns = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    F = json.load(open(os.path.join(ROOT, 'outputs', 'fitF_wild_prog.json')))
    keys = [k for k in sorted(F) if os.path.exists(os.path.join(D, k + '.json'))][:n]
    keys = [k for i, k in enumerate(keys) if i % ns == sh]
    res = json.load(open(out)) if os.path.exists(out) else {}
    pipe = load_pipe()
    for ci, key in enumerate(keys):
        if key in res:
            continue
        gt = json.load(open(os.path.join(D, key + '.json'))); gt.pop('renderer', None); gt.pop('codec', None)
        V = load_video(os.path.join(D, key + '.mp4'))[..., :3].astype(np.uint8)
        ref = render_css(dict(copy.deepcopy(gt), text=NEW))[..., :3].astype(np.uint8)
        ours = render_css(dict(sanitize(F[key]['program'], gt), text=NEW))[..., :3].astype(np.uint8)
        T = min(len(V), len(ref), len(ours)); bg = gt['bg']
        set_font(pipe, os.path.join(D, gt['font']) if not os.path.isabs(gt['font']) else gt['font'])
        base = V[:T].copy()
        for t in range(T):
            m = ink(V[t], bg) | ink(ref[t], bg)
            if m.sum() < 20:
                continue
            ys, xs = np.nonzero(m); y0, y1 = max(0, ys.min() - 6), min(m.shape[0], ys.max() + 7); x0, x1 = max(0, xs.min() - 6), min(m.shape[1], xs.max() + 7)
            s_, oy = 512 / 384, (512 - round(160 * 512 / 384)) // 2                         # the port works at 512 x 512: letterbox
            q = lambda v: int(round(v * s_))
            pos = np.full((512, 512, 3), 255, np.uint8); pos[oy + q(y0):oy + q(y1), q(x0):q(x1)] = 0   # PIL path: black box on white
            pos = Image.fromarray(pos)
            img = np.empty((512, 512, 3), np.uint8); img[:] = np.array(bg, np.uint8)
            hh = round(160 * s_); img[oy:oy + hh] = cv2.resize(V[t], (512, hh), interpolation=cv2.INTER_CUBIC)
            g = torch.Generator('cuda').manual_seed(1000 + int(key[-3:]))
            o = pipe(f'text "{NEW}"', num_inference_steps=20, mode='edit', draw_pos=pos, ori_image=img, height=512, width=512,
                     generator=g).images[0]
            o = cv2.resize(np.array(o.convert('RGB'))[oy:oy + hh], (384, 160), interpolation=cv2.INTER_AREA)
            base[t, y0:y1, x0:x1] = o[y0:y1, x0:x1]
        an = gt['anim']; rest0 = min(T - 1, (len(gt['text'].replace(' ', '')) - 1) * an['stagger'] + an['dur'] + 1)
        rest0 = max(rest0, (len(NEW.replace(' ', '')) - 1) * an['stagger'] + an['dur'] + 1); rest0 = min(rest0, T - 2)
        m = ink(ref[T - 1], bg); ys, xs = np.nonzero(m); box = (slice(max(0, ys.min() - 6), ys.max() + 7), slice(max(0, xs.min() - 6), xs.max() + 7))
        fl = lambda X: float(np.mean([np.abs(X[t][box].astype(float) - X[t - 1][box].astype(float)).mean() for t in range(rest0 + 1, T)]))
        res[key] = dict(psnr_ours=float(psnr(ref[:T], ours[:T])), psnr_base=float(psnr(ref[:T], base)), flicker_ours=fl(ours[:T]),
                        flicker_base=fl(base), flicker_ref=fl(ref[:T]), rest_frames=int(T - rest0 - 1))
        np.savez_compressed(os.path.join(os.path.dirname(out), f'edit_{key}.npz'), base=base, ours=ours[:T], ref=ref[:T])
        json.dump(res, open(out, 'w'), indent=1)
        print(key, {k: round(v, 2) for k, v in res[key].items()}, flush=True)


if __name__ == '__main__':
    main()
