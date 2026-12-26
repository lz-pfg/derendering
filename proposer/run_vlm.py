"""Qwen2.5-VL-7B baselines.

--task program : predict the full kinetic-typography program (our schema, closed font/easing lists) from 16 frames
--task ocr     : read the text in a still image (used on OmniLottie renders and on ground-truth last frames)
"""
import os, sys, json, glob, argparse, re, time
import numpy as np, torch
from PIL import Image
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import fonts, EASINGS

FONT_NAMES = [os.path.basename(f) for f in fonts()]
PROMPT = f"""This video shows animated text (kinetic typography) at 24 fps, 48 frames, canvas 384x160.
Recover the program that generated it. Each glyph starts at frame i*stagger and animates for `dur` frames from its
start offsets (dx, dy in px, scale0, rot0 in degrees, alpha0) to rest, following one easing curve.
Answer with JSON only, no prose, with exactly these fields:
{{"text": exact string with case and spaces,
 "font": one of {FONT_NAMES},
 "size": font size in px, "color": [r,g,b], "bg": [r,g,b],
 "stroke": null or {{"w": int, "color": [r,g,b]}},
 "shadow": null or {{"dx": int, "dy": int, "blur": float, "alpha": float}},
 "glow": null or {{"r": float, "alpha": float}},
 "letter_spacing": int,
 "anim": {{"stagger": int, "dur": int, "easing": one of {EASINGS},
          "tracks": {{"dx": float or omit, "dy": float or omit, "scale0": float or omit, "rot0": float or omit, "alpha0": float}}}}}}"""
OCR_PROMPT = "Read all the text in this image exactly, keeping case and spaces. Output only the text, nothing else. If there is no readable text, output NONE."


def frames_of(path, n=16):
    from decord import VideoReader, cpu
    vr = VideoReader(path, ctx=cpu(0))
    idx = np.linspace(0, len(vr) - 1, n).round().astype(int)
    return [Image.fromarray(vr[int(i)].asnumpy()) for i in idx]


def ask(model, proc, content, max_new=600):
    msgs = [{'role': 'user', 'content': content}]
    text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    imgs, vids = process_vision_info(msgs)
    inp = proc(text=[text], images=imgs, videos=vids, padding=True, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out = model.generate(**inp, max_new_tokens=max_new, do_sample=False)
    return proc.batch_decode(out[:, inp['input_ids'].shape[1]:], skip_special_tokens=True)[0]


def parse_json(s):
    m = re.search(r'\{.*\}', s, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--task', choices=['program', 'ocr'], required=True)
    ap.add_argument('--inputs', required=True, help='clip dir (program) or image glob (ocr)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct', torch_dtype=torch.bfloat16,
                                                               device_map='cuda').eval()
    proc = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-7B-Instruct')
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    items = sorted(glob.glob(os.path.join(a.inputs, 'clip_*.mp4'))) if a.task == 'program' else sorted(glob.glob(a.inputs))
    for i, it in enumerate(items):
        key = os.path.splitext(os.path.basename(it))[0]
        if i % a.nshard != a.shard or key in res:
            continue
        t0 = time.time()
        if a.task == 'program':
            raw = ask(model, proc, [{'type': 'video', 'video': frames_of(it), 'fps': 8.0}, {'type': 'text', 'text': PROMPT}])
            res[key] = dict(raw=raw, program=parse_json(raw))
        else:
            raw = ask(model, proc, [{'type': 'image', 'image': Image.open(it).convert('RGB')}, {'type': 'text', 'text': OCR_PROMPT}], 60)
            res[key] = dict(raw=raw.strip())
        print(key, f'{time.time() - t0:.1f}s', flush=True)
        json.dump(res, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
