"""Run OmniLottie video->Lottie on a shard of the test clips (model loaded once per process)."""
import os, sys, json, time, glob, argparse
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'third_party', 'OmniLottie')
sys.path.insert(0, REPO)
os.chdir(REPO)
import torch
from transformers import AutoProcessor
from decoder_hf import LottieDecoder
from inference_hf import (load_frames_from_video, build_messages, prepare_inference_input,
                          generate_lottie, tokens_to_lottie_json)

ap = argparse.ArgumentParser()
ap.add_argument('--clips', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--shard', type=int, default=0)
ap.add_argument('--nshard', type=int, default=1)
ap.add_argument('--max_tokens', type=int, default=4096)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
dev = torch.device('cuda')
model = LottieDecoder.from_pretrained('OmniLottie/OmniLottie', torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev).eval()
proc = AutoProcessor.from_pretrained('Qwen/Qwen2.5-VL-3B-Instruct', padding_side='left', trust_remote_code=True)
clips = sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))
for i, c in enumerate(clips):
    if i % a.nshard != a.shard:
        continue
    name = os.path.splitext(os.path.basename(c))[0]
    dst = os.path.join(a.out, name + '.json')
    if os.path.exists(dst):
        continue
    t0 = time.time()
    try:
        frames = load_frames_from_video(c, num_frames=8)
        inputs = prepare_inference_input(proc, build_messages('video', video_frames=frames), dev)
        toks = generate_lottie(model, inputs, a.max_tokens, dev)
        js = tokens_to_lottie_json(toks)
        json.dump(js, open(dst, 'w'))
        print(f'{name} ok tokens={len(toks)} {time.time() - t0:.1f}s', flush=True)
    except Exception as e:
        print(f'{name} FAIL {repr(e)[:200]}', flush=True)
        json.dump(dict(error=repr(e)[:500]), open(dst + '.err', 'w'))
    torch.cuda.empty_cache()
