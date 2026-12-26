"""Render the last frame of every OmniLottie output (white background) for OCR, plus GT last frames."""
import os, sys, glob, json
import cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottie import render_frames

omni, gt, out = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(os.path.join(out, 'omni'), exist_ok=True); os.makedirs(os.path.join(out, 'gt'), exist_ok=True)
stats = {}
for p in sorted(glob.glob(os.path.join(omni, 'clip_*.json'))):
    k = os.path.splitext(os.path.basename(p))[0]
    d = json.load(open(p))
    n_text = sum(1 for L in d.get('layers', []) if L.get('ty') == 5)
    try:
        fr = render_frames(p, n=2, bg=(255, 255, 255))
    except Exception as e:
        fr = None
    stats[k] = dict(layers=len(d.get('layers', [])), text_layers=n_text, rendered=fr is not None)
    if fr is not None:
        cv2.imwrite(os.path.join(out, 'omni', k + '.png'), fr[-1][..., ::-1])
from decord import VideoReader, cpu
for v in sorted(glob.glob(os.path.join(gt, 'clip_*.mp4'))):
    k = os.path.splitext(os.path.basename(v))[0]
    vr = VideoReader(v, ctx=cpu(0))
    cv2.imwrite(os.path.join(out, 'gt', k + '.png'), vr[len(vr) - 1].asnumpy()[..., ::-1])
json.dump(stats, open(os.path.join(out, 'omni_stats.json'), 'w'), indent=1)
print('omni outputs', len(stats), 'with text layers', sum(s['text_layers'] > 0 for s in stats.values()),
      'rendered', sum(s['rendered'] for s in stats.values()))
