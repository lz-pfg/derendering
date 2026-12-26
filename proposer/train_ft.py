"""Qwen2.5-VL-3B fully fine-tuned to write the kinetic-typography program (JSON) from all 48 frames.

train   : python train_ft.py train --data data/kt_train --out runs/ft3b
predict : python train_ft.py predict --ckpt runs/ft3b/model.pt --data data/kt_test --pred outputs/ft3b_program.json
Video: 48 frames resized to 392x168 (multiples of 28) -> 24 temporal x 84 = 2016 visual tokens.
fp32 master weights + bf16 autocast, gradient checkpointing, AdamW. Resumes from <out>/model.pt (weights + step).
"""
import os, sys, json, glob, math, time, argparse, random
import numpy as np, torch, cv2
import torch.nn.functional as F
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor

from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as mq

BASE = 'Qwen/Qwen2.5-VL-3B-Instruct'


def _seg_attn(self, hidden_states, cu_seqlens, rotary_pos_emb=None, position_embeddings=None):
    """Vision attention per segment (window / frame pair), batched with padding, instead of the stock dense
    [seq x seq] mask, which is quadratic in the whole batch (4 videos = 32k patches)."""
    n = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(n, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    cos, sin = position_embeddings
    q, k = mq.apply_rotary_pos_emb_vision(q, k, cos, sin)
    lens = cu_seqlens[1:] - cu_seqlens[:-1]
    ar = torch.arange(int(lens.max()), device=q.device)
    valid = ar[None] < lens[:, None]
    pos = torch.where(valid, cu_seqlens[:-1, None] + ar[None], 0)
    qg, kg, vg = (t[pos].permute(0, 2, 1, 3) for t in (q, k, v))                         # [S,H,L,D]
    o = F.scaled_dot_product_attention(qg, kg, vg, attn_mask=valid[:, None, None, :])
    return self.proj(o.permute(0, 2, 1, 3)[valid].reshape(n, -1))


mq.Qwen2_5_VLVisionSdpaAttention.forward = _seg_attn
PROMPT = 'Recover the kinetic-typography program that generated this video. Answer with JSON only.'
RW, RH = 392, 168


def target(p):
    """Serialise a ground-truth program compactly (constant canvas/fps/T dropped, floats rounded)."""
    r = lambda x, n=1: round(float(x), n)
    a = p['anim']
    q = dict(text=p['text'], font=p['font'], size=p['size'], color=p['color'], bg=p['bg'],
             stroke=p['stroke'],
             shadow=None if not p['shadow'] else dict(dx=p['shadow']['dx'], dy=p['shadow']['dy'],
                                                     blur=r(p['shadow']['blur'], 2), alpha=r(p['shadow']['alpha'], 2)),
             glow=None if not p['glow'] else dict(r=r(p['glow']['r'], 2), alpha=r(p['glow']['alpha'], 2)),
             letter_spacing=p['letter_spacing'],
             anim=dict(stagger=a['stagger'], dur=a['dur'], easing=a['easing'],
                       tracks={k: r(v) for k, v in a['tracks'].items()}))
    return json.dumps(q, separators=(',', ':'))


def frames_of(path):
    cap = cv2.VideoCapture(path)
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f[..., ::-1], (RW, RH), interpolation=cv2.INTER_AREA))
    fr = fr[:len(fr) // 2 * 2]
    return np.stack(fr)


def chat(proc, answer=None):
    msgs = [{'role': 'user', 'content': [{'type': 'video'}, {'type': 'text', 'text': PROMPT}]}]
    t = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return t if answer is None else t + answer + '<|im_end|>'


class DS(torch.utils.data.Dataset):
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        f = self.files[i]
        return frames_of(f), target(json.load(open(f[:-4] + '.json')))


class Collate:
    def __init__(self, proc):
        self.proc = proc
        self.im_start = proc.tokenizer.convert_tokens_to_ids('<|im_start|>')

    def __call__(self, batch):
        vids, ans = zip(*batch)
        enc = self.proc(text=[chat(self.proc, a) for a in ans], videos=list(vids), padding=True, return_tensors='pt')
        lab = enc['input_ids'].clone()
        for b in range(lab.shape[0]):
            st = (enc['input_ids'][b] == self.im_start).nonzero()[-1].item() + 3     # <|im_start|> assistant \n
            lab[b, :st] = -100
        lab[enc['attention_mask'] == 0] = -100
        enc['labels'] = lab
        return enc


def train(a):
    dev = torch.device('cuda')
    torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(BASE)
    proc.tokenizer.padding_side = 'right'
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.float32, attn_implementation='sdpa').to(dev)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(os.path.join(a.out, 'DONE')):
        print('already done', flush=True); return
    if a.freeze_vit:                                     # train merger + language model; ViT blocks frozen
        for n, q in model.visual.named_parameters():
            q.requires_grad_(n.startswith('merger'))
    ck = os.path.join(a.out, 'model.pt')
    step0 = 0
    if os.path.exists(ck):
        sd = torch.load(ck, map_location='cpu')
        model.load_state_dict({k: v.float() for k, v in sd['model'].items()})
        step0 = sd['step']
        print('resumed at step', step0, flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.config.use_cache = False
    model.train()
    files = sorted(glob.glob(os.path.join(a.data, 'clip_*.mp4')))[:a.n]
    per_step = a.bs * a.accum
    total = a.epochs * len(files) // per_step
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    warm = a.warmup if step0 == 0 else 50                                                # re-warm after a resume
    sched = lambda s: min(1.0, (s - step0 + 1) / warm) * 0.5 * (1 + math.cos(math.pi * s / total))
    order = []
    for e in range(a.epochs):
        rr = random.Random(e); idx = list(range(len(files))); rr.shuffle(idx); order += idx
    order = order[step0 * per_step: total * per_step]
    dl = torch.utils.data.DataLoader(DS([files[i] for i in order]), batch_size=a.bs, shuffle=False, num_workers=a.workers,
                                     collate_fn=Collate(proc), prefetch_factor=4, persistent_workers=True)
    step, t0, run = step0, time.time(), []
    for it, enc in enumerate(dl):
        enc = {k: v.to(dev) if torch.is_tensor(v) else v for k, v in enc.items()}
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = model(**enc).loss / a.accum
        loss.backward()
        run.append(loss.item() * a.accum)
        if (it + 1) % a.accum:
            continue
        for g in opt.param_groups:
            g['lr'] = a.lr * sched(step)
        torch.nn.utils.clip_grad_norm_([q for q in model.parameters() if q.requires_grad], 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            print(f'step {step}/{total} loss {np.mean(run):.4f} lr {a.lr * sched(step):.2e} {(time.time() - t0) / 20:.2f}s/step', flush=True)
            run, t0 = [], time.time()
            if not math.isfinite(loss.item()):
                print('NaN loss, stop', flush=True); sys.exit(1)
        if step % a.save_every == 0 or step == total:
            torch.save(dict(model={k: v.bfloat16() for k, v in model.state_dict().items()}, step=step), ck + '.tmp')
            os.replace(ck + '.tmp', ck)
            print('saved', step, flush=True)
    open(os.path.join(a.out, 'DONE'), 'w').write(str(step))
    print('train done', step, flush=True)


@torch.no_grad()
def predict(a):
    dev = torch.device('cuda')
    proc = AutoProcessor.from_pretrained(BASE)
    proc.tokenizer.padding_side = 'left'
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(BASE, torch_dtype=torch.bfloat16, attn_implementation='sdpa')
    model.load_state_dict(torch.load(a.ckpt, map_location='cpu')['model'])
    model.to(dev).eval()
    files = sorted(glob.glob(os.path.join(a.data, 'clip_*.mp4')))[:a.n]
    res = json.load(open(a.pred)) if os.path.exists(a.pred) else {}
    todo = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in res]
    for s in range(0, len(todo), a.bs):
        fs = todo[s:s + a.bs]
        enc = proc(text=[chat(proc)] * len(fs), videos=[frames_of(f) for f in fs], padding=True, return_tensors='pt').to(dev)
        out = model.generate(**enc, max_new_tokens=400, do_sample=False)
        for f, o in zip(fs, proc.batch_decode(out[:, enc['input_ids'].shape[1]:], skip_special_tokens=True)):
            try:
                pr = json.loads(o)
            except Exception:
                pr = None
            res[os.path.splitext(os.path.basename(f))[0]] = dict(raw=o, program=pr)
        json.dump(res, open(a.pred, 'w'), indent=1)
        print(s + len(fs), '/', len(todo), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['train', 'predict'])
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='runs/ft3b')
    ap.add_argument('--ckpt')
    ap.add_argument('--pred')
    ap.add_argument('--n', type=int, default=None)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--save_every', type=int, default=250)
    ap.add_argument('--freeze_vit', type=int, default=1)
    a = ap.parse_args()
    train(a) if a.mode == 'train' else predict(a)
