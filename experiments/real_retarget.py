"""Retargeting REAL designer text animations. The LottieFiles text clips keep their string
in the file, so lottie-web renders the designer's own animation with a new string: a ground-truth retarget (After Effects text
animators, mostly percentage range selectors). Same window / crop / scale / background as datasets/make_real_lf.py.
New strings per text layer and line (only characters already in the file, whose glyphs are embedded):
 long  = line + its first ceil(n/2) characters ; short = its first max(3, ceil(0.6 n)) characters
Methods (all given the new string as typed and the layer's justification, i.e. what an editing user knows):
 input   the unedited video (reference: what the edit changes)
 F       our font program F with the new string (our renderer), spread-preserving and per-letter stagger
 lay     layered program: letters cut from the video placed by F's layout of the new
         string, over the video's plate, driven by the 8-number uniform program (stagger spread-preserving / per-letter)
 trk     the same sprites and plate driven by the per-frame tracks (motion-vectorization model) transferred by letter index:
         copy / interp / shift (as experiments/mv_retarget.py)
 anytext per-frame AnyText edit (anytext stage, own venv)
python experiments/real_retarget.py gt [--procs n]   (CPU, lottie-web) -> outputs/crit7/retarget/gt_<clip>_<var>.npz + gt_index.json
python experiments/real_retarget.py run --shard i --nshard n   (GPU) -> outputs/crit7/retarget/rt_s<i>.json
python experiments/real_retarget.py anytext --shard i --nshard n   (anytext venv) -> outputs/crit7/retarget/at_s<i>.json
python experiments/real_retarget.py summary"""
import os, sys, json, glob, copy, math, ast, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
D = os.path.join(ROOT, 'data', 'kt_real_lf'); SRC = os.path.join(ROOT, 'data', 'lottie_real', 'json')
OUT = os.path.join(ROOT, 'outputs', 'crit7', 'retarget'); W, H = 384, 160; VARS = ('long', 'short')
_R = None


def text_layers(L, g):
    """the text layers that hold the clip's visible units -> list of (path, layer dict)"""
    out = []
    for p in sorted(set(u['u'][1] for u in g['units'] if u['u'][0] == 'C')):
        pp = ast.literal_eval(p)
        out.append((p, L['layers'][pp[1]] if pp[0] == 'L' else L['assets'][pp[1]]['layers'][pp[2]]))
    return out


def edit(line, var):
    b = line.rstrip(' '); n = len(b)
    if var == 'long':
        return b + b[:math.ceil(n / 2)].rstrip(' ')
    return b[:max(3, math.ceil(0.6 * n))].rstrip(' ')


def new_text(t, var):
    """edit every line of a text document (AE line breaks \\r / \\x03 kept)"""
    import re
    parts = re.split('([\r\x03])', t)
    return ''.join(p if p in ('\r', '\x03') or not p.strip() else edit(p, var) for p in parts)


def modified(L, g, var):
    M = copy.deepcopy(L); info = []
    for p, _ in text_layers(L, g):
        pp = ast.literal_eval(p)
        l = M['layers'][pp[1]] if pp[0] == 'L' else M['assets'][pp[1]]['layers'][pp[2]]
        for k in l['t']['d']['k']:
            k['s']['t'] = new_text(k['s']['t'], var)
        d = l['t']['d']['k'][0]['s']
        info.append(dict(path=p, old=L_text(L, p), new=d['t'], j=d.get('j', 0)))
    return M, info


def L_text(L, p):
    pp = ast.literal_eval(p)
    l = L['layers'][pp[1]] if pp[0] == 'L' else L['assets'][pp[1]]['layers'][pp[2]]
    return l['t']['d']['k'][0]['s']['t']


def gt_work(key):
    global _R
    from render_lottieweb import LW
    try:
        if _R is None:
            _R = LW()
        g = json.load(open(os.path.join(D, key + '.json'))); L = json.load(open(os.path.join(SRC, g['lottiefiles_id'] + '.json')))
        s = g['scale']; cx0, cy0, cx1, cy1 = g['crop']; sel = g['window_src']; bg = g['bg']
        X0, Y0 = int(round((cx0 + cx1) / 2 * s - W / 2)), int(round((cy0 + cy1) / 2 * s - H / 2))
        def place(img):                                     # as datasets/make_real_lf.py
            yi = np.clip(np.arange(Y0, Y0 + H), 0, img.shape[0] - 1); xi = np.clip(np.arange(X0, X0 + W), 0, img.shape[1] - 1)
            return img[yi][:, xi].astype(np.float32)
        def clip(M):
            P = np.stack([place(f) for f in _R.frames(M, sel, s)])
            return ((P[..., :3] * P[..., 3:] + bg * (1 - P[..., 3:])) * 255).round().astype(np.uint8)
        clean = np.load(os.path.join(D, key + '.npz'))['frames']
        from eval_premise import psnr
        out = dict(check=float(psnr(clean, clip(L))))                # our re-render of the unedited file vs the clip
        for var in VARS:
            M, info = modified(L, g, var)
            fr = clip(M)
            np.savez_compressed(os.path.join(OUT, f'gt_{key}_{var}.npz'), frames=fr)
            out[var] = dict(layers=info, vs_input=float(psnr(fr, clean)))
        return key, out
    except Exception as ex:
        return key, dict(err=str(ex)[:200])


def gt_main(procs):
    from multiprocessing import Pool
    os.makedirs(OUT, exist_ok=True)
    keys = [os.path.basename(p)[:-5] for p in sorted(glob.glob(os.path.join(D, 'clip_*.json')))]
    keys = [k for k in keys if json.load(open(os.path.join(D, k + '.json')))['kind'] == 'text']
    with Pool(procs) as p:
        res = dict(p.imap_unordered(gt_work, keys))
    json.dump(res, open(os.path.join(OUT, 'gt_index.json'), 'w'), indent=1)
    for k, v in sorted(res.items()):
        print(k, v.get('err') or (round(v['check'], 1), {var: (v[var]['layers'][0]['new'][:24], round(v[var]['vs_input'], 1)) for var in VARS}))


VIZ = [0, 8, 16, 24, 32, 40, 47]; WIDE = 4                                           # frames kept for figures / checks
JUST = {0: 'L', 1: 'R', 2: 'C', 3: 'L', 4: 'R', 5: 'C', 6: 'L'}         # Lottie justification -> anchor


def typed(info):
    """the new string as a user types it on one line (line breaks -> spaces)"""
    return ' '.join(' '.join(x.replace('\x03', '\r').split('\r')) for x in [i['new'] for i in info]).strip()


def run(shard, nshard):
    import torch
    import kt_fit as K
    from eval_premise import sanitize, render, psnr
    from eval_real import BASE
    from absorb_law import onset
    from oracle_timing import our_centres, unmix_video, segment, OracleRenderer
    from mv_retarget import transfer
    dev = torch.device('cuda')
    out = os.path.join(OUT, f'rt_s{shard}.json'); res = json.load(open(out)) if os.path.exists(out) else {}
    G = json.load(open(os.path.join(OUT, 'gt_index.json')))
    FIT = json.load(open(os.path.join(ROOT, 'outputs', 'fitF_real_lf.json')))
    LAY = {k: v for p in glob.glob(os.path.join(ROOT, 'outputs', 'crit3', 'layered_lf_v5_s*.json')) for k, v in json.load(open(p)).items()}
    for n_, key in enumerate(sorted(G)):
        if n_ % nshard != shard or key in res or 'err' in G[key]:
            continue
        g = json.load(open(os.path.join(D, key + '.json'))); bgc = g['bg']
        Vn = K.load_video(os.path.join(D, key + '.mp4')).astype(np.float32) / 255.; T = len(Vn); Fr = Vn[-1]
        p = sanitize((FIT.get(key) or {}).get('program') or {}, BASE); p['canvas'] = [W, H]
        tk = torch.load(os.path.join(ROOT, 'outputs', 'crit3', 'tracks', f'layered_lf_v5_{key}.pt'))
        th, P = tk['th'].to(dev), tk['P']
        xr = our_centres('lf', key, dev)
        rgba = unmix_video(Fr, P, segment(Fr, P, xr))
        pl = torch.tensor(P, device=dev).permute(2, 0, 1)[None].repeat(T, 1, 1, 1)
        S = OracleRenderer(rgba, dev, pl, (bgc,) * 3, 0, list(range(len(rgba))))
        lab = [c for c in p['text'] if not c.isspace()]
        if S.N < 2 or th.shape[1] != S.N or len(lab) != len(rgba):
            res[key] = dict(err=f'sprites {S.N} tracks {th.shape[1]} labels {len(lab)} rgba {len(rgba)}'); continue
        U = LAY[key]['U']; on = [x for x in onset(th) if x is not None]
        lag = float(np.median(np.diff(on))) if len(on) >= 2 else 0.
        from kt_render import fit_size
        p['size'] = fit_size(copy.deepcopy(p))['size']                    # the size F was fitted and drawn at, kept for the new string
        off = (W * WIDE - W) / 2                                            # layouts on a wide canvas: no shrink-to-fit
        def lay(q):
            q = dict(copy.deepcopy(q), canvas=[W * WIDE, H]); R = K.Renderer(q, dev)
            return R, [(c[0] - off, c[1]) for c in R.centres]
        R0, C0 = lay(p)
        ext = lambda R, C: (min(c[0] - sp.shape[2] / 2 for sp, c in zip(R.sprites, C)), max(c[0] + sp.shape[2] / 2 for sp, c in zip(R.sprites, C)))
        lo0, hi0 = ext(R0, C0); r = dict(N=S.N, text_F=p['text'])
        for var in VARS:
            gt = np.load(os.path.join(OUT, f'gt_{key}_{var}.npz'))['frames']
            info = G[key][var]['layers']; new = typed(info); a = JUST.get(info[0]['j'], 'L')
            p2 = dict(copy.deepcopy(p), text=new); R2, C2 = lay(p2); N2 = R2.N
            lo, hi = ext(R2, C2)
            sx = dict(L=lo0 - lo, R=hi0 - hi, C=(lo0 + hi0) / 2 - (lo + hi) / 2)[a]           # keep the layer's anchor
            o = dict(new=new, anchor=a, N2=N2, psnr={}); VZ = dict(gt=gt[VIZ], input=(Vn[VIZ] * 255).astype(np.uint8))
            o['psnr']['input'] = psnr(gt, Vn * 255.)
            # font program F
            for mode, stg in (('pl', p['anim']['stagger']), ('sp', p['anim']['stagger'] * (R0.N - 1) / max(N2 - 1, 1))):
                q = copy.deepcopy(p2); q['anim']['stagger'] = stg; q['canvas'] = [W * WIDE, H]
                fr = render(q)[:, :, int(off):int(off) + W].astype(np.float32); k_ = int(round(sx))
                fr = np.roll(fr, k_, axis=2)
                if k_ > 0: fr[:, :, :k_] = np.array(q['bg'], np.float32)
                if k_ < 0: fr[:, :, k_:] = np.array(q['bg'], np.float32)
                o['psnr'][f'F_{mode}'] = psnr(gt, fr); VZ[f'F_{mode}'] = fr[VIZ].round().astype(np.uint8)
            # layered: each new letter takes a cut-out letter with the same label (nearest relative position), else F's glyph
            nl = [c for c in new if not c.isspace()]; R2c = [c[0] + sx for c in C2]
            sps, cen, fb = [], [], 0
            for j, ch in enumerate(nl[:N2]):
                cand = [i for i in S.keep if lab[i] == ch] or [i for i in S.keep if lab[i].lower() == ch.lower()]
                if cand:                                                                # cut-out letter moved to its new place
                    i = min(cand, key=lambda i: abs(i / max(len(lab) - 1, 1) - j / max(N2 - 1, 1))); k_ = S.keep.index(i)
                    sps.append(S.sprites[k_]); cen.append((S.centres[k_][0] + R2c[j] - xr[i], S.centres[k_][1]))
                else:                                                                   # glyph not in the clip: F's font glyph
                    fb += 1; sps.append(R2.sprites[j]); cen.append((R2c[j], C2[j][1]))
            S2 = copy.copy(S); S2.sprites, S2.centres, S2.N = sps, cen, len(sps)
            S2.keep, S2.zidx = list(range(len(sps))), torch.arange(len(sps), device=dev)
            o['fallback'] = fb
            fr8 = lambda x: x.clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy() * 255.
            with torch.no_grad():
                for mode, stg in (('pl', float(U['stagger'])), ('sp', float(U['stagger']) * (S.N - 1) / max(N2 - 1, 1))):
                    x = fr8(S2.render(K.program_theta(S2, T, U['easing'], stg, U['dur'], U['c'], dev)[0]))
                    o['psnr'][f'lay_{mode}'] = psnr(gt, x); VZ[f'lay_{mode}'] = x[VIZ].round().astype(np.uint8)
                for how in ('clip', 'interp', 'shift'):
                    x = fr8(S2.render(transfer(th, N2, how, lag)))
                    o['psnr'][f'trk_{how}'] = psnr(gt, x); VZ[f'trk_{how}'] = x[VIZ].round().astype(np.uint8)
            np.savez_compressed(os.path.join(OUT, f'viz_{key}_{var}.npz'), **VZ)
            r[var] = o
        res[key] = r
        json.dump(res, open(out, 'w'), indent=1)
        print(key, {v: {m: round(x, 1) for m, x in r[v]['psnr'].items()} for v in VARS if v in r}, flush=True)


def anytext(shard, nshard):
    """per-frame AnyText edit of the input video (as baselines/edit_baseline.py): box = union of the text in the input frame and
    in the GT frame (vs the video plate; generous to AnyText), F's font, prompt = the typed new string. Primary subset only."""
    import torch, cv2
    from PIL import Image
    from edit_baseline import load_pipe, set_font
    from eval_premise import sanitize, psnr
    from eval_real import BASE
    from kt_render import FONT_DIR
    from kt_fit import load_video
    sub = json.load(open(os.path.join(OUT, 'subset.json'))); G = json.load(open(os.path.join(OUT, 'gt_index.json')))
    FIT = json.load(open(os.path.join(ROOT, 'outputs', 'fitF_real_lf.json')))
    out = os.path.join(OUT, f'at_s{shard}.json'); res = json.load(open(out)) if os.path.exists(out) else {}
    keys = [k for k in sorted(sub) if sub[k]['primary']]
    pipe = load_pipe()
    for n_, key in enumerate(keys):
        if n_ % nshard != shard or key in res:
            continue
        p = sanitize((FIT.get(key) or {}).get('program') or {}, BASE)
        set_font(pipe, p['font'] if os.path.isabs(p['font']) else os.path.join(FONT_DIR, p['font']))
        V = load_video(os.path.join(D, key + '.mp4'))[..., :3].astype(np.uint8); T = len(V)
        P = torch.load(os.path.join(ROOT, 'outputs', 'crit3', 'tracks', f'layered_lf_v5_{key}.pt'))['P']
        ink = lambda f: np.abs(f.astype(np.float32) / 255. - P).max(-1) > 0.15
        r = {}
        for var in VARS:
            gt = np.load(os.path.join(OUT, f'gt_{key}_{var}.npz'))['frames']; new = typed(G[key][var]['layers'])
            base = V.copy()
            for t in range(T):
                m = ink(V[t]) | ink(gt[t])
                if m.sum() < 20:
                    continue
                ys, xs = np.nonzero(m); y0, y1 = max(0, ys.min() - 6), min(H, ys.max() + 7); x0, x1 = max(0, xs.min() - 6), min(W, xs.max() + 7)
                s_, oy = 512 / 384, (512 - round(160 * 512 / 384)) // 2
                q = lambda v: int(round(v * s_))
                pos = np.full((512, 512, 3), 255, np.uint8); pos[oy + q(y0):oy + q(y1), q(x0):q(x1)] = 0
                img = np.empty((512, 512, 3), np.uint8); img[:] = np.median(V[t].reshape(-1, 3), 0).astype(np.uint8)
                hh = round(160 * s_); img[oy:oy + hh] = cv2.resize(V[t], (512, hh), interpolation=cv2.INTER_CUBIC)
                g = torch.Generator('cuda').manual_seed(1000 + int(key[-3:]))
                o = pipe(f'text "{new}"', num_inference_steps=20, mode='edit', draw_pos=Image.fromarray(pos), ori_image=img, height=512,
                         width=512, generator=g).images[0]
                o = cv2.resize(np.array(o.convert('RGB'))[oy:oy + hh], (W, H), interpolation=cv2.INTER_AREA)
                base[t, y0:y1, x0:x1] = o[y0:y1, x0:x1]
            r[var] = dict(new=new, psnr=float(psnr(gt, base)))
            np.savez_compressed(os.path.join(OUT, f'at_{key}_{var}.npz'), frames=base[VIZ])
        res[key] = r
        json.dump(res, open(out, 'w'), indent=1)
        print(key, {v: round(r[v]['psnr'], 2) for v in r}, flush=True)


def summary():
    sub = json.load(open(os.path.join(OUT, 'subset.json')))
    R = {k: v for p in sorted(glob.glob(os.path.join(OUT, 'rt_s*.json'))) for k, v in json.load(open(p)).items() if 'err' not in v}
    A = {k: v for p in sorted(glob.glob(os.path.join(OUT, 'at_s*.json'))) for k, v in json.load(open(p)).items()}
    rng = np.random.default_rng(0)
    boot = lambda d: [float(x) for x in np.percentile([np.median(rng.choice(d, len(d))) for _ in range(5000)], [2.5, 97.5])]
    def val(k, var, m):
        if m == 'anytext':
            return A.get(k, {}).get(var, {}).get('psnr')
        ps = R[k].get(var, {}).get('psnr', {})
        return max(ps['trk_clip'], ps['trk_interp']) if m == 'trk_best' and 'trk_clip' in ps else ps.get(m)
    out = {}
    for name, keys in (('primary', [k for k in R if sub.get(k, {}).get('primary')]),
                       ('valid', [k for k in R if sub.get(k, {}).get('check', 0) >= 40 and min(sub[k]['ink'].values()) >= .25])):
        ms = ['input', 'F_pl', 'F_sp', 'lay_pl', 'lay_sp', 'trk_clip', 'trk_interp', 'trk_shift', 'trk_best'] + (['anytext'] if name == 'primary' else [])
        clip = {}
        for k in keys:
            v = {m: [val(k, var, m) for var in VARS] for m in ms}
            if all(x is not None for m in ms for x in v[m]):
                clip[k] = {m: float(np.mean(v[m])) for m in ms}
        o = dict(n=len(clip), median={m: float(np.median([c[m] for c in clip.values()])) for m in ms},
                 per_var={var: {m: float(np.median([val(k, var, m) for k in clip])) for m in ms} for var in VARS})
        pairs = [('lay_sp', 'trk_best'), ('lay_sp', 'anytext'), ('F_sp', 'anytext'), ('F_sp', 'input'), ('lay_sp', 'lay_pl'),
                 ('F_sp', 'F_pl'), ('lay_sp', 'F_sp'), ('lay_sp', 'trk_interp'), ('lay_sp', 'trk_clip'), ('trk_interp', 'trk_clip')]
        for a, b in pairs:
            if a in ms and b in ms and len(clip) >= 3:
                d = np.array([c[a] - c[b] for c in clip.values()])
                o[f'{a}-{b}'] = dict(median=float(np.median(d)), ci=boot(d), wins=float(np.mean(d > 0)))
        out[name] = o
        print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in o.items() if k != 'per_var'}))
    json.dump(out, open(os.path.join(ROOT, 'results', 'real_retarget.json'), 'w'), indent=1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
    a = ap.parse_args()
    if a.cmd == 'gt':
        gt_main(a.procs)
    elif a.cmd == 'run':
        run(a.shard, a.nshard)
    elif a.cmd == 'anytext':
        anytext(a.shard, a.nshard)
    elif a.cmd == 'summary':
        summary()
