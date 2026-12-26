"""VLM program baseline and OmniLottie vs ground-truth programs."""
import os, sys, json, glob, copy
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import render, fonts, EASINGS, FONT_DIR
if os.environ.get('KT_RENDERER') == 'css':                 # score on the Chromium renderer (out-of-distribution set)
    from kt_css import render_css as render

FONTS = [os.path.basename(f) for f in fonts()]


def cer(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1] / max(len(a), len(b), 1)


def norm(s):
    return ' '.join(str(s).lower().split())


def tracks_of(tr):
    s = set()
    if abs(tr.get('dx', 0) or 0) > 2: s.add('dx')
    if abs(tr.get('dy', 0) or 0) > 2: s.add('dy')
    if abs((tr.get('scale0', 1) if tr.get('scale0') is not None else 1) - 1) > .05: s.add('scale')
    if abs(tr.get('rot0', 0) or 0) > 2: s.add('rot')
    if (tr.get('alpha0', 1) if tr.get('alpha0') is not None else 1) < .95: s.add('alpha')
    return s


def f1(a, b):
    if not a and not b: return 1.0
    tp = len(a & b)
    return 2 * tp / max(len(a) + len(b), 1)


def sanitize(pred, gt):
    """Fill a predicted program into a renderable one (fallback to neutral values)."""
    p = copy.deepcopy(gt)
    for k in ('text', 'size', 'color', 'bg', 'stroke', 'shadow', 'glow', 'letter_spacing'):
        if k in pred: p[k] = pred[k]
    f = pred.get('font')
    p['font'] = f if f in FONTS or (isinstance(f, str) and os.path.exists(os.path.join(FONT_DIR, f))) else FONTS[0]   # any existing font file
    an = pred.get('anim') or {}
    p['anim'] = dict(stagger=int(max(0, min(12, an.get('stagger', 0) or 0))), dur=int(max(1, min(48, an.get('dur', 12) or 12))),
                     easing=an.get('easing') if an.get('easing') in EASINGS or str(an.get('easing', '')).startswith('bz:') else 'linear',
                     tracks={k: float(v) for k, v in (an.get('tracks') or {}).items() if k in ('dx', 'dy', 'scale0', 'rot0', 'alpha0') and isinstance(v, (int, float))})
    dl = an.get('delays')                                  # per-glyph start frames: kept if one per non-space glyph
    if isinstance(dl, list) and dl and all(isinstance(x, (int, float)) for x in dl) and len(dl) == sum(c != ' ' for c in str(p['text'])):
        p['anim']['delays'] = [int(max(-48, min(96, x))) for x in dl]
    try:
        p['size'] = int(max(10, min(96, p['size']))); p['letter_spacing'] = int(max(-5, min(20, p['letter_spacing'])))
        p['color'] = [int(max(0, min(255, c))) for c in p['color']][:3]; p['bg'] = [int(max(0, min(255, c))) for c in p['bg']][:3]
        for k in ('stroke', 'shadow', 'glow'):
            if p[k] is not None and not isinstance(p[k], dict): p[k] = None
        if p['stroke']: p['stroke'] = dict(w=int(max(1, min(6, p['stroke'].get('w', 1)))), color=[int(max(0, min(255, c))) for c in p['stroke'].get('color', [0, 0, 0])][:3])
        if p['shadow']: p['shadow'] = dict(dx=int(p['shadow'].get('dx', 2)), dy=int(p['shadow'].get('dy', 2)), blur=float(max(0, p['shadow'].get('blur', 1))), alpha=float(max(0, min(1, p['shadow'].get('alpha', .5)))))
        if p['glow']: p['glow'] = dict(r=float(max(.5, p['glow'].get('r', 3))), alpha=float(max(0, min(1, p['glow'].get('alpha', .5)))))
    except Exception:
        p = copy.deepcopy(gt); p['anim'] = dict(stagger=0, dur=12, easing='linear', tracks={})
    return p


def psnr(a, b):
    m = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    return float(10 * np.log10(255 ** 2 / max(m, 1e-6)))


def vlm_row(args):
    k, g, vk = args
    gt = json.load(open(g))
    gt.pop('renderer', None)
    gtt = tracks_of(gt['anim']['tracks'])
    pr = vk['program'] or {}
    an = pr.get('anim') or {}
    sp = sanitize(pr, gt)
    gfr, pfr = render(copy.deepcopy(gt)), render(copy.deepcopy(sp))
    # retargeting: same programs, new string
    g2, p2 = dict(copy.deepcopy(gt), text='NEW WORD 42'), dict(copy.deepcopy(sp), text='NEW WORD 42')
    # motion-only: predicted animation on the ground-truth appearance
    mo = copy.deepcopy(gt); mo['anim'] = sp['anim']
    st0 = copy.deepcopy(gt); st0['anim'] = dict(stagger=0, dur=1, easing='linear', tracks={})   # trivial: static text
    return dict(key=k, parsed=vk['program'] is not None,
                text_exact=str(pr.get('text', '')) == gt['text'], text_norm=norm(pr.get('text', '')) == norm(gt['text']),
                cer=cer(norm(pr.get('text', '')), norm(gt['text'])), font=pr.get('font') == gt['font'],
                easing=an.get('easing') == gt['anim']['easing'],
                tracks_f1=f1(tracks_of(an.get('tracks') or {}), gtt),
                stagger_exact=an.get('stagger') == gt['anim']['stagger'],
                stagger_err=abs((an.get('stagger') or 0) - gt['anim']['stagger']) if isinstance(an.get('stagger'), (int, float)) else 12,
                dur_err=abs((an.get('dur') or 0) - gt['anim']['dur']) if isinstance(an.get('dur'), (int, float)) else 48,
                size_exact=sp['size'] == gt['size'], ls_exact=sp['letter_spacing'] == gt['letter_spacing'],
                color_err=float(np.abs(np.array(sp['color'], float) - gt['color']).mean()),
                fx_acc=float(np.mean([bool(sp[q]) == bool(gt[q]) for q in ('stroke', 'shadow', 'glow')])),
                psnr=psnr(gfr, pfr), psnr_retarget=psnr(render(g2), render(p2)),
                psnr_motion_only=psnr(gfr, render(mo)), psnr_static=psnr(gfr, render(st0)))


def main(gt_dir, vlm_files, ocr_omni, ocr_gt, omni_stats, out):
    vlm = {}
    for f in vlm_files:
        if os.path.exists(f): vlm.update(json.load(open(f)))
    R = dict(vlm=[], omni=[])
    gts = sorted(glob.glob(os.path.join(gt_dir, 'clip_*.json')))
    key = lambda g: os.path.splitext(os.path.basename(g))[0]
    jobs = [(key(g), g, vlm[key(g)]) for g in gts if key(g) in vlm]
    from multiprocessing import Pool
    with Pool(int(os.environ.get('KT_PROCS', 1))) as pool:
        R['vlm'] = pool.map(vlm_row, jobs, chunksize=1)
    for g in gts:
        k = key(g)
        gt = json.load(open(g))
        st = omni_stats.get(k)
        if st is not None:
            o = (ocr_omni.get(k) or {}).get('raw', '')
            R['omni'].append(dict(key=k, text_layers=st['text_layers'] > 0, rendered=st['rendered'],
                                  ocr_norm=norm(o) == norm(gt['text']), cer=cer(norm(o), norm(gt['text'])),
                                  ocr_gt_norm=norm((ocr_gt.get(k) or {}).get('raw', '')) == norm(gt['text'])))
    S = {}
    for m, rows in R.items():
        if rows:
            S[m] = {f: float(np.mean([r[f] for r in rows])) for f in rows[0] if f != 'key'}
            S[m]['n'] = len(rows)
    json.dump(dict(summary=S, rows=R), open(out, 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    gt_dir, out = sys.argv[1], sys.argv[2]
    vlm_files = sys.argv[3].split(',')
    load = lambda p: json.load(open(p)) if os.path.exists(p) else {}
    main(gt_dir, vlm_files, load(sys.argv[4]), load(sys.argv[5]), load(sys.argv[6]), out)
