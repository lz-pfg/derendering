"""No ground-truth program exists in the program space, so a predicted program is scored by
how well it reproduces the real animation when rendered by the same engine (Chromium): full re-render, retargeting to a
new string, motion only (ground-truth appearance + predicted motion), plus text and stagger.
usage: python eval_presets.py <gt_dir> <out.json> <pred1.json,pred2.json>"""
import os, sys, json, glob, copy
from multiprocessing import Pool
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_css import render_css as render
from eval_premise import sanitize, psnr, norm, cer


def row(args):
    k, g, vk = args
    gt = json.load(open(g))
    gt.pop('renderer', None)
    pr = vk['program'] or {}
    an = pr.get('anim') or {}
    sp = sanitize(pr, gt)
    gfr = render(copy.deepcopy(gt))
    mo = copy.deepcopy(gt); mo['anim'] = sp['anim']
    st0 = copy.deepcopy(gt); st0['anim'] = dict(stagger=0, dur=1, easing='linear', tracks={})
    g2, p2 = dict(copy.deepcopy(gt), text='NEW WORD 42'), dict(copy.deepcopy(sp), text='NEW WORD 42')
    return dict(key=k, preset=gt['anim']['preset'], text_norm=norm(pr.get('text', '')) == norm(gt['text']),
                cer=cer(norm(pr.get('text', '')), norm(gt['text'])), font=pr.get('font') == gt['font'],
                stagger_exact=an.get('stagger') == gt['anim']['stagger'],
                psnr=psnr(gfr, render(sp)), psnr_retarget=psnr(render(g2), render(p2)),
                psnr_motion_only=psnr(gfr, render(mo)), psnr_static=psnr(gfr, render(st0)))


def main(gt_dir, files, out):
    pred = {}
    for f in files:
        if os.path.exists(f): pred.update(json.load(open(f)))
    key = lambda g: os.path.splitext(os.path.basename(g))[0]
    jobs = [(key(g), g, pred[key(g)]) for g in sorted(glob.glob(os.path.join(gt_dir, 'clip_*.json'))) if key(g) in pred]
    with Pool(int(os.environ.get('KT_PROCS', 16))) as pool:
        rows = pool.map(row, jobs, chunksize=1)
    S = {f: float(np.mean([r[f] for r in rows])) for f in rows[0] if f not in ('key', 'preset')}
    S.update({f + '_median': float(np.median([r[f] for r in rows])) for f in ('psnr', 'psnr_retarget', 'psnr_motion_only', 'psnr_static')}, n=len(rows))
    json.dump(dict(summary=S, rows=rows), open(out, 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[3].split(','), sys.argv[2])
