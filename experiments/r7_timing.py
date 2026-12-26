"""Per-letter timing from the video on moving backgrounds.
 4B: per-frame plate (layered v6) vs static temporal plate (v4) and inpainted plate (v3) on the moving-background clips
     (true plate motion > 2 grey levels) of MMLottie and LottieFiles, pooled.
 5 : LottieFiles text over DAVIS footage (data/kt_footage): exact base + true footage plate (condition O2 of experiments/oracle_timing.py: U, Dimg, Dtrk, onset), and
     video-only bases v3 / v6. Pattern error as in experiments/oracle_timing.py (mean |starts - true - median offset|, frames), onset - U per clip.
python experiments/r7_timing.py -> results/r7_timing.json"""
import os, sys, json, glob, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from oracle_timing import SETS, OUT, pattern, boot, ROOT


def score(r, U, keys=('U', 'onset')):
    """errors of the estimators in one result row (keep = indices of the true units, -1 = none)"""
    idx = [n for n, i in enumerate(r['keep']) if i >= 0 and U[i]['start'] is not None]
    if len(idx) < 2:
        return None
    ts = [U[r['keep'][n]]['start'] for n in idx]
    e = {m: pattern([r[m]['starts'][n] for n in idx], ts) for m in keys if m not in ('onset',) and m in r}
    on = np.array([np.nan if r['onset']['starts'][n] is None else r['onset']['starts'][n] for n in idx], float)
    uni = np.array([r['U']['starts'][n] for n in idx], float); ok = ~np.isnan(on)
    e['onset'] = pattern(np.where(ok, on, uni + np.nanmedian(on - uni)), ts) if ok.sum() >= 2 else e['U']
    return e


def load(which, kind):
    D = SETS[which]
    if kind in ('v4', 'v6'):
        fs = [p for p in glob.glob(os.path.join(OUT, f'layered_{which}_{kind}_s*.json')) if re.search(r'_s\d+\.json$', p)]
        R = {k: v for p in sorted(fs) for k, v in json.load(open(p)).items() if 'U' in v}
    else:
        pat = f'oracle_{which}_s*.json' if kind == 'O2' else f'oracle_{which}_{kind}_s*.json'
        fs = [p for p in glob.glob(os.path.join(OUT, pat)) if re.search(r'_s\d+\.json$', p)]
        R = {k: v['O2'] for p in sorted(fs) for k, v in json.load(open(p)).items() if 'O2' in v and 'U' in v['O2']}
    out = {}
    for k, r in R.items():
        e = score(r, json.load(open(os.path.join(D, k + '.json')))['units'], ('U', 'Dimg', 'Dtrk', 'onset'))
        if e:
            out[k] = e
    return out


def contrast(E, a, b, keys):
    d = np.array([E[k][a] - E[k][b] for k in keys]); ci = boot(d)
    return dict(n=len(keys), a=float(np.mean([E[k][a] for k in keys])), b=float(np.mean([E[k][b] for k in keys])),
                diff=float(d.mean()), ci=[float(ci[0]), float(ci[1])], lower=float(np.mean(d < 0)))


def main():
    res = {}
    # 4B: moving-background clips, pooled over the two sets
    mov = {w: open(os.path.join(ROOT, 'runs', 'crit7', f'moving_{w}.txt')).read().split(',') for w in ('mm', 'lf')}
    pooled = {}
    for kind in ('v6', 'v4', 'v3'):
        E = {}
        for w in ('mm', 'lf'):
            L = load(w, kind)
            E.update({f'{w}/{k}': v for k, v in L.items() if k in mov[w]})
        pooled[kind] = E
    ks = sorted(pooled['v6'])
    res['4B_v6'] = contrast(pooled['v6'], 'onset', 'U', ks)
    for kind in ('v4', 'v3'):
        kk = [k for k in ks if k in pooled[kind]]
        res[f'4B_{kind}'] = contrast(pooled[kind], 'onset', 'U', kk)
        J = {k: dict(v6=pooled['v6'][k]['onset'], other=pooled[kind][k]['onset']) for k in kk}
        res[f'4B_v6_minus_{kind}_onset'] = contrast(J, 'v6', 'other', kk)
    # 5: footage
    for kind in ('O2', 'v3', 'v6'):
        E = load('ft', kind)
        if len(E) < 3:
            continue
        ks = sorted(E)
        for m in (('onset', 'Dimg', 'Dtrk') if kind == 'O2' else ('onset',)):
            res[f'5_{kind}_{m}'] = contrast(E, m, 'U', ks)
    for k, v in res.items():
        print(f"{k}: n {v['n']} {v['a']:.2f} vs {v['b']:.2f} diff {v['diff']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] lower {v['lower']:.2f}")
    json.dump(res, open(os.path.join(ROOT, 'results', 'r7_timing.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
