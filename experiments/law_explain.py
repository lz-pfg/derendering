"""Predict the absorption law per clip from geometry and speed.
A size error moves glyph i's rest centre by e_i per px; an image-picked start absorbs it by sliding the glyph along its path:
dt_i = (e_i . u) / v. Predicted pattern per px P_c = mean |dt_i - median dt|, compared with each clip's measured slope of the
image-picked pattern error on the size error (control: outputs/crit2/law_s*.json; real: outputs/crit3/oracle_summary.json, O2/O3d1/O3d2).
python experiments/law_explain.py -> results/law_explain.json"""
import os
import sys
import json
import glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]


def pattern(dt):
    dt = np.asarray(dt, float); return float(np.abs(dt - np.median(dt)).mean())


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float); return float(np.polyfit(x, y, 1)[0])


def stats(pred, meas, rng=np.random.default_rng(0)):
    rk = lambda a: np.argsort(np.argsort(a, kind='stable'), kind='stable').astype(float)
    sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1]) if np.std(a) > 0 and np.std(b) > 0 else np.nan
    pred, meas = np.asarray(pred, float), np.asarray(meas, float)
    rho = sp(pred, meas)
    bs = [sp(pred[i], meas[i]) for i in (rng.integers(0, len(pred), len(pred)) for _ in range(2000))]
    a = float((pred @ meas) / (pred @ pred)) if pred @ pred > 0 else float('nan')       # meas ~ a * pred through the origin
    r2 = float(1 - ((meas - a * pred) ** 2).sum() / ((meas - meas.mean()) ** 2).sum())
    return dict(n=len(pred), rho=float(rho), rho_ci=[float(np.nanpercentile(bs, 2.5)), float(np.nanpercentile(bs, 97.5))],
                gain=a, r2=r2, pred_mean=float(pred.mean()), meas_mean=float(meas.mean()))


def control():
    import kt_fit as K
    import torch
    res = {k: v for p in sorted(glob.glob(os.path.join(ROOT, 'outputs', 'crit2', 'law_s*.json'))) for k, v in json.load(open(p)).items()}
    rows = []
    for key, rr in sorted(res.items()):
        g = json.load(open(os.path.join(ROOT, 'data', 'kt_val', key + '.json'))); g.pop('renderer', None); g.pop('codec', None)
        C = []
        for dl in (0, 1):
            app = {k: g[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}; app['size'] = g['size'] + dl
            C.append(np.array(K.Renderer(app, torch.device('cpu')).centres, float))
        e = C[1] - C[0]                                                                       # px of rest offset per px of size error
        tr, dur = g['anim']['tracks'], g['anim']['dur']
        d = np.array([tr.get('dx', 0.), tr.get('dy', 0.)]); v = np.linalg.norm(d) / max(dur, 1)
        P = pattern(e @ (d / np.linalg.norm(d)) / v) if v > 1e-6 else 0.
        D = [r for r in rr if r['delays']['pattern'] is not None]
        rows.append(dict(key=key, pred=P, meas=slope([r['delta'] for r in D], [r['delays']['pattern'] for r in D]),
                         translation=bool(v > 1e-6), tracks=sorted(tr), easing=g['anim']['easing'], n=len(e)))
    return rows


def real():
    S = json.load(open(os.path.join(ROOT, 'outputs', 'crit3', 'oracle_summary.json')))
    rows = []
    for which, D in (('mm', 'kt_real'), ('lf', 'kt_real_lf')):
        C = [{x['key']: x for x in S[f'{which}_{c}'] if x['exact']} for c in ('O2', 'O3d1', 'O3d2')]
        for key in sorted(set(C[0]) & set(C[1]) & set(C[2])):
            z = np.load(os.path.join(ROOT, 'outputs', 'crit3', 'osprites', f'{which}_{key}.npz'))
            U = json.load(open(os.path.join(ROOT, 'data', D, key + '.json')))['units']
            a = z['rgba'][..., 3] > 0.02
            ys = np.nonzero(a.any(0).any(1))[0]; h = float(ys.max() - ys.min() + 1)              # text height at rest
            X = np.array([float(x) for x in z['x_rest']]); Xc = (X.min() + X.max()) / 2
            dt = []
            for n, u in enumerate(U):
                if u['start'] is None or u['end'] is None or n >= len(X):
                    continue
                cx = np.array([np.nan if c is None else c for c in u['cx']], float); cy = np.array([np.nan if c is None else c for c in u['cy']], float)
                s0, s1 = int(u['start']), int(u['end'])
                seg = np.stack([cx[s0:s1 + 1], cy[s0:s1 + 1]], -1); seg = seg[~np.isnan(seg).any(1)]
                if len(seg) < 2:
                    continue
                disp = seg[-1] - seg[0]; L = np.linalg.norm(disp); v = L / max(s1 - s0, 1)
                e = np.array([(X[n] - Xc) / h, 0.])                                            # px per px of size error
                dt.append(float(e @ (disp / L) / v) if v > 0.05 else 0.)
            if len(dt) < 2:
                continue
            meas = slope([0, 1, 2], [C[i][key]['Dimg'] for i in range(3)])
            rows.append(dict(key=f'{which}_{key}', pred=pattern(dt), meas=meas, translation=bool(np.any(np.abs(dt) > 0))))
    return rows


if __name__ == '__main__':
    out = {}
    for name, fn in (('control', control), ('real', real)):
        rows = fn(); out[name] = dict(rows=rows, all=stats([r['pred'] for r in rows], [r['meas'] for r in rows]))
        T = [r for r in rows if r['translation']]; N = [r for r in rows if not r['translation']]
        out[name]['translation_slope'] = float(np.mean([r['meas'] for r in T])) if T else None
        out[name]['no_translation_slope'] = float(np.mean([r['meas'] for r in N])) if N else None
        print(name, json.dumps({k: v for k, v in out[name].items() if k != 'rows'}), 'n_trans', len(T), 'n_no', len(N))
    json.dump(out, open(os.path.join(ROOT, 'results', 'law_explain.json'), 'w'), indent=1)
