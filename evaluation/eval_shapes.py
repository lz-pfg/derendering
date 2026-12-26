"""Score shape programs (method/kt_shapes.py) against the true per-unit timing of data/kt_shapes.
Entrance units = true start known and at rest >= 4 frames before the window ends. Per method (uni = one shared program with
onset + stagger over the best order, del = per-object starts, thr = starts read off the per-frame tracks):
start error (frames), pattern error (after removing the clip's median offset), share of entrance units the method times
(missed = not taken as an entering object), duration error (true = median motion length), order (Kendall tau of the starts),
re-render PSNR (programs vs per-frame tracks vs static last frame) and parameter count.
python evaluation/eval_shapes.py <out.json> name=outputs/n5/shapes_oracle.json ..."""
import os, sys, json
import numpy as np
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'kt_shapes')


def tau(a, b):
    n = len(a); c = d = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
            c += s > 0; d += s < 0
    return (c - d) / max(c + d, 1) if c + d else None


def score(k, r):
    g = json.load(open(os.path.join(D, k + '.json'))); T = g['T']
    U = [j for j, u in enumerate(g['units']) if u['start'] is not None and u['end'] is not None and u['end'] <= T - 4]
    if len(U) < 2 or 'err' in r:
        return None
    ts = np.array([g['units'][j]['start'] for j in U], float)
    tdur = float(np.median([g['units'][j]['end'] - g['units'][j]['start'] for j in U]))
    obj = r.get('unit_obj') or list(range(len(g['units'])))
    row = dict(key=k, n_units=len(U), psnr_track=r['psnr_track'], psnr_static=r['psnr_static'], params_track=r['params_track'])
    for m in ('uni', 'del', 'thr'):
        st = r[m]['starts']
        p = [st[obj[j]] if obj[j] is not None and obj[j] < len(st) else None for j in U]
        ok = np.array([x is not None for x in p])
        row[m + '_timed'] = float(ok.mean())
        if ok.sum() >= 2:
            ps = np.array([x for x in p if x is not None], float); tt = ts[ok]
            row[m + '_start'] = float(np.abs(ps - tt).mean())
            row[m + '_pattern'] = float(np.abs(ps - tt - np.median(ps - tt)).mean())
            row[m + '_tau'] = tau(ps, tt)
        if m != 'thr':
            row[m + '_dur'] = abs(r[m]['dur'] - tdur); row[m + '_psnr'] = r[m]['psnr']; row[m + '_params'] = r[m]['params']
    return row


if __name__ == '__main__':
    out = sys.argv[1]; res = {}
    for arg in sys.argv[2:]:
        n, p = arg.split('=')
        R = [x for x in (score(k, v) for k, v in sorted(json.load(open(p)).items())) if x]
        med = lambda f: float(np.median([x[f] for x in R if x.get(f) is not None]))
        mean = lambda f: float(np.mean([x[f] for x in R if x.get(f) is not None]))
        s = dict(n=len(R), units=int(sum(x['n_units'] for x in R)), psnr_track=med('psnr_track'), psnr_static=med('psnr_static'),
                 params_track=med('params_track'))
        for m in ('uni', 'del', 'thr'):
            s[m] = dict(timed=mean(m + '_timed'), start=mean(m + '_start'), pattern=mean(m + '_pattern'), tau=mean(m + '_tau'),
                        pattern_le1=float(np.mean([x[m + '_pattern'] <= 1 for x in R if x.get(m + '_pattern') is not None])))
            if m != 'thr':
                s[m].update(dur=mean(m + '_dur'), psnr=med(m + '_psnr'), params=med(m + '_params'),
                            psnr_vs_track=float(np.median([x[m + '_psnr'] - x['psnr_track'] for x in R])))
        for a, b in (('uni', 'thr'), ('del', 'thr'), ('del', 'uni')):
            P = [(x[a + '_pattern'], x[b + '_pattern']) for x in R if x.get(a + '_pattern') is not None and x.get(b + '_pattern') is not None]
            s[f'{a}_vs_{b}'] = dict(n=len(P), lower=float(np.mean([u < v for u, v in P])), higher=float(np.mean([u > v for u, v in P])),
                                    diff=float(np.mean([u - v for u, v in P])))
        res[n] = dict(summary=s, rows=R)
        print(n, json.dumps(s))
    json.dump(res, open(out, 'w'), indent=1)
