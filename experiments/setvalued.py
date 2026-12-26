"""From the motion stage's verified candidates (fit.cands: easing, stagger, dur, rendered image
error), return every candidate whose image error is within (1+tau) of the best. tau is chosen on the 48 validation clips for
>= 95 % coverage of the true (easing, stagger, dur); test sets report coverage (truth in the set), exact top-1, mean set size.
python experiments/setvalued.py"""
import os, json, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
def load(pred, gt_dir, n=None):
    P = json.load(open(os.path.join(R, 'outputs', pred))); out = []
    for k in sorted(P)[:n]:
        f = (P[k].get('fit') or {}); C = [c for c in f.get('cands', []) if c.get('img') is not None]
        if not C: continue
        g = json.load(open(os.path.join(R, 'data', gt_dir, k + '.json')))['anim']
        true = (g['easing'], g['stagger'], g['dur'])
        out.append(([(c['easing'], c['stagger'], c['dur'], c['img']) for c in C], true, P[k]['program']['anim']))
    return out
def score(rows, tau, field=None):
    cov, top1, size, fcov = [], [], [], []
    for C, true, pa in rows:
        b = min(c[3] for c in C); S = {c[:3] for c in C if c[3] <= (1 + tau) * b}
        cov.append(true in S); size.append(len(S)); top1.append((pa['easing'], pa['stagger'], pa['dur']) == true)
        fcov.append({f: any(s[i] == true[i] for s in S) for i, f in enumerate(('easing', 'stagger', 'dur'))})
    m = lambda x: float(np.mean(x))
    return dict(n=len(rows), tau=tau, coverage=m(cov), top1_exact=m(top1), mean_size=m(size), median_size=float(np.median(size)),
                cov_easing=m([x['easing'] for x in fcov]), cov_dur=m([x['dur'] for x in fcov]),
                in_cands=m([true in {c[:3] for c in C} for C, true, _ in rows]))
val = load('fitv1_val48.json', 'kt_val', 48)
taus = [0, .005, .01, .02, .03, .05, .075, .1, .15, .2, .3]
for t in taus: print('val', score(val, t))
tau = next((t for t in taus if score(val, t)['coverage'] >= .95 * score(val, 10)['coverage']), taus[-1])
print('chosen tau', tau, '(95% of the coverage reachable within the stored candidates)')
res = {}
for name, pred, gt in (('known', 'fitv1_ft.json', 'kt_test'), ('extrap', 'fitv1_wide.json', 'kt_test_wide'),
                       ('oracle_known', 'fit_gt.json', 'kt_test'), ('val', 'fitv1_val48.json', 'kt_val')):
    try:
        rows = load(pred, gt, 48 if name == 'val' else None); res[name] = dict(chosen=score(rows, tau), all=score(rows, 10), point=score(rows, 0))
        print(name, res[name])
    except FileNotFoundError as e:
        print(name, 'missing', e)
json.dump(res, open(os.path.join(R, 'results', 'setvalued.json'), 'w'), indent=1)
