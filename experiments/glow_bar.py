"""A stricter evidence bar for adding a glow, replayed offline on the stored structure tables (app.configs) of the
unified rule's dev runs. The local search is re-run on the evaluated structures only (a neighbour that was never evaluated
is unavailable); first check that the replay reproduces the stored decisions with the original rule.
Rules: 'add' = extra departure cost for switching a glow on that the proposer did not predict;
       'ratio' = a glow candidate is allowed only if its rest error / the same structure without glow < theta."""
import os, json, numpy as np
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R2 = os.path.join(ROOT, 'outputs')
SETS = [('wild dev2', 'data/kt_wild_dev2', 'outputs/dev/Y9.json', 'outputs/fontB_wilddev2.json'),
        ('wild dev40', 'data/kt_wild_dev', 'outputs/dev/X8.json', 'outputs/fontB_wilddev.json'),
        ('val48', 'data/kt_val', 'outputs/dev/V5.json', 'outputs/fitv1_val48.json')]


def struct(p):
    return (p['stroke']['w'] if p['stroke'] else 0, int(bool(p['shadow'])), int(bool(p['glow'])))


def replay(table, prior, lam=0.10, add=0.0, theta=None, ws=(0, 1, 2, 3, 4)):
    def raw(c):
        r = table.get(c)
        if r is None:
            return None
        if r['drop']:
            return raw((0 if 'stroke' in r['drop'] else c[0], 0 if 'shadow' in r['drop'] else c[1], 0 if 'glow' in r['drop'] else c[2]))
        return c, r['sel']

    def pen(c):
        x = raw(c)
        if x is None:
            return None
        c, sel = x
        n = sum(a != b for a, b in zip(c, prior))
        p = sel * (1 + lam * n + (add if c[2] and not prior[2] else 0))
        if theta is not None and c[2]:
            y = raw((c[0], c[1], 0))
            if y is not None and sel / y[1] >= theta:
                p = float('inf')
        return c, p
    cur = pen(tuple(prior))
    if cur is None or cur[1] == float('inf'):
        cur = pen((prior[0], prior[1], 0)) or cur
    while True:
        c = cur[0]
        nb = [(w, c[1], c[2]) for w in ws if w != c[0]] + [(c[0], 1 - c[1], c[2]), (c[0], c[1], 1 - c[2])]
        cand = [x for x in map(pen, nb) if x is not None]
        if not cand:
            break
        b = min(cand, key=lambda t: t[1])
        if b[1] >= cur[1]:
            break
        cur = b
    return cur[0]


def run(rule):
    out = {}
    for name, gtd, pf, inpf in SETS:
        P, I = json.load(open(os.path.join(ROOT, pf))), json.load(open(os.path.join(ROOT, inpf)))
        acc, rep, gacc, fp, fn, chg = [], [], [], 0, 0, []
        for k, v in P.items():
            a = v.get('app', {})
            if not a.get('configs') or not a.get('accepted'):
                continue
            table = {(c['w'], c['sh'], c['gl']): c for c in a['configs']}
            prior = struct(I[k]['program'])
            s0 = replay(table, prior)
            rep.append(s0 == struct(v['program']) or (s0[1:] == struct(v['program'])[1:]))
            s = replay(table, prior, **rule)
            g = struct(json.load(open(os.path.join(ROOT, gtd, k + '.json'))))
            gt = (g[0] > 0, g[1], g[2]); ps = (s[0] > 0, s[1], s[2])
            acc.append(np.mean([x == y for x, y in zip(gt, ps)])); gacc.append(gt[2] == ps[2])
            fp += (not gt[2]) and ps[2]; fn += gt[2] and not ps[2]
            if s != s0:
                chg.append(k)
        out[name] = dict(n=len(acc), replay=float(np.mean(rep)), fx=float(np.mean(acc)), glow=float(np.mean(gacc)), fp=int(fp), fn=int(fn), changed=chg)
    return out


if __name__ == '__main__':
    rules = [('U (lam .10)', {}), ('add +.10', dict(add=.10)), ('add +.20', dict(add=.20)), ('add +.40', dict(add=.40)),
             ('add +.90', dict(add=.90)), ('ratio .95', dict(theta=.95)), ('ratio .90', dict(theta=.90)),
             ('ratio .85', dict(theta=.85)), ('ratio .825', dict(theta=.825)), ('ratio .80', dict(theta=.80)),
             ('ratio .70', dict(theta=.70))]
    res = {}
    for n, r in rules:
        o = run(r); res[n] = o
        print(f'{n:12s} ' + ' | '.join(f"{k}: fx {v['fx']:.3f} glow {v['glow']:.3f} fp {v['fp']} fn {v['fn']} chg {len(v['changed'])} (replay {v['replay']:.2f}, n {v['n']})" for k, v in o.items()))
    json.dump(res, open(os.path.join(ROOT, 'results', 'glow_bar_dev.json'), 'w'), indent=1)
