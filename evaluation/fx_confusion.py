"""effect confusion of appearance-stage outputs: python fx_confusion.py <gt_dir> name=pred.json ..."""
import sys, json, collections, numpy as np
gt = sys.argv[1]
for arg in sys.argv[2:]:
    n, p = arg.split('=')
    W = json.load(open(p)); c = collections.Counter(); acc = {e: [] for e in ('stroke', 'shadow', 'glow')}
    for k, v in W.items():
        g = json.load(open(f'{gt}/{k}.json')); q = v['program']
        for e in acc:
            c[(e, g[e] is not None, q[e] is not None)] += 1; acc[e].append((g[e] is not None) == (q[e] is not None))
    fp = lambda e: f"{c[(e, False, True)]}/{c[(e, False, True)] + c[(e, False, False)]}"
    fn = lambda e: f"{c[(e, True, False)]}/{c[(e, True, False)] + c[(e, True, True)]}"
    a = [v.get('app', {}) for v in W.values()]
    sec = np.median([x['sec'] for x in a if 'sec' in x]) if any('sec' in x for x in a) else float('nan')
    ev = np.mean([len(x['configs']) for x in a if 'configs' in x]) if any('configs' in x for x in a) else float('nan')
    eng = collections.Counter(x['engine']['pick'] for x in a if 'engine' in x)
    print(f"{n:10s} fx {np.mean(sum(acc.values(), [])):.3f} (stroke {np.mean(acc['stroke']):.2f} shadow {np.mean(acc['shadow']):.2f} glow {np.mean(acc['glow']):.2f}) | false+ stroke {fp('stroke')} shadow {fp('shadow')} glow {fp('glow')}"
          f" | missed stroke {fn('stroke')} shadow {fn('shadow')} glow {fn('glow')} | {sec:.0f} s/clip, {ev:.1f} evals" + (f" | engine {dict(eng)}" if eng else ''))
