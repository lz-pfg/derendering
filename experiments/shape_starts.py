"""Start times under ONE definition for every method. The ground truth's start = first frame the unit is visible and differs
from rest; method/kt_shapes.track_starts applies that rule to the per-frame tracks (thr baseline). Here the same rule is applied
to each program's own per-object motion (program-implied start), so programs and the threshold baseline are compared alike.
python experiments/shape_starts.py <kt_shapes out.json> [<out.json>]"""
import os, sys, json
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from kt_render import ease
D = os.path.join(HERE, '..', 'data', 'kt_shapes')
THR = np.array([1.0, 1.0, 0.02, 2.0, 0.05])


def centres(masks, H, W, pad=6):                         # as kt_shapes.ShapeSprites
    out = []
    for m in masks:
        md = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(md)
        r0, r1 = max(0, ys.min() - pad), min(H, ys.max() + 1 + pad); a0, a1 = max(0, xs.min() - pad), min(W, xs.max() + 1 + pad)
        out.append(((a0 + a1) / 2, (r0 + r1) / 2))
    return out


def orders(cs, W, H):                                    # as kt_shapes.orders
    X, Y = np.array([c[0] for c in cs]), np.array([c[1] for c in cs])
    r, ang = np.hypot(X - W / 2, Y - H / 2), np.arctan2(Y - H / 2, X - W / 2)
    keys = dict(x=X + 1e-3 * Y, xr=-X + 1e-3 * Y, y=Y + 1e-3 * X, yr=-Y + 1e-3 * X, out=r, inw=-r, cw=ang, ccw=-ang)
    out = {}
    for n, v in keys.items():
        p = tuple(int(j) for j in np.argsort(v, kind='stable'))
        if p not in out.values():
            out[n] = p
    return out


def implied(b, T, n_part, perm):
    """per-object start (in program order) by the ground-truth rule on the program's motion"""
    st = np.array(b['delays_prog'])
    c = b['c']
    cv = np.array(c, float) if isinstance(c[0], list) else np.repeat(np.array(c, float)[:, None], n_part, 1)   # [5,N]
    out = []
    for j in range(n_part):
        th = []
        for f in range(T):
            t = min(max((f - st[j]) / max(b['dur'], 1), 0), 1); p = ease(b['easing'], t)
            th.append([cv[0, j] * (1 - p), cv[1, j] * (1 - p), cv[2, j] + (1 - cv[2, j]) * p, cv[3, j] * (1 - p), cv[4, j] + (1 - cv[4, j]) * t])
        th = np.array(th)
        mov = (np.abs(th - [0, 0, 1, 0, 1]) > THR).any(1) & (th[:, 4] > 0.2) & (th[:, 2] > 0.05)
        f = np.nonzero(mov)[0]
        out.append(int(f[0]) if len(f) else None)
    return out


if __name__ == '__main__':
    R = json.load(open(sys.argv[1])); rows = []
    for k, r in sorted(R.items()):
        if 'err' in r:
            continue
        g = json.load(open(os.path.join(D, k + '.json'))); z = np.load(os.path.join(D, k + '.npz')); T = g['T']
        U = [j for j, u in enumerate(g['units']) if u['start'] is not None and u['end'] is not None and u['end'] <= T - 4]
        if len(U) < 2:
            continue
        masks = list(z['masks']); part = r['part']; H, W = masks[0].shape
        perm = orders(centres([masks[n] for n in part], H, W), W, H)[r['order']]
        row = dict(key=k)
        for tag in ('uni', 'del'):
            b = dict(r[tag]); st_obj = b['starts']                           # object index (None = not taking part)
            b['delays_prog'] = [st_obj[part[q]] for q in perm]               # program order
            imp = implied(b, T, len(part), perm)
            start = [None] * len(masks)
            for q, j in enumerate(perm):
                start[part[j]] = imp[q]
            p = [start[j] for j in U]; t = [g['units'][j]['start'] for j in U]
            ok = [x is not None for x in p]
            if sum(ok) >= 2:
                d = np.array([a - c for a, c, o in zip(p, t, ok) if o], float)
                row[tag + '_start'] = float(np.abs(d).mean()); row[tag + '_pattern'] = float(np.abs(d - np.median(d)).mean())
        p = [r['thr']['starts'][j] for j in U]; t = [g['units'][j]['start'] for j in U]; ok = [x is not None for x in p]
        if sum(ok) >= 2:
            d = np.array([a - c for a, c, o in zip(p, t, ok) if o], float)
            row['thr_start'] = float(np.abs(d).mean()); row['thr_pattern'] = float(np.abs(d - np.median(d)).mean())
        rows.append(row)
    s = {}
    for m in ('uni', 'del', 'thr'):
        v = [x for x in rows if x.get(m + '_pattern') is not None]
        s[m] = dict(n=len(v), start=float(np.mean([x[m + '_start'] for x in v])), pattern=float(np.mean([x[m + '_pattern'] for x in v])))
    for m in ('uni', 'del'):
        P = [(x[m + '_pattern'], x['thr_pattern']) for x in rows if x.get(m + '_pattern') is not None and x.get('thr_pattern') is not None]
        s[m + '_vs_thr'] = dict(n=len(P), lower=float(np.mean([a < b for a, b in P])), higher=float(np.mean([a > b for a, b in P])))
    print(json.dumps(s))
    if len(sys.argv) > 2:
        json.dump(dict(summary=s, rows=rows), open(sys.argv[2], 'w'), indent=1)
