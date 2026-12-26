"""Per-glyph starts from the TRACKS ONLY. kt_fit.fit_delays (shared
curve, per-glyph start, BIC gate) on rest-relative tracks (th - th[last] + rest); the candidate with the lowest track cost wins
(uniform programs included); no image step.
[SHARD=i NSHARD=n] python experiments/track_delays.py law <law_s*.json ...>   controlled grid (tracks outputs/crit2/tracks/) | lawsum: merge + table
python experiments/track_delays.py real <clips_dir> <fitF.json>  real set (tracks outputs/crit2/tracks_real/<set>_<clip>.pt)"""
import os, sys, json, glob
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REST = torch.tensor([0, 0, 1, 0, 1.0], device=DEV)


def track_starts(th):
    """-> (per-glyph starts of the lowest-track-cost candidate, whether it is non-uniform)"""
    K.DELAY, K.DELAY_TRACK, K.DELAY_ALPHA = True, True, True
    th = th.to(DEV)
    best = min(K.fit_program(th - th[-1:] + REST), key=lambda c: c['track_cost'])
    K.DELAY = False
    n = th.shape[1]
    return (best['delays'] if best.get('delays') else [i * best['stagger'] for i in range(n)]), bool(best.get('delays'))


def pattern(st, true):
    d = np.array(st, float) - np.array(true, float)
    return float(np.abs(d - np.median(d)).mean())


def law(files):
    """scores this shard's tracks (env SHARD / NSHARD), cached per condition in outputs/crit2/track_delays_law_s<SHARD>.json"""
    sh, ns = int(os.environ.get('SHARD', 0)), int(os.environ.get('NSHARD', 1))
    out = os.path.join(ROOT, 'outputs', 'crit2', f'track_delays_law_s{sh}.json')
    rows = json.load(open(out)) if os.path.exists(out) else []
    done = {(r['key'], r['J'], r['delta']) for r in rows}
    for i, p in enumerate(sorted(glob.glob(os.path.join(ROOT, 'outputs', 'crit2', 'tracks', '*.pt')))):
        key, J, dl = os.path.basename(p)[:-3].rsplit('_', 2); J, dl = int(J[1:]), int(dl[1:])
        if i % ns != sh or (key, J, dl) in done:
            continue
        z = torch.load(p); st, nonuni = track_starts(z['th'])
        rows.append(dict(key=key, J=J, delta=dl, track=pattern(st, z['true']), track_nonuni=nonuni))
        json.dump(rows, open(out, 'w'), indent=1)
    law_summary(files)


def law_summary(files):
    T3 = {k: v for f in files for k, v in json.load(open(f)).items()}
    rows = list({(r['key'], r['J'], r['delta']): r for f in sorted(glob.glob(os.path.join(ROOT, 'outputs', 'crit2', 'track_delays_law_s*.json')))
                 for r in json.load(open(f))}.values())                                     # shards may overlap: one row per condition
    for r in rows:
        m = [x for x in T3.get(r['key'], []) if x['J'] == r['J'] and x['delta'] == r['delta']]
        if m:
            r.update(uniform=m[0]['uniform']['pattern'], delays=m[0]['delays']['pattern'], onset=m[0]['onset']['pattern'])
    json.dump(rows, open(os.path.join(ROOT, 'outputs', 'crit2', 'track_delays_law.json'), 'w'), indent=1)
    print(f"{len({r['key'] for r in rows})} clips; mean pattern error (frames): Track-only [lower than uniform %] / image-picked per-glyph / uniform")
    for dl in sorted({r['delta'] for r in rows}):
        line = [f'delta {dl}px']
        for J in sorted({r['J'] for r in rows}):
            S = [r for r in rows if r['J'] == J and r['delta'] == dl and 'uniform' in r]
            if S:
                line.append(f"J{J}: T {np.mean([r['track'] for r in S]):.2f}[{100 * np.mean([r['track'] < r['uniform'] for r in S]):.0f}] "
                            f"D {np.mean([r['delays'] for r in S]):.2f} U {np.mean([r['uniform'] for r in S]):.2f} (n {len(S)})")
        print(' | '.join(line))


def real(clips, fit):
    inp = json.load(open(fit)); set_ = os.path.basename(os.path.normpath(clips)); rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'outputs', 'crit2', 'tracks_real', f'{set_}_clip_*.pt'))):
        k = os.path.basename(p)[len(set_) + 1:-3]
        g = json.load(open(os.path.join(clips, k + '.json'))); a = inp[k]['program']['anim']
        U = [u for u in g['units'] if u['start'] is not None]
        if len(U) < 2:
            continue
        th = torch.load(p)['th']; n = th.shape[1]
        st, nonuni = track_starts(th)
        ts = np.array([u['start'] for u in U], float); j = np.round(np.linspace(0, n - 1, len(U))).astype(int)
        rows.append(dict(key=k, uniform=pattern(j * a['stagger'], ts), track=pattern(np.array(st)[j], ts), nonuni=nonuni))
    d = np.array([r['track'] - r['uniform'] for r in rows])
    rng = np.random.default_rng(0); b = np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5])
    print(f"{set_}: n {len(rows)} uniform program {np.mean([r['uniform'] for r in rows]):.2f} track-only {np.mean([r['track'] for r in rows]):.2f} "
          f"diff {d.mean():+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] lower {np.mean(d < 0):.2f} higher {np.mean(d > 0):.2f} non-uniform chosen {np.mean([r['nonuni'] for r in rows]):.2f}")
    json.dump(rows, open(os.path.join(ROOT, 'outputs', 'crit2', f'track_delays_{set_}.json'), 'w'), indent=1)


if __name__ == '__main__':
    {'law': lambda: law(sys.argv[2:]), 'lawsum': lambda: law_summary(sys.argv[2:])}.get(sys.argv[1], lambda: real(sys.argv[2], sys.argv[3]))()
