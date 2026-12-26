"""Per-letter start times on the REAL Lottie sets from residual-invariant evidence. The final program's
glyphs are tracked with sprites cut from the clip's rest frame (as kt_delay / kt_app --sprite_track); each glyph's start = first
frame its track leaves its own rest value (experiments/absorb_law.onset). Scored like evaluation/eval_real.py (true units mapped to glyphs by
relative position): per-letter pattern error (after the median offset) vs the uniform program's i*stagger.
python experiments/real_thr.py run <clips_dir> <fitF.json> <out.json> [--shard i --nshard n]
python experiments/real_thr.py summary <clips_dir> <fitF.json> <out files...>"""
import os, sys, json, glob, argparse
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]


def run(a):
    import kt_fit as K
    import kt_app as A
    from kt_sprite import SpriteRenderer
    from absorb_law import onset
    dev = torch.device('cuda')
    inp = json.load(open(a.fit))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for j, c in enumerate(sorted(glob.glob(os.path.join(a.clips, 'clip_*.mp4')))):
        key = os.path.splitext(os.path.basename(c))[0]
        tf = os.path.join(ROOT, 'outputs', 'crit2', 'tracks_real', f"{os.path.basename(os.path.normpath(a.clips))}_{key}.pt")
        if j % a.nshard != a.shard or (key in res and os.path.exists(tf)) or key not in inp:
            continue
        prog = inp[key]['program']
        A.kt_render.VARIATION = prog.get('variation', A.VAR0)
        R = K.Renderer(prog, dev)
        if R.N == 0:
            res[key] = dict(err='no glyphs'); continue
        V = torch.tensor(K.load_video(c), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        S = SpriteRenderer(R, V[-1])
        th, _ = K.track(S, V)
        os.makedirs(os.path.dirname(tf), exist_ok=True); torch.save(dict(th=th.cpu()), tf)      # offline estimators
        res[key] = dict(onset=onset(th), n=R.N)
        json.dump(res, open(a.out, 'w'), indent=1)
        print(key, res[key]['onset'], flush=True)


def summary(clips, fit, outs):
    inp = json.load(open(fit)); R = {k: v for f in outs for k, v in json.load(open(f)).items()}
    rows = []
    for k, r in sorted(R.items()):
        if 'onset' not in r:
            continue
        g = json.load(open(os.path.join(clips, k + '.json'))); a = inp[k]['program']['anim']
        U = [u for u in g['units'] if u['start'] is not None]
        if len(U) < 2:
            continue
        n = r['n']; ts = np.array([u['start'] for u in U], float)
        j = np.round(np.linspace(0, n - 1, len(U))).astype(int)
        uni = j * a['stagger']
        on = np.array([r['onset'][i] if r['onset'][i] is not None else np.nan for i in j], float)
        ok = ~np.isnan(on)
        if ok.sum() < 2:
            continue
        pat = lambda p, t: float(np.mean(np.abs(p - t - np.median(p - t))))
        fill = np.where(ok, on, uni + np.nanmedian(on - uni))                  # undetected letters: uniform start, same offset
        rows.append(dict(key=k, uniform=pat(uni, ts), onset=pat(fill, ts), onset_det=pat(on[ok], ts[ok]), uniform_det=pat(uni[ok], ts[ok]),
                         detected=float(ok.mean())))
    for m in ('uniform', 'onset'):
        print(m, f"pattern {np.mean([x[m] for x in rows]):.2f}")
    d = np.array([x['onset'] - x['uniform'] for x in rows])
    rng = np.random.default_rng(0); b = np.percentile([rng.choice(d, len(d)).mean() for _ in range(5000)], [2.5, 97.5])
    print(f"n {len(rows)} onset - uniform {d.mean():+.2f} [{b[0]:+.2f}, {b[1]:+.2f}] lower {np.mean(d < 0):.2f} higher {np.mean(d > 0):.2f} "
          f"detected {np.mean([x['detected'] for x in rows]):.2f}")
    return rows


if __name__ == '__main__':
    if sys.argv[1] == 'summary':
        summary(sys.argv[2], sys.argv[3], sys.argv[4:])
    else:
        ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('clips'); ap.add_argument('fit'); ap.add_argument('out')
        ap.add_argument('--shard', type=int, default=0); ap.add_argument('--nshard', type=int, default=1)
        run(ap.parse_args())
