"""Identifiability ceiling of effect decisions. Base = the TRUE program (motion, layout, colours perfect), rendered by the
set's engine, re-encoded with the set's codec (H.264 at the rate-matched CRF, or mp4v), compared with the video on rest frames.
 present effect e : ratio = err(true program) / err(true program without e)       -> identifiable if ratio < THETA
 absent effect e  : best fake e added to the true program and tuned in the engine (shadow / glow from generic starts, outline:
                    width 1-2 x 4 colours) -> ratio = err(with fake) / err(true)  -> identifiable (as absent) if ratio >= THETA
Then the method's decisions (pred.json) are scored separately on identifiable and non-identifiable effects.
python experiments/identifiability.py <clips> <pred.json> <out.json> <engine pil|css> [procs]"""
import os, sys, json, copy, numpy as np, torch
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
GENERIC = dict(shadow=(dict(dx=2, dy=2, blur=1.0, alpha=0.5), dict(dx=-2, dy=2, blur=1.0, alpha=0.5)), glow=(dict(r=4.0, alpha=0.5),))
ENG = 'css'


def work(a):
    import kt_app as A, kt_fit as K, kt_render
    clip = a
    g = json.load(open(clip + '.json')); codec_info = g.pop('codec', None); g.pop('renderer', None)
    V = torch.tensor(K.load_video(clip + '.mp4'), dtype=torch.float32).permute(0, 3, 1, 2) / 255.
    h264 = bool(codec_info) and 'x264' in codec_info.get('name', '')
    A.VSIZE = os.path.getsize(clip + '.mp4') if h264 else None
    rest = A.rest_frames(g, V.shape[0]); target = V[rest].mean(0)

    def render(p):
        if ENG == 'css':
            return A.engine_render(p, V.device)
        return torch.tensor(kt_render.render(copy.deepcopy(p)), dtype=torch.float32).permute(0, 3, 1, 2) / 255.

    def err(p):
        x = render(p)
        c = ('avc1', g['fps'], A.rate_crf(x, ('avc1', g['fps']))) if h264 else ('mp4v', g['fps'])
        return A.codec_err(x, V, c, rest)

    def rest_err(p):                                   # engine rest-frame error, for tuning
        if ENG == 'css':
            return float(((A.engine_rest(p, V.device) - target) ** 2).mean())
        q = dict(p, T=1, anim=dict(stagger=0, dur=1, easing='linear', tracks={}))
        return float(((render(q)[0] - target) ** 2).mean())

    def tune(p, e):
        if ENG == 'css':
            return min((A.refine_fx(dict(p, **{e: copy.deepcopy(s)}), target, V.device) for s in GENERIC[e]), key=lambda t: t[1])[0]
        best = None
        for s in GENERIC[e]:                           # proxy engine: small coordinate search on the rest frame
            q = dict(p, **{e: copy.deepcopy(s)}); b = rest_err(q)
            for _ in range(2):
                for k, st in ((('dx', 1), ('dy', 1), ('blur', .5), ('alpha', .1)) if e == 'shadow' else (('r', 1.), ('alpha', .1))):
                    for d in (st, -st):
                        r = copy.deepcopy(q); r[e][k] = max(0.05 if k in ('alpha', 'r') else -8, r[e][k] + d); l = rest_err(r)
                        if l < b: q, b = r, l
            best = q if best is None or b < rest_err(best) else best
        return best
    base = err(g); rows = []
    for e in ('stroke', 'shadow', 'glow'):
        if g[e] is not None:
            rows.append(dict(clip=os.path.basename(clip), fx=e, present=True, ratio=base / max(err(dict(g, **{e: None})), 1e-12)))
        else:
            if e == 'stroke':
                cols = [g['bg'], [0, 0, 0], [int(c * .5) for c in g['color']], [int(c * .6) for c in g['bg']]]
                cands = [dict(g, stroke=dict(w=w, color=c)) for w in (1, 2) for c in cols]
                q = min(cands, key=rest_err)
            else:
                q = tune(g, e)
            rows.append(dict(clip=os.path.basename(clip), fx=e, present=False, ratio=err(q) / max(base, 1e-12)))
    return rows


if __name__ == '__main__':
    clips, pred, out, ENG = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], sys.argv[4]
    with Pool(int(sys.argv[5]) if len(sys.argv) > 5 else 16) as p:
        R = [r for rr in p.map(work, [os.path.join(clips, k) for k in sorted(pred)]) for r in rr]
    json.dump(R, open(out, 'w'), indent=1)
    for TH in (0.95, 0.9, 0.85):
        ident = [(r['ratio'] < TH) if r['present'] else (r['ratio'] >= TH) for r in R]
        hit = [(pred[r['clip']]['program'][r['fx']] is not None) == r['present'] for r in R]
        I = np.array(ident); H = np.array(hit)
        print(f"theta {TH}: identifiable {I.mean():.2f} of {len(R)} effect decisions | method acc on identifiable {H[I].mean():.3f}, "
              f"on non-identifiable {H[~I].mean():.3f} | overall {H.mean():.3f}")
        for e in ('stroke', 'shadow', 'glow'):
            m = np.array([r['fx'] == e for r in R])
            print(f"   {e:6s} identifiable {I[m].mean():.2f} | acc ident {H[m & I].mean() if (m & I).any() else float('nan'):.3f} non-ident {H[m & ~I].mean() if (m & ~I).any() else float('nan'):.3f}")
