"""Checks for per-glyph start times (anim['delays']).
 1 equivalence: delays = i*stagger renders the same frames as the uniform program (PIL, Chromium, torch program_theta)
 2 recovery on synthetic clips with the TRUE appearance: kt_test programs whose glyph starts are jittered (i*stagger + U{-J..J})
   or left uniform (J = 0), rendered by PIL + mp4v like kt_test; track -> program search with / without fit_delays -> verify.
   Reports per-glyph start error (frames), motion re-render PSNR, and how often a delayed program is chosen.
python experiments/delay_check.py <out.json> [n_clips] [jitter]"""
import os, sys, json, copy, glob
import numpy as np, torch, cv2
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_render import render
KT_TMP = os.environ.get('KT_TMP', '/tmp')                     # scratch files (videos, renders)


def psnr(a, b):
    return float(10 * np.log10(255 ** 2 / max(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2), 1e-6)))


def equivalence(g, dev):
    n = sum(c != ' ' for c in g['text'])
    d = copy.deepcopy(g); d['anim']['delays'] = [i * g['anim']['stagger'] for i in range(n)]
    out = dict(pil=float(np.abs(render(copy.deepcopy(g)).astype(int) - render(copy.deepcopy(d)).astype(int)).max()))
    from kt_css import render_css
    out['css'] = float(np.abs(render_css(g).astype(int) - render_css(d).astype(int)).max())
    R = K.Renderer({k: g[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}, dev)
    a, tr = g['anim'], g['anim']['tracks']
    c = [tr.get('dx', 0.0), tr.get('dy', 0.0), tr.get('scale0', 1.0), tr.get('rot0', 0.0), tr.get('alpha0', 1.0)]
    x0 = K.program_theta(R, g['T'], a['easing'], a['stagger'], a['dur'], c, dev)
    x1 = K.program_theta(R, g['T'], a['easing'], a['stagger'], a['dur'], c, dev, d['anim']['delays'])
    out['torch'] = float((x0 - x1).abs().max())
    return out


def recover(g, rng, J, dev, tmp):
    n = sum(c != ' ' for c in g['text'])
    g = copy.deepcopy(g); a = g['anim']
    true = [i * a['stagger'] + (int(rng.integers(-J, J + 1)) if J else 0) for i in range(n)]
    if J:
        a['delays'] = true
    fr = render(copy.deepcopy(g))
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), g['fps'], (fr.shape[2], fr.shape[1]))
    for f in fr:
        vw.write(np.ascontiguousarray(f[..., ::-1]))
    vw.release()
    V = torch.tensor(K.load_video(tmp), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
    R = K.Renderer({k: g[k] for k in K.APP_KEYS + ('canvas', 'fps', 'T')}, dev)
    th, _ = K.track(R, V)
    row = dict(n=n, true=true, jitter=J)
    for name, flag in (('uniform', False), ('delays', True)):
        K.DELAY = flag
        best, cands = K.verify(R, V, K.fit_program(th))
        p = K.to_program(g, best)
        st = p['anim'].get('delays') or [i * p['anim']['stagger'] for i in range(n)]
        row[name] = dict(start_err=float(np.mean(np.abs(np.array(st) - np.array(true)))), psnr=psnr(fr, render(copy.deepcopy(p))),
                         chosen_delay=bool(best.get('delay')), n_delay_cands=sum(bool(c.get('delay')) for c in cands),
                         easing=best['easing'], stagger=best['stagger'], dur=best['dur'], delays=p['anim'].get('delays'))
    K.DELAY = False
    return row


def main():
    out, n, J = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12, int(sys.argv[3]) if len(sys.argv) > 3 else 3
    dev = torch.device('cuda'); rng = np.random.default_rng(0)
    files = sorted(glob.glob(os.path.join(ROOT, 'data', 'kt_val', 'clip_*.json')))
    files = [f for f in files if sum(c != ' ' for c in json.load(open(f))['text']) >= 3][:n]
    tmp = f'{KT_TMP}/delay_check_{os.getpid()}.mp4'
    res = dict(equivalence={}, rows=[])
    for f in files[:3]:
        g = json.load(open(f)); g.pop('renderer', None); g.pop('codec', None)
        res['equivalence'][os.path.basename(f)] = equivalence(g, dev)
    print('equivalence (max abs diff):', res['equivalence'], flush=True)
    for f in files:
        g = json.load(open(f)); g.pop('renderer', None); g.pop('codec', None)
        for j in (0, J):
            r = recover(g, rng, j, dev, tmp); r['key'] = os.path.basename(f)[:-5]; res['rows'].append(r)
            print(r['key'], 'J', j, {k: {q: r[k][q] for q in ('start_err', 'psnr', 'chosen_delay', 'n_delay_cands')} for k in ('uniform', 'delays')}, flush=True)
        json.dump(res, open(out, 'w'), indent=1)
    for j in (0, J):
        R = [r for r in res['rows'] if r['jitter'] == j]
        print(f'J {j} n {len(R)}: ' + ' | '.join(f"{m} start err {np.mean([r[m]['start_err'] for r in R]):.2f} PSNR {np.median([r[m]['psnr'] for r in R]):.1f} "
                                                f"delayed chosen {np.mean([r[m]['chosen_delay'] for r in R]):.2f}" for m in ('uniform', 'delays')))


if __name__ == '__main__':
    main()
