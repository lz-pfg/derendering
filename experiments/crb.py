"""Cramer-Rao bound of the continuous start values (dx, dy, scale0, rot0, alpha0) of a kinetic-typography program under the
clip's own codec noise, through the differentiable renderer, compared with the errors of our motion fit.
For each known-font test clip: true appearance and true (easing, stagger, duration); J = d render / d start values by central
differences on the PyTorch renderer (kt_fit.Renderer + kt_grad.theta with a one-hot easing); sigma^2 = MSE between the true
render and the video (codec noise); Fisher information F = J^T J / sigma^2; CRB std = sqrt(diag F^-1).
Errors: |fitted - true| from the oracle-appearance motion fit (outputs/fit_gt.json) on clips whose easing, stagger and duration are exact.
python experiments/crb.py <out.json> [n]"""
import os, sys, json
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
import kt_fit as K
from kt_grad import theta
from kt_render import EASINGS
NAMES = ('dx', 'dy', 'scale0', 'rot0', 'alpha0'); REST = dict(dx=0., dy=0., scale0=1., rot0=0., alpha0=1.)
EPS = dict(dx=0.5, dy=0.5, scale0=0.01, rot0=0.5, alpha0=0.01)


def main():
    out, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 200
    dev = torch.device('cuda'); D = os.path.join(ROOT, 'data', 'kt_test')
    fit = json.load(open(os.path.join(ROOT, 'outputs', 'fit_gt.json'))); rows = []
    for k in sorted(fit)[:n]:
        g = json.load(open(os.path.join(D, k + '.json'))); a = g['anim']; p = fit[k]['program']['anim']
        V = torch.tensor(K.load_video(os.path.join(D, k + '.mp4')), dtype=torch.float32, device=dev).permute(0, 3, 1, 2) / 255.
        R = K.Renderer({q: g[q] for q in K.APP_KEYS + ('canvas', 'fps', 'T')}, dev)
        if R.N == 0:
            continue
        T = V.shape[0]; wl = torch.full((len(EASINGS),), -50., device=dev); wl[EASINGS.index(a['easing'])] = 50.
        S, Dd = torch.tensor(float(a['stagger']), device=dev), torch.tensor(float(a['dur']), device=dev)
        ctrue = {q: float(a['tracks'].get(q, REST[q])) for q in NAMES}
        def render(c):
            with torch.no_grad():
                return R.render(theta(R, T, wl, S, Dd, torch.tensor([c[q] for q in NAMES], device=dev), dev))
        x0 = render(ctrue); sig2 = float(((x0 - V[:len(x0)]) ** 2).mean())
        active = [q for q in NAMES if q in a['tracks']]
        J = []
        for q in active:
            cp, cm = dict(ctrue), dict(ctrue); cp[q] += EPS[q]; cm[q] -= EPS[q]
            J.append(((render(cp) - render(cm)) / (2 * EPS[q])).flatten())
        J = torch.stack(J, 1).double()
        Fi = (J.T @ J / sig2).cpu().numpy()
        crb = np.sqrt(np.clip(np.diag(np.linalg.pinv(Fi)), 0, None))
        exact = p['easing'] == a['easing'] and p['stagger'] == a['stagger'] and p['dur'] == a['dur']
        for i, q in enumerate(active):
            est = float(p['tracks'].get(q, REST[q]))
            rows.append(dict(key=k, track=q, true=ctrue[q], est=est, err=abs(est - ctrue[q]), crb=float(crb[i]), sigma2=sig2,
                             exact_timing=exact, cond=float(np.linalg.cond(Fi))))
        print(k, sig2, [(r['track'], round(r['crb'], 4), round(r['err'], 3)) for r in rows if r['key'] == k], flush=True)
    json.dump(rows, open(out, 'w'), indent=1)
    from scipy.stats import spearmanr
    E = [r for r in rows if r['exact_timing']]
    print(f'{len(E)} start values on clips with exact timing (of {len(rows)})')
    for q in NAMES:
        Q = [r for r in E if r['track'] == q]
        if len(Q) < 5:
            continue
        c = np.array([r['crb'] for r in Q]); e = np.array([r['err'] for r in Q])
        print(f"{q:7s} n {len(Q):3d} | CRB std median {np.median(c):.4f} | |err| median {np.median(e):.4f} | err <= 3 CRB on "
              f"{np.mean(e <= 3 * c):.2f} | Spearman(CRB, err) {spearmanr(c, e).correlation:.2f}")


if __name__ == '__main__':
    main()
