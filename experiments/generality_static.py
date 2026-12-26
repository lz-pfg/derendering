"""Is effect non-identifiability specific to our video setting? Static stylised-text de-rendering (one rest frame, the
setting of De-rendering Stylized Texts): the true program's rest pose is drawn by Chromium (or by the proxy itself, control)
and JPEG-compressed (q 75); the proxy (PIL, true layout and colours) fits every effect structure (outline 0-4 x shadow x glow,
continuous params by gradient, as in the method). Reports
  ratio  = error with the TRUE effects (true params, in the proxy) / error of the best fitted structure  (>1: something fake fits better)
  acc    = effect-presence accuracy of the lowest-error structure (pure pixel error) and with an Occam cost per effect
python experiments/generality_static.py <clips_dir_with_gt_json> <n> <out.json> [procs]"""
import os, sys, json, copy, glob, numpy as np, torch, cv2
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]


def work(path):
    torch.set_num_threads(1)
    import kt_app as A, kt_render
    from kt_css import render_css
    g = json.load(open(path)); g.pop('renderer', None); g.pop('codec', None)
    rest = dict(g, T=1, anim=dict(stagger=0, dur=1, easing='linear', tracks={}))
    out = dict(clip=os.path.basename(path)[:-5], gt=[g['stroke']['w'] if g['stroke'] else 0, int(bool(g['shadow'])), int(bool(g['glow']))])
    for cond, img in (('browser', render_css(copy.deepcopy(rest))[0]), ('proxy', kt_render.render(copy.deepcopy(rest))[0])):
        ok, b = cv2.imencode('.jpg', img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 75])
        I = cv2.imdecode(b, cv2.IMREAD_COLOR)[..., ::-1]
        V = torch.tensor(I.copy(), dtype=torch.float32).permute(2, 0, 1)[None] / 255.
        res = {}
        for w in range(5):
            AR = A.AppRenderer(rest, w, 'cpu')
            th = torch.tensor([0., 0., 1., 0., 1.]).repeat(1, AR.N, 1)
            for sh in (0, 1):
                for gl in (0, 1):
                    P = A.fit_cont(AR, th, V, A.init_effects(AR, th, V, A.init_params(dict(rest, shadow=None, glow=None), sh, gl, 'cpu'), dict(rest, shadow=None, glow=None)),
                                   steps=((0.1, 40), (0.03, 30)))
                    res[(w, sh, gl)] = A.img_loss(AR, th, V, P)
        wt = out['gt'][0]
        AR = A.AppRenderer(rest, wt, 'cpu'); th = torch.tensor([0., 0., 1., 0., 1.]).repeat(1, AR.N, 1)
        true = A.img_loss(AR, th, V, A.init_params(rest, int(bool(g['shadow'])), int(bool(g['glow'])), 'cpu'))
        out[cond] = dict(table={f'{k[0]}{k[1]}{k[2]}': v for k, v in res.items()}, true=true)
    return out


def pick(table, pen):
    k = min(table, key=lambda s: table[s] * (1 + pen * ((s[0] != '0') + (s[1] == '1') + (s[2] == '1'))))
    return [int(k[0]) > 0, k[1] == '1', k[2] == '1']


if __name__ == '__main__':
    src, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob(os.path.join(src, 'clip_*.json')))[:n]
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 16) as p:
        R = list(p.imap(work, files))
    json.dump(R, open(out, 'w'), indent=1)
    for cond in ('browser', 'proxy'):
        ratio = np.array([r[cond]['true'] / min(r[cond]['table'].values()) for r in R])
        line = f'{cond:8s} n {len(R)} | true-effects error / best fitted: median {np.median(ratio):.3f}, >1 on {np.mean(ratio > 1):.2f}'
        for pen in (0.0, 0.03, 0.10):
            acc = np.mean([np.mean([a == b for a, b in zip(pick(r[cond]['table'], pen), [r['gt'][0] > 0, bool(r['gt'][1]), bool(r['gt'][2])])]) for r in R])
            line += f' | acc pen {pen:.2f} {acc:.3f}'
        print(line)
