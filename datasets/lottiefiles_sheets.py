"""Contact sheets of LottieFiles candidates (textanim.json + stage2 passes) for the by-eye review: 8 frames per file with lottie-web,
on mid grey (text may be white or black), one row per file with its id. -> data/lottie_real/sheets/sheet_XX.png (10 rows each)
python datasets/lottiefiles_sheets.py"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, cv2
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', d) for d in
                ('renderer', 'method', 'proposer', 'datasets', 'evaluation', 'baselines', 'experiments', 'paper')]
from render_lottieweb import LW
D = os.path.join(HERE, '..', 'data', 'lottie_real'); O = os.path.join(D, 'sheets'); CW = 240


def strip(r, k):
    L = json.load(open(os.path.join(D, 'json', k + '.json')))
    s = CW / L['w']
    n = int(r.load(L, s)); A = r.frames(L, np.linspace(0, max(n - 1, 0), 8).round(), s)
    rgb = A[..., :3] * A[..., 3:] + 0.5 * (1 - A[..., 3:])
    im = (np.concatenate(list(rgb), 1)[..., ::-1] * 255).astype(np.uint8)
    im = cv2.resize(im, (8 * CW, int(im.shape[0] * 8 * CW / im.shape[1])))[:160]
    lab = np.full((im.shape[0], 110, 3), 255, np.uint8)
    cv2.putText(lab, k, (4, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    cv2.putText(lab, f'{n} fr', (4, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    return np.concatenate([lab, im], 1)


_R = None


def job(k):
    global _R
    if _R is None:
        _R = LW()
    try:
        return k, strip(_R, k)
    except Exception as e:
        return k, str(e)[:100]


if __name__ == '__main__':
    os.makedirs(O, exist_ok=True)
    A = json.load(open(os.path.join(D, 'textanim.json')))
    S = json.load(open(os.path.join(D, 'stage2.json')))
    ks = sorted(A) + sorted(k for k, v in S.items() if v.get('ok'))
    done = json.load(open(os.path.join(O, 'index.json'))) if os.path.exists(os.path.join(O, 'index.json')) else {}
    ks = [k for k in ks if k not in done]
    rows = []; start = len(set(done.values()))
    with Pool(8) as p:
        for k, im in p.imap(job, ks):
            if isinstance(im, str):
                print('fail', k, im, flush=True)
            else:
                rows.append((k, im)); print('ok', k, flush=True)
    for i in range(0, len(rows), 10):
        part = rows[i:i + 10]; name = f'sheet_{start + i // 10:02d}.png'
        cv2.imwrite(os.path.join(O, name), np.concatenate([np.pad(p, ((0, 4), (0, 8 * CW + 110 - p.shape[1]), (0, 0)), constant_values=255) for _, p in part], 0))
        done.update({k: name for k, _ in part})
    json.dump(done, open(os.path.join(O, 'index.json'), 'w'), indent=0)
    print(len(rows), 'rows ->', O)
