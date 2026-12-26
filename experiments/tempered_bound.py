"""Bound on every pixel-error rule for adding an effect. Tempered likelihoods (any learning rate), BIC and fixed thresholds all
accept an effect when err(with) / err(without) is below some tau, so the best tau chosen WITH the labels (oracle) bounds them all.
Decisions: results/absorption.json (wild dev clips, true program drawn by Chromium + H.264 at CRF 20 / 40, font size off by
delta px; present effects vs the best fake one). Per delta: oracle balanced accuracy and its tau, AUC of -ratio, and the 0.95 rule.
python experiments/tempered_bound.py -> results/tempered_oracle.json"""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))


def roc_auc_score(y, s):                                                      # P(score of a present > score of an absent)
    a, b = s[y][:, None], s[~y][None]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def main():
    R = json.load(open(os.path.join(HERE, '..', 'results', 'absorption.json')))
    bal = lambda y, acc: 0.5 * (np.mean(acc[y]) + np.mean(~acc[~y]))
    out = {}
    for dl in sorted(set(r['delta'] for r in R)):
        S = [r for r in R if r['delta'] == dl]
        y = np.array([r['present'] for r in S]); x = np.array([r['ratio'] for r in S])
        ts = np.r_[np.unique(x), x.max() + 1]
        b = [bal(y, x < t) for t in ts]; i = int(np.argmax(b))
        acc = x < 0.95
        out[str(dl)] = dict(n_pos=int(y.sum()), n_neg=int((~y).sum()), oracle_bal=float(b[i]), oracle_tau=float(ts[i]),
                            auc=roc_auc_score(y, -x), rule095=float(bal(y, acc)), fake_accept_095=float(np.mean(acc[~y])),
                            true_recall_095=float(np.mean(acc[y])))
        print(dl, json.dumps(out[str(dl)]))
    json.dump(out, open(os.path.join(HERE, '..', 'results', 'tempered_oracle.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
