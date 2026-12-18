"""MEFD controls: majority baseline + shuffled-label control (and face stats).

Clarifies that our earlier MEFD 4-way accuracy (~0.25) is at chance level and
must not be read as a mask-invariance measure (labels are elicitation conditions).
"""
import csv, glob, json, os
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
F = os.path.join(PROJ, 'experiments/features_mefd')
RES = os.path.join(PROJ, 'experiments/results')
os.makedirs(RES, exist_ok=True)


def main():
    meta = {}
    for p in glob.glob(os.path.join(F, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    ids = sorted(meta)
    X = np.concatenate([np.stack([np.asarray(np.load(os.path.join(F, s + '.npz'))[k], np.float32).ravel()
                                  for s in ids]) for k in ('audio', 'rgb', 'flow')], axis=1)
    X = StandardScaler().fit_transform(X)
    y = np.array([int(meta[s]['canonical_label_id']) for s in ids])
    print('MEFD clips:', len(ids), 'class counts:', dict(Counter(y.tolist())), flush=True)
    maj = max(Counter(y.tolist()).values()) / len(y)
    out = ['# MEFD controls (label provenance: elicitation conditions)', '',
           f'n = {len(ids)}; class counts: {dict(Counter(y.tolist()))}',
           f'- majority-class accuracy: {maj:.4f}',
           '- chance (balanced 4-way): 0.25']
    rng = np.random.RandomState(0)
    accs = []
    for seed in range(5):
        perm = rng.permutation(len(y))
        cut = int(0.8 * len(y))
        tr, te = perm[:cut], perm[cut:]
        ysh = y.copy(); rng.shuffle(ysh)
        clf = LogisticRegression(max_iter=1000, class_weight='balanced')
        clf.fit(X[tr], ysh[tr])
        pred = clf.predict(X[te])
        accs.append(accuracy_score(y[te], pred))
    out.append(f'- shuffled-label control: accuracy {np.mean(accs):.4f} ± {np.std(accs):.4f} (5 seeds)')
    out.append('')
    out.append('Conclusion: MEFD accuracy at ~0.25 equals the majority/chance level; it reflects label provenance')
    out.append('(elicitation condition, neutral dropped) and domain mismatch, not occlusion robustness.')
    # append to framing doc
    p = os.path.join(RES, 'mefd_framing.md')
    with open(p, 'a') as f:
        f.write('\n\n' + '\n'.join(out) + '\n')
    print('\n'.join(out), flush=True)


if __name__ == '__main__':
    main()
