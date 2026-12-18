"""Train on ALL v2 near-frontal clips (no held-out split) and test on MEFD (masked faces).

Features: light CPU features (text TF-IDF, audio log-mel stats, RGB ResNet18, Farneback flow).
Metrics on MEFD: 4-class (happy/sad/angry/fearful) accuracy / UAR / macro-F1 + confusion;
also 7-class behavior and a v2 sanity check on the original v2 test split.
"""
import csv, glob, json, os
from collections import Counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
V2F = os.path.join(EXP, 'features_v2_light')
MEF = os.path.join(EXP, 'features_mefd')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
CANON = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}
NAMES = {v: k for k, v in CANON.items()}
MEFD_CLASSES = ['happy', 'sad', 'angry', 'fearful']


def load(featdir):
    meta = {}
    for p in glob.glob(os.path.join(featdir, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    feats = {}
    for sid in list(meta):
        p = os.path.join(featdir, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            feats[sid] = {k: z[k] for k in ('rgb', 'flow', 'audio')}
        else:
            meta.pop(sid, None)
    return meta, feats


def blocks(meta, feats, ids):
    audio = StandardScaler().fit_transform(np.stack([feats[s]['audio'] for s in ids]))
    rgb = StandardScaler().fit_transform(np.stack([feats[s]['rgb'] for s in ids]))
    flow = StandardScaler().fit_transform(np.stack([feats[s]['flow'] for s in ids]))
    return audio, rgb, flow


def main():
    tr_meta, tr_feats = load(V2F)
    tr_ids = sorted(tr_meta)
    print('train clips:', len(tr_ids), '| by label:', dict(Counter(tr_meta[s]['canonical_label'] for s in tr_ids)))
    te_meta, te_feats = load(MEF)
    te_ids = sorted(te_meta)
    print('MEFD test clips:', len(te_ids), '| by label:', dict(Counter(te_meta[s]['canonical_label'] for s in te_ids)))

    ytr = np.array([int(tr_meta[s]['canonical_label_id']) for s in tr_ids])
    yte = np.array([int(te_meta[s]['canonical_label_id']) for s in te_ids])
    tr_splits = np.array([tr_meta[s]['split'] for s in tr_ids])
    docs_tr = [tr_meta[s].get('transcript', '') or '' for s in tr_ids]
    docs_te = [te_meta[s].get('transcript', '') or '' for s in te_ids]

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    tf.fit(docs_tr)
    Ttr = tf.transform(docs_tr); Tte = tf.transform(docs_te)

    atr, rtr, ftr = blocks(tr_meta, tr_feats, tr_ids)
    ate, rte, fte = blocks(te_meta, te_feats, te_ids)
    pca = PCA(n_components=256, random_state=42).fit(rtr)
    rtr = pca.transform(rtr); rte = pca.transform(rte)
    Xtr = np.hstack([atr, rtr, ftr]).astype(np.float32)
    Xte = np.hstack([ate, rte, fte]).astype(np.float32)

    from scipy.sparse import hstack as shstack, csr_matrix
    Xtr_full = shstack([Ttr, csr_matrix(Xtr)]).tocsr()
    Xte_full = shstack([Tte, csr_matrix(Xte)]).tocsr()
    print('feature dims:', Xtr_full.shape, Xte_full.shape, flush=True)

    clf = LogisticRegression(max_iter=1500, C=0.5, class_weight='balanced')
    clf.fit(Xtr_full, ytr)
    # v2 sanity check on original test split
    te_mask = tr_splits == 'test'
    pred_v2 = clf.predict(Xtr_full[te_mask])
    y_v2 = ytr[te_mask]
    v2_metrics = dict(acc=accuracy_score(y_v2, pred_v2),
                      uar=balanced_accuracy_score(y_v2, pred_v2),
                      macro_f1=f1_score(y_v2, pred_v2, average='macro'))
    # MEFD test
    pred_te = clf.predict(Xte_full)
    all_acc = accuracy_score(yte, pred_te)
    # restricted to the 4 classes present in MEFD
    idx4 = [CANON[c] for c in MEFD_CLASSES]
    proba = clf.predict_proba(Xte_full)
    sub = proba[:, idx4]
    pred4 = np.array(idx4)[sub.argmax(1)]
    m4 = dict(acc=accuracy_score(yte, pred4),
              uar=balanced_accuracy_score(yte, pred4),
              macro_f1=f1_score(yte, pred4, average='macro'))
    cm = confusion_matrix(yte, pred4, labels=idx4)
    # mask gap proxy: MEFD is all masked; v2 test unmasked
    lines = ['# Train on ALL v2 (near-frontal) → test on MEFD (masked)\n',
             f'Training clips: {len(tr_ids)} (all v2 near-frontal rows, no held-out)',
             f'MEFD test clips: {len(te_ids)} (4 emotions, all subjects masked)',
             '', '## v2 sanity check (original v2 test split, unmasked)',
             f"- acc {v2_metrics['acc']:.4f} | UAR {v2_metrics['uar']:.4f} | macro-F1 {v2_metrics['macro_f1']:.4f}",
             '', '## MEFD masked test (4-class restricted decision)',
             f"- acc {m4['acc']:.4f} | UAR {m4['uar']:.4f} | macro-F1 {m4['macro_f1']:.4f}",
             f"- full 7-class top-1 accuracy: {all_acc:.4f}",
             '', '## MEFD confusion matrix (rows = true, cols = predicted)',
             '| true \\ pred | ' + ' | '.join(MEFD_CLASSES) + ' |',
             '|---|' + '---|' * len(MEFD_CLASSES)]
    for i, c in enumerate(MEFD_CLASSES):
        lines.append(f'| {c} | ' + ' | '.join(str(int(v)) for v in cm[i]) + ' |')
    lines.append('')
    lines.append('Note: training data faces are unmasked; MEFD faces are masked (domain shift). '
                 'This is the external masked-domain test only, not a 7-class benchmark.')
    open(os.path.join(RES, 'mefd_masked_test.md'), 'w').write('\n'.join(lines) + '\n')
    json.dump(dict(train_clips=len(tr_ids), mefd_clips=len(te_ids), v2_sanity=v2_metrics,
                   mefd_4class=m4, mefd_full7_acc=all_acc),
              open(os.path.join(RES, 'mefd_masked_test.json'), 'w'), indent=2)
    print(open(os.path.join(RES, 'mefd_masked_test.md')).read())


if __name__ == '__main__':
    main()
