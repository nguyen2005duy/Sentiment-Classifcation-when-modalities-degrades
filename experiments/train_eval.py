"""Train/evaluate CPU baselines on the pilot subset features.

Modalities: text (TF-IDF), audio (mel stats), video RGB (ResNet18 frame stats),
optical flow (Farneback stats), face crops (ResNet18, clean), masked face crops.

Also runs the mask-invariance test for the face modality:
  - model trained on clean faces, evaluated on clean vs synthetic-masked faces
  - model trained with mask augmentation (random clean/masked), evaluated on both
"""
import csv, glob, json, os
from collections import Counter

import joblib
import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
OUT = os.path.join(PROJ, 'experiments')
FEAT = os.path.join(OUT, 'features')
RES = os.path.join(OUT, 'results')
os.makedirs(RES, exist_ok=True)
SEED = 42


def load_data():
    meta = {}
    for p in glob.glob(os.path.join(FEAT, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    feats = {}
    for sid in meta:
        p = os.path.join(FEAT, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            def _canon(k, v):
                want = {'rgb': 1024, 'flow': 22, 'audio': 512, 'face': 1024, 'face_m': 1024}[k]
                v = np.asarray(v, dtype=np.float32).ravel()
                if v.shape[0] < want:
                    v = np.pad(v, (0, want - v.shape[0]))
                return v[:want]
            feats[sid] = {k: _canon(k, z[k]) for k in ('rgb', 'flow', 'audio', 'face', 'face_m')}
    ids = [s for s in meta if s in feats]
    return meta, feats, ids


def num_block(feats, ids, keys, pca=0, seed=SEED):
    X = np.stack([np.concatenate([feats[s][k] for k in keys]) for s in ids]).astype(np.float32)
    X = StandardScaler().fit_transform(X)
    if pca and X.shape[1] > pca:
        X = PCA(n_components=pca, random_state=seed).fit_transform(X)
    return X.astype(np.float32)


def metrics(y, pred):
    return dict(acc=accuracy_score(y, pred),
                uar=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average='macro'),
                weighted_f1=f1_score(y, pred, average='weighted'))


def run_lr(Xtr, ytr, Xva, yva, Xte, yte):
    clf = LogisticRegression(max_iter=1200, C=1.0, class_weight='balanced', n_jobs=-1)
    clf.fit(Xtr, ytr)
    out = {}
    if Xva is not None and len(yva):
        out['val'] = metrics(yva, clf.predict(Xva))
    out['test'] = metrics(yte, clf.predict(Xte))
    return clf, out


def main():
    meta, feats, ids = load_data()
    rows = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(OUT, 'pilot_subset.csv'), encoding='utf-8'))}
    ids = [s for s in ids if s in rows]
    print('usable samples:', len(ids), '| by split:', dict(Counter(rows[s]['split'] for s in ids)))

    # text
    docs = [rows[s]['transcript'] or '' for s in ids]
    splits = np.array([rows[s]['split'] for s in ids])
    y = np.array([int(rows[s]['canonical_label_id']) for s in ids])
    datasets = np.array([rows[s]['source_dataset'] for s in ids])
    tr = splits == 'train'; va = splits == 'validation'; te = splits == 'test'

    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    Xtext = tf.fit_transform(docs[:len(ids)])
    # fit only on train by masking: simpler = fit on full would leak; refit properly:
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)
    tf.fit([docs[i] for i in np.where(tr)[0]])
    Xtext = tf.transform(docs)

    results = []
    models = {}

    def evaluate(name, X, sparse=False):
        Xtr, Xva, Xte = X[tr], X[va], X[te]
        clf, res = run_lr(Xtr, y[tr], Xva, y[va], Xte, y[te])
        models[name] = clf
        row = dict(model=name, **{f'test_{k}': v for k, v in res['test'].items()},
                   **{f'val_{k}': v for k, v in res.get('val', {}).items()})
        # per-dataset test accuracy
        pred = clf.predict(Xte)
        for ds in sorted(set(datasets[te])):
            m = datasets[te] == ds
            row[f'test_acc_{ds}'] = accuracy_score(y[te][m], pred[m])
        results.append(row)
        print(f'{name:28s} acc={res["test"]["acc"]:.4f} uar={res["test"]["uar"]:.4f} f1={res["test"]["macro_f1"]:.4f}', flush=True)
        return clf

    # unimodal numeric blocks
    block = dict(
        audio=['audio'], rgb=['rgb'], flow=['flow'], face=['face'], face_masked=['face_m'],
    )
    for name, keys in block.items():
        X = num_block(feats, ids, keys, pca=256)
        evaluate(name, X)

    # text sparse
    evaluate('text', Xtext, sparse=True)

    # masked-face invariance experiments
    face_clean = num_block(feats, ids, ['face'], pca=256)
    face_mask = num_block(feats, ids, ['face_m'], pca=256)
    clf_clean = evaluate('face_clean_only', face_clean)
    pred_clean_clean = clf_clean.predict(face_clean[te])
    pred_clean_mask = clf_clean.predict(face_mask[te])
    r = dict(model='face_clean_train__masked_test',
             test_acc=accuracy_score(y[te], pred_clean_mask),
             test_uar=balanced_accuracy_score(y[te], pred_clean_mask),
             test_macro_f1=f1_score(y[te], pred_clean_mask, average='macro'))
    results.append({k: r.get(k, '') for k in results[0].keys()} | r)
    print(f"face(clean train) -> masked test: acc={r['test_acc']:.4f} uar={r['test_uar']:.4f}", flush=True)

    # mask augmentation: randomly swap clean/masked per training sample
    rng = np.random.RandomState(SEED)
    Xaug = face_clean.copy()
    swap = rng.rand(Xaug.shape[0]) < 0.5
    Xaug[swap] = face_mask[swap]
    evaluate('face_clean_plus_maskaug', Xaug)
    clf_aug, _ = run_lr(Xaug[tr], y[tr], Xaug[va], y[va], Xaug[te], y[te])
    pred_aug_clean = clf_aug.predict(face_clean[te])
    pred_aug_mask = clf_aug.predict(face_mask[te])
    for tag, pred in (('cleantest', pred_aug_clean), ('maskedtest', pred_aug_mask)):
        r = dict(model=f'face_aug__{tag}',
                 test_acc=accuracy_score(y[te], pred),
                 test_uar=balanced_accuracy_score(y[te], pred),
                 test_macro_f1=f1_score(y[te], pred, average='macro'))
        results.append({k: r.get(k, '') for k in results[0].keys()} | r)
        print(f'face(aug) -> {tag}: acc={r["test_acc"]:.4f} uar={r["test_uar"]:.4f}', flush=True)

    # fusion models
    X_audio = num_block(feats, ids, ['audio'], pca=256)
    X_rgb = num_block(feats, ids, ['rgb'], pca=256)
    X_flow = num_block(feats, ids, ['flow'], pca=0)
    X_face = face_clean
    from scipy.sparse import hstack, csr_matrix
    fusion_defs = {
        'text+audio': [Xtext, csr_matrix(X_audio)],
        'text+rgb': [Xtext, csr_matrix(X_rgb)],
        'text+audio+rgb': [Xtext, csr_matrix(X_audio), csr_matrix(X_rgb)],
        'text+audio+rgb+flow': [Xtext, csr_matrix(X_audio), csr_matrix(X_rgb), csr_matrix(X_flow)],
        'text+audio+rgb+face': [Xtext, csr_matrix(X_audio), csr_matrix(X_rgb), csr_matrix(X_face)],
        'all': [Xtext, csr_matrix(X_audio), csr_matrix(X_rgb), csr_matrix(X_flow), csr_matrix(X_face)],
    }
    for name, mats in fusion_defs.items():
        X = hstack(mats).tocsr()
        evaluate(name, X, sparse=True)

    # save
    fields = sorted({k for r in results for k in r})
    with open(os.path.join(RES, 'pilot_metrics.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(results)
    # markdown
    lines = ['# Pilot unimodal / fusion results (CPU features, synthetic-mask test)\n',
             f'Samples: {len(ids)} (train {tr.sum()}, val {va.sum()}, test {te.sum()})',
             'Features: text TF-IDF; audio log-mel stats; video RGB ResNet18 mean/std; Farneback flow stats; face-crop ResNet18 (clean + synthetic mask).\n',
             '| model | test acc | UAR | macro F1 |', '|---|---:|---:|---:|']
    for r in sorted(results, key=lambda z: -float(z.get('test_acc') or 0)):
        lines.append(f"| {r['model']} | {float(r['test_acc']):.4f} | {float(r['test_uar']):.4f} | {float(r['test_macro_f1']):.4f} |")
    lines.append('\n## Face mask-invariance\n')
    lines.append('| train -> test | acc | UAR | macro F1 |')
    lines.append('|---|---:|---:|---:|')
    for r in results:
        if str(r.get('model', '')).startswith('face_'):
            lines.append(f"| {r['model']} | {float(r['test_acc']):.4f} | {float(r['test_uar']):.4f} | {float(r['test_macro_f1']):.4f} |")
    open(os.path.join(RES, 'pilot_metrics.md'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
    print('saved results to', RES)


if __name__ == '__main__':
    main()
