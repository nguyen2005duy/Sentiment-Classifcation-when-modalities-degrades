"""Mask-aware reliability-gated late fusion (CPU analogue).

Train per-modality probes on clean train data (text, audio, RGB, flow, full-face);
at inference, estimate face reliability from the face probe's own confidence/entropy
plus detector metadata (face detection rate, near-frontal ratio); combine modality
probabilities + reliability features in a logistic stacker.

Compare plain late fusion vs reliability-gated fusion on clean and synthetic-masked views.
"""
import csv, glob, json, os
from collections import Counter

import numpy as np
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']


def load_npz_dir(d, keys):
    out = {}
    for p in glob.glob(os.path.join(d, '*.npz')):
        sid = os.path.basename(p)[:-4]
        try:
            z = np.load(p)
            out[sid] = {k: np.asarray(z[k], np.float32).ravel() for k in keys}
        except Exception:
            pass
    return out


def main():
    light = load_npz_dir(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz_dir(FACE, VIEWS)
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    ids = sorted(set(man) & set(light) & set(full))
    # fast mode: restrict to the stratified 12k subset (train 8k / test 3k)
    sub = '/tmp/uf_subset.csv'
    if os.path.exists(sub):
        keep = {r['sample_id'] for r in csv.DictReader(open(sub, encoding='utf-8'))}
        ids = [s for s in ids if s in keep]
    splits = np.array([man[s]['split'] for s in ids])
    y = np.array([int(man[s]['canonical_label_id']) for s in ids])
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    print('ids:', len(ids), 'train/test:', int(tr.sum()), int(te.sum()), flush=True)

    docs = [man[s].get('transcript', '') or '' for s in ids]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    tf.fit([docs[i] for i in np.where(tr)[0]])
    T = tf.transform(docs)
    svd = TruncatedSVD(n_components=64, random_state=42).fit(T[tr])
    T = svd.transform(T).astype(np.float32)

    audio = StandardScaler().fit_transform(np.stack([light[s]['audio'] for s in ids]))
    rgb = StandardScaler().fit_transform(np.stack([light[s]['rgb'] for s in ids]))
    flow = StandardScaler().fit_transform(np.stack([light[s]['flow'] for s in ids]))
    full_v = {v: PCA(n_components=64, random_state=42).fit_transform(np.stack([full[s][v] for s in ids])) for v in VIEWS}

    # detector metadata
    def fnum(s, k, default=0.0):
        try:
            v = orient.get(s, {}).get(k, man[s].get(k))
            return float(v) if v not in (None, '') else default
        except Exception:
            return default
    meta_det = np.array([[fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'),
                          fnum(s, 'frontal_ratio'), 1.0 - fnum(s, 'mean_abs_yaw', 0) / 90.0] for s in ids], np.float32)
    meta_det = StandardScaler().fit_transform(meta_det)

    def fit_probe(Xtr, ytr):
        clf = SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, class_weight='balanced')
        clf.fit(Xtr[tr], ytr[tr])
        return clf

    def probs(clf, X):
        p = clf.predict_proba(X)
        # align to 7 classes
        out = np.zeros((len(X), 7), np.float32)
        for j, c in enumerate(clf.classes_):
            out[:, int(c)] = p[:, j]
        return out

    probes = dict(
        text=fit_probe(T, y), audio=fit_probe(audio, y), rgb=fit_probe(rgb, y),
        flow=fit_probe(flow, y), face=fit_probe(full_v['clean'], y))
    print('probes trained', flush=True)

    def modality_probs(view):
        return dict(
            text=probs(probes['text'], T), audio=probs(probes['audio'], audio),
            rgb=probs(probes['rgb'], rgb), flow=probs(probes['flow'], flow),
            face=probs(probes['face'], full_v[view]))

    def build_X(view, gated):
        mp = modality_probs(view)
        feats = [mp[k] for k in ('text', 'audio', 'rgb', 'flow', 'face')]
        if gated:
            fp = mp['face']
            conf = fp.max(1, keepdims=True)
            ent = -(fp * np.log(fp + 1e-8)).sum(1, keepdims=True)
            margin = (np.sort(fp, 1)[:, -1:] - np.sort(fp, 1)[:, -2:-1])
            feats = feats + [conf, ent, margin, meta_det]
        return np.concatenate(feats, 1)

    def eval_stacker(name, gated):
        # calibrate the stacker on clean + masked TRAIN views (avoids clean-only gate bias)
        Xtr_parts = [build_X(v, gated)[tr] for v in VIEWS]
        ytr_parts = [y[tr] for _ in VIEWS]
        Xtr = np.concatenate(Xtr_parts, 0); ytr = np.concatenate(ytr_parts, 0)
        rows = {}
        for view in VIEWS:
            X = build_X(view, gated)
            clf = SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, class_weight='balanced')
            clf.fit(Xtr, ytr)
            pred = clf.predict(X[te])
            rows[view] = dict(acc=accuracy_score(y[te], pred),
                              uar=balanced_accuracy_score(y[te], pred),
                              f1=f1_score(y[te], pred, average='macro'))
            print(f'{name} {view}: acc={rows[view]["acc"]:.4f} uar={rows[view]["uar"]:.4f}', flush=True)
        return rows

    plain = eval_stacker('plain-late-fusion', False)
    gated = eval_stacker('reliability-gated', True)
    L = ['# Mask-aware reliability-gated late fusion', '',
         f'Clips: {len(ids)} (train {int(tr.sum())} / test {int(te.sum())})',
         'Base probes: text, audio, RGB, flow, full-face (trained clean).',
         'Gated fusion adds face confidence/entropy/margin + detector metadata (detection rate, near-frontal ratio, frontal ratio, yaw) to the stacker.',
         '', '| fusion | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, rows in (('plain', plain), ('reliability-gated', gated)):
        L.append(f"| {name} | {rows['clean']['acc']:.4f} | {rows['s1']['acc']:.4f} | {rows['s2']['acc']:.4f} | {rows['s3']['acc']:.4f} | {rows['erase']['acc']:.4f} | {rows['clean']['acc']-rows['s1']['acc']:+.4f} | {rows['clean']['acc']-rows['s3']['acc']:+.4f} |")
    L += ['', '| fusion | clean UAR | S1 UAR | S3 UAR |', '|---|---:|---:|---:|']
    for name, rows in (('plain', plain), ('reliability-gated', gated)):
        L.append(f"| {name} | {rows['clean']['uar']:.4f} | {rows['s1']['uar']:.4f} | {rows['s3']['uar']:.4f} |")
    open(os.path.join(RES, 'reliability_gate.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(plain=plain, gated=gated), open(os.path.join(RES, 'reliability_gate.json'), 'w'), indent=2, default=float)
    print('saved reliability_gate.md')


if __name__ == '__main__':
    main()
