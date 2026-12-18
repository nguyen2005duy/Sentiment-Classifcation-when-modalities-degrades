"""Sentiment probe v3: MiniLM text + advanced audio + upper-face view + mask-aware gated fusion.

Goal: raise binary sentiment Acc-2 on masked faces (baseline: 0.585 clean fusion).
Compares:
  F1 baseline features (TF-IDF text, old mel audio, RGB, flow, full-face)
  F2 new features (MiniLM text, advanced audio, RGB, flow, full-face, upper-224)
  F3 F2 + reliability metadata
Late-fusion stackers calibrated on clean + masked train views; views = clean/S1/S2/S3/erase.
"""
import csv, glob, json, os, re

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
DEEP = os.path.join(EXP, 'features_sent_deep')
UPF = os.path.join(EXP, 'features_upperface_fast')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']


def load_npz(d, keys):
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
    light = load_npz(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz(FACE, VIEWS)
    deep = load_npz(DEEP, ['text_emb', 'audio_new'])
    # normalize mixed feature dims from multiple extraction versions
    for sid in list(deep):
        d = deep[sid]
        for k, want in (('text_emb', 384), ('audio_new', 512)):
            v = np.asarray(d[k], np.float32).ravel()
            if v.shape[0] < want:
                v = np.pad(v, (0, want - v.shape[0]))
            d[k] = v[:want]
    up = load_npz(UPF, ['upper224'])
    man = {r['sample_id']: r for r in csv.DictReader(open('/tmp/uf_small.csv', encoding='utf-8'))}
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    ids = sorted(set(man) & set(light) & set(full) & set(deep) & set(up))
    print('ids:', len(ids), flush=True)

    # sentiment labels
    mos = {}
    d = pd.read_pickle(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'))
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            mos[str(i)] = 1 if s > 0 else (0 if s < 0 else None)
    mel = {}
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw', fname)
        if not os.path.exists(fp):
            continue
        for _, r in pd.read_csv(fp).iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            yv = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if yv is not None:
                mel[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = yv
    sids, ys = [], []
    for sid in ids:
        r = man[sid]; yv = None
        if r['source_dataset'] == 'CMU-MOSEI':
            yv = mos.get(r['original_sample_id'])
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path']); m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    yv = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if yv is not None:
            sids.append(sid); ys.append(yv)
    ys = np.array(ys)
    idx = {s: i for i, s in enumerate(ids)}
    keep = np.array([idx[s] for s in sids])
    splits = np.array([man[s]['split'] for s in sids])
    tr, te = splits == 'train', splits == 'test'
    print('sentiment samples:', len(sids), 'pos:', int(ys.sum()), 'train/test:', int(tr.sum()), int(te.sum()), flush=True)

    docs = [man[s].get('transcript', '') or '' for s in sids]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    tf.fit([docs[i] for i in np.where(tr)[0]])
    T_old = TruncatedSVD(n_components=128, random_state=42).fit(tf.transform(docs)[tr]).transform(tf.transform(docs)).astype(np.float32)
    T_new = np.stack([deep[s]['text_emb'] for s in sids])
    audio_old = StandardScaler().fit_transform(np.stack([light[s]['audio'] for s in sids]))
    audio_new = StandardScaler().fit_transform(np.stack([deep[s]['audio_new'] for s in sids]))
    rgb = StandardScaler().fit_transform(np.stack([light[s]['rgb'] for s in sids]))
    flow = StandardScaler().fit_transform(np.stack([light[s]['flow'] for s in sids]))
    full_v = {v: PCA(n_components=64, random_state=42).fit_transform(np.stack([full[s][v] for s in sids])) for v in VIEWS}
    upv = PCA(n_components=64, random_state=42).fit_transform(np.stack([up[s]['upper224'] for s in sids]))

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            return float(v) if v not in ('', None) else d
        except Exception:
            return d
    meta = StandardScaler().fit_transform(np.array([[fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'),
                                                     fnum(s, 'frontal_ratio')] for s in sids], np.float32))

    def probe_probs(X):
        clf = SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, class_weight='balanced')
        clf.fit(X[tr], ys[tr])
        p = clf.predict_proba(X)
        out = np.zeros((len(X), 2), np.float32)
        for j, c in enumerate(clf.classes_):
            out[:, int(c)] = p[:, j]
        return out

    def build(featsets, view):
        blocks = []
        for fs in featsets:
            blocks.append(fs[view] if isinstance(fs, dict) else fs)
        return np.concatenate(blocks, 1)

    # feature sets
    old_sets = dict(text=T_old, audio=audio_old, rgb=rgb, flow=flow,
                    face={v: full_v[v] for v in VIEWS})
    new_sets = dict(text=T_new, audio=audio_new, rgb=rgb, flow=flow,
                    face={v: full_v[v] for v in VIEWS}, up=upv,
                    meta={v: np.tile(meta, (1, 1)) for v in VIEWS})

    def run(name, sets, use_meta=False):
        rows = {}
        probs_cache = {}
        for key, X in sets.items():
            if isinstance(X, dict):
                probs_cache[key] = {v: probe_probs(np.concatenate([X[v]], 1).astype(np.float32)) for v in VIEWS}
            else:
                probs_cache[key] = {v: probe_probs(X) for v in VIEWS}
        keys = list(sets.keys())
        # stacker trained on clean+masked train views (calibrated)
        def build_stacker_X(view):
            parts = [np.concatenate([probs_cache[k][view] for k in keys], 1)]
            if use_meta:
                parts.append(meta)
            return np.concatenate(parts, 1)
        Xtr = np.concatenate([build_stacker_X(v)[tr] for v in VIEWS], 0)
        ytr = np.concatenate([ys[tr] for _ in VIEWS], 0)
        st = SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, class_weight='balanced')
        st.fit(Xtr, ytr)
        for view in VIEWS:
            X = build_stacker_X(view)
            pred = st.predict(X[te])
            rows[view] = dict(acc=accuracy_score(ys[te], pred), uar=balanced_accuracy_score(ys[te], pred),
                              f1=f1_score(ys[te], pred, average='macro'))
        print(name, {v: round(rows[v]['acc'], 4) for v in VIEWS}, flush=True)
        return rows

    F1 = run('F1-old', old_sets)
    F2 = run('F2-new', {k: v for k, v in new_sets.items() if k != 'meta'})
    F3 = run('F3-new+meta', {k: v for k, v in new_sets.items() if k != 'meta'}, use_meta=True)

    L = ['# Sentiment Acc-2 under synthetic masks — stronger features + gated fusion', '',
         f'Samples: {len(sids)} sentiment-labeled clips (train {int(tr.sum())} / test {int(te.sum())}).',
         'F1: old features (TF-IDF text, mel-stats audio, RGB, flow, full-face 96 with masks).',
         'F2: MiniLM text embeddings + advanced audio + RGB + flow + full-face + upper-face 224 view.',
         'F3: F2 + reliability metadata. Late-fusion stackers calibrated on clean+masked train views.', '',
         '## Acc-2', '| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in (('F1 old', F1), ('F2 new', F2), ('F3 new+meta', F3)):
        L.append(f"| {name} | {r['clean']['acc']:.4f} | {r['s1']['acc']:.4f} | {r['s2']['acc']:.4f} | {r['s3']['acc']:.4f} | {r['erase']['acc']:.4f} | {r['clean']['acc']-r['s1']['acc']:+.4f} |")
    L += ['', '## UAR', '| features | clean | S1 | S3 |', '|---|---:|---:|---:|']
    for name, r in (('F1 old', F1), ('F2 new', F2), ('F3 new+meta', F3)):
        L.append(f"| {name} | {r['clean']['uar']:.4f} | {r['s1']['uar']:.4f} | {r['s3']['uar']:.4f} |")
    open(os.path.join(RES, 'sent_probe3.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(F1=F1, F2=F2, F3=F3), open(os.path.join(RES, 'sent_probe3.json'), 'w'), indent=2, default=float)
    print('saved sent_probe3.md')


if __name__ == '__main__':
    main()
