"""Full-scale sentiment Acc-2: old vs deep features, clean vs masked views.

Samples: all near-frontal clips with sentiment labels (MOSEI + MELD).
F1 old: TF-IDF text + mel-stat audio + RGB + flow + full-face-96 (mask views).
F2 new: MiniLM text embeddings + advanced audio + RGB + flow + full-face + upper view if available.
F3 new + reliability metadata.
Also reports text-only probes (TF-IDF vs MiniLM) to isolate the representation gain.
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


def load_npz(d, keys, want=None):
    out = {}
    for p in glob.glob(os.path.join(d, '*.npz')):
        sid = os.path.basename(p)[:-4]
        try:
            z = np.load(p)
            d2 = {}
            for k in keys:
                v = np.asarray(z[k], np.float32).ravel()
                if want and k in want:
                    w = want[k]
                    if v.shape[0] < w:
                        v = np.pad(v, (0, w - v.shape[0]))
                    v = v[:w]
                d2[k] = v
            out[sid] = d2
        except Exception:
            pass
    return out


def main():
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    light = load_npz(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz(FACE, VIEWS)
    deep = load_npz(DEEP, ['text_emb', 'audio_new'], want={'text_emb': 384, 'audio_new': 512})
    up = load_npz(UPF, ['upper224'])
    ids = sorted(set(man) & set(light) & set(full) & set(deep))
    print('near-frontal clips with features:', len(ids), '| with upper view:', len(set(ids) & set(up)), flush=True)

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
    splits = np.array([man[s]['split'] for s in sids])
    tr, te = splits == 'train', splits == 'test'
    print('sentiment samples:', len(sids), '| pos:', int(ys.sum()), '| train/test:', int(tr.sum()), int(te.sum()), flush=True)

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
    has_up = np.array([s in up for s in sids])
    upv = PCA(n_components=64, random_state=42).fit_transform(
        np.stack([up[s]['upper224'] if s in up else np.zeros(1024, np.float32) for s in sids]))
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    def fnum(s, k):
        try:
            v = orient.get(s, {}).get(k, '')
            return float(v) if v not in ('', None) else 0.0
        except Exception:
            return 0.0
    meta = StandardScaler().fit_transform(np.array([[fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'), fnum(s, 'frontal_ratio')] for s in sids], np.float32))

    def probe(X):
        clf = SGDClassifier(loss='log_loss', max_iter=500, tol=1e-3, random_state=42, class_weight='balanced')
        clf.fit(X[tr], ys[tr])
        p = clf.predict_proba(X)
        out = np.zeros((len(X), 2), np.float32)
        for j, c in enumerate(clf.classes_):
            out[:, int(c)] = p[:, j]
        # accuracy of the raw probe
        pred = clf.predict(X[te])
        return out, accuracy_score(ys[te], pred)

    def late_fusion(name, feats_by_mod, use_meta=False, up_for=None):
        # module probabilities: feats_by_mod maps modality -> {view: array} or array (static)
        probs = {}
        for k, X in feats_by_mod.items():
            if isinstance(X, dict):
                probs[k] = {v: probe(X[v])[0] for v in VIEWS}
            else:
                pb, acc = probe(X)
                probs[k] = {v: pb for v in VIEWS}
        keys = list(feats_by_mod.keys())
        def bx(view):
            parts = [np.concatenate([probs[k][view] for k in keys], 1)]
            if use_meta:
                parts.append(meta)
            return np.concatenate(parts, 1)
        Xtr = np.concatenate([bx(v)[tr] for v in VIEWS], 0)
        ytr = np.concatenate([ys[tr] for _ in VIEWS], 0)
        st = SGDClassifier(loss='log_loss', max_iter=500, tol=1e-3, random_state=42, class_weight='balanced')
        st.fit(Xtr, ytr)
        rows = {}
        for v in VIEWS:
            pred = st.predict(bx(v)[te])
            rows[v] = dict(acc=accuracy_score(ys[te], pred), uar=balanced_accuracy_score(ys[te], pred),
                           f1=f1_score(ys[te], pred, average='macro'))
        print(name, {v: round(rows[v]['acc'], 4) for v in VIEWS}, flush=True)
        return rows

    static_rgb = rgb
    static_flow = flow
    old = dict(text=T_old, audio=audio_old, rgb=static_rgb, flow=static_flow,
               face={v: full_v[v] for v in VIEWS})
    new = dict(text=T_new, audio=audio_new, rgb=static_rgb, flow=static_flow,
               face={v: full_v[v] for v in VIEWS})
    new_up = dict(new); new_up['up'] = upv
    M = {}
    M['F1_old'] = late_fusion('F1_old', old)
    M['F2_new'] = late_fusion('F2_new', new)
    M['F3_new+meta'] = late_fusion('F3_new+meta', new, use_meta=True)
    if has_up.mean() > 0.9:
        M['F4_new+upper'] = late_fusion('F4_new+upper', new_up)
        M['F5_new+upper+meta'] = late_fusion('F5_new+upper+meta', new_up, use_meta=True)
    # text-only comparison
    _, acc_old = probe(T_old); _, acc_new = probe(T_new)
    print('text-only Acc-2: TF-IDF=%.4f MiniLM=%.4f' % (acc_old, acc_new), flush=True)

    L = ['# Full-scale sentiment Acc-2 (near-frontal, MOSEI+MELD sentiment labels)', '',
         f'Samples: {len(sids)} (train {int(tr.sum())} / test {int(te.sum())}); views: clean/S1/S2/S3/erase.',
         'Late-fusion stackers calibrated on clean+masked train views.', '',
         '## Acc-2', '| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name in M:
        r = M[name]
        L.append(f"| {name} | {r['clean']['acc']:.4f} | {r['s1']['acc']:.4f} | {r['s2']['acc']:.4f} | {r['s3']['acc']:.4f} | {r['erase']['acc']:.4f} | {r['clean']['acc']-r['s1']['acc']:+.4f} |")
    L += ['', f'Text-only Acc-2: TF-IDF **{acc_old:.4f}** vs MiniLM **{acc_new:.4f}**', '',
           '## UAR', '| features | clean | S1 | S3 |', '|---|---:|---:|---:|']
    for name in M:
        r = M[name]
        L.append(f"| {name} | {r['clean']['uar']:.4f} | {r['s1']['uar']:.4f} | {r['s3']['uar']:.4f} |")
    open(os.path.join(RES, 'sent_full.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(models=M, text_only=dict(tfidf=acc_old, minilm=acc_new)), open(os.path.join(RES, 'sent_full.json'), 'w'), indent=2, default=float)
    print('saved sent_full.md')


if __name__ == '__main__':
    main()
