"""Final sentiment Acc-2: MiniLM text + GPU wav2vec2 audio + advanced audio + rgb/flow
+ full-face mask views + upper-face view + reliability metadata, calibrated late fusion.

Compares with the old baseline (TF-IDF text + mel audio).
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
W2V = os.path.join(EXP, 'features_w2v')
UPF = os.path.join(EXP, 'features_upperface_fast')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']


def load_npz(d, keys, want=None):
    out = {}
    for p in glob.glob(os.path.join(d, '*.npz')):
        sid = os.path.basename(p)[:-4]
        try:
            z = np.load(p); d2 = {}
            for k in keys:
                v = np.asarray(z[k], np.float32).ravel()
                if want and k in want:
                    w = want[k]
                    v = np.pad(v, (0, max(0, w - v.shape[0])))[:w]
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
    w2v = load_npz(W2V, ['audio_w2v'], want={'audio_w2v': 1536})
    up = load_npz(UPF, ['upper224'])
    ids = sorted(set(man) & set(light) & set(full) & set(deep) & set(w2v))
    print('clips:', len(ids), '| with w2v:', len(set(ids) & set(w2v)), '| with upper:', len(set(ids) & set(up)), flush=True)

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
    splits = np.array([man[s]['split'] for s in sids]); tr, te = splits == 'train', splits == 'test'
    print('sentiment samples:', len(sids), '| pos:', int(ys.sum()), '| train/test:', int(tr.sum()), int(te.sum()), flush=True)

    docs = [man[s].get('transcript', '') or '' for s in sids]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    tf.fit([docs[i] for i in np.where(tr)[0]])
    T_old = TruncatedSVD(n_components=128, random_state=42).fit(tf.transform(docs)[tr]).transform(tf.transform(docs)).astype(np.float32)
    T_new = np.stack([deep[s]['text_emb'] for s in sids])
    audio_old = StandardScaler().fit_transform(np.stack([light[s]['audio'] for s in sids]))
    audio_new = StandardScaler().fit_transform(np.stack([deep[s]['audio_new'] for s in sids]))
    audio_w2v = StandardScaler().fit_transform(np.stack([w2v[s]['audio_w2v'] for s in sids]))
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

    def probe(X, y=ys):
        clf = SGDClassifier(loss='log_loss', max_iter=600, tol=1e-3, random_state=42, class_weight='balanced')
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X)
        out = np.zeros((len(X), 2), np.float32)
        for j, c in enumerate(clf.classes_):
            out[:, int(c)] = p[:, j]
        return out, accuracy_score(y[te], clf.predict(X[te]))

    def fusion(name, feats, use_meta=False):
        probs = {}
        for k, X in feats.items():
            probs[k] = {v: probe(X[v])[0] for v in VIEWS} if isinstance(X, dict) else {v: probe(X)[0] for v in VIEWS}
        keys = list(feats.keys())
        def bx(view):
            parts = [np.concatenate([probs[k][view] for k in keys], 1)]
            if use_meta:
                parts.append(meta)
            return np.concatenate(parts, 1)
        Xtr = np.concatenate([bx(v)[tr] for v in VIEWS], 0); ytr = np.concatenate([ys[tr] for _ in VIEWS], 0)
        st = SGDClassifier(loss='log_loss', max_iter=600, tol=1e-3, random_state=42, class_weight='balanced')
        st.fit(Xtr, ytr)
        rows = {}
        for v in VIEWS:
            pred = st.predict(bx(v)[te])
            rows[v] = dict(acc=accuracy_score(ys[te], pred), uar=balanced_accuracy_score(ys[te], pred),
                           f1=f1_score(ys[te], pred, average='macro'))
        print(name, {v: round(rows[v]['acc'], 4) for v in VIEWS}, flush=True)
        return rows

    _, t_old = probe(T_old); _, t_new = probe(T_new)
    _, a_old = probe(audio_old); _, a_w2v = probe(audio_w2v); _, a_new = probe(audio_new)
    print('single-modality Acc-2: TFIDF %.4f | MiniLM %.4f | mel %.4f | advAudio %.4f | wav2vec2 %.4f' %
          (t_old, t_new, a_old, a_new, a_w2v), flush=True)

    F1 = fusion('F1_old', dict(text=T_old, audio=audio_old, rgb=rgb, flow=flow, face={v: full_v[v] for v in VIEWS}))
    F6 = fusion('F6_new+w2v', dict(text=T_new, audio=audio_new, w2v=audio_w2v, rgb=rgb, flow=flow,
                                   face={v: full_v[v] for v in VIEWS}), use_meta=True)
    F7 = fusion('F7_new+w2v+upper', dict(text=T_new, audio=audio_new, w2v=audio_w2v, rgb=rgb, flow=flow,
                                         face={v: full_v[v] for v in VIEWS}, up=upv), use_meta=True)

    F8 = fusion('F8_text+w2v+face+meta', dict(text=T_new, w2v=audio_w2v,
                                               face={v: full_v[v] for v in VIEWS}), use_meta=True)
    F9 = fusion('F9_text+meta', dict(text=T_new), use_meta=True)

    L = ['# Final sentiment Acc-2 with GPU wav2vec2 audio (near-frontal)', '',
         f'Samples: {len(sids)} sentiment-labeled clips (train {int(tr.sum())} / test {int(te.sum())}).',
         'F1 old features; F6 MiniLM + advanced audio + wav2vec2-base + RGB + flow + full-face + reliability meta; F7 F6 + upper-224.',
         '', f'Single-modality Acc-2: TF-IDF {t_old:.4f} | MiniLM {t_new:.4f} | mel {a_old:.4f} | advAudio {a_new:.4f} | wav2vec2 {a_w2v:.4f}', '',
         '## Acc-2', '| features | clean | S1 | S2 | S3 | erase | gap clean→S1 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for name, r in (('F1 old', F1), ('F6 new+w2v', F6), ('F7 new+w2v+upper', F7), ('F8 text+w2v+face+meta', F8), ('F9 text+meta', F9)):
        L.append(f"| {name} | {r['clean']['acc']:.4f} | {r['s1']['acc']:.4f} | {r['s2']['acc']:.4f} | {r['s3']['acc']:.4f} | {r['erase']['acc']:.4f} | {r['clean']['acc']-r['s1']['acc']:+.4f} |")
    L += ['', '## UAR', '| features | clean | S1 | S3 |', '|---|---:|---:|---:|']
    for name, r in (('F1 old', F1), ('F6 new+w2v', F6), ('F7 new+w2v+upper', F7), ('F8 text+w2v+face+meta', F8), ('F9 text+meta', F9)):
        L.append(f"| {name} | {r['clean']['uar']:.4f} | {r['s1']['uar']:.4f} | {r['s3']['uar']:.4f} |")
    open(os.path.join(RES, 'sent_w2v.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(F1=F1, F6=F6, F7=F7, F8=F8, F9=F9, single=dict(tfidf=t_old, minilm=t_new, mel=a_old, adv=a_new, w2v=a_w2v)),
              open(os.path.join(RES, 'sent_w2v.json'), 'w'), indent=2, default=float)
    print('saved sent_w2v.md')


if __name__ == '__main__':
    main()
