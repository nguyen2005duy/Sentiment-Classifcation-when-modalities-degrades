"""Sentiment probes: quantify how binary sentiment accuracy (Acc-2) drops under
synthetic face masks when the probe is trained on unmasked clips.

Labels:
  - CMU-MOSEI: sentiment regression score from aligned_50.pkl (pos > 0, neg < 0; 0 dropped)
  - MELD: Sentiment column in MELD.Raw/*_sent_emo.csv (positive/negative only)

Features: text TF-IDF, audio log-mel stats, RGB ResNet18, Farneback flow,
face crops (clean) and synthetic masked face variants (S1/S2/S3/erase).

Probes: logistic regression per modality + fusion, trained on CLEAN train split,
evaluated on clean and masked test views -> Acc-2 / UAR / F1 and mask gap.
"""
import csv, glob, json, os, re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']


def load_features():
    meta = {}
    for p in glob.glob(os.path.join(LIGHT, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    lfeat, ffeat = {}, {}
    for sid in list(meta):
        p = os.path.join(LIGHT, sid + '.npz')
        q = os.path.join(FACE, sid + '.npz')
        if os.path.exists(p) and os.path.exists(q):
            z = np.load(p); lfeat[sid] = {k: np.asarray(z[k], np.float32).ravel() for k in ('rgb', 'flow', 'audio')}
            w = np.load(q); ffeat[sid] = {v: np.asarray(w[v], np.float32).ravel() for v in VIEWS}
        else:
            meta.pop(sid, None)
    return meta, lfeat, ffeat


def mosei_sentiment():
    p = os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl')
    d = pd.read_pickle(p)
    out = {}
    for split, key in (('train', 'train'), ('valid', 'validation'), ('test', 'test')):
        if key not in d:
            continue
        ids = np.asarray(d[key]['id'])
        reg = np.asarray(d[key]['regression_labels']).astype(np.float32)
        for i, s in zip(ids, reg):
            out[str(i)] = (1 if s > 0 else (0 if s < 0 else None))
    return out


def meld_sentiment():
    base = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw')
    out = {}
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        p = os.path.join(base, fname)
        if not os.path.exists(p):
            continue
        df = pd.read_csv(p)
        for _, r in df.iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            y = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if y is None:
                continue
            out[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = y
    return out


def main():
    manifest = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    meta, lfeat, ffeat = load_features()
    print('clips with all features:', len(meta), flush=True)
    mos = mosei_sentiment()
    mel = meld_sentiment()
    print('mosei sentiment ids:', len(mos), '| meld sentiment rows:', len(mel), flush=True)

    ids = []
    ys = []
    for sid in meta:
        r = manifest.get(sid)
        if not r:
            continue
        ds = r['source_dataset']
        y = None
        if ds == 'CMU-MOSEI':
            y = mos.get(r['original_sample_id'])
        elif ds == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    y = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if y is not None:
            ids.append(sid); ys.append(y)
    y = np.array(ys)
    print('sentiment probe samples:', len(ids), '| pos:', int(y.sum()), '| neg:', int((1 - y).sum()),
          '| by ds:', dict(Counter(manifest[s]['source_dataset'] for s in ids)), flush=True)

    # features
    tr_docs = [meta[s].get('transcript', '') or '' for s in ids]
    splits = np.array([manifest[s]['split'] for s in ids])
    tr, te = splits == 'train', splits == 'test'
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
    tf.fit([tr_docs[i] for i in np.where(tr)[0]])
    T = tf.transform(tr_docs)
    svd = TruncatedSVD(n_components=256, random_state=42).fit(T[tr])
    T = svd.transform(T).astype(np.float32)

    audio = StandardScaler().fit_transform(np.stack([lfeat[s]['audio'] for s in ids]))
    rgb = StandardScaler().fit_transform(np.stack([lfeat[s]['rgb'] for s in ids]))
    flow = StandardScaler().fit_transform(np.stack([lfeat[s]['flow'] for s in ids]))
    face = {v: np.stack([ffeat[s][v] for s in ids]).astype(np.float32) for v in VIEWS}
    pca = PCA(n_components=256, random_state=42).fit(face['clean'][tr])
    face = {v: pca.transform(face[v]) for v in VIEWS}

    results = []
    def probe(name, Xclean, Xmasked):
        clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
        clf.fit(Xclean[tr], y[tr])
        row = dict(probe=name)
        for tag, X in (('clean', Xclean), ('s1', Xmasked['s1']), ('s2', Xmasked['s2']),
                       ('s3', Xmasked['s3']), ('erase', Xmasked['erase'])):
            pred = clf.predict(X[te])
            row[tag] = accuracy_score(y[te], pred)
            row[tag + '_uar'] = balanced_accuracy_score(y[te], pred)
            row[tag + '_f1'] = f1_score(y[te], pred, average='macro')
        row['mask_gap_s1'] = row['clean'] - row['s1']
        row['mask_gap_s3'] = row['clean'] - row['s3']
        results.append(row)
        print(name, 'clean=%.4f s1=%.4f s3=%.4f gap(s1)=%.4f' % (row['clean'], row['s1'], row['s3'], row['mask_gap_s1']), flush=True)

    # probes trained on CLEAN features; masked eval by swapping the face block
    for name, Xbase in (('text', T), ('audio', audio), ('rgb', rgb), ('flow', flow)):
        if Xbase.ndim == 1:
            Xbase = Xbase.reshape(-1, 1)
        probe(name, Xbase, {v: Xbase for v in ('s1', 's2', 's3', 'erase')})
    probe('face', face['clean'], face)
    fusion_clean = np.concatenate([T, audio, rgb, flow, face['clean']], axis=1)
    fusion_masked = {v: np.concatenate([T, audio, rgb, flow, face[v]], axis=1) for v in VIEWS[1:]}
    probe('fusion(text+audio+rgb+flow+face)', fusion_clean, fusion_masked)

    # save
    fields = ['probe', 'clean', 's1', 's2', 's3', 'erase', 'mask_gap_s1', 'mask_gap_s3',
              'clean_uar', 's1_uar', 's3_uar', 'clean_f1', 's1_f1', 's3_f1']
    with open(os.path.join(RES, 'sentiment_probe_masks.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, '') for k in fields})
    L = ['# Sentiment probe under synthetic face masks\n',
         f'Samples: {len(ids)} sentiment-labeled clips (MOSEI+MELD, near-frontal, with face crops)',
         f'Train {int(tr.sum())} / test {int(te.sum())}; binary sentiment (positive vs negative, neutral dropped).',
         'Probes trained on CLEAN features; at test time only the face block is replaced by masked variants.',
         '', '## Acc-2 (binary accuracy)',
         '| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in results:
        L.append(f"| {r['probe']} | {r['clean']:.4f} | {r['s1']:.4f} | {r['s2']:.4f} | {r['s3']:.4f} | {r['erase']:.4f} | {r['mask_gap_s1']:+.4f} | {r['mask_gap_s3']:+.4f} |")
    L += ['', '## UAR', '| probe | clean | S1 | S3 |', '|---|---:|---:|---:|']
    for r in results:
        L.append(f"| {r['probe']} | {r['clean_uar']:.4f} | {r['s1_uar']:.4f} | {r['s3_uar']:.4f} |")
    open(os.path.join(RES, 'sentiment_probe_masks.md'), 'w').write('\n'.join(L) + '\n')
    print('saved', os.path.join(RES, 'sentiment_probe_masks.md'))


if __name__ == '__main__':
    main()
