"""Upper-face vs lower-face vs full-face probes, and fusion with upper-face view.

Question: at our crop resolution the face channel is weak; does a larger (224px)
upper-face view (eyes/brows/forehead) recover accuracy, and does adding the
mask-invariant upper-face view to a multimodal fusion reduce the synthetic-mask gap?

Views:
  full96   - full-face ResNet features (96px) + synthetic mask variants from features_face_full
  upper96  - upper 50% of the face crop at 96px (mask-invariant by construction)
  upper224 - upper 50% of the face crop at 224px
  lower96  - lower 50% (mouth/chin; destroyed by masks)
Evaluation: v2 test split, 7-class emotion and binary sentiment (MOSEI+MELD).
"""
import csv, glob, json, os, re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
UP96 = os.path.join(EXP, 'features_upperface')
UP224 = os.path.join(EXP, 'features_upperface224')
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


def load_all():
    light = load_npz_dir(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz_dir(FACE, VIEWS)
    up96 = load_npz_dir(UP96, ['upper', 'lower', 'full'])
    up224 = load_npz_dir(UP224, ['upper', 'lower', 'full'])
    manifest = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    ids = sorted(set(light) & set(full) & set(up96) & set(up224))
    print('ids with all feature sets:', len(ids), flush=True)
    return light, full, up96, up224, manifest, ids


def sentiment_labels(manifest, ids):
    mos, mel = {}, {}
    p = os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl')
    d = pd.read_pickle(p)
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            mos[str(i)] = 1 if s > 0 else (0 if s < 0 else None)
    base = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw')
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(base, fname)
        if not os.path.exists(fp):
            continue
        for _, r in pd.read_csv(fp).iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            y = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if y is not None:
                mel[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = y
    ids2, ys = [], []
    for sid in ids:
        r = manifest[sid]
        y = None
        if r['source_dataset'] == 'CMU-MOSEI':
            y = mos.get(r['original_sample_id'])
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    y = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if y is not None:
            ids2.append(sid); ys.append(y)
    return ids2, np.array(ys)


def blocks(light, full, up96, up224, manifest, ids):
    audio = np.stack([light[s]['audio'] for s in ids])
    rgb = np.stack([light[s]['rgb'] for s in ids])
    flow = np.stack([light[s]['flow'] for s in ids])
    audio = StandardScaler().fit_transform(audio)
    rgb = StandardScaler().fit_transform(rgb)
    flow = StandardScaler().fit_transform(flow)
    pca = PCA(n_components=128, random_state=42)
    full_v = {v: pca.fit_transform(np.stack([full[s][v] for s in ids])) for v in VIEWS}
    up = PCA(n_components=128, random_state=42).fit_transform(np.stack([up96[s]['upper'] for s in ids]))
    lo = PCA(n_components=128, random_state=42).fit_transform(np.stack([up96[s]['lower'] for s in ids]))
    up224v = PCA(n_components=128, random_state=42).fit_transform(np.stack([up224[s]['upper'] for s in ids]))
    base = np.concatenate([audio, rgb, flow], axis=1).astype(np.float32)
    return base, full_v, up, lo, up224v


def probe(name, Xtr, y, tr, Xte_clean_views, yte, te):
    clf = LogisticRegression(max_iter=2000, C=1.0, class_weight='balanced')
    clf.fit(Xtr[tr], y[tr])
    out = dict(probe=name)
    for tag, X in Xte_clean_views.items():
        pred = clf.predict(X[te])
        out[tag] = accuracy_score(yte, pred)
        out[tag + '_uar'] = balanced_accuracy_score(yte, pred)
        out[tag + '_f1'] = f1_score(yte, pred, average='macro')
    return out


def main():
    light, full, up96, up224, manifest, ids = load_all()
    splits = np.array([manifest[s]['split'] for s in ids])
    y7 = np.array([int(manifest[s]['canonical_label_id']) for s in ids])
    tr, te = splits == 'train', splits == 'test'
    base, full_v, up, lo, up224v = blocks(light, full, up96, up224, manifest, ids)
    print('train/test:', int(tr.sum()), int(te.sum()), flush=True)

    rows = []
    # 7-class probes
    rows.append(probe('face_full96', np.concatenate([base, full_v['clean']], 1), y7, tr,
                      {k: np.concatenate([base, full_v[k]], 1) for k in VIEWS}, y7, te))
    rows.append(probe('face_upper96', np.concatenate([base, up], 1), y7, tr,
                      {'clean': np.concatenate([base, up], 1), 's1': np.concatenate([base, up], 1),
                       's2': np.concatenate([base, up], 1), 's3': np.concatenate([base, up], 1),
                       'erase': np.concatenate([base, up], 1)}, y7, te))
    rows.append(probe('face_upper224', np.concatenate([base, up224v], 1), y7, tr,
                      {v: np.concatenate([base, up224v], 1) for v in VIEWS}, y7, te))
    rows.append(probe('face_lower96', np.concatenate([base, lo], 1), y7, tr,
                      {v: np.concatenate([base, lo], 1) for v in VIEWS}, y7, te))
    rows.append(probe('fusion_full96', np.concatenate([base, full_v['clean']], 1), y7, tr,
                      {k: np.concatenate([base, full_v[k]], 1) for k in VIEWS}, y7, te))
    rows.append(probe('fusion_full96+upper224', np.concatenate([base, full_v['clean'], up224v], 1), y7, tr,
                      {k: np.concatenate([base, full_v[k], up224v], 1) for k in VIEWS}, y7, te))
    rows.append(probe('fusion_full96+upper96', np.concatenate([base, full_v['clean'], up], 1), y7, tr,
                      {k: np.concatenate([base, full_v[k], up], 1) for k in VIEWS}, y7, te))

    # sentiment probes
    sids, ys = sentiment_labels(manifest, ids)
    sidx = {s: i for i, s in enumerate(ids)}
    keep = np.array([sidx[s] for s in sids])
    base_s, full_s, up_s, lo_s, up224_s = base[keep], {v: full_v[v][keep] for v in VIEWS}, up[keep], lo[keep], up224v[keep]
    tr_s = tr[keep]; te_s = te[keep]
    srows = []
    srows.append(probe('sent_face_full96', np.concatenate([base_s, full_s['clean']], 1), ys, tr_s,
                       {k: np.concatenate([base_s, full_s[k]], 1) for k in VIEWS}, ys, te_s))
    srows.append(probe('sent_face_upper224', np.concatenate([base_s, up224_s], 1), ys, tr_s,
                       {v: np.concatenate([base_s, up224_s], 1) for v in VIEWS}, ys, te_s))
    srows.append(probe('sent_fusion_full96', np.concatenate([base_s, full_s['clean']], 1), ys, tr_s,
                       {k: np.concatenate([base_s, full_s[k]], 1) for k in VIEWS}, ys, te_s))
    srows.append(probe('sent_fusion_full96+upper224', np.concatenate([base_s, full_s['clean'], up224_s], 1), ys, tr_s,
                       {k: np.concatenate([base_s, full_s[k], up224_s], 1) for k in VIEWS}, ys, te_s))

    def table(title, rows, cond):
        L = [f'## {title}', f'Samples: {cond} | train/test per split', '',
             '| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
        for r in rows:
            L.append(f"| {r['probe']} | {r['clean']:.4f} | {r['s1']:.4f} | {r['s2']:.4f} | {r['s3']:.4f} | {r['erase']:.4f} | {r['clean']-r['s1']:+.4f} | {r['clean']-r['s3']:+.4f} |")
        return L
    L = ['# Upper-face / crop-resolution probes (masked-face robustness)\n',
         'Full-face features at 96 px lose accuracy under synthetic masks; upper-face views are mask-invariant by construction. This compares their contribution.',
         '']
    L += table('7-class emotion', rows, f'{len(ids)} clips')
    L += ['', f'## Sentiment Acc-2 ({len(sids)} clips)']
    L += ['| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 |', '|---|---:|---:|---:|---:|---:|---:|']
    for r in srows:
        L.append(f"| {r['probe']} | {r['clean']:.4f} | {r['s1']:.4f} | {r['s2']:.4f} | {r['s3']:.4f} | {r['erase']:.4f} | {r['clean']-r['s1']:+.4f} |")
    open(os.path.join(RES, 'upperface_probe.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(emotion=rows, sentiment=srows), open(os.path.join(RES, 'upperface_probe.json'), 'w'), indent=2, default=float)
    print('saved', os.path.join(RES, 'upperface_probe.md'))


if __name__ == '__main__':
    main()
