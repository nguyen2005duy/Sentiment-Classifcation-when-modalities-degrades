"""Upper-face vs full-face probes on a 12k stratified subset (96 vs 224 px).

Uses features_upperface_fast (upper96, lower96, upper224) + features_face_full
(full-face masks) + light features (audio/rgb/flow). Evaluates 7-class emotion
and binary sentiment on the subset test split.
"""
import csv, glob, json, os, re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
UP = os.path.join(EXP, 'features_upperface_fast')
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
    up = load_npz_dir(UP, ['upper96', 'lower96', 'upper224'])
    subset = {r['sample_id']: r for r in csv.DictReader(open('/tmp/uf_subset.csv', encoding='utf-8'))}
    ids = sorted(set(subset) & set(light) & set(full) & set(up))
    manifest = subset
    print('ids:', len(ids), flush=True)
    splits = np.array([manifest[s]['split'] for s in ids])
    y = np.array([int(manifest[s]['canonical_label_id']) for s in ids])
    tr, te = splits == 'train', splits == 'test'
    print('train/test:', int(tr.sum()), int(te.sum()), flush=True)

    audio = StandardScaler().fit_transform(np.stack([light[s]['audio'] for s in ids]))
    rgb = StandardScaler().fit_transform(np.stack([light[s]['rgb'] for s in ids]))
    flow = StandardScaler().fit_transform(np.stack([light[s]['flow'] for s in ids]))
    base = np.concatenate([audio, rgb, flow], axis=1).astype(np.float32)
    full_v = {v: PCA(n_components=128, random_state=42).fit_transform(np.stack([full[s][v] for s in ids])) for v in VIEWS}
    up96 = PCA(n_components=128, random_state=42).fit_transform(np.stack([up[s]['upper96'] for s in ids]))
    up224 = PCA(n_components=128, random_state=42).fit_transform(np.stack([up[s]['upper224'] for s in ids]))
    lo96 = PCA(n_components=128, random_state=42).fit_transform(np.stack([up[s]['lower96'] for s in ids]))

    def run(name, Xtr, views, yy, trm, tem):
        clf = SGDClassifier(loss='log_loss', max_iter=300, tol=1e-3, random_state=42, class_weight='balanced')
        clf.fit(Xtr[trm], yy[trm])
        print(' fitted', name, flush=True)
        row = dict(probe=name)
        for tag, X in views.items():
            pred = clf.predict(X[tem])
            row[tag] = accuracy_score(yy[tem], pred)
            row[tag + '_uar'] = balanced_accuracy_score(yy[tem], pred)
            row[tag + '_f1'] = f1_score(yy[tem], pred, average='macro')
        return row

    rows = []
    same = lambda X: {v: X for v in VIEWS}
    rows.append(run('face_full96', np.concatenate([base, full_v['clean']], 1),
                    {k: np.concatenate([base, full_v[k]], 1) for k in VIEWS}, y, tr, te))
    rows.append(run('face_upper96', np.concatenate([base, up96], 1), same(np.concatenate([base, up96], 1)), y, tr, te))
    rows.append(run('face_upper224', np.concatenate([base, up224], 1), same(np.concatenate([base, up224], 1)), y, tr, te))
    rows.append(run('face_lower96', np.concatenate([base, lo96], 1), same(np.concatenate([base, lo96], 1)), y, tr, te))
    rows.append(run('fusion_full96', np.concatenate([base, full_v['clean']], 1),
                    {k: np.concatenate([base, full_v[k]], 1) for k in VIEWS}, y, tr, te))
    rows.append(run('fusion_full96+upper96', np.concatenate([base, full_v['clean'], up96], 1),
                    {k: np.concatenate([base, full_v[k], up96], 1) for k in VIEWS}, y, tr, te))
    rows.append(run('fusion_full96+upper224', np.concatenate([base, full_v['clean'], up224], 1),
                    {k: np.concatenate([base, full_v[k], up224], 1) for k in VIEWS}, y, tr, te))
    print('emotion done', flush=True)

    # sentiment labels
    mos = {}
    d = pd.read_pickle(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'))
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            mos[str(i)] = 1 if s > 0 else (0 if s < 0 else None)
    mel = {}
    base_csv = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw')
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(base_csv, fname)
        if not os.path.exists(fp):
            continue
        for _, r in pd.read_csv(fp).iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            yy = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if yy is not None:
                mel[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = yy
    sids, ys = [], []
    for sid in ids:
        r = manifest[sid]
        yv = None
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
    b2, f2 = base[keep], {v: full_v[v][keep] for v in VIEWS}
    u96, u224 = up96[keep], up224[keep]
    tr2, te2 = tr[keep], te[keep]
    srows = []
    srows.append(run('sent_face_full96', np.concatenate([b2, f2['clean']], 1),
                     {k: np.concatenate([b2, f2[k]], 1) for k in VIEWS}, ys, tr2, te2))
    srows.append(run('sent_face_upper224', np.concatenate([b2, u224], 1), same(np.concatenate([b2, u224], 1)), ys, tr2, te2))
    srows.append(run('sent_fusion_full96', np.concatenate([b2, f2['clean']], 1),
                     {k: np.concatenate([b2, f2[k]], 1) for k in VIEWS}, ys, tr2, te2))
    srows.append(run('sent_fusion_full96+upper224', np.concatenate([b2, f2['clean'], u224], 1),
                     {k: np.concatenate([b2, f2[k], u224], 1) for k in VIEWS}, ys, tr2, te2))
    print('sentiment done, n=', len(sids), flush=True)

    L = ['# Upper-face (96 vs 224 px) vs full-face probes', '',
         f'Subset: {len(ids)} clips (train {int(tr.sum())} / test {int(te.sum())}); upper/lower crops from YuNet face boxes.',
         'Mask views only change the FULL-face block; upper-face views are mask-invariant by construction.', '',
         '## 7-class emotion — accuracy', '| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 |',
         '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        L.append(f"| {r['probe']} | {r['clean']:.4f} | {r['s1']:.4f} | {r['s2']:.4f} | {r['s3']:.4f} | {r['erase']:.4f} | {r['clean']-r['s1']:+.4f} |")
    L += ['', '## 7-class — UAR (clean / S1)', '| probe | clean UAR | S1 UAR |', '|---|---:|---:|']
    for r in rows:
        L.append(f"| {r['probe']} | {r['clean_uar']:.4f} | {r['s1_uar']:.4f} |")
    L += ['', f'## Sentiment Acc-2 ({len(sids)} clips)', '| probe | clean | S1 | S2 | S3 | erase | gap clean→S1 |',
          '|---|---:|---:|---:|---:|---:|---:|']
    for r in srows:
        L.append(f"| {r['probe']} | {r['clean']:.4f} | {r['s1']:.4f} | {r['s2']:.4f} | {r['s3']:.4f} | {r['erase']:.4f} | {r['clean']-r['s1']:+.4f} |")
    open(os.path.join(RES, 'upperface_probe2.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(dict(emotion=rows, sentiment=srows), open(os.path.join(RES, 'upperface_probe2.json'), 'w'), indent=2, default=float)
    print('saved', os.path.join(RES, 'upperface_probe2.md'))


if __name__ == '__main__':
    main()
