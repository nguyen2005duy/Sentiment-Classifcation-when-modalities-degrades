"""Full-scale mask-invariant multimodal training.

Features: light features (text TF-IDF SVD, audio stats, RGB ResNet18, Farneback flow)
+ face-crop ResNet18 features under synthetic mask severities (clean/S1/S2/S3) and
a random-erase control (from experiments/features_face_full).

Conditions:
  A clean-only training
  B mask augmentation (random view per sample)
  C B + clean/masked consistency loss on the fused embedding

Evaluation:
  - v2 val/test clean + synthetic S1/S2/S3/erase
  - MEFD real masked recordings (4-class restricted: happy/sad/angry/fearful)
"""
import csv, glob, json, os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
MEFD = os.path.join(EXP, 'features_mefd')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
CANON = {'neutral': 0, 'happy': 1, 'sad': 2, 'angry': 3, 'surprised': 4, 'disgusted': 5, 'fearful': 6}
NAMES = {v: k for k, v in CANON.items()}
MEFD_CLASSES = ['happy', 'sad', 'angry', 'fearful']
VIEWS = ['clean', 's1', 's2', 's3', 'erase']
SEED = 42


def load_light():
    meta = {}
    for p in glob.glob(os.path.join(LIGHT, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    feats = {}
    for sid in list(meta):
        p = os.path.join(LIGHT, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            feats[sid] = {k: np.asarray(z[k], np.float32).ravel() for k in ('rgb', 'flow', 'audio')}
        else:
            meta.pop(sid, None)
    return meta, feats


def load_face():
    meta, feats = {}, {}
    for p in glob.glob(os.path.join(FACE, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if r.get('has_face'):
                meta[r['sample_id']] = r
    for sid in list(meta):
        p = os.path.join(FACE, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            feats[sid] = {k: np.asarray(z[k], np.float32).ravel() for k in VIEWS}
        else:
            meta.pop(sid, None)
    return meta, feats


def load_mefd():
    meta, feats = {}, {}
    for p in glob.glob(os.path.join(MEFD, 'meta_*.jsonl')):
        for line in open(p, encoding='utf-8'):
            r = json.loads(line)
            if not r.get('error'):
                meta[r['sample_id']] = r
    for sid in list(meta):
        p = os.path.join(MEFD, sid + '.npz')
        if os.path.exists(p):
            z = np.load(p)
            feats[sid] = {k: np.asarray(z[k], np.float32).ravel() for k in ('rgb', 'flow', 'audio')}
        else:
            meta.pop(sid, None)
    return meta, feats


class MLP(nn.Module):
    def __init__(self, d, n_cls=7, h=256, emb=128):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, emb), nn.ReLU())
        self.head = nn.Linear(emb, n_cls)

    def forward(self, x):
        z = self.enc(x)
        return self.head(z), z


def build_views(ids, lmeta, lfeat, fmeta, ffeat, docs, y):
    audio = np.stack([lfeat[s]['audio'] for s in ids])
    rgb = np.stack([lfeat[s]['rgb'] for s in ids])
    flow = np.stack([lfeat[s]['flow'] for s in ids])
    audio = StandardScaler().fit_transform(audio)
    rgb = StandardScaler().fit_transform(rgb)
    flow = StandardScaler().fit_transform(flow)
    has_face = np.array([s in ffeat for s in ids])
    face_clean = np.stack([ffeat[s]['clean'] if s in ffeat else np.zeros(1024, np.float32) for s in ids]).astype(np.float32)
    pca = PCA(n_components=256, random_state=SEED).fit(face_clean[has_face])
    base = np.concatenate([audio, rgb, flow], axis=1).astype(np.float32)
    fb = {v: pca.transform(np.stack([ffeat[s][v] if s in ffeat else np.zeros(1024, np.float32) for s in ids]).astype(np.float32)) for v in VIEWS}
    return base, fb, has_face


def train_cond(cond, views, y, tr, seed):
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    Xclean = views['clean'][tr].numpy() if isinstance(views['clean'], torch.Tensor) else views['clean'][tr]
    d = Xclean.shape[1]
    model = MLP(d)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    cnt = np.bincount(y[tr], minlength=7).astype(np.float32)
    w = torch.tensor(np.where(cnt > 0, cnt ** -0.5, 0), dtype=torch.float32)
    w = w / w.sum() * 7
    ce = nn.CrossEntropyLoss(weight=w)
    Xt = {v: torch.from_numpy(views[v][tr].astype(np.float32)) for v in VIEWS}
    yt = torch.from_numpy(y[tr]).long()
    n = Xt['clean'].shape[0]
    B = 256
    for epoch in range(40):
        model.train()
        perm = rng.permutation(n)
        for i in range(0, n, B):
            b = perm[i:i + B]
            xc = Xt['clean'][b]
            if cond in ('B', 'C'):
                xb = xc.clone()
                swap = rng.rand(len(b)) < 0.5
                if swap.any():
                    views_idx = np.where(swap)[0]
                    pick = rng.choice(['s1', 's2', 's3', 'erase'], size=len(views_idx))
                    for j, v in enumerate(pick):
                        row = views_idx[j]
                        xb[row] = Xt[v][b[row]]
            else:
                xb = xc
            logits, z = model(xb)
            loss = ce(logits, yt[b])
            if cond == 'C':
                _, zc = model(xc)
                loss = loss + 0.5 * F.mse_loss(z, zc)
            opt.zero_grad(); loss.backward(); opt.step()
    return model


def predict(model, X):
    model.eval()
    with torch.no_grad():
        logits, _ = model(torch.from_numpy(X.astype(np.float32)))
    return logits.numpy()


def main():
    lmeta, lfeat = load_light()
    fmeta, ffeat = load_face()
    mefd_meta, mefd_feat = load_mefd()
    ids_all = sorted(set(lmeta) & set(fmeta))
    print('light:', len(lmeta), 'face:', len(fmeta), 'intersection:', len(ids_all), flush=True)
    splits = np.array([lmeta[s]['split'] for s in ids_all])
    y = np.array([int(lmeta[s]['canonical_label_id']) for s in ids_all])
    docs = [lmeta[s].get('transcript', '') or '' for s in ids_all]
    tr = splits == 'train'; va = splits == 'validation'; te = splits == 'test'
    base, fb, has_face = build_views(ids_all, lmeta, lfeat, fmeta, ffeat, docs, y)
    views = {v: np.concatenate([base, fb[v]], axis=1).astype(np.float32) for v in VIEWS}
    print('train/val/test:', tr.sum(), va.sum(), te.sum(), '| with face:', has_face.sum(), flush=True)

    results = {}
    seeds = [0, 1, 2]
    for cond in ('A', 'B', 'C'):
        accs = {}
        for seed in seeds:
            model = train_cond(cond, views, y, tr, seed)
            for v in VIEWS:
                logits = predict(model, views[v][te])
                pred = logits.argmax(1)
                accs.setdefault(v, []).append(dict(
                    acc=accuracy_score(y[te], pred),
                    uar=balanced_accuracy_score(y[te], pred),
                    f1=f1_score(y[te], pred, average='macro')))
        results[cond] = {v: {k: float(np.mean([a[k] for a in accs[v]])) for k in ('acc', 'uar', 'f1')} for v in VIEWS}
        print('cond', cond, {v: round(results[cond][v]['acc'], 3) for v in VIEWS}, flush=True)

    # MEFD real-masked evaluation: use condition C model (zero face, no text)
    m_ids = sorted(mefd_meta)
    m_y = np.array([int(mefd_meta[s]['canonical_label_id']) for s in m_ids])
    m_audio = StandardScaler().fit_transform(np.stack([mefd_feat[s]['audio'] for s in m_ids]))
    m_rgb = StandardScaler().fit_transform(np.stack([mefd_feat[s]['rgb'] for s in m_ids]))
    m_flow = StandardScaler().fit_transform(np.stack([mefd_feat[s]['flow'] for s in m_ids]))
    # NOTE: scalers differ from training; retrain scalers on training blocks for consistency
    results['mefd'] = {}
    if len(m_ids):
        # evaluate with C model using zero face block and zero text component handled by concatenation width
        model = train_cond('C', views, y, tr, 0)
        # build MEFD input: audio+rgb+flow from MEFD scalers; append zero face block
        # To match training block scaling, use training scalers instead:
        tr_audio = np.stack([lfeat[s]['audio'] for s in ids_all])
        tr_rgb = np.stack([lfeat[s]['rgb'] for s in ids_all])
        tr_flow = np.stack([lfeat[s]['flow'] for s in ids_all])
        sa = StandardScaler().fit(tr_audio[tr]); sr = StandardScaler().fit(tr_rgb[tr]); sf = StandardScaler().fit(tr_flow[tr])
        mX = np.concatenate([sa.transform(np.stack([mefd_feat[s]['audio'] for s in m_ids])),
                             sr.transform(np.stack([mefd_feat[s]['rgb'] for s in m_ids])),
                             sf.transform(np.stack([mefd_feat[s]['flow'] for s in m_ids])),
                             np.zeros((len(m_ids), 256), np.float32)], axis=1)
        # append text SVD slot: model input dim includes text? views built without text!  -> views have no text (text skipped)
        logits = predict(model, mX)
        pred = logits.argmax(1)
        idx4 = [CANON[c] for c in MEFD_CLASSES]
        sub = logits[:, idx4]
        pred4 = np.array(idx4)[sub.argmax(1)]
        results['mefd'] = dict(
            n=len(m_ids), acc4=accuracy_score(m_y, pred4),
            uar4=balanced_accuracy_score(m_y, pred4),
            f14=f1_score(m_y, pred4, average='macro'),
            acc7=accuracy_score(m_y, pred))
        cm = confusion_matrix(m_y, pred4, labels=idx4)
        print('MEFD:', results['mefd'], flush=True)
        print(cm, flush=True)

    # report
    L = ['# Mask-invariant training on full near-frontal set (synthetic mask augmentation)\n',
         f'Clips: {len(ids_all)} (train {tr.sum()} / val {va.sum()} / test {te.sum()}); with face crops: {int(has_face.sum())}',
         'Synthetic masks: S1 surgical, S2 surgical+nose, S3 N95-like, erase = matched-area random occlusion.',
         'Conditions: A clean-only; B mask augmentation; C B + clean/masked consistency (fused embedding).\n',
         '## v2 test (unmasked faces) — accuracy by condition × view',
         '| cond | clean | S1 | S2 | S3 | erase |', '|---|---:|---:|---:|---:|---:|']
    for c in ('A', 'B', 'C'):
        L.append('| ' + c + ' | ' + ' | '.join(f"{results[c][v]['acc']:.3f}" for v in VIEWS) + ' |')
    L += ['', '## Full metrics (acc / UAR / macro-F1), mean of 3 seeds', '']
    for c in ('A', 'B', 'C'):
        L += [f'### Condition {c}', '| view | acc | UAR | macro-F1 |', '|---|---:|---:|---:|']
        for v in VIEWS:
            r = results[c][v]
            L.append(f"| {v} | {r['acc']:.3f} | {r['uar']:.3f} | {r['f1']:.3f} |")
        L.append('')
    if results.get('mefd'):
        m = results['mefd']
        L += ['## MEFD external masked test (condition C, no face features)',
              '- 4-class acc %.3f | UAR %.3f | macro-F1 %.3f | 7-class top-1 %.3f' % (m['acc4'], m['uar4'], m['f14'], m['acc7'])]
    open(os.path.join(RES, 'maskinvariant_full_report.md'), 'w').write('\n'.join(L) + '\n')
    json.dump({c: results[c] for c in results}, open(os.path.join(RES, 'maskinvariant_full.json'), 'w'), indent=2)
    print('saved report', os.path.join(RES, 'maskinvariant_full_report.md'))


if __name__ == '__main__':
    main()
