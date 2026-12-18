"""Stacking test: mask augmentation + upper-face (mask-invariant) view + consistency.

On the 12k stratified subset with full-face mask variants and upper-face crops:
  A0: clean training, full-face only
  A1: clean training, full-face + upper-224
  B1: mask augmentation, full-face + upper-224
  C1: B1 + clean/masked consistency loss on the fused embedding
Evaluate on clean / S1 / S2 / S3 / erase (face block swapped; upper view unchanged).
"""
import csv, glob, json, os
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
LIGHT = os.path.join(EXP, 'features_v2_light')
FACE = os.path.join(EXP, 'features_face_full')
UPF = os.path.join(EXP, 'features_upperface_fast')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']
SEED = 42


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


class MLP(nn.Module):
    def __init__(self, d, h=256, emb=128, n_cls=7):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.3), nn.Linear(h, emb), nn.ReLU())
        self.head = nn.Linear(emb, n_cls)

    def forward(self, x):
        z = self.enc(x)
        return self.head(z), z


def main():
    light = load_npz_dir(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz_dir(FACE, VIEWS)
    up = load_npz_dir(UPF, ['upper96', 'upper224'])
    man = {r['sample_id']: r for r in csv.DictReader(open('/tmp/uf_subset.csv', encoding='utf-8'))}
    ids = sorted(set(man) & set(light) & set(full) & set(up))
    print('ids:', len(ids), flush=True)
    splits = np.array([man[s]['split'] for s in ids])
    y = np.array([int(man[s]['canonical_label_id']) for s in ids])
    tr, te = splits == 'train', splits == 'test'

    docs = [man[s].get('transcript', '') or '' for s in ids]
    tf = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=20000, sublinear_tf=True)
    tf.fit([docs[i] for i in np.where(tr)[0]])
    T = tf.transform(docs)
    svd = TruncatedSVD(n_components=128, random_state=SEED).fit(T[tr])
    T = svd.transform(T).astype(np.float32)

    audio = StandardScaler().fit_transform(np.stack([light[s]['audio'] for s in ids]))
    rgb = StandardScaler().fit_transform(np.stack([light[s]['rgb'] for s in ids]))
    flow = StandardScaler().fit_transform(np.stack([light[s]['flow'] for s in ids]))
    full_v = {v: PCA(n_components=64, random_state=SEED).fit_transform(np.stack([full[s][v] for s in ids])) for v in VIEWS}
    up224 = PCA(n_components=64, random_state=SEED).fit_transform(np.stack([up[s]['upper224'] for s in ids]))
    base = np.concatenate([T, audio, rgb, flow], axis=1).astype(np.float32)

    def views(with_upper):
        out = {}
        for v in VIEWS:
            parts = [base, full_v[v]]
            if with_upper:
                parts.append(up224)
            out[v] = np.concatenate(parts, axis=1).astype(np.float32)
        return out

    base_views = views(False)
    up_views = views(True)

    def train_cond(cond, V, seed):
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        Xtr = V['clean'][tr]
        d = Xtr.shape[1]
        model = MLP(d)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
        cnt = np.bincount(y[tr], minlength=7).astype(np.float32)
        w = torch.tensor(np.where(cnt > 0, cnt ** -0.5, 0), dtype=torch.float32)
        w = w / w.sum() * 7
        ce = nn.CrossEntropyLoss(weight=w)
        Xt = {v: torch.from_numpy(V[v][tr].astype(np.float32)) for v in VIEWS}
        yt = torch.from_numpy(y[tr]).long()
        n = len(tr[tr]) if tr.dtype == bool else len(tr)
        n = Xtr.shape[0]
        B = 256
        for epoch in range(40):
            model.train()
            perm = rng.permutation(n)
            for i in range(0, n, B):
                b = perm[i:i + B]
                xc = Xt['clean'][b]
                if cond in ('B1', 'C1'):
                    xb = xc.clone()
                    swap = rng.rand(len(b)) < 0.5
                    if swap.any():
                        wi = np.where(swap)[0]
                        pick = rng.choice(['s1', 's2', 's3', 'erase'], size=len(wi))
                        for j, v in enumerate(pick):
                            xb[wi[j]] = Xt[v][b[wi[j]]]
                else:
                    xb = xc
                logits, z = model(xb)
                loss = ce(logits, yt[b])
                if cond == 'C1':
                    _, zc = model(xc)
                    loss = loss + 0.5 * F.mse_loss(z, zc)
                opt.zero_grad(); loss.backward(); opt.step()
        return model

    def evaluate(model, V):
        model.eval()
        out = {}
        with torch.no_grad():
            for v in VIEWS:
                logits, _ = model(torch.from_numpy(V[v][te].astype(np.float32)))
                pred = logits.argmax(1).numpy()
                out[v] = dict(acc=accuracy_score(y[te], pred),
                              uar=balanced_accuracy_score(y[te], pred),
                              f1=f1_score(y[te], pred, average='macro'))
        return out

    results = {}
    for cond, V in (('A0', base_views), ('A1', up_views), ('B1', up_views), ('C1', up_views)):
        accs = {v: [] for v in VIEWS}
        for seed in (0, 1):
            m = train_cond(cond, V, seed)
            r = evaluate(m, V)
            for v in VIEWS:
                accs[v].append(r[v])
        results[cond] = {v: {k: float(np.mean([a[k] for a in accs[v]])) for k in ('acc', 'uar', 'f1')} for v in VIEWS}
        print(cond, {v: round(results[cond][v]['acc'], 3) for v in VIEWS}, flush=True)

    L = ['# Fusion with upper-face view + mask augmentation + consistency', '',
         f'Subset: {len(ids)} clips (train {int(tr.sum())} / test {int(te.sum())})',
         'A0 clean/full-only; A1 clean/full+upper224; B1 mask-aug/full+upper224; C1 B1 + consistency.',
         'Mask views swap the full-face block; upper-face view is unchanged (mask-invariant).', '',
         '## Accuracy', '| cond | clean | S1 | S2 | S3 | erase | gap clean→S1 | gap clean→S3 |',
         '|---|---:|---:|---:|---:|---:|---:|---:|']
    for c in results:
        r = results[c]
        L.append(f"| {c} | {r['clean']['acc']:.4f} | {r['s1']['acc']:.4f} | {r['s2']['acc']:.4f} | {r['s3']['acc']:.4f} | {r['erase']['acc']:.4f} | {r['clean']['acc']-r['s1']['acc']:+.4f} | {r['clean']['acc']-r['s3']['acc']:+.4f} |")
    L += ['', '## UAR', '| cond | clean | S1 | S3 |', '|---|---:|---:|---:|']
    for c in results:
        r = results[c]
        L.append(f"| {c} | {r['clean']['uar']:.4f} | {r['s1']['uar']:.4f} | {r['s3']['uar']:.4f} |")
    open(os.path.join(RES, 'fusion_upper_masks.md'), 'w').write('\n'.join(L) + '\n')
    json.dump(results, open(os.path.join(RES, 'fusion_upper_masks.json'), 'w'), indent=2, default=float)
    print('saved fusion_upper_masks.md')


if __name__ == '__main__':
    main()
