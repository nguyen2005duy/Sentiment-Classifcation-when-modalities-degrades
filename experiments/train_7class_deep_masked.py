"""7-class masked-emotion training on full near-frontal v2 set using deep features:
MiniLM text + GPU wav2vec2-base audio + RGB/flow + full-face (clean/S1/S2/S3/erase)
+ mask-invariant upper-224 face crops + reliability metadata.

Strictly fits all scalers/PCA on the training split only (no test leakage).
Conditions:
  A0  clean-only, full-face only
  B1  mask augmentation, full + upper-224
  C1  B1 + paired clean/masked consistency on fused embedding
  C2  C1 + clean-teacher knowledge distillation (KD)
  C3  C2 + modality dropout + reliability metadata
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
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


def load_npz_dir(d, keys, want=None):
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
                    v = np.pad(v, (0, max(0, w - v.shape[0])))[:w]
                d2[k] = v
            out[sid] = d2
        except Exception:
            pass
    return out


def fit_transform_split(X, tr_mask, pca_dim=None, seed=42):
    scaler = StandardScaler().fit(X[tr_mask])
    Xs = scaler.transform(X).astype(np.float32)
    if pca_dim is not None and pca_dim < Xs.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=seed).fit(Xs[tr_mask])
        Xs = pca.transform(Xs).astype(np.float32)
    return Xs


class FusionMLP(nn.Module):
    def __init__(self, d, h=256, emb=128, n_cls=7):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(h, emb), nn.LayerNorm(emb), nn.ReLU(),
        )
        self.head = nn.Linear(emb, n_cls)

    def forward(self, x):
        z = self.enc(x)
        return self.head(z), z


def eval_views(model, V, idx, y):
    model.eval()
    out = {}
    with torch.no_grad():
        for v in VIEWS:
            logits, _ = model(torch.from_numpy(V[v][idx]))
            pred = logits.argmax(1).numpy()
            out[v] = dict(
                acc=float(accuracy_score(y[idx], pred)),
                uar=float(balanced_accuracy_score(y[idx], pred)),
                mf1=float(f1_score(y[idx], pred, average='macro', zero_division=0)),
                wf1=float(f1_score(y[idx], pred, average='weighted', zero_division=0)),
            )
    return out


def eval_by_dataset(model, V, idx, y, ds_arr):
    model.eval()
    out = {}
    with torch.no_grad():
        for ds in sorted(set(ds_arr[idx])):
            sub = idx[ds_arr[idx] == ds]
            if len(sub) == 0:
                continue
            out[ds] = {}
            for v in ('clean', 's1', 's3'):
                logits, _ = model(torch.from_numpy(V[v][sub]))
                pred = logits.argmax(1).numpy()
                out[ds][v] = dict(
                    n=int(len(sub)),
                    acc=float(accuracy_score(y[sub], pred)),
                    uar=float(balanced_accuracy_score(y[sub], pred)),
                )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    man_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv')
    man = {r['sample_id']: r for r in csv.DictReader(open(man_path, encoding='utf-8'))}
    orient_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv')
    orient = {r['sample_id']: r for r in csv.DictReader(open(orient_path, encoding='utf-8'))}

    light = load_npz_dir(LIGHT, ['rgb', 'flow', 'audio'])
    full = load_npz_dir(FACE, VIEWS)
    deep = load_npz_dir(DEEP, ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(W2V, ['audio_w2v'], want={'audio_w2v': 1536})
    up = load_npz_dir(UPF, ['upper224'])

    ids = sorted(set(man) & set(light) & set(full) & set(deep) & set(w2v))
    splits = np.array([man[s]['split'] for s in ids])
    ds_arr = np.array([man[s]['source_dataset'] for s in ids])
    y = np.array([int(man[s]['canonical_label_id']) for s in ids])
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    has_up = np.array([s in up for s in ids])
    print(f'ids: {len(ids)} | train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)} | with upper224: {int(has_up.sum())}', flush=True)

    # Strictly train-only scaling & PCA
    T = fit_transform_split(np.stack([deep[s]['text_emb'] for s in ids]), tr, pca_dim=128)
    A = fit_transform_split(np.stack([w2v[s]['audio_w2v'] for s in ids]), tr, pca_dim=128)
    R = fit_transform_split(np.stack([light[s]['rgb'] for s in ids]), tr, pca_dim=64)
    Fl = fit_transform_split(np.stack([light[s]['flow'] for s in ids]), tr, pca_dim=32)

    # Fit face scaler/PCA on clean train only, then transform all mask views with the SAME transform
    clean_face_raw = np.stack([full[s]['clean'] for s in ids])
    f_scaler = StandardScaler().fit(clean_face_raw[tr])
    f_pca = PCA(n_components=64, random_state=42).fit(f_scaler.transform(clean_face_raw[tr]))
    full_v = {v: f_pca.transform(f_scaler.transform(np.stack([full[s][v] for s in ids]))).astype(np.float32) for v in VIEWS}

    up_raw = np.stack([up[s]['upper224'] if s in up else np.zeros(1024, np.float32) for s in ids])
    upv = fit_transform_split(up_raw, tr, pca_dim=64)

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            return float(v) if v not in ('', None) else d
        except Exception:
            return d

    meta_raw = np.array([[
        fnum(s, 'face_detection_rate'),
        fnum(s, 'near_frontal_ratio'),
        fnum(s, 'frontal_ratio'),
        max(0.0, 1.0 - fnum(s, 'mean_abs_yaw', 0.0) / 90.0),
        float(s in up),
    ] for s in ids], np.float32)
    meta = fit_transform_split(meta_raw, tr)

    base = np.concatenate([T, A, R, Fl], axis=1).astype(np.float32)
    # Block offsets for modality dropout in C3: [T:0..128, A:128..256, R+Fl:256..352, face:352..]
    V_full_only = {v: np.concatenate([base, full_v[v]], 1) for v in VIEWS}
    V_full_up = {v: np.concatenate([base, full_v[v], upv], 1) for v in VIEWS}
    V_full_up_meta = {v: np.concatenate([base, full_v[v], upv, meta], 1) for v in VIEWS}

    cnt = np.bincount(y[tr], minlength=7).astype(np.float32)
    cls_w = torch.tensor(np.where(cnt > 0, cnt ** -0.5, 0.0), dtype=torch.float32)
    cls_w = cls_w / cls_w.sum() * 7.0
    ce = nn.CrossEntropyLoss(weight=cls_w)

    def train_one(cond, V, seed, teacher=None):
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        model = FusionMLP(V['clean'].shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        best_val, best_state = -1.0, None
        yt = torch.from_numpy(y[tr_idx]).long()
        mask_views = ['s1', 's2', 's3', 'erase']

        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                b = perm[i:i + 256]
                g = tr_idx[b]
                xc = torch.from_numpy(V['clean'][g])
                yb = yt[b]
                if cond == 'A0':
                    logits, _ = model(xc)
                    loss = ce(logits, yb)
                else:
                    mv = mask_views[rng.randint(0, len(mask_views))]
                    xm = torch.from_numpy(V[mv][g])
                    if cond == 'C3':
                        # Modality dropout: 20% drop text, 15% drop audio to prevent text collapse
                        if rng.rand() < 0.20:
                            xc = xc.clone(); xm = xm.clone()
                            xc[:, :128] = 0.0; xm[:, :128] = 0.0
                        if rng.rand() < 0.15:
                            xc = xc.clone(); xm = xm.clone()
                            xc[:, 128:256] = 0.0; xm[:, 128:256] = 0.0
                    lc, zc = model(xc)
                    lm, zm = model(xm)
                    loss = 0.5 * (ce(lc, yb) + ce(lm, yb))
                    if cond in ('C1', 'C2', 'C3'):
                        loss = loss + 0.5 * F.mse_loss(zm, zc.detach())
                    if cond in ('C2', 'C3') and teacher is not None:
                        with torch.no_grad():
                            t_in = torch.from_numpy(V_full_up['clean'][g])
                            tl, _ = teacher(t_in)
                            tp = F.softmax(tl / 2.0, dim=1)
                        kd = F.kl_div(F.log_softmax(lm / 2.0, dim=1), tp, reduction='batchmean') * 4.0
                        loss = loss + 0.3 * kd
                opt.zero_grad()
                loss.backward()
                opt.step()

            # Validation selection on average clean + S1 UAR
            val_m = eval_views(model, V, va_idx, y)
            score = 0.5 * (val_m['clean']['uar'] + val_m['s1']['uar'])
            if score > best_val:
                best_val = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        return model

    configs = [
        ('A0_clean_full', V_full_only, 'A0'),
        ('B1_aug_full_up', V_full_up, 'B1'),
        ('C1_cons_full_up', V_full_up, 'C1'),
        ('C2_kd_full_up', V_full_up, 'C2'),
        ('C3_kd_moddrop_meta', V_full_up_meta, 'C3'),
    ]

    summary = {}
    per_ds_last = {}
    for seed in args.seeds:
        teacher = train_one('A0', V_full_up, seed)
        for name, V, cond in configs:
            m = train_one(cond, V, seed, teacher=teacher)
            res = eval_views(m, V, te_idx, y)
            summary.setdefault(name, []).append(res)
            if seed == args.seeds[0]:
                per_ds_last[name] = eval_by_dataset(m, V, te_idx, y, ds_arr)

    agg = {}
    for name, runs in summary.items():
        agg[name] = {}
        for v in VIEWS:
            agg[name][v] = {k: float(np.mean([r[v][k] for r in runs])) for k in ('acc', 'uar', 'mf1', 'wf1')}

    out_json = os.path.join(RES, '7class_deep_masked.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(ids), n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
                       n_with_upper=int(has_up.sum()), seeds=args.seeds, agg=agg, per_dataset_seed0=per_ds_last),
                  f, indent=2)

    lines = [
        '# 7-Class Deep Multimodal Masked-Emotion Results',
        '',
        f'Clips: {len(ids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}); with upper-224: {int(has_up.sum())}.',
        f'Features: MiniLM text (128 PCA) + GPU wav2vec2-base (128 PCA) + RGB/flow + full-face (clean/S1/S2/S3/erase) + upper-224 + reliability meta.',
        f'All scalers/PCA fit on train only. Mean over {len(args.seeds)} seeds ({args.seeds}).',
        '',
        '## Test Accuracy & UAR',
        '| Condition | Clean Acc | S1 Acc | S2 Acc | S3 Acc | Erase Acc | Gap Clean→S1 | Clean / S1 / S3 UAR |',
        '|---|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for name, _, _ in configs:
        a = agg[name]
        gap = a['clean']['acc'] - a['s1']['acc']
        lines.append(
            f"| {name} | {a['clean']['acc']:.4f} | {a['s1']['acc']:.4f} | {a['s2']['acc']:.4f} | "
            f"{a['s3']['acc']:.4f} | {a['erase']['acc']:.4f} | {gap:+.4f} | "
            f"{a['clean']['uar']:.4f} / {a['s1']['uar']:.4f} / {a['s3']['uar']:.4f} |"
        )
    out_md = os.path.join(RES, '7class_deep_masked.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Saved:', out_md, flush=True)


if __name__ == '__main__':
    main()
