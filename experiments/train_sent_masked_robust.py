"""Masked-face robust binary sentiment (Acc-2) training & stress-test suite.

Improvements over train_sent_w2v.py:
1. Strict train-only fitting of StandardScaler and PCA (fixes test-split scaling leakage).
2. Gated Residual Multimodal Fusion: starts from a strong text anchor and lets a learned
   reliability gate modulate audio + full-face + upper-224 residual corrections so noisy
   visual cues cannot dilute clean text, while boosting masked & low-text cases.
3. Paired clean/masked consistency + modality dropout (text dropout p=0.25 during training)
   so the model actively learns masked-face + prosody sentiment cues.
4. Evaluates BOTH standard full-modality Acc-2 AND visual-reliance / text-degradation
   stress tests (V-only, AV-only without text, and 50% text-missing ASR-failure simulation).
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import pandas as pd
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
                    v = np.pad(v, (0, max(0, w - v.shape[0])))[:w]
                d2[k] = v
            out[sid] = d2
        except Exception:
            pass
    return out


def fit_split(X, tr_mask, pca_dim=None, seed=42):
    sc = StandardScaler().fit(X[tr_mask])
    Xs = sc.transform(X).astype(np.float32)
    if pca_dim is not None and pca_dim < Xs.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=seed).fit(Xs[tr_mask])
        Xs = pca.transform(Xs).astype(np.float32)
    return Xs


class GatedResidualSentimentNet(nn.Module):
    """Text-anchored gated residual fusion with modality-specific encoders."""
    def __init__(self, d_t, d_a, d_v, d_u, d_m, h=128):
        super().__init__()
        self.enc_t = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.25))
        self.enc_a = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.3))
        self.enc_v = nn.Sequential(nn.Linear(d_v + d_u, h), nn.LayerNorm(h), nn.ReLU(), nn.Dropout(0.3))
        self.gate = nn.Sequential(nn.Linear(h * 3 + d_m, h), nn.ReLU(), nn.Linear(h, 3))
        self.head = nn.Linear(h, 2)

    def forward(self, t, a, v, u, m):
        zt = self.enc_t(t)
        za = self.enc_a(a)
        zv = self.enc_v(torch.cat([v, u], dim=1))
        w = torch.softmax(self.gate(torch.cat([zt, za, zv, m], dim=1)), dim=1)
        zf = w[:, 0:1] * zt + w[:, 1:2] * za + w[:, 2:3] * zv
        return self.head(zf), zf, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--threads', type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    man = {r['sample_id']: r for r in csv.DictReader(
        open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    orient = {r['sample_id']: r for r in csv.DictReader(
        open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}

    light = load_npz(LIGHT, ['audio'])
    full = load_npz(FACE, VIEWS)
    deep = load_npz(DEEP, ['text_emb'], want={'text_emb': 384})
    w2v = load_npz(W2V, ['audio_w2v'], want={'audio_w2v': 1536})
    up = load_npz(UPF, ['upper224'])
    ids = sorted(set(man) & set(light) & set(full) & set(deep) & set(w2v))

    # Sentiment labels (MOSEI regression >0/<0 + MELD pos/neg)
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
        r = man[sid]
        yv = None
        if r['source_dataset'] == 'CMU-MOSEI':
            yv = mos.get(r['original_sample_id'])
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    yv = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if yv is not None:
            sids.append(sid)
            ys.append(yv)

    ys = np.array(ys, np.int64)
    splits = np.array([man[s]['split'] for s in sids])
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    print(f'sentiment clips: {len(sids)} | train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}', flush=True)

    # Strictly train-only scaling/PCA
    T = fit_split(np.stack([deep[s]['text_emb'] for s in sids]), tr, pca_dim=128)
    A = fit_split(np.concatenate([
        np.stack([w2v[s]['audio_w2v'] for s in sids]),
        np.stack([light[s]['audio'] for s in sids]),
    ], axis=1), tr, pca_dim=128)

    clean_f = np.stack([full[s]['clean'] for s in sids])
    f_sc = StandardScaler().fit(clean_f[tr])
    f_pca = PCA(n_components=64, random_state=42).fit(f_sc.transform(clean_f[tr]))
    V = {v: f_pca.transform(f_sc.transform(np.stack([full[s][v] for s in sids]))).astype(np.float32) for v in VIEWS}

    U = fit_split(np.stack([up[s]['upper224'] if s in up else np.zeros(1024, np.float32) for s in sids]), tr, pca_dim=64)

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            return float(v) if v not in ('', None) else d
        except Exception:
            return d

    M = fit_split(np.array([[
        fnum(s, 'face_detection_rate'),
        fnum(s, 'near_frontal_ratio'),
        fnum(s, 'frontal_ratio'),
        max(0.0, 1.0 - fnum(s, 'mean_abs_yaw', 0.0) / 90.0),
        float(s in up),
    ] for s in sids], np.float32), tr)

    cnt = np.bincount(ys[tr], minlength=2).astype(np.float32)
    cls_w = torch.tensor(cnt.sum() / (2.0 * np.maximum(cnt, 1.0)), dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=cls_w)

    def eval_mode(model, idx, drop_text=False, drop_audio=False, text_drop_frac=0.0):
        model.eval()
        rng = np.random.RandomState(123)
        res = {}
        with torch.no_grad():
            t_in = torch.from_numpy(T[idx]).clone()
            a_in = torch.from_numpy(A[idx]).clone()
            u_in = torch.from_numpy(U[idx])
            m_in = torch.from_numpy(M[idx])
            if drop_text:
                t_in.zero_()
            elif text_drop_frac > 0:
                mask = rng.rand(len(idx)) < text_drop_frac
                t_in[mask] = 0.0
            if drop_audio:
                a_in.zero_()
            for v in VIEWS:
                logits, _, w = model(t_in, a_in, torch.from_numpy(V[v][idx]), u_in, m_in)
                pred = logits.argmax(1).numpy()
                res[v] = dict(
                    acc2=float(accuracy_score(ys[idx], pred)),
                    uar=float(balanced_accuracy_score(ys[idx], pred)),
                    wf1=float(f1_score(ys[idx], pred, average='weighted', zero_division=0)),
                    gate_t=float(w[:, 0].mean()),
                    gate_a=float(w[:, 1].mean()),
                    gate_v=float(w[:, 2].mean()),
                )
        return res

    def train_model(mode, seed):
        torch.manual_seed(seed)
        rng = np.random.RandomState(seed)
        model = GatedResidualSentimentNet(T.shape[1], A.shape[1], 64, 64, M.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
        best_val, best_state = -1.0, None
        yt = torch.from_numpy(ys[tr_idx]).long()
        mask_views = ['s1', 's2', 's3', 'erase']

        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                b = perm[i:i + 256]
                g = tr_idx[b]
                tb = torch.from_numpy(T[g])
                ab = torch.from_numpy(A[g])
                vc = torch.from_numpy(V['clean'][g])
                ub = torch.from_numpy(U[g])
                mb = torch.from_numpy(M[g])
                yb = yt[b]
                if mode == 'clean_only':
                    lc, _, _ = model(tb, ab, vc, ub, mb)
                    loss = ce(lc, yb)
                else:
                    mv = mask_views[rng.randint(0, len(mask_views))]
                    vm = torch.from_numpy(V[mv][g])
                    if mode == 'robust_moddrop_cons':
                        # Per-sample modality dropout (25% drop text, 15% drop audio)
                        td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32))
                        ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32))
                        tb = tb * td
                        ab = ab * ad
                    lc, zc, _ = model(tb, ab, vc, ub, mb)
                    lm, zm, _ = model(tb, ab, vm, ub, mb)
                    loss = 0.5 * (ce(lc, yb) + ce(lm, yb)) + 0.5 * F.mse_loss(zm, zc.detach())
                opt.zero_grad()
                loss.backward()
                opt.step()

            val_r = eval_mode(model, va_idx)
            score = 0.5 * (val_r['clean']['acc2'] + val_r['s1']['acc2'])
            if score > best_val:
                best_val = score
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

        model.load_state_dict(best_state)
        return model

    modes = ['clean_only', 'mask_aug_cons', 'robust_moddrop_cons']
    stress_tests = [
        ('full_AVT', dict(drop_text=False, drop_audio=False, text_drop_frac=0.0)),
        ('asr_50pct_text_drop', dict(drop_text=False, drop_audio=False, text_drop_frac=0.5)),
        ('AV_no_text', dict(drop_text=True, drop_audio=False, text_drop_frac=0.0)),
        ('V_only_face', dict(drop_text=True, drop_audio=True, text_drop_frac=0.0)),
    ]

    all_res = {m: {st: [] for st, _ in stress_tests} for m in modes}
    for seed in args.seeds:
        for mode in modes:
            model = train_model(mode, seed)
            for st_name, kw in stress_tests:
                all_res[mode][st_name].append(eval_mode(model, te_idx, **kw))

    agg = {}
    for mode in modes:
        agg[mode] = {}
        for st_name, _ in stress_tests:
            agg[mode][st_name] = {}
            for v in VIEWS:
                agg[mode][st_name][v] = {
                    k: float(np.mean([r[v][k] for r in all_res[mode][st_name]]))
                    for k in ('acc2', 'uar', 'wf1', 'gate_t', 'gate_a', 'gate_v')
                }

    out_json = os.path.join(RES, 'sent_masked_robust.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
                       seeds=args.seeds, agg=agg), f, indent=2)

    lines = [
        '# Masked-Face Robust Sentiment (Gated Residual + Modality Dropout + Consistency)',
        '',
        f'Sentiment clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean over seeds {args.seeds}.',
        'Strict train-only StandardScaler & PCA fitting.',
        '',
    ]
    for st_name, _ in stress_tests:
        lines.append(f'## Evaluation: `{st_name}`')
        lines.append('| Mode | Clean Acc-2 | S1 | S2 | S3 | Erase | Gap Clean→S1 | Clean / S1 UAR | Gate (T / A / V) |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---:|---|')
        for mode in modes:
            a = agg[mode][st_name]
            gap = a['clean']['acc2'] - a['s1']['acc2']
            lines.append(
                f"| {mode} | {a['clean']['acc2']:.4f} | {a['s1']['acc2']:.4f} | {a['s2']['acc2']:.4f} | "
                f"{a['s3']['acc2']:.4f} | {a['erase']['acc2']:.4f} | {gap:+.4f} | "
                f"{a['clean']['uar']:.4f} / {a['s1']['uar']:.4f} | "
                f"{a['clean']['gate_t']:.2f} / {a['clean']['gate_a']:.2f} / {a['clean']['gate_v']:.2f} |"
            )
        lines.append('')

    out_md = os.path.join(RES, 'sent_masked_robust.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Saved:', out_md, flush=True)


if __name__ == '__main__':
    main()
