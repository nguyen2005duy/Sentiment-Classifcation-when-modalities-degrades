"""GPU Benchmark of 6 Training Methods for Masked-Face Sentiment Analysis
with Visible Upper-Face Micro-Expressions (RTX 4090).

Features (strictly train-only StandardScaler / PCA):
  - Text: RoBERTa-sentiment (768-d + 3 logits) + MiniLM (384-d)
  - Audio: GPU wav2vec2-base (1536-d) + log-mel stats
  - Full-face FER-ViT (trpakov/vit-face-expression) on realistic synthesized masks:
      clean, S1 (surgical_blue), S3 (n95_white), dark (fabric_dark)
  - Visible Upper-Face Micro-Expressions:
      Upper-224 FER-ViT (mean + temporal velocity + peak delta + 7-cls logit trajectory)
      + 64-d explicit upper-face optical flow (4 eye/brow/glabella/cheek ROIs) & landmark velocity
  - Reliability metadata (detection rate, near-frontal ratio, frontal ratio, yaw quality)

Methods compared (3 seeds, RTX 4090):
  M1_clean_only        : Gated fusion trained on clean faces only
  M2_mask_aug_cons     : Realistic mask augmentation + paired clean/masked consistency
  M3_gated_moddrop     : Gated residual + per-sample modality dropout + consistency
  M4_clean_teacher_kd  : Clean-teacher -> masked-student KD + feature alignment + moddrop
  M5_xmodal_transformer: 5-token Cross-Modal Transformer [T, A, Full, UpMicroViT, UpMotion] + KD + moddrop
  M6_multitask_xmodal  : M5 + Multi-Task (Binary Sentiment + MOSEI Intensity + 7-Class Emotion)
  M6_no_upper_micro    : Ablation of M6 without visible upper-face micro-expression tokens
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's3', 'dark']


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


def fit_split(X, tr_mask, pca_dim=None, seed=42):
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    sc = StandardScaler().fit(X[tr_mask])
    Xs = sc.transform(X).astype(np.float32)
    if pca_dim is not None and pca_dim < Xs.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=seed).fit(Xs[tr_mask])
        Xs = pca.transform(Xs).astype(np.float32)
    return Xs


class GatedFusionNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=192):
        super().__init__()
        self.enc_t = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.enc_a = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.enc_v = nn.Sequential(nn.Linear(d_v + d_u + d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.gate = nn.Sequential(nn.Linear(h * 3 + d_m, h), nn.GELU(), nn.Linear(h, 3))
        self.head_sent = nn.Linear(h, 2)
        self.head_reg = nn.Linear(h, 1)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        zt = self.enc_t(t)
        za = self.enc_a(a)
        zv = self.enc_v(torch.cat([v, u, mot], dim=1))
        w = torch.softmax(self.gate(torch.cat([zt, za, zv, m], dim=1)), dim=1)
        zf = w[:, 0:1] * zt + w[:, 1:2] * za + w[:, 2:3] * zv
        return self.head_sent(zf), self.head_reg(zf).squeeze(-1), self.head_emo(zf), zf, zv, w


class CrossModalMicroTransformer(nn.Module):
    """5-token Cross-Modal Transformer over [Text, Audio, FullFace, UpperMicroViT, UpperMotion]."""
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=192, n_heads=4, n_layers=2):
        super().__init__()
        self.proj_t = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.proj_a = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.proj_v = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.proj_u = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.proj_mot = nn.Sequential(nn.Linear(d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.mod_emb = nn.Parameter(torch.randn(1, 5, h) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=h, nhead=n_heads, dim_feedforward=h * 2, dropout=0.25,
            activation='gelu', batch_first=True, norm_first=True
        )
        self.xformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.rel_gate = nn.Sequential(nn.Linear(h * 5 + d_m, h), nn.GELU(), nn.Linear(h, 5))
        self.head_sent = nn.Linear(h, 2)
        self.head_reg = nn.Linear(h, 1)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        zt = self.proj_t(t)
        za = self.proj_a(a)
        zv = self.proj_v(v)
        zu = self.proj_u(u)
        zm = self.proj_mot(mot)
        tokens = torch.stack([zt, za, zv, zu, zm], dim=1) + self.mod_emb
        out_tok = self.xformer(tokens)
        flat = out_tok.reshape(out_tok.size(0), -1)
        w = torch.softmax(self.rel_gate(torch.cat([flat, m], dim=1)), dim=1)  # (B, 5)
        zf = (out_tok * w.unsqueeze(-1)).sum(dim=1)
        zv_all = (out_tok[:, 2, :] + out_tok[:, 3, :] + out_tok[:, 4, :]) / 3.0
        # Aggregate gate to 3-way (T, A, V_total) for uniform logging
        w3 = torch.stack([w[:, 0], w[:, 1], w[:, 2] + w[:, 3] + w[:, 4]], dim=1)
        return self.head_sent(zf), self.head_reg(zf).squeeze(-1), self.head_emo(zf), zf, zv_all, w3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=40)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Running on {device}', flush=True)

    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    rob_sids = list(rob['sample_id'])
    rob_idx = {s: i for i, s in enumerate(rob_sids)}

    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    light = load_npz_dir(os.path.join(EXP, 'features_v2_light'), ['audio'])
    micro = load_npz_dir(os.path.join(EXP, 'features_micro_fer'),
                         ['fer_clean', 'fer_s1', 'fer_s3', 'fer_dark', 'fer_upper_micro', 'upper_motion'])

    orient_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv')
    orient = {r['sample_id']: r for r in csv.DictReader(open(orient_path, encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(deep) & set(w2v) & set(light) & set(micro))
    ridx = np.array([rob_idx[s] for s in sids])
    ys = rob['sent_bin'][ridx].astype(np.int64)
    yreg = rob['sent_reg'][ridx].astype(np.float32)
    yemo = rob['emo7'][ridx].astype(np.int64)
    splits = rob['split'][ridx]
    ds_arr = rob['source_dataset'][ridx]

    tr = splits == 'train'
    va = splits == 'validation'
    te = splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    print(f'Aligned sentiment clips: {len(sids)} | train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}', flush=True)

    # Strictly train-only scaling & PCA
    T_raw = np.concatenate([
        rob['roberta_emb'][ridx],
        rob['roberta_logits'][ridx],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1)
    T = fit_split(T_raw, tr, pca_dim=192)

    A_raw = np.concatenate([
        np.stack([w2v[s]['audio_w2v'] for s in sids]),
        np.stack([light[s]['audio'] for s in sids]),
    ], axis=1)
    A = fit_split(A_raw, tr, pca_dim=128)

    # Full-face FER-ViT: fit scaler/PCA on CLEAN train only, apply identically to S1/S3/dark
    clean_f = np.nan_to_num(np.stack([micro[s]['fer_clean'] for s in sids]), nan=0.0)
    f_sc = StandardScaler().fit(clean_f[tr])
    f_pca = PCA(n_components=128, random_state=42).fit(f_sc.transform(clean_f[tr]))
    V = {}
    for v, k in (('clean', 'fer_clean'), ('s1', 'fer_s1'), ('s3', 'fer_s3'), ('dark', 'fer_dark')):
        raw = np.nan_to_num(np.stack([micro[s][k] for s in sids]), nan=0.0)
        V[v] = f_pca.transform(f_sc.transform(raw)).astype(np.float32)

    U = fit_split(np.stack([micro[s]['fer_upper_micro'] for s in sids]), tr, pca_dim=128)
    MOT = fit_split(np.stack([micro[s]['upper_motion'] for s in sids]), tr, pca_dim=48)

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
    ] for s in sids], np.float32), tr)

    # Move full tensors to GPU (small: ~30 MB total!)
    T_g = torch.from_numpy(T).to(device)
    A_g = torch.from_numpy(A).to(device)
    V_g = {v: torch.from_numpy(V[v]).to(device) for v in VIEWS}
    U_g = torch.from_numpy(U).to(device)
    MOT_g = torch.from_numpy(MOT).to(device)
    M_g = torch.from_numpy(M).to(device)
    ys_g = torch.from_numpy(ys).to(device)
    yreg_g = torch.from_numpy(np.nan_to_num(yreg, nan=0.0)).to(device)
    has_reg_g = torch.from_numpy((~np.isnan(yreg)).astype(np.float32)).to(device)
    yemo_g = torch.from_numpy(yemo).to(device)

    cnt_s = np.bincount(ys[tr], minlength=2).astype(np.float32)
    ce_sent = nn.CrossEntropyLoss(weight=torch.tensor(cnt_s.sum() / (2.0 * np.maximum(cnt_s, 1.0)), device=device))
    cnt_e = np.bincount(yemo[tr], minlength=7).astype(np.float32)
    w_e = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); w_e = w_e / w_e.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(w_e, dtype=torch.float32, device=device))

    @torch.no_grad()
    def eval_mode(model, idx_np, drop_text=False, drop_audio=False, text_drop_frac=0.0, zero_upper=False):
        model.eval()
        idx_t = torch.from_numpy(idx_np).to(device)
        t_in = T_g[idx_t].clone()
        a_in = A_g[idx_t].clone()
        u_in = torch.zeros_like(U_g[idx_t]) if zero_upper else U_g[idx_t]
        mot_in = torch.zeros_like(MOT_g[idx_t]) if zero_upper else MOT_g[idx_t]
        m_in = M_g[idx_t]
        if drop_text:
            t_in.zero_()
        elif text_drop_frac > 0:
            rng = np.random.RandomState(123)
            mask = torch.from_numpy(rng.rand(len(idx_np)) < text_drop_frac).to(device)
            t_in[mask] = 0.0
        if drop_audio:
            a_in.zero_()

        res = {}
        y_true = ys[idx_np]
        for v in VIEWS:
            logits, _, _, _, _, w = model(t_in, a_in, V_g[v][idx_t], u_in, mot_in, m_in)
            pred = logits.argmax(1).cpu().numpy()
            res[v] = dict(
                acc2=float(accuracy_score(y_true, pred)),
                uar=float(balanced_accuracy_score(y_true, pred)),
                wf1=float(f1_score(y_true, pred, average='weighted', zero_division=0)),
                gate_t=float(w[:, 0].mean().item()),
                gate_a=float(w[:, 1].mean().item()),
                gate_v=float(w[:, 2].mean().item()),
            )
        return res

    def build_model(method):
        if method in ('M5_xmodal_transformer', 'M6_multitask_xmodal', 'M6_no_upper_micro'):
            return CrossModalMicroTransformer(T.shape[1], A.shape[1], 128, 128, 48, M.shape[1]).to(device)
        return GatedFusionNet(T.shape[1], A.shape[1], 128, 128, 48, M.shape[1]).to(device)

    def train_one(method, seed, teacher=None):
        torch.manual_seed(seed)
        np.random.seed(seed)
        rng = np.random.RandomState(seed)
        model = build_model(method)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=2e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        zero_upper = (method == 'M6_no_upper_micro')
        use_moddrop = method in ('M3_gated_moddrop', 'M4_clean_teacher_kd', 'M5_xmodal_transformer', 'M6_multitask_xmodal', 'M6_no_upper_micro')
        use_kd = method in ('M4_clean_teacher_kd', 'M5_xmodal_transformer', 'M6_multitask_xmodal', 'M6_no_upper_micro') and teacher is not None
        use_mt = method in ('M6_multitask_xmodal', 'M6_no_upper_micro')
        mask_views = ['s1', 's3', 'dark']

        best_val, best_state = -1.0, None
        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                g = torch.from_numpy(tr_idx[perm[i:i + 256]]).to(device)
                tb = T_g[g]
                ab = A_g[g]
                vc = V_g['clean'][g]
                ub = torch.zeros_like(U_g[g]) if zero_upper else U_g[g]
                motb = torch.zeros_like(MOT_g[g]) if zero_upper else MOT_g[g]
                mb = M_g[g]
                yb = ys_g[g]

                if method == 'M1_clean_only':
                    lc, _, _, _, _, _ = model(tb, ab, vc, ub, motb, mb)
                    loss = ce_sent(lc, yb)
                else:
                    mv = mask_views[rng.randint(0, len(mask_views))]
                    vm = V_g[mv][g]
                    tb_in, ab_in = tb, ab
                    if use_moddrop:
                        td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                        ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                        tb_in = tb * td
                        ab_in = ab * ad

                    lc, rc, ec, zfc, zvc, _ = model(tb_in, ab_in, vc, ub, motb, mb)
                    lm, rm, em, zfm, zvm, _ = model(tb_in, ab_in, vm, ub, motb, mb)

                    loss = 0.5 * (ce_sent(lc, yb) + ce_sent(lm, yb))
                    # Paired clean/masked consistency on fused + visual embeddings
                    loss = loss + 0.4 * (1.0 - F.cosine_similarity(zfm, zfc.detach()).mean())
                    loss = loss + 0.2 * (1.0 - F.cosine_similarity(zvm, zvc.detach()).mean())

                    if use_kd:
                        with torch.no_grad():
                            tl, _, _, tzf, tzv, _ = teacher(tb, ab, vc, U_g[g], MOT_g[g], mb)
                            tp = F.softmax(tl / 2.0, dim=1)
                        kd_log = F.kl_div(F.log_softmax(lm / 2.0, dim=1), tp, reduction='batchmean') * 4.0
                        kd_feat = 1.0 - F.cosine_similarity(zfm, tzf.detach()).mean()
                        loss = loss + 0.25 * kd_log + 0.2 * kd_feat

                    if use_mt:
                        # Continuous intensity regression on MOSEI + 7-class emotion aux
                        hr = has_reg_g[g]
                        if hr.sum() > 0:
                            reg_l = (F.smooth_l1_loss(rc, yreg_g[g], reduction='none') * hr).sum() / hr.sum()
                            reg_m = (F.smooth_l1_loss(rm, yreg_g[g], reduction='none') * hr).sum() / hr.sum()
                            loss = loss + 0.15 * 0.5 * (reg_l + reg_m)
                        loss = loss + 0.20 * 0.5 * (ce_emo(ec, yemo_g[g]) + ce_emo(em, yemo_g[g]))

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            # Select on validation average of full_AVT clean+s1 UAR and AV_no_text s1 UAR
            v_avt = eval_mode(model, va_idx, zero_upper=zero_upper)
            if use_moddrop:
                v_av = eval_mode(model, va_idx, drop_text=True, zero_upper=zero_upper)
                score = 0.75 * 0.5 * (v_avt['clean']['uar'] + v_avt['s1']['uar']) + 0.25 * v_av['s1']['uar']
            else:
                score = 0.5 * (v_avt['clean']['uar'] + v_avt['s1']['uar'])
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    methods = [
        'M1_clean_only',
        'M2_mask_aug_cons',
        'M3_gated_moddrop',
        'M4_clean_teacher_kd',
        'M5_xmodal_transformer',
        'M6_multitask_xmodal',
        'M6_no_upper_micro',
    ]
    stress_tests = [
        ('full_AVT', dict(drop_text=False, drop_audio=False, text_drop_frac=0.0)),
        ('asr_50pct_text_drop', dict(drop_text=False, drop_audio=False, text_drop_frac=0.5)),
        ('AV_no_text', dict(drop_text=True, drop_audio=False, text_drop_frac=0.0)),
        ('V_only_face', dict(drop_text=True, drop_audio=True, text_drop_frac=0.0)),
    ]

    all_res = {m: {st: [] for st, _ in stress_tests} for m in methods}
    per_ds_best = {}

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        teacher = train_one('M1_clean_only', seed)
        for m in methods:
            model = teacher if m == 'M1_clean_only' else train_one(m, seed, teacher=teacher)
            zu = (m == 'M6_no_upper_micro')
            for st_name, kw in stress_tests:
                all_res[m][st_name].append(eval_mode(model, te_idx, zero_upper=zu, **kw))
            if seed == args.seeds[0] and m in ('M5_xmodal_transformer', 'M6_multitask_xmodal'):
                per_ds_best[m] = {}
                for ds in sorted(set(ds_arr[te_idx])):
                    sub = te_idx[ds_arr[te_idx] == ds]
                    per_ds_best[m][ds] = eval_mode(model, sub, zero_upper=zu)

    agg = {}
    for m in methods:
        agg[m] = {}
        for st_name, _ in stress_tests:
            agg[m][st_name] = {}
            for v in VIEWS:
                agg[m][st_name][v] = {
                    k: float(np.mean([r[v][k] for r in all_res[m][st_name]]))
                    for k in ('acc2', 'uar', 'wf1', 'gate_t', 'gate_a', 'gate_v')
                }

    out_json = os.path.join(RES, 'sent_methods_gpu.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
                       seeds=args.seeds, elapsed_sec=round(time.time() - t0, 1),
                       agg=agg, per_dataset_seed0=per_ds_best), f, indent=2)

    lines = [
        '# Masked-Face Sentiment: 6-Method GPU Benchmark + Visible Upper-Face Micro-Expressions',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean over 3 seeds ({args.seeds}).',
        'Features: RoBERTa-sentiment + MiniLM text | GPU wav2vec2 + mel audio | FER-ViT (clean/S1/S3/dark) | Visible Upper-Face Micro-Expressions (FER-ViT velocity/peak + 4-ROI upper-face optical flow & landmark velocity).',
        'Strict train-only StandardScaler & PCA fitting.',
        '',
    ]
    for st_name, _ in stress_tests:
        lines.append(f'## Evaluation: `{st_name}`')
        lines.append('| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---|')
        for m in methods:
            a = agg[m][st_name]
            gap = a['clean']['acc2'] - a['s1']['acc2']
            lines.append(
                f"| {m} | {a['clean']['acc2']:.4f} | {a['s1']['acc2']:.4f} | {a['s3']['acc2']:.4f} | "
                f"{a['dark']['acc2']:.4f} | {gap:+.4f} | "
                f"{a['clean']['uar']:.4f} / {a['s1']['uar']:.4f} / {a['s3']['uar']:.4f} | "
                f"{a['clean']['gate_t']:.2f} / {a['clean']['gate_a']:.2f} / {a['clean']['gate_v']:.2f} |"
            )
        lines.append('')

    out_md = os.path.join(RES, 'sent_methods_gpu.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
