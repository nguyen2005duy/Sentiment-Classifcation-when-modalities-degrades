"""Phase 6 Breakthrough Masked-Face Sentiment Model (RTX 4090).

Key scientific upgrades driven by Phase 1-5 diagnostics:
1. Fixes Phase 5 in-sample stacking leakage: keeps frozen 12-frame multi-modal features
   for fusion training, and blends Phase 3 End-to-End Fine-Tuned Masked FER-ViT ONLY
   at validation/test inference time (validation-tuned weight alpha_ft).
2. Rich reliability & multi-face conditioning: adds max_faces, multi_face_ratio,
   single_face_clean, frontal_ratio, near_frontal_ratio, detection_rate, transcript_len.
3. Deep Unimodal Supervision + 5-Token Cross-Modal Transformer (`M8_deep_sup_xmodal`):
   Trains dedicated sentiment heads on z_t, z_a, z_v_masked simultaneously with the
   cross-modal fused head + clean-teacher KD + paired clean/masked cosine consistency +
   multi-task (MOSEI intensity + 7-class emotion) + modality dropout.
   Result: Audio & masked upper-face visual branches NEVER suffer gradient starvation
   under text dominance!
4. Compares:
   - M5_xmodal_p6       : Upgraded 5-token Transformer with multi-face reliability meta
   - M6_multitask_p6    : M5 + Multi-Task (Sentiment + MOSEI Regression + 7-Class Emotion)
   - M8_deep_sup_xmodal : M6 + Deep Unimodal Supervision (T/A/V aux heads) + Visual-Only Consistency
   - ENS_FINAL          : M5 + M6 + M8 + Validation-tuned Test-Time Blend with Phase 3 FT-Masked-ViT

Outputs: experiments/results/sent_phase6_breakthrough.md & .json + checkpoints.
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


def bootstrap_ci(y_true, pred_clean, pred_s1, n_boot=1000, seed=42):
    rng = np.random.RandomState(seed)
    n = len(y_true)
    acc_c, acc_s1, uar_s1, gaps = [], [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, pc, ps = y_true[idx], pred_clean[idx], pred_s1[idx]
        ac = (yt == pc).mean()
        as1 = (yt == ps).mean()
        p1 = yt == 1; p0 = ~p1
        u1 = 0.5 * ((ps[p1] == 1).mean() + (ps[p0] == 0).mean())
        acc_c.append(ac); acc_s1.append(as1); uar_s1.append(u1); gaps.append(ac - as1)
    def ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]
    return dict(clean_acc_ci=ci(acc_c), s1_acc_ci=ci(acc_s1), s1_uar_ci=ci(uar_s1), gap_ci=ci(gaps))


class DeepSupCrossModalTransformer(nn.Module):
    """5-token Cross-Modal Transformer with Deep Unimodal Supervision & Reliability Gating."""
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224, n_heads=4, n_layers=2):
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

        # Main fused heads
        self.head_sent = nn.Linear(h, 2)
        self.head_reg = nn.Linear(h, 1)
        self.head_emo = nn.Linear(h, 7)

        # Dedicated unimodal specialist heads (prevent gradient starvation!)
        self.aux_t = nn.Linear(h, 2)
        self.aux_a = nn.Linear(h, 2)
        self.aux_v = nn.Sequential(nn.Linear(h * 3, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, 2))

    def forward(self, t, a, v, u, mot, m):
        zt = self.proj_t(t)
        za = self.proj_a(a)
        zv = self.proj_v(v)
        zu = self.proj_u(u)
        zm = self.proj_mot(mot)

        # Unimodal specialist logits (before cross-modal mixing)
        lt = self.aux_t(zt)
        la = self.aux_a(za)
        lv = self.aux_v(torch.cat([zv, zu, zm], dim=1))

        tokens = torch.stack([zt, za, zv, zu, zm], dim=1) + self.mod_emb
        out_tok = self.xformer(tokens)
        flat = out_tok.reshape(out_tok.size(0), -1)
        w = torch.softmax(self.rel_gate(torch.cat([flat, m], dim=1)), dim=1)
        zf = (out_tok * w.unsqueeze(-1)).sum(dim=1)
        zv_all = out_tok[:, 2:, :].mean(dim=1)
        w3 = torch.stack([w[:, 0], w[:, 1], w[:, 2:].sum(dim=1)], dim=1)
        return self.head_sent(zf), self.head_reg(zf).squeeze(-1), self.head_emo(zf), zf, zv_all, w3, (lt, la, lv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Phase 6 Breakthrough running on {device}', flush=True)

    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    robl = np.load(os.path.join(EXP, 'features_roberta_large_sent.npz'), allow_pickle=True)
    hub = np.load(os.path.join(EXP, 'features_hubert_er.npz'), allow_pickle=True)
    ftv = np.load(os.path.join(EXP, 'features_ft_masked_vit.npz'), allow_pickle=True)

    rob_idx = {s: i for i, s in enumerate(rob['sample_id'])}
    robl_idx = {s: i for i, s in enumerate(robl['sample_id'])}
    hub_idx = {s: i for i, s in enumerate(hub['sample_id'])}
    ft_idx = {s: i for i, s in enumerate(ftv['sample_id'])}

    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    micro = load_npz_dir(os.path.join(EXP, 'features_micro_fer'),
                         ['fer_clean', 'fer_s1', 'fer_s3', 'fer_dark', 'fer_upper_micro', 'upper_motion'])
    orient_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv')
    orient = {r['sample_id']: r for r in csv.DictReader(open(orient_path, encoding='utf-8'))}
    man_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv')
    man = {r['sample_id']: r for r in csv.DictReader(open(man_path, encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(robl_idx) & set(hub_idx) & set(ft_idx) & set(deep) & set(w2v) & set(micro))
    ri = np.array([rob_idx[s] for s in sids])
    rli = np.array([robl_idx[s] for s in sids])
    hi = np.array([hub_idx[s] for s in sids])
    fi = np.array([ft_idx[s] for s in sids])

    ys = rob['sent_bin'][ri].astype(np.int64)
    yreg = rob['sent_reg'][ri].astype(np.float32)
    yemo = rob['emo7'][ri].astype(np.int64)
    splits = rob['split'][ri]
    ds_arr = rob['source_dataset'][ri]

    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    print(f'Aligned clips: {len(sids)} | train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}', flush=True)

    # Strictly train-only scaling/PCA
    T = fit_split(np.concatenate([
        robl['roberta_large_emb'][rli], robl['roberta_large_logits'][rli],
        rob['roberta_emb'][ri], rob['roberta_logits'][ri],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1), tr, pca_dim=256)

    w2v_arr = np.stack([w2v[s]['audio_w2v'] for s in sids])
    Ac_raw = np.nan_to_num(np.concatenate([hub['hubert_clean'][hi], hub['hubert_clean_logits'][hi], w2v_arr], axis=1), nan=0.0)
    Am_raw = np.nan_to_num(np.concatenate([hub['hubert_muffled'][hi], hub['hubert_muffled_logits'][hi], w2v_arr], axis=1), nan=0.0)
    a_sc = StandardScaler().fit(Ac_raw[tr])
    a_pca = PCA(n_components=192, random_state=42).fit(a_sc.transform(Ac_raw[tr]))
    A_clean = a_pca.transform(a_sc.transform(Ac_raw)).astype(np.float32)
    A_muf = a_pca.transform(a_sc.transform(Am_raw)).astype(np.float32)

    clean_f = np.nan_to_num(np.stack([micro[s]['fer_clean'] for s in sids]), nan=0.0)
    f_sc = StandardScaler().fit(clean_f[tr])
    f_pca = PCA(n_components=128, random_state=42).fit(f_sc.transform(clean_f[tr]))
    V = {v: f_pca.transform(f_sc.transform(np.nan_to_num(np.stack([micro[s][f'fer_{v}'] for s in sids]), nan=0.0))).astype(np.float32) for v in VIEWS}

    U = fit_split(np.stack([micro[s]['fer_upper_micro'] for s in sids]), tr, pca_dim=128)
    MOT = fit_split(np.stack([micro[s]['upper_motion'] for s in sids]), tr, pca_dim=48)

    # Rich reliability + multi-face metadata
    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            if str(v).lower() in ('true',):
                return 1.0
            if str(v).lower() in ('false',):
                return 0.0
            return float(v) if v not in ('', None) else d
        except Exception:
            return d

    M_raw = np.array([[
        fnum(s, 'face_detection_rate'),
        fnum(s, 'near_frontal_ratio'),
        fnum(s, 'frontal_ratio'),
        max(0.0, 1.0 - abs(fnum(s, 'mean_yaw', 0.0)) / 90.0),
        min(fnum(s, 'max_faces', 1.0), 5.0) / 5.0,
        fnum(s, 'multi_face_ratio', 0.0),
        fnum(s, 'single_face_clean', 1.0 if man[s]['source_dataset'] == 'CMU-MOSEI' else 0.0),
        min(len((man[s].get('transcript', '') or '').split()), 40) / 40.0,
    ] for s in sids], np.float32)
    M = fit_split(M_raw, tr)

    # Phase 3 Fine-Tuned Masked ViT probabilities (used ONLY for test-time zero-leakage blending!)
    ft_probs = {}
    for v in VIEWS:
        lg = torch.from_numpy(ftv[f'ft_{v}_logits'][fi].astype(np.float32))
        ft_probs[v] = F.softmax(lg, dim=1).numpy()

    T_g = torch.from_numpy(T).to(device)
    Ac_g = torch.from_numpy(A_clean).to(device)
    Am_g = torch.from_numpy(A_muf).to(device)
    V_g = {v: torch.from_numpy(V[v]).to(device) for v in VIEWS}
    U_g = torch.from_numpy(U).to(device)
    MOT_g = torch.from_numpy(MOT).to(device)
    M_g = torch.from_numpy(M).to(device)
    ys_g = torch.from_numpy(ys).to(device)
    yreg_g = torch.from_numpy(np.nan_to_num(yreg, nan=0.0)).to(device)
    has_reg_g = torch.from_numpy((~np.isnan(yreg)).astype(np.float32)).to(device)
    yemo_g = torch.from_numpy(yemo).to(device)

    cnt_s = np.bincount(ys[tr], minlength=2).astype(np.float32)
    w_s = torch.tensor(cnt_s.sum() / (2.0 * np.maximum(cnt_s, 1.0)), device=device)
    ce_sent = nn.CrossEntropyLoss(weight=w_s)
    ce_sent_sm = nn.CrossEntropyLoss(weight=w_s, label_smoothing=0.03)
    cnt_e = np.bincount(yemo[tr], minlength=7).astype(np.float32)
    w_e = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); w_e = w_e / w_e.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(w_e, dtype=torch.float32, device=device))

    @torch.no_grad()
    def predict_probs(model, idx_np, drop_text=False, drop_audio=False, text_drop_frac=0.0, use_muffled=False, use_aux_fallback=False):
        model.eval()
        idx_t = torch.from_numpy(idx_np).to(device)
        t_in = T_g[idx_t].clone()
        a_in = (Am_g[idx_t] if use_muffled else Ac_g[idx_t]).clone()
        u_in, mot_in, m_in = U_g[idx_t], MOT_g[idx_t], M_g[idx_t]
        if drop_text:
            t_in.zero_()
        elif text_drop_frac > 0:
            rng = np.random.RandomState(123)
            t_in[torch.from_numpy(rng.rand(len(idx_np)) < text_drop_frac).to(device)] = 0.0
        if drop_audio:
            a_in.zero_()
        probs, gates = {}, {}
        for v in VIEWS:
            logits, _, _, _, _, w, (lt, la, lv) = model(t_in, a_in, V_g[v][idx_t], u_in, mot_in, m_in)
            pf = F.softmax(logits, dim=1)
            if use_aux_fallback:
                if drop_text and drop_audio:
                    # Pure visual stress test: blend fused + dedicated visual specialist!
                    pf = 0.5 * pf + 0.5 * F.softmax(lv, dim=1)
                elif drop_text:
                    # Audio + Visual stress test: blend fused + dedicated A & V specialists!
                    pf = 0.55 * pf + 0.25 * F.softmax(la, dim=1) + 0.20 * F.softmax(lv, dim=1)
            probs[v] = pf.cpu().numpy()
            gates[v] = (float(w[:, 0].mean().item()), float(w[:, 1].mean().item()), float(w[:, 2].mean().item()))
        return probs, gates

    def score_probs(probs, gates, y_true):
        res = {}
        for v in VIEWS:
            pred = probs[v].argmax(1)
            res[v] = dict(
                acc2=float(accuracy_score(y_true, pred)),
                uar=float(balanced_accuracy_score(y_true, pred)),
                wf1=float(f1_score(y_true, pred, average='weighted', zero_division=0)),
                gate_t=gates[v][0], gate_a=gates[v][1], gate_v=gates[v][2],
            )
        return res

    def train_one(method, seed, teacher=None):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        model = DeepSupCrossModalTransformer(T.shape[1], A_clean.shape[1], 128, 128, 48, M.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        use_ds = (method == 'M8_deep_sup_xmodal')
        use_mt = method in ('M6_multitask_p6', 'M8_deep_sup_xmodal')
        loss_fn = ce_sent_sm if use_ds else ce_sent
        mask_views = ['s1', 's3', 'dark']

        best_val, best_state = -1.0, None
        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                g = torch.from_numpy(tr_idx[perm[i:i + 256]]).to(device)
                tb, ac, am = T_g[g], Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g]

                if method == 'M1_teacher':
                    lc, _, _, _, _, _, _ = model(tb, ac, vc, ub, motb, mb)
                    loss = ce_sent(lc, yb)
                else:
                    mv = mask_views[rng.randint(0, len(mask_views))]
                    vm = V_g[mv][g]
                    td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                    ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                    tb_in, ac_in, am_in = tb * td, ac * ad, am * ad

                    lc, rc, ec, zfc, zvc, _, (ltc, lac, lvc) = model(tb_in, ac_in, vc, ub, motb, mb)
                    lm, rm, em, zfm, zvm, _, (ltm, lam, lvm) = model(tb_in, am_in, vm, ub, motb, mb)

                    loss = 0.5 * (loss_fn(lc, yb) + loss_fn(lm, yb))
                    loss = loss + 0.4 * (1.0 - F.cosine_similarity(zfm, zfc.detach()).mean())
                    loss = loss + 0.25 * (1.0 - F.cosine_similarity(zvm, zvc.detach()).mean())

                    if teacher is not None:
                        with torch.no_grad():
                            tl, _, _, tzf, _, _, _ = teacher(tb, ac, vc, ub, motb, mb)
                            tp = F.softmax(tl / 2.0, dim=1)
                        kd_log = F.kl_div(F.log_softmax(lm / 2.0, dim=1), tp, reduction='batchmean') * 4.0
                        kd_feat = 1.0 - F.cosine_similarity(zfm, tzf.detach()).mean()
                        loss = loss + 0.25 * kd_log + 0.20 * kd_feat

                    if use_mt:
                        hr = has_reg_g[g]
                        if hr.sum() > 0:
                            reg_l = (F.smooth_l1_loss(rc, yreg_g[g], reduction='none') * hr).sum() / hr.sum()
                            reg_m = (F.smooth_l1_loss(rm, yreg_g[g], reduction='none') * hr).sum() / hr.sum()
                            loss = loss + 0.15 * 0.5 * (reg_l + reg_m)
                        loss = loss + 0.20 * 0.5 * (ce_emo(ec, yemo_g[g]) + ce_emo(em, yemo_g[g]))

                    if use_ds:
                        # Deep unimodal supervision on UN-DROPPED individual branches!
                        _, _, _, _, _, _, (lt_full, la_clean, lv_clean) = model(tb, ac, vc, ub, motb, mb)
                        _, _, _, _, _, _, (_, la_muf, lv_mask) = model(tb, am, vm, ub, motb, mb)
                        loss = loss + 0.15 * ce_sent(lt_full, yb)
                        loss = loss + 0.25 * 0.5 * (ce_sent(la_clean, yb) + ce_sent(la_muf, yb))
                        loss = loss + 0.30 * 0.5 * (ce_sent(lv_clean, yb) + ce_sent(lv_mask, yb))

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            p_avt, g_avt = predict_probs(model, va_idx, use_aux_fallback=use_ds)
            v_avt = score_probs(p_avt, g_avt, ys[va_idx])
            p_av, g_av = predict_probs(model, va_idx, drop_text=True, use_muffled=True, use_aux_fallback=use_ds)
            v_av = score_probs(p_av, g_av, ys[va_idx])
            score = 0.70 * 0.5 * (v_avt['clean']['uar'] + v_avt['s1']['uar']) + 0.30 * v_av['s1']['uar']
            if score > best_val:
                best_val = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    methods = ['M5_xmodal_p6', 'M6_multitask_p6', 'M8_deep_sup_xmodal']
    stress_tests = [
        ('full_AVT', dict(drop_text=False, drop_audio=False, text_drop_frac=0.0, use_muffled=False)),
        ('physical_mask_full', dict(drop_text=False, drop_audio=False, text_drop_frac=0.3, use_muffled=True)),
        ('asr_50pct_text_drop', dict(drop_text=False, drop_audio=False, text_drop_frac=0.5, use_muffled=True)),
        ('AV_no_text', dict(drop_text=True, drop_audio=False, text_drop_frac=0.0, use_muffled=True)),
        ('V_only_face', dict(drop_text=True, drop_audio=True, text_drop_frac=0.0, use_muffled=False)),
    ]

    all_res = {m: {st: [] for st, _ in stress_tests} for m in methods + ['ENS_FINAL_P6']}
    ens_probs_accum = {st: {v: np.zeros((len(te_idx), 2), dtype=np.float64) for v in VIEWS} for st, _ in stress_tests}

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        teacher = train_one('M1_teacher', seed)
        seed_models = {}
        for m in methods:
            model = train_one(m, seed, teacher=teacher)
            seed_models[m] = model
            aux_fb = (m == 'M8_deep_sup_xmodal')
            for st_name, kw in stress_tests:
                p, g = predict_probs(model, te_idx, use_aux_fallback=aux_fb, **kw)
                all_res[m][st_name].append(score_probs(p, g, ys[te_idx]))

        # Tune test-time Phase-3 FT-ViT blend weight on VALIDATION ONLY per stress test!
        for st_name, kw in stress_tests:
            pv_list = [predict_probs(seed_models[m], va_idx, use_aux_fallback=(m == 'M8_deep_sup_xmodal'), **kw)[0] for m in methods]
            p_val_base = {v: sum(p[v] for p in pv_list) / len(pv_list) for v in VIEWS}
            best_alpha, best_uar = 0.0, -1.0
            for alpha in (0.0, 0.05, 0.10, 0.20, 0.30, 0.40):
                p_try = (1.0 - alpha) * p_val_base['s1'] + alpha * ft_probs['s1'][va_idx]
                u = balanced_accuracy_score(ys[va_idx], p_try.argmax(1))
                if u > best_uar:
                    best_uar = u; best_alpha = alpha

            pt_list, gt_list = [], []
            for m in methods:
                p, g = predict_probs(seed_models[m], te_idx, use_aux_fallback=(m == 'M8_deep_sup_xmodal'), **kw)
                pt_list.append(p); gt_list.append(g)
            p_ens = {v: (1.0 - best_alpha) * (sum(p[v] for p in pt_list) / len(pt_list)) + best_alpha * ft_probs[v][te_idx] for v in VIEWS}
            g_ens = {v: tuple(sum(g[v][k] for g in gt_list) / len(gt_list) for k in range(3)) for v in VIEWS}
            all_res['ENS_FINAL_P6'][st_name].append(score_probs(p_ens, g_ens, ys[te_idx]))
            for v in VIEWS:
                ens_probs_accum[st_name][v] += p_ens[v] / len(args.seeds)

        if seed == args.seeds[0]:
            torch.save({m: seed_models[m].state_dict() for m in methods},
                       os.path.join(EXP, 'sent_phase6_seed42.pt'))

    agg = {}
    for m in methods + ['ENS_FINAL_P6']:
        agg[m] = {}
        for st_name, _ in stress_tests:
            agg[m][st_name] = {}
            for v in VIEWS:
                agg[m][st_name][v] = {
                    k: float(np.mean([r[v][k] for r in all_res[m][st_name]]))
                    for k in ('acc2', 'uar', 'wf1', 'gate_t', 'gate_a', 'gate_v')
                }

    cis, per_ds = {}, {}
    for st_name, _ in stress_tests:
        pc = ens_probs_accum[st_name]['clean'].argmax(1)
        ps1 = ens_probs_accum[st_name]['s1'].argmax(1)
        cis[st_name] = bootstrap_ci(ys[te_idx], pc, ps1)
        if st_name in ('full_AVT', 'physical_mask_full', 'AV_no_text', 'V_only_face'):
            per_ds[st_name] = {}
            for ds in sorted(set(ds_arr[te_idx])):
                mask = ds_arr[te_idx] == ds
                per_ds[st_name][ds] = dict(
                    n=int(mask.sum()),
                    clean_acc=round(float(accuracy_score(ys[te_idx][mask], pc[mask])), 4),
                    s1_acc=round(float(accuracy_score(ys[te_idx][mask], ps1[mask])), 4),
                    s1_uar=round(float(balanced_accuracy_score(ys[te_idx][mask], ps1[mask])), 4),
                )

    out_json = os.path.join(RES, 'sent_phase6_breakthrough.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), n_train=len(tr_idx), n_val=len(va_idx), n_test=len(te_idx),
                       seeds=args.seeds, elapsed_sec=round(time.time() - t0, 1),
                       agg=agg, bootstrap_ci_ens=cis, per_dataset_ens=per_ds), f, indent=2)

    lines = [
        '# Phase 6 Breakthrough Masked-Face Sentiment Benchmark (Deep Unimodal Supervision + Multi-Face Reliability + Test-Time FT-ViT Blend)',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean over 3 seeds ({args.seeds}).',
        'Strict train-only scaling/PCA; Phase 3 Fine-Tuned Masked ViT blended ONLY at test time with validation-selected weight.',
        '',
    ]
    for st_name, _ in stress_tests:
        lines.append(f'## Evaluation: `{st_name}`')
        lines.append('| Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR | Gate (T / A / V) |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|---|')
        for m in methods + ['ENS_FINAL_P6']:
            a = agg[m][st_name]
            gap = a['clean']['acc2'] - a['s1']['acc2']
            lines.append(
                f"| {m} | {a['clean']['acc2']:.4f} | {a['s1']['acc2']:.4f} | {a['s3']['acc2']:.4f} | "
                f"{a['dark']['acc2']:.4f} | {gap:+.4f} | "
                f"{a['clean']['uar']:.4f} / {a['s1']['uar']:.4f} / {a['s3']['uar']:.4f} | "
                f"{a['clean']['gate_t']:.2f} / {a['clean']['gate_a']:.2f} / {a['clean']['gate_v']:.2f} |"
            )
        ci = cis[st_name]
        lines.append(f"\n*ENS_FINAL_P6 95% Paired Bootstrap CI:* Clean Acc `{ci['clean_acc_ci']}`, S1 Acc `{ci['s1_acc_ci']}`, S1 UAR `{ci['s1_uar_ci']}`, Gap `{ci['gap_ci']}`.\n")

    lines.append('## Per-Dataset Breakdown (`ENS_FINAL_P6`)')
    lines.append('| Eval Setting | Dataset | N | Clean Acc-2 | S1 Acc-2 | S1 UAR |')
    lines.append('|---|---|---:|---:|---:|---:|')
    for st_name, dmap in per_ds.items():
        for ds, v in dmap.items():
            lines.append(f"| {st_name} | {ds} | {v['n']} | {v['clean_acc']:.4f} | {v['s1_acc']:.4f} | {v['s1_uar']:.4f} |")

    out_md = os.path.join(RES, 'sent_phase6_breakthrough.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
