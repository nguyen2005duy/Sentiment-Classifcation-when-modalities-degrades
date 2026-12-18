"""Scientific Research Study: Evidential Uncertainty-Modulated Multimodal Fusion (EF-TMC)
under Masked, Missing, and Unseen Out-of-Distribution (OOD) Noisy Conditions.

Tests 3 falsifiable hypotheses (12,063 clips, 3 seeds [42, 43, 44], strict train-only scaling):
  H1 (In-Distribution Masked & Physical-Mask Robustness):
     Compare 3 architectures under identical features & splits:
       - M6_Softmax_XModal : Standard Softmax Cross-Modal Transformer + KD + Modality Dropout
       - TMC_Evidential    : Trusted Multi-View Classification (Han et al., ICLR 2021 / TPAMI 2023)
                             Dirichlet evidence per modality fused via Dempster-Shafer rule
       - EF_TMC_Proposed   : Evidential Uncertainty-Modulated Cross-Modal Transformer
                             Uses per-modality Dirichlet epistemic uncertainty u_m to scale
                             cross-modal attention reliability (1 - u_m) BEFORE attention mixes
                             corrupted tokens, fused with Dempster-Shafer + Clean-Teacher KD!
  H2 (Unseen OOD Noise Generalization & Calibration):
     Inject UNSEEN test-time Gaussian corruption (sigma in {0.0, 1.0, 2.0, 3.0}) into Text,
     Audio, or Vision (never seen during training!) and measure Acc-2, UAR, and Expected
     Calibration Error (ECE).
  H3 (Epistemic Uncertainty Monotonicity):
     Verify whether learned Dirichlet uncertainty u_m of the corrupted modality rises
     monotonically with corruption severity sigma while clean modalities stay stable.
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
from sklearn.metrics import accuracy_score, balanced_accuracy_score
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


def compute_ece(probs, y_true, n_bins=10):
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(np.float64)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    for i in range(n_bins):
        m = (conf > bins[i]) & (conf <= bins[i + 1])
        if m.any():
            ece += (m.mean()) * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


# -----------------------------------------------------------------------------
# Subjective Logic / Dirichlet Evidential Math (Han et al., ICLR 2021 / TPAMI 2023)
# -----------------------------------------------------------------------------
def evidence_to_opinion(evidence, K=2):
    """Map non-negative evidence e -> Dirichlet alpha = e + 1, belief b, uncertainty u."""
    alpha = evidence + 1.0
    S = alpha.sum(dim=-1, keepdim=True)
    b = evidence / S
    u = float(K) / S
    return alpha, b, u


def ds_combine_two(b1, u1, b2, u2):
    """Dempster-Shafer combination rule for two subjective opinions (b1, u1) and (b2, u2)."""
    # Conflict C = sum_{i != j} b1_i * b2_j
    bb = torch.bmm(b1.unsqueeze(2), b2.unsqueeze(1))  # (B, K, K)
    diag = torch.diagonal(bb, dim1=1, dim2=2)          # (B, K)
    C = (bb.sum(dim=(1, 2)) - diag.sum(dim=1)).unsqueeze(1)
    denom = (1.0 - C).clamp(min=1e-5)
    b_comb = (b1 * b2 + b1 * u2 + b2 * u1) / denom
    u_comb = (u1 * u2) / denom
    return b_comb, u_comb


def ds_combine_list(opinions):
    b, u = opinions[0]
    for b_next, u_next in opinions[1:]:
        b, u = ds_combine_two(b, u, b_next, u_next)
    return b, u


def edl_loss(alpha, y, epoch_frac, K=2, cls_weights=None):
    """Class-balanced Evidential Dirichlet Loss: expected log-likelihood + annealed KL."""
    y_oh = F.one_hot(y, num_classes=K).float()
    S = alpha.sum(dim=-1, keepdim=True)
    ce_risk = (y_oh * (torch.digamma(S) - torch.digamma(alpha))).sum(dim=-1)
    if cls_weights is not None:
        ce_risk = ce_risk * cls_weights[y]
    alpha_tilde = y_oh + (1.0 - y_oh) * alpha
    S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
    kl = (
        torch.lgamma(S_tilde.squeeze(-1))
        - torch.lgamma(torch.tensor(float(K), device=alpha.device))
        - torch.lgamma(alpha_tilde).sum(dim=-1)
        + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(dim=-1)
    )
    lam = min(1.0, epoch_frac) * 0.15
    return (ce_risk + lam * kl).mean()


# -----------------------------------------------------------------------------
# Architecture 1: M6_Softmax_XModal (Baseline Champion)
# -----------------------------------------------------------------------------
class SoftmaxXModalNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.pa = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pv = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pu = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pm = nn.Sequential(nn.Linear(d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.mod_emb = nn.Parameter(torch.randn(1, 5, h) * 0.02)
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Sequential(nn.Linear(h * 5 + d_m, h), nn.GELU(), nn.Linear(h, 5))
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        toks = torch.stack([self.pt(t), self.pa(a), self.pv(v), self.pu(u), self.pm(mot)], dim=1) + self.mod_emb
        out = self.xformer(toks)
        flat = out.reshape(out.size(0), -1)
        w = torch.softmax(self.gate(torch.cat([flat, m], dim=1)), dim=1)
        zf = (out * w.unsqueeze(-1)).sum(dim=1)
        logits = self.head(zf)
        probs = F.softmax(logits, dim=1)
        return dict(logits=logits, probs=probs, emo=self.head_emo(zf), zf=zf)


# -----------------------------------------------------------------------------
# Architecture 2: TMC_Evidential (Trusted Multi-View Classification, ICLR 2021/TPAMI)
# -----------------------------------------------------------------------------
class TMCEvidentialNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224):
        super().__init__()
        self.enc_t = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, h), nn.GELU())
        self.enc_a = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30), nn.Linear(h, h), nn.GELU())
        self.enc_v = nn.Sequential(nn.Linear(d_v + d_u + d_mot + d_m, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30), nn.Linear(h, h), nn.GELU())
        self.ev_t = nn.Linear(h, 2)
        self.ev_a = nn.Linear(h, 2)
        self.ev_v = nn.Linear(h, 2)

    def forward(self, t, a, v, u, mot, m):
        zt = self.enc_t(t)
        za = self.enc_a(a)
        zv = self.enc_v(torch.cat([v, u, mot, m], dim=1))
        # Clamp evidence to prevent numerical overflow under extreme OOD inputs
        et = F.softplus(self.ev_t(zt)).clamp(max=50.0)
        ea = F.softplus(self.ev_a(za)).clamp(max=50.0)
        ev = F.softplus(self.ev_v(zv)).clamp(max=50.0)
        at, bt, ut = evidence_to_opinion(et)
        aa, ba, ua = evidence_to_opinion(ea)
        av, bv, uv = evidence_to_opinion(ev)

        b_comb, u_comb = ds_combine_list([(bt, ut), (ba, ua), (bv, uv)])
        S_comb = 2.0 / u_comb.clamp(min=1e-4)
        e_comb = b_comb * S_comb
        alpha_comb = e_comb + 1.0
        probs = alpha_comb / alpha_comb.sum(dim=-1, keepdim=True)
        return dict(
            probs=probs, alpha_comb=alpha_comb,
            alphas=(at, aa, av),
            uncertainties=(ut.squeeze(-1), ua.squeeze(-1), uv.squeeze(-1)),
            zf=torch.cat([zt, za, zv], dim=1),
        )


# -----------------------------------------------------------------------------
# Architecture 3 (PROPOSED): EF-TMC (Evidential Uncertainty-Modulated Cross-Modal Transformer)
# -----------------------------------------------------------------------------
class EFTMCProposedNet(nn.Module):
    """Unifies Dirichlet Epistemic Uncertainty with Cross-Modal Attention:
    1. Each modality branch predicts a Dirichlet opinion (b_m, u_m) + norm-aware OOD detector.
    2. Before cross-modal attention, each token is reliability-modulated by (1 - u_m) so
       high-uncertainty / OOD-corrupted modalities cannot pollute clean tokens during self-attention!
    3. Final opinion combines the Cross-Modal Transformer opinion with the Dempster-Shafer
       unimodal consensus, giving BOTH cross-modal interaction AND calibrated OOD uncertainty!
    """
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, ref_norms, h=224):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.pa = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pv = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pu = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pm = nn.Sequential(nn.Linear(d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))

        # Per-modality evidential heads + empirical-percentile OOD energy scaling
        self.ev_t = nn.Linear(h, 2)
        self.ev_a = nn.Linear(h, 2)
        self.ev_v = nn.Linear(h * 3, 2)
        self.register_buffer('ref_norm_t', torch.tensor(float(ref_norms[0])))
        self.register_buffer('ref_norm_a', torch.tensor(float(ref_norms[1])))
        self.register_buffer('ref_norm_v', torch.tensor(float(ref_norms[2])))

        self.mod_emb = nn.Parameter(torch.randn(1, 5, h) * 0.02)
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Sequential(nn.Linear(h * 5 + d_m + 3, h), nn.GELU(), nn.Linear(h, 5))
        self.ev_fused = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def _ood_decay(self, raw_x, ref_norm):
        """Smooth Gaussian decay in (0, 1] ONLY when L2 norm exceeds empirical 95th-pct train norm
        (clean in-distribution inputs stay at 1.0; missing-zero -> 0.0; OOD noise -> decays smoothly)."""
        nrm = raw_x.norm(dim=1, keepdim=True)
        is_present = (nrm > 1e-3).float()
        excess = F.relu(nrm / ref_norm.clamp(min=1.0) - 1.15)
        decay = torch.exp(-1.5 * (excess ** 2))
        return is_present * decay

    def forward(self, t, a, v, u, mot, m):
        zt = self.pt(t)
        za = self.pa(a)
        zv = self.pv(v)
        zu = self.pu(u)
        zm = self.pm(mot)

        # Energy-aware Dirichlet evidence per modality
        dt = self._ood_decay(t, self.ref_norm_t)
        da = self._ood_decay(a, self.ref_norm_a)
        dv = self._ood_decay(v, self.ref_norm_v)

        et = F.softplus(self.ev_t(zt)).clamp(max=40.0) * dt
        ea = F.softplus(self.ev_a(za)).clamp(max=40.0) * da
        ev = F.softplus(self.ev_v(torch.cat([zv, zu, zm], dim=1))).clamp(max=40.0) * (0.5 * dv + 0.5)

        at, bt, ut = evidence_to_opinion(et)
        aa, ba, ua = evidence_to_opinion(ea)
        av, bv, uv = evidence_to_opinion(ev)

        # Uncertainty-modulated token scaling BEFORE cross-modal self-attention!
        rt = (1.0 - ut) * dt
        ra = (1.0 - ua) * da
        rv = (1.0 - uv) * dv
        ru = (1.0 - uv)  # Upper-face micro-expression tokens remain reliable under lower-face masks!

        toks = torch.stack([zt * rt, za * ra, zv * rv, zu * ru, zm * ru], dim=1) + self.mod_emb
        out = self.xformer(toks)
        flat = out.reshape(out.size(0), -1)
        u_vec = torch.cat([ut, ua, uv], dim=1)
        w = torch.softmax(self.gate(torch.cat([flat, m, u_vec], dim=1)), dim=1)
        zf = (out * w.unsqueeze(-1)).sum(dim=1)

        ef = F.softplus(self.ev_fused(zf)).clamp(max=40.0)
        af, bf, uf = evidence_to_opinion(ef)

        # Fuse Cross-Modal Transformer opinion with Dempster-Shafer unimodal consensus
        b_ds, u_ds = ds_combine_list([(bt, ut), (ba, ua), (bv, uv)])
        b_final, u_final = ds_combine_two(bf, uf, b_ds, u_ds)
        S_final = 2.0 / u_final.clamp(min=1e-4)
        alpha_final = b_final * S_final + 1.0
        probs = alpha_final / alpha_final.sum(dim=-1, keepdim=True)
        return dict(
            probs=probs, alpha_comb=alpha_final, alpha_fused=af,
            alphas=(at, aa, av),
            uncertainties=(ut.squeeze(-1), ua.squeeze(-1), uv.squeeze(-1)),
            emo=self.head_emo(zf), zf=zf,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=40)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Evidential Noisy-Multimodal Research Study on {device}', flush=True)

    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    robl = np.load(os.path.join(EXP, 'features_roberta_large_sent.npz'), allow_pickle=True)
    hub = np.load(os.path.join(EXP, 'features_hubert_er.npz'), allow_pickle=True)
    rob_idx = {s: i for i, s in enumerate(rob['sample_id'])}
    robl_idx = {s: i for i, s in enumerate(robl['sample_id'])}
    hub_idx = {s: i for i, s in enumerate(hub['sample_id'])}

    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    micro = load_npz_dir(os.path.join(EXP, 'features_micro_fer'),
                         ['fer_clean', 'fer_s1', 'fer_s3', 'fer_dark', 'fer_upper_micro', 'upper_motion'])
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(robl_idx) & set(hub_idx) & set(deep) & set(w2v) & set(micro))
    ri = np.array([rob_idx[s] for s in sids])
    rli = np.array([robl_idx[s] for s in sids])
    hi = np.array([hub_idx[s] for s in sids])
    ys = rob['sent_bin'][ri].astype(np.int64)
    yemo = rob['emo7'][ri].astype(np.int64)
    splits = rob['split'][ri]
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    print(f'Clips: {len(sids)} | train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}', flush=True)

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

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            if str(v).lower() == 'true': return 1.0
            if str(v).lower() == 'false': return 0.0
            return float(v) if v not in ('', None) else d
        except Exception:
            return d

    M = fit_split(np.array([[
        fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'), fnum(s, 'frontal_ratio'),
        max(0.0, 1.0 - abs(fnum(s, 'mean_yaw', 0.0)) / 90.0),
        min(fnum(s, 'max_faces', 1.0), 5.0) / 5.0, fnum(s, 'multi_face_ratio', 0.0),
        fnum(s, 'single_face_clean', 1.0 if man[s]['source_dataset'] == 'CMU-MOSEI' else 0.0),
        min(len((man[s].get('transcript', '') or '').split()), 40) / 40.0,
    ] for s in sids], np.float32), tr)

    T_g = torch.from_numpy(T).to(device)
    Ac_g = torch.from_numpy(A_clean).to(device)
    Am_g = torch.from_numpy(A_muf).to(device)
    V_g = {v: torch.from_numpy(V[v]).to(device) for v in VIEWS}
    U_g = torch.from_numpy(U).to(device)
    MOT_g = torch.from_numpy(MOT).to(device)
    M_g = torch.from_numpy(M).to(device)
    ys_g = torch.from_numpy(ys).to(device)
    yemo_g = torch.from_numpy(yemo).to(device)

    cnt_s = np.bincount(ys[tr], minlength=2).astype(np.float32)
    w_s_t = torch.tensor(cnt_s.sum() / (2.0 * np.maximum(cnt_s, 1.0)), device=device)
    ce_sent = nn.CrossEntropyLoss(weight=w_s_t)
    # Empirical 95th-percentile L2 norms on train split only (zero leakage!)
    ref_norms = (
        float(np.percentile(np.linalg.norm(T[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(A_clean[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(V['clean'][tr], axis=1), 95)),
    )
    print(f'Empirical train 95th-pct L2 norms (T/A/V): {ref_norms}', flush=True)
    cnt_e = np.bincount(yemo[tr], minlength=7).astype(np.float32)
    we = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); we = we / we.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(we, dtype=torch.float32, device=device))

    @torch.no_grad()
    def eval_condition(model, idx_np, view='s1', drop_text=False, drop_audio=False, text_drop_frac=0.0,
                       use_muffled=False, noise_mod=None, noise_sigma=0.0):
        model.eval()
        idx_t = torch.from_numpy(idx_np).to(device)
        ti = T_g[idx_t].clone()
        ai = (Am_g[idx_t] if use_muffled else Ac_g[idx_t]).clone()
        vi = V_g[view][idx_t].clone()
        ui, moti, mi = U_g[idx_t].clone(), MOT_g[idx_t].clone(), M_g[idx_t]
        rng = np.random.RandomState(123)
        if drop_text:
            ti.zero_()
        elif text_drop_frac > 0:
            ti[torch.from_numpy(rng.rand(len(idx_np)) < text_drop_frac).to(device)] = 0.0
        if drop_audio:
            ai.zero_()
        if noise_mod and noise_sigma > 0:
            g_rng = torch.Generator(device=device).manual_seed(999)
            if noise_mod == 'text':
                ti = ti + torch.randn(ti.shape, generator=g_rng, device=device) * noise_sigma
            elif noise_mod == 'audio':
                ai = ai + torch.randn(ai.shape, generator=g_rng, device=device) * noise_sigma
            elif noise_mod == 'vision':
                vi = vi + torch.randn(vi.shape, generator=g_rng, device=device) * noise_sigma
                ui = ui + torch.randn(ui.shape, generator=g_rng, device=device) * noise_sigma

        out = model(ti, ai, vi, ui, moti, mi)
        probs = out['probs'].cpu().numpy()
        pred = probs.argmax(1)
        y_true = ys[idx_np]
        res = dict(
            acc2=float(accuracy_score(y_true, pred)),
            uar=float(balanced_accuracy_score(y_true, pred)),
            ece=compute_ece(probs, y_true),
        )
        if 'uncertainties' in out:
            ut, ua, uv = out['uncertainties']
            res['u_t'] = float(ut.mean().item())
            res['u_a'] = float(ua.mean().item())
            res['u_v'] = float(uv.mean().item())
        return res

    def train_model(name, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        dims = (T.shape[1], A_clean.shape[1], 128, 128, 48, M.shape[1])
        if name == 'M6_Softmax_XModal':
            model = SoftmaxXModalNet(*dims).to(device)
        elif name == 'TMC_Evidential':
            model = TMCEvidentialNet(*dims).to(device)
        else:
            model = EFTMCProposedNet(*dims, ref_norms=ref_norms).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        mask_views = ['s1', 's3', 'dark']
        best_val, best_state = -1.0, None

        for ep in range(1, args.epochs + 1):
            model.train()
            ep_frac = ep / max(args.epochs * 0.5, 1.0)
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                g = torch.from_numpy(tr_idx[perm[i:i + 256]]).to(device)
                tb, ac, am = T_g[g], Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb, ye = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g], yemo_g[g]
                mv = mask_views[rng.randint(0, len(mask_views))]
                vm = V_g[mv][g]

                td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                tb_in, ac_in, am_in = tb * td, ac * ad, am * ad

                oc = model(tb_in, ac_in, vc, ub, motb, mb)
                om = model(tb_in, am_in, vm, ub, motb, mb)

                if name == 'M6_Softmax_XModal':
                    loss = 0.5 * (ce_sent(oc['logits'], yb) + ce_sent(om['logits'], yb))
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())
                elif name == 'TMC_Evidential':
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=w_s_t))
                    ofull = model(tb, ac, vc, ub, motb, mb)
                    omask = model(tb, am, vm, ub, motb, mb)
                    for a_m in ofull['alphas']:
                        loss = loss + 0.20 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                    for a_m in omask['alphas']:
                        loss = loss + 0.20 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                else:  # EF_TMC_Proposed
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=w_s_t))
                    loss = loss + 0.30 * 0.5 * (edl_loss(oc['alpha_fused'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_fused'], yb, ep_frac, cls_weights=w_s_t))
                    ofull = model(tb, ac, vc, ub, motb, mb)
                    omask = model(tb, am, vm, ub, motb, mb)
                    for a_m in ofull['alphas']:
                        loss = loss + 0.15 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                    for a_m in omask['alphas']:
                        loss = loss + 0.15 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            v1 = eval_condition(model, va_idx, view='clean')
            v2 = eval_condition(model, va_idx, view='s1')
            v3 = eval_condition(model, va_idx, view='s1', drop_text=True, use_muffled=True)
            sc = 0.70 * 0.5 * (v1['uar'] + v2['uar']) + 0.30 * v3['uar']
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    models_list = ['M6_Softmax_XModal', 'TMC_Evidential', 'EF_TMC_Proposed']
    # H1: In-distribution masked & physical-mask settings
    h1_settings = [
        ('full_AVT_clean', dict(view='clean')),
        ('full_AVT_S1', dict(view='s1')),
        ('full_AVT_S3', dict(view='s3')),
        ('full_AVT_dark', dict(view='dark')),
        ('physical_mask_S1', dict(view='s1', text_drop_frac=0.3, use_muffled=True)),
        ('asr_50pct_S1', dict(view='s1', text_drop_frac=0.5, use_muffled=True)),
        ('AV_no_text_S1', dict(view='s1', drop_text=True, use_muffled=True)),
        ('V_only_S1', dict(view='s1', drop_text=True, drop_audio=True)),
    ]
    # H2 & H3: UNSEEN OOD Gaussian noise stress tests (never seen during training!)
    ood_sigmas = [0.0, 1.0, 2.0, 3.0]
    ood_mods = ['text', 'audio', 'vision']

    h1_res = {m: {s: [] for s, _ in h1_settings} for m in models_list}
    h2_res = {m: {mod: {sig: [] for sig in ood_sigmas} for mod in ood_mods} for m in models_list}

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        for m in models_list:
            mod = train_model(m, seed)
            for sname, kw in h1_settings:
                h1_res[m][sname].append(eval_condition(mod, te_idx, **kw))
            for nmod in ood_mods:
                for sig in ood_sigmas:
                    h2_res[m][nmod][sig].append(eval_condition(mod, te_idx, view='s1', noise_mod=nmod, noise_sigma=sig))

    def mean_dict(lst):
        keys = lst[0].keys()
        return {k: float(np.mean([d[k] for d in lst])) for k in keys}

    h1_agg = {m: {s: mean_dict(h1_res[m][s]) for s, _ in h1_settings} for m in models_list}
    h2_agg = {m: {nmod: {str(sig): mean_dict(h2_res[m][nmod][sig]) for sig in ood_sigmas} for nmod in ood_mods} for m in models_list}

    with open(os.path.join(RES, 'evidential_noisy_study.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), seeds=args.seeds, elapsed_sec=round(time.time() - t0, 1),
                       h1=h1_agg, h2_ood=h2_agg), f, indent=2)

    lines = [
        '# Evidential Uncertainty-Modulated Multimodal Fusion (`EF-TMC`) under Noisy & Bad Conditions',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean over 3 seeds ({args.seeds}).',
        '',
        '## H1 — In-Distribution Masked, Physical-Mask & Missing-Modality Robustness',
        '| Setting | `M6_Softmax_XModal` Acc2 (UAR / ECE) | `TMC_Evidential` Acc2 (UAR / ECE) | **`EF_TMC_Proposed`** Acc2 (UAR / ECE) |',
        '|---|---:|---:|---:|',
    ]
    for sname, _ in h1_settings:
        row = [sname]
        for m in models_list:
            d = h1_agg[m][sname]
            row.append(f"{d['acc2']:.4f} ({d['uar']:.4f} / {d['ece']:.3f})")
        lines.append('| ' + ' | '.join(row) + ' |')

    lines += ['', '## H2 — UNSEEN Out-of-Distribution (OOD) Noise Stress Test (Masked `S1` + Unseen Gaussian Noise σ)']
    for nmod in ood_mods:
        lines.append(f'### Corrupted Modality: `{nmod}` (never seen in training)')
        lines.append('| Noise σ | `M6_Softmax_XModal` Acc2 (UAR / ECE) | `TMC_Evidential` Acc2 (UAR / ECE) | **`EF_TMC_Proposed`** Acc2 (UAR / ECE) | `EF_TMC` Epistemic Uncertainty (`u_T / u_A / u_V`) |')
        lines.append('|---:|---:|---:|---:|---|')
        for sig in ood_sigmas:
            s = str(sig)
            m6, tmc, ef = h2_agg['M6_Softmax_XModal'][nmod][s], h2_agg['TMC_Evidential'][nmod][s], h2_agg['EF_TMC_Proposed'][nmod][s]
            lines.append(
                f"| {sig:.1f} | {m6['acc2']:.4f} ({m6['uar']:.4f} / {m6['ece']:.3f}) | "
                f"{tmc['acc2']:.4f} ({tmc['uar']:.4f} / {tmc['ece']:.3f}) | "
                f"**{ef['acc2']:.4f}** ({ef['uar']:.4f} / {ef['ece']:.3f}) | "
                f"`{ef['u_t']:.3f} / {ef['u_a']:.3f} / {ef['u_v']:.3f}` |"
            )
        lines.append('')

    out_md = os.path.join(RES, 'evidential_noisy_study.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
