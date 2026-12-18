"""Benchmark of 5 Current Trending (2024-2026) Multimodal Methods for Masked-Face Sentiment
on RTX 4090 (12,063 clips, 3 seeds, strict train-only scaling/PCA).

Trending Methods Implemented & Compared Head-to-Head against M6_multitask_xmodal:
  1. T1_PromptMER (Missing/Occluded-Modality Prompt Learning, 2024-2025, cf. arXiv:2407.05374)
     - Learnable condition-specific soft prompts (clean/masked/text-missing/audio-missing)
       prepended to a shared Multimodal Transformer, adapting attention dynamically.
  2. T2_SparseMoE (Reliability-Routed Sparse Mixture-of-Experts Fusion, 2024-2026)
     - Top-2 Sparse MoE over 6 specialist feed-forward experts routed by modality states +
       face reliability metadata, with Switch-Transformer load-balancing auxiliary loss.
  3. T3_DQF_QFormer (Query-Based Adaptive Multimodal Fusion, cf. DQF WACV 2026 / Q-Former)
     - Learnable Sentiment Query tokens cross-attending to [T, A, FullFER, UpperMicro, Motion]
       so missing/occluded tokens are naturally bypassed without needing a teacher.
  4. T4_LatentFlowRecon (Conditional Flow-Matching / Latent Diffusion Reconstruction, 2025,
     cf. ADMC arXiv:2507.05624 / Rectified Flow)
     - Trains a conditional velocity network v_theta(x_t, t | T, A, V_mask, U_micro) via
       Rectified Flow Matching to transport masked visual latents -> clean unmasked latents
       in 4 Euler ODE steps at inference before classification.
  5. T5_InfoNCE_SupCon (CLIP-Style Cross-Modal InfoNCE + Supervised Contrastive Alignment)
     - Symmetric InfoNCE aligning (masked visual + upper micro) <-> (text + audio) + SupCon
       in a shared hyperspherical embedding space.
  6. T6_Hybrid_MoE_QFormer_Flow (Best-of-Trending Hybrid combining Q-Former queries +
     Sparse MoE + Latent Flow Reconstruction + Multi-Task Supervision).

Evaluated across all 5 stress-test tiers (full_AVT, physical_mask_full, asr_50pct_text_drop,
AV_no_text, V_only_face) and 4 visual conditions (clean, S1 surgical, S3 N95, Dark cloth).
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


class ModalityTokenizer(nn.Module):
    """Shared 5-token modality encoder: [T, A, FullFER, UpperMicroViT, UpperMotion]."""
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, h=224):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.pa = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pv = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pu = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pm = nn.Sequential(nn.Linear(d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.mod_emb = nn.Parameter(torch.randn(1, 5, h) * 0.02)

    def forward(self, t, a, v, u, mot):
        toks = torch.stack([self.pt(t), self.pa(a), self.pv(v), self.pu(u), self.pm(mot)], dim=1)
        return toks + self.mod_emb


# -----------------------------------------------------------------------------
# 1. T1: Missing/Occluded-Modality Prompt Learning (Prompt-MER, 2024-2025)
# -----------------------------------------------------------------------------
class PromptMERNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224, n_prompts=4):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        # Learnable prompt bank conditioned on modality presence + reliability metadata
        self.prompt_bank = nn.Parameter(torch.randn(4, n_prompts, h) * 0.02)
        self.prompt_router = nn.Sequential(nn.Linear(d_m + 2, 64), nn.GELU(), nn.Linear(64, 4))
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        toks = self.tok(t, a, v, u, mot)  # (B, 5, h)
        has_t = (t.abs().sum(dim=1, keepdim=True) > 1e-5).float()
        has_a = (a.abs().sum(dim=1, keepdim=True) > 1e-5).float()
        pw = torch.softmax(self.prompt_router(torch.cat([m, has_t, has_a], dim=1)), dim=1)  # (B, 4)
        prompts = torch.einsum('bk,kph->bph', pw, self.prompt_bank)  # (B, P, h)
        seq = torch.cat([prompts, toks], dim=1)
        out = self.xformer(seq)
        zf = out[:, :prompts.size(1), :].mean(dim=1)  # Pool adapted prompt tokens
        return self.head(zf), self.head_emo(zf), zf, torch.tensor(0.0, device=t.device)


# -----------------------------------------------------------------------------
# 2. T2: Reliability-Routed Sparse Mixture-of-Experts Fusion (Sparse MoE, 2024-2026)
# -----------------------------------------------------------------------------
class SparseMoEFusionNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224, n_experts=6, top_k=2):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=1)
        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Sequential(nn.Linear(h * 5 + d_m, h), nn.GELU(), nn.Linear(h, n_experts))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(h * 5, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, h))
            for _ in range(n_experts)
        ])
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        toks = self.xformer(self.tok(t, a, v, u, mot))
        flat = toks.reshape(toks.size(0), -1)  # (B, 5h)
        r_logits = self.router(torch.cat([flat, m], dim=1))
        r_probs = torch.softmax(r_logits, dim=1)
        top_vals, top_idx = torch.topk(r_probs, self.top_k, dim=1)
        top_vals = top_vals / top_vals.sum(dim=1, keepdim=True).clamp(min=1e-6)

        # Compute all experts and gather top-k (fast for 6 small experts on GPU)
        exp_outs = torch.stack([e(flat) for e in self.experts], dim=1)  # (B, E, h)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, exp_outs.size(-1))
        chosen = torch.gather(exp_outs, 1, gather_idx)  # (B, K, h)
        zf = (chosen * top_vals.unsqueeze(-1)).sum(dim=1)

        # Switch-Transformer load-balancing loss
        mask_top1 = F.one_hot(top_idx[:, 0], self.n_experts).float()
        f_i = mask_top1.mean(dim=0)
        p_i = r_probs.mean(dim=0)
        lb_loss = self.n_experts * (f_i * p_i).sum()
        return self.head(zf), self.head_emo(zf), zf, 0.05 * lb_loss


# -----------------------------------------------------------------------------
# 3. T3: Query-Based Adaptive Fusion (DQF WACV 2026 / Q-Former Style)
# -----------------------------------------------------------------------------
class DQFQFormerNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224, n_queries=4):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        self.meta_proj = nn.Sequential(nn.Linear(d_m, h), nn.LayerNorm(h), nn.GELU())
        self.queries = nn.Parameter(torch.randn(1, n_queries, h) * 0.02)
        dec = nn.TransformerDecoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.qformer = nn.TransformerDecoder(dec, num_layers=2)
        self.q_pool = nn.Linear(h, 1)
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m):
        mem = torch.cat([self.tok(t, a, v, u, mot), self.meta_proj(m).unsqueeze(1)], dim=1)  # (B, 6, h)
        q = self.queries.expand(t.size(0), -1, -1)
        q_out = self.qformer(tgt=q, memory=mem)  # (B, Q, h)
        qw = torch.softmax(self.q_pool(q_out), dim=1)
        zf = (q_out * qw).sum(dim=1)
        return self.head(zf), self.head_emo(zf), zf, torch.tensor(0.0, device=t.device)


# -----------------------------------------------------------------------------
# 4. T4: Conditional Flow-Matching Latent Reconstructor (Rectified Flow / ADMC 2025)
# -----------------------------------------------------------------------------
class LatentFlowReconNet(nn.Module):
    """Reconstructs clean full-face latent from [T, A, V_masked, U_micro, Motion] via
    Rectified Flow Matching (4-step Euler ODE integration at inference)."""
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        self.d_v = d_v
        # Conditional velocity network v_theta(x_t, time_s, cond) -> dx/ds in R^{d_v}
        self.cond_proj = nn.Sequential(nn.Linear(d_t + d_a + d_v + d_u + d_mot, h), nn.LayerNorm(h), nn.GELU())
        self.vel_net = nn.Sequential(
            nn.Linear(d_v + h + 1, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h, h), nn.LayerNorm(h), nn.GELU(),
            nn.Linear(h, d_v),
        )
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Sequential(nn.Linear(h * 5 + d_m, h), nn.GELU(), nn.Linear(h, 5))
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def flow_matching_loss(self, t, a, v_mask, v_clean, u, mot):
        cond = self.cond_proj(torch.cat([t, a, v_mask, u, mot], dim=1))
        s = torch.rand(v_mask.size(0), 1, device=v_mask.device)
        x_s = (1.0 - s) * v_mask + s * v_clean
        target_v = v_clean - v_mask
        pred_v = self.vel_net(torch.cat([x_s, cond, s], dim=1))
        return F.mse_loss(pred_v, target_v)

    def reconstruct(self, t, a, v_in, u, mot, steps=4):
        cond = self.cond_proj(torch.cat([t, a, v_in, u, mot], dim=1))
        x = v_in
        dt = 1.0 / steps
        for k in range(steps):
            s = torch.full((v_in.size(0), 1), k * dt, device=v_in.device)
            x = x + dt * self.vel_net(torch.cat([x, cond, s], dim=1))
        return x

    def forward(self, t, a, v, u, mot, m, v_clean_target=None):
        fm_loss = torch.tensor(0.0, device=t.device)
        if self.training and v_clean_target is not None:
            fm_loss = self.flow_matching_loss(t, a, v, v_clean_target, u, mot)
        v_rec = self.reconstruct(t, a, v, u, mot, steps=4)
        # Blend reconstructed clean latent with observed latent
        v_use = 0.5 * v + 0.5 * v_rec
        out_tok = self.xformer(self.tok(t, a, v_use, u, mot))
        flat = out_tok.reshape(out_tok.size(0), -1)
        w = torch.softmax(self.gate(torch.cat([flat, m], dim=1)), dim=1)
        zf = (out_tok * w.unsqueeze(-1)).sum(dim=1)
        return self.head(zf), self.head_emo(zf), zf, 0.30 * fm_loss


# -----------------------------------------------------------------------------
# 5. T5: CLIP-Style InfoNCE + Supervised Contrastive Alignment (2024-2026)
# -----------------------------------------------------------------------------
class ContrastiveAlignNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Sequential(nn.Linear(h * 5 + d_m, h), nn.GELU(), nn.Linear(h, 5))
        self.proj_ta = nn.Linear(h, 128)
        self.proj_vu = nn.Linear(h, 128)
        self.logit_scale = nn.Parameter(torch.tensor(np.log(1 / 0.07), dtype=torch.float32))
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m, y_for_supcon=None):
        raw_tok = self.tok(t, a, v, u, mot)
        out_tok = self.xformer(raw_tok)
        flat = out_tok.reshape(out_tok.size(0), -1)
        w = torch.softmax(self.gate(torch.cat([flat, m], dim=1)), dim=1)
        zf = (out_tok * w.unsqueeze(-1)).sum(dim=1)

        cl_loss = torch.tensor(0.0, device=t.device)
        if self.training and y_for_supcon is not None:
            # Symmetric InfoNCE between (Text+Audio) and (Masked Face + Upper Micro)
            z_ta = F.normalize(self.proj_ta(0.5 * (raw_tok[:, 0] + raw_tok[:, 1])), dim=1)
            z_vu = F.normalize(self.proj_vu(raw_tok[:, 2:].mean(dim=1)), dim=1)
            scale = self.logit_scale.exp().clamp(max=30.0)
            sim = scale * (z_ta @ z_vu.T)
            labels = torch.arange(sim.size(0), device=sim.device)
            infonce = 0.5 * (F.cross_entropy(sim, labels) + F.cross_entropy(sim.T, labels))

            # Supervised Contrastive (SupCon) on fused representation zf
            zn = F.normalize(zf, dim=1)
            sim_s = (zn @ zn.T) / 0.15
            sim_s = sim_s - torch.eye(sim_s.size(0), device=sim_s.device) * 1e9
            pos_mask = (y_for_supcon.unsqueeze(0) == y_for_supcon.unsqueeze(1)).float()
            pos_mask.fill_diagonal_(0.0)
            log_prob = sim_s - torch.logsumexp(sim_s, dim=1, keepdim=True)
            denom = pos_mask.sum(dim=1).clamp(min=1.0)
            supcon = -(pos_mask * log_prob).sum(dim=1) / denom
            cl_loss = 0.10 * infonce + 0.15 * supcon.mean()
        return self.head(zf), self.head_emo(zf), zf, cl_loss


# -----------------------------------------------------------------------------
# 6. T6: Best-of-Trending Hybrid (Q-Former Queries + Sparse MoE + Latent Flow)
# -----------------------------------------------------------------------------
class HybridTrendingNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, h=224, n_queries=4, n_experts=6, top_k=2):
        super().__init__()
        self.tok = ModalityTokenizer(d_t, d_a, d_v, d_u, d_mot, h)
        self.cond_proj = nn.Sequential(nn.Linear(d_t + d_a + d_v + d_u + d_mot, h), nn.LayerNorm(h), nn.GELU())
        self.vel_net = nn.Sequential(
            nn.Linear(d_v + h + 1, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(h, d_v),
        )
        self.meta_proj = nn.Sequential(nn.Linear(d_m, h), nn.LayerNorm(h), nn.GELU())
        self.queries = nn.Parameter(torch.randn(1, n_queries, h) * 0.02)
        dec = nn.TransformerDecoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.qformer = nn.TransformerDecoder(dec, num_layers=2)

        self.n_experts = n_experts
        self.top_k = top_k
        self.router = nn.Sequential(nn.Linear(h * n_queries + d_m, h), nn.GELU(), nn.Linear(h, n_experts))
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(h * n_queries, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25), nn.Linear(h, h))
            for _ in range(n_experts)
        ])
        self.head = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, mot, m, v_clean_target=None):
        aux_loss = torch.tensor(0.0, device=t.device)
        cond = self.cond_proj(torch.cat([t, a, v, u, mot], dim=1))
        if self.training and v_clean_target is not None:
            s = torch.rand(v.size(0), 1, device=v.device)
            x_s = (1.0 - s) * v + s * v_clean_target
            aux_loss = aux_loss + 0.25 * F.mse_loss(self.vel_net(torch.cat([x_s, cond, s], dim=1)), v_clean_target - v)

        # 3-step Euler flow reconstruction
        x = v
        for k in range(3):
            s = torch.full((v.size(0), 1), k / 3.0, device=v.device)
            x = x + (1.0 / 3.0) * self.vel_net(torch.cat([x, cond, s], dim=1))
        v_use = 0.5 * v + 0.5 * x

        mem = torch.cat([self.tok(t, a, v_use, u, mot), self.meta_proj(m).unsqueeze(1)], dim=1)
        q_out = self.qformer(tgt=self.queries.expand(t.size(0), -1, -1), memory=mem)
        flat = q_out.reshape(q_out.size(0), -1)

        r_probs = torch.softmax(self.router(torch.cat([flat, m], dim=1)), dim=1)
        top_vals, top_idx = torch.topk(r_probs, self.top_k, dim=1)
        top_vals = top_vals / top_vals.sum(dim=1, keepdim=True).clamp(min=1e-6)
        exp_outs = torch.stack([e(flat) for e in self.experts], dim=1)
        chosen = torch.gather(exp_outs, 1, top_idx.unsqueeze(-1).expand(-1, -1, exp_outs.size(-1)))
        zf = (chosen * top_vals.unsqueeze(-1)).sum(dim=1)

        mask_top1 = F.one_hot(top_idx[:, 0], self.n_experts).float()
        aux_loss = aux_loss + 0.05 * self.n_experts * (mask_top1.mean(0) * r_probs.mean(0)).sum()
        return self.head(zf), self.head_emo(zf), zf, aux_loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=40)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Trending 2024-2026 Methods Benchmark on {device}', flush=True)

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
    ce_sent = nn.CrossEntropyLoss(weight=torch.tensor(cnt_s.sum() / (2.0 * np.maximum(cnt_s, 1.0)), device=device))
    cnt_e = np.bincount(yemo[tr], minlength=7).astype(np.float32)
    w_e = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); w_e = w_e / w_e.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(w_e, dtype=torch.float32, device=device))

    def build_model(name):
        args_d = (T.shape[1], A_clean.shape[1], 128, 128, 48, M.shape[1])
        if name == 'T1_PromptMER': return PromptMERNet(*args_d).to(device)
        if name == 'T2_SparseMoE': return SparseMoEFusionNet(*args_d).to(device)
        if name == 'T3_DQF_QFormer': return DQFQFormerNet(*args_d).to(device)
        if name == 'T4_LatentFlowRecon': return LatentFlowReconNet(*args_d).to(device)
        if name == 'T5_InfoNCE_SupCon': return ContrastiveAlignNet(*args_d).to(device)
        return HybridTrendingNet(*args_d).to(device)

    @torch.no_grad()
    def eval_probs(model, idx_np, drop_text=False, drop_audio=False, text_drop_frac=0.0, use_muffled=False):
        model.eval()
        idx_t = torch.from_numpy(idx_np).to(device)
        t_in = T_g[idx_t].clone()
        a_in = (Am_g[idx_t] if use_muffled else Ac_g[idx_t]).clone()
        if drop_text:
            t_in.zero_()
        elif text_drop_frac > 0:
            rng = np.random.RandomState(123)
            t_in[torch.from_numpy(rng.rand(len(idx_np)) < text_drop_frac).to(device)] = 0.0
        if drop_audio:
            a_in.zero_()
        probs = {}
        for v in VIEWS:
            lg, _, _, _ = model(t_in, a_in, V_g[v][idx_t], U_g[idx_t], MOT_g[idx_t], M_g[idx_t])
            probs[v] = F.softmax(lg, dim=1).cpu().numpy()
        return probs

    def score_p(probs, y_true):
        return {
            v: dict(
                acc2=float(accuracy_score(y_true, probs[v].argmax(1))),
                uar=float(balanced_accuracy_score(y_true, probs[v].argmax(1))),
            ) for v in VIEWS
        }

    def train_one(name, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        model = build_model(name)
        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        mask_views = ['s1', 's3', 'dark']
        best_val, best_state = -1.0, None

        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                g = torch.from_numpy(tr_idx[perm[i:i + 256]]).to(device)
                tb, ac, am = T_g[g], Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb, ye = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g], yemo_g[g]
                mv = mask_views[rng.randint(0, len(mask_views))]
                vm = V_g[mv][g]

                # Per-sample modality dropout (25% text, 15% audio)
                td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                tb_in, ac_in, am_in = tb * td, ac * ad, am * ad

                if name in ('T4_LatentFlowRecon', 'T6_Hybrid_MoE_QFormer_Flow'):
                    lc, ec, zfc, aux_c = model(tb_in, ac_in, vc, ub, motb, mb, v_clean_target=vc)
                    lm, em, zfm, aux_m = model(tb_in, am_in, vm, ub, motb, mb, v_clean_target=vc)
                elif name == 'T5_InfoNCE_SupCon':
                    lc, ec, zfc, aux_c = model(tb_in, ac_in, vc, ub, motb, mb, y_for_supcon=yb)
                    lm, em, zfm, aux_m = model(tb_in, am_in, vm, ub, motb, mb, y_for_supcon=yb)
                else:
                    lc, ec, zfc, aux_c = model(tb_in, ac_in, vc, ub, motb, mb)
                    lm, em, zfm, aux_m = model(tb_in, am_in, vm, ub, motb, mb)

                loss = 0.5 * (ce_sent(lc, yb) + ce_sent(lm, yb))
                loss = loss + 0.15 * 0.5 * (ce_emo(ec, ye) + ce_emo(em, ye))
                loss = loss + 0.35 * (1.0 - F.cosine_similarity(zfm, zfc.detach()).mean())
                loss = loss + 0.5 * (aux_c + aux_m)

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            v_avt = score_p(eval_probs(model, va_idx), ys[va_idx])
            v_av = score_p(eval_probs(model, va_idx, drop_text=True, use_muffled=True), ys[va_idx])
            sc = 0.72 * 0.5 * (v_avt['clean']['uar'] + v_avt['s1']['uar']) + 0.28 * v_av['s1']['uar']
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    methods = [
        'T1_PromptMER',
        'T2_SparseMoE',
        'T3_DQF_QFormer',
        'T4_LatentFlowRecon',
        'T5_InfoNCE_SupCon',
        'T6_Hybrid_MoE_QFormer_Flow',
    ]
    stress = [
        ('full_AVT', dict(drop_text=False, drop_audio=False, text_drop_frac=0.0, use_muffled=False)),
        ('physical_mask_full', dict(drop_text=False, drop_audio=False, text_drop_frac=0.3, use_muffled=True)),
        ('asr_50pct_text_drop', dict(drop_text=False, drop_audio=False, text_drop_frac=0.5, use_muffled=True)),
        ('AV_no_text', dict(drop_text=True, drop_audio=False, text_drop_frac=0.0, use_muffled=True)),
        ('V_only_face', dict(drop_text=True, drop_audio=True, text_drop_frac=0.0, use_muffled=False)),
    ]

    all_res = {m: {st: [] for st, _ in stress} for m in methods + ['ENS_TRENDING_ALL']}
    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        seed_models = {}
        for m in methods:
            mod = train_one(m, seed)
            seed_models[m] = mod
            for st_name, kw in stress:
                all_res[m][st_name].append(score_p(eval_probs(mod, te_idx, **kw), ys[te_idx]))

        for st_name, kw in stress:
            ps = [eval_probs(seed_models[m], te_idx, **kw) for m in methods]
            p_ens = {v: sum(p[v] for p in ps) / len(ps) for v in VIEWS}
            all_res['ENS_TRENDING_ALL'][st_name].append(score_p(p_ens, ys[te_idx]))

    agg = {}
    for m in methods + ['ENS_TRENDING_ALL']:
        agg[m] = {}
        for st_name, _ in stress:
            agg[m][st_name] = {
                v: {k: float(np.mean([r[v][k] for r in all_res[m][st_name]])) for k in ('acc2', 'uar')}
                for v in VIEWS
            }

    out_json = os.path.join(RES, 'sent_trending_2025_gpu.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), seeds=args.seeds, elapsed_sec=round(time.time() - t0, 1), agg=agg), f, indent=2)

    lines = [
        '# 2024-2026 Trending Multimodal Methods Benchmark (Masked-Face Sentiment)',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean over 3 seeds ({args.seeds}).',
        'Features: RoBERTa-large + RoBERTa-twitter + MiniLM | HuBERT-large-ER (clean & muffled) + wav2vec2 | Masked FER-ViT + Visible Upper-Face Micro-Expressions.',
        '',
    ]
    for st_name, _ in stress:
        lines.append(f'## Evaluation: `{st_name}`')
        lines.append('| Trending Method | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR |')
        lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for m in methods + ['ENS_TRENDING_ALL']:
            a = agg[m][st_name]
            gap = a['clean']['acc2'] - a['s1']['acc2']
            lines.append(
                f"| {m} | {a['clean']['acc2']:.4f} | {a['s1']['acc2']:.4f} | {a['s3']['acc2']:.4f} | "
                f"{a['dark']['acc2']:.4f} | {gap:+.4f} | "
                f"{a['clean']['uar']:.4f} / {a['s1']['uar']:.4f} / {a['s3']['uar']:.4f} |"
            )
        lines.append('')

    out_md = os.path.join(RES, 'sent_trending_2025_gpu.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
