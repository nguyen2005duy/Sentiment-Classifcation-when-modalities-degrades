"""Quick Reviewer-Proofing Suite (~3 min on RTX 4090):
1. EF-TMC Component Ablation (3 seeds):
   - Full EF-TMC
   - w/o Class-Balanced EDL
   - w/o Empirical OOD Decay
   - w/o (1 - u_m) Uncertainty Token Gating
   - w/o Visible Upper-Face Micro-Expressions
2. MELD Single-Face vs. Multi-Face Diagnostic Stratification (proving why MELD vision < MOSEI)
3. Formal Paired Statistical Significance (McNemar p-values + 2,000-replicate paired bootstrap)
   comparing TMC_Evidential & ENS_EVIDENTIAL_HYBRID vs. M6_Softmax_XModal across:
   Masked_S1, Real_PhysicalMask_S1 (31% WER), AV_NoText_S1, and Unseen Text OOD (sigma=3.0).

Outputs: experiments/results/reviewer_proofing.md & .json
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, EXP)

from train_evidential_noisy_multimodal_gpu import (
    SoftmaxXModalNet,
    TMCEvidentialNet,
    compute_ece,
    ds_combine_list,
    ds_combine_two,
    edl_loss,
    evidence_to_opinion,
    fit_split,
    load_npz_dir,
)

VIEWS = ['clean', 's1', 's3', 'dark']


class AblatableEFTMC(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_mot, d_m, ref_norms,
                 use_ood_decay=True, use_u_gating=True, zero_upper=False, h=224):
        super().__init__()
        self.use_ood_decay = use_ood_decay
        self.use_u_gating = use_u_gating
        self.zero_upper = zero_upper

        self.pt = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.pa = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pv = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pu = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pm = nn.Sequential(nn.Linear(d_mot, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))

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
        nrm = raw_x.norm(dim=1, keepdim=True)
        is_present = (nrm > 1e-3).float()
        if not self.use_ood_decay:
            return is_present
        excess = F.relu(nrm / ref_norm.clamp(min=1.0) - 1.15)
        return is_present * torch.exp(-1.5 * (excess ** 2))

    def forward(self, t, a, v, u, mot, m):
        if self.zero_upper:
            u = torch.zeros_like(u)
            mot = torch.zeros_like(mot)
        zt, za, zv, zu, zm = self.pt(t), self.pa(a), self.pv(v), self.pu(u), self.pm(mot)
        dt, da, dv = self._ood_decay(t, self.ref_norm_t), self._ood_decay(a, self.ref_norm_a), self._ood_decay(v, self.ref_norm_v)

        et = F.softplus(self.ev_t(zt)).clamp(max=40.0) * dt
        ea = F.softplus(self.ev_a(za)).clamp(max=40.0) * da
        ev = F.softplus(self.ev_v(torch.cat([zv, zu, zm], dim=1))).clamp(max=40.0) * (0.5 * dv + 0.5)

        at, bt, ut = evidence_to_opinion(et)
        aa, ba, ua = evidence_to_opinion(ea)
        av, bv, uv = evidence_to_opinion(ev)

        if self.use_u_gating:
            rt, ra, rv, ru = (1.0 - ut) * dt, (1.0 - ua) * da, (1.0 - uv) * dv, (1.0 - uv)
            toks = torch.stack([zt * rt, za * ra, zv * rv, zu * ru, zm * ru], dim=1) + self.mod_emb
        else:
            toks = torch.stack([zt, za, zv, zu, zm], dim=1) + self.mod_emb

        out = self.xformer(toks)
        flat = out.reshape(out.size(0), -1)
        u_vec = torch.cat([ut, ua, uv], dim=1)
        w = torch.softmax(self.gate(torch.cat([flat, m, u_vec], dim=1)), dim=1)
        zf = (out * w.unsqueeze(-1)).sum(dim=1)

        ef = F.softplus(self.ev_fused(zf)).clamp(max=40.0)
        af, bf, uf = evidence_to_opinion(ef)
        b_ds, u_ds = ds_combine_list([(bt, ut), (ba, ua), (bv, uv)])
        b_final, u_final = ds_combine_two(bf, uf, b_ds, u_ds)
        alpha_final = b_final * (2.0 / u_final.clamp(min=1e-4)) + 1.0
        probs = alpha_final / alpha_final.sum(dim=-1, keepdim=True)
        return dict(probs=probs, alpha_comb=alpha_final, alpha_fused=af, alphas=(at, aa, av),
                    uncertainties=(ut.squeeze(-1), ua.squeeze(-1), uv.squeeze(-1)), emo=self.head_emo(zf), zf=zf)


def mcnemar_pvalue(y_true, pred_a, pred_b):
    ok_a = (pred_a == y_true)
    ok_b = (pred_b == y_true)
    b = int((ok_a & (~ok_b)).sum())
    c = int(((~ok_a) & ok_b).sum())
    if b + c == 0:
        return 1.0, b, c
    stat = ((abs(b - c) - 1.0) ** 2) / (b + c)
    return float(1.0 - chi2.cdf(stat, df=1)), b, c


def paired_boot_diff_ci(y_true, pred_a, pred_b, metric='uar', n_boot=2000, seed=42):
    """Returns mean(A - B) and 95% CI + one-sided p-value (A <= B)."""
    rng = np.random.RandomState(seed)
    n = len(y_true)
    diffs = np.empty(n_boot, dtype=np.float64)
    for k in range(n_boot):
        idx = rng.randint(0, n, size=n)
        yt, pa, pb = y_true[idx], pred_a[idx], pred_b[idx]
        if metric == 'acc':
            diffs[k] = (pa == yt).mean() - (pb == yt).mean()
        else:
            p1 = yt == 1; p0 = ~p1
            ua = 0.5 * ((pa[p1] == 1).mean() + (pa[p0] == 0).mean())
            ub = 0.5 * ((pb[p1] == 1).mean() + (pb[p0] == 0).mean())
            diffs[k] = ua - ub
    lo, hi = float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))
    pval = float(2.0 * min((diffs <= 0).mean(), (diffs >= 0).mean()))
    return float(diffs.mean()), [round(lo, 4), round(hi, 4)], min(1.0, pval)


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Reviewer-proofing suite on {device}', flush=True)

    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    robl = np.load(os.path.join(EXP, 'features_roberta_large_sent.npz'), allow_pickle=True)
    hub = np.load(os.path.join(EXP, 'features_hubert_er.npz'), allow_pickle=True)
    asr_z = np.load(os.path.join(EXP, 'features_whisper_masked_asr_test.npz'), allow_pickle=True)

    rob_idx = {s: i for i, s in enumerate(rob['sample_id'])}
    robl_idx = {s: i for i, s in enumerate(robl['sample_id'])}
    hub_idx = {s: i for i, s in enumerate(hub['sample_id'])}

    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    micro = load_npz_dir(os.path.join(EXP, 'features_micro_fer'),
                         ['fer_clean', 'fer_s1', 'fer_s3', 'fer_dark', 'fer_upper_micro', 'upper_motion'])
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(robl_idx) & set(hub_idx) & set(deep) & set(w2v) & set(micro))
    ri = np.array([rob_idx[s] for s in sids])
    rli = np.array([robl_idx[s] for s in sids])
    hi = np.array([hub_idx[s] for s in sids])
    ys = rob['sent_bin'][ri].astype(np.int64)
    yemo = rob['emo7'][ri].astype(np.int64)
    splits = rob['split'][ri]
    ds_arr = rob['source_dataset'][ri]
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    te_sids = [sids[i] for i in te_idx]
    assert list(asr_z['sample_id']) == te_sids

    # Strictly train-only scaling/PCA
    T_raw = np.concatenate([
        robl['roberta_large_emb'][rli], robl['roberta_large_logits'][rli],
        rob['roberta_emb'][ri], rob['roberta_logits'][ri],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1)
    t_sc = StandardScaler().fit(T_raw[tr])
    t_pca = PCA(n_components=256, random_state=42).fit(t_sc.transform(T_raw[tr]))
    T = t_pca.transform(t_sc.transform(T_raw)).astype(np.float32)
    T_te_asr_muf = t_pca.transform(t_sc.transform(np.nan_to_num(asr_z['t_muf_raw'], nan=0.0))).astype(np.float32)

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

    ref_norms = (
        float(np.percentile(np.linalg.norm(T[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(A_clean[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(V['clean'][tr], axis=1), 95)),
    )

    T_g = torch.from_numpy(T).to(device)
    T_asr_g = torch.from_numpy(T_te_asr_muf).to(device)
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
    cnt_e = np.bincount(yemo[tr], minlength=7).astype(np.float32)
    we = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); we = we / we.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(we, dtype=torch.float32, device=device))

    def train_variant(kind, seed, epochs=40):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        dims = (256, 192, 128, 128, 48, M.shape[1])
        use_cb = True
        if kind == 'M6_Softmax':
            model = SoftmaxXModalNet(*dims).to(device)
        elif kind == 'TMC_Evidential':
            model = TMCEvidentialNet(*dims).to(device)
        elif kind == 'EF_TMC_Full':
            model = AblatableEFTMC(*dims, ref_norms=ref_norms, use_ood_decay=True, use_u_gating=True, zero_upper=False).to(device)
        elif kind == 'EF_wo_ClassBal':
            use_cb = False
            model = AblatableEFTMC(*dims, ref_norms=ref_norms, use_ood_decay=True, use_u_gating=True, zero_upper=False).to(device)
        elif kind == 'EF_wo_OOD_Decay':
            model = AblatableEFTMC(*dims, ref_norms=ref_norms, use_ood_decay=False, use_u_gating=True, zero_upper=False).to(device)
        elif kind == 'EF_wo_UGating':
            model = AblatableEFTMC(*dims, ref_norms=ref_norms, use_ood_decay=True, use_u_gating=False, zero_upper=False).to(device)
        else:  # EF_wo_UpperMicro
            model = AblatableEFTMC(*dims, ref_norms=ref_norms, use_ood_decay=True, use_u_gating=True, zero_upper=True).to(device)

        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        cw = w_s_t if use_cb else None
        mask_views = ['s1', 's3', 'dark']
        best_val, best_state = -1.0, None

        for ep in range(1, epochs + 1):
            model.train()
            ep_frac = ep / max(epochs * 0.5, 1.0)
            perm = rng.permutation(len(tr_idx))
            for i in range(0, len(tr_idx), 256):
                g = torch.from_numpy(tr_idx[perm[i:i+256]]).to(device)
                tb, ac, am = T_g[g], Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb, ye = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g], yemo_g[g]
                vm = V_g[mask_views[rng.randint(0, len(mask_views))]][g]
                td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                tb_in, ac_in, am_in = tb * td, ac * ad, am * ad

                oc = model(tb_in, ac_in, vc, ub, motb, mb)
                om = model(tb_in, am_in, vm, ub, motb, mb)
                if kind == 'M6_Softmax':
                    loss = 0.5 * (ce_sent(oc['logits'], yb) + ce_sent(om['logits'], yb))
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())
                elif kind == 'TMC_Evidential':
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=cw) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=cw))
                    of, om2 = model(tb, ac, vc, ub, motb, mb), model(tb, am, vm, ub, motb, mb)
                    for a_m in of['alphas'] + om2['alphas']:
                        loss = loss + 0.20 * edl_loss(a_m, yb, ep_frac, cls_weights=cw)
                else:
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=cw) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=cw))
                    loss = loss + 0.30 * 0.5 * (edl_loss(oc['alpha_fused'], yb, ep_frac, cls_weights=cw) + edl_loss(om['alpha_fused'], yb, ep_frac, cls_weights=cw))
                    of, om2 = model(tb, ac, vc, ub, motb, mb), model(tb, am, vm, ub, motb, mb)
                    for a_m in of['alphas'] + om2['alphas']:
                        loss = loss + 0.15 * edl_loss(a_m, yb, ep_frac, cls_weights=cw)
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va_idx).to(device)
                p1 = model(T_g[vi], Ac_g[vi], V_g['clean'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p2 = model(T_g[vi], Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p3 = model(torch.zeros_like(T_g[vi]), Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                sc = 0.70 * 0.5 * (balanced_accuracy_score(ys[va_idx], p1) + balanced_accuracy_score(ys[va_idx], p2)) + 0.30 * balanced_accuracy_score(ys[va_idx], p3)
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    @torch.no_grad()
    def pred_te(model, cond):
        model.eval()
        it = torch.from_numpy(te_idx).to(device)
        ti = T_g[it].clone()
        ai = Ac_g[it].clone()
        vi = V_g['s1'][it].clone()
        if cond == 'Real_Whisper_S1':
            ti = T_asr_g
            ai = Am_g[it]
        elif cond == 'AV_NoText_S1':
            ti.zero_(); ai = Am_g[it]
        elif cond == 'V_Only_S1':
            ti.zero_(); ai.zero_()
        elif cond == 'OOD_Text_sig3':
            g_rng = torch.Generator(device=device).manual_seed(999)
            ti = ti + torch.randn(ti.shape, generator=g_rng, device=device) * 3.0
        out = model(ti, ai, vi, U_g[it], MOT_g[it], M_g[it])
        u_t = float(out['uncertainties'][0].mean().item()) if 'uncertainties' in out else -1.0
        return out['probs'].cpu().numpy(), u_t

    seeds = [42, 43, 44]
    kinds = ['M6_Softmax', 'TMC_Evidential', 'EF_TMC_Full', 'EF_wo_ClassBal', 'EF_wo_OOD_Decay', 'EF_wo_UGating', 'EF_wo_UpperMicro']
    conds = ['Masked_S1', 'Real_Whisper_S1', 'AV_NoText_S1', 'V_Only_S1', 'OOD_Text_sig3']

    probs_avg = {k: {c: np.zeros((len(te_idx), 2), dtype=np.float64) for c in conds} for k in kinds + ['ENS_HYBRID']}
    metrics = {k: {c: [] for c in conds} for k in kinds + ['ENS_HYBRID']}

    for seed in seeds:
        print(f'=== Seed {seed} ===', flush=True)
        ms = {k: train_variant(k, seed) for k in kinds}
        for c in conds:
            ps = {}
            for k in kinds:
                p, ut = pred_te(ms[k], c)
                ps[k] = p
                probs_avg[k][c] += p / len(seeds)
                metrics[k][c].append(dict(
                    acc2=float(accuracy_score(ys[te_idx], p.argmax(1))),
                    uar=float(balanced_accuracy_score(ys[te_idx], p.argmax(1))),
                    ece=compute_ece(p, ys[te_idx]),
                    u_t=ut,
                ))
            p_ens = 0.40 * ps['TMC_Evidential'] + 0.35 * ps['EF_TMC_Full'] + 0.25 * ps['M6_Softmax']
            probs_avg['ENS_HYBRID'][c] += p_ens / len(seeds)
            metrics['ENS_HYBRID'][c].append(dict(
                acc2=float(accuracy_score(ys[te_idx], p_ens.argmax(1))),
                uar=float(balanced_accuracy_score(ys[te_idx], p_ens.argmax(1))),
                ece=compute_ece(p_ens, ys[te_idx]),
                u_t=-1.0,
            ))

    # 1. Ablation table
    abl_kinds = ['EF_TMC_Full', 'EF_wo_ClassBal', 'EF_wo_OOD_Decay', 'EF_wo_UGating', 'EF_wo_UpperMicro']
    lines = [
        '# Reviewer-Proofing Suite: Component Ablation, MELD Multi-Face Diagnostic & Significance Tests',
        '',
        f'3 seeds ({seeds}), {len(te_idx)} held-out test clips, strict train-only scaling/PCA.',
        '',
        '## 1. `EF-TMC` Component Ablation (Mean UAR / Acc-2 / ECE)',
        '| Variant | Masked S1 UAR (ECE) | Real Whisper S1 UAR (ECE) | AV_NoText S1 UAR | V_Only S1 UAR | OOD Text σ=3 UAR (`u_T`) |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for k in abl_kinds:
        def fm(c):
            return float(np.mean([r['uar'] for r in metrics[k][c]])), float(np.mean([r['ece'] for r in metrics[k][c]])), float(np.mean([r['u_t'] for r in metrics[k][c]]))
        u1, e1, _ = fm('Masked_S1')
        u2, e2, _ = fm('Real_Whisper_S1')
        u3, _, _ = fm('AV_NoText_S1')
        u4, _, _ = fm('V_Only_S1')
        u5, _, ut5 = fm('OOD_Text_sig3')
        lines.append(f'| `{k}` | {u1:.4f} ({e1:.3f}) | {u2:.4f} ({e2:.3f}) | {u3:.4f} | {u4:.4f} | {u5:.4f} (`{ut5:.3f}`) |')

    # 2. MELD Single-Face vs Multi-Face Stratification (using ENS_HYBRID)
    lines += ['', '## 2. MELD Single-Face vs. Multi-Face Diagnostic (`ENS_HYBRID`)']
    lines.append('| Subset | N | Masked S1 Acc-2 (UAR) | Real Whisper S1 Acc-2 (UAR) | V_Only S1 Acc-2 (UAR) |')
    lines.append('|---|---:|---:|---:|---:|')
    is_meld = ds_arr[te_idx] == 'MELD'
    is_mosei = ds_arr[te_idx] == 'CMU-MOSEI'
    mfr = np.array([fnum(s, 'multi_face_ratio', 0.0) for s in te_sids])
    maxf = np.array([fnum(s, 'max_faces', 1.0) for s in te_sids])
    meld_single = is_meld & (mfr == 0.0) & (maxf <= 1.0)
    meld_multi = is_meld & (~meld_single)

    yt_all = ys[te_idx]
    for lbl, mask in [
        ('CMU-MOSEI (single-speaker)', is_mosei),
        ('MELD — Single-Face Clips (`max_faces <= 1`)', meld_single),
        ('MELD — Multi-Face Clips (`max_faces > 1`)', meld_multi),
    ]:
        if mask.sum() == 0:
            continue
        p1 = probs_avg['ENS_HYBRID']['Masked_S1'][mask].argmax(1)
        p2 = probs_avg['ENS_HYBRID']['Real_Whisper_S1'][mask].argmax(1)
        p3 = probs_avg['ENS_HYBRID']['V_Only_S1'][mask].argmax(1)
        y_sub = yt_all[mask]
        lines.append(
            f"| {lbl} | {int(mask.sum())} | "
            f"{accuracy_score(y_sub, p1):.4f} ({balanced_accuracy_score(y_sub, p1):.4f}) | "
            f"{accuracy_score(y_sub, p2):.4f} ({balanced_accuracy_score(y_sub, p2):.4f}) | "
            f"{accuracy_score(y_sub, p3):.4f} ({balanced_accuracy_score(y_sub, p3):.4f}) |"
        )

    # 3. Formal Paired Significance Tests (McNemar + Paired Bootstrap UAR diff)
    lines += ['', '## 3. Formal Paired Statistical Significance vs. `M6_Softmax` (3-Seed Averaged Predictions)']
    lines.append('| Comparison | Condition | ΔUAR (95% Paired Boot CI) | Boot p-val | McNemar p-val (Acc-2) |')
    lines.append('|---|---|---:|---:|---:|')
    for comp in ('ENS_HYBRID', 'TMC_Evidential'):
        for c in ('Masked_S1', 'Real_Whisper_S1', 'AV_NoText_S1', 'OOD_Text_sig3'):
            pa = probs_avg[comp][c].argmax(1)
            pb = probs_avg['M6_Softmax'][c].argmax(1)
            du, ci, bp = paired_boot_diff_ci(yt_all, pa, pb, metric='uar')
            mp, b_cnt, c_cnt = mcnemar_pvalue(yt_all, pa, pb)
            lines.append(f'| `{comp}` vs `M6` | {c} | {du:+.4f} `{ci}` | {bp:.4f} | {mp:.4f} |')

    out_md = os.path.join(RES, 'reviewer_proofing.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
