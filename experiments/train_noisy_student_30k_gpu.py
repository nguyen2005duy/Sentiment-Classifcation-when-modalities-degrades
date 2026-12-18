"""Fast Semi-Supervised Noisy-Student Self-Training across ALL 30,581 Multi-Corpus Clips
(CMU-MOSEI + MELD + MER2024 + RAVDESS + MSP-Face) on RTX 4090.

Utilizes our vast 30.5k near-frontal dataset (~18.5k sentiment-unlabeled clips from
MER2024, RAVDESS, MSP-Face, and MOSEI/MELD neutral/non-binary) via:
  1. Extracting RoBERTa-large-sentiment embeddings for all 30.5k clips (~90s on RTX 4090, cached).
  2. Training a Clean Teacher on the 7,469 gold sentiment train clips.
  3. Generating confidence-filtered soft pseudo-labels (p >= 0.80) on the ~18.5k unlabeled
     non-test clips (zero test leakage!).
  4. Training a Noisy Student Cross-Modal Transformer on ~20k+ (gold + pseudo-labeled) clips
     under strong mask augmentation (S1/S2/S3/erase) + modality dropout + consistency + 7-class aux.
  5. Comparing Supervised-Only (7.5k) vs. Semi-Supervised Noisy Student (20k+) across 3 seeds
     on full_AVT, asr_50pct_text_drop, AV_no_text, and V_only_face!
"""
import argparse
import csv
import glob
import json
import os
import re
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
VIEWS = ['clean', 's1', 's2', 's3', 'erase']
ROB30K_NPZ = os.path.join(EXP, 'features_roberta_large_30k.npz')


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


def ensure_roberta_30k(sids, man, device):
    if os.path.exists(ROB30K_NPZ):
        z = np.load(ROB30K_NPZ, allow_pickle=True)
        idx = {s: i for i, s in enumerate(z['sample_id'])}
        if all(s in idx for s in sids):
            order = np.array([idx[s] for s in sids])
            return z['emb'][order], z['logits'][order]

    t0 = time.time()
    model_id = 'siebert/sentiment-roberta-large-english'
    print(f'Extracting {model_id} for all {len(sids)} clips on {device}...', flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(
        model_id, dtype=torch.float16 if device.type == 'cuda' else torch.float32
    ).to(device).eval()
    texts = [(man[s].get('transcript', '') or '').strip() or '[empty]' for s in sids]
    embs = np.zeros((len(sids), 1024), dtype=np.float32)
    logs = np.zeros((len(sids), 2), dtype=np.float32)
    bs = 32
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
        for i in range(0, len(sids), bs):
            enc = tok(texts[i:i+bs], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            out = mod(**enc, output_hidden_states=True)
            h = out.hidden_states[-1]
            mk = enc['attention_mask'].unsqueeze(-1).float()
            embs[i:i+bs] = ((h * mk).sum(1) / mk.sum(1).clamp(min=1.0)).float().cpu().numpy()
            logs[i:i+bs] = out.logits.float().cpu().numpy()
    del mod
    torch.cuda.empty_cache()
    np.savez_compressed(ROB30K_NPZ, sample_id=np.array(sids), emb=embs, logits=logs)
    print(f'Saved {ROB30K_NPZ} ({len(sids)} clips) in {time.time() - t0:.1f}s', flush=True)
    return embs, logs


class StudentXModalNet(nn.Module):
    def __init__(self, d_t, d_a, d_v, d_u, d_m, h=192):
        super().__init__()
        self.pt = nn.Sequential(nn.Linear(d_t, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.25))
        self.pa = nn.Sequential(nn.Linear(d_a, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pv = nn.Sequential(nn.Linear(d_v, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.pu = nn.Sequential(nn.Linear(d_u, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(0.30))
        self.mod_emb = nn.Parameter(torch.randn(1, 4, h) * 0.02)
        enc = nn.TransformerEncoderLayer(h, 4, h * 2, dropout=0.25, activation='gelu', batch_first=True, norm_first=True)
        self.xformer = nn.TransformerEncoder(enc, num_layers=2)
        self.gate = nn.Sequential(nn.Linear(h * 4 + d_m, h), nn.GELU(), nn.Linear(h, 4))
        self.head_sent = nn.Linear(h, 2)
        self.head_emo = nn.Linear(h, 7)

    def forward(self, t, a, v, u, m):
        toks = torch.stack([self.pt(t), self.pa(a), self.pv(v), self.pu(u)], dim=1) + self.mod_emb
        out = self.xformer(toks)
        flat = out.reshape(out.size(0), -1)
        w = torch.softmax(self.gate(torch.cat([flat, m], dim=1)), dim=1)
        zf = (out * w.unsqueeze(-1)).sum(dim=1)
        return self.head_sent(zf), self.head_emo(zf), zf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=35)
    ap.add_argument('--conf-thresh', type=float, default=0.80)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'30k Noisy-Student Self-Training on {device}', flush=True)

    man = {r['sample_id']: r for r in csv.DictReader(
        open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    orient = {r['sample_id']: r for r in csv.DictReader(
        open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}

    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    full = load_npz_dir(os.path.join(EXP, 'features_face_full'), VIEWS)
    up = load_npz_dir(os.path.join(EXP, 'features_upperface_fast'), ['upper224'])

    sids = sorted(set(man) & set(deep) & set(w2v) & set(full) & set(up))
    print(f'Total aligned multi-corpus clips: {len(sids)}', flush=True)

    rob_emb, rob_log = ensure_roberta_30k(sids, man, device)

    # Gold binary sentiment labels (MOSEI >0/<0 + MELD pos/neg); -1 = unlabeled for sentiment
    mos = {}
    d = pd.read_pickle(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'))
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            mos[str(i)] = 1 if s > 0 else (0 if s < 0 else -1)
    mel = {}
    for fname, sp in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw', fname)
        if os.path.exists(fp):
            for _, r in pd.read_csv(fp).iterrows():
                s = str(r.get('Sentiment', '')).lower().strip()
                yv = 1 if s == 'positive' else (0 if s == 'negative' else -1)
                mel[(sp, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = yv

    ys = np.full(len(sids), -1, dtype=np.int64)
    yemo = np.array([int(man[s]['canonical_label_id']) for s in sids], dtype=np.int64)
    splits = np.array([man[s]['split'] for s in sids])
    for idx, sid in enumerate(sids):
        r = man[sid]
        if r['source_dataset'] == 'CMU-MOSEI':
            ys[idx] = mos.get(r['original_sample_id'], -1)
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    ys[idx] = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))), -1)

    tr_gold = (splits == 'train') & (ys >= 0)
    va_gold = (splits == 'validation') & (ys >= 0)
    te_gold = (splits == 'test') & (ys >= 0)
    # Unlabeled pool: strictly NON-TEST clips without gold binary sentiment (MER2024, RAVDESS, MSP-Face, MOSEI/MELD neutral)
    unlab_pool = (splits != 'test') & (ys < 0)

    tr_idx, va_idx, te_idx = np.where(tr_gold)[0], np.where(va_gold)[0], np.where(te_gold)[0]
    unlab_idx = np.where(unlab_pool)[0]
    print(f'Gold train/val/test: {len(tr_idx)}/{len(va_idx)}/{len(te_idx)} | Unlabeled non-test pool: {len(unlab_idx)}', flush=True)

    # Fit scalers/PCA strictly on non-test (train gold + unlabeled non-test -> zero test leakage!)
    fit_mask = tr_gold | unlab_pool
    def fit_tf(X, pca_dim=None):
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        sc = StandardScaler().fit(X[fit_mask])
        Xs = sc.transform(X).astype(np.float32)
        if pca_dim and pca_dim < Xs.shape[1]:
            Xs = PCA(n_components=pca_dim, random_state=42).fit(Xs[fit_mask]).transform(Xs).astype(np.float32)
        return Xs

    T = fit_tf(np.concatenate([rob_emb, rob_log, np.stack([deep[s]['text_emb'] for s in sids])], axis=1), 192)
    A = fit_tf(np.stack([w2v[s]['audio_w2v'] for s in sids]), 128)
    fc_raw = np.nan_to_num(np.stack([full[s]['clean'] for s in sids]), nan=0.0)
    f_sc = StandardScaler().fit(fc_raw[fit_mask])
    f_pca = PCA(n_components=96, random_state=42).fit(f_sc.transform(fc_raw[fit_mask]))
    V = {v: f_pca.transform(f_sc.transform(np.nan_to_num(np.stack([full[s][v] for s in sids]), nan=0.0))).astype(np.float32) for v in VIEWS}
    U = fit_tf(np.stack([up[s]['upper224'] for s in sids]), 96)

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            return float(v) if v not in ('', None) else d
        except Exception:
            return d
    M = fit_tf(np.array([[
        fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'),
        fnum(s, 'frontal_ratio'), max(0.0, 1.0 - abs(fnum(s, 'mean_yaw', 0.0)) / 90.0),
    ] for s in sids], np.float32))

    T_g = torch.from_numpy(T).to(device)
    A_g = torch.from_numpy(A).to(device)
    V_g = {v: torch.from_numpy(V[v]).to(device) for v in VIEWS}
    U_g = torch.from_numpy(U).to(device)
    M_g = torch.from_numpy(M).to(device)
    ys_g = torch.from_numpy(ys).to(device)
    yemo_g = torch.from_numpy(yemo).to(device)

    cnt_s = np.bincount(ys[tr_idx], minlength=2).astype(np.float32)
    ce_sent = nn.CrossEntropyLoss(weight=torch.tensor(cnt_s.sum() / (2.0 * np.maximum(cnt_s, 1.0)), device=device))
    cnt_e = np.bincount(yemo[fit_mask], minlength=7).astype(np.float32)
    we = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); we = we / we.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(we, dtype=torch.float32, device=device))

    @torch.no_grad()
    def eval_mod(model, idx_np, drop_text=False, drop_audio=False, text_drop_frac=0.0):
        model.eval()
        idx_t = torch.from_numpy(idx_np).to(device)
        ti, ai = T_g[idx_t].clone(), A_g[idx_t].clone()
        if drop_text: ti.zero_()
        elif text_drop_frac > 0:
            rng = np.random.RandomState(123)
            ti[torch.from_numpy(rng.rand(len(idx_np)) < text_drop_frac).to(device)] = 0.0
        if drop_audio: ai.zero_()
        out = {}
        for v in VIEWS:
            lg, _, _ = model(ti, ai, V_g[v][idx_t], U_g[idx_t], M_g[idx_t])
            pred = lg.argmax(1).cpu().numpy()
            out[v] = dict(acc2=float(accuracy_score(ys[idx_np], pred)), uar=float(balanced_accuracy_score(ys[idx_np], pred)))
        return out

    def train_supervised(seed, extra_idx=None, extra_probs=None):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        model = StudentXModalNet(T.shape[1], A.shape[1], 96, 96, M.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=2.5e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        mask_views = ['s1', 's2', 's3', 'erase']

        all_idx = tr_idx if extra_idx is None else np.concatenate([tr_idx, extra_idx])
        is_gold = np.ones(len(all_idx), dtype=bool)
        soft_targets = np.zeros((len(all_idx), 2), dtype=np.float32)
        if extra_idx is not None:
            is_gold[len(tr_idx):] = False
            soft_targets[len(tr_idx):] = extra_probs
        soft_g = torch.from_numpy(soft_targets).to(device)
        gold_g = torch.from_numpy(is_gold).to(device)

        best_val, best_state = -1.0, None
        for _ in range(args.epochs):
            model.train()
            perm = rng.permutation(len(all_idx))
            for i in range(0, len(all_idx), 256):
                p = perm[i:i+256]
                g = torch.from_numpy(all_idx[p]).to(device)
                is_g = gold_g[p]
                tb, ab, vc, ub, mb = T_g[g], A_g[g], V_g['clean'][g], U_g[g], M_g[g]
                mv = mask_views[rng.randint(0, len(mask_views))]
                vm = V_g[mv][g]
                td = torch.from_numpy((rng.rand(len(g), 1) >= 0.25).astype(np.float32)).to(device)
                ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                tb_in, ab_in = tb * td, ab * ad

                lc, ec, zfc = model(tb_in, ab_in, vc, ub, mb)
                lm, em, zfm = model(tb_in, ab_in, vm, ub, mb)

                loss = torch.tensor(0.0, device=device)
                if is_g.any():
                    yb = ys_g[g[is_g]]
                    loss = loss + 0.5 * (ce_sent(lc[is_g], yb) + ce_sent(lm[is_g], yb))
                if (~is_g).any():
                    # Soft pseudo-label KL loss on unlabeled multi-corpus clips!
                    sp = soft_g[p[~is_g.cpu().numpy()]]
                    kl_c = F.kl_div(F.log_softmax(lc[~is_g], dim=1), sp, reduction='batchmean')
                    kl_m = F.kl_div(F.log_softmax(lm[~is_g], dim=1), sp, reduction='batchmean')
                    loss = loss + 0.65 * 0.5 * (kl_c + kl_m)

                # All 30k clips have real 7-class emotion labels!
                loss = loss + 0.15 * 0.5 * (ce_emo(ec, yemo_g[g]) + ce_emo(em, yemo_g[g]))
                loss = loss + 0.35 * (1.0 - F.cosine_similarity(zfm, zfc.detach()).mean())

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            v1 = eval_mod(model, va_idx)
            v2 = eval_mod(model, va_idx, drop_text=True)
            sc = 0.72 * 0.5 * (v1['clean']['uar'] + v1['s1']['uar']) + 0.28 * v2['s1']['uar']
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    stress = [
        ('full_AVT', dict(drop_text=False, drop_audio=False, text_drop_frac=0.0)),
        ('asr_50pct_text_drop', dict(drop_text=False, drop_audio=False, text_drop_frac=0.5)),
        ('AV_no_text', dict(drop_text=True, drop_audio=False, text_drop_frac=0.0)),
        ('V_only_face', dict(drop_text=True, drop_audio=True, text_drop_frac=0.0)),
    ]
    res_sup = {st: [] for st, _ in stress}
    res_ns = {st: [] for st, _ in stress}
    n_pseudo_list = []

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        teacher = train_supervised(seed)
        for st, kw in stress:
            res_sup[st].append(eval_mod(teacher, te_idx, **kw))

        # Pseudo-label the ~18.5k unlabeled multi-corpus clips using clean teacher
        teacher.eval()
        with torch.no_grad():
            u_t = torch.from_numpy(unlab_idx).to(device)
            probs_u = []
            for i in range(0, len(unlab_idx), 512):
                b = u_t[i:i+512]
                lg, _, _ = teacher(T_g[b], A_g[b], V_g['clean'][b], U_g[b], M_g[b])
                probs_u.append(F.softmax(lg, dim=1).cpu().numpy())
            probs_u = np.concatenate(probs_u, axis=0)
        keep = probs_u.max(axis=1) >= args.conf_thresh
        n_pseudo = int(keep.sum())
        n_pseudo_list.append(n_pseudo)
        print(f'  Pseudo-labeled {n_pseudo}/{len(unlab_idx)} clips (conf>={args.conf_thresh}) -> total train={len(tr_idx)+n_pseudo}', flush=True)

        student = train_supervised(seed + 100, extra_idx=unlab_idx[keep], extra_probs=probs_u[keep])
        for st, kw in stress:
            res_ns[st].append(eval_mod(student, te_idx, **kw))

    def agg(d):
        return {st: {v: {k: float(np.mean([r[v][k] for r in d[st]])) for k in ('acc2', 'uar')} for v in VIEWS} for st, _ in stress}

    a_sup, a_ns = agg(res_sup), agg(res_ns)
    out = dict(n_total=len(sids), n_gold_train=len(tr_idx), n_unlab_pool=len(unlab_idx),
               mean_pseudo_added=float(np.mean(n_pseudo_list)), conf_thresh=args.conf_thresh,
               elapsed_sec=round(time.time() - t0, 1), supervised_7k=a_sup, noisy_student_30k=a_ns)
    with open(os.path.join(RES, 'noisy_student_30k.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    lines = [
        '# Semi-Supervised Noisy-Student Self-Training Across All 30,581 Multi-Corpus Clips',
        '',
        f'Gold train: {len(tr_idx)} clips (MOSEI+MELD) | Unlabeled non-test pool: {len(unlab_idx)} clips (MER2024+RAVDESS+MSP-Face+neutral).',
        f'High-confidence pseudo-labels added (p >= {args.conf_thresh}): **{int(round(np.mean(n_pseudo_list)))}** -> Total student train: **{len(tr_idx) + int(round(np.mean(n_pseudo_list)))} clips** (~{(len(tr_idx)+np.mean(n_pseudo_list))/len(tr_idx):.1f}x data).',
        f'Mean over 3 seeds ({args.seeds}). Evaluated on {len(te_idx)} held-out test clips.',
        '',
    ]
    for st, _ in stress:
        lines.append(f'## Evaluation: `{st}`')
        lines.append('| Method | Clean Acc-2 (UAR) | S1 Acc-2 (UAR) | S3 Acc-2 (UAR) | Erase Acc-2 (UAR) | Gap Clean→S1 |')
        lines.append('|---|---:|---:|---:|---:|---:|')
        for label, A_d in (('Supervised-Only (7.5k)', a_sup[st]), ('Noisy-Student Self-Training (~20k+)', a_ns[st])):
            gap = A_d['clean']['acc2'] - A_d['s1']['acc2']
            lines.append(
                f"| {label} | {A_d['clean']['acc2']:.4f} ({A_d['clean']['uar']:.4f}) | "
                f"{A_d['s1']['acc2']:.4f} ({A_d['s1']['uar']:.4f}) | {A_d['s3']['acc2']:.4f} ({A_d['s3']['uar']:.4f}) | "
                f"{A_d['erase']['acc2']:.4f} ({A_d['erase']['uar']:.4f}) | {gap:+.4f} |"
            )
        lines.append('')

    out_md = os.path.join(RES, 'noisy_student_30k.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
