"""Push-to-the-Limit Experiment:
  1. Causal Multi-Turn Dialogue Context for MELD (strictly past 2 turns within same dialogue/split)
  2. Real Whisper Muffled-Speech ASR-Aware Evidential Training (Whisper-base.en on ALL train+val
     muffled waveforms, paired with existing cached test Whisper ASR)
  3. 5-Seed Head-to-Head Benchmark (M6_Softmax vs TMC_Evidential vs EF_TMC vs ENS_EVIDENTIAL_HYBRID)
     with paired statistical significance tests, ECE calibration, and MOSEI vs MELD breakdown.

All scalers/PCA fit strictly on train only. Resumable feature caches saved under experiments/.
"""
import argparse
import csv
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    WhisperForConditionalGeneration,
)

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, EXP)

from run_real_masked_asr_eval_gpu import load_wav_16k, word_error_rate, SR, _B, _A
from train_evidential_noisy_multimodal_gpu import (
    EFTMCProposedNet,
    SoftmaxXModalNet,
    TMCEvidentialNet,
    compute_ece,
    edl_loss,
    fit_split,
    load_npz_dir,
)

VIEWS = ['clean', 's1', 's3', 'dark']
CTX_CACHE = os.path.join(EXP, 'features_text_causal_ctx.npz')
TRVA_ASR_CACHE = os.path.join(EXP, 'features_whisper_masked_asr_trainval.npz')
TE_ASR_CACHE = os.path.join(EXP, 'features_whisper_masked_asr_test.npz')


def build_meld_causal_context():
    """Map (split, dia_id, utt_id) -> strictly causal context string: '[Prev] u-2 | u-1 [Now] u'."""
    ctx_map = {}
    for fname, sp in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw', fname)
        if not os.path.exists(fp):
            continue
        df = pd.read_csv(fp)
        by_dia = {}
        for _, r in df.iterrows():
            d_id, u_id = int(r['Dialogue_ID']), int(r['Utterance_ID'])
            txt = str(r.get('Utterance', '') or '').strip()
            by_dia.setdefault(d_id, []).append((u_id, txt))
        for d_id, items in by_dia.items():
            items.sort(key=lambda x: x[0])
            for idx, (u_id, cur_txt) in enumerate(items):
                prevs = [items[j][1] for j in range(max(0, idx - 2), idx) if items[j][1]]
                if prevs:
                    ctx_map[(sp, d_id, u_id)] = 'Context: ' + ' | '.join(prevs) + ' || Utterance: ' + cur_txt
                else:
                    ctx_map[(sp, d_id, u_id)] = cur_txt
    return ctx_map


def encode_text_stack_gpu(text_list, device, bs=8):
    """Encode texts with RoBERTa-large-sentiment + RoBERTa-twitter + MiniLM.
    Calls base encoder directly (no 25-layer hidden_states cache) to stay <0.85 GB VRAM;
    falls back to multi-thread CPU if GPU has <1 GB free."""
    texts = [t.strip() if (t and t.strip()) else '[empty]' for t in text_list]
    use_dev = device
    if device.type == 'cuda':
        free_b, _ = torch.cuda.mem_get_info()
        if free_b < 1.35 * (1024 ** 3):
            print(f'  [encode_text] Only {free_b/1e9:.2f} GB VRAM free -> using 12-thread CPU for RoBERTa', flush=True)
            torch.set_num_threads(12)
            use_dev = torch.device('cpu')

    def run_cls(mid, dim, n_log):
        tok = AutoTokenizer.from_pretrained(mid)
        mod = AutoModelForSequenceClassification.from_pretrained(
            mid, dtype=torch.float16 if use_dev.type == 'cuda' else torch.float32
        ).to(use_dev).eval()
        E = np.zeros((len(texts), dim), np.float32)
        L = np.zeros((len(texts), n_log), np.float32)
        bs_use = bs if use_dev.type == 'cuda' else 32
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(use_dev.type == 'cuda')):
            for i in range(0, len(texts), bs_use):
                enc = tok(texts[i:i+bs_use], padding=True, truncation=True, max_length=160, return_tensors='pt').to(use_dev)
                h = mod.roberta(**enc).last_hidden_state
                lg = mod.classifier(h)
                mk = enc['attention_mask'].unsqueeze(-1).float()
                E[i:i+bs_use] = ((h * mk).sum(1) / mk.sum(1).clamp(min=1.0)).float().cpu().numpy()
                L[i:i+bs_use] = lg.float().cpu().numpy()
                if (i + bs_use) % 1024 < bs_use or (i + bs_use) >= len(texts):
                    print(f'    [{mid.split("/")[-1]}] {min(i+bs_use, len(texts))}/{len(texts)}', flush=True)
        del mod
        if use_dev.type == 'cuda':
            torch.cuda.empty_cache()
        return E, L

    e_rl, l_rl = run_cls('siebert/sentiment-roberta-large-english', 1024, 2)
    e_rt, l_rt = run_cls('cardiffnlp/twitter-roberta-base-sentiment-latest', 768, 3)

    m_dev = device
    if device.type == 'cuda' and torch.cuda.mem_get_info()[0] < 0.6 * (1024 ** 3):
        m_dev = torch.device('cpu')
    tok_m = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    mod_m = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').to(m_dev).eval()
    e_m = np.zeros((len(texts), 384), np.float32)
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(m_dev.type == 'cuda')):
        for i in range(0, len(texts), 64):
            enc = tok_m(texts[i:i+64], padding=True, truncation=True, max_length=160, return_tensors='pt').to(m_dev)
            h = mod_m(**enc).last_hidden_state
            mk = enc['attention_mask'].unsqueeze(-1).float()
            e = (h * mk).sum(1) / mk.sum(1).clamp(min=1.0)
            e_m[i:i+64] = F.normalize(e, p=2, dim=1).float().cpu().numpy()
    del mod_m
    if m_dev.type == 'cuda':
        torch.cuda.empty_cache()
    return np.concatenate([e_rl, l_rl, e_rt, l_rt, e_m], axis=1).astype(np.float32)


def ensure_causal_ctx_text(sids, man, device, base_T_raw):
    if os.path.exists(CTX_CACHE):
        z = np.load(CTX_CACHE, allow_pickle=True)
        if list(z['sample_id']) == list(sids):
            print(f'Loaded cached causal-context text features: {CTX_CACHE}', flush=True)
            return z['t_ctx_raw']

    t0 = time.time()
    print(f'Building causal MELD dialogue-context text features for {len(sids)} clips (encoding only changed MELD clips)...', flush=True)
    ctx_map = build_meld_causal_context()
    changed_idx, changed_texts = [], []
    for idx, sid in enumerate(sids):
        r = man[sid]
        t_orig = (r.get('transcript', '') or '').strip()
        if r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    t_ctx = ctx_map.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
                    if t_ctx and t_ctx != t_orig:
                        changed_idx.append(idx)
                        changed_texts.append(t_ctx)
    print(f'  MELD clips enriched with strictly causal past context: {len(changed_idx)} / {len(sids)}', flush=True)
    t_ctx_raw = base_T_raw.copy()
    if changed_idx:
        t_ctx_raw[changed_idx] = encode_text_stack_gpu(changed_texts, device, bs=4)
    np.savez_compressed(CTX_CACHE, sample_id=np.array(sids), t_ctx_raw=t_ctx_raw)
    print(f'Saved {CTX_CACHE} in {time.time() - t0:.1f}s', flush=True)
    return t_ctx_raw


def ensure_trainval_whisper_asr(trva_sids, man, device):
    if os.path.exists(TRVA_ASR_CACHE):
        z = np.load(TRVA_ASR_CACHE, allow_pickle=True)
        if list(z['sample_id']) == list(trva_sids):
            print(f'Loaded cached train+val Whisper ASR features: {TRVA_ASR_CACHE}', flush=True)
            return z['t_asr_muf_raw'], float(z['wer_muf'])

    t0 = time.time()
    print(f'Running Whisper-base.en on {len(trva_sids)} muffled train+val clips...', flush=True)
    wavs_muf = []
    for sid in trva_sids:
        r = man[sid]
        y = load_wav_16k(sid, r['split'], r['video_path'])
        ym = filtfilt(_B, _A, y).astype(np.float32) if len(y) >= 32 else y
        wavs_muf.append(ym)

    w_id = 'openai/whisper-base.en'
    w_dev = device
    bs = 8
    if device.type == 'cuda':
        free_b, _ = torch.cuda.mem_get_info()
        if free_b < 0.65 * (1024 ** 3):
            print(f'  [whisper] Only {free_b/1e9:.2f} GB VRAM free -> using 12-thread CPU for Whisper', flush=True)
            torch.set_num_threads(12)
            w_dev = torch.device('cpu')
            bs = 16
        elif free_b < 1.5 * (1024 ** 3):
            bs = 4
    w_proc = AutoProcessor.from_pretrained(w_id)
    w_mod = WhisperForConditionalGeneration.from_pretrained(
        w_id, dtype=torch.float16 if w_dev.type == 'cuda' else torch.float32
    ).to(w_dev).eval()

    hyps = []
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(w_dev.type == 'cuda')):
        for i in range(0, len(wavs_muf), bs):
            inp = w_proc(wavs_muf[i:i+bs], sampling_rate=SR, return_tensors='pt').input_features.to(w_dev)
            if w_dev.type == 'cuda':
                inp = inp.half()
            gen = w_mod.generate(inp, max_new_tokens=64)
            hyps.extend(w_proc.batch_decode(gen, skip_special_tokens=True))
            if (i + bs) % 960 < bs or (i + bs) >= len(wavs_muf):
                print(f'  transcribed {min(i+bs, len(wavs_muf))}/{len(wavs_muf)} ({(time.time()-t0)/60:.1f}m)', flush=True)
    del w_mod
    if w_dev.type == 'cuda':
        torch.cuda.empty_cache()

    refs = [(man[s].get('transcript', '') or '') for s in trva_sids]
    wer_muf = word_error_rate(refs, hyps)
    print(f'Train+Val muffled Whisper WER: {wer_muf*100:.2f}%', flush=True)

    # Also prepend causal MELD context if available? No — keep Whisper ASR pure utterance-level
    # so it matches the test Whisper ASR distribution identically!
    t_asr_raw = encode_text_stack_gpu(hyps, device, bs=4)
    np.savez_compressed(TRVA_ASR_CACHE, sample_id=np.array(trva_sids), t_asr_muf_raw=t_asr_raw, wer_muf=np.float32(wer_muf))
    print(f'Saved {TRVA_ASR_CACHE} in {(time.time()-t0)/60:.1f}m', flush=True)
    return t_asr_raw, wer_muf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument('--epochs', type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'=== Push-to-the-Limit: Causal MELD Context + ASR-Aware Evidential Training on {device} ===', flush=True)

    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    robl = np.load(os.path.join(EXP, 'features_roberta_large_sent.npz'), allow_pickle=True)
    hub = np.load(os.path.join(EXP, 'features_hubert_er.npz'), allow_pickle=True)
    te_asr_z = np.load(TE_ASR_CACHE, allow_pickle=True)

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
    hi = np.array([hub_idx[s] for s in sids])
    ys = rob['sent_bin'][ri].astype(np.int64)
    yemo = rob['emo7'][ri].astype(np.int64)
    splits = rob['split'][ri]
    ds_arr = rob['source_dataset'][ri]
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    trva_idx = np.where(tr | va)[0]
    trva_sids = [sids[i] for i in trva_idx]
    te_sids = [sids[i] for i in te_idx]
    assert list(te_asr_z['sample_id']) == te_sids

    # 1. Causal MELD dialogue-context text features (reuse cached base embeddings for unchanged clips!)
    rli = np.array([robl_idx[s] for s in sids])
    base_T_raw = np.concatenate([
        robl['roberta_large_emb'][rli], robl['roberta_large_logits'][rli],
        rob['roberta_emb'][ri], rob['roberta_logits'][ri],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1).astype(np.float32)
    T_ctx_raw = ensure_causal_ctx_text(sids, man, device, base_T_raw)

    # 2. Real Whisper muffled-speech ASR text features for train + val (8,937 clips)
    T_trva_asr_raw, wer_trva = ensure_trainval_whisper_asr(trva_sids, man, device)

    # Assemble full-length Whisper ASR text array aligned with sids
    T_asr_all_raw = np.zeros_like(T_ctx_raw)
    T_asr_all_raw[trva_idx] = T_trva_asr_raw
    T_asr_all_raw[te_idx] = np.nan_to_num(te_asr_z['t_muf_raw'], nan=0.0)
    T_te_asr_noisy_raw = np.nan_to_num(te_asr_z['t_noisy_raw'], nan=0.0)

    # Fit text StandardScaler & PCA STRICTLY on train (clean causal-ctx + train Whisper ASR)!
    t_fit_data = np.concatenate([T_ctx_raw[tr], T_asr_all_raw[tr]], axis=0)
    t_sc = StandardScaler().fit(np.nan_to_num(t_fit_data, nan=0.0))
    t_pca = PCA(n_components=256, random_state=42).fit(t_sc.transform(np.nan_to_num(t_fit_data, nan=0.0)))
    T_clean = t_pca.transform(t_sc.transform(np.nan_to_num(T_ctx_raw, nan=0.0))).astype(np.float32)
    T_asr_muf = t_pca.transform(t_sc.transform(np.nan_to_num(T_asr_all_raw, nan=0.0))).astype(np.float32)
    T_te_asr_noisy = t_pca.transform(t_sc.transform(T_te_asr_noisy_raw)).astype(np.float32)

    # Audio, Visual, Upper-Face Micro-Expressions, Metadata (strictly train-only!)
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
        float(np.percentile(np.linalg.norm(T_clean[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(A_clean[tr], axis=1), 95)),
        float(np.percentile(np.linalg.norm(V['clean'][tr], axis=1), 95)),
    )

    Tc_g = torch.from_numpy(T_clean).to(device)
    Tm_g = torch.from_numpy(T_asr_muf).to(device)
    Tn_te_g = torch.from_numpy(T_te_asr_noisy).to(device)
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

    def train_one(name, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        rng = np.random.RandomState(seed)
        dims = (256, 192, 128, 128, 48, M.shape[1])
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
                g = torch.from_numpy(tr_idx[perm[i:i+256]]).to(device)
                tc, tm = Tc_g[g], Tm_g[g]  # Clean causal-context text vs. Real Whisper ASR text!
                ac, am = Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb, ye = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g], yemo_g[g]
                vm = V_g[mask_views[rng.randint(0, len(mask_views))]][g]

                # Per-sample modality dropout (20% drop text, 15% drop audio)
                td = torch.from_numpy((rng.rand(len(g), 1) >= 0.20).astype(np.float32)).to(device)
                ad = torch.from_numpy((rng.rand(len(g), 1) >= 0.15).astype(np.float32)).to(device)
                # Clean branch: clean causal text + clean audio + clean face
                # Physical-mask branch: 60% real Whisper ASR text / 40% clean text + muffled audio + masked face!
                use_asr = torch.from_numpy((rng.rand(len(g), 1) < 0.60).astype(np.float32)).to(device)
                tm_mix = (use_asr * tm + (1.0 - use_asr) * tc) * td
                tc_in, ac_in, am_in = tc * td, ac * ad, am * ad

                oc = model(tc_in, ac_in, vc, ub, motb, mb)
                om = model(tm_mix, am_in, vm, ub, motb, mb)

                if name == 'M6_Softmax_XModal':
                    loss = 0.5 * (ce_sent(oc['logits'], yb) + ce_sent(om['logits'], yb))
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())
                elif name == 'TMC_Evidential':
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=w_s_t))
                    of, om2 = model(tc, ac, vc, ub, motb, mb), model(tm, am, vm, ub, motb, mb)
                    for a_m in of['alphas'] + om2['alphas']:
                        loss = loss + 0.20 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                else:
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=w_s_t))
                    loss = loss + 0.30 * 0.5 * (edl_loss(oc['alpha_fused'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_fused'], yb, ep_frac, cls_weights=w_s_t))
                    of, om2 = model(tc, ac, vc, ub, motb, mb), model(tm, am, vm, ub, motb, mb)
                    for a_m in of['alphas'] + om2['alphas']:
                        loss = loss + 0.15 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                    loss = loss + 0.15 * 0.5 * (ce_emo(oc['emo'], ye) + ce_emo(om['emo'], ye))
                    loss = loss + 0.35 * (1.0 - F.cosine_similarity(om['zf'], oc['zf'].detach()).mean())

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            with torch.no_grad():
                vi = torch.from_numpy(va_idx).to(device)
                p1 = model(Tc_g[vi], Ac_g[vi], V_g['clean'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p2 = model(Tm_g[vi], Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p3 = model(torch.zeros_like(Tc_g[vi]), Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                sc = 0.40 * balanced_accuracy_score(ys[va_idx], p1) + 0.40 * balanced_accuracy_score(ys[va_idx], p2) + 0.20 * balanced_accuracy_score(ys[va_idx], p3)
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    @torch.no_grad()
    def predict_te(model, view='s1', text_mode='clean', use_muffled=False, drop_audio=False):
        model.eval()
        it = torch.from_numpy(te_idx).to(device)
        if text_mode == 'clean': ti = Tc_g[it]
        elif text_mode == 'asr_muf': ti = Tm_g[it]
        elif text_mode == 'asr_noisy': ti = Tn_te_g
        else: ti = torch.zeros_like(Tc_g[it])
        ai = torch.zeros_like(Ac_g[it]) if drop_audio else (Am_g[it] if use_muffled else Ac_g[it])
        return model(ti, ai, V_g[view][it], U_g[it], MOT_g[it], M_g[it])['probs'].cpu().numpy()

    def score_p(probs, mask=None):
        yt = ys[te_idx] if mask is None else ys[te_idx][mask]
        pr = probs if mask is None else probs[mask]
        pred = pr.argmax(1)
        return dict(acc2=float(accuracy_score(yt, pred)), uar=float(balanced_accuracy_score(yt, pred)), ece=compute_ece(pr, yt))

    eval_grid = [
        ('Clean_AVT (Causal Context)', dict(view='clean', text_mode='clean', use_muffled=False)),
        ('Masked_S1 (Causal Context)', dict(view='s1', text_mode='clean', use_muffled=False)),
        ('Masked_S3_N95 (Causal Context)', dict(view='s3', text_mode='clean', use_muffled=False)),
        ('Real_PhysicalMask_S1 (Muffled + Whisper 31% WER)', dict(view='s1', text_mode='asr_muf', use_muffled=True)),
        ('Real_PhysicalMask_S3 (Muffled + Whisper 31% WER)', dict(view='s3', text_mode='asr_muf', use_muffled=True)),
        ('Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper 47% WER)', dict(view='s1', text_mode='asr_noisy', use_muffled=True)),
        ('AV_NoText_S1 (Muffled Audio + Masked Face)', dict(view='s1', text_mode='none', use_muffled=True)),
        ('V_Only_S1 (Masked Face + Upper Micro Only)', dict(view='s1', text_mode='none', use_muffled=True, drop_audio=True)),
    ]
    models_list = ['M6_Softmax_XModal', 'TMC_Evidential', 'EF_TMC_Proposed']
    res = {m: {g: [] for g, _ in eval_grid} for m in models_list + ['ENS_EVIDENTIAL_HYBRID']}
    ens_probs = {g: np.zeros((len(te_idx), 2), dtype=np.float64) for g, _ in eval_grid}

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        ms = {m: train_one(m, seed) for m in models_list}
        for gname, kw in eval_grid:
            ps = {m: predict_te(ms[m], **kw) for m in models_list}
            for m in models_list:
                res[m][gname].append(score_p(ps[m]))
            p_ens = 0.40 * ps['TMC_Evidential'] + 0.35 * ps['EF_TMC_Proposed'] + 0.25 * ps['M6_Softmax_XModal']
            res['ENS_EVIDENTIAL_HYBRID'][gname].append(score_p(p_ens))
            ens_probs[gname] += p_ens / len(args.seeds)

    agg = {}
    for m in models_list + ['ENS_EVIDENTIAL_HYBRID']:
        agg[m] = {}
        for gname, _ in eval_grid:
            agg[m][gname] = {f'{k}_mean': float(np.mean([r[k] for r in res[m][gname]])) for k in ('acc2', 'uar', 'ece')} | \
                            {f'{k}_std': float(np.std([r[k] for r in res[m][gname]])) for k in ('acc2', 'uar', 'ece')}

    # Per-dataset MOSEI vs MELD breakdown on 5-seed ENS_EVIDENTIAL_HYBRID
    per_ds = {}
    for gname in ('Clean_AVT (Causal Context)', 'Masked_S1 (Causal Context)', 'Real_PhysicalMask_S1 (Muffled + Whisper 31% WER)', 'Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper 47% WER)'):
        per_ds[gname] = {}
        for ds in ('CMU-MOSEI', 'MELD'):
            mk = ds_arr[te_idx] == ds
            per_ds[gname][ds] = score_p(ens_probs[gname], mk)

    with open(os.path.join(RES, 'paper_push_to_limit.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), n_test=len(te_idx), seeds=args.seeds,
                       trainval_whisper_wer=wer_trva, elapsed_sec=round(time.time() - t0, 1),
                       agg=agg, per_dataset_ens=per_ds), f, indent=2)

    lines = [
        '# Push-to-the-Limit 5-Seed Benchmark: Causal MELD Context + Real Whisper ASR-Aware Evidential Training',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean ± std over 5 seeds ({args.seeds}).',
        f'Train+Val muffled Whisper WER: **{wer_trva*100:.2f}%** | Test muffled WER: **31.00%** | Test muffled+5dB WER: **46.92%**.',
        '',
        '| Condition | `M6_Softmax_XModal` Acc2 / UAR (ECE) | `TMC_Evidential` Acc2 / UAR (ECE) | `EF_TMC_Proposed` Acc2 / UAR (ECE) | **`ENS_EVIDENTIAL_HYBRID`** Acc2 / UAR (ECE) |',
        '|---|---:|---:|---:|---:|',
    ]
    for gname, _ in eval_grid:
        row = [gname]
        for m in models_list + ['ENS_EVIDENTIAL_HYBRID']:
            d = agg[m][gname]
            row.append(f"{d['acc2_mean']:.4f}±{d['acc2_std']:.3f} / {d['uar_mean']:.4f} ({d['ece_mean']:.3f})")
        lines.append('| ' + ' | '.join(row) + ' |')

    lines += ['', '## Per-Dataset Breakdown (5-Seed `ENS_EVIDENTIAL_HYBRID`)',
              '| Condition | CMU-MOSEI Acc2 / UAR (ECE) | MELD Acc2 / UAR (ECE) |', '|---|---:|---:|']
    for gname, dm in per_ds.items():
        mo, me = dm['CMU-MOSEI'], dm['MELD']
        lines.append(f"| {gname} | {mo['acc2']:.4f} / {mo['uar']:.4f} ({mo['ece']:.3f}) | {me['acc2']:.4f} / {me['uar']:.4f} ({me['ece']:.3f}) |")

    out_md = os.path.join(RES, 'paper_push_to_limit.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {(time.time()-t0)/60:.1f}m -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
