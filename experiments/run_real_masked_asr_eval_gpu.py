"""Entry point for the simulated-mask sentiment benchmark and archived ASR helpers."""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time

import numpy as np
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
STREAMS = '/mnt/data/duy-nguyen/additional_data/kaggle_upload/streams'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
os.makedirs(RES, exist_ok=True)
sys.path.insert(0, EXP)

from train_evidential_noisy_multimodal_gpu import (
    EFTMCProposedNet,
    SoftmaxXModalNet,
    TMCEvidentialNet,
    compute_ece,
    edl_loss,
    fit_split,
    load_npz_dir,
)

SR = 16000
MAX_LEN = SR * 12
_B, _A = butter(4, 3200.0 / (0.5 * SR), btype='low')
ASR_CACHE = os.path.join(EXP, 'features_whisper_masked_asr_test.npz')
VIEWS = ['clean', 's1', 's3', 'dark']


def normalize_text(s):
    s = re.sub(r"[^a-z0-9'\s]", ' ', (s or '').lower())
    return re.sub(r'\s+', ' ', s).strip().split()


def word_error_rate(refs, hyps):
    errs, words = 0, 0
    for r, h in zip(refs, hyps):
        rw, hw = normalize_text(r), normalize_text(h)
        if not rw:
            continue
        words += len(rw)
        # Fast DP edit distance
        m, n = len(rw), len(hw)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[0]
            dp[0] = i
            for j in range(1, n + 1):
                cur = dp[j]
                cost = 0 if rw[i - 1] == hw[j - 1] else 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
        errs += dp[n]
    return float(errs / max(words, 1))


def load_wav_16k(sid, split, video_path):
    for sub in (split, 'test', 'train', 'validation', 'val'):
        p = os.path.join(STREAMS, sub, sid + '.wav')
        if os.path.exists(p):
            try:
                import soundfile as sf
                y, _ = sf.read(p, dtype='float32')
                if y.ndim > 1:
                    y = y.mean(1)
                return y[:MAX_LEN]
            except Exception:
                pass
    vp = video_path if os.path.isabs(video_path) else os.path.join(ROOT, video_path)
    cmd = ['ffmpeg', '-loglevel', 'error', '-threads', '1', '-i', vp,
           '-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-t', '12', 'pipe:1']
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        y = np.frombuffer(out, dtype=np.float32)
        if len(y) > 400:
            return y[:MAX_LEN]
    except Exception:
        pass
    return np.zeros(SR, dtype=np.float32)


def add_snr_noise(y, snr_db, rng):
    if len(y) < 32:
        return y
    sig_pow = float(np.mean(y ** 2)) + 1e-10
    noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    noise = rng.normal(0.0, np.sqrt(noise_pow), size=y.shape).astype(np.float32)
    return (y + noise).astype(np.float32)


def ensure_whisper_asr_test(te_sids, man, device):
    if os.path.exists(ASR_CACHE):
        z = np.load(ASR_CACHE, allow_pickle=True)
        if list(z['sample_id']) == list(te_sids):
            print(f'Loaded cached Whisper ASR test features from {ASR_CACHE}', flush=True)
            return z

    t0 = time.time()
    print(f'Running Whisper-base.en on {len(te_sids)} test clips (muffled + muffled_5dB)...', flush=True)
    wavs_muf, wavs_noisy = [], []
    rng = np.random.RandomState(42)
    for sid in te_sids:
        r = man[sid]
        y = load_wav_16k(sid, r['split'], r['video_path'])
        ym = filtfilt(_B, _A, y).astype(np.float32) if len(y) >= 32 else y
        yn = add_snr_noise(ym, 5.0, rng)
        wavs_muf.append(ym)
        wavs_noisy.append(yn)

    w_id = 'openai/whisper-base.en'
    w_proc = AutoProcessor.from_pretrained(w_id)
    w_mod = WhisperForConditionalGeneration.from_pretrained(
        w_id, dtype=torch.float16 if device.type == 'cuda' else torch.float32
    ).to(device).eval()

    def transcribe_all(wav_list, bs=32):
        hyps = []
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            for i in range(0, len(wav_list), bs):
                inp = w_proc(wav_list[i:i+bs], sampling_rate=SR, return_tensors='pt').input_features.to(device)
                if device.type == 'cuda':
                    inp = inp.half()
                gen = w_mod.generate(inp, max_new_tokens=64)
                hyps.extend(w_proc.batch_decode(gen, skip_special_tokens=True))
                if (i + bs) % 640 == 0 or (i + bs) >= len(wav_list):
                    print(f'  transcribed {min(i+bs, len(wav_list))}/{len(wav_list)} ({time.time()-t0:.0f}s)', flush=True)
        return hyps

    hyps_muf = transcribe_all(wavs_muf)
    hyps_noisy = transcribe_all(wavs_noisy)
    del w_mod
    torch.cuda.empty_cache()

    refs = [(man[s].get('transcript', '') or '') for s in te_sids]
    wer_muf = word_error_rate(refs, hyps_muf)
    wer_noisy = word_error_rate(refs, hyps_noisy)
    print(f'Real Whisper WER: muffled_mask={wer_muf:.4f} | muffled_mask_5dB={wer_noisy:.4f}', flush=True)

    # Re-encode ASR transcripts with RoBERTa-large + RoBERTa-twitter + MiniLM
    def encode_text_stack(text_list):
        texts = [t.strip() if t.strip() else '[empty]' for t in text_list]
        def run_cls(mid, dim, n_log):
            tok = AutoTokenizer.from_pretrained(mid)
            mod = AutoModelForSequenceClassification.from_pretrained(
                mid, dtype=torch.float16 if device.type == 'cuda' else torch.float32
            ).to(device).eval()
            E = np.zeros((len(texts), dim), np.float32)
            L = np.zeros((len(texts), n_log), np.float32)
            with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                for i in range(0, len(texts), 64):
                    enc = tok(texts[i:i+64], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
                    out = mod(**enc, output_hidden_states=True)
                    h = out.hidden_states[-1]
                    mk = enc['attention_mask'].unsqueeze(-1).float()
                    E[i:i+64] = ((h * mk).sum(1) / mk.sum(1).clamp(min=1.0)).float().cpu().numpy()
                    L[i:i+64] = out.logits.float().cpu().numpy()
            del mod; torch.cuda.empty_cache()
            return E, L

        e_rl, l_rl = run_cls('siebert/sentiment-roberta-large-english', 1024, 2)
        e_rt, l_rt = run_cls('cardiffnlp/twitter-roberta-base-sentiment-latest', 768, 3)

        tok_m = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
        mod_m = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').to(device).eval()
        e_m = np.zeros((len(texts), 384), np.float32)
        with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
            for i in range(0, len(texts), 128):
                enc = tok_m(texts[i:i+128], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
                h = mod_m(**enc).last_hidden_state
                mk = enc['attention_mask'].unsqueeze(-1).float()
                e = (h * mk).sum(1) / mk.sum(1).clamp(min=1.0)
                e_m[i:i+128] = F.normalize(e, p=2, dim=1).float().cpu().numpy()
        del mod_m; torch.cuda.empty_cache()
        return np.concatenate([e_rl, l_rl, e_rt, l_rt, e_m], axis=1).astype(np.float32)

    t_muf_raw = encode_text_stack(hyps_muf)
    t_noisy_raw = encode_text_stack(hyps_noisy)

    np.savez_compressed(
        ASR_CACHE,
        sample_id=np.array(te_sids),
        t_muf_raw=t_muf_raw,
        t_noisy_raw=t_noisy_raw,
        wer_muf=np.float32(wer_muf),
        wer_noisy=np.float32(wer_noisy),
        hyps_muf=np.array(hyps_muf, dtype=object),
        hyps_noisy=np.array(hyps_noisy, dtype=object),
    )
    print(f'Saved {ASR_CACHE} in {(time.time()-t0)/60:.1f}m', flush=True)
    return np.load(ASR_CACHE, allow_pickle=True)


def legacy_main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument('--epochs', type=int, default=40)
    args = ap.parse_args()

    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'5-Seed Final Paper Benchmark + Real Whisper Masked-Speech ASR on {device}', flush=True)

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
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(ROOT, 'metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(robl_idx) & set(hub_idx) & set(deep) & set(w2v) & set(micro))
    ri = np.array([rob_idx[s] for s in sids])
    rli = np.array([robl_idx[s] for s in sids])
    hi = np.array([hub_idx[s] for s in sids])
    ys = rob['sent_bin'][ri].astype(np.int64)
    yemo = rob['emo7'][ri].astype(np.int64)
    splits = rob['split'][ri]
    tr, va, te = splits == 'train', splits == 'validation', splits == 'test'
    tr_idx, va_idx, te_idx = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    te_sids = [sids[i] for i in te_idx]

    asr_z = ensure_whisper_asr_test(te_sids, man, device)
    wer_muf, wer_noisy = float(asr_z['wer_muf']), float(asr_z['wer_noisy'])

    # Strictly train-only scaling/PCA; transform BOTH clean text and real Whisper ASR test text with SAME transform!
    T_raw = np.concatenate([
        robl['roberta_large_emb'][rli], robl['roberta_large_logits'][rli],
        rob['roberta_emb'][ri], rob['roberta_logits'][ri],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1)
    t_sc = StandardScaler().fit(T_raw[tr])
    t_pca = PCA(n_components=256, random_state=42).fit(t_sc.transform(T_raw[tr]))
    T = t_pca.transform(t_sc.transform(T_raw)).astype(np.float32)
    T_te_asr_muf = t_pca.transform(t_sc.transform(np.nan_to_num(asr_z['t_muf_raw'], nan=0.0))).astype(np.float32)
    T_te_asr_noisy = t_pca.transform(t_sc.transform(np.nan_to_num(asr_z['t_noisy_raw'], nan=0.0))).astype(np.float32)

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
    T_asr_muf_g = torch.from_numpy(T_te_asr_muf).to(device)
    T_asr_noisy_g = torch.from_numpy(T_te_asr_noisy).to(device)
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

    @torch.no_grad()
    def predict_te(model, view='s1', text_mode='clean', use_muffled=False, drop_audio=False):
        model.eval()
        idx_t = torch.from_numpy(te_idx).to(device)
        if text_mode == 'clean':
            ti = T_g[idx_t]
        elif text_mode == 'asr_muf':
            ti = T_asr_muf_g
        elif text_mode == 'asr_noisy':
            ti = T_asr_noisy_g
        else:
            ti = torch.zeros_like(T_g[idx_t])
        ai = torch.zeros_like(Ac_g[idx_t]) if drop_audio else (Am_g[idx_t] if use_muffled else Ac_g[idx_t])
        out = model(ti, ai, V_g[view][idx_t], U_g[idx_t], MOT_g[idx_t], M_g[idx_t])
        return out['probs'].cpu().numpy()

    def score_p(probs):
        pred = probs.argmax(1)
        yt = ys[te_idx]
        return dict(acc2=float(accuracy_score(yt, pred)), uar=float(balanced_accuracy_score(yt, pred)), ece=compute_ece(probs, yt))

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
                tb, ac, am = T_g[g], Ac_g[g], Am_g[g]
                vc, ub, motb, mb, yb, ye = V_g['clean'][g], U_g[g], MOT_g[g], M_g[g], ys_g[g], yemo_g[g]
                vm = V_g[mask_views[rng.randint(0, len(mask_views))]][g]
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
                    of, om2 = model(tb, ac, vc, ub, motb, mb), model(tb, am, vm, ub, motb, mb)
                    for a_m in of['alphas'] + om2['alphas']:
                        loss = loss + 0.20 * edl_loss(a_m, yb, ep_frac, cls_weights=w_s_t)
                else:
                    loss = 0.5 * (edl_loss(oc['alpha_comb'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_comb'], yb, ep_frac, cls_weights=w_s_t))
                    loss = loss + 0.30 * 0.5 * (edl_loss(oc['alpha_fused'], yb, ep_frac, cls_weights=w_s_t) + edl_loss(om['alpha_fused'], yb, ep_frac, cls_weights=w_s_t))
                    of, om2 = model(tb, ac, vc, ub, motb, mb), model(tb, am, vm, ub, motb, mb)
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
                p1 = model(T_g[vi], Ac_g[vi], V_g['clean'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p2 = model(T_g[vi], Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                p3 = model(torch.zeros_like(T_g[vi]), Am_g[vi], V_g['s1'][vi], U_g[vi], MOT_g[vi], M_g[vi])['probs'].argmax(1).cpu().numpy()
                sc = 0.70 * 0.5 * (balanced_accuracy_score(ys[va_idx], p1) + balanced_accuracy_score(ys[va_idx], p2)) + 0.30 * balanced_accuracy_score(ys[va_idx], p3)
            if sc > best_val:
                best_val = sc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        return model

    eval_grid = [
        ('Clean_AVT (Oracle Text)', dict(view='clean', text_mode='clean', use_muffled=False)),
        ('Masked_S1 (Oracle Text)', dict(view='s1', text_mode='clean', use_muffled=False)),
        ('Masked_S3_N95 (Oracle Text)', dict(view='s3', text_mode='clean', use_muffled=False)),
        ('Real_PhysicalMask_S1 (Muffled + Whisper ASR)', dict(view='s1', text_mode='asr_muf', use_muffled=True)),
        ('Real_PhysicalMask_S3 (Muffled + Whisper ASR)', dict(view='s3', text_mode='asr_muf', use_muffled=True)),
        ('Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper ASR)', dict(view='s1', text_mode='asr_noisy', use_muffled=True)),
        ('AV_NoText_S1 (Muffled Audio + Masked Face)', dict(view='s1', text_mode='none', use_muffled=True)),
        ('V_Only_S1 (Masked Face + Upper Micro Only)', dict(view='s1', text_mode='none', use_muffled=True, drop_audio=True)),
    ]
    models_list = ['M6_Softmax_XModal', 'TMC_Evidential', 'EF_TMC_Proposed']
    res = {m: {g: [] for g, _ in eval_grid} for m in models_list + ['ENS_EVIDENTIAL_HYBRID']}

    for seed in args.seeds:
        print(f'=== Seed {seed} ===', flush=True)
        ms = {m: train_one(m, seed) for m in models_list}
        for gname, kw in eval_grid:
            ps = {m: predict_te(ms[m], **kw) for m in models_list}
            for m in models_list:
                res[m][gname].append(score_p(ps[m]))
            # Evidential-Hybrid Ensemble: 0.40 TMC_Evidential + 0.35 EF_TMC + 0.25 M6_Softmax
            p_ens = 0.40 * ps['TMC_Evidential'] + 0.35 * ps['EF_TMC_Proposed'] + 0.25 * ps['M6_Softmax_XModal']
            res['ENS_EVIDENTIAL_HYBRID'][gname].append(score_p(p_ens))

    agg = {}
    for m in models_list + ['ENS_EVIDENTIAL_HYBRID']:
        agg[m] = {}
        for gname, _ in eval_grid:
            agg[m][gname] = {
                f'{k}_mean': float(np.mean([r[k] for r in res[m][gname]])) for k in ('acc2', 'uar', 'ece')
            } | {
                f'{k}_std': float(np.std([r[k] for r in res[m][gname]])) for k in ('acc2', 'uar', 'ece')
            }

    with open(os.path.join(RES, 'paper_5seed_real_masked_asr.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(sids), n_test=len(te_idx), seeds=args.seeds,
                       whisper_wer_muffled=wer_muf, whisper_wer_muffled_5db=wer_noisy,
                       elapsed_sec=round(time.time() - t0, 1), agg=agg), f, indent=2)

    lines = [
        '# 5-Seed Final Paper Benchmark: Real Physical-Mask Conditions (Masked Face + Muffled Audio + Real Whisper ASR)',
        '',
        f'Clips: {len(sids)} (train {len(tr_idx)} / val {len(va_idx)} / test {len(te_idx)}). Mean ± std over 5 seeds ({args.seeds}).',
        f'Real Whisper (`openai/whisper-base.en`) WER on test speech: **Muffled Mask (3.2 kHz LPF) = {wer_muf*100:.2f}%** | **Muffled Mask + 5 dB Noise = {wer_noisy*100:.2f}%**.',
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

    out_md = os.path.join(RES, 'paper_5seed_real_masked_asr.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {(time.time()-t0)/60:.1f}m -> {out_md}', flush=True)


def main():
    if '--legacy' in sys.argv:
        sys.argv.remove('--legacy')
        print('Reproducing archived results with the original input protocol.', flush=True)
        return legacy_main()
    from run_submission_benchmark import main as submission_main

    return submission_main()


if __name__ == '__main__':
    main()
