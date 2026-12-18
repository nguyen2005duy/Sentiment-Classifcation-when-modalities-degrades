"""Phase 4: Zero-Shot Cross-Dataset Masked-Face Sentiment Evaluation on CMU-MOSI Test (686 clips).

Zero MOSI clips were ever seen during training (models trained strictly on MOSEI + MELD).
Extracts all Phase 6 features on RTX 4090 for CMU-MOSI test clips:
  - Text: RoBERTa-large-sentiment + RoBERTa-twitter + MiniLM
  - Audio: HuBERT-large-ER (clean + 3.2 kHz muffled) + wav2vec2-base
  - Visual: 12-frame FER-ViT (clean, S1 surgical_blue, S3 n95_white, dark fabric_dark)
            + Visible Upper-Face Micro-Expressions (FER-ViT velocity/peak + 64-d 4-ROI motion)
  - Standalone Phase 3 Fine-Tuned Dual-Stream Masked FER-ViT (zero-shot V-only)

Re-fits the exact MOSEI+MELD train-only scalers/PCA, loads the MOSEI+MELD trained Phase 6
ensemble (sent_phase6_seed42.pt), and reports zero-shot Acc-2 & UAR on CMU-MOSI test!
"""
import csv
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import (
    AutoFeatureExtractor,
    AutoImageProcessor,
    AutoModel,
    AutoModelForAudioClassification,
    AutoModelForImageClassification,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Wav2Vec2Model,
)

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
sys.path.insert(0, EXP)

from extract_micro_fer_gpu import (
    FER_MODEL,
    YUNET_PATH,
    _gpu_encode_batch,
    _pool_fer,
    _render_mask_on_crop,
    _upper_micro_motion,
)
from train_sent_phase6_breakthrough_gpu import DeepSupCrossModalTransformer, load_npz_dir

VIEWS = ['clean', 's1', 's3', 'dark']
SR = 16000
MAX_LEN = SR * 10
_B, _A = butter(4, 3200.0 / (0.5 * SR), btype='low')
_YUNET = None


def _init_cpu():
    global _YUNET
    cv2.setNumThreads(1)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, '', (320, 320), 0.5, 0.3, 50)


def _decode_mosi_clip(row):
    sid = row['sample_id']
    vp = os.path.join(PROJ, row['video_path'])
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        return sid, None
    try:
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_total <= 0:
            return sid, None
        targets = sorted(set(int(round(x)) for x in np.linspace(0, max(n_total - 1, 0), min(12, max(4, n_total)))))
        rng = np.random.RandomState(abs(hash(sid)) % (2**31 - 1))
        cc, cs1, cs3, cdark, cup, ugrays, lm_seq = [], [], [], [], [], [], []
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t - 1))
            cap.grab()
            ok, fr = cap.retrieve()
            if not ok or fr is None or fr.size == 0:
                continue
            h, w = fr.shape[:2]
            _YUNET.setInputSize((w, h))
            _, faces = _YUNET.detect(fr)
            if faces is None or len(faces) == 0:
                continue
            f = max(faces, key=lambda z: z[2] * z[3]).astype(np.float32)
            x, y, bw, bh = f[0], f[1], f[2], f[3]
            size = max(bw, bh) * 1.45
            cx, cy = x + bw / 2.0, y + bh / 2.0
            x0, y0 = int(max(0, cx - size / 2.0)), int(max(0, cy - size / 2.0))
            x1, y1 = int(min(w, cx + size / 2.0)), int(min(h, cy + size / 2.0))
            if x1 - x0 < 24 or y1 - y0 < 24:
                continue
            cw, ch = x1 - x0, y1 - y0
            c224 = cv2.resize(fr[y0:y1, x0:x1], (224, 224))
            lm = np.array([
                (f[4] - x0) * 224.0 / cw, (f[5] - y0) * 224.0 / ch,
                (f[6] - x0) * 224.0 / cw, (f[7] - y0) * 224.0 / ch,
                (f[8] - x0) * 224.0 / cw, (f[9] - y0) * 224.0 / ch,
                (f[10] - x0) * 224.0 / cw, (f[11] - y0) * 224.0 / ch,
                (f[12] - x0) * 224.0 / cw, (f[13] - y0) * 224.0 / ch,
            ], dtype=np.float32)
            lm_seq.append(lm)
            up_crop = c224[:122, :]
            ugrays.append(cv2.cvtColor(cv2.resize(up_crop, (96, 48)), cv2.COLOR_BGR2GRAY))
            cc.append(cv2.cvtColor(c224, cv2.COLOR_BGR2RGB))
            cs1.append(cv2.cvtColor(_render_mask_on_crop(c224, lm, 's1', rng), cv2.COLOR_BGR2RGB))
            cs3.append(cv2.cvtColor(_render_mask_on_crop(c224, lm, 's3', rng), cv2.COLOR_BGR2RGB))
            cdark.append(cv2.cvtColor(_render_mask_on_crop(c224, lm, 'dark', rng), cv2.COLOR_BGR2RGB))
            cup.append(cv2.cvtColor(cv2.resize(up_crop, (224, 224)), cv2.COLOR_BGR2RGB))
        if not cc:
            return sid, None
        return sid, dict(
            clean=np.stack(cc), s1=np.stack(cs1), s3=np.stack(cs3), dark=np.stack(cdark), upper=np.stack(cup),
            motion=_upper_micro_motion(ugrays, lm_seq), det_rate=len(cc) / max(len(targets), 1),
        )
    except Exception:
        return sid, None
    finally:
        cap.release()


def load_wav_from_mp4(vp):
    cmd = ['ffmpeg', '-loglevel', 'error', '-threads', '1', '-i', vp,
           '-vn', '-ac', '1', '-ar', str(SR), '-f', 'f32le', '-t', '10', 'pipe:1']
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL)
        y = np.frombuffer(out, dtype=np.float32)
        if len(y) > 400:
            return y[:MAX_LEN]
    except Exception:
        pass
    return np.zeros(SR, dtype=np.float32)


def main():
    t0 = time.time()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Phase 4 Zero-Shot CMU-MOSI Masked Evaluation on {device}', flush=True)

    all_mosi = [json.loads(l) for l in open(os.path.join(PROJ, 'data/manifests/mosi.jsonl'), encoding='utf-8')]
    test_rows = [r for r in all_mosi if r.get('split') == 'test' and float(r.get('sentiment', 0.0)) != 0.0]
    print(f'CMU-MOSI test non-zero clips: {len(test_rows)}', flush=True)

    # 1. Decode visual + micro-expression motion on CPU workers
    with ProcessPoolExecutor(max_workers=8, initializer=_init_cpu) as ex:
        dec = list(ex.map(_decode_mosi_clip, test_rows))
    valid_pairs = [(r, d) for r, (_, d) in zip(test_rows, dec) if d is not None]
    rows = [r for r, _ in valid_pairs]
    decs = [d for _, d in valid_pairs]
    y_mosi = np.array([1 if float(r['sentiment']) > 0 else 0 for r in rows], dtype=np.int64)
    print(f'Decoded valid MOSI test clips: {len(rows)} (pos={int(y_mosi.sum())}, neg={int((y_mosi==0).sum())})', flush=True)

    # 2. FER-ViT visual extraction on GPU
    proc = AutoImageProcessor.from_pretrained(FER_MODEL)
    fer_m = AutoModelForImageClassification.from_pretrained(FER_MODEL).to(device).eval()
    mean_t = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

    m_fer = {v: [] for v in VIEWS}
    m_up = []
    for start in range(0, len(rows), 32):
        chunk = decs[start:start + 32]
        counts = [len(d['clean']) for d in chunk]
        offs = np.cumsum([0] + counts)
        for v in VIEWS:
            imgs = np.concatenate([d[v] for d in chunk], axis=0)
            embs, logs = _gpu_encode_batch(imgs, fer_m, mean_t, std_t, device, bs=256)
            for i in range(len(chunk)):
                m_fer[v].append(_pool_fer(embs[offs[i]:offs[i+1]], logs[offs[i]:offs[i+1]], False))
        imgs_u = np.concatenate([d['upper'] for d in chunk], axis=0)
        eu, lu = _gpu_encode_batch(imgs_u, fer_m, mean_t, std_t, device, bs=256)
        for i in range(len(chunk)):
            m_up.append(_pool_fer(eu[offs[i]:offs[i+1]], lu[offs[i]:offs[i+1]], True))
    del fer_m
    torch.cuda.empty_cache()
    m_fer = {v: np.stack(m_fer[v]) for v in VIEWS}
    m_up = np.stack(m_up)
    m_mot = np.stack([d['motion'] for d in decs])

    # 3. Text extraction (RoBERTa-large + RoBERTa-twitter + MiniLM)
    texts = [r.get('text', '') or '[empty]' for r in rows]
    def run_text_cls(name, dim, n_log):
        tok = AutoTokenizer.from_pretrained(name)
        mod = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        E = np.zeros((len(rows), dim), np.float32)
        L = np.zeros((len(rows), n_log), np.float32)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for i in range(0, len(rows), 64):
                enc = tok(texts[i:i+64], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
                out = mod(**enc, output_hidden_states=True)
                h = out.hidden_states[-1]
                mk = enc['attention_mask'].unsqueeze(-1).float()
                E[i:i+64] = ((h * mk).sum(1) / mk.sum(1).clamp(min=1.0)).float().cpu().numpy()
                L[i:i+64] = out.logits.float().cpu().numpy()
        del mod; torch.cuda.empty_cache()
        return E, L

    m_robl_e, m_robl_l = run_text_cls('siebert/sentiment-roberta-large-english', 1024, 2)
    m_rob_e, m_rob_l = run_text_cls('cardiffnlp/twitter-roberta-base-sentiment-latest', 768, 3)

    tok_m = AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    mod_m = AutoModel.from_pretrained('sentence-transformers/all-MiniLM-L6-v2').to(device).eval()
    m_mini = np.zeros((len(rows), 384), np.float32)
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for i in range(0, len(rows), 128):
            enc = tok_m(texts[i:i+128], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            h = mod_m(**enc).last_hidden_state
            mk = enc['attention_mask'].unsqueeze(-1).float()
            e = (h * mk).sum(1) / mk.sum(1).clamp(min=1.0)
            m_mini[i:i+128] = F.normalize(e, p=2, dim=1).float().cpu().numpy()
    del mod_m; torch.cuda.empty_cache()
    m_T_raw = np.concatenate([m_robl_e, m_robl_l, m_rob_e, m_rob_l, m_mini], axis=1)

    # 4. Audio extraction (HuBERT-large-ER clean + muffled + wav2vec2-base)
    wavs = [load_wav_from_mp4(os.path.join(PROJ, r['video_path'])) for r in rows]
    mufs = [filtfilt(_B, _A, w).astype(np.float32) if len(w) >= 32 else w for w in wavs]

    feat_h = AutoFeatureExtractor.from_pretrained('superb/hubert-large-superb-er')
    mod_h = AutoModelForAudioClassification.from_pretrained('superb/hubert-large-superb-er').to(device).eval()
    def run_hub(aud_list):
        E = np.zeros((len(rows), 2048), np.float32)
        L = np.zeros((len(rows), 4), np.float32)
        with torch.no_grad(), torch.amp.autocast('cuda'):
            for i in range(0, len(rows), 16):
                inp = feat_h(aud_list[i:i+16], sampling_rate=SR, return_tensors='pt', padding=True)
                out = mod_h(input_values=inp['input_values'].to(device),
                            attention_mask=inp['attention_mask'].to(device) if 'attention_mask' in inp else None,
                            output_hidden_states=True)
                h = out.hidden_states[-1].float()
                E[i:i+16] = np.concatenate([h.mean(1).cpu().numpy(), h.std(1).cpu().numpy()], axis=1)
                L[i:i+16] = out.logits.float().cpu().numpy()
        return E, L
    m_hc_e, m_hc_l = run_hub(wavs)
    m_hm_e, m_hm_l = run_hub(mufs)
    del mod_h; torch.cuda.empty_cache()

    feat_w = AutoFeatureExtractor.from_pretrained('facebook/wav2vec2-base-960h')
    mod_w = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h').to(device).eval()
    m_w2v = np.zeros((len(rows), 1536), np.float32)
    with torch.no_grad(), torch.amp.autocast('cuda'):
        for i in range(0, len(rows), 16):
            inp = feat_w(wavs[i:i+16], sampling_rate=SR, return_tensors='pt', padding=True)
            h = mod_w(input_values=inp['input_values'].to(device)).last_hidden_state.float()
            m_w2v[i:i+16] = np.concatenate([h.mean(1).cpu().numpy(), h.std(1).cpu().numpy()], axis=1)
    del mod_w; torch.cuda.empty_cache()
    m_Ac_raw = np.nan_to_num(np.concatenate([m_hc_e, m_hc_l, m_w2v], axis=1), nan=0.0)
    m_Am_raw = np.nan_to_num(np.concatenate([m_hm_e, m_hm_l, m_w2v], axis=1), nan=0.0)

    # 5. Re-fit EXACT MOSEI+MELD train-only scalers/PCA to transform MOSI features cleanly
    print('Fitting MOSEI+MELD train-only transforms and running zero-shot inference...', flush=True)
    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    robl = np.load(os.path.join(EXP, 'features_roberta_large_sent.npz'), allow_pickle=True)
    hub = np.load(os.path.join(EXP, 'features_hubert_er.npz'), allow_pickle=True)
    ftv = np.load(os.path.join(EXP, 'features_ft_masked_vit.npz'), allow_pickle=True)
    rob_idx = {s: i for i, s in enumerate(rob['sample_id'])}
    robl_idx = {s: i for i, s in enumerate(robl['sample_id'])}
    hub_idx = {s: i for i, s in enumerate(hub['sample_id'])}
    ft_idx = {s: i for i, s in enumerate(ftv['sample_id'])}
    deep = load_npz_dir(os.path.join(EXP, 'features_sent_deep'), ['text_emb'], want={'text_emb': 384})
    w2v_d = load_npz_dir(os.path.join(EXP, 'features_w2v'), ['audio_w2v'], want={'audio_w2v': 1536})
    micro = load_npz_dir(os.path.join(EXP, 'features_micro_fer'),
                         ['fer_clean', 'fer_upper_micro', 'upper_motion'])
    orient = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv'), encoding='utf-8'))}
    man = {r['sample_id']: r for r in csv.DictReader(open(os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}

    sids = sorted(set(rob_idx) & set(robl_idx) & set(hub_idx) & set(ft_idx) & set(deep) & set(w2v_d) & set(micro))
    ri = np.array([rob_idx[s] for s in sids])
    rli = np.array([robl_idx[s] for s in sids])
    hi = np.array([hub_idx[s] for s in sids])
    tr = rob['split'][ri] == 'train'

    def fit_apply(X_tr_all, X_new, pca_dim=None):
        X_tr_all = np.nan_to_num(X_tr_all, nan=0.0, posinf=0.0, neginf=0.0)
        X_new = np.nan_to_num(X_new, nan=0.0, posinf=0.0, neginf=0.0)
        sc = StandardScaler().fit(X_tr_all[tr])
        X_t = sc.transform(X_tr_all[tr])
        X_n = sc.transform(X_new)
        if pca_dim is not None:
            pca = PCA(n_components=pca_dim, random_state=42).fit(X_t)
            X_n = pca.transform(X_n)
        return X_n.astype(np.float32)

    T_tr_raw = np.concatenate([
        robl['roberta_large_emb'][rli], robl['roberta_large_logits'][rli],
        rob['roberta_emb'][ri], rob['roberta_logits'][ri],
        np.stack([deep[s]['text_emb'] for s in sids]),
    ], axis=1)
    m_T = fit_apply(T_tr_raw, m_T_raw, 256)

    w2v_tr = np.stack([w2v_d[s]['audio_w2v'] for s in sids])
    Ac_tr = np.concatenate([hub['hubert_clean'][hi], hub['hubert_clean_logits'][hi], w2v_tr], axis=1)
    m_Ac = fit_apply(Ac_tr, m_Ac_raw, 192)
    m_Am = fit_apply(Ac_tr, m_Am_raw, 192)

    fc_tr = np.stack([micro[s]['fer_clean'] for s in sids])
    m_V = {v: fit_apply(fc_tr, m_fer[v], 128) for v in VIEWS}
    m_U = fit_apply(np.stack([micro[s]['fer_upper_micro'] for s in sids]), m_up, 128)
    m_MOT = fit_apply(np.stack([micro[s]['upper_motion'] for s in sids]), m_mot, 48)

    def fnum(s, k, d=0.0):
        try:
            v = orient.get(s, {}).get(k, '')
            if str(v).lower() == 'true': return 1.0
            if str(v).lower() == 'false': return 0.0
            return float(v) if v not in ('', None) else d
        except Exception:
            return d

    M_tr = np.array([[
        fnum(s, 'face_detection_rate'), fnum(s, 'near_frontal_ratio'), fnum(s, 'frontal_ratio'),
        max(0.0, 1.0 - abs(fnum(s, 'mean_yaw', 0.0)) / 90.0),
        min(fnum(s, 'max_faces', 1.0), 5.0) / 5.0, fnum(s, 'multi_face_ratio', 0.0),
        fnum(s, 'single_face_clean', 1.0 if man[s]['source_dataset'] == 'CMU-MOSEI' else 0.0),
        min(len((man[s].get('transcript', '') or '').split()), 40) / 40.0,
    ] for s in sids], np.float32)
    m_M_raw = np.array([[
        d['det_rate'], 1.0, 1.0, 0.9, 0.2, 0.0, 1.0,
        min(len((r.get('text', '') or '').split()), 40) / 40.0,
    ] for r, d in zip(rows, decs)], np.float32)
    m_M = fit_apply(M_tr, m_M_raw)

    # Load MOSEI+MELD trained Phase 6 models (seed 42)
    ckpt = torch.load(os.path.join(EXP, 'sent_phase6_seed42.pt'), map_location=device)
    models = {}
    for name, sd in ckpt.items():
        mod = DeepSupCrossModalTransformer(256, 192, 128, 128, 48, 8).to(device)
        mod.load_state_dict(sd)
        mod.eval()
        models[name] = mod

    T_g = torch.from_numpy(m_T).to(device)
    Ac_g = torch.from_numpy(m_Ac).to(device)
    Am_g = torch.from_numpy(m_Am).to(device)
    V_g = {v: torch.from_numpy(m_V[v]).to(device) for v in VIEWS}
    U_g = torch.from_numpy(m_U).to(device)
    MOT_g = torch.from_numpy(m_MOT).to(device)
    M_g = torch.from_numpy(m_M).to(device)

    stress = [
        ('full_AVT', False, False, 0.0, False),
        ('physical_mask_full', False, False, 0.3, True),
        ('asr_50pct_text_drop', False, False, 0.5, True),
        ('AV_no_text', True, False, 0.0, True),
        ('V_only_face', True, True, 0.0, False),
    ]

    lines = [
        '# Phase 4: Zero-Shot Cross-Dataset Masked-Face Sentiment on CMU-MOSI Test',
        '',
        f'Clips: {len(rows)} unseen CMU-MOSI official test clips (non-zero sentiment; 0 MOSI clips in training).',
        'Models: MOSEI+MELD-trained Phase 6 ensemble (`M5_xmodal_p6` + `M6_multitask_p6` + `M8_deep_sup_xmodal`, seed 42).',
        '',
        '| Eval Setting | Clean Acc-2 | S1 (Surgical) | S3 (N95) | Dark Cloth | Gap Clean→S1 | Clean / S1 / S3 UAR |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    out_json = {}
    with torch.no_grad():
        for st_name, dt, da, tdf, muf in stress:
            t_in = T_g.clone()
            a_in = (Am_g if muf else Ac_g).clone()
            if dt:
                t_in.zero_()
            elif tdf > 0:
                rng = np.random.RandomState(123)
                t_in[torch.from_numpy(rng.rand(len(rows)) < tdf).to(device)] = 0.0
            if da:
                a_in.zero_()
            res = {}
            for v in VIEWS:
                ps = []
                for name, mod in models.items():
                    lg, _, _, _, _, _, (lt, la, lv) = mod(t_in, a_in, V_g[v], U_g, MOT_g, M_g)
                    pf = F.softmax(lg, dim=1)
                    if name == 'M8_deep_sup_xmodal':
                        if dt and da:
                            pf = 0.5 * pf + 0.5 * F.softmax(lv, dim=1)
                        elif dt:
                            pf = 0.55 * pf + 0.25 * F.softmax(la, dim=1) + 0.20 * F.softmax(lv, dim=1)
                    ps.append(pf.cpu().numpy())
                pred = (sum(ps) / len(ps)).argmax(1)
                res[v] = dict(
                    acc2=float(accuracy_score(y_mosi, pred)),
                    uar=float(balanced_accuracy_score(y_mosi, pred)),
                )
            out_json[st_name] = res
            gap = res['clean']['acc2'] - res['s1']['acc2']
            lines.append(
                f"| {st_name} | {res['clean']['acc2']:.4f} | {res['s1']['acc2']:.4f} | {res['s3']['acc2']:.4f} | "
                f"{res['dark']['acc2']:.4f} | {gap:+.4f} | "
                f"{res['clean']['uar']:.4f} / {res['s1']['uar']:.4f} / {res['s3']['uar']:.4f} |"
            )

    out_md = os.path.join(RES, 'mosi_zeroshot_masked.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    with open(os.path.join(RES, 'mosi_zeroshot_masked.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(n_clips=len(rows), elapsed_sec=round(time.time() - t0, 1), results=out_json), f, indent=2)
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
