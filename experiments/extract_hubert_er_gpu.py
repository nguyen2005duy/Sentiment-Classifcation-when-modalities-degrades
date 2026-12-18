"""Extract emotion-finetuned HuBERT-large (superb/hubert-large-superb-er) audio embeddings
+ 4-class ER logits on RTX 4090 for all 12,063 sentiment-labeled near-frontal clips.

Also extracts a matched physical-mask MUFFLED audio view (Butterworth low-pass @ 3.2 kHz,
simulating surgical/N95 high-frequency attenuation) so we can train/test true multimodal
physical-mask robustness!

Saves: experiments/features_hubert_er.npz
"""
import os
import subprocess
import sys
import time

import numpy as np
from scipy.signal import butter, filtfilt
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
STREAMS = '/mnt/data/duy-nguyen/additional_data/kaggle_upload/streams'
sys.path.insert(0, os.path.join(PROJ, 'experiments'))
from extract_text_roberta_gpu import get_sentiment_manifest

OUT_NPZ = os.path.join(PROJ, 'experiments/features_hubert_er.npz')
MODEL_NAME = 'superb/hubert-large-superb-er'
SR = 16000
MAX_LEN = SR * 10  # 10 seconds max

# Precompute 4th-order Butterworth low-pass filter @ 3.2 kHz (physical mask muffling)
_B, _A = butter(4, 3200.0 / (0.5 * SR), btype='low')


def load_wav_16k(row):
    sid = row['sample_id']
    sp = row['split']
    # Try stream wavs first
    for sub in (sp, 'train', 'test', 'validation', 'val'):
        p = os.path.join(STREAMS, sub, sid + '.wav')
        if os.path.exists(p):
            try:
                import soundfile as sf
                y, sr = sf.read(p, dtype='float32')
                if y.ndim > 1:
                    y = y.mean(1)
                return y[:MAX_LEN]
            except Exception:
                pass
    # Fallback: decode directly from mp4 via ffmpeg pipe
    vp = row['video_path']
    if not os.path.isabs(vp):
        vp = os.path.join(ROOT, vp)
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


def muffle_mask_audio(y):
    if len(y) < 32:
        return y
    return filtfilt(_B, _A, y).astype(np.float32)


@torch.no_grad()
def encode_batch(audios, feat, model, device):
    inputs = feat(audios, sampling_rate=SR, return_tensors='pt', padding=True)
    vals = inputs['input_values'].to(device)
    attn = inputs.get('attention_mask')
    if attn is not None:
        attn = attn.to(device)
    with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
        out = model(input_values=vals, attention_mask=attn, output_hidden_states=True)
        h = out.hidden_states[-1].float()  # (B, T, 1024)
        mean_h = h.mean(dim=1).cpu().numpy()
        std_h = h.std(dim=1).cpu().numpy()
        logits = out.logits.float().cpu().numpy()
    return np.concatenate([mean_h, std_h], axis=1).astype(np.float32), logits.astype(np.float32)


def main():
    t0 = time.time()
    rows = get_sentiment_manifest()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Extracting {MODEL_NAME} (clean + muffled) for {len(rows)} clips on {device}...', flush=True)
    feat = AutoFeatureExtractor.from_pretrained(MODEL_NAME)
    model = AutoModelForAudioClassification.from_pretrained(MODEL_NAME).to(device).eval()

    N = len(rows)
    emb_clean = np.zeros((N, 2048), dtype=np.float32)
    log_clean = np.zeros((N, 4), dtype=np.float32)
    emb_muf = np.zeros((N, 2048), dtype=np.float32)
    log_muf = np.zeros((N, 4), dtype=np.float32)

    bs = 16
    for i in range(0, N, bs):
        batch = rows[i:i + bs]
        wavs = [load_wav_16k(r) for r in batch]
        mufs = [muffle_mask_audio(w) for w in wavs]
        ec, lc = encode_batch(wavs, feat, model, device)
        em, lm = encode_batch(mufs, feat, model, device)
        emb_clean[i:i + len(batch)] = ec
        log_clean[i:i + len(batch)] = lc
        emb_muf[i:i + len(batch)] = em
        log_muf[i:i + len(batch)] = lm
        if (i + bs) % 1024 == 0 or (i + bs) >= N:
            dt = time.time() - t0
            rate = min(i + bs, N) / max(dt, 1e-3)
            print(f'[{min(i + bs, N)}/{N}] {rate:.1f} clips/s | ETA {(N - min(i + bs, N))/max(rate,1e-3)/60:.1f}m', flush=True)

    np.savez_compressed(
        OUT_NPZ,
        sample_id=np.array([r['sample_id'] for r in rows]),
        hubert_clean=emb_clean,
        hubert_clean_logits=log_clean,
        hubert_muffled=emb_muf,
        hubert_muffled_logits=log_muf,
    )
    print(f'Saved {OUT_NPZ} in {(time.time() - t0)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
