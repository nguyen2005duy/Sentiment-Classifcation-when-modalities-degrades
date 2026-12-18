"""Stronger sentiment features: MiniLM sentence embeddings + advanced audio descriptors.

Text: sentence-transformers/all-MiniLM-L6-v2 (384-d mean-pooled, normalized).
Audio: decoded from the stream package wav files (16 kHz mono) ->
  MFCC(40) stats + deltas, log-mel stats, pitch (pyin) stats, RMS, spectral contrast, chroma, ZCR.
Output: experiments/features_sent_deep/<sid>.npz {text_emb, audio_new}
"""
import argparse, csv, json, os, time
from multiprocessing import Pool

import numpy as np

TOKENIZER = None
MODEL = None
OUT = ''
TEXT_DIR = ''


def _init():
    global TOKENIZER, MODEL
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(2)
    name = 'sentence-transformers/all-MiniLM-L6-v2'
    TOKENIZER = AutoTokenizer.from_pretrained(name)
    MODEL = AutoModel.from_pretrained(name)
    MODEL.eval()


def _text_embed(texts):
    import torch
    if not texts:
        return np.zeros(384, np.float32)
    with torch.no_grad():
        enc = TOKENIZER(texts, padding=True, truncation=True, max_length=128, return_tensors='pt')
        out = MODEL(**enc).last_hidden_state
        mask = enc['attention_mask'].unsqueeze(-1).float()
        emb = (out * mask).sum(1) / mask.sum(1).clamp(min=1e-6)
        emb = torch.nn.functional.normalize(emb, dim=1)
    return emb.numpy().astype(np.float32)


def _audio_feats(wav_path):
    import librosa
    try:
        y, sr = librosa.load(wav_path, sr=16000, mono=True)
    except Exception:
        return np.zeros(320, np.float32)
    if y.size < 400:
        return np.zeros(320, np.float32)
    y = y[:4 * sr]
    feats = []
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    if mfcc.shape[1] >= 9:
        d1 = librosa.feature.delta(mfcc); d2 = librosa.feature.delta(mfcc, order=2)
    else:
        d1 = np.zeros_like(mfcc); d2 = np.zeros_like(mfcc)
    for M in (mfcc, d1, d2):
        feats += [M.mean(1), M.std(1)]
    mel = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_fft=400, hop_length=160, n_mels=40), ref=np.max)
    feats += [mel.mean(1), mel.std(1)]
    # fast pitch proxy (spectral centroid/rolloff) instead of slow pyin
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    roll = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    feats += [np.array([cent.mean(), cent.std(), roll.mean(), roll.std()])]
    rms = librosa.feature.rms(y=y)[0]
    feats += [np.array([rms.mean(), rms.std(), np.percentile(rms, 90)])]
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    feats += [np.array([zcr.mean(), zcr.std()])]
    return np.concatenate([np.asarray(f, np.float32).ravel() for f in feats])


def process(row):
    sid = row['sample_id']
    split = row['split']
    story = row['transcript'] or ''
    # audio from stream package
    wav = os.path.join(TEXT_DIR, split, sid + '.wav')
    rec = dict(sample_id=sid, has_audio=0, error='')
    audio = _audio_feats(wav) if os.path.exists(wav) else np.zeros(320, np.float32)
    rec['has_audio'] = int(os.path.exists(wav))
    try:
        text = _text_embed([story])[0]
        np.savez_compressed(os.path.join(OUT, sid + '.npz'), text_emb=text, audio_new=audio)
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
    return rec


def _worker(args):
    idx, rows, out_jsonl = args
    with open(out_jsonl, 'w', encoding='utf-8') as w:
        for r in rows:
            w.write(json.dumps(process(r)) + '\n')
        w.flush()
    return idx, len(rows)


def main():
    global OUT, TEXT_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--streams', required=True, help='dir with train/validation/test folders of wav files')
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    OUT = a.out; TEXT_DIR = a.streams
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(OUT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to extract:', len(rows), 'done:', len(done), flush=True)
    if not rows:
        print('extraction done', flush=True); return
    chunks = [rows[i::a.workers] for i in range(a.workers)]
    tasks = [(i, c, os.path.join(OUT, f'meta_{i:02d}.jsonl')) for i, c in enumerate(chunks) if c]
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        for idx, n in pool.imap_unordered(_worker, tasks):
            print(f'[w{idx}] {n} | {(time.time()-t0)/60:.1f} min', flush=True)
    print('extraction done', flush=True)


if __name__ == '__main__':
    main()
