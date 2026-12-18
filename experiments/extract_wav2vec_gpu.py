"""GPU wav2vec2 audio embeddings for the near-frontal clips.

Runs on CUDA (RTX 4090) with modest memory; falls back to CPU if no GPU.
Reads the 16 kHz mono wavs from the stream package, computes
facebook/wav2vec2-base-960h mean+std pooled embeddings (768+768 = 1536-d),
saves one npz per clip.
"""
import argparse, csv, glob, json, os, time

import numpy as np
import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, Wav2Vec2Model

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
OUT = ''
STREAMS = ''
DEV = 'cpu'


def load_model():
    name = 'facebook/wav2vec2-base-960h'
    feat = AutoFeatureExtractor.from_pretrained(name)
    model = Wav2Vec2Model.from_pretrained(name)
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
    return feat, model


def main():
    global OUT, STREAMS, DEV
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--streams', required=True)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-seconds', type=float, default=8.0)
    a = ap.parse_args()
    OUT = a.out; STREAMS = a.streams
    os.makedirs(OUT, exist_ok=True)
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
    print('device:', DEV, torch.cuda.get_device_name(0) if DEV == 'cuda' else '', flush=True)
    feat, model = load_model()
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(OUT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to process:', len(rows), 'done:', len(done), flush=True)
    if not rows:
        print('extraction done', flush=True); return

    def wpath(sid, split):
        for sp in (split,):
            p = os.path.join(STREAMS, sp, sid + '.wav')
            if os.path.exists(p):
                return p
        for sp in ('train', 'validation', 'test'):
            p = os.path.join(STREAMS, sp, sid + '.wav')
            if os.path.exists(p):
                return p
        return None

    t0 = time.time(); n_done = 0
    B = a.batch
    for i in range(0, len(rows), B):
        batch = rows[i:i + B]
        audios, sids = [], []
        for r in batch:
            p = wpath(r['sample_id'], r['split'])
            if not p:
                continue
            try:
                y, sr = sf.read(p, dtype='float32')
            except Exception:
                continue
            if y.size < 400:
                continue
            y = y[:int(a.max_seconds * 16000)]
            audios.append(y); sids.append(r['sample_id'])
        if not audios:
            continue
        inputs = feat(audios, sampling_rate=16000, return_tensors='pt', padding=True, return_attention_mask=True)
        if DEV == 'cuda':
            inputs = {k: v.cuda() for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs).last_hidden_state  # B,T,768
        am = inputs['attention_mask']
        fm = model._get_feature_vector_attention_mask(out.shape[1], am)
        mask = fm.unsqueeze(-1).float()
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        var = ((out - mean.unsqueeze(1)) ** 2 * mask).sum(1) / mask.sum(1).clamp(min=1)
        std = var.sqrt()
        emb = torch.cat([mean, std], 1).cpu().numpy().astype(np.float32)
        for sid, e in zip(sids, emb):
            np.savez_compressed(os.path.join(OUT, sid + '.npz'), audio_w2v=e)
            n_done += 1
        if (i // B) % 50 == 0:
            el = time.time() - t0
            print(f'[{n_done}/{len(rows)}] {el/60:.1f} min | {n_done/max(el,1):.1f} clips/s', flush=True)
    # meta
    with open(os.path.join(OUT, 'meta.json'), 'w') as f:
        json.dump(dict(n=n_done, device=DEV, model='facebook/wav2vec2-base-960h'), f)
    print('extraction done', flush=True)


if __name__ == '__main__':
    main()
