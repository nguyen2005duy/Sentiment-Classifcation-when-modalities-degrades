"""Extract sentiment-domain RoBERTa embeddings + 3-class sentiment logits on RTX 4090
for all sentiment-labeled near-frontal clips (MOSEI + MELD).

Model: cardiffnlp/twitter-roberta-base-sentiment-latest (768-d CLS/mean + 3 logits).
Saves a single compressed npz archive for fast loading: experiments/features_roberta_sent.npz
"""
import csv
import os
import re
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
OUT_NPZ = os.path.join(PROJ, 'experiments/features_roberta_sent.npz')
MODEL_NAME = 'cardiffnlp/twitter-roberta-base-sentiment-latest'


def get_sentiment_manifest():
    man_path = os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv')
    man = {r['sample_id']: r for r in csv.DictReader(open(man_path, encoding='utf-8'))}

    mos_bin, mos_reg = {}, {}
    d = pd.read_pickle(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'))
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            sid_orig = str(i)
            mos_reg[sid_orig] = float(s)
            mos_bin[sid_orig] = 1 if s > 0 else (0 if s < 0 else None)

    mel_bin = {}
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw', fname)
        if not os.path.exists(fp):
            continue
        for _, r in pd.read_csv(fp).iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            yv = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if yv is not None:
                mel_bin[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = yv

    rows = []
    for sid in sorted(man):
        r = man[sid]
        yv, reg = None, np.nan
        if r['source_dataset'] == 'CMU-MOSEI':
            yv = mos_bin.get(r['original_sample_id'])
            reg = mos_reg.get(r['original_sample_id'], np.nan)
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    yv = mel_bin.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if yv is not None:
            rows.append(dict(
                sample_id=sid,
                source_dataset=r['source_dataset'],
                split=r['split'],
                video_path=r['video_path'],
                transcript=r.get('transcript', '') or '',
                sent_bin=int(yv),
                sent_reg=float(reg),
                emo7=int(r['canonical_label_id']),
            ))
    return rows


def main():
    t0 = time.time()
    rows = get_sentiment_manifest()
    print(f'Sentiment clips found: {len(rows)}', flush=True)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading {MODEL_NAME} on {device}...', flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    texts = [r['transcript'] if r['transcript'].strip() else '[empty]' for r in rows]
    embs = np.zeros((len(rows), 768), dtype=np.float32)
    logits_all = np.zeros((len(rows), 3), dtype=np.float32)

    bs = 128
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
        for i in range(0, len(rows), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[-1]  # (B, L, 768)
            mask = enc['attention_mask'].unsqueeze(-1).float()
            mean_h = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            embs[i:i + bs] = mean_h.float().cpu().numpy()
            logits_all[i:i + bs] = out.logits.float().cpu().numpy()

    sids = np.array([r['sample_id'] for r in rows])
    np.savez_compressed(
        OUT_NPZ,
        sample_id=sids,
        roberta_emb=embs,
        roberta_logits=logits_all,
        sent_bin=np.array([r['sent_bin'] for r in rows], dtype=np.int64),
        sent_reg=np.array([r['sent_reg'] for r in rows], dtype=np.float32),
        emo7=np.array([r['emo7'] for r in rows], dtype=np.int64),
        split=np.array([r['split'] for r in rows]),
        source_dataset=np.array([r['source_dataset'] for r in rows]),
    )
    print(f'Saved {OUT_NPZ} ({len(rows)} clips) in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
