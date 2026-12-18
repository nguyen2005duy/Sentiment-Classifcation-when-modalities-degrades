"""Extract RoBERTa-large sentiment embeddings + 2-class sentiment logits on RTX 4090
for all 12,063 sentiment-labeled near-frontal clips (MOSEI + MELD).

Model: siebert/sentiment-roberta-large-english (1024-d mean pooling + 2 logits).
Saves: experiments/features_roberta_large_sent.npz
"""
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
sys.path.insert(0, os.path.join(PROJ, 'experiments'))
from extract_text_roberta_gpu import get_sentiment_manifest

OUT_NPZ = os.path.join(PROJ, 'experiments/features_roberta_large_sent.npz')
MODEL_NAME = 'siebert/sentiment-roberta-large-english'


def main():
    t0 = time.time()
    rows = get_sentiment_manifest()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Extracting {MODEL_NAME} for {len(rows)} clips on {device}...', flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME).to(device).eval()

    texts = [r['transcript'] if r['transcript'].strip() else '[empty]' for r in rows]
    embs = np.zeros((len(rows), 1024), dtype=np.float32)
    logits_all = np.zeros((len(rows), 2), dtype=np.float32)

    bs = 64
    with torch.no_grad(), torch.amp.autocast('cuda', enabled=(device == 'cuda')):
        for i in range(0, len(rows), bs):
            enc = tok(texts[i:i + bs], padding=True, truncation=True, max_length=128, return_tensors='pt').to(device)
            out = model(**enc, output_hidden_states=True)
            h = out.hidden_states[-1]
            mask = enc['attention_mask'].unsqueeze(-1).float()
            mean_h = (h * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            embs[i:i + bs] = mean_h.float().cpu().numpy()
            logits_all[i:i + bs] = out.logits.float().cpu().numpy()

    np.savez_compressed(
        OUT_NPZ,
        sample_id=np.array([r['sample_id'] for r in rows]),
        roberta_large_emb=embs,
        roberta_large_logits=logits_all,
    )
    print(f'Saved {OUT_NPZ} in {time.time() - t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
