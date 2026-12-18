"""Famous Foundation VLM Encoders Benchmark: CLIP (ViT-L/14) & SigLIP (Base)
on Masked-Face Sentiment (Clean, S1 Surgical, S3 N95, Dark Cloth, Upper-Face).

Evaluates BOTH:
  1. Zero-Shot Prompted Classification (V-only & V+T) using ensemble sentiment prompts
  2. Lightweight Masked-Adapted Linear/MLP Probe on frozen CLIP/SigLIP embeddings
     (strict train-only fitting on 7,660 train / 3,126 test clips)

Uses ~1 GB VRAM in FP16; reads already-cached 224x224 face crops from cache_sent_face_crops/.
"""
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
CROP_CACHE = os.path.join(EXP, 'cache_sent_face_crops')
sys.path.insert(0, EXP)

from extract_text_roberta_gpu import get_sentiment_manifest
from extract_micro_fer_gpu import _render_mask_on_crop

VIEWS = ['clean', 's1', 's3', 'dark', 'upper']

POS_PROMPTS = [
    'a photo of a happy smiling person with positive sentiment',
    'a photo of a cheerful pleased person showing joy in their eyes',
    'a photo of a warm friendly face expressing positive emotion',
]
NEG_PROMPTS = [
    'a photo of a sad angry frowning person with negative sentiment',
    'a photo of an upset frustrated person with furrowed eyebrows',
    'a photo of a tense displeased face expressing negative emotion',
]


def load_crop_views(sid, idx_seed):
    z = np.load(os.path.join(CROP_CACHE, f'{sid}.npz'), allow_pickle=True)
    jpegs, lms = z['jpegs'], z['lms']
    k = len(jpegs) // 2
    bgr = cv2.imdecode(np.frombuffer(jpegs[k], dtype=np.uint8), cv2.IMREAD_COLOR)
    lm = lms[k]
    rng = np.random.RandomState(idx_seed)
    up = cv2.resize(bgr[:122, :], (224, 224))
    out = {
        'clean': Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)),
        's1': Image.fromarray(cv2.cvtColor(_render_mask_on_crop(bgr, lm, 's1', rng), cv2.COLOR_BGR2RGB)),
        's3': Image.fromarray(cv2.cvtColor(_render_mask_on_crop(bgr, lm, 's3', rng), cv2.COLOR_BGR2RGB)),
        'dark': Image.fromarray(cv2.cvtColor(_render_mask_on_crop(bgr, lm, 'dark', rng), cv2.COLOR_BGR2RGB)),
        'upper': Image.fromarray(cv2.cvtColor(up, cv2.COLOR_BGR2RGB)),
    }
    return out


def _as_tensor(x):
    if isinstance(x, torch.Tensor):
        return x
    if hasattr(x, 'pooler_output') and x.pooler_output is not None:
        return x.pooler_output
    if hasattr(x, 'last_hidden_state'):
        return x.last_hidden_state[:, 0]
    return x[0]


@torch.no_grad()
def run_vlm_encoder(model_id, short_name, rows, device, bs=64):
    t0 = time.time()
    print(f'=== Running {short_name} ({model_id}) on {device} ===', flush=True)
    proc = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.float16 if device.type == 'cuda' else torch.float32).to(device).eval()

    # Encode zero-shot sentiment prompts
    def encode_texts(text_list):
        embs = []
        for i in range(0, len(text_list), bs):
            inp = proc(text=text_list[i:i+bs], padding=True, truncation=True, max_length=64, return_tensors='pt').to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                e = _as_tensor(model.get_text_features(**inp))
            embs.append(F.normalize(e.float(), dim=-1).cpu().numpy())
        return np.concatenate(embs, axis=0)

    pos_p = encode_texts(POS_PROMPTS).mean(0); pos_p /= np.linalg.norm(pos_p) + 1e-8
    neg_p = encode_texts(NEG_PROMPTS).mean(0); neg_p /= np.linalg.norm(neg_p) + 1e-8

    # Encode transcripts
    texts = [r['transcript'] if r['transcript'].strip() else 'neutral statement' for r in rows]
    text_embs = encode_texts(texts)

    # Encode image views (clean, s1, s3, dark, upper)
    N = len(rows)
    img_embs = {v: [] for v in VIEWS}
    for i in range(0, N, bs):
        batch = rows[i:i+bs]
        loaded = [load_crop_views(r['sample_id'], i + j + 17) for j, r in enumerate(batch)]
        for v in VIEWS:
            imgs = [d[v] for d in loaded]
            inp = proc(images=imgs, return_tensors='pt').to(device)
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                e = _as_tensor(model.get_image_features(**inp))
            img_embs[v].append(F.normalize(e.float(), dim=-1).cpu().numpy())
    img_embs = {v: np.concatenate(img_embs[v], axis=0) for v in VIEWS}
    del model
    torch.cuda.empty_cache()

    ys = np.array([r['sent_bin'] for r in rows], dtype=np.int64)
    splits = np.array([r['split'] for r in rows])
    tr, te = splits == 'train', splits == 'test'

    res = {'zero_shot_V': {}, 'zero_shot_VT': {}, 'adapted_V_mask_aug': {}, 'adapted_VT_mask_aug': {}}

    # 1. Zero-shot V-only & V+T (cosine similarity to positive vs negative prompt)
    t_score = (text_embs @ pos_p) - (text_embs @ neg_p)
    for v in VIEWS:
        v_score = (img_embs[v] @ pos_p) - (img_embs[v] @ neg_p)
        pred_v = (v_score[te] > 0).astype(np.int64)
        pred_vt = ((0.5 * v_score[te] + 0.5 * t_score[te]) > 0).astype(np.int64)
        res['zero_shot_V'][v] = dict(acc2=float(accuracy_score(ys[te], pred_v)), uar=float(balanced_accuracy_score(ys[te], pred_v)))
        res['zero_shot_VT'][v] = dict(acc2=float(accuracy_score(ys[te], pred_vt)), uar=float(balanced_accuracy_score(ys[te], pred_vt)))

    # 2. Adapted V-only (trained on clean + S1 + S3 + dark + upper) & Adapted V+T
    X_v_tr = np.concatenate([
        np.concatenate([img_embs[v][tr], img_embs['upper'][tr]], axis=1) for v in ('clean', 's1', 's3', 'dark')
    ], axis=0)
    y_v_tr = np.concatenate([ys[tr]] * 4, axis=0)
    sc_v = StandardScaler().fit(X_v_tr)
    clf_v = LogisticRegression(C=0.2, max_iter=500, class_weight='balanced').fit(sc_v.transform(X_v_tr), y_v_tr)

    X_vt_tr = np.concatenate([
        np.concatenate([text_embs[tr], img_embs[v][tr], img_embs['upper'][tr]], axis=1) for v in ('clean', 's1', 's3', 'dark')
    ], axis=0)
    sc_vt = StandardScaler().fit(X_vt_tr)
    clf_vt = LogisticRegression(C=0.2, max_iter=500, class_weight='balanced').fit(sc_vt.transform(X_vt_tr), y_v_tr)

    for v in ('clean', 's1', 's3', 'dark'):
        pv = clf_v.predict(sc_v.transform(np.concatenate([img_embs[v][te], img_embs['upper'][te]], axis=1)))
        pvt = clf_vt.predict(sc_vt.transform(np.concatenate([text_embs[te], img_embs[v][te], img_embs['upper'][te]], axis=1)))
        res['adapted_V_mask_aug'][v] = dict(acc2=float(accuracy_score(ys[te], pv)), uar=float(balanced_accuracy_score(ys[te], pv)))
        res['adapted_VT_mask_aug'][v] = dict(acc2=float(accuracy_score(ys[te], pvt)), uar=float(balanced_accuracy_score(ys[te], pvt)))

    print(f'{short_name} done in {time.time() - t0:.1f}s', flush=True)
    return res


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    rows = get_sentiment_manifest()
    rows = [r for r in rows if os.path.exists(os.path.join(CROP_CACHE, f"{r['sample_id']}.npz"))]
    print(f'Evaluating CLIP & SigLIP on {len(rows)} clips (test={sum(r["split"]=="test" for r in rows)})', flush=True)

    out = {}
    out['CLIP-ViT-L/14'] = run_vlm_encoder('openai/clip-vit-large-patch14', 'CLIP-ViT-L/14', rows, device, bs=32)
    out['SigLIP-Base'] = run_vlm_encoder('google/siglip-base-patch16-224', 'SigLIP-Base', rows, device, bs=32)

    with open(os.path.join(RES, 'vlm_clip_siglip.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    lines = [
        '# Famous Foundation VLM Encoders: CLIP (ViT-L/14) & SigLIP (Base) on Masked-Face Sentiment',
        '',
        f'Evaluated on {sum(r["split"]=="test" for r in rows)} held-out test clips (MOSEI + MELD).',
        '',
        '| Foundation Model | Mode | Clean Acc-2 (UAR) | S1 Surgical Acc-2 (UAR) | S3 N95 Acc-2 (UAR) | Dark Cloth Acc-2 (UAR) | Gap Clean→S1 |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]
    for mname, mres in out.items():
        for mode in ('zero_shot_V', 'zero_shot_VT', 'adapted_V_mask_aug', 'adapted_VT_mask_aug'):
            d = mres[mode]
            gap = d['clean']['acc2'] - d['s1']['acc2']
            lines.append(
                f"| {mname} | {mode} | {d['clean']['acc2']:.4f} ({d['clean']['uar']:.4f}) | "
                f"{d['s1']['acc2']:.4f} ({d['s1']['uar']:.4f}) | {d['s3']['acc2']:.4f} ({d['s3']['uar']:.4f}) | "
                f"{d['dark']['acc2']:.4f} ({d['dark']['uar']:.4f}) | {gap:+.4f} |"
            )
    out_md = os.path.join(RES, 'vlm_clip_siglip.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('Saved:', out_md, flush=True)


if __name__ == '__main__':
    main()
