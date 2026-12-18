"""Zero-Shot Vision-Language Model Benchmark: Qwen2.5-VL-3B-Instruct (4-bit NF4)
on Clean vs. Masked Faces (S1 Surgical, S3 N95) — both V-only and V+T Multimodal.

Evaluates on a stratified 300-clip test subset (150 MOSEI + 150 MELD, balanced pos/neg)
using ~2.5 GB VRAM via bitsandbytes 4-bit quantization.
Prompt explicitly instructs the VLM to inspect visible upper-face micro-expressions
(eyebrows, eyes, cheek squint) when a face mask occludes the lower face.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
CROP_CACHE = os.path.join(EXP, 'cache_sent_face_crops')
sys.path.insert(0, EXP)

from extract_text_roberta_gpu import get_sentiment_manifest
from extract_micro_fer_gpu import _render_mask_on_crop


def stratified_test_subset(rows, n_per_ds=150, seed=42):
    rng = np.random.RandomState(seed)
    te = [r for r in rows if r['split'] == 'test' and os.path.exists(os.path.join(CROP_CACHE, f"{r['sample_id']}.npz"))]
    chosen = []
    for ds in ('CMU-MOSEI', 'MELD'):
        pos = [r for r in te if r['source_dataset'] == ds and r['sent_bin'] == 1]
        neg = [r for r in te if r['source_dataset'] == ds and r['sent_bin'] == 0]
        rng.shuffle(pos); rng.shuffle(neg)
        k = n_per_ds // 2
        chosen.extend(pos[:k] + neg[:k])
    return chosen


def get_face_image(sid, view, seed):
    z = np.load(os.path.join(CROP_CACHE, f'{sid}.npz'), allow_pickle=True)
    jpegs, lms = z['jpegs'], z['lms']
    k = len(jpegs) // 2
    bgr = cv2.imdecode(np.frombuffer(jpegs[k], dtype=np.uint8), cv2.IMREAD_COLOR)
    if view != 'clean':
        bgr = _render_mask_on_crop(bgr, lms[k], view, np.random.RandomState(seed))
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-per-ds', type=int, default=150, help='Clips per dataset (default 150 -> 300 total)')
    args = ap.parse_args()

    t0 = time.time()
    model_id = 'Qwen/Qwen2.5-VL-3B-Instruct'
    print(f'Loading {model_id} in 4-bit NF4...', flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=196 * 28 * 28, max_pixels=256 * 28 * 28)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map='auto'
    ).eval()

    rows = stratified_test_subset(get_sentiment_manifest(), n_per_ds=args.n_per_ds)
    ys = np.array([r['sent_bin'] for r in rows], dtype=np.int64)
    print(f'Stratified test clips: {len(rows)} (pos={int(ys.sum())}, neg={int((ys==0).sum())})', flush=True)

    # Pre-resolve token IDs for "Positive" and "Negative" for fast, calibrated 1-step logit scoring!
    pos_id = proc.tokenizer.encode('Positive', add_special_tokens=False)[0]
    neg_id = proc.tokenizer.encode('Negative', add_special_tokens=False)[0]

    @torch.no_grad()
    def eval_condition(view, with_text):
        preds = []
        for idx, r in enumerate(rows):
            img = get_face_image(r['sample_id'], view, idx + 42)
            if with_text:
                tr = (r.get('transcript', '') or '').strip()[:240]
                prompt = (
                    f"Classify the speaker's overall sentiment as Positive or Negative. "
                    f"If the lower face is covered by a mask, focus closely on visible upper-face micro-expressions "
                    f"(eyebrow furrow, eye crinkle, gaze) together with the spoken text.\n"
                    f"Spoken text: \"{tr}\"\n"
                    f"Answer with a single word: Positive or Negative."
                )
            else:
                prompt = (
                    "Classify the person's facial sentiment as Positive or Negative. "
                    "If the lower face is covered by a mask, focus closely on visible upper-face micro-expressions "
                    "(eyebrow furrow, eye squint/crinkle, forehead tension).\n"
                    "Answer with a single word: Positive or Negative."
                )
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]}]
            text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors='pt').to(model.device)
            out = model(**inputs)
            last_logits = out.logits[0, -1, :]
            pred = 1 if last_logits[pos_id].item() >= last_logits[neg_id].item() else 0
            preds.append(pred)
            if (idx + 1) % 100 == 0:
                print(f'  [{view} | text={with_text}] {idx+1}/{len(rows)} ({time.time()-t0:.0f}s)', flush=True)
        preds = np.array(preds, dtype=np.int64)
        return dict(
            acc2=float(accuracy_score(ys, preds)),
            uar=float(balanced_accuracy_score(ys, preds)),
            mosei_acc2=float(accuracy_score(ys[:args.n_per_ds], preds[:args.n_per_ds])),
            meld_acc2=float(accuracy_score(ys[args.n_per_ds:], preds[args.n_per_ds:])),
        )

    results = {'V_only': {}, 'VT_multimodal': {}}
    for view in ('clean', 's1', 's3'):
        results['V_only'][view] = eval_condition(view, with_text=False)
        results['VT_multimodal'][view] = eval_condition(view, with_text=True)

    out_json = os.path.join(RES, 'vlm_qwen25vl_zeroshot.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(model=model_id, n_clips=len(rows), elapsed_sec=round(time.time() - t0, 1), results=results), f, indent=2)

    lines = [
        '# Zero-Shot Vision-Language Model Benchmark: Qwen2.5-VL-3B-Instruct (4-bit)',
        '',
        f'Stratified test set: {len(rows)} clips ({args.n_per_ds} CMU-MOSEI + {args.n_per_ds} MELD, balanced positive/negative).',
        '',
        '| VLM Mode | Clean Acc-2 (UAR) | S1 Surgical Acc-2 (UAR) | S3 N95 Acc-2 (UAR) | Gap Clean→S1 | S1 MOSEI / MELD Acc-2 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for mode in ('V_only', 'VT_multimodal'):
        d = results[mode]
        gap = d['clean']['acc2'] - d['s1']['acc2']
        lines.append(
            f"| Qwen2.5-VL-3B ({mode}) | {d['clean']['acc2']:.4f} ({d['clean']['uar']:.4f}) | "
            f"{d['s1']['acc2']:.4f} ({d['s1']['uar']:.4f}) | {d['s3']['acc2']:.4f} ({d['s3']['uar']:.4f}) | "
            f"{gap:+.4f} | {d['s1']['mosei_acc2']:.4f} / {d['s1']['meld_acc2']:.4f} |"
        )
    out_md = os.path.join(RES, 'vlm_qwen25vl_zeroshot.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {time.time() - t0:.1f}s -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
