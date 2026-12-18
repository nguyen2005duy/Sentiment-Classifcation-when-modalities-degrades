"""Fast 4-bit QLoRA Fine-Tuning of Qwen2.5-VL-3B-Instruct on Masked-Face Sentiment
(clean + S1 surgical + S3 N95 + dark cloth faces + transcripts, with modality dropout).

Evaluates on the EXACT same stratified 300-clip test subset (150 MOSEI + 150 MELD) as
eval_qwen25vl_zeroshot_gpu.py so Zero-Shot vs. QLoRA Fine-Tuned Qwen2.5-VL are 100% paired!
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from sklearn.metrics import accuracy_score, balanced_accuracy_score
import torch
import torch.nn.functional as F
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
EXP = os.path.join(PROJ, 'experiments')
RES = os.path.join(EXP, 'results')
CROP_CACHE = os.path.join(EXP, 'cache_sent_face_crops')
sys.path.insert(0, EXP)

from extract_text_roberta_gpu import get_sentiment_manifest
from eval_qwen25vl_zeroshot_gpu import get_face_image, stratified_test_subset


def build_prompt(transcript, with_text):
    if with_text:
        tr = (transcript or '').strip()[:240]
        return (
            f"Classify the speaker's overall sentiment as Positive or Negative. "
            f"If the lower face is covered by a mask, focus closely on visible upper-face micro-expressions "
            f"(eyebrow furrow, eye crinkle, gaze) together with the spoken text.\n"
            f"Spoken text: \"{tr}\"\n"
            f"Answer with a single word: Positive or Negative."
        )
    return (
        "Classify the person's facial sentiment as Positive or Negative. "
        "If the lower face is covered by a mask, focus closely on visible upper-face micro-expressions "
        "(eyebrow furrow, eye squint/crinkle, forehead tension).\n"
        "Answer with a single word: Positive or Negative."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-samples', type=int, default=1600, help='Balanced train samples per epoch')
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--grad-accum', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--n-per-ds', type=int, default=150)
    args = ap.parse_args()

    t0 = time.time()
    model_id = 'Qwen/Qwen2.5-VL-3B-Instruct'
    print(f'Loading {model_id} in 4-bit NF4 for QLoRA fine-tuning...', flush=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
    )
    proc = AutoProcessor.from_pretrained(model_id, min_pixels=196 * 28 * 28, max_pixels=256 * 28 * 28)
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, quantization_config=bnb_cfg, device_map='auto'
    )
    base = prepare_model_for_kbit_training(base, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(base, lora_cfg)
    model.print_trainable_parameters()

    all_rows = get_sentiment_manifest()
    tr_all = [r for r in all_rows if r['split'] == 'train' and os.path.exists(os.path.join(CROP_CACHE, f"{r['sample_id']}.npz"))]
    te_rows = stratified_test_subset(all_rows, n_per_ds=args.n_per_ds)
    ys_te = np.array([r['sent_bin'] for r in te_rows], dtype=np.int64)

    # Balanced train subset (50% pos / 50% neg)
    rng = np.random.RandomState(42)
    pos_tr = [r for r in tr_all if r['sent_bin'] == 1]
    neg_tr = [r for r in tr_all if r['sent_bin'] == 0]
    rng.shuffle(pos_tr); rng.shuffle(neg_tr)
    half = min(args.train_samples // 2, len(pos_tr), len(neg_tr))
    tr_rows = pos_tr[:half] + neg_tr[:half]
    rng.shuffle(tr_rows)
    print(f'QLoRA train clips: {len(tr_rows)} (balanced) | eval clips: {len(te_rows)}', flush=True)

    pos_id = proc.tokenizer.encode('Positive', add_special_tokens=False)[0]
    neg_id = proc.tokenizer.encode('Negative', add_special_tokens=False)[0]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)

    # Fast 1-step classification QLoRA training directly on the [Negative, Positive] next-token logits!
    # Mixes clean (25%), S1 (35%), S3 (25%), dark (15%) AND 35% V-only (modality dropout) + 65% V+T!
    model.train()
    opt.zero_grad()
    running_loss = 0.0
    step = 0
    for ep in range(1, args.epochs + 1):
        rng.shuffle(tr_rows)
        for idx, r in enumerate(tr_rows):
            view = rng.choice(['clean', 's1', 's3', 'dark'], p=[0.25, 0.35, 0.25, 0.15])
            with_text = bool(rng.rand() >= 0.35)
            img = get_face_image(r['sample_id'], view, idx + ep * 10000)
            prompt = build_prompt(r.get('transcript', ''), with_text)
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]}]
            text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors='pt').to(model.device)

            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(**inputs)
                last_logits = out.logits[0, -1, :]
                cls_logits = torch.stack([last_logits[neg_id], last_logits[pos_id]]).unsqueeze(0)
                target = torch.tensor([r['sent_bin']], dtype=torch.long, device=model.device)
                loss = F.cross_entropy(cls_logits, target) / args.grad_accum

            loss.backward()
            running_loss += loss.item() * args.grad_accum
            step += 1
            if step % args.grad_accum == 0 or (idx + 1) == len(tr_rows):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

            if (idx + 1) % 200 == 0 or (idx + 1) == len(tr_rows):
                print(f'Ep {ep} [{idx+1}/{len(tr_rows)}] avg_loss={running_loss/200:.4f} ({(time.time()-t0)/60:.1f}m)', flush=True)
                running_loss = 0.0

    # Save LoRA adapter weights
    adapter_dir = os.path.join(EXP, 'qwen25vl_3b_masked_lora')
    model.save_pretrained(adapter_dir)
    print(f'Saved LoRA adapter -> {adapter_dir}', flush=True)

    # Evaluate on exact same 300-clip stratified test set as Zero-Shot Qwen2.5-VL
    model.eval()
    @torch.no_grad()
    def eval_cond(view, with_text):
        preds = []
        for idx, r in enumerate(te_rows):
            img = get_face_image(r['sample_id'], view, idx + 42)
            prompt = build_prompt(r.get('transcript', ''), with_text)
            messages = [{'role': 'user', 'content': [{'type': 'image', 'image': img}, {'type': 'text', 'text': prompt}]}]
            text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = proc(text=[text], images=[img], return_tensors='pt').to(model.device)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                out = model(**inputs)
            last_logits = out.logits[0, -1, :]
            preds.append(1 if last_logits[pos_id].item() >= last_logits[neg_id].item() else 0)
        preds = np.array(preds, dtype=np.int64)
        return dict(
            acc2=float(accuracy_score(ys_te, preds)),
            uar=float(balanced_accuracy_score(ys_te, preds)),
            mosei_acc2=float(accuracy_score(ys_te[:args.n_per_ds], preds[:args.n_per_ds])),
            meld_acc2=float(accuracy_score(ys_te[args.n_per_ds:], preds[args.n_per_ds:])),
        )

    results = {'V_only': {}, 'VT_multimodal': {}}
    for view in ('clean', 's1', 's3'):
        results['V_only'][view] = eval_cond(view, False)
        results['VT_multimodal'][view] = eval_cond(view, True)
        print(f'Eval [{view}] V_only={results["V_only"][view]["acc2"]:.4f} | V+T={results["VT_multimodal"][view]["acc2"]:.4f}', flush=True)

    out_json = os.path.join(RES, 'vlm_qwen25vl_qlora.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(dict(model=model_id, train_samples=len(tr_rows), eval_clips=len(te_rows),
                       elapsed_sec=round(time.time() - t0, 1), results=results), f, indent=2)

    lines = [
        '# QLoRA Fine-Tuned Vision-Language Model: Qwen2.5-VL-3B-Instruct (4-bit LoRA)',
        '',
        f'Fine-tuned on {len(tr_rows)} balanced masked+clean clips (35% V-only modality dropout + 65% V+T).',
        f'Evaluated on the exact same {len(te_rows)} stratified test clips ({args.n_per_ds} MOSEI + {args.n_per_ds} MELD).',
        '',
        '| VLM Mode | Clean Acc-2 (UAR) | S1 Surgical Acc-2 (UAR) | S3 N95 Acc-2 (UAR) | Gap Clean→S1 | S1 MOSEI / MELD Acc-2 |',
        '|---|---:|---:|---:|---:|---:|',
    ]
    for mode in ('V_only', 'VT_multimodal'):
        d = results[mode]
        gap = d['clean']['acc2'] - d['s1']['acc2']
        lines.append(
            f"| Qwen2.5-VL-3B-QLoRA ({mode}) | {d['clean']['acc2']:.4f} ({d['clean']['uar']:.4f}) | "
            f"{d['s1']['acc2']:.4f} ({d['s1']['uar']:.4f}) | {d['s3']['acc2']:.4f} ({d['s3']['uar']:.4f}) | "
            f"{gap:+.4f} | {d['s1']['mosei_acc2']:.4f} / {d['s1']['meld_acc2']:.4f} |"
        )
    out_md = os.path.join(RES, 'vlm_qwen25vl_qlora.md')
    with open(out_md, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'Done in {(time.time() - t0)/60:.1f}m -> {out_md}', flush=True)


if __name__ == '__main__':
    main()
