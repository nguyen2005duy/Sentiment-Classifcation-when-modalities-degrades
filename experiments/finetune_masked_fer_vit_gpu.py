"""Phase 3: End-to-End GPU Fine-Tuning of FER-ViT (trpakov/vit-face-expression)
on Synthesized Masked Faces (S1/S3/dark) + Visible Upper-Face Crops for Sentiment.

Why: Frozen ImageNet / FER2013 backbones were never trained to read sentiment from
masked faces or upper-face eye/brow regions. Here we:
1. Sample 3 key face frames per clip (start/mid/end) for all sentiment clips (~12k clips),
   cache compact 224x224 JPEG crops to disk once (~300 MB) for blazing-fast GPU epochs.
2. Unfreeze the top 4 transformer blocks of trpakov/vit-face-expression.
3. Train a Dual-Stream Masked-Sentiment ViT (full masked face + visible upper-face crop)
   using paired clean/masked cosine alignment + binary sentiment + 7-class emotion aux loss!
4. Export fine-tuned visual embeddings (clean, S1, S3, dark, upper) to
   experiments/features_ft_masked_vit.npz and evaluate standalone V-only Acc-2 / UAR.
"""
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoImageProcessor, AutoModelForImageClassification

import sys
PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
sys.path.insert(0, os.path.join(PROJ, 'experiments'))
from extract_text_roberta_gpu import get_sentiment_manifest
from extract_micro_fer_gpu import _render_mask_on_crop, YUNET_PATH, FER_MODEL

CROP_CACHE = os.path.join(PROJ, 'experiments/cache_sent_face_crops')
OUT_NPZ = os.path.join(PROJ, 'experiments/features_ft_masked_vit.npz')
OUT_MD = os.path.join(PROJ, 'experiments/results/ft_masked_vit_vonly.md')
_YUNET = None


def _init_cpu():
    global _YUNET
    cv2.setNumThreads(1)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, '', (320, 320), 0.5, 0.3, 50)


def _extract_3crops(row):
    sid = row['sample_id']
    out_p = os.path.join(CROP_CACHE, f'{sid}.npz')
    if os.path.exists(out_p):
        return sid, 1
    vp = row['video_path']
    if not os.path.isabs(vp):
        vp = os.path.join(ROOT, vp)
    cap = cv2.VideoCapture(vp)
    if not cap.isOpened():
        return sid, 0
    try:
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_total <= 0:
            return sid, 0
        targets = sorted(set(int(round(x)) for x in np.linspace(0, max(n_total - 1, 0), min(5, n_total))))
        crops, lms = [], []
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
            c224 = cv2.resize(fr[y0:y1, x0:x1], (224, 224))
            cw, ch = x1 - x0, y1 - y0
            lm = np.array([
                (f[4] - x0) * 224.0 / cw, (f[5] - y0) * 224.0 / ch,
                (f[6] - x0) * 224.0 / cw, (f[7] - y0) * 224.0 / ch,
                (f[8] - x0) * 224.0 / cw, (f[9] - y0) * 224.0 / ch,
                (f[10] - x0) * 224.0 / cw, (f[11] - y0) * 224.0 / ch,
                (f[12] - x0) * 224.0 / cw, (f[13] - y0) * 224.0 / ch,
            ], dtype=np.float32)
            # Encode JPEG bytes for compact disk storage
            ok_e, buf = cv2.imencode('.jpg', c224, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok_e:
                crops.append(buf.tobytes())
                lms.append(lm)
            if len(crops) >= 3:
                break
        if not crops:
            return sid, 0
        np.savez(out_p, jpegs=np.array(crops, dtype=object), lms=np.stack(lms))
        return sid, 1
    except Exception:
        return sid, 0
    finally:
        cap.release()


class MaskedFaceDataset(Dataset):
    def __init__(self, rows, mean, std, train=True, fixed_view='clean'):
        self.rows = rows
        self.mean = np.array(mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.array(std, dtype=np.float32).reshape(3, 1, 1)
        self.train = train
        self.fixed_view = fixed_view

    def __len__(self):
        return len(self.rows)

    def _norm(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = np.transpose(rgb, (2, 0, 1))
        return (x - self.mean) / self.std

    def __getitem__(self, idx):
        r = self.rows[idx]
        z = np.load(os.path.join(CROP_CACHE, f"{r['sample_id']}.npz"), allow_pickle=True)
        jpegs = z['jpegs']
        lms = z['lms']
        k = np.random.randint(0, len(jpegs)) if self.train else (len(jpegs) // 2)
        buf = np.frombuffer(jpegs[k], dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        lm = lms[k]
        if self.train and np.random.rand() < 0.5:
            bgr = cv2.flip(bgr, 1)
            lm = lm.copy()
            lm[0::2] = 224.0 - lm[0::2]
            lm[0], lm[2] = lm[2], lm[0]
            lm[1], lm[3] = lm[3], lm[1]

        up = cv2.resize(bgr[:122, :], (224, 224))
        rng = np.random.RandomState((idx + 17) if not self.train else np.random.randint(0, 10**6))

        if self.train:
            style = ['s1', 's3', 'dark'][np.random.randint(0, 3)]
            masked = _render_mask_on_crop(bgr, lm, style, rng)
            return (
                torch.from_numpy(self._norm(bgr)),
                torch.from_numpy(self._norm(masked)),
                torch.from_numpy(self._norm(up)),
                torch.tensor(r['sent_bin'], dtype=torch.long),
                torch.tensor(r['emo7'], dtype=torch.long),
            )
        else:
            if self.fixed_view == 'clean':
                view_img = bgr
            else:
                view_img = _render_mask_on_crop(bgr, lm, self.fixed_view, rng)
            return (
                torch.from_numpy(self._norm(view_img)),
                torch.from_numpy(self._norm(up)),
                torch.tensor(r['sent_bin'], dtype=torch.long),
            )


class DualStreamMaskedViT(nn.Module):
    def __init__(self, base_vit):
        super().__init__()
        self.vit = base_vit.vit
        # Freeze all except last 4 transformer layers + layernorm
        for p in self.vit.parameters():
            p.requires_grad = False
        blocks = self.vit.layers if hasattr(self.vit, 'layers') else self.vit.encoder.layer
        for layer in blocks[-4:]:
            for p in layer.parameters():
                p.requires_grad = True
        for p in self.vit.layernorm.parameters():
            p.requires_grad = True

        self.fuse = nn.Sequential(
            nn.Linear(768 * 2, 512), nn.LayerNorm(512), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(512, 256), nn.LayerNorm(256), nn.GELU(),
        )
        self.head_sent = nn.Linear(256, 2)
        self.head_emo = nn.Linear(256, 7)

    def encode_img(self, x):
        return self.vit(pixel_values=x).last_hidden_state[:, 0, :]

    def forward(self, x_face, x_up):
        zf = self.encode_img(x_face)
        zu = self.encode_img(x_up)
        h = self.fuse(torch.cat([zf, zu], dim=1))
        return self.head_sent(h), self.head_emo(h), h, zf, zu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(CROP_CACHE, exist_ok=True)
    rows = get_sentiment_manifest()
    print(f'Caching 3 face crops/clip for {len(rows)} sentiment clips...', flush=True)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_cpu) as ex:
        res = list(ex.map(_extract_3crops, rows))
    ok_ids = {sid for sid, ok in res if ok == 1}
    rows = [r for r in rows if r['sample_id'] in ok_ids]
    print(f'Cached valid clips: {len(rows)} in {(time.time() - t0)/60:.1f}m', flush=True)

    tr_rows = [r for r in rows if r['split'] == 'train']
    va_rows = [r for r in rows if r['split'] == 'validation']
    te_rows = [r for r in rows if r['split'] == 'test']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    proc = AutoImageProcessor.from_pretrained(FER_MODEL)
    base = AutoModelForImageClassification.from_pretrained(FER_MODEL)
    model = DualStreamMaskedViT(base).to(device)

    tr_ds = MaskedFaceDataset(tr_rows, proc.image_mean, proc.image_std, train=True)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)

    cnt = np.bincount([r['sent_bin'] for r in tr_rows], minlength=2).astype(np.float32)
    ce_sent = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (2.0 * np.maximum(cnt, 1.0)), device=device))
    cnt_e = np.bincount([r['emo7'] for r in tr_rows], minlength=7).astype(np.float32)
    we = np.where(cnt_e > 0, cnt_e ** -0.5, 0.0); we = we / we.sum() * 7.0
    ce_emo = nn.CrossEntropyLoss(weight=torch.tensor(we, dtype=torch.float32, device=device))

    opt = torch.optim.AdamW([
        {'params': [p for p in model.vit.parameters() if p.requires_grad], 'lr': 5e-5, 'weight_decay': 1e-2},
        {'params': list(model.fuse.parameters()) + list(model.head_sent.parameters()) + list(model.head_emo.parameters()), 'lr': 5e-4, 'weight_decay': 1e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=(device.type == 'cuda'))

    @torch.no_grad()
    def eval_split(sub_rows, view):
        model.eval()
        ds = MaskedFaceDataset(sub_rows, proc.image_mean, proc.image_std, train=False, fixed_view=view)
        dl = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
        preds, ys = [], []
        for xf, xu, yb in dl:
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                logits, _, _, _, _ = model(xf.to(device, non_blocking=True), xu.to(device, non_blocking=True))
            preds.append(logits.argmax(1).cpu().numpy())
            ys.append(yb.numpy())
        p = np.concatenate(preds); y = np.concatenate(ys)
        return float(accuracy_score(y, p)), float(balanced_accuracy_score(y, p))

    best_val, best_state = -1.0, None
    for ep in range(1, args.epochs + 1):
        model.train()
        tot_loss = 0.0
        for xc, xm, xu, ys_b, ye_b in tr_dl:
            xc = xc.to(device, non_blocking=True)
            xm = xm.to(device, non_blocking=True)
            xu = xu.to(device, non_blocking=True)
            ys_b = ys_b.to(device, non_blocking=True)
            ye_b = ye_b.to(device, non_blocking=True)
            opt.zero_grad()
            with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                lc, ec, hc, _, _ = model(xc, xu)
                lm, em, hm, _, _ = model(xm, xu)
                loss = 0.5 * (ce_sent(lc, ys_b) + ce_sent(lm, ys_b))
                loss = loss + 0.25 * 0.5 * (ce_emo(ec, ye_b) + ce_emo(em, ye_b))
                loss = loss + 0.5 * (1.0 - F.cosine_similarity(hm, hc.detach()).mean())
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot_loss += loss.item()
        sched.step()
        vc_acc, vc_uar = eval_split(va_rows, 'clean')
        vs_acc, vs_uar = eval_split(va_rows, 's1')
        score = 0.5 * (vc_uar + vs_uar)
        print(f'Epoch {ep}/{args.epochs} | loss={tot_loss/len(tr_dl):.4f} | val clean={vc_acc:.4f}/{vc_uar:.4f} | val s1={vs_acc:.4f}/{vs_uar:.4f}', flush=True)
        if score > best_val:
            best_val = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    torch.save(best_state, os.path.join(PROJ, 'experiments/ft_masked_vit_best.pt'))

    # Evaluate V-only standalone on test across clean, S1, S3, dark
    lines = [
        '# Phase 3: End-to-End Fine-Tuned Dual-Stream Masked FER-ViT (V-Only Sentiment)',
        '',
        f'Clips: {len(rows)} (train {len(tr_rows)} / val {len(va_rows)} / test {len(te_rows)}), {args.epochs} epochs on RTX 4090.',
        '',
        '| View | Test Acc-2 | Test UAR |',
        '|---|---:|---:|',
    ]
    for v in ('clean', 's1', 's3', 'dark'):
        acc, uar = eval_split(te_rows, v)
        lines.append(f'| {v} | {acc:.4f} | {uar:.4f} |')
        print(f'TEST V-only [{v}]: Acc-2={acc:.4f} UAR={uar:.4f}', flush=True)
    with open(OUT_MD, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    # Export fine-tuned 256-d fused visual embeddings for ALL clips across clean/s1/s3/dark
    print('Exporting fine-tuned masked ViT embeddings for all clips...', flush=True)
    out_dict = {'sample_id': np.array([r['sample_id'] for r in rows])}
    model.eval()
    with torch.no_grad():
        for v in ('clean', 's1', 's3', 'dark'):
            ds = MaskedFaceDataset(rows, proc.image_mean, proc.image_std, train=False, fixed_view=v)
            dl = DataLoader(ds, batch_size=args.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True)
            embs, logits_l = [], []
            for xf, xu, _ in dl:
                with torch.amp.autocast('cuda', enabled=(device.type == 'cuda')):
                    lg, _, h, _, _ = model(xf.to(device, non_blocking=True), xu.to(device, non_blocking=True))
                embs.append(h.float().cpu().numpy())
                logits_l.append(lg.float().cpu().numpy())
            out_dict[f'ft_{v}'] = np.concatenate(embs, axis=0).astype(np.float32)
            out_dict[f'ft_{v}_logits'] = np.concatenate(logits_l, axis=0).astype(np.float32)
    np.savez_compressed(OUT_NPZ, **out_dict)
    print(f'Saved {OUT_NPZ} in {(time.time() - t0)/60:.1f}m total', flush=True)


if __name__ == '__main__':
    main()
