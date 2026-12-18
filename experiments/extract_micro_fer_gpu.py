"""GPU Visible Upper-Face Micro-Expression + Realistic Masked FER-ViT Extractor.

For all sentiment-labeled near-frontal clips (MOSEI + MELD, ~11.8k clips):
1. Samples 12 evenly-spaced frames per clip using CPU workers (cv2.setNumThreads(1)).
2. Detects face with YuNet 5-point landmarks; extracts aligned face crop + visible upper-face
   crop (eyes, eyebrows, glabella, upper cheeks).
3. Synthesizes 3 realistic textured masks directly onto the face crop:
   - surgical_blue (S1): pleated light-blue surgical mask with illumination matching
   - n95_white     (S3): higher-coverage contoured white N95 mask
   - fabric_dark (dark): dark woven cloth mask (tests dark-contrast shift)
4. Computes explicit UPPER-FACE MICRO-EXPRESSION MOTION features (64-d) directly on the
   visible upper-face sequence:
   - Dense Farneback optical flow in 4 upper-face ROIs (left brow/eye, right brow/eye,
     glabella/forehead, upper cheeks): mean/std/p95 magnitude + 8-bin orientation histogram
   - Landmark dynamics: inter-eye roll velocity, nose-eye vertical pitch velocity, yaw velocity
   - Peak frame-to-frame pixel intensity delta (captures sudden brow furrow / eye squint)
5. Runs FER-pretrained ViT (trpakov/vit-face-expression) on RTX 4090 GPU (FP16) on:
   - clean, surgical_blue (s1), n95_white (s3), fabric_dark (dark): mean(768) + logit stats(21)
   - upper_micro (visible upper-face): mean(768) + temporal velocity mean(|df|)(768) + logit stats(21)

Saves resumable per-clip .npz files in experiments/features_micro_fer/.
"""
import argparse
import csv
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from zlib import crc32

import cv2
import numpy as np
import pandas as pd
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
YUNET_PATH = os.path.join(PROJ, 'downloads/detectors/face_detection_yunet_2023mar.onnx')
OUT_DIR = os.path.join(PROJ, 'experiments/features_micro_fer')
FER_MODEL = 'trpakov/vit-face-expression'

_YUNET = None


def _init_cpu():
    global _YUNET
    cv2.setNumThreads(1)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, '', (320, 320), 0.5, 0.3, 50)


def _render_mask_on_crop(crop_bgr, lm_local, style, rng):
    """Render realistic textured mask on a 224x224 aligned face crop using local 5-pt landmarks."""
    out = crop_bgr.copy()
    h, w = out.shape[:2]
    re_x, re_y, le_x, le_y, nx, ny, rm_x, rm_y, lm_x, lm_y = lm_local
    eye_y = 0.5 * (re_y + le_y)
    mouth_y = 0.5 * (rm_y + lm_y)

    if style == 's3':  # n95_white
        bridge_y = eye_y + 0.38 * (ny - eye_y)
        cheek_y = eye_y + 0.58 * (ny - eye_y)
    else:  # s1 surgical_blue, dark fabric_dark
        bridge_y = eye_y + 0.58 * (ny - eye_y)
        cheek_y = eye_y + 0.72 * (ny - eye_y)

    pts = np.array([
        [nx, bridge_y],
        [w * 0.96, cheek_y],
        [w * 0.90, h * 0.88],
        [nx, h * 0.98],
        [w * 0.10, h * 0.88],
        [w * 0.04, cheek_y],
    ], dtype=np.float32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    ipts = pts.astype(np.int32)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, ipts, 255)
    ys, xs = np.where(mask > 0)
    if len(ys) < 16:
        return out

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    mh, mw = y1 - y0, x1 - x0
    luma = float(cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).mean())
    illum = np.clip(luma / 135.0, 0.55, 1.35)

    if style == 's1':
        base = np.array([225, 185, 130], dtype=np.float32) * illum
    elif style == 's3':
        base = np.array([228, 228, 224], dtype=np.float32) * illum
    else:  # dark
        base = np.array([48, 45, 44], dtype=np.float32) * illum

    patch = np.ones((mh, mw, 3), dtype=np.float32) * base.reshape(1, 1, 3)
    gx = np.linspace(-1.0, 1.0, mw, dtype=np.float32)
    patch *= (1.0 - 0.18 * (gx ** 2)).reshape(1, mw, 1)

    if style == 's1':
        gy = np.linspace(0, 3.0 * np.pi, mh, dtype=np.float32)
        patch *= (1.0 + 0.06 * np.sin(gy * 2.0)).reshape(mh, 1, 1)
    elif style == 's3':
        patch *= (1.0 - 0.06 * np.exp(-((gx * 8.0) ** 2))).reshape(1, mw, 1)
    else:
        patch += rng.normal(0.0, 4.5, size=(mh, mw, 1)).astype(np.float32)

    patch = np.clip(patch, 0, 255).astype(np.float32)
    sub_mask = cv2.GaussianBlur(mask[y0:y1, x0:x1].astype(np.float32) / 255.0, (5, 5), 0)[..., None]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(patch * sub_mask + roi * (1.0 - sub_mask), 0, 255).astype(np.uint8)
    return out


def _upper_micro_motion(upper_grays, lm_seq):
    """Compute 64-d explicit upper-face micro-expression motion descriptor."""
    feat = np.zeros(64, dtype=np.float32)
    if len(upper_grays) < 2:
        return feat

    # 4 upper-face ROIs on 96x48 grayscale upper-face crop:
    # [0] left brow/eye, [1] right brow/eye, [2] glabella/center-brow, [3] upper cheeks
    roi_mags = [[], [], [], []]
    orient_hist = np.zeros(8, dtype=np.float32)
    diff_peaks = []

    prev = upper_grays[0]
    for cur in upper_grays[1:]:
        flow = cv2.calcOpticalFlowFarneback(prev, cur, None, 0.5, 2, 9, 2, 5, 1.1, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        h, w = mag.shape
        # Left eye/brow, right eye/brow, glabella, lower strip (upper cheeks / eye crinkle)
        roi_mags[0].append(mag[:int(h * 0.7), :int(w * 0.42)])
        roi_mags[1].append(mag[:int(h * 0.7), int(w * 0.58):])
        roi_mags[2].append(mag[:int(h * 0.65), int(w * 0.35):int(w * 0.65)])
        roi_mags[3].append(mag[int(h * 0.65):, :])

        # Orientation histogram weighted by magnitude
        bins = np.clip((ang / (2 * np.pi) * 8).astype(np.int32), 0, 7)
        for b in range(8):
            orient_hist[b] += float(mag[bins == b].sum())

        # Frame-to-frame intensity delta energy
        diff = np.abs(cur.astype(np.float32) - prev.astype(np.float32)) / 255.0
        diff_peaks.append([float(diff.mean()), float(np.percentile(diff, 95)), float(diff.max())])
        prev = cur

    idx = 0
    for r in range(4):
        arr = np.concatenate([m.ravel() for m in roi_mags[r]])
        feat[idx:idx + 5] = [
            float(arr.mean()), float(arr.std()),
            float(np.percentile(arr, 75)), float(np.percentile(arr, 95)),
            float(arr.max()),
        ]
        idx += 5  # 20 dims

    # Left-right asymmetry of brow/eye motion (crucial for sarcasm/smirk/uneven brow raise!)
    lr_diff = np.abs(feat[0:5] - feat[5:10])
    feat[idx:idx + 5] = lr_diff
    idx += 5  # 25 dims

    # Normalized 8-bin orientation histogram
    s = orient_hist.sum()
    if s > 1e-6:
        feat[idx:idx + 8] = orient_hist / s
    idx += 8  # 33 dims

    # Pixel diff peak stats (mean, std, max over time of [mean, p95, max]) -> 9 dims
    dp = np.array(diff_peaks, dtype=np.float32)
    feat[idx:idx + 3] = dp.mean(0)
    feat[idx + 3:idx + 6] = dp.std(0)
    feat[idx + 6:idx + 9] = dp.max(0)
    idx += 9  # 42 dims

    # Landmark geometry dynamics (roll, pitch-ratio, yaw-ratio: mean, std, velocity mean/max) -> 12 dims
    if len(lm_seq) >= 2:
        lm = np.array(lm_seq, dtype=np.float32)  # (T, 10)
        dx = lm[:, 2] - lm[:, 0]
        dy = lm[:, 3] - lm[:, 1]
        iod = np.sqrt(dx * dx + dy * dy) + 1e-5
        roll = np.arctan2(dy, dx)
        eye_cx = 0.5 * (lm[:, 0] + lm[:, 2])
        eye_cy = 0.5 * (lm[:, 1] + lm[:, 3])
        yaw_proxy = (lm[:, 4] - eye_cx) / iod
        pitch_proxy = (lm[:, 5] - eye_cy) / iod
        for sig in (roll, yaw_proxy, pitch_proxy):
            d1 = np.abs(np.diff(sig))
            feat[idx:idx + 4] = [float(sig.mean()), float(sig.std()), float(d1.mean()), float(d1.max())]
            idx += 4  # 54 dims

    # Temporal burstiness of upper-face motion (peak / mean across frames) -> 4 dims
    frame_energies = np.array([float(m.mean()) for m in roi_mags[0]], dtype=np.float32) + \
                     np.array([float(m.mean()) for m in roi_mags[1]], dtype=np.float32)
    if len(frame_energies) > 0:
        feat[idx:idx + 4] = [
            float(frame_energies.mean()),
            float(frame_energies.std()),
            float(frame_energies.max()),
            float(frame_energies.max() / (frame_energies.mean() + 1e-5)),
        ]
    return np.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def _decode_clip(row, frame_limit=12, paired_crops=False):
    """CPU worker: decode 12 frames, build clean/s1/s3/dark/upper_micro crops + 64-d motion."""
    sid = row['sample_id']
    vpath = row['video_path']
    if not os.path.isabs(vpath):
        vpath = os.path.join(ROOT, vpath)
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return sid, None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if n_total <= 0:
            return sid, None
        n_samp = min(frame_limit, max(4, n_total))
        targets = sorted(set(int(round(x)) for x in np.linspace(0, max(n_total - 1, 0), n_samp)))

        rng = np.random.RandomState(crc32(sid.encode('utf-8')))
        crops_clean, crops_s1, crops_s3, crops_dark, crops_up = [], [], [], [], []
        upper_grays, lm_seq = [], []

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

            crop = fr[y0:y1, x0:x1]
            cw, ch = x1 - x0, y1 - y0
            c224 = cv2.resize(crop, (224, 224))
            # Transform 5-pt landmarks to 224x224 crop space
            lm_local = np.array([
                (f[4] - x0) * 224.0 / cw, (f[5] - y0) * 224.0 / ch,
                (f[6] - x0) * 224.0 / cw, (f[7] - y0) * 224.0 / ch,
                (f[8] - x0) * 224.0 / cw, (f[9] - y0) * 224.0 / ch,
                (f[10] - x0) * 224.0 / cw, (f[11] - y0) * 224.0 / ch,
                (f[12] - x0) * 224.0 / cw, (f[13] - y0) * 224.0 / ch,
            ], dtype=np.float32)
            lm_seq.append(lm_local)

            if paired_crops:
                crops_clean.append(cv2.cvtColor(c224, cv2.COLOR_BGR2RGB))
                continue

            # Upper-face visible crop (top 54% of face crop -> eyes, brows, forehead, upper cheeks)
            up_crop = c224[:122, :]
            up224 = cv2.resize(up_crop, (224, 224))
            upper_grays.append(cv2.cvtColor(cv2.resize(up_crop, (96, 48)), cv2.COLOR_BGR2GRAY))

            crops_clean.append(cv2.cvtColor(c224, cv2.COLOR_BGR2RGB))
            crops_s1.append(cv2.cvtColor(_render_mask_on_crop(c224, lm_local, 's1', rng), cv2.COLOR_BGR2RGB))
            crops_s3.append(cv2.cvtColor(_render_mask_on_crop(c224, lm_local, 's3', rng), cv2.COLOR_BGR2RGB))
            crops_dark.append(cv2.cvtColor(_render_mask_on_crop(c224, lm_local, 'dark', rng), cv2.COLOR_BGR2RGB))
            crops_up.append(cv2.cvtColor(up224, cv2.COLOR_BGR2RGB))

        if not crops_clean:
            return sid, None

        if paired_crops:
            return sid, dict(clean=np.stack(crops_clean), landmarks=np.stack(lm_seq))

        motion = _upper_micro_motion(upper_grays, lm_seq)
        return sid, dict(
            clean=np.stack(crops_clean),
            s1=np.stack(crops_s1),
            s3=np.stack(crops_s3),
            dark=np.stack(crops_dark),
            upper=np.stack(crops_up),
            motion=motion,
            n_frames=len(crops_clean),
        )
    except Exception:
        return sid, None
    finally:
        cap.release()


def get_sentiment_rows():
    man_path = os.path.join(ROOT, 'metadata/near_frontal/master_manifest.csv')
    man = {r['sample_id']: r for r in csv.DictReader(open(man_path, encoding='utf-8'))}

    mos = {}
    d = pd.read_pickle(os.path.join(PROJ, 'data/raw/mosei/aligned_50.pkl'))
    for key in ('train', 'valid', 'test'):
        for i, s in zip(np.asarray(d[key]['id']), np.asarray(d[key]['regression_labels']).astype(np.float32)):
            mos[str(i)] = 1 if s > 0 else (0 if s < 0 else None)

    mel = {}
    for fname, split in (('train_sent_emo.csv', 'train'), ('dev_sent_emo.csv', 'dev'), ('test_sent_emo.csv', 'test')):
        fp = os.path.join(PROJ, 'data/raw/meld/archive/MELD.Raw', fname)
        if not os.path.exists(fp):
            continue
        for _, r in pd.read_csv(fp).iterrows():
            s = str(r.get('Sentiment', '')).lower().strip()
            yv = 1 if s == 'positive' else (0 if s == 'negative' else None)
            if yv is not None:
                mel[(split, int(r['Dialogue_ID']), int(r['Utterance_ID']))] = yv

    rows = []
    for sid in sorted(man):
        r = man[sid]
        yv = None
        if r['source_dataset'] == 'CMU-MOSEI':
            yv = mos.get(r['original_sample_id'])
        elif r['source_dataset'] == 'MELD':
            m = re.search(r'(dia\d+_utt\d+)', r['video_path'])
            m2 = re.search(r'/(train|dev|test)/', r['video_path'])
            if m and m2:
                mm = re.match(r'dia(\d+)_utt(\d+)', m.group(1))
                if mm:
                    yv = mel.get((m2.group(1), int(mm.group(1)), int(mm.group(2))))
        if yv is not None:
            rows.append(r)
    return rows


@torch.no_grad()
def _gpu_encode_batch(imgs_uint8, model, mean_t, std_t, device, bs=256):
    """Run FER-ViT on a list/array of (N, 224, 224, 3) uint8 RGB images."""
    N = imgs_uint8.shape[0]
    embs = np.zeros((N, 768), dtype=np.float32)
    logits = np.zeros((N, 7), dtype=np.float32)
    with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
        for i in range(0, N, bs):
            x = torch.from_numpy(imgs_uint8[i:i + bs]).to(device, non_blocking=True)
            x = x.permute(0, 3, 1, 2).float() / 255.0
            x = (x - mean_t) / std_t
            out = model(pixel_values=x, output_hidden_states=True)
            cls_h = out.hidden_states[-1][:, 0, :]
            embs[i:i + bs] = cls_h.float().cpu().numpy()
            logits[i:i + bs] = out.logits.float().cpu().numpy()
    return embs, logits


def _pool_fer(embs, logits, with_velocity=False):
    m = embs.mean(0)
    lm = logits.mean(0)
    lx = logits.max(0)
    ls = logits.std(0)
    if with_velocity:
        vel = np.abs(np.diff(embs, axis=0)).mean(0) if len(embs) > 1 else np.zeros_like(m)
        peak = (embs.max(0) - m)
        return np.concatenate([m, vel, peak, lm, lx, ls]).astype(np.float32)
    return np.concatenate([m, lm, lx, ls]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    rows = get_sentiment_rows()
    if args.limit > 0:
        rows = rows[:args.limit]
    done = {f[:-4] for f in os.listdir(OUT_DIR) if f.endswith('.npz')}
    todo = [r for r in rows if r['sample_id'] not in done]
    print(f'Total sentiment clips: {len(rows)} | already done: {len(done)} | to extract: {len(todo)}', flush=True)
    if not todo:
        return

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f'Loading {FER_MODEL} on {device}...', flush=True)
    proc = AutoImageProcessor.from_pretrained(FER_MODEL)
    model = AutoModelForImageClassification.from_pretrained(FER_MODEL).to(device).eval()
    mean_t = torch.tensor(proc.image_mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(proc.image_std, device=device).view(1, 3, 1, 1)

    t0 = time.time()
    n_ok, n_fail = 0, 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_cpu) as ex:
        for start in range(0, len(todo), args.chunk):
            batch_rows = todo[start:start + args.chunk]
            decoded = list(ex.map(_decode_clip, batch_rows))
            valid = [(sid, d) for sid, d in decoded if d is not None]
            n_fail += len(decoded) - len(valid)
            if not valid:
                continue

            # Concatenate all frames across the chunk for single batched GPU pass per view
            counts = [d['n_frames'] for _, d in valid]
            offsets = np.cumsum([0] + counts)
            view_pools = {}
            for vname in ('clean', 's1', 's3', 'dark', 'upper'):
                imgs = np.concatenate([d[vname] for _, d in valid], axis=0)
                embs, logits = _gpu_encode_batch(imgs, model, mean_t, std_t, device, bs=256)
                view_pools[vname] = (embs, logits)

            for i, (sid, d) in enumerate(valid):
                a, b = offsets[i], offsets[i + 1]
                np.savez_compressed(
                    os.path.join(OUT_DIR, f'{sid}.npz'),
                    fer_clean=_pool_fer(view_pools['clean'][0][a:b], view_pools['clean'][1][a:b], False),
                    fer_s1=_pool_fer(view_pools['s1'][0][a:b], view_pools['s1'][1][a:b], False),
                    fer_s3=_pool_fer(view_pools['s3'][0][a:b], view_pools['s3'][1][a:b], False),
                    fer_dark=_pool_fer(view_pools['dark'][0][a:b], view_pools['dark'][1][a:b], False),
                    fer_upper_micro=_pool_fer(view_pools['upper'][0][a:b], view_pools['upper'][1][a:b], True),
                    upper_motion=d['motion'],
                    n_frames=np.int32(d['n_frames']),
                )
                n_ok += 1

            done_now = start + len(batch_rows)
            if done_now % (args.chunk * 8) == 0 or done_now == len(todo):
                dt = time.time() - t0
                rate = (n_ok + n_fail) / max(dt, 1e-3)
                eta = (len(todo) - done_now) / max(rate, 1e-3)
                print(f'[{done_now}/{len(todo)}] ok={n_ok} fail={n_fail} | {rate:.1f} clips/s | ETA {eta/60:.1f}m', flush=True)

    print(f'Finished: ok={n_ok} fail={n_fail} in {(time.time() - t0)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
