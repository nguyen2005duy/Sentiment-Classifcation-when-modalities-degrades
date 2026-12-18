"""Extract CPU-feasible multimodal features for the pilot subset.

Per clip (parallel over clips):
  text    - transcript string (TF-IDF fitted later in train_eval.py)
  audio   - ffmpeg decode to 16 kHz mono -> log-mel 64 -> temporal mean/std/min/max + delta stats
  rgb     - up to 8 frames at ~2 FPS -> ResNet18 (ImageNet, pretrained) 512-d per frame -> mean/std
  flow    - Farneback optical flow between consecutive sampled frames (64x64 gray) -> magnitude/angle stats
  face    - YuNet face crop (largest face) -> ResNet18 mean/std  (clean)
  face_m  - same face crop with a synthetic mask overlay -> ResNet18 mean/std (masked variant)

Outputs: experiments/features/<sample_id>.npz + experiments/features/meta_<pid>.jsonl
"""
import csv, json, os, subprocess, sys, time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torchvision

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
PKG = os.path.join(PROJ, 'unified_multimodal_emotion')
OUT = os.path.join(PROJ, 'experiments')
FEAT = os.path.join(OUT, 'features')
SUBSET = os.path.join(OUT, 'pilot_subset.csv')
YUNET_MODEL = os.path.join(PROJ, 'downloads/detectors/face_detection_yunet_2023mar.onnx')
N_FRAMES = 8
IMG = 112
FACE = 96
N_WORKERS = 10

_RESNET = None
_YUNET = None
_DEV = 'cpu'


def _init():
    global _RESNET, _YUNET
    torch.set_num_threads(2)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m.eval()
    _RESNET = m
    _YUNET = cv2.FaceDetectorYN.create(YUNET_MODEL, '', (320, 320), 0.5, 0.3, 50)


def _resnet_feats(batch_rgb):
    """batch: list of HxWx3 uint8 -> (N,512) float32"""
    x = np.stack([cv2.resize(im, (IMG, IMG)).astype(np.float32) / 255.0 for im in batch_rgb])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        f = _RESNET(x).numpy().astype(np.float32)
    return f


def _audio_feat(video_path):
    cmd = ['ffmpeg', '-v', 'error', '-i', video_path, '-f', 's16le', '-ac', '1', '-ar', '16000', '-']
    try:
        p = subprocess.run(cmd, capture_output=True, timeout=60)
        if p.returncode != 0 or len(p.stdout) < 3200:
            return np.zeros(512, np.float32)
        y = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
    except Exception:
        return np.zeros(512, np.float32)
    import librosa
    if y.size < 400:
        return np.zeros(512, np.float32)
    S = librosa.feature.melspectrogram(y=y, sr=16000, n_fft=400, hop_length=160, n_mels=64)
    L = librosa.power_to_db(S, ref=np.max)  # 64 x T
    d = librosa.feature.delta(L)
    feats = []
    for M in (L, d):
        feats += [M.mean(axis=1), M.std(axis=1), M.min(axis=1), M.max(axis=1)]
    return np.concatenate(feats).astype(np.float32)  # 448


def _flow_feat(gray_frames):
    if len(gray_frames) < 2:
        return np.zeros(22, np.float32)
    mags, angs = [], []
    for a, b in zip(gray_frames[:-1], gray_frames[1:]):
        flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
        mags.append(mag.ravel()); angs.append(ang.ravel())
    mag = np.concatenate(mags); ang = np.concatenate(angs)
    if mag.size == 0:
        return np.zeros(22, np.float32)
    hist_m, _ = np.histogram(mag, bins=8, range=(0, max(2.0, float(np.percentile(mag, 99)))))
    hist_m = hist_m / max(1, mag.size)
    hist_a, _ = np.histogram(ang, bins=8, range=(0, 2 * np.pi))
    hist_a = hist_a / max(1, ang.size)
    return np.concatenate([[mag.mean(), mag.std(), np.percentile(mag, 90), mag.max(),
                            np.cos(ang).mean(), np.sin(ang).mean()], hist_m, hist_a]).astype(np.float32)


def _face_crop(frame):
    h, w = frame.shape[:2]
    _YUNET.setInputSize((w, h))
    _, faces = _YUNET.detect(frame)
    if faces is None or len(faces) == 0:
        return None
    f = max(faces, key=lambda z: z[2] * z[3])
    x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
    size = max(bw, bh) * 1.5
    cx, cy = x + bw / 2, y + bh / 2
    x0 = int(max(0, cx - size / 2)); y0 = int(max(0, cy - size / 2))
    x1 = int(min(w, cx + size / 2)); y1 = int(min(h, cy + size / 2))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return frame[y0:y1, x0:x1].copy()


def _mask_face(face):
    h, w = face.shape[:2]
    out = face.copy()
    # synthetic surgical mask: filled rounded rect over lower ~45% of the face
    x0, x1 = int(w * 0.06), int(w * 0.94)
    y0, y1 = int(h * 0.52), int(h * 0.97)
    cv2.rectangle(out, (x0, y0), (x1, y1), (180, 200, 220), -1)
    cv2.ellipse(out, (int(w / 2), y0), (int(w * 0.44), int(h * 0.10)), 0, 0, 180, (180, 200, 220), -1)
    return out


def process(row):
    sid = row['sample_id']
    vpath = os.path.join(PKG, row['video_path'])
    rec = dict(sample_id=sid, source_dataset=row['source_dataset'], split=row['split'],
               canonical_label=row['canonical_label'], canonical_label_id=int(row['canonical_label_id']),
               transcript=row['transcript'], video_path=row['video_path'],
               n_frames=0, has_face=0, error='')
    if not os.path.isfile(vpath):
        rec['error'] = 'missing'
        return rec
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        rec['error'] = 'open_failed'
        return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rgb_frames, gray_frames, face_frames, mask_frames = [], [], [], []
        if fps > 0 and n_total > 0:
            duration = n_total / fps
            n = max(2, min(N_FRAMES, int(round(duration * 2))))
            targets = sorted(set(int(round(t * fps)) for t in np.linspace(0, max(duration - 1 / fps, 0), n)))
            targets = [i for i in targets if 0 <= i < n_total]
            fi = 0
            wanted = set(targets)
            max_t = max(targets) if targets else 0
            while fi <= max_t:
                if not cap.grab():
                    break
                if fi in wanted:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None and frame.size:
                        rgb_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                        gray_frames.append(cv2.resize(g, (64, 64)))
                        fc = _face_crop(frame)
                        if fc is not None:
                            face_frames.append(cv2.cvtColor(fc, cv2.COLOR_BGR2RGB))
                            mask_frames.append(cv2.cvtColor(_mask_face(fc), cv2.COLOR_BGR2RGB))
                fi += 1
        if not rgb_frames:
            rec['error'] = 'no_frames'
            return rec
        f = _resnet_feats(rgb_frames)
        rgb = np.concatenate([f.mean(0), f.std(0)]).astype(np.float32)
        audio = _audio_feat(vpath)
        flow = _flow_feat(gray_frames)
        if face_frames:
            ff = _resnet_feats(face_frames)
            face = np.concatenate([ff.mean(0), ff.std(0)]).astype(np.float32)
            mf = _resnet_feats(mask_frames)
            face_m = np.concatenate([mf.mean(0), mf.std(0)]).astype(np.float32)
            rec['has_face'] = 1
        else:
            face = np.zeros(1024, np.float32); face_m = np.zeros(1024, np.float32)
        np.savez_compressed(os.path.join(FEAT, sid + '.npz'), rgb=rgb, flow=flow,
                            audio=audio, face=face, face_m=face_m)
        rec['n_frames'] = len(rgb_frames)
        return rec
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        return rec
    finally:
        try:
            cap.release()
        except Exception:
            pass


def worker(args):
    idx, rows, out_jsonl = args
    with open(out_jsonl, 'w', encoding='utf-8') as w:
        for i, r in enumerate(rows):
            rec = process(r)
            w.write(json.dumps(rec) + '\n')
            if (i + 1) % 100 == 0:
                w.flush()
    return idx, len(rows)


def _init_worker():
    _init()


def main():
    os.makedirs(FEAT, exist_ok=True)
    rows = list(csv.DictReader(open(SUBSET, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(FEAT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to process:', len(rows), 'already done:', len(done), flush=True)
    if not rows:
        return
    chunks = [rows[i::N_WORKERS] for i in range(N_WORKERS)]
    tasks = [(i, c, os.path.join(FEAT, f'meta_{i:02d}.jsonl')) for i, c in enumerate(chunks) if c]
    t0 = time.time()
    with Pool(N_WORKERS, initializer=_init_worker) as pool:
        for idx, n in pool.imap_unordered(worker, tasks):
            print(f'[worker {idx}] done {n} | elapsed {(time.time()-t0)/60:.1f} min', flush=True)
    print('feature extraction done', flush=True)


if __name__ == '__main__':
    main()
