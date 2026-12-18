"""Fast upper/lower-face feature extraction (sequential decode, no per-frame seeking).

Outputs per clip: upper96 (1024), lower96 (1024), upper224 (1024) ResNet18 mean/std features.
"""
import argparse, csv, json, os, time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torchvision

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
YUNET = os.path.join(PROJ, 'downloads/detectors/face_detection_yunet_2023mar.onnx')
_RESNET = None
_YUNET = None
OUT = ''
ROOT = ''


def _init():
    global _RESNET, _YUNET
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity(); m.eval()
    _RESNET = m
    _YUNET = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.5, 0.3, 50)


def _embed(imgs, size):
    if not imgs:
        return np.zeros(1024, np.float32)
    x = np.stack([cv2.resize(im, (size, size)).astype(np.float32) / 255.0 for im in imgs])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        f = _RESNET(x).numpy().astype(np.float32)
    return np.concatenate([f.mean(0), f.std(0)])


def process(row):
    sid = row['sample_id']
    vpath = row['video_path']
    if not os.path.isabs(vpath):
        vpath = os.path.join(ROOT, vpath)
    rec = dict(sample_id=sid, has_face=0, n=0, error='')
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        rec['error'] = 'open_failed'; return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_total <= 0:
            rec['error'] = 'bad_meta'; return rec
        dur = n_total / fps
        n = max(2, min(6, int(round(dur * 2))))
        targets = sorted(set(int(round(t * fps)) for t in np.linspace(0, max(dur - 1 / fps, 0), n)))
        targets = [t for t in targets if 0 <= t < n_total]
        upper, lower = [], []
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t - 1)); cap.grab()
            ok, fr = cap.retrieve()
            if not ok or fr is None or fr.size == 0:
                continue
            h, w = fr.shape[:2]
            _YUNET.setInputSize((w, h))
            _, faces = _YUNET.detect(fr)
            if faces is not None and len(faces):
                f = max(faces, key=lambda z: z[2] * z[3])
                x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                size = max(bw, bh) * 1.5
                cx, cy = x + bw / 2, y + bh / 2
                x0 = int(max(0, cx - size / 2)); y0 = int(max(0, cy - size / 2))
                x1 = int(min(w, cx + size / 2)); y1 = int(min(h, cy + size / 2))
                if x1 - x0 > 24 and y1 - y0 > 24:
                    crop = fr[y0:y1, x0:x1]
                    ch = crop.shape[0]
                    upper.append(cv2.cvtColor(crop[:max(12, int(ch * 0.50))], cv2.COLOR_BGR2RGB))
                    lower.append(cv2.cvtColor(crop[int(ch * 0.50):], cv2.COLOR_BGR2RGB))
        if not upper:
            rec['error'] = 'no_face'; return rec
        np.savez_compressed(os.path.join(OUT, sid + '.npz'),
                            upper96=_embed(upper, 96), lower96=_embed(lower, 96),
                            upper224=_embed(upper, 224))
        rec['has_face'] = 1
        rec['n'] = len(upper)
        return rec
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        return rec
    finally:
        cap.release()


def _worker(args):
    idx, rows, out_jsonl = args
    with open(out_jsonl, 'w', encoding='utf-8') as w:
        for r in rows:
            w.write(json.dumps(process(r)) + '\n')
        w.flush()
    return idx, len(rows)


def main():
    global OUT, ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--root', default='')
    a = ap.parse_args()
    OUT = a.out; ROOT = a.root
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(OUT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to extract:', len(rows), flush=True)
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
