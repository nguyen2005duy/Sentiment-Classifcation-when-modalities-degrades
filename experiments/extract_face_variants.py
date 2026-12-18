"""Second-pass face features: landmark-aligned mask severities + random-erasing control.

For every pilot clip:
  - detect the largest face per sampled frame (YuNet, 5 landmarks)
  - clean crop (96x96)
  - S1 surgical mask  : covers nose tip -> chin
  - S2 surgical+nose  : covers lower nose bridge -> chin
  - S3 N95-ish        : covers just below eyes -> chin
  - erase control     : rectangle of the S1 area at a random location (same occluded area)
Then ResNet18 mean/std features per variant -> experiments/features_mask/<sid>.npz

This separates "how much is occluded" from "where it is occluded" (mask vs random erase).
"""
import csv, json, math, os, time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torchvision

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
import argparse
PKG = os.path.join(PROJ, 'unified_multimodal_emotion')
OUT = os.path.join(PROJ, 'experiments')
FEAT = os.path.join(OUT, 'features_mask')
SUBSET = os.path.join(OUT, 'pilot_subset.csv')  # default; overridden by --manifest
YUNET_MODEL = os.path.join(PROJ, 'downloads/detectors/face_detection_yunet_2023mar.onnx')
FACE = 96
N_WORKERS = 8

_RESNET = None
_YUNET = None
ROOT_OVERRIDE = ''


def _init():
    global _RESNET, _YUNET
    torch.set_num_threads(2)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity()
    m.eval()
    _RESNET = m
    _YUNET = cv2.FaceDetectorYN.create(YUNET_MODEL, '', (320, 320), 0.5, 0.3, 50)


def _embed(imgs):
    if not imgs:
        return np.zeros(1024, np.float32)
    x = np.stack([cv2.resize(im, (FACE, FACE)).astype(np.float32) / 255.0 for im in imgs])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        f = _RESNET(x).numpy().astype(np.float32)
    return np.concatenate([f.mean(0), f.std(0)])


def _mask_polygon(face):
    """Return polygon covering lower face given YuNet 5 points (x,y in crop coords)."""
    w = face.shape[1]
    h = face.shape[0]
    pts = face.reshape(1, -1)  # placeholder
    return None


def _apply_mask(frame, fx, fy, fw, fh, points, severity):
    """Draw a landmark-aligned mask over the face box; returns masked frame copy.

    points: YuNet 5 landmarks [(x,y)] in full-frame coords:
      right eye, left eye, nose tip, right mouth corner, left mouth corner.
    severity in {1,2,3}: higher => mask top edge higher on the face.
    """
    out = frame.copy()
    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = points
    eye_y = (rey + ley) / 2.0
    mouth_y = (rmy + lmy) / 2.0
    chin_y = fy + fh
    if severity == 1:
        top = ny - 0.05 * fh          # nose tip -> chin
    elif severity == 2:
        top = ny - 0.25 * fh          # lower nose bridge
    else:
        top = eye_y + 0.35 * (ny - eye_y)  # just below eyes
    bottom = chin_y + 0.05 * fh
    x0 = min(rmx, lmx) - 0.22 * fw
    x1 = max(rmx, lmx) + 0.22 * fw
    poly = np.array([[x0, top], [x1, top], [x1, bottom], [x0, bottom]], np.int32)
    # round it slightly by using ellipse-like mask
    overlay = out.copy()
    cv2.ellipse(overlay, (int((x0 + x1) / 2), int((top + bottom) / 2)),
                (int((x1 - x0) / 2), int((bottom - top) / 2)), 0, 0, 360, (225, 228, 232), -1)
    alpha = 0.92
    out = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    return out


def _apply_erase(frame, fx, fy, fw, fh, points):
    """Random rectangle with area equal to the S1 mask area, at a random location in the box."""
    out = frame.copy()
    (rex, rey), (lex, ley), (nx, ny), (rmx, rmy), (lmx, lmy) = points
    eye_y = (rey + ley) / 2.0
    top = ny - 0.05 * fh
    bottom = fy + fh + 0.05 * fh
    area_h = max(8, int(bottom - top))
    area_w = max(8, int((max(rmx, lmx) - min(rmx, lmx)) + 0.44 * fw))
    rng = np.random.RandomState(abs(hash((int(fx), int(fy), round(fw)))) % (2**31))
    cx = int(fx + rng.rand() * fw)
    cy = int(fy + 0.6 * fh + rng.rand() * 0.4 * fh)
    x0 = max(0, min(out.shape[1] - 1, cx - area_w // 2))
    y0 = max(0, min(out.shape[0] - 1, cy - area_h // 2))
    cv2.rectangle(out, (x0, y0), (min(out.shape[1] - 1, x0 + area_w), min(out.shape[0] - 1, y0 + area_h)),
                  (128, 128, 128), -1)
    return out


def process(row):
    sid = row['sample_id']
    vpath = row['video_path']
    if not os.path.isabs(vpath):
        vpath = os.path.join(ROOT_OVERRIDE, vpath)
    rec = dict(sample_id=sid, has_face=0, n=0, error='')
    if not os.path.isfile(vpath):
        rec['error'] = 'missing'
        return rec
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        rec['error'] = 'open_failed'
        return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_total <= 0:
            rec['error'] = 'bad_meta'
            return rec
        duration = n_total / fps
        n = max(2, min(8, int(round(duration * 2))))
        targets = sorted(set(int(round(t * fps)) for t in np.linspace(0, max(duration - 1 / fps, 0), n)))
        targets = [i for i in targets if 0 <= i < n_total]
        wanted = set(targets)
        max_t = max(targets) if targets else 0
        clean, s1, s2, s3, erase = [], [], [], [], []
        fi = 0
        while fi <= max_t:
            if not cap.grab():
                break
            if fi in wanted:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size:
                    h, w = frame.shape[:2]
                    _YUNET.setInputSize((w, h))
                    _, faces = _YUNET.detect(frame)
                    if faces is not None and len(faces):
                        f = max(faces, key=lambda z: z[2] * z[3])
                        x, y, bw, bh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                        pts = [(float(f[4]), float(f[5])), (float(f[6]), float(f[7])),
                               (float(f[8]), float(f[9])), (float(f[10]), float(f[11])),
                               (float(f[12]), float(f[13]))]
                        size = max(bw, bh) * 1.5
                        cx, cy = x + bw / 2, y + bh / 2
                        x0 = int(max(0, cx - size / 2)); y0 = int(max(0, cy - size / 2))
                        x1 = int(min(w, cx + size / 2)); y1 = int(min(h, cy + size / 2))
                        if x1 - x0 > 24 and y1 - y0 > 24:
                            crop = frame[y0:y1, x0:x1]
                            clean.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                            for sev, store in ((1, s1), (2, s2), (3, s3)):
                                m = _apply_mask(frame, x, y, bw, bh, pts, sev)
                                store.append(cv2.cvtColor(m[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
                            e = _apply_erase(frame, x, y, bw, bh, pts)
                            erase.append(cv2.cvtColor(e[y0:y1, x0:x1], cv2.COLOR_BGR2RGB))
                fi += 1
        if not clean:
            rec['error'] = 'no_face'
            return rec
        np.savez_compressed(os.path.join(FEAT, sid + '.npz'),
                            clean=_embed(clean), s1=_embed(s1), s2=_embed(s2),
                            s3=_embed(s3), erase=_embed(erase))
        rec['has_face'] = 1
        rec['n'] = len(clean)
        return rec
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        return rec
    finally:
        try:
            cap.release()
        except Exception:
            pass


def _worker(args):
    idx, rows, out_jsonl = args
    with open(out_jsonl, 'w', encoding='utf-8') as w:
        for i, r in enumerate(rows):
            w.write(json.dumps(process(r)) + '\n')
            if (i + 1) % 100 == 0:
                w.flush()
    return idx, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--root', default='')
    a = ap.parse_args()
    global FEAT, ROOT_OVERRIDE, N_WORKERS
    FEAT = a.out
    ROOT_OVERRIDE = a.root
    N_WORKERS = a.workers
    os.makedirs(FEAT, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(FEAT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to process:', len(rows), 'done:', len(done), flush=True)
    if not rows:
        return
    chunks = [rows[i::N_WORKERS] for i in range(N_WORKERS)]
    tasks = [(i, c, os.path.join(FEAT, f'meta_{i:02d}.jsonl')) for i, c in enumerate(chunks) if c]
    t0 = time.time()
    with Pool(N_WORKERS, initializer=_init) as pool:
        for idx, n in pool.imap_unordered(_worker, tasks):
            print(f'[w{idx}] {n} | {(time.time()-t0)/60:.1f} min', flush=True)
    print('mask-variant extraction done', flush=True)


if __name__ == '__main__':
    main()
