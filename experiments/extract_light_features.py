"""Light CPU features (text meta + audio stats + RGB ResNet18 + Farneback flow) for a manifest.

No face detection / no mask variants: used for the large 'all-as-training' run and MEFD test.
Outputs: <outdir>/<sample_id>.npz and <outdir>/meta_XX.jsonl
"""
import argparse, csv, json, os, subprocess, time
from multiprocessing import Pool

import cv2
import numpy as np
import torch
import torchvision

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
YUNET = None
N_FRAMES = 8
IMG = 112
_RESNET = None
ROOT = ''


def _init():
    global _RESNET
    torch.set_num_threads(2)
    m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = torch.nn.Identity(); m.eval()
    _RESNET = m


def _embed_imgs(imgs):
    x = np.stack([cv2.resize(im, (IMG, IMG)).astype(np.float32) / 255.0 for im in imgs])
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        f = _RESNET(x).numpy().astype(np.float32)
    return np.concatenate([f.mean(0), f.std(0)])


def _audio(vpath):
    try:
        p = subprocess.run(['ffmpeg', '-v', 'error', '-i', vpath, '-f', 's16le', '-ac', '1',
                            '-ar', '16000', '-'], capture_output=True, timeout=60)
        if p.returncode != 0 or len(p.stdout) < 3200:
            return np.zeros(512, np.float32)
        y = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
        if y.size < 400:
            return np.zeros(512, np.float32)
        import librosa
        S = librosa.feature.melspectrogram(y=y, sr=16000, n_fft=400, hop_length=160, n_mels=64)
        L = librosa.power_to_db(S, ref=np.max)
        d = librosa.feature.delta(L)
        f = []
        for M in (L, d):
            f += [M.mean(1), M.std(1), M.min(1), M.max(1)]
        return np.concatenate(f).astype(np.float32)
    except Exception:
        return np.zeros(512, np.float32)


def _flow(frames):
    import cv2
    if len(frames) < 2:
        return np.zeros(22, np.float32)
    mags, angs = [], []
    for a, b in zip(frames[:-1], frames[1:]):
        fl = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag, ang = cv2.cartToPolar(fl[..., 0], fl[..., 1])
        mags.append(mag.ravel()); angs.append(ang.ravel())
    mag = np.concatenate(mags); ang = np.concatenate(angs)
    if mag.size == 0:
        return np.zeros(22, np.float32)
    hm, _ = np.histogram(mag, bins=8, range=(0, max(2.0, float(np.percentile(mag, 99)))))
    hm = hm / max(1, mag.size)
    ha, _ = np.histogram(ang, bins=8, range=(0, 2 * np.pi)); ha = ha / max(1, ang.size)
    return np.concatenate([[mag.mean(), mag.std(), np.percentile(mag, 90), mag.max(),
                            np.cos(ang).mean(), np.sin(ang).mean()], hm, ha]).astype(np.float32)


def process(row):
    sid = row['sample_id']
    vpath = row['video_path']
    if not os.path.isabs(vpath):
        vpath = os.path.join(ROOT, vpath)
    rec = dict(sample_id=sid, source_dataset=row['source_dataset'], split=row.get('split', ''),
               canonical_label=row.get('canonical_label', ''),
               canonical_label_id=row.get('canonical_label_id', ''),
               transcript=row.get('transcript', ''), video_path=vpath, n_frames=0, error='')
    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        rec['error'] = 'open_failed'; return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        rgb, gray = [], []
        if fps > 0 and total > 0:
            dur = total / fps
            n = max(2, min(N_FRAMES, int(round(dur * 2))))
            targets = sorted(set(int(round(t * fps)) for t in np.linspace(0, max(dur - 1 / fps, 0), n)))
            for t in [x for x in targets if 0 <= x < total]:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t - 1)); cap.grab()
                ok, fr = cap.retrieve()
                if ok and fr is not None and fr.size:
                    rgb.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                    gray.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 64)))
        if not rgb:
            rec['error'] = 'no_frames'; return rec
        np.savez_compressed(os.path.join(OUT, sid + '.npz'),
                            rgb=_embed_imgs(rgb), flow=_flow(gray), audio=_audio(vpath))
        rec['n_frames'] = len(rgb)
        return rec
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        return rec
    finally:
        cap.release()


def worker(args):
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
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--root', default='')
    a = ap.parse_args()
    global OUT, ROOT
    ROOT = a.root
    OUT = a.out
    os.makedirs(OUT, exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = {f[:-4] for f in os.listdir(OUT) if f.endswith('.npz')}
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to extract:', len(rows), 'done:', len(done), flush=True)
    if not rows:
        return
    chunks = [rows[i::a.workers] for i in range(a.workers)]
    tasks = [(i, c, os.path.join(OUT, f'meta_{i:02d}.jsonl')) for i, c in enumerate(chunks) if c]
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        for idx, n in pool.imap_unordered(worker, tasks):
            print(f'[w{idx}] {n} | {(time.time()-t0)/60:.1f} min', flush=True)
    print('done', flush=True)


if __name__ == '__main__':
    main()
