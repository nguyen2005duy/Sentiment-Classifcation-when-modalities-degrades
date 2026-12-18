"""Generic face-orientation + multi-face scan for arbitrary manifest CSV.

Manifest columns required: sample_id, source_dataset, split, video_path, canonical_label.
Per video: 2 FPS frames, MediaPipe Face Landmarker + YuNet hybrid detection,
solvePnP head pose, primary-face tracking, face counts.

Outputs per run dir:
  report.csv  (all videos, orientation + face-count stats)
  frontal_subset.csv, near_frontal_subset.csv, multi_face_subset.csv, single_face_near_frontal_subset.csv
"""
import argparse, csv, glob, json, math, os, sys, time
from multiprocessing import Pool

ROOT = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
MODEL = '/mnt/data/tools/face_models/face_landmarker.task'
YUNET = os.path.join(ROOT, 'downloads/detectors/face_detection_yunet_2023mar.onnx')

_LM = None
_YN = None


def _init():
    global _LM, _YN
    import cv2
    import numpy as np
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    b = mp_python.BaseOptions(model_asset_path=MODEL)
    _LM = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=b, running_mode=vision.RunningMode.IMAGE, num_faces=5,
        min_face_detection_confidence=0.5, min_face_presence_confidence=0.5))
    _YN = cv2.FaceDetectorYN.create(YUNET, '', (320, 320), 0.5, 0.3, 100)


def pose(lms, w, h):
    import cv2, math, numpy as np
    MP = np.array([[0.0, 0.0, 0.0], [0.0, -330.0, -65.0], [-225.0, 170.0, -135.0],
                   [225.0, 170.0, -135.0], [-150.0, -150.0, -125.0], [150.0, -150.0, -125.0]], np.float64)
    IDX = [1, 152, 33, 263, 61, 291]
    try:
        pts = np.array([[lms[i].x * w, lms[i].y * h] for i in IDX], np.float64)
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], np.float64)
        ok, rvec, _ = cv2.solvePnP(MP, pts, cam, np.zeros((4, 1)), flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        R = cv2.Rodrigues(rvec)[0]
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if roll > 90:
            roll -= 180
        elif roll < -90:
            roll += 180
        return yaw, pitch, roll
    except Exception:
        return None


def iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def process(row):
    import cv2
    import mediapipe as mp
    import numpy as np
    sid = row['sample_id']
    path = row['video_path']
    rec = dict(sample_id=sid, source_dataset=row['source_dataset'], split=row['split'],
               canonical_label=row.get('canonical_label', ''), video_path=path,
               sampled_frames=0, detected_frames=0, face_detection_rate=0.0, max_faces=0,
               mean_faces=0.0, multi_face_ratio=0.0, frontal_ratio=0.0, near_frontal_ratio=0.0,
               side_ratio=0.0, profile_ratio=0.0, mean_yaw=None, mean_pitch=None, mean_roll=None,
               orientation='undetected', single_face_clean=0, error='')
    if not os.path.isfile(path):
        rec['error'] = 'missing'; return rec
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        rec['error'] = 'open_failed'; return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_total <= 0:
            rec['error'] = 'bad_meta'; return rec
        dur = n_total / fps
        n = max(1, min(600, int(round(dur * 2))))
        times = np.linspace(0, max(dur - 1 / fps, 0), n)
        targets = sorted(set(int(round(t * fps)) for t in times))
        targets = [t for t in targets if 0 <= t < n_total]
        frames = []  # per sampled frame: list of dicts {cx,cy,area,yaw,pitch,roll}
        counts = []
        for t in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, t - 1))
            cap.grab()
            ok, fr = cap.retrieve()
            if ok and fr is not None and fr.size:
                h, w = fr.shape[:2]
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                res = _LM.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                dets = []
                for face in res.face_landmarks:
                    xs = [p.x for p in face]; ys = [p.y for p in face]
                    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                    q = pose(face, w, h)
                    if q is None:
                        continue
                    dets.append(dict(cx=(x0 + x1) / 2 * w, cy=(y0 + y1) / 2 * h,
                                     area=(x1 - x0) * (y1 - y0),
                                     bbox=(x0 * w, y0 * h, x1 * w, y1 * h),
                                     yaw=q[0], pitch=q[1], roll=q[2]))
                try:
                    _YN.setInputSize((w, h))
                    _, yf = _YN.detect(fr)
                    if yf is not None:
                        for f in yf:
                            fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                            if fw < 16 or fh < 16:
                                continue
                            box = (fx, fy, fx + fw, fy + fh)
                            if any(iou(box, d['bbox']) > 0.3 for d in dets):
                                continue
                            dets.append(dict(cx=fx + fw / 2, cy=fy + fh / 2,
                                             area=(fw * fh) / (w * h), bbox=box,
                                             yaw=None, pitch=None, roll=None))
                except Exception:
                    pass
                frames.append(dets)
                counts.append(len(dets))
        if not frames:
            rec['error'] = 'no_frames'; return rec
        n_f = len(frames)
        rec['sampled_frames'] = n_f
        rec['max_faces'] = int(max(counts))
        rec['mean_faces'] = float(sum(counts) / n_f)
        rec['multi_face_ratio'] = float(sum(1 for c in counts if c >= 2) / n_f)
        # primary track: greedy centroid tracking with diag-normalized distance
        tracks = []
        diag = math.hypot(720, 1280)
        for fidx, dets in enumerate(frames):
            for d in dets:
                best, bestd = None, 1e9
                for t in tracks:
                    if t['last'] >= fidx:
                        continue
                    last = t['items'][-1][1]
                    dist = math.hypot(d['cx'] - last['cx'], d['cy'] - last['cy']) / diag
                    if dist < 0.35 and dist < bestd:
                        best, bestd = t, dist
                if best is not None:
                    best['items'].append((fidx, d)); best['last'] = fidx
                else:
                    tracks.append({'items': [(fidx, d)], 'last': fidx})
        if not tracks:
            rec['orientation'] = 'undetected'; return rec
        max_area = max(float(np.median([it[1]['area'] for it in t['items']])) for t in tracks) or 1.0
        best_t, best_s = None, -1
        for t in tracks:
            cov = len({it[0] for it in t['items']}) / n_f
            med = float(np.median([it[1]['area'] for it in t['items']]))
            score = 0.6 * cov + 0.25 * (med / max_area)
            if score > best_s:
                best_s, best_t = score, t
        prim = [(i, d) for i, d in best_t['items'] if d['yaw'] is not None]
        rec['detected_frames'] = len(prim)
        rec['face_detection_rate'] = len(prim) / n_f
        if not prim:
            rec['orientation'] = 'undetected'; return rec
        yaws = np.array([d['yaw'] for _, d in prim]); pitches = np.array([d['pitch'] for _, d in prim])
        rolls = np.array([d['roll'] for _, d in prim]); ay = np.abs(yaws)
        rec['mean_yaw'] = float(yaws.mean()); rec['mean_pitch'] = float(pitches.mean())
        rec['mean_roll'] = float(rolls.mean())
        rec['frontal_ratio'] = float((ay <= 15).sum() / len(ay))
        rec['near_frontal_ratio'] = float((ay <= 30).sum() / len(ay))
        rec['side_ratio'] = float(((ay > 30) & (ay <= 60)).sum() / len(ay))
        rec['profile_ratio'] = float((ay > 60).sum() / len(ay))
        cnt = dict(frontal=int((ay <= 15).sum()), near_frontal=int(((ay > 15) & (ay <= 30)).sum()),
                   side=int(((ay > 30) & (ay <= 60)).sum()), profile=int((ay > 60).sum()))
        if rec['face_detection_rate'] < 0.7:
            rec['orientation'] = 'undetected'
        else:
            rec['orientation'] = max(cnt, key=cnt.get)
        rec['single_face_clean'] = int(rec['multi_face_ratio'] <= 0.10)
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
    idx, rows, shard = args
    with open(shard, 'a', encoding='utf-8') as w:
        for r in rows:
            w.write(json.dumps(process(r)) + '\n')
    return idx, len(rows)


def aggregate(manifest, outdir):
    rows = list(csv.DictReader(open(manifest, encoding='utf-8')))
    res = {}
    for p in glob.glob(os.path.join(outdir, 'shards', '*.jsonl')):
        for line in open(p, encoding='utf-8'):
            try:
                r = json.loads(line)
            except Exception:
                continue
            res[r['sample_id']] = r
    out = []
    for row in rows:
        r = res.get(row['sample_id'])
        if r is None:
            r = dict(sample_id=row['sample_id'], source_dataset=row['source_dataset'], split=row['split'],
                     canonical_label=row.get('canonical_label', ''), video_path=row['video_path'],
                     error='not_processed')
        out.append(r)
    fields = list(out[0].keys())
    os.makedirs(outdir, exist_ok=True)
    def wcsv(name, data):
        with open(os.path.join(outdir, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore'); w.writeheader(); w.writerows(data)
    wcsv('report.csv', out)
    det = [r for r in out if (r.get('face_detection_rate') or 0) >= 0.7]
    wcsv('frontal_subset.csv', [r for r in det if (r.get('frontal_ratio') or 0) >= 0.7])
    wcsv('near_frontal_subset.csv', [r for r in det if (r.get('near_frontal_ratio') or 0) >= 0.7])
    wcsv('multi_face_subset.csv', [r for r in out if (r.get('max_faces') or 0) >= 2])
    wcsv('single_face_near_frontal_subset.csv',
         [r for r in det if (r.get('near_frontal_ratio') or 0) >= 0.7 and r.get('single_face_clean') == 1])
    import collections
    print('rows:', len(out), 'datasets:', dict(collections.Counter(r['source_dataset'] for r in out)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--manifest', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, 'shards'), exist_ok=True)
    rows = list(csv.DictReader(open(a.manifest, encoding='utf-8')))
    done = set()
    for p in glob.glob(os.path.join(a.out, 'shards', '*.jsonl')):
        for line in open(p, encoding='utf-8'):
            try:
                done.add(json.loads(line)['sample_id'])
            except Exception:
                pass
    rows = [r for r in rows if r['sample_id'] not in done]
    print('to scan:', len(rows), 'done:', len(done), flush=True)
    if not rows:
        aggregate(a.manifest, a.out); return
    chunks = [rows[i::a.workers] for i in range(a.workers)]
    tasks = [(i, c, os.path.join(a.out, 'shards', f'shard_{i:02d}.jsonl')) for i, c in enumerate(chunks) if c]
    t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        for idx, n in pool.imap_unordered(worker, tasks):
            print(f'[{idx}] {n} {(time.time()-t0)/60:.1f} min', flush=True)
    aggregate(a.manifest, a.out)
    print('scan done', flush=True)


if __name__ == '__main__':
    main()
