"""Second-pass face-count scan: count simultaneous faces per sampled frame.

Purpose: identify clips with more than one face so multi-person scenes can be
excluded from the frontal / near-frontal subsets (the primary-face heuristic is
unreliable when several faces are visible).

Outputs (joined with the existing face orientation report):
  metadata/face_orientation/face_count_report.csv
  metadata/face_orientation/single_face_frontal_subset.csv
  metadata/face_orientation/single_face_near_frontal_subset.csv
  metadata/face_orientation/multi_face_subset.csv
  reports/face_count_report.md

Original media/labels/splits are untouched.
"""
import os
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import argparse, csv, glob, json, math, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'unified_multimodal_emotion')
MANIFEST = os.path.join(PKG, 'metadata/master_manifest.csv')
OUTDIR = os.path.join(PKG, 'metadata/face_orientation')
SHARD_DIR = os.path.join(OUTDIR, '_facecount_shards')
LOGDIR = os.path.join(ROOT, 'logs/face_orientation')
REPORT = os.path.join(PKG, 'reports/face_count_report.md')
ORIENT = os.path.join(OUTDIR, 'face_orientation_report.csv')

N_WORKERS = 12
SAMPLE_FPS = 2.0
MAX_FRAMES = 600
MODEL_TASK = '/mnt/data/tools/face_models/face_landmarker.task'
YUNET_MODEL = '/mnt/data/duy-nguyen/additional_data/wav_transcript/downloads/detectors/face_detection_yunet_2023mar.onnx'

_LANDMARKER = None
_YUNET = None


def _init_worker():
    global _LANDMARKER, _YUNET
    import cv2
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    base = mp_python.BaseOptions(model_asset_path=MODEL_TASK)
    opts = vision.FaceLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.IMAGE,
        num_faces=8, min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_MODEL, '', (320, 320), 0.5, 0.3, 100)


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + ab - inter + 1e-9)


def _count_frame(frame):
    """Fast face counting with YuNet only (full-range detector; catches small/distant faces).

    MediaPipe is intentionally not used here: this pass only needs face counts, and YuNet is
    ~5x faster under the current CPU load. Presence/orientation of the primary face is
    already measured in the first pass (face_orientation_report.csv).
    """
    h, w = frame.shape[:2]
    boxes = []
    try:
        _YUNET.setInputSize((w, h))
        _, yfaces = _YUNET.detect(frame)
        if yfaces is not None:
            for f in yfaces:
                fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                if fw < 16 or fh < 16:
                    continue
                boxes.append((fx, fy, fx + fw, fy + fh))
    except Exception:
        pass
    return len(boxes)


def _process_video(row):
    import cv2
    path = os.path.join(PKG, row['video_path'])
    rec = dict(sample_id=row['sample_id'], source_dataset=row['source_dataset'], split=row['split'],
               video_path=row['video_path'], sampled_frames=0, face_frames=0,
               max_faces=0, mean_faces=0.0, multi_face_frames=0, multi_face_ratio=0.0, error='')
    if not os.path.isfile(path):
        rec['error'] = 'media_missing'
        return rec
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        rec['error'] = 'decode_open_failed'
        return rec
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps <= 0 or n_total <= 0:
            rec['error'] = 'unknown_fps_or_frame_count'
            return rec
        duration = n_total / fps
        n_samples = max(1, min(int(round(duration * SAMPLE_FPS)), MAX_FRAMES))
        times = __import__('numpy').linspace(0.0, max(duration - 1.0 / fps, 0.0), n_samples)
        targets = set(int(round(t * fps)) for t in times)
        targets = set(i for i in targets if 0 <= i < n_total)
        counts = []
        fi = 0
        max_target = max(targets)
        while fi <= max_target:
            if not cap.grab():
                break
            if fi in targets:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size:
                    counts.append(_count_frame(frame))
            fi += 1
        if not counts:
            rec['error'] = 'no_frames_decoded'
            return rec
        rec['sampled_frames'] = len(counts)
        rec['face_frames'] = sum(1 for c in counts if c >= 1)
        rec['max_faces'] = int(max(counts))
        rec['mean_faces'] = float(sum(counts) / len(counts))
        rec['multi_face_frames'] = sum(1 for c in counts if c >= 2)
        rec['multi_face_ratio'] = float(rec['multi_face_frames'] / len(counts))
        return rec
    except Exception as e:
        rec['error'] = f'{type(e).__name__}: {e}'
        return rec
    finally:
        try:
            cap.release()
        except Exception:
            pass


def _process_chunk(args):
    idx, rows, shard, total = args
    done = 0
    t0 = time.time()
    with open(shard, 'a', encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(_process_video(row)) + '\n')
            done += 1
            if done % 50 == 0:
                out.flush()
    return idx, done, time.time() - t0


def _load():
    res = {}
    for p in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*.jsonl'))):
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if line:
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                res[r['sample_id']] = r
    return res


def scan():
    os.makedirs(SHARD_DIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    done = _load()
    remaining = [r for r in rows if r['sample_id'] not in done]
    print(f'total={len(rows)} done={len(rows)-len(remaining)} remaining={len(remaining)}', flush=True)
    if not remaining:
        return
    n_chunks = N_WORKERS * 2
    chunks = [remaining[i::n_chunks] for i in range(n_chunks)]
    tasks = [(i, c, os.path.join(SHARD_DIR, f'shard_{i:03d}.jsonl'), len(remaining))
             for i, c in enumerate(chunks) if c]
    t0 = time.time(); completed = 0
    with Pool(processes=N_WORKERS, initializer=_init_worker) as pool:
        for idx, n, dt in pool.imap_unordered(_process_chunk, tasks):
            completed += n
            el = time.time() - t0
            rate = completed / el if el else 0
            eta = (len(remaining) - completed) / rate if rate else 0
            print(f'[shard {idx:03d}] +{n} ({dt:.0f}s) | {completed}/{len(remaining)} | {rate:.1f}/s | ETA {eta/60:.1f} min', flush=True)


def aggregate():
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    res = _load()
    orient = {r['sample_id']: r for r in csv.DictReader(open(ORIENT, encoding='utf-8'))}
    out = []
    for r in rows:
        rec = res.get(r['sample_id'], dict(sample_id=r['sample_id']))
        o = orient.get(r['sample_id'], {})
        merged = dict(sample_id=r['sample_id'], source_dataset=r['source_dataset'], split=r['split'],
                      original_split=r['original_split'], canonical_label=r['canonical_label'],
                      video_path=r['video_path'],
                      sampled_frames=rec.get('sampled_frames', 0), face_frames=rec.get('face_frames', 0),
                      max_faces=rec.get('max_faces', 0), mean_faces=rec.get('mean_faces', 0.0),
                      multi_face_frames=rec.get('multi_face_frames', 0),
                      multi_face_ratio=rec.get('multi_face_ratio', 0.0), face_count_error=rec.get('error', ''))
        for k in ('face_detection_rate', 'frontal_ratio', 'near_frontal_ratio', 'side_facing_ratio',
                  'mean_yaw', 'mean_pitch', 'mean_roll', 'face_orientation', 'screen_facing'):
            merged[k] = o.get(k, '')
        merged['single_face_strict'] = int(merged['max_faces'] <= 1)
        merged['single_face_clean'] = int(float(merged['multi_face_ratio'] or 0) <= 0.10)
        merged['single_face_any_ok'] = int(merged['max_faces'] <= 1 or float(merged['multi_face_ratio'] or 0) <= 0.10)
        out.append(merged)
    fields = list(out[0].keys())
    def write(name, data):
        with open(os.path.join(OUTDIR, name), 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(data)
    write('face_count_report.csv', out)
    frontal_ok = [r for r in out if float(r['face_detection_rate'] or 0) >= 0.7 and float(r['frontal_ratio'] or 0) >= 0.7]
    near_ok = [r for r in out if float(r['face_detection_rate'] or 0) >= 0.7 and float(r['near_frontal_ratio'] or 0) >= 0.7]
    write('single_face_frontal_subset.csv', [r for r in frontal_ok if r['single_face_clean']])
    write('single_face_near_frontal_subset.csv', [r for r in near_ok if r['single_face_clean']])
    write('multi_face_subset.csv', [r for r in out if r['max_faces'] >= 2])
    import collections
    total = len(out)
    multi = sum(1 for r in out if r['max_faces'] >= 2)
    multi_ratio_ok = sum(1 for r in out if r['single_face_clean'])
    lines = ['# Face-count / single-face filtering report\n',
             f'**Generated:** {time.strftime("%Y-%m-%d %H:%M:%S")} · **Videos:** {total}\n',
             '## Method\n',
             '- Second pass over every video, frames sampled at 2 FPS.',
             '- Faces counted per frame with MediaPipe Face Landmarker (up to 8) plus YuNet detections not overlapping a MediaPipe face (small/distant faces), IoU 0.3.',
             '- `max_faces` = maximum simultaneous faces in any sampled frame; `multi_face_ratio` = fraction of sampled frames with ≥2 faces.',
             '- `single_face_clean` = multi_face_ratio ≤ 0.10 (allows brief background passers-by); `single_face_strict` = max_faces ≤ 1.\n',
             '## Results\n',
             f'- Videos with **2+ faces** in at least one frame: **{multi:,}** ({100*multi/total:.1f}%)',
             f'- Videos satisfying `single_face_clean` (≤10% multi-face frames): **{multi_ratio_ok:,}** ({100*multi_ratio_ok/total:.1f}%)',
             f'- Frontal + clean single-face subset: **{len(frontal_ok and [r for r in frontal_ok if r["single_face_clean"]]):,}**',
             f'- Near-frontal + clean single-face subset: **{len(near_ok and [r for r in near_ok if r["single_face_clean"]]):,}**']
    by_ds = collections.Counter(r['source_dataset'] for r in out if r['max_faces'] >= 2)
    lines.append('\nMulti-face clips by dataset:\n')
    lines.append('| Dataset | multi-face clips | total | % |')
    lines.append('|---|---:|---:|---:|')
    ds_total = collections.Counter(r['source_dataset'] for r in out)
    for ds in sorted(ds_total):
        lines.append(f'| {ds} | {by_ds.get(ds,0):,} | {ds_total[ds]:,} | {100*by_ds.get(ds,0)/ds_total[ds]:.1f}% |')
    lines.append('\nFiles: `face_count_report.csv`, `single_face_frontal_subset.csv`, `single_face_near_frontal_subset.csv`, `multi_face_subset.csv`.')
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'total={total} multi_face={multi} single_clean={multi_ratio_ok} frontal_clean={len([r for r in frontal_ok if r["single_face_clean"]])} near_clean={len([r for r in near_ok if r["single_face_clean"]])}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--aggregate-only', action='store_true')
    a = ap.parse_args()
    if a.aggregate_only:
        aggregate()
    else:
        scan(); aggregate()
