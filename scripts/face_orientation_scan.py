"""Face-orientation filtering for the unified_multimodal_emotion dataset.

For every video in metadata/master_manifest.csv:
  * sample frames at 2 FPS;
  * detect faces with MediaPipe Face Landmarker (478 landmarks, up to 5 faces/frame);
  * estimate head pose (yaw/pitch/roll) with cv2.solvePnP (6 canonical points);
  * track faces across frames and select the PRIMARY face with a documented heuristic
    (temporal persistence > size > centrality; not simply the largest face);
  * aggregate video-level orientation statistics.

Original media/labels/splits are never modified. Results are written to
  unified_multimodal_emotion/metadata/face_orientation/
  unified_multimodal_emotion/reports/face_orientation_report.md

Usage:
  /mnt/data/tools/face_venv/bin/python scripts/face_orientation_scan.py            # scan + aggregate
  /mnt/data/tools/face_venv/bin/python scripts/face_orientation_scan.py --aggregate-only
  /mnt/data/tools/face_venv/bin/python scripts/face_orientation_scan.py --limit 200   # smoke test
"""
import os
os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

import argparse, csv, glob, json, math, sys, time, traceback
from multiprocessing import Pool

import numpy as np
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(ROOT, 'unified_multimodal_emotion')
MANIFEST = os.path.join(PKG, 'metadata/master_manifest.csv')
OUTDIR = os.path.join(PKG, 'metadata/face_orientation')
SHARD_DIR = os.path.join(OUTDIR, '_shards')
LOGDIR = os.path.join(ROOT, 'logs/face_orientation')
REPORT = os.path.join(PKG, 'reports/face_orientation_report.md')

N_WORKERS = 12
SAMPLE_FPS = 2.0
MAX_FRAMES = 600
MODEL_TASK = '/mnt/data/tools/face_models/face_landmarker.task'
YUNET_MODEL = '/mnt/data/duy-nguyen/additional_data/wav_transcript/downloads/detectors/face_detection_yunet_2023mar.onnx'

# 6 canonical 3D face points (mm; y up, z out of screen) and MediaPipe landmark indices
MODEL_POINTS = np.array([[0.0, 0.0, 0.0],           # nose tip (1)
                         [0.0, -330.0, -65.0],      # chin (152)
                         [-225.0, 170.0, -135.0],   # left eye outer corner (33)
                         [225.0, 170.0, -135.0],    # right eye outer corner (263)
                         [-150.0, -150.0, -125.0],  # left mouth corner (61)
                         [150.0, -150.0, -125.0]],  # right mouth corner (291)
                        dtype=np.float64)
LM_IDX = [1, 152, 33, 263, 61, 291]

TRACK_MAX_DIST = 0.35       # normalized by image diagonal
TRACK_WEIGHTS = dict(coverage=0.6, area=0.25, centrality=0.15)

_LANDMARKER = None
_YUNET = None


def _init_worker():
    global _LANDMARKER, _YUNET
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision
    base = mp_python.BaseOptions(model_asset_path=MODEL_TASK)
    opts = vision.FaceLandmarkerOptions(
        base_options=base, running_mode=vision.RunningMode.IMAGE,
        num_faces=5, min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
    _LANDMARKER = vision.FaceLandmarker.create_from_options(opts)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_MODEL, '', (320, 320), 0.5, 0.3, 50)


def _iou(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    return inter / (area_a + area_b - inter + 1e-9)


def _pose(lms, w, h):
    pts = np.array([[lms[i].x * w, lms[i].y * h] for i in LM_IDX], dtype=np.float64)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    try:
        ok, rvec, _ = cv2.solvePnP(MODEL_POINTS, pts, cam, np.zeros((4, 1)),
                                   flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            return None
        R = cv2.Rodrigues(rvec)[0]
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        if not all(math.isfinite(v) for v in (yaw, pitch, roll)):
            return None
        return yaw, pitch, roll
    except Exception:
        return None


def _process_video(row, root):
    """Return a record dict with orientation statistics (or a failure record)."""
    import cv2
    import mediapipe as mp
    video_path = os.path.join(root, row['video_path'])
    rec = dict(sample_id=row['sample_id'], source_dataset=row['source_dataset'],
               split=row['split'], original_split=row['original_split'],
               canonical_label=row['canonical_label'], video_path=row['video_path'],
               sampled_frames=0, primary_detected_frames=0, face_detection_rate=0.0,
               frontal_ratio=0.0, near_frontal_ratio=0.0, side_facing_ratio=0.0,
               profile_ratio=0.0, mean_yaw=None, mean_abs_yaw=None, mean_pitch=None,
               mean_roll=None, face_orientation='undetected', screen_facing=False,
               error='')
    if not os.path.isfile(video_path):
        rec['error'] = 'media_missing'
        return rec
    cap = cv2.VideoCapture(video_path)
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
        times = np.linspace(0.0, max(duration - 1.0 / fps, 0.0), n_samples)
        targets = set(int(round(t * fps)) for t in times)
        targets = set(i for i in targets if 0 <= i < n_total)
        if not targets:
            rec['error'] = 'no_frame_targets'
            return rec
        max_target = max(targets)
        frame_dets = []   # list per sampled frame: [{'cx','cy','area','yaw','pitch','roll'}]
        fi = 0
        while fi <= max_target:
            if not cap.grab():
                break
            if fi in targets:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size:
                    h, w = frame.shape[:2]
                    diag = math.hypot(w, h)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    res = _LANDMARKER.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                    dets = []
                    for face in res.face_landmarks:
                        xs = [p.x for p in face]; ys = [p.y for p in face]
                        x0n, x1n = min(xs), max(xs); y0n, y1n = min(ys), max(ys)
                        q = _pose(face, w, h)
                        if q is None:
                            continue
                        dets.append(dict(cx=(x0n + x1n) / 2 * w, cy=(y0n + y1n) / 2 * h,
                                         area=max(0.0, (x1n - x0n) * (y1n - y0n)),
                                         bbox=(x0n * w, y0n * h, x1n * w, y1n * h),
                                         yaw=q[0], pitch=q[1], roll=q[2],
                                         w=w, h=h, diag=diag))
                    # fallback / small-face detector: YuNet on the full frame, landmarker on crops.
                    # Only invoked when the primary detector found no face or only small (distant) faces,
                    # which keeps close-up videos fast while fixing wide-shot videos (MELD).
                    max_mp_area = max([d['area'] for d in dets], default=0.0)
                    need_fallback = (len(dets) == 0) or (max_mp_area < 0.05)
                    try:
                        _YUNET.setInputSize((w, h))
                        _, yfaces = _YUNET.detect(frame) if need_fallback else (None, None)
                        if yfaces is not None:
                            ylist = sorted(list(yfaces), key=lambda f: -(f[2] * f[3]))[:2]
                            for f in ylist:
                                fx, fy, fw, fh = float(f[0]), float(f[1]), float(f[2]), float(f[3])
                                fbox = (fx, fy, fx + fw, fy + fh)
                                if any(_iou(fbox, d['bbox']) > 0.3 for d in dets):
                                    continue
                                size = max(fw, fh) * 1.6
                                x0 = int(max(0, fx + fw / 2 - size / 2)); y0 = int(max(0, fy + fh / 2 - size / 2))
                                x1 = int(min(w, fx + fw / 2 + size / 2)); y1 = int(min(h, fy + fh / 2 + size / 2))
                                if x1 - x0 < 24 or y1 - y0 < 24:
                                    continue
                                crop = frame[y0:y1, x0:x1]
                                scale = max(1.0, 160.0 / min(crop.shape[:2]))
                                crop_s = cv2.resize(crop, (int(crop.shape[1] * scale), int(crop.shape[0] * scale)),
                                                    interpolation=cv2.INTER_CUBIC)
                                cres = _LANDMARKER.detect(mp.Image(
                                    image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop_s, cv2.COLOR_BGR2RGB)))
                                if not cres.face_landmarks:
                                    continue
                                q = _pose(cres.face_landmarks[0], crop_s.shape[1], crop_s.shape[0])
                                if q is None:
                                    continue
                                dets.append(dict(cx=fx + fw / 2, cy=fy + fh / 2, area=(fw * fh) / (w * h),
                                                 bbox=fbox, yaw=q[0], pitch=q[1], roll=q[2],
                                                 w=w, h=h, diag=diag))
                    except Exception:
                        pass
                    frame_dets.append(dets)
                else:
                    frame_dets.append([])
            fi += 1
        if not frame_dets:
            rec['error'] = 'no_frames_decoded'
            return rec
        n = len(frame_dets)
        # ---- track faces across sampled frames, then choose the primary track ----
        tracks = []  # list of {'items': [(frame_idx, det)], 'last': int}
        for fidx, dets in enumerate(frame_dets):
            for det in dets:
                best, bestd = None, 1e9
                for t in tracks:
                    if t['last'] >= fidx:
                        continue
                    last = t['items'][-1][1]
                    d = math.hypot(det['cx'] - last['cx'], det['cy'] - last['cy']) / max(det['diag'], 1.0)
                    if d < TRACK_MAX_DIST and d < bestd:
                        best, bestd = t, d
                if best is not None:
                    best['items'].append((fidx, det)); best['last'] = fidx
                else:
                    tracks.append(dict(items=[(fidx, det)], last=fidx))
        if not tracks:
            rec['sampled_frames'] = n
            rec['error'] = 'no_faces_detected'
            return rec
        # score tracks: persistence > median area > centrality
        max_med_area = max(float(np.median([it[1]['area'] for it in t['items']])) for t in tracks) or 1.0
        best_track, best_score = None, -1.0
        for t in tracks:
            cov = len({it[0] for it in t['items']}) / n
            med_area = float(np.median([it[1]['area'] for it in t['items']]))
            center_dist = float(np.mean([math.hypot(it[1]['cx'] - it[1]['w'] / 2, it[1]['cy'] - it[1]['h'] / 2)
                                         / (0.5 * it[1]['diag']) for it in t['items']]))
            score = (TRACK_WEIGHTS['coverage'] * cov
                     + TRACK_WEIGHTS['area'] * (med_area / max_med_area)
                     + TRACK_WEIGHTS['centrality'] * max(0.0, 1.0 - center_dist))
            if score > best_score:
                best_score, best_track = score, t
        prim = {fidx: det for fidx, det in best_track['items']}
        rec['sampled_frames'] = n
        rec['primary_detected_frames'] = len(prim)
        detected = len(prim)
        if detected == 0:
            rec['error'] = 'primary_face_never_detected'
            return rec
        rec['face_detection_rate'] = detected / n
        yaws = np.array([prim[i]['yaw'] for i in sorted(prim)])
        pitches = np.array([prim[i]['pitch'] for i in sorted(prim)])
        rolls = np.array([prim[i]['roll'] for i in sorted(prim)])
        ay = np.abs(yaws)
        rec['mean_yaw'] = float(yaws.mean())
        rec['mean_abs_yaw'] = float(ay.mean())
        rec['mean_pitch'] = float(pitches.mean())
        rec['mean_roll'] = float(rolls.mean())
        rec['frontal_ratio'] = float((ay <= 15).sum() / detected)
        rec['near_frontal_ratio'] = float((ay <= 30).sum() / detected)     # cumulative (criterion)
        rec['side_facing_ratio'] = float(((ay > 30) & (ay <= 60)).sum() / detected)
        rec['profile_ratio'] = float((ay > 60).sum() / detected)
        # video-level dominant class among detected frames
        counts = dict(frontal=int((ay <= 15).sum()),
                      near_frontal=int(((ay > 15) & (ay <= 30)).sum()),
                      side_facing=int(((ay > 30) & (ay <= 60)).sum()),
                      profile=int((ay > 60).sum()))
        if rec['face_detection_rate'] < 0.7:
            rec['face_orientation'] = 'undetected'
        else:
            rec['face_orientation'] = max(counts, key=counts.get)
        rec['screen_facing'] = bool(rec['face_detection_rate'] >= 0.7 and rec['near_frontal_ratio'] >= 0.7)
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
    chunk_idx, rows, root, shard_path, total = args
    done = 0
    t0 = time.time()
    with open(shard_path, 'a', encoding='utf-8') as out:
        for row in rows:
            rec = _process_video(row, root)
            out.write(json.dumps(rec) + '\n')
            done += 1
            if done % 50 == 0:
                out.flush()
    return chunk_idx, done, time.time() - t0


def _load_shard_results():
    results = {}
    for p in sorted(glob.glob(os.path.join(SHARD_DIR, 'shard_*.jsonl'))):
        for line in open(p, encoding='utf-8'):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            results[rec['sample_id']] = rec
    return results


def scan(limit=None):
    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(SHARD_DIR, exist_ok=True)
    os.makedirs(LOGDIR, exist_ok=True)
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    if limit:
        rows = rows[:limit]
    done = _load_shard_results()
    remaining = [r for r in rows if r['sample_id'] not in done]
    print(f'total manifest rows: {len(rows)} | already done: {len(rows)-len(remaining)} | remaining: {len(remaining)}', flush=True)
    if not remaining:
        return
    # contiguous chunks for resumability
    n_chunks = N_WORKERS * 2
    chunks = [remaining[i::n_chunks] for i in range(n_chunks)]
    tasks = []
    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        tasks.append((i, chunk, PKG, os.path.join(SHARD_DIR, f'shard_{i:03d}.jsonl'), len(remaining)))
    t0 = time.time()
    completed = 0
    with Pool(processes=N_WORKERS, initializer=_init_worker) as pool:
        for chunk_idx, n_done, dt in pool.imap_unordered(_process_chunk, tasks):
            completed += n_done
            el = time.time() - t0
            rate = completed / el if el > 0 else 0
            eta = (len(remaining) - completed) / rate if rate > 0 else 0
            print(f'[shard {chunk_idx:03d}] +{n_done} videos ({dt:.1f}s) | total {completed}/{len(remaining)} '
                  f'| {rate:.1f} videos/s | ETA {eta/60:.1f} min', flush=True)
    print('scan done', flush=True)


def aggregate():
    import pandas as pd
    rows = list(csv.DictReader(open(MANIFEST, encoding='utf-8')))
    res = _load_shard_results()
    recs = []
    for r in rows:
        rec = res.get(r['sample_id'])
        if rec is None:
            rec = dict(sample_id=r['sample_id'], source_dataset=r['source_dataset'], split=r['split'],
                       original_split=r['original_split'], canonical_label=r['canonical_label'],
                       video_path=r['video_path'], sampled_frames=0, primary_detected_frames=0,
                       face_detection_rate=0.0, frontal_ratio=0.0, near_frontal_ratio=0.0,
                       side_facing_ratio=0.0, profile_ratio=0.0, mean_yaw=None, mean_abs_yaw=None,
                       mean_pitch=None, mean_roll=None, face_orientation='undetected',
                       screen_facing=False, error='not_processed')
        recs.append(rec)
    df = pd.DataFrame(recs)
    df['screen_facing'] = df['screen_facing'].astype(bool)
    cols = ['sample_id', 'source_dataset', 'split', 'original_split', 'canonical_label',
            'face_detection_rate', 'frontal_ratio', 'near_frontal_ratio', 'side_facing_ratio',
            'profile_ratio', 'mean_yaw', 'mean_abs_yaw', 'mean_pitch', 'mean_roll',
            'face_orientation', 'screen_facing', 'sampled_frames', 'primary_detected_frames',
            'video_path', 'error']
    df = df[cols].sort_values('sample_id').reset_index(drop=True)
    os.makedirs(OUTDIR, exist_ok=True)
    df.to_csv(os.path.join(OUTDIR, 'face_orientation_report.csv'), index=False)
    det_ok = df['face_detection_rate'] >= 0.7
    frontal = det_ok & (df['frontal_ratio'] >= 0.7)
    near = det_ok & (df['near_frontal_ratio'] >= 0.7)
    undet = ~det_ok
    nonfront = det_ok & ~near
    df[frontal].to_csv(os.path.join(OUTDIR, 'frontal_subset.csv'), index=False)
    df[near].to_csv(os.path.join(OUTDIR, 'near_frontal_subset.csv'), index=False)
    df[nonfront].to_csv(os.path.join(OUTDIR, 'non_frontal_subset.csv'), index=False)
    df[undet].to_csv(os.path.join(OUTDIR, 'undetected_subset.csv'), index=False)
    # failure log
    fails = df[df['error'].astype(str).str.len() > 0]
    fails.to_csv(os.path.join(LOGDIR, 'failed_videos.csv'), index=False)
    # report
    def pct(a, b):
        return 100.0 * a / b if b else 0.0
    total = len(df)
    lines = []
    lines.append('# Face-orientation filtering report\n')
    lines.append(f'**Generated:** {time.strftime("%Y-%m-%d %H:%M:%S")} · **Videos processed:** {total}\n')
    lines.append('## Method\n')
    lines.append('- MediaPipe Face Landmarker (478 landmarks, up to 5 faces/frame), frames sampled at **2 FPS**.')
    lines.append('- Head pose per detected face: `cv2.solvePnP` with 6 canonical 3D points (nose, chin, eye corners, mouth corners).')
    lines.append('- Primary face chosen by temporal persistence (0.6) + median face area (0.25) + centrality (0.15), **not simply the largest face**; active-speaker identity is not validated.')
    lines.append('- Frontal: |yaw| ≤ 15°; near-frontal: |yaw| ≤ 30°; side-facing: 30° < |yaw| ≤ 60°; profile: |yaw| > 60°.')
    lines.append('- Frontal subset: detection-rate ≥ 70% and frontal-ratio ≥ 70%. Near-frontal subset: detection-rate ≥ 70% and near-frontal-ratio ≥ 70%.\n')
    lines.append('## 1. Total and orientation classification\n')
    lines.append('| Class | Videos | % of all |')
    lines.append('|---|---:|---:|')
    for cls in ('frontal', 'near_frontal', 'side_facing', 'profile', 'undetected'):
        n = int((df['face_orientation'] == cls).sum())
        lines.append(f'| {cls} | {n:,} | {pct(n,total):.2f}% |')
    lines.append('')
    lines.append('Per-frame yaw aggregation (video-level means of primary-face frames):\n')
    for col in ('face_detection_rate', 'frontal_ratio', 'near_frontal_ratio', 'side_facing_ratio', 'mean_abs_yaw'):
        s = df[col].dropna()
        lines.append(f'- `{col}`: mean {s.mean():.3f} · median {s.median():.3f} · p10 {s.quantile(.1):.3f} · p90 {s.quantile(.9):.3f}')
    lines.append('')
    lines.append('## 2. Retained samples\n')
    lines.append(f'- Frontal subset: **{int(frontal.sum()):,}** videos ({pct(frontal.sum(),total):.2f}%)')
    lines.append(f'- Near-frontal subset: **{int(near.sum()):,}** videos ({pct(near.sum(),total):.2f}%)')
    lines.append(f'- Non-frontal (detected but fails near-frontal): **{int(nonfront.sum()):,}**')
    lines.append(f'- Undetected (detection rate < 70% or decode failure): **{int(undet.sum()):,}**')
    lines.append(f'- Decode/detection failures logged: **{len(fails):,}**\n')
    for name, mask in (('frontal', frontal), ('near_frontal', near)):
        lines.append(f'### {name} subset — retained per source dataset and split\n')
        t = df[mask]
        lines.append('| Dataset | All | train | validation | test |')
        lines.append('|---|---:|---:|---:|---:|')
        for ds in sorted(df['source_dataset'].unique()):
            d = t[t['source_dataset'] == ds]
            a = df[df['source_dataset'] == ds]
            lines.append(f'| {ds} | {len(d):,} / {len(a):,} | '
                         f'{int((d["split"]=="train").sum()):,} | '
                         f'{int((d["split"]=="validation").sum()):,} | '
                         f'{int((d["split"]=="test").sum()):,} |')
        lines.append('')
    lines.append('## 3. Examples requiring manual review\n')
    border = df[det_ok & ((df['near_frontal_ratio'] - 0.7).abs() < 0.06)].sort_values('near_frontal_ratio')
    lines.append('Borderline near-frontal ratio (0.64-0.76):\n')
    for _, r in border.head(10).iterrows():
        lines.append(f"- `{r['sample_id']}` ({r['source_dataset']}, {r['split']}): near-frontal {r['near_frontal_ratio']:.2f}, "
                     f"yaw̄ {r['mean_yaw']:.1f}°, detection {r['face_detection_rate']:.2f}")
    high_pitch = df[det_ok].sort_values('mean_abs_yaw', ascending=False).head(10)
    lines.append('\nHighest mean |yaw| among detected videos:\n')
    for _, r in high_pitch.iterrows():
        lines.append(f"- `{r['sample_id']}` ({r['source_dataset']}): |yaw| {r['mean_abs_yaw']:.1f}°, "
                     f"frontal {r['frontal_ratio']:.2f}, class `{r['face_orientation']}`")
    undet = df[undet]
    lines.append('\nUndetected examples (low detection rate):\n')
    for _, r in undet.head(10).iterrows():
        lines.append(f"- `{r['sample_id']}` ({r['source_dataset']}): detection {r['face_detection_rate']:.2f}, error `{r['error']}`")
    lines.append('\n## 4. Limitations\n')
    lines.append('- Head orientation is not eye gaze; yaw sign may be mirrored by the picture convention (filtering uses |yaw|).')
    lines.append('- Primary-face heuristic uses temporal persistence, size and centrality; it is not a validated active-speaker detector, so MELD multi-person clips can be misassigned.')
    lines.append('- Very small faces, extreme poses, occlusion and motion blur can yield unreliable `solvePnP` estimates; those frames lower the video-level ratios.')
    lines.append('- MediaPipe IMAGE mode (stateless): deterministic per frame, but no temporal smoothing of landmarks.')
    lines.append('- No original media was modified; subsets are joins on `sample_id`, splits unchanged.')
    with open(REPORT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('aggregate done')
    print(f'total={total} frontal={int(frontal.sum())} near={int(near.sum())} nonfrontal={int(nonfront.sum())} undetected={int(undet.sum())} fails={len(fails)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--aggregate-only', action='store_true')
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    if a.aggregate_only:
        aggregate()
    else:
        scan(a.limit)
        aggregate()
