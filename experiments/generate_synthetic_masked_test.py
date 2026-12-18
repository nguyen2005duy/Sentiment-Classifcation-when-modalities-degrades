"""Synthetic Masked-Face Test Data Generator (realistic multi-style masks + optional audio muffling).

Generates held-out masked test videos from test-split manifests (e.g. unified_multimodal_emotion_v2
test.csv or CMU-MOSI test) without modifying any original media.

Mask styles (landmark-aligned via YuNet 5-point landmarks):
  - surgical_blue : pleated light-blue surgical mask with shading & illumination matching
  - n95_white     : higher-coverage contoured white/off-white N95 mask
  - fabric_dark   : dark charcoal cloth mask with subtle fabric texture
  - partial_nose  : mask worn below nose tip (mouth/chin only)

Audio option:
  - --muffle-audio : applies realistic physical-mask acoustic attenuation via ffmpeg
                     (highshelf -8 dB at 2.8 kHz + lowpass at 4.2 kHz)
"""
import argparse
import csv
import json
import os
import subprocess
import tempfile
from multiprocessing import Pool

import cv2
import numpy as np

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
YUNET_PATH = os.path.join(PROJ, 'downloads/detectors/face_detection_yunet_2023mar.onnx')
_YUNET = None
_CFG = {}


def _init_worker(cfg):
    global _YUNET, _CFG
    _CFG = cfg
    cv2.setNumThreads(1)
    _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, '', (320, 320), 0.5, 0.3, 50)


def _mask_polygon_from_face(face, style):
    """Build landmark-aligned mask polygon from YuNet 15-value detection vector."""
    x, y, bw, bh = face[0:4]
    re_x, re_y = face[4], face[5]
    le_x, le_y = face[6], face[7]
    nose_x, nose_y = face[8], face[9]
    rm_x, rm_y = face[10], face[11]
    lm_x, lm_y = face[12], face[13]

    eye_y = 0.5 * (re_y + le_y)
    mouth_y = 0.5 * (rm_y + lm_y)
    chin_y = y + bh * 1.08
    left_cheek_x = x - bw * 0.04
    right_cheek_x = x + bw * 1.04

    if style == 'n95_white':
        bridge_y = eye_y + 0.38 * (nose_y - eye_y)
        cheek_y = eye_y + 0.58 * (nose_y - eye_y)
    elif style == 'partial_nose':
        bridge_y = nose_y + 0.35 * (mouth_y - nose_y)
        cheek_y = bridge_y + 0.05 * bh
    else:  # surgical_blue, fabric_dark
        bridge_y = eye_y + 0.58 * (nose_y - eye_y)
        cheek_y = eye_y + 0.72 * (nose_y - eye_y)

    pts = np.array([
        [nose_x, bridge_y],
        [right_cheek_x, cheek_y],
        [x + bw * 0.95, y + bh * 0.88],
        [nose_x, chin_y],
        [x + bw * 0.05, y + bh * 0.88],
        [left_cheek_x, cheek_y],
    ], dtype=np.float32)
    return pts


def _render_realistic_mask(frame, face, style, rng):
    """Overlay a textured, illumination-matched mask polygon onto frame (in-place copy)."""
    out = frame.copy()
    h, w = out.shape[:2]
    pts = _mask_polygon_from_face(face, style)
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

    # Match local illumination from surrounding face region
    fx0, fy0 = max(0, int(face[0])), max(0, int(face[1]))
    fx1, fy1 = min(w, int(face[0] + face[2])), min(h, int(face[1] + face[3]))
    face_luma = float(cv2.cvtColor(out[fy0:fy1, fx0:fx1], cv2.COLOR_BGR2GRAY).mean()) if (fx1 > fx0 and fy1 > fy0) else 128.0
    illum = np.clip(face_luma / 135.0, 0.55, 1.35)

    # Base BGR color per style
    if style == 'surgical_blue':
        base_bgr = np.array([225, 185, 130], dtype=np.float32) * illum
    elif style == 'n95_white':
        base_bgr = np.array([228, 228, 224], dtype=np.float32) * illum
    elif style == 'fabric_dark':
        base_bgr = np.array([48, 45, 44], dtype=np.float32) * illum
    else:  # partial_nose (surgical light blue)
        base_bgr = np.array([220, 180, 128], dtype=np.float32) * illum

    patch = np.ones((mh, mw, 3), dtype=np.float32) * base_bgr.reshape(1, 1, 3)

    # Cylindrical horizontal shading (brighter at nose center, darker at cheeks)
    gx = np.linspace(-1.0, 1.0, mw, dtype=np.float32)
    cyl = (1.0 - 0.18 * (gx ** 2)).reshape(1, mw, 1)
    patch *= cyl

    # Horizontal pleats for surgical / partial_nose
    if style in ('surgical_blue', 'partial_nose'):
        gy = np.linspace(0, 3.0 * np.pi, mh, dtype=np.float32)
        pleat = (1.0 + 0.06 * np.sin(gy * 2.0)).reshape(mh, 1, 1)
        patch *= pleat
    elif style == 'n95_white':
        # Subtle central vertical seam
        seam = (1.0 - 0.06 * np.exp(-((gx * 8.0) ** 2))).reshape(1, mw, 1)
        patch *= seam
    elif style == 'fabric_dark':
        # Subtle woven texture noise
        noise = rng.normal(0.0, 4.5, size=(mh, mw, 1)).astype(np.float32)
        patch += noise

    patch = np.clip(patch, 0, 255).astype(np.uint8)

    # Soft edge feathering for natural boundary blending
    sub_mask = mask[y0:y1, x0:x1].astype(np.float32) / 255.0
    sub_mask = cv2.GaussianBlur(sub_mask, (5, 5), 0)[..., None]
    roi = out[y0:y1, x0:x1].astype(np.float32)
    blended = patch.astype(np.float32) * sub_mask + roi * (1.0 - sub_mask)
    out[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(np.uint8)

    # Draw subtle elastic ear loops for surgical/fabric styles
    if style in ('surgical_blue', 'fabric_dark', 'partial_nose'):
        loop_col = (210, 210, 210) if style != 'fabric_dark' else (40, 40, 40)
        cv2.line(out, (int(pts[5, 0]), int(pts[5, 1])), (max(0, int(pts[5, 0] - face[2] * 0.15)), int(pts[5, 1] - face[3] * 0.08)), loop_col, 1, cv2.LINE_AA)
        cv2.line(out, (int(pts[1, 0]), int(pts[1, 1])), (min(w - 1, int(pts[1, 0] + face[2] * 0.15)), int(pts[1, 1] - face[3] * 0.08)), loop_col, 1, cv2.LINE_AA)

    return out


def _process_one(task):
    row, style = task
    sid = row['sample_id']
    vpath = row['video_path']
    if not os.path.isabs(vpath):
        vpath = os.path.join(_CFG['root'], vpath)

    out_dir = os.path.join(_CFG['out_dir'], 'videos', style)
    os.makedirs(out_dir, exist_ok=True)
    out_mp4 = os.path.join(out_dir, f'{sid}__{style}.mp4')
    if os.path.abspath(out_mp4) == os.path.abspath(vpath):
        return dict(sample_id=sid, style=style, ok=0, error='refuse_overwrite_source')

    if os.path.exists(out_mp4) and not _CFG['overwrite']:
        return dict(sample_id=sid, style=style, ok=1, out_path=out_mp4, skipped=1,
                    det_rate=-1.0, source_dataset=row.get('source_dataset', ''),
                    canonical_label=row.get('canonical_label', ''),
                    canonical_label_id=row.get('canonical_label_id', ''),
                    transcript=row.get('transcript', ''), split=row.get('split', ''))

    cap = cv2.VideoCapture(vpath)
    if not cap.isOpened():
        return dict(sample_id=sid, style=style, ok=0, error='open_failed')

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if w <= 0 or h <= 0:
        cap.release()
        return dict(sample_id=sid, style=style, ok=0, error='bad_dims')

    rng = np.random.RandomState(abs(hash((sid, style))) % (2**31 - 1))
    tmp_vid = tempfile.NamedTemporaryFile(suffix='.mp4', delete=False, dir=out_dir).name
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(tmp_vid, fourcc, fps, (w, h))

    n_frames, n_det = 0, 0
    last_face = None
    miss_streak = 0
    try:
        while True:
            ok, fr = cap.read()
            if not ok or fr is None:
                break
            n_frames += 1
            _YUNET.setInputSize((w, h))
            _, faces = _YUNET.detect(fr)
            if faces is not None and len(faces) > 0:
                f = max(faces, key=lambda z: z[2] * z[3]).astype(np.float32)
                if last_face is not None:
                    f = 0.7 * f + 0.3 * last_face
                last_face = f
                miss_streak = 0
                n_det += 1
                fr_out = _render_realistic_mask(fr, f, style, rng)
            elif last_face is not None and miss_streak < 5:
                miss_streak += 1
                fr_out = _render_realistic_mask(fr, last_face, style, rng)
            else:
                # Never leave undetected frames silently unmasked in a masked benchmark
                fr_out = np.zeros_like(fr)
            writer.write(fr_out)
    finally:
        cap.release()
        writer.release()

    if n_frames == 0:
        os.unlink(tmp_vid)
        return dict(sample_id=sid, style=style, ok=0, error='zero_frames')

    # Mux original or muffled audio into final H.264 mp4
    cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-threads', '1', '-i', tmp_vid, '-i', vpath,
           '-map', '0:v:0', '-map', '1:a:0?', '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '23', '-threads', '1']
    if _CFG['muffle_audio']:
        cmd += ['-af', 'highshelf=f=2800:g=-8:width_type=q:w=0.7,lowpass=f=4200', '-c:a', 'aac', '-b:a', '128k']
    else:
        cmd += ['-c:a', 'copy']
    cmd += ['-shortest', out_mp4]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    os.unlink(tmp_vid)
    if proc.returncode != 0:
        return dict(sample_id=sid, style=style, ok=0, error=f'ffmpeg_fail:{proc.stderr.decode(errors="ignore")[:120]}')

    return dict(
        sample_id=f'{sid}__{style}',
        base_sample_id=sid,
        source_dataset=row.get('source_dataset', ''),
        split=row.get('split', 'test'),
        mask_style=style,
        audio_muffled=int(_CFG['muffle_audio']),
        det_rate=round(n_det / max(n_frames, 1), 4),
        video_path=os.path.relpath(out_mp4, _CFG['out_dir']),
        canonical_label=row.get('canonical_label', ''),
        canonical_label_id=row.get('canonical_label_id', ''),
        transcript=row.get('transcript', ''),
        ok=1,
    )


def main():
    ap = argparse.ArgumentParser(description='Generate synthetic realistic masked-face test videos.')
    ap.add_argument('--manifest', default=os.path.join(PROJ, 'unified_multimodal_emotion_v2/metadata/near_frontal/test.csv'))
    ap.add_argument('--root', default=os.path.join(PROJ, 'unified_multimodal_emotion_v2'))
    ap.add_argument('--out-dir', default=os.path.join(PROJ, 'data/synthetic_test/v2_near_frontal_masked'))
    ap.add_argument('--styles', nargs='+', default=['surgical_blue', 'n95_white', 'fabric_dark', 'partial_nose'],
                    choices=['surgical_blue', 'n95_white', 'fabric_dark', 'partial_nose'])
    ap.add_argument('--muffle-audio', action='store_true', help='Apply physical-mask low-pass audio attenuation')
    ap.add_argument('--limit', type=int, default=0, help='Max base clips to synthesize (0 = all)')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--allow-non-test', action='store_true', help='Override test-only safety guard')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rows = list(csv.DictReader(open(args.manifest, encoding='utf-8')))
    if not args.allow_non_test:
        non_test = [r for r in rows if r.get('split', 'test') != 'test']
        if non_test:
            raise ValueError(f'Refusing to synthesize non-test rows ({len(non_test)} found). Pass --allow-non-test to override.')

    if args.limit > 0:
        rows = rows[:args.limit]

    tasks = [(r, st) for r in rows for st in args.styles]
    print(f'Synthesizing {len(tasks)} masked test clips ({len(rows)} base x {len(args.styles)} styles, muffle_audio={args.muffle_audio})...', flush=True)

    cfg = dict(root=args.root, out_dir=args.out_dir, muffle_audio=args.muffle_audio, overwrite=args.overwrite)
    with Pool(processes=args.workers, initializer=_init_worker, initargs=(cfg,)) as pool:
        results = list(pool.imap_unordered(_process_one, tasks, chunksize=4))

    ok_rows = [r for r in results if r.get('ok') == 1]
    fail_rows = [r for r in results if r.get('ok') != 1]
    man_out = os.path.join(args.out_dir, 'synthetic_test_manifest.csv')
    fields = ['sample_id', 'base_sample_id', 'source_dataset', 'split', 'mask_style',
              'audio_muffled', 'det_rate', 'video_path', 'canonical_label', 'canonical_label_id', 'transcript']
    with open(man_out, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        for r in sorted(ok_rows, key=lambda x: x.get('sample_id', '')):
            w.writerow(r)

    meta_out = os.path.join(args.out_dir, 'generation_summary.json')
    with open(meta_out, 'w', encoding='utf-8') as f:
        json.dump(dict(manifest=args.manifest, n_base=len(rows), styles=args.styles,
                       muffle_audio=args.muffle_audio, n_ok=len(ok_rows), n_fail=len(fail_rows),
                       sample_errors=fail_rows[:20]), f, indent=2)
    print(f'Done: {len(ok_rows)} ok, {len(fail_rows)} failed -> {man_out}', flush=True)


if __name__ == '__main__':
    main()
