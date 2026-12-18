"""Encode paired mouth and eye occlusions with identical area and texture."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import islice, repeat
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForImageClassification

from extract_micro_fer_gpu import _decode_clip, _gpu_encode_batch, _init_cpu, _pool_fer
from run_submission_benchmark import EXP, MANIFEST

PATCH_WIDTH, PATCH_HEIGHT = 144, 56
VIEWS = ("clean", "mouth_blue", "eyes_blue", "mouth_dark", "eyes_dark")
DEFAULT_CACHE = EXP / "features_equal_area_faces"
PRESET = "rgb_rect_144x56_v1"
MODEL_ID = "trpakov/vit-face-expression"


def init_worker():
    torch.set_num_threads(1)
    _init_cpu()


def region(center, shape):
    h, w = shape[:2]
    x, y = np.rint(center).astype(int)
    x = int(np.clip(x - PATCH_WIDTH // 2, 0, w - PATCH_WIDTH))
    y = int(np.clip(y - PATCH_HEIGHT // 2, 0, h - PATCH_HEIGHT))
    return np.s_[y:y + PATCH_HEIGHT, x:x + PATCH_WIDTH]


def make_views(crops, landmarks):
    landmarks = landmarks.reshape(len(crops), 5, 2)
    eyes = landmarks[:, :2].mean(axis=1)
    mouth = landmarks[:, 3:].mean(axis=1)
    vertical = np.cos(np.linspace(0, 4 * np.pi, PATCH_HEIGHT, dtype=np.float32))[:, None, None]
    blue = np.broadcast_to(np.clip(np.array((130, 185, 225)) * (1 + .08 * vertical), 0, 255),
                           (PATCH_HEIGHT, PATCH_WIDTH, 3)).astype(np.uint8)
    dark = np.full_like(blue, 48)
    views = [crops]
    for patch in (blue, dark):
        for centers in (mouth, eyes):
            frames = crops.copy()
            for frame, center in zip(frames, centers, strict=True):
                frame[region(center, frame.shape)] = patch
            views.append(frames)
    return views


def save_clip(path, arrays):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--clips-per-dataset", type=int, default=160)
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    if min(args.clips_per_dataset, args.frames, args.cpu_threads, args.workers) < 1:
        parser.error("counts must be positive")
    import json

    args.output.mkdir(parents=True, exist_ok=True)
    metadata = args.output / "protocol.json"
    settings = dict(preset=PRESET, clips_per_dataset=args.clips_per_dataset, frames=args.frames,
                    model=args.model, device=args.device, views=VIEWS)
    payload = json.dumps(settings, indent=2) + "\n"
    if metadata.exists() and metadata.read_text() != payload:
        parser.error("existing cache uses a different protocol; specify a new --output directory")
    metadata.write_text(payload)
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        manifest = {row["sample_id"]: row for row in csv.DictReader(handle)}
    with np.load(EXP / "features_whisper_masked_asr_test.npz", allow_pickle=True) as cache:
        eligible = cache["sample_id"]
    rng = np.random.default_rng(42)
    selected = []
    for dataset in ("CMU-MOSEI", "MELD"):
        population = sorted(s for s in eligible if manifest[s]["source_dataset"] == dataset)
        selected.extend(sorted(rng.permutation(population)[:args.clips_per_dataset]))
    (args.output / "sample_ids.txt").write_text("\n".join(selected) + "\n")
    todo = [manifest[s] for s in selected if not (args.output / f"{s}.npz").exists()]
    if not todo:
        (args.output / "failed_ids.txt").write_text("")
        print(f"All {len(selected)} clips cached", flush=True)
        return

    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    processor = AutoImageProcessor.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForImageClassification.from_pretrained(args.model, local_files_only=True).to(device).eval()
    mean = torch.tensor(processor.image_mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(processor.image_std, device=device).view(1, 3, 1, 1)
    failed = []
    done = len(selected) - len(todo)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn"), initializer=init_worker) as pool:
        remaining = iter(todo)
        while rows := list(islice(remaining, 8)):
            outputs = list(pool.map(_decode_clip, rows, repeat(args.frames), repeat(True)))
            decoded = []
            for sid, data in outputs:
                if data is None:
                    failed.append(sid)
                else:
                    decoded.append((sid, make_views(data["clean"], data["landmarks"])))
            if decoded:
                counts = [len(views[0]) for _, views in decoded]
                offsets = np.r_[0, np.cumsum(counts)]
                features = [{} for _ in decoded]
                for j, view in enumerate(VIEWS):
                    batch = np.concatenate([videos[j] for _, videos in decoded])
                    emb, logits = _gpu_encode_batch(batch, model, mean, std, device, bs=12)
                    for k, (start, end) in enumerate(zip(offsets[:-1], offsets[1:], strict=True)):
                        features[k][view] = _pool_fer(emb[start:end], logits[start:end])
                for (sid, _), cache in zip(decoded, features, strict=True):
                    save_clip(args.output / f"{sid}.npz", cache)
            done += len(rows)
            print(f"Processed {done}/{len(selected)}; decode failures this run {len(failed)}", flush=True)
    (args.output / "failed_ids.txt").write_text("\n".join(failed) + ("\n" if failed else ""))


if __name__ == "__main__":
    main()
