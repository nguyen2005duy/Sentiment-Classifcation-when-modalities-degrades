"""Compare Whisper on clean, filtered and noisy copies of the same test speech."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from ctranslate2 import StorageView
from faster_whisper import WhisperModel
from faster_whisper.tokenizer import Tokenizer
import numpy as np
from rapidfuzz.distance import Levenshtein
from scipy.signal import filtfilt

from run_real_masked_asr_eval_gpu import _A, _B, add_snr_noise, load_wav_16k, normalize_text
from run_submission_benchmark import EXP, MANIFEST, ROOT, source_group


CONDITIONS = ("clean", "filtered", "clean+5dB", "filtered+5dB")
SAMPLE_RATE = 16_000


def decode_batch(model, waves):
    tokenizer = Tokenizer(model.hf_tokenizer, model.model.is_multilingual, task="transcribe", language="en")
    prompt = model.get_prompt(tokenizer, [], without_timestamps=True)
    # All clips are clipped at 10 seconds. Two extra seconds of silence give
    # the decoder an endpoint without repeatedly encoding 30-second windows.
    mel = np.ascontiguousarray(np.stack([model.feature_extractor(w, padding=12 * SAMPLE_RATE - len(w))
                                         for w in waves]))
    result = model.model.generate(StorageView.from_array(mel), [prompt] * len(waves), beam_size=1,
                                  max_length=len(prompt) + 64, sampling_temperature=0)
    return [normalize_text(tokenizer.decode(row.sequences_ids[0])) for row in result]


def summarize(rows):
    group_index = {key: i for i, key in enumerate(sorted({r["group"] for r in rows}))}
    ids = np.array([group_index[row["group"]] for row in rows])
    words = np.bincount(ids, weights=[row["reference_words"] for row in rows])
    rng = np.random.default_rng(42)
    draw = rng.integers(len(words), size=(2000, len(words)))
    denominators = words[draw].sum(1)
    base = np.bincount(ids, weights=[row["errors"]["clean"] for row in rows])
    summary = {}
    for c in CONDITIONS:
        errors = np.bincount(ids, weights=[row["errors"][c] for row in rows])
        diff = (errors - base)[draw].sum(1) / denominators
        summary[c] = {"wer": errors.sum() / words.sum(), "delta_from_clean": (errors - base).sum() / words.sum(),
                      "paired_ci": np.percentile(diff, [2.5, 97.5]).tolist()}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Local CTranslate2 Whisper base.en directory")
    parser.add_argument("--limit-per-dataset", type=int, help="Random subset of this many test clips per dataset")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/paired_whisper_wer")
    args = parser.parse_args()
    if args.limit_per_dataset is not None and args.limit_per_dataset < 1:
        parser.error("--limit-per-dataset must be positive")
    with MANIFEST.open(encoding="utf-8", newline="") as handle:
        manifest = {r["sample_id"]: r for r in csv.DictReader(handle)}
    with np.load(EXP / "features_whisper_masked_asr_test.npz", allow_pickle=True) as cache:
        ids = cache["sample_id"]
    if len(set(ids)) != len(ids) or any(manifest[s]["split"] != "test" for s in ids):
        raise ValueError("Whisper cache IDs must be unique official test clips")
    rng = np.random.default_rng(42)
    datasets = np.array([manifest[s]["source_dataset"] for s in ids])
    choose = []
    for ds in sorted(set(datasets)):
        candidates = ids[datasets == ds]
        choose.extend(sorted(rng.permutation(candidates)[:args.limit_per_dataset]))
    model = WhisperModel(args.model, device="cpu", compute_type="int8", cpu_threads=args.threads, local_files_only=True)
    rows, skipped = [], Counter()
    pending, batch_waves = [], []

    def flush():
        hypotheses = decode_batch(model, batch_waves)
        for j, (sample, row, ref) in enumerate(pending):
            errors = {name: Levenshtein.distance(ref, hypotheses[j * len(CONDITIONS) + k])
                      for k, name in enumerate(CONDITIONS)}
            rows.append(dict(sample_id=sample, dataset=row["source_dataset"], group=source_group(row),
                             reference_words=len(ref), errors=errors))
        pending.clear()
        batch_waves.clear()

    for i, sample in enumerate(choose, 1):
        row = manifest[sample]
        ref = normalize_text(row["transcript"])
        waveform = load_wav_16k(sample, row["split"], row["video_path"])[:10 * SAMPLE_RATE]
        if not ref or len(waveform) < 400 or not np.any(waveform):
            skipped[row["source_dataset"]] += 1
            continue
        filtered = filtfilt(_B, _A, waveform).astype(np.float32)
        noise_seed = 23001 + i
        waves = {
            "clean": waveform,
            "filtered": filtered,
            "clean+5dB": add_snr_noise(waveform, 5, np.random.RandomState(noise_seed)),
            "filtered+5dB": add_snr_noise(filtered, 5, np.random.RandomState(noise_seed)),
        }
        pending.append((sample, row, ref))
        batch_waves.extend(waves[c] for c in CONDITIONS)
        if len(pending) == 4:
            flush()
        if i % 32 == 0:
            print(f"Processed {i}/{len(choose)} clips", flush=True)
    if pending:
        flush()
    if not rows:
        raise ValueError("No usable held-out waveforms")
    full = {}
    lines = ["# Paired clean-audio Whisper control", "",
             "Whisper base.en via CTranslate2 INT8 with greedy decoding, independently of the archived ASR feature cache.",
             "Each eligible clip uses the same waveform prefix up to 10 seconds in every condition.",
             "Speech filtering is a 3.2 kHz Butterworth low-pass filter. White noise is added at 5 dB SNR after preprocessing.",
             "All conditions use the same reference and decoding configuration. Confidence intervals resample source groups.", "",
             f"Sampled {len(choose)} official test clips. Evaluated {len(rows)}. "
             f"Missing or silent audio or empty references were excluded in all views ({dict(skipped)}).", ""]
    for dataset in ("Pooled", *sorted({row["dataset"] for row in rows})):
        subset = [r for r in rows if dataset == "Pooled" or r["dataset"] == dataset]
        full[dataset] = summarize(subset)
        lines.extend([f"## {dataset} ({len(subset)} clips)", "",
                      "| Audio condition | WER | Change from clean in points (95% CI) |", "|---|---:|---:|"])
        for condition, metric in full[dataset].items():
            delta = metric["delta_from_clean"] * 100
            lo, hi = np.array(metric["paired_ci"]) * 100
            lines.append(f"| {condition} | {100 * metric['wer']:.2f}% | {delta:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        lines.append("")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    args.output.with_suffix(".json").write_text(json.dumps(dict(skipped=dict(skipped), metrics=full, rows=rows),
                                                          indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
