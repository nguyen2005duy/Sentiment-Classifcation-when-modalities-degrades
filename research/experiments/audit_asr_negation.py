"""Count explicit negation markers in cached Whisper outputs and references."""

import csv
import re
from collections import Counter
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[2]
MANIFEST = PROJECT / "unified_multimodal_emotion_v2/metadata/near_frontal/master_manifest.csv"
CACHE = PROJECT / "experiments/features_whisper_masked_asr_test.npz"
WORD = re.compile(r"[a-z]+(?:'[a-z]+)?")
NEGATION = {"no", "not", "never", "cannot"}


def words(text):
    return WORD.findall(str(text).lower().replace("’", "'"))


def has_negation(tokens):
    return any(token in NEGATION or token.endswith("n't") for token in tokens)


def main():
    with MANIFEST.open(encoding="utf-8", newline="") as manifest:
        rows = {row["sample_id"]: row for row in csv.DictReader(manifest)}
    # The local cache stores the Whisper transcripts as NumPy object arrays.
    with np.load(CACHE, allow_pickle=True) as cache:
        sample_ids = cache["sample_id"]
        muffled = cache["hyps_muf"]
        noisy = cache["hyps_noisy"]
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("The Whisper cache contains duplicate sample IDs")

    totals = Counter()
    markers_missing = Counter()
    for sample_id, muffled_text, noisy_text in zip(sample_ids, muffled, noisy, strict=True):
        row = rows[sample_id]
        if not has_negation(words(row["transcript"])):
            continue
        missing_muffled = not has_negation(words(muffled_text))
        missing_noisy = not has_negation(words(noisy_text))
        for dataset in ("Pooled", row["source_dataset"]):
            totals[dataset] += 1
            markers_missing[dataset, "Muffled"] += missing_muffled
            markers_missing[dataset, "Muffled + 5 dB noise"] += missing_noisy

    print(f"Audited {len(sample_ids):,} clips")
    print("Dataset | Reference has marker | Muffled output has none | Noisy output has none")
    for dataset in totals:
        print(
            f"{dataset} | {totals[dataset]} | {markers_missing[dataset, 'Muffled']} | "
            f"{markers_missing[dataset, 'Muffled + 5 dB noise']}"
        )


if __name__ == "__main__":
    main()
