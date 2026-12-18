# Datasets Overview & Manifest Guide

Summary of all source corpora, unified packages (`v1` and `v2`), head-pose filtering, and split/licensing rules.

---

## 1. Unified Multimodal Emotion Datasets (Canonical 7-Class)

Canonical 7-class label schema (`configs/canonical_labels.json`):
`0: neutral` · `1: happy` · `2: sad` · `3: angry` · `4: surprised` · `5: disgusted` · `6: fearful`

Raw media are preserved byte-for-byte via hard links/symlinks (audio is muxed inside the video files; no re-encoding or ASR applied).

### Corpus Composition (`v1` vs. `v2`)

| Source Dataset | v1 Rows | v2 Rows | Split Policy | Notes / Exclusions |
|---|---:|---:|---|---|
| **CMU-MOSEI** | 13,510 | 13,510 | Official train/valid/test (no video overlap) | Derived from 6 emotion intensities (`top ≥ 2×second AND top ≥ 1.0`); 5,950 ambiguous & 3,396 all-zero excluded |
| **MELD** | 13,707 | 13,707 | Official train/dev→val/test | 7-class official labels; 1 missing dev clip; 141 extra auxiliary clips excluded |
| **MER2024** | 4,414 | 4,414 | Mapped to MER2023 official train/test + seed-42 10% val carve | Represents shared MER2023/2024 pool; 1,510 `worried` clips excluded; 202 empty transcripts |
| **RAVDESS** | — | 1,248 | Actor-group split (01–17 train, 18–20 val, 21–24 test) | Audio-visual clips only; `calm` excluded |
| **MSP-Face** | — | 3,020 | Official Train/Validation/Test | Recovered segments (387/728 alive YouTube sources); `Contempt`/`Other`/no-consensus excluded |
| **Total Labeled** | **31,631** | **35,899** | **v1:** 22,304 / 2,472 / 6,855<br>**v2:** 25,357 / 2,969 / 7,573 | Single 16-column CSV schema (`master_manifest.csv`, `train.csv`, `validation.csv`, `test.csv`) |

### Excluded / Auxiliary Pools (Kept Separately)
* **CMU-MOSI (2,199 clips):** Sentiment regression only (`[-3, 3]`), no categorical emotion labels. Raw media included under `raw_data/CMU-MOSI/`; used in Phase 1 sentiment benchmarks.
* **MER2023 (5,030 labeled + 73,982 MER-SEMI):** Excluded from labeled CSVs because all 5,030 labeled clips duplicate MER2024 (including 100% of MER2023 test IDs). Duplicate pair map in `unified_multimodal_emotion/metadata/duplicate_report.csv`.
* **MER2024 unlabeled/test2noise pool:** 115,595 videos + 115,595 aligned 16 kHz mono WAV files (`data/raw/mer2024/unlabeled/`), not in labeled CSVs.
* **MEFD (146-clip subset):** Film-clip emotion-elicitation dataset (Zenodo 8431504, CC-BY-4.0). Audited as elicitation-condition decoding only (not 7-class masked FER).

---

## 2. Face-Orientation Filtering (MediaPipe 478 Landmarks)

Computed read-only at 2 FPS using `solvePnP` head pose (`unified_multimodal_emotion/metadata/face_orientation/` and `unified_multimodal_emotion_v2/metadata/face_orientation_v2.csv`):

| Subset (v1, 31,631 total) | Count | Criterion |
|---|---:|---|
| `frontal_subset.csv` | 17,738 | Detection ≥70%, `|yaw| ≤ 15°` in ≥70% of detected frames |
| `near_frontal_subset.csv` | 20,383 | Detection ≥70%, `|yaw| ≤ 30°` in ≥70% of detected frames |
| `non_frontal_subset.csv` | 829 | Detected ≥70%, fails near-frontal yaw |
| `undetected_subset.csv` | 10,419 | Detection <70% or decode failure |

Phase 3 experiments operate primarily on `unified_multimodal_emotion_v2/metadata/near_frontal/` (~30,581–30,937 clips) and stratified subsets thereof (e.g., 11,861 near-frontal clips).

---

## 3. Manifest Schema & Loading

Every split CSV (`master_manifest.csv`, `train.csv`, `validation.csv`, `test.csv`) has 16 columns:
`sample_id`, `source_dataset`, `original_sample_id`, `original_filename`, `video_path`, `audio_path`, `audio_storage_type` (`muxed`), `transcript`, `transcript_source`, `original_label`, `original_label_id`, `canonical_label`, `canonical_label_id`, `original_split`, `split`, `duplicate_of_sample_id`.

```python
import pandas as pd
from pathlib import Path

root = Path("/mnt/data/duy-nguyen/additional_data/wav_transcript/unified_multimodal_emotion_v2")
train_df = pd.read_csv(root / "metadata/train.csv")
# Always join on globally unique `sample_id` (MELD original_sample_id resets per split)
```

---

## 4. Licensing Summary

All source corpora (`CMU-MOSI`, `CMU-MOSEI`, `MELD`, `MER2023`/`MER2024`, `RAVDESS`, `MSP-Face`) are **private, internal research use only** and **non-redistributable** as raw media, labels, or derived masked frames. See [../../unified_multimodal_emotion/README.md](../../unified_multimodal_emotion/README.md) and [../../docs/dataset_access.md](../../docs/dataset_access.md) for official upstream links and EULA details.
