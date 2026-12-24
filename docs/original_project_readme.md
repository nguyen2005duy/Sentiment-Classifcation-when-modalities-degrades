# Masked MER

Research workspace for sentiment and emotion recognition from **video + audio + spoken text**, with controlled face occlusion. The existing `speech/` environment is the project runtime. Original media are kept under `data/raw/`; masking creates derived inputs, never overwrites originals.

Start with [the research survey](docs/literature_survey.md), [dataset access](docs/dataset_access.md), [experiment protocol](docs/experiment_protocol.md), and [measured results](results/REPORT.md). Cloned code is in `third_party/`; a clone is not a reproduced result.

## Runtime

```bash
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
source speech/bin/activate
python --version
python scripts/project_status.py
```

Python 3.13.13; CPU PyTorch/torchvision were installed because the RTX 4090 was already occupied by another process. No GPU jobs are launched by these commands. The source model repositories often target older Python/CUDA stacks; their requirements are not blindly installed into `speech`. Concrete versions and commits are recorded by:

```bash
python scripts/record_environment.py
```

If rebuilding, create the venv, install torch/torchvision from the official CPU index, then install `requirements.txt`. `requirements-lock.txt` records this actual installation, not every third-party project's original environment.

## Data

```bash
python -u scripts/download_parallel.py --workers 12
python scripts/download_data.py --assets meld_video
python scripts/prepare_meld.py
python scripts/prepare_mosi_video.py
# After the full MELD archive arrives:
python scripts/prepare_meld_video.py
```

Parallel downloads run MOSI features, MOSI video, MOSEI features, then MOSEI video. Chunk files support restart; completed gdown partials are reused. Manifests record progress, sizes and SHA-256. Keep chunks until verified; they use additional disk space. The initial MELD transfer may already be running: check `logs/meld_raw_download.log` and process status before starting another writer. Do not run two downloaders against the same destination.

MER2023 and MER2024 are authorized and downloading in tmux session `mer-downloads`. Attach with `tmux attach -t mer-downloads`; windows include `mer2023`, `mer2024`, `mosei`, preparation and experiment jobs. `python scripts/project_status.py` reports complete files and unverified partial bytes. IEMOCAP/MAFW archive locations are still pending; blank agreements are in `downloads/licenses/`. MER sample-editing permission needs clarification from organizers.

MER2024's verified labeled subset is ready at `data/raw/mer2024/video-labeled/` with `data/manifests/mer2024_labeled.jsonl`. Run `python scripts/prepare_mer2024.py` to repeat its verified extraction/join. It preserves missing valence labels and does not invent a held-out split. Large split archives continue downloading separately.

MER2023 test1/test2 media (411/412 clips) and labels are ready at `data/raw/mer2023/testsets/`; `prepare_mer2023_tests.py` reads archive passwords from the locally approved provider guide without logging them. It requires the system `libarchive` library and the `libarchive-c` Python package. The cross-year audit found **all 1,657 MER2023 test IDs inside MER2024's labeled pool**. Use `data/manifests/mer_cross_year_overlap.json` to prevent leakage; these editions are not independent datasets for naïvely pooled training/evaluation.

MOSI feature pickles are loaded only after matching the publisher's SHA-256. Do not replace them with arbitrary untrusted pickles. Raw ZIPs are validated during extraction and do not write outside their destination.

## Actual runs

Full official MELD metadata, text-only emotion and sentiment references:

```bash
python scripts/prepare_meld.py
OPENBLAS_NUM_THREADS=4 python scripts/text_baseline.py --task emotion
OPENBLAS_NUM_THREADS=4 python scripts/text_baseline.py --task sentiment
```

Unchanged upstream MMSA LMF/TFN architecture modules, adapted compact harness and three neural training seeds:

```bash
python scripts/run_feature_baselines.py --model LMF --dataset mosi
python scripts/run_feature_baselines.py --model TFN --dataset mosi
python scripts/run_feature_baselines.py --model MULT --dataset mosi --epochs 25 --patience 5
python scripts/run_feature_baselines.py --model LMF --dataset mosi --modality-dropout 0.3
```

These produce checkpoints, validation histories, per-example predictions and aggregated metrics. The `missing_visual` condition is a feature ablation, **not a masked-face result**. Defaults preserve all official train/valid/test examples; no test-set tuning or paper-level reproduction claim.

## Raw-video masked-face pilot

```bash
python scripts/prepare_mosi_video.py
OPENBLAS_NUM_THREADS=4 python -u scripts/video_features.py \
  --manifest data/manifests/mosi.jsonl \
  --output data/processed/mosi_pilot.npz --limit-per-split 100 --frames 8
OPENBLAS_NUM_THREADS=4 python scripts/run_masked_baseline.py \
  --features data/processed/mosi_pilot.npz --seeds 42
```

`--limit-per-split 0` processes all clips. Default pilot selection is seeded and label-independent, round-robin over source videos/dialogues; it is still a small pipeline check, not a full benchmark. Features are frozen ResNet18 ImageNet embeddings, pooled MFCCs and TF-IDF/SVD text. Actual masks are applied to the face-local pixels **before** visual encoding. Conditions: clean, lower-face polygon, lower rectangle, upper-face control, and missing visual. Clean and masked branches use paired frames and identical audio/text.

Inspect `data/processed/mosi_pilot.qa.jpg`, `.meta.json` and `.failures.jsonl`. YuNet tracking is a pilot detector, not validated speaker association. Zero visual features are recorded for undetected faces. A small paired result does not establish physical-mask robustness; synthetic overlays do not simulate muffled speech or changed ASR. The detector is the official OpenCV Zoo `face_detection_yunet_2023mar.onnx`, saved under `downloads/detectors/`.

To render an individual clip with original audio:

```bash
python scripts/mask_video.py input.mp4 output_lower_face.mp4 --condition lower_face
```

Output sidecar records detection/propagation failures. Failed frames are blacked out instead of silently left unmasked. Output cannot overwrite the source.

## Full MOSI spatial experiments and uncertainty

`data/processed/mosi_full.npz` contains all 2,199 paired examples, extracted in four CPU shards and validated against the canonical IDs. Re-run trained comparisons with:

```bash
python scripts/run_spatial_neural.py --model LMF --training clean
python scripts/run_spatial_neural.py --model LMF --training augmented
python scripts/run_spatial_neural.py --model TFN --training clean
python scripts/run_spatial_neural.py --model MER_ATTENTION --training clean
python scripts/run_spatial_neural.py --model MER_ATTENTION --training augmented
python scripts/analyze_robustness.py
python scripts/summarize_results.py
```

`MER_ATTENTION` adapts the official MER2024 attention architecture to MOSI regression using cached BERT text, MFCC audio and paired ResNet18 face features. Its only author-source compatibility patch replaces a constant auxiliary-loss `.cuda()` with a device-matched zero; text is mean-pooled for the utterance encoder. Original cloned files remain unedited. The source-video cluster bootstrap conditions on these trained models, rather than claiming uncertainty across every encoder or physical mask.

The second-dataset MELD pilot is explicitly limited to 100 examples per official split, source-balanced by dialogue:

```bash
python scripts/video_features.py --manifest data/manifests/meld.jsonl \
  --output data/processed/meld_pilot.npz --limit-per-split 100 --frames 8 --threads 2
python scripts/run_meld_pilot.py
```

MELD's raw archive has one expected dev clip missing and extra auxiliary filenames. See the preparation report; unavailable media remain in feature denominators as explicit zeros. Conversational face tracking is not validated active-speaker association.

## Layout

```text
speech/                 Python environment
configs/datasets.json   Provider URLs, expected hashes, access requirements
data/raw/               Immutable source media/features
data/manifests/         Canonical IDs, splits, availability, download records
data/processed/         Cached paired features, QA and failure records
downloads/              Archives, resumable chunks, pretrained weights, blank forms
third_party/            Author/toolkit clones with original licenses
src/masked_mer/         Face-local occlusion and pilot tracking
scripts/                Download, preparation, masking and experiment entry points
results/                Measured metrics, predictions, checkpoints and runtime record
logs/                   Download and experiment logs
docs/                   Survey, dataset access and evaluation protocol
```

Research next steps: strengthen the audio/text/face encoders; validate landmark tracking and masks; compare common-encoder AT/AVT/LMF/MulT/MissModal/TFR-Net variants; report paired degradation over full source-held-out tests; then add approved conversational and physical-mask data. See the survey for which items are implemented, cloned, or still pending.
