# Reproduce the manuscript benchmark

Run from `additional_data/wav_transcript` with the existing experiment environment. The measured run used Python 3.13, PyTorch 2.13.0+cu126, Transformers 5.21.0, NumPy 2.2.6, SciPy 1.17.1, and scikit-learn 1.9.0. It trained on CPU on December 17, 2026. The original experiment entry point now runs the corrected protocol. Its explicit `--legacy` option reproduces archived result files under the older input protocol.

```bash
tmux new-session -d -s submission_benchmark \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u experiments/run_real_masked_asr_eval_gpu.py --device cpu --width 64 --epochs 12 --seeds 42 43 44 2>&1 | tee experiments/logs/submission_benchmark.log'
```

The command consumes the RoBERTa, MiniLM, HuBERT, Whisper, and ViT feature caches under `experiments/` and joins them by sample ID to the official-split near-frontal manifest. It writes [the benchmark](submission_benchmark.md), [machine-readable metrics](submission_benchmark.json), and [per-clip probabilities](submission_benchmark.npz). The NPZ probability dimensions are seed × model × condition × clip × class. Labels, seed IDs, model names, condition names, and source-group IDs are included. Access to original media and feature caches follows the source dataset terms.

## Inputs and split provenance

- CMU-MOSEI fit 6,478, calibration 1,182, and development 813. Source videos assigned to calibration never train the models or feature transforms. Development data only selects checkpoints.
- Test includes 2,137 CMU-MOSEI and 989 MELD clips. MELD is excluded from all fitting and model selection. The source validation and test assignments are preserved. Neither corpus is pooled with MER data.
- HuBERT uses cached clean or low-pass-filtered features. Whisper uses matching filtered or filtered-plus-5 dB inputs as recorded by its cache. The 5 dB row is a transcript-only perturbation of the classifier input. The waveform levels used by each branch are named in the condition grid.
- The main comparison uses only the specified full-face view. Reference-derived transcript metadata, upper-face crops from clean video, and clean auxiliary audio features are excluded. Absent modalities receive zero inputs.
- The measured run uses the existing face feature cache. New rendered masks use a deterministic seed derived from the sample ID. Earlier cached textures were generated with Python's process-dependent hash and cannot be regenerated bit-for-bit from the sample ID. The face detector is applied before rendering the synthetic overlay, so this protocol measures recognition after a successful face crop.

## Versioned cached inputs

These SHA-256 digests identify the single-file caches used by the reported run.

| File in `experiments/` | SHA-256 |
|---|---|
| `features_roberta_sent.npz` | `5d5090b1afa7db460f9e306111c7716e48f80cd36b616c1f10267b728ded1cf7` |
| `features_roberta_large_sent.npz` | `d99b6e2a0705370186ddd8caccef32b218b53e8450a253646b6e21dca961492a` |
| `features_hubert_er.npz` | `eacd63e062a14eab1d92cc7e54a82f9fd0acd725f4e0c0fe090de4dc0115dcdc` |
| `features_whisper_masked_asr_trainval.npz` | `30536bb4ae903fc60fa55a0f6e5736da5f4f00fe660bab98852e6d69c4b5f7b5` |
| `features_whisper_masked_asr_test.npz` | `af69cadd08c01e20e7f55eb3ee71e2d3e543eba9c48c545c0dc8ba61fc90ae41` |

## Paired clean-audio Whisper control

This separate word-error audit uses CTranslate2 4.8.1, faster-whisper 1.2.1, and the already cached Whisper base.en weights. It does not replace the embedded transcripts used to train or score the main benchmark. The same decoder and audio prefix are used for the clean, filtered and noisy variants to isolate changes in ASR.

```bash
export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface
whisper_snapshot=$(find "$HF_HOME/hub/models--openai--whisper-base.en/snapshots" -mindepth 1 -maxdepth 1 -type d -print -quit)
ct2-transformers-converter --model "$whisper_snapshot" --output_dir "$HF_HOME/whisper-base-en-ct2" --copy_files tokenizer.json preprocessor_config.json --quantization int8
tmux new-session -d -s paired_whisper_control \
  'set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u experiments/run_paired_whisper_wer.py --model "$HF_HOME/whisper-base-en-ct2" --limit-per-dataset 128 --threads 4 2>&1 | tee experiments/logs/paired_whisper_wer_batched.log'
```

The batch reports [paired WER and source-group bootstrap intervals](paired_whisper_wer.md), with [per-clip edit counts](paired_whisper_wer.json) stored beside the report. The limit is applied before looking at outcomes using a fixed seed. Omit the limit for the full cached test cohort.

## Manuscript tables

```bash
python research/paper/render_results.py
cd research/paper && tectonic main.tex
```

The renderer reads the reported benchmark metrics and computes [paired manuscript contrasts](submission_contrasts.md) directly from its saved probabilities. The table generator includes the independent WER control when its result JSON is present. The current manuscript is [main.tex](../paper/main.tex). The [previous manuscript](../paper/main_legacy.tex) and [previous working draft](../PAPER_DRAFT_LEGACY.md) are archived at their original directory levels to retain their figure and result links.

## Equal-area facial occlusion follow-up

The extractor selects 160 test utterances per corpus with a fixed seed and samples up to three usable frames per clip. It encodes five views with the cached FER-ViT, including the re-encoded clean view and an identical 144 × 56 patch centered over either the eyes or the mouth in each of two appearances. Neither matched control view enters training or checkpoint selection. The scoring program reconstructs each TMC replica and checks its original S1 predictions against the manuscript archive before scoring the new conditions. The test fixes filtered HuBERT audio and Whisper text across all five views.

```bash
tmux new-session -d -s equal_area_faces \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u experiments/extract_equal_area_faces.py 2>&1 | tee experiments/logs/equal_area_faces.log'
```

After extraction completes, run the paired comparison from the project directory. The extractor uses only locally cached model weights. Use `--model` with the local snapshot path if the model is cached outside the current Hugging Face model cache.

```bash
tmux new-session -d -s equal_area_evaluation \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u experiments/run_equal_area_faces.py 2>&1 | tee experiments/logs/equal_area_eval.log'
```

[Equal-area report](equal_area_faces.md) · [Intervals](equal_area_faces.json) · [Predictions](equal_area_faces.npz) · [Extraction](../../experiments/extract_equal_area_faces.py) · [Evaluation](../../experiments/run_equal_area_faces.py)

After scoring, rerun `python research/paper/render_results.py` from the project root before compiling the manuscript. The renderer also computes differences in masked-video benefit between corpora from the original benchmark archive.

## Exploratory polarity analysis

Use the benchmark environment and caches described above. The paired correction requires the same training calibration IDs and verifies all archived masked views for all three models. The audit also requires the equal-area archive. The shared offset uses only surgical calibration pairs. The style-specific comparison requires matching training masks.

```bash
tmux new-session -d -s paired_shift \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/paired_shift.py 2>&1 | tee experiments/logs/paired_shift.log'
```

Once the job finishes, generate the summaries and plot.

```bash
OPENBLAS_NUM_THREADS=1 python research/experiments/polarity_audit.py
python research/experiments/plot_polarity.py
```

[Report](polarity_audit.md) · [Per-seed metrics](polarity_metrics.csv) · [Offsets and test predictions](paired_shift.npz) · [Figure](../figures/polarity.png)

## Eight-condition experiment and consistency pilots

Run in the same benchmark environment from the project root. No media re-extraction is needed.

```bash
tmux new-session -d -s sentiment_factorial \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/run_factorial.py 2>&1 | tee experiments/logs/sentiment_factorial.log'
```

After the five model files are saved, run the analysis.

```bash
OPENBLAS_NUM_THREADS=1 python research/experiments/analyze_factorial.py
```

[Experiment script](../experiments/run_factorial.py) · [Paired analysis](../experiments/analyze_factorial.py) · [Report](factorial.md) · [Per-seed results](factorial_metrics.csv)

Each factorial NPZ contains probabilities indexed by seed, input combination, test clip and class. Pilot variants add an optional training-only penalty in the benchmark trainer. Original runs use no extra penalty. The original three models must match all nine archived conditions that overlap these eleven views within 0.0001 absolute and relative tolerance. These include six of eight factorial cells plus three additional stress conditions. VA and VT are the new combinations.

Run the following checks and diagnostics after analysis.

```bash
python research/experiments/check_factorial.py
python research/experiments/coverage_factorial.py
python research/experiments/plot_factorial.py
```

[Joint failure coverage](factorial_coverage.md) · [Class recall changes](../figures/factorial.png)

## Combined failure mining and test prioritization

Start from the completed factorial benchmark above. Both CPU jobs use its model recipe, three seeds, archived split checks and training-only transforms. The training comparison uses a callback in the benchmark trainer. The screening job verifies agreement with all eleven archived views for each model before writing extra views.

```bash
tmux new-session -d -s joint_mining \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/run_joint_mining.py 2>&1 | tee experiments/logs/joint_mining.log'
tmux new-session -d -s screen_stress \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/run_screen_stress.py 2>&1 | tee experiments/logs/screen_stress.log'
```

After both complete, run from the same project root.

```bash
export OPENBLAS_NUM_THREADS=1
python research/experiments/analyze_mining.py
python research/experiments/screen_joint.py
python research/experiments/analyze_screen_stress.py
python research/experiments/check_joint.py
```

[Training comparison](mining.md) · [Training metrics](mining_metrics.csv) · [Initial screen](screen_joint.md) · [Stress screen](screen_stress.md) · [Screening metrics](screen_stress.csv)

Generate the combined [paired intervals](screen_intervals.md) and [figure](../figures/screen_joint.png) after the stress analysis.

```bash
OPENBLAS_NUM_THREADS=1 python research/experiments/screen_intervals.py
python research/experiments/plot_screen.py
```

[Interpretation and prior work](../findings/joint_degradation.md)

## Robust multimodal training with isolated perturbations

From the project root use the benchmark feature caches and recipe above. The paired baseline is the archived screen_TMC.npz, whose first eleven predictions were checked against the original factorial experiment. The extra training uses MOSEI model-fit clips only. All variants preserve the same epoch selection, optimizer, inference model and paired baseline loss.

```bash
tmux new-session -d -s vulnerability_train \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_vulnerability.py 2>&1 | tee experiments/logs/vulnerability_train.log'
```

Once the log records completion of all three variants, run the analysis and independent checks.

```bash
OPENBLAS_NUM_THREADS=1 python research/experiments/analyze_vulnerability.py
python research/experiments/check_vulnerability.py
```

[Training script](../experiments/train_vulnerability.py) · [Metrics](vulnerability_metrics.csv) · [Paired contrasts](vulnerability_contrasts.csv) · [Full report](vulnerability.md)

## Varying degradation exposure in training

Use the original CPU benchmark environment, official split caches, submission benchmark archive and screen_TMC.npz reference. Run from the project root.

```bash
tmux new-session -d -s degradation_schedule \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_schedule.py 2>&1 | tee experiments/logs/degradation_schedule.log'
```

Once the log records “Saved adaptive”, generate, verify and plot the comparison.

```bash
export OPENBLAS_NUM_THREADS=1
python research/experiments/analyze_schedule.py
python research/experiments/check_schedule.py
python research/experiments/plot_schedule.py
```

Each model trains for 12 epochs on 6,478 CMU-MOSEI training clips with the same batches, 2 model passes per update and the same dropout masks. Equal training cost refers to updates and network passes. CPU scheduling overhead can differ. The trainer uses an optional view_schedule hook. An independent RNG handles degradation selection. For all methods, mean clean and all-three MOSEI validation UAR selects the checkpoint. No test data or calibration examples affect the schedule.

Each schedule NPZ stores per-seed test probabilities and validation scores plus training assignments, effective degradation masks and fit IDs. In assigned, codes 0 through 6 mean V, A, T, VA, VT, AT and VAT respectively. In active, bit values 1, 2 and 4 mean T, A and V survived dropout and were degraded. Exposure counts before dropout are exact for balanced versus shuffled. Dropout can remove a targeted change. The adaptive schedule learns from the previous epoch's paired training log losses with dropout, without an extra inference pass.

[Training](../experiments/train_schedule.py) · [Results](schedule.md) · [Per-seed metrics](schedule_metrics.csv) · [Contrasts](schedule_contrasts.csv) · [Exposure](schedule_exposure.csv) · [Plot](../figures/schedule.png)

## Matched training exposure and the role of modality dropout

The [protocol](../experiments/composition_protocol.md) fixes the final epoch at 12. Unlike earlier experiments these runs never evaluate the development set for checkpoint selection. Within each paired forward pass the first view is clean before modality dropout. Two passes, class weights, feature alignment, batch order, seed and learning-rate schedule are shared. For the clean control the two passes see the same source features but network dropout remains stochastic.

From the project directory with the same archived inputs, run the CPU jobs in separate sessions.

```bash
tmux new-session -d -s composition_train \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_composition.py 2>&1 | tee experiments/logs/composition_train.log'
tmux new-session -d -s composition_dropout \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_composition.py --no-modality-dropout 2>&1 | tee experiments/logs/composition_dropout.log'
```

The analysis also includes the exploratory text replacement control. Run this third job before analysis.

```bash
tmux new-session -d -s composition_swap \
  'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_composition.py --swap-text 2>&1 | tee experiments/logs/composition_swap.log'
```

The same random text mask determines which training clips receive a different clip's text instead of zero. Text assignments marked inactive now indicate that the original text was replaced. The audio and visual masks are unchanged. The replacement condition retains the triple second view of the full schedule. The benchmark trainer defaults to its original selection and inputs unless the new options are set.

After all three runs finish, execute the analysis.

```bash
export OPENBLAS_NUM_THREADS=1
python research/experiments/analyze_composition.py
python research/experiments/check_composition.py
python research/experiments/plot_composition.py
```

For each group of six fit clips, the pair-only schedule cycles VA, VT, AT twice and mixed cycles V, A, T, VAT, VAT, VAT. The last four clips in the random order use VA, VT, VA, AT versus V, A, VAT, VAT. These match per-epoch exposure for each modality over the training set before dropout. The four residual slots rotate separately and receive a fresh permutation at the next block. Effective rates differ slightly after dropout. Assigned pattern indices follow the schedule experiment with 7 encoding a clean repeat. All exposure summaries refer to second views.

[Training](../experiments/train_composition.py) · [Results](composition.md) · [Exposure](composition_exposure.csv) · [Per-seed scores](composition_metrics.csv) · [Paired effects](composition_contrasts.csv) · [Figure](../figures/composition.png)


## Matched noisy transcript training screen

Use a fresh project copy with the archived benchmark inputs and composition_full baselines for both architectures. The scripts resume cached features and weight files. For an independent rerun start with a new working directory without experiments/features_asr_pairs or generated asr_dev_*.json and asr_pick.json files. All jobs below run on CPU. The model cache needs the local Whisper base.en CTranslate2 conversion described in the paired WER section and the three original text encoders. No new model downloads are required.

Run the decoding and encoding stages from the project root. The optional second decoder fills the latter half of the same deterministic cache in reverse order. Its progress numbers are offsets, not totals. Encoding waits for complete blocks.

```bash
tmux new-session -d -s asr_pairs 'set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/extract_asr_pairs.py 2>&1 | tee experiments/logs/asr_pairs.log'
tmux new-session -d -s asr_tail 'set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/extract_asr_pairs.py --tail 2>&1 | tee experiments/logs/asr_tail.log'
tmux new-session -d -s asr_encode 'set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/encode_asr_pairs.py 2>&1 | tee experiments/logs/asr_encode.log'
```

Two trainers save weights and development scores before waiting for the selector. The selector writes a common development choice before either trainer scores test conditions. It can start alongside the trainers. The original train-only PCA and scaler objects are reused to project the newly decoded features. The 768 fit IDs are the sole source of noise differences. All 256 sampled development IDs remain separate.

```bash
for arch in TMC Softmax; do
  tmux new-session -d -s asr_train_$arch "set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_asr.py $arch 2>&1 | tee experiments/logs/asr_train_$arch.log"
done
tmux new-session -d -s asr_select 'set -o pipefail; export OPENBLAS_NUM_THREADS=1; python -u research/experiments/select_asr.py 2>&1 | tee experiments/logs/asr_select.log'
```

After both test evaluations complete, run the paired analysis and independent checks.

```bash
export OPENBLAS_NUM_THREADS=1
python research/experiments/analyze_asr.py
python research/experiments/check_asr.py
python research/experiments/plot_asr.py
```

[Protocol](../experiments/asr_protocol.md) · [Development ranking](asr_development.csv) · [Locked choice](asr_pick.json) · [Results](asr_training.md) · [Metrics](asr_metrics.csv) · [Contrasts](asr_contrasts.csv)

The optional workers below precompute independent blocks and late Softmax checkpoints in the shared cache. They use identical seeds, feature ordering and model settings. They are unnecessary for a sequential rerun. In the recorded run, the encoder resumed after a partially written input set. The current encoder waits for all parts of a block.

```bash
for block in last middle; do
  tmux new-session -d -s asr_encode_$block "set -o pipefail; export HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/encode_asr_pairs.py --$block 2>&1 | tee experiments/logs/asr_encode_$block.log"
done
tmux new-session -d -s asr_assist 'set -o pipefail; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2; python -u research/experiments/train_asr.py Softmax --assist 2>&1 | tee experiments/logs/asr_assist.log'
```

To reproduce the [prediction transition analysis](asr_transitions.md) after the main reports, run `OPENBLAS_NUM_THREADS=1 python research/experiments/asr_transitions.py`.

## Directional consistency and error transitions

From the project directory use the original benchmark feature caches, composition full references, and the CPU environment above. The trainer uses one shared projected input archive, six CPU subprocesses with one thread each, fixed epochs, and the unmodified feature consistency term. Keep CUDA hidden to prevent PyTorch optimizer initialization from using the GPU. The parent spawns one worker per seed. A failed seed can be repeated after preparation with the seed number as the positional argument, using the same environment and a detached session.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python research/experiments/check_directional_loss.py
tmux new-session -d -s directional_train 'set -o pipefail; export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/train_directional.py 2>&1 | tee experiments/logs/directional_train.log'
```

In the recorded run, optimizer initialization attempted GPU access in three workers. Seeds 42, 43 and 47 were restarted separately with CUDA hidden. Their logs are directional_42.log, directional_43.log and directional_47.log under experiments/logs. The parent log includes the initial failures. The first comparison requires all 72 prediction files and agreement of the first three baseline seeds with the archived probabilities. The current script hides CUDA before importing PyTorch.

After the main training run ends, launch the additional 24 class-weighted runs with the same prepared training inputs.

```bash
tmux new-session -d -s directional_extra 'set -o pipefail; export CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -u research/experiments/train_directional.py --extension 2>&1 | tee experiments/logs/directional_extra.log'
```

Run the analysis once all 96 prediction files are saved.

```bash
export OPENBLAS_NUM_THREADS=1
python research/experiments/analyze_directional.py
python research/experiments/check_directional.py
python research/experiments/plot_directional.py
```

[Protocol](../experiments/directional_protocol.md) · [Loss implementation](../experiments/directional_loss.py) · [Training](../experiments/train_directional.py) · [Report](directional.md) · [Per-seed metrics](directional_metrics.csv) · [Effects](directional_effects.csv) · [Plot](../figures/directional.png)

## Shared waveform study and paired filters

Run from the project root after the benchmark and directional study. The directional archive provides the matched baseline and the original PCA cache. Use a fresh output directory for a new study because completed chunks and run files are reused by name. Local-only models include Whisper base.en INT8, HuBERT large ER, Siebert, Cardiff and MiniLM. The CPU workers use a single BLAS thread. Independent feature jobs log to experiments/logs. The projection step waits for feature batches.

```bash
bash research/experiments/launch_shared.sh
tmux new-session -d -s shared_audit 'bash research/experiments/shared_run.sh audit'
tmux new-session -d -s shared_project 'bash research/experiments/shared_run.sh project train analyze'
```

After the audit and analysis finish, run the checks, rank diagnostics and report. The stored p array is indexed by visual condition, acoustic draw, transcript draw, clip and class. The two visual conditions are unobstructed and surgical mask. Draws are unperturbed, A and B. The archive array is indexed by clean or triple condition, clip and class. Raw and projected speech inputs remain under experiments/shared_speech. The audit records the waveform hashes. The [protocol](../experiments/shared_protocol.md) defines the controls.

```bash
tmux new-session -d -s shared_verify 'bash research/experiments/shared_run.sh check rank report'
```

Run the following studies sequentially after the paired waveform experiment. The [filter protocol](../experiments/noise_protocol.md), [channel protocol](../experiments/channel_protocol.md) and [rank protocol](../experiments/rank_protocol.md) document the comparisons. The exact filter uses the first study matrices for verification. Channel training reuses six existing all-channel filter fits. Run scripts write separate logs for each stage. The rank script also scores its matched speech probe.

```bash
tmux new-session -d -s paired_followups 'set -eo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" HF_HOME=/mnt/data/duy-nguyen/.cache/huggingface
bash research/experiments/noise_run.sh filter train analyze check
python -u research/experiments/exact_filter.py 2>&1 | tee experiments/logs/exact_filter.log
bash research/experiments/exact_run.sh
bash research/experiments/probe_run.sh filters
bash research/experiments/channel_run.sh
bash research/experiments/probe_run.sh channel
bash research/experiments/rank_run.sh'
```

The filter matrices multiply row features on the right. To deploy them, the first torch Linear weight becomes W Fᵀ with its bias unchanged. Vision metadata columns remain unchanged. For every fit the code compares probabilities before and after folding on the full triple condition. The probe replay loads saved CPU weights and checks clean and triple predictions against the archive. Per-seed metrics in noise_metrics.csv and exact_metrics.csv use fractions. The corresponding summaries, channel, ranking and shared speech tables use percentages. Source intervals condition on trained models and do not correct for multiple comparisons.

After the three probes are available, use `OPENBLAS_NUM_THREADS=1 python research/experiments/check_followups.py` to verify the full test summaries against per-seed metrics and independently replayed probe archive scores.

## Transfer to CMU-MOSI

The [protocol](../experiments/mosi_protocol.md) specifies the nonzero official test subset. Use the original raw videos and local frozen encoders. The baseline models are verified against the earlier directional archive. The mean-direction method reuses the first three seeds and trains three more. No CMU-MOSI observations enter any model fit.

```bash
bash research/experiments/mosi_run.sh launch
bash research/experiments/mosi_run.sh duplicates
tmux new-session -d -s mosi_encode 'bash research/experiments/mosi_run.sh encode'
tmux new-session -d -s mosi_models 'bash research/experiments/mosi_run.sh models'
bash research/experiments/mosi_assist.sh
tmux new-session -d -s mosi_project 'bash research/experiments/mosi_run.sh project && bash research/experiments/mosi_run.sh evaluate && bash research/experiments/mosi_run.sh check'
```

The assist script fills the visual cache in reverse order. It is optional. The projection worker waits for the feature jobs. If model replay is still running when projection finishes, run the last two stages after the weights are available.

## Rank-one correction

After the CMU-MOSI model replay has written the extra baseline and mean-direction weights, run the [rank-one study](../experiments/anchor_protocol.md) on MOSEI and MELD. It reuses the saved channel controls and scores the shared-noise probe after development and archive scoring.

```bash
tmux new-session -d -s anchor_train 'bash research/experiments/anchor_run.sh fit train analyze probe'
```

## Joint uncertainty check

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/experiments/seed_source.py` after the channel and paired speech studies. Each row of [seed_source.csv](seed_source.csv) contains a paired 8,000-draw source and training-seed bootstrap, the minimum and maximum of the six seed estimates, their first and last three averages, and the range when removing one source at a time.

Run `python research/experiments/plot_transfer.py` to render the [channel figure](../figures/channel_transfer.png).

Use `OPENBLAS_NUM_THREADS=1 python research/experiments/check_followups.py --anchor` to check the rank-one archive. After the MOSI check finishes, run `bash research/experiments/mosi_run.sh paths` to append speaker-source and seed intervals for the speech comparisons. Source groups are video IDs, which may be an imperfect proxy for speaker identity.

## Compare the three speech probes

After completing the transfer checks, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/experiments/three_corpora.py`. This writes [class-level results](three_corpora.csv) and the [comparison plot](../figures/three_corpora.png). Use this file for consistently seeded intervals across all three corpora. Independent studies used different bootstrap seeds and draw counts, so endpoints can differ slightly.

## Fixed-budget text dropout

```bash
tmux new-session -d -s drop_train 'bash research/experiments/drop_run.sh'
```

The [protocol](../experiments/drop_protocol.md) defines four treatments. The training script binds the current keep flags to the dropout policy without changing the other training modes. The paired probe scores are computed on 128 MOSEI, 128 MELD and 656 MOSI examples. The last corpus has only one noise draw. Its probabilities are duplicated for array shape compatibility and only the first copy enters scoring.

Run `python research/experiments/paper_brief.py` after the figures are available to reproduce the [experimental brief](speech_noise_brief.pdf). The brief uses the rounded exploratory estimates recorded in the [three-corpus summary](../findings/three_corpora.md).

## Competing speech control

Use the [competing speech protocol](../experiments/babble_protocol.md) after the three earlier acoustic probes and dropout comparison. From the project root, run the following commands.

```bash
bash research/experiments/babble_run.sh launch
tmux new-session -d -s babble_encode 'bash research/experiments/babble_run.sh encode'
tmux new-session -d -s babble_eval 'for stage in project evaluate check; do bash research/experiments/babble_run.sh "$stage" || exit; done'
```

The paired audio and transcript hashes must agree. The speech donor IDs and original waveform hashes appear in the audit file. Each source must be in the MOSEI model-fit partition. MOSI results use one white-noise draw and one competing-speech draw. Repeated array slots for white noise on MOSI are excluded from evaluation.

After checking the competition results, run `bash research/experiments/babble_run.sh class` and `bash research/experiments/babble_run.sh drift` to decompose the class interaction. A positive decision drift is the increased percentage of positive decisions at the existing threshold, averaging the positive and negative classes equally.

## Equal-SNR acoustic correction

The [study design](../experiments/drift_protocol.md) uses the original white-noise bank and the competing-speech evaluation cache. The separate training subset explicitly excludes all donor videos from the target's source group. The fit stage waits for all audio files.

```bash
bash research/experiments/drift_run.sh launch
tmux new-session -d -s drift_models 'bash research/experiments/drift_run.sh fit train evaluate check'
```

The eval stage writes the full archive comparison, a separate matched noise comparison and MOSI clean guardrails. The check stage recomputes all matched-probe contrasts from saved predictions.

Run `bash research/experiments/drift_run.sh geometry` to check the estimated direction across 200 random half-splits by training target video and the held-out corpora. The half splits are a stability diagnostic, not independent replications. The background speech donor pool is shared. The geometric analysis uses no test labels.

The paired feature intervention can be reproduced with `bash research/experiments/drift_run.sh frozen`. It holds the classifier, transcript and visual features fixed. For an acoustic pair B and W let P be the one-dimensional projector estimated from the fit partition and let r = (B−W)P. Compare B, W, B−r and W+r. The mean of the two changes B versus B−r and W+r versus W is reported as average contribution. The two recordings are required only for this diagnostic. It cannot serve as a single-input test method.

## Individual switches and controls without direct audio

```bash
tmux new-session -d -s silent_controls 'set -e
bash research/experiments/drift_run.sh switch muted clean summary
bash research/experiments/silent_run.sh train archive probe'
```

The [comparison](silent_comparison.md) distinguishes muting the acoustic input at inference from training without it. The [switch analysis](drift_switch.csv) uses class-balanced means and includes predictions that change from negative to positive or the reverse. Both-correct recall is the average of the two recalls requiring correctness on both versions of a clip. The intervention with fixed transcripts varies only the acoustic signal. The joint intervention changes both the acoustic and ASR inputs.

## Held-out severity test

Use the same interference waveforms at 0 and 10 dB. This study requires the paired white and speech probe inputs and the saved drift classifiers. It recomputes the first 5 dB draw and checks the predictions against the previous study.

```bash
bash research/experiments/severity_run.sh launch
tmux new-session -d -s severity_eval 'bash research/experiments/severity_run.sh evaluate analyze check'
```

Run `bash research/experiments/drift_run.sh summary` for the acoustic mechanism figure and tables. Run `python research/experiments/verify_reports.py` and `python research/experiments/export_study.py` to validate the reports and assemble the score-and-code archive. Model weights, original recordings, raw transcripts and per-clip prediction arrays stay in the workspace.

After severity evaluation, run `bash research/experiments/severity_run.sh compare` for paired comparisons that average severity within clip. Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/experiments/confidence_control.py` to check temperature scaling and logit spread, using only the reserved MOSEI calibration group to estimate these values. The ranking statistic is a descriptive test metric.

## Phase control

```bash
bash research/experiments/phase_run.sh launch
tmux new-session -d -s phase_eval 'bash research/experiments/phase_run.sh evaluate analyze'
```

The [phase protocol](../experiments/phase_protocol.md) preserves the interference magnitude spectrum at 5 dB. The evaluation checks the saved original white-noise and competing-speech predictions before calculating any contrasts.

## Replication on the remaining foreground sources

The [replication design](../experiments/replication_protocol.md) excludes the earlier paired waveform probe source groups and uses a different training donor pool. Apply the existing correction to reference and archived ASR transcripts without refitting.

```bash
bash research/experiments/replication_run.sh launch
tmux new-session -d -s replication_eval 'bash research/experiments/replication_run.sh evaluate analyze check'
```

After replication, run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/experiments/attenuation.py`. The half control scales the projected acoustic input by 0.5. The mixture control averages output probabilities of the paired baseline with and without audio. In attenuation.csv, score is the control value and contrast_minus_control is the difference between the corrected classifier and the control.

## Joint replication on the additional test sources

After the acoustic replication, regenerate exactly its waveforms and verify each hash before decoding. Encode unperturbed audio separately with the same pooling for all three versions.

```bash
bash research/experiments/joint_run.sh launch
tmux new-session -d -s joint_speech_eval 'bash research/experiments/joint_run.sh evaluate analyze check'
```

The prediction array axes are architecture, seed, method, audio condition, transcript condition, clip and class. The audit and classifier scores stay under research/results. Raw transcripts stay in the workspace cache.

## Matched changes in transcript embeddings

Use the completed shared, drift, replication and joint feature caches, directional inputs and baseline checkpoints. Run from the project root. After the decode and encode sessions finish, run projection through scoring. The final step uses both the joint and paired prediction arrays.

```bash
bash research/experiments/paired_run.sh launch
tmux new-session -d -s paired_replay 'bash research/experiments/paired_run.sh project train evaluate analyze check archive && OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/experiments/path_balance.py 2>&1 | tee experiments/logs/path_balance.log'
```

Use an empty paired_runs directory for a fresh training replay. Training skips existing complete checkpoint and prediction pairs. The digest in each result tracks sample order, selected donor, signed coefficient and transcript dropout. The evaluation checks digest equality across interventions and reproduces the earlier baseline probabilities before reporting scores. The original archive uses human reference text and clean video in its clean condition. The joint probe instead keeps the surgical mask and uses unperturbed greedy ASR as its reference.

## Orientation experiment and seed uncertainty

After the paired experiment run the following from the project root.

```bash
tmux new-session -d -s orient_replay 'export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 && bash research/experiments/orient_run.sh train evaluate analyze check archive && python research/experiments/transcript_summary.py 2>&1 | tee experiments/logs/transcript_summary.log && python research/experiments/single_check.py 2>&1 | tee experiments/logs/single_check.log'
```

The orientation digest records the original random stream before overriding the sign. The random-sign comparison reuses the shared model, with equality checked on all nine input combinations. Archive tables condition on fitted models. The single-draw follow-up additionally resamples seeds with both architectures retained, using 8,000 draws. It was motivated by the observed archive results. All intervals are pointwise and exploratory.

## Transfer of transcript augmentation to MOSI

Use the existing projected MOSI inputs and completed paired and orientation model checkpoints. The scorer reproduces the baseline prediction array for all seven conditions. Excluded indices in the effects table are zero-based and −1 denotes the official full sample.

```bash
tmux new-session -d -s asr_transfer 'CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -u research/experiments/transfer_asr.py 2>&1 | tee experiments/logs/transfer_asr.log'
```

## Alignment of speech in the ASR window

From the project root use the existing joint waveform and transcript caches, paired_training/test.npz for the unshifted features, and the paired baseline weights from mosi_models. The projection is refitted exclusively on the model-fit subset of MOSEI. The experiment uses a 12-second feature window for recordings capped at ten seconds. The shift is exactly 5,120 samples at 16 kHz. Each command launches or uses detached sessions. Evaluation waits for shifted embeddings and the repeat check waits for eight control batches.

```bash
bash research/experiments/offset_run.sh launch
for j in 0 1; do tmux new-session -d -s offset_repeat_$j "bash research/experiments/offset_run.sh repeat $j 2"; done
tmux new-session -d -s offset_scoring 'bash research/experiments/offset_run.sh evaluate analyze check screen'
```

See the [design](../experiments/offset_protocol.md), [results](offset.md), [repeat check](offset_repeat.csv) and [screening comparison](offset_screen.csv). The screening comparison reports descriptive means of run-level rates. Only the confidence and displacement rankings use continuous scores. The median rule uses one more transcript and another text encoding than the paired baseline. It requires no additional training.

### Matched unshifted rerun and numerical checks

The original repeat control was sensitive to decoder execution. Preserve the existing caches for exact score reproduction. Fresh decoding can yield different hypotheses. Start these steps after the first alignment experiment, from the project root. Let all extraction sessions finish before the final scoring session.

```bash
mkdir -p experiments/offset_matched
for pair in sanity:4 matched:6 matchencode:4 duplicate:4; do
    mode=${pair%:*}
    n=${pair#*:}
    for ((i=0;i<n;i++)); do
        tmux new-session -d -s "offset_${mode}_$i" "bash research/experiments/offset_run.sh $mode $i $n"
    done
done
tmux new-session -d -s matched_scoring 'bash research/experiments/offset_run.sh alignment compare verify summary'
```

The [matched report](alignment.md) uses the same one-thread INT8 decoder settings for both members of the primary embedding average. Its audit retains the field name shift_errors for the second unshifted decode. The repeat comparison tests four unshifted runs on 192 waveforms. Each offset_duplicate file has 48 same-batch controls. No score is used to set a threshold.

### Transfer with same-batch decoding

Use the frozen MOSI archive, original videos, and the same classifiers. Each batch alternates which alignment is presented first, grouping four features per clip. The batch analysis below concerns MOSEI and MELD only. The transfer step waits for all MOSI inputs.

```bash
tmux new-session -d -s alignment_batch 'bash research/experiments/offset_run.sh batch'
mkdir -p experiments/alignment_mosi
for pair in mosi:6 mosiencode:6; do
    mode=${pair%:*}
    n=${pair#*:}
    for ((i=0;i<n;i++)); do
        tmux new-session -d -s "align_${mode}_$i" "bash research/experiments/offset_run.sh $mode $i $n"
    done
done
tmux new-session -d -s align_transfer 'bash research/experiments/offset_run.sh transfer transfer_analysis transfer_check mechanism words'
```

[Matched batch sensitivity](alignment_batch.csv) · [MOSI results](alignment_mosi.md)

For the alignment synthesis, run the summary step after all four duplicate-control CSV files exist. Use the completed MOSI analysis for the mechanism and word-error breakdowns. The archive stores scripts, aggregate scores, per-clip waveform hashes and error counts. It excludes transcripts, source audio and trained weights. When reporting precision, distinguish the paired seed and foreground-source intervals from the supplementary eight-clip batch resampling.

## Conventional beam and selective second decoding

Start with the completed alignment and offset studies and frozen MOSEI classifiers. Training calibration IDs come from the source-disjoint training subset in submission_benchmark.npz. Beam generation uses CTranslate2 4.8.1 on CPU with width 2 and two hypotheses. Run from the project root. The scoring job waits for the text features. Run beam_cost after the four timing sessions finish.

```bash
bash research/experiments/beam_run.sh launch
for i in 0 1 2 3; do tmux new-session -d -s beam_timing_$i "bash research/experiments/beam_run.sh timing $i"; done
tmux new-session -d -s beam_scoring 'bash research/experiments/beam_run.sh evaluate analyze check'
tmux new-session -d -s selective_scoring 'bash research/experiments/redecode_run.sh redecode redecode_analysis redecode_check'
tmux new-session -d -s timing_summary 'bash research/experiments/beam_run.sh cost'
```

[Beam protocol](../experiments/beam_protocol.md) · [Two-hypothesis scores](beam.md) · [Decoder costs](beam_cost.csv) · [Selective protocol](../experiments/redecode_protocol.md) · [Request rates](redecode.md)

## Source-disjoint validation check

Preserve the training-only thresholds from redecode.py and the frozen models. Use the official validation sources already represented in the archived binary sentiment features. Select one per group with the frozen seed in holdout_data.py. Use the CPU pipeline below. Optional assistant workers only fill missing acoustic cache entries as the other jobs finish. The scoring session waits for features. The selective comparison is a separate retrospective analysis of the earlier probe.

```bash
tmux new-session -d -s beam_secondary 'bash research/experiments/beam_run.sh selective'
bash research/experiments/holdout_run.sh launch
tmux new-session -d -s holdout_assist_launch 'bash research/experiments/holdout_assist.sh 2>&1 | tee experiments/logs/holdout_assist_launch.log'
tmux new-session -d -s holdout_scoring 'bash research/experiments/holdout_run.sh evaluate analyze check'
```

The [validation protocol](../experiments/holdout_protocol.md) fixes the comparison on 342 validation sources. No test foreground is reused. MOSEI validation has prior development use. The interference pool is drawn from model-fit speech. Cached first and second transcripts are scored with the original training-calibrated confidence and ratio thresholds. The rates are simulated under the fixed decodes.

After scoring and the independent score checks, run the following to reproduce the summary and figures.

```bash
tmux new-session -d -s source_summary 'bash research/experiments/redecode_run.sh holdout_summary beam_figure paper_brief verify_reports export_study'
```

The secondary path analysis uses the validation feature cache from holdout_evaluate.py. It asserts equality of all diagonal predictions with the locked baseline before computing crossed conditions.

```bash
tmux new-session -d -s holdout_paths 'bash research/experiments/holdout_run.sh paths'
```

## Crossed decision analysis

Use completed beam, alignment and validation caches and the twelve paired model weights. The inference stage uses six CPU workers. From the project root run the following.

```bash
tmux new-session -d -s crossed_study 'bash research/experiments/redecode_run.sh crossed_run crossed_analysis crossed_check crossed_repeat crossed_plot'
cd research/paper/crossed && tectonic main.tex
```

Wait for the detached stages before compiling the figure in the manuscript. Then from the project root use `python research/experiments/crossed_pack.py` and `python research/experiments/crossed_public.py`. The compact package includes anonymous predictions for the primary contrasts and aggregated patterns for secondary checks. The full results retain all UAR, macro-F1, Acc-2, ECE and within-decoder unperturbed ASR gaps. The beam cohort refers to the test probe, regardless of the decoder being evaluated. The masked greedy contrasts alone define the adjusted family.
