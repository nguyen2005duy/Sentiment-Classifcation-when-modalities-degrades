# Research directions for masked multimodal sentiment

## Exploratory audit of cached Whisper transcripts

The December 17, 2026 audit joined 3,126 cached Whisper test outputs to their reference transcripts by sample ID. It counted clips with an explicit English negation marker in the reference and no such marker anywhere in the ASR output. The rule recognizes `no`, `not`, `never`, `cannot`, and contractions ending in `n't`.

| Dataset | Reference has a marker | Muffled ASR has none | Muffled + 5 dB noise ASR has none |
|---|---:|---:|---:|
| CMU-MOSEI | 462 | 49 | 104 |
| MELD | 256 | 30 | 66 |
| Pooled | 718 | 79 (11.0%) | 170 (23.7%) |

The marker count screens for candidates for annotation. Negation scope, paraphrases, sentiment changes, and downstream prediction errors require separate checks. Both cached conditions use filtered speech. A clean-audio Whisper baseline and an unfiltered noisy baseline are needed to estimate the effects of filtering and background noise separately.

Run from the workspace root with the existing NumPy environment.

```bash
python additional_data/wav_transcript/research/experiments/audit_asr_negation.py
```

## 1. Test which ASR errors change sentiment and when other modalities recover it

Start with matched transcript repairs on the same utterances. Align each ASR output to its reference and annotate changes to polarity words, negation scope, and intensifiers. Include a control with the same number and type of edits to words that preserve sentiment. Compare the original ASR transcript with each repaired version using text only, audio plus text, video plus text, and all three channels. Cross clean and occluded video with clean and degraded audio features extracted from the corresponding waveforms. Estimate whether the benefit of a sentiment-bearing repair changes with the available audiovisual information.

Use a fixed protocol on a new MOSI evaluation with the models and repair rules frozen in advance. Report results by dataset, using source-video or dialogue clusters for intervals. Track paired wrong-to-right and right-to-wrong transitions, UAR, macro-F1, negative log-likelihood, and the frequency of high-confidence errors. Report the ASR edit analysis with and without background noise. Reference-assisted repairs diagnose failure modes and are available only during evaluation.

Prior work already found that WER can poorly predict downstream performance and proposed sentiment-word-aware multimodal refinement. The distinct question is how much speech degradation changes sentiment-bearing errors, and how much specific audio and visual conditions alter their downstream impact. [ASR errors and downstream affect tasks](https://aclanthology.org/2021.wassa-1.26/) · [Sentiment-word-aware multimodal refinement](https://aclanthology.org/2022.findings-acl.109/) · [Robust-MSA](https://ojs.aaai.org/index.php/AAAI/article/view/27078)

### Completed pilot

Three seeds of logistic regression evaluated 255 utterances with matched one-word repairs and 3,126 utterances with original Whisper transcripts. On the matched subset, adding clean video to text and filtered audio improved accuracy by 3.79 points. Adding masked video improved it by 0.78 points. Replacing clean video with masked video reduced accuracy by 3.01 points on the matched subset and 0.82 points on the full test set. The matched-versus-remaining difference was −2.38 points with a 95% cluster-bootstrap interval spanning zero. The pooled text-only cue repair estimate was +3.01 points over its ordinary-word control, with an interval spanning zero. The estimates support exploring the role of visible facial evidence and leave the role of particular ASR edits unresolved.

The simple classifiers reused cached features. Whisper and HuBERT used the same low-pass filter with different maximum clip lengths of 12 and 10 seconds, respectively. The edit labels came from lexical rules. [Results](paired_asr_repair.md) · [Per-clip matched predictions](paired_asr_repair.csv) · [Experiment script](../experiments/run_paired_asr_repair.py)

### Feature stability follow-up

A three-seed probe ranked frozen face features by their sentiment class separation and their change between clean and surgical-mask versions of the same training clip. The 64 selected features had lower drift on held-out N95 and dark-cloth simulations than a 64-feature baseline based on class separation alone. On the pooled dark-cloth evaluation, balanced accuracy was 61.7% with stability selection, 60.6% with class separation alone, and 53.1% with all full-face features. The balanced-accuracy gain over class-separation selection did not repeat within either dataset, and MELD transfer remained near chance. The result supports a controlled feature-stability study with explicit domain checks. [Signal probe](stable_signal_probe.md) · [Experiment script](../experiments/run_stable_signal_probe.py)

Earlier work in occluded facial expression recognition has used region selection and exposed-face features. The specific experiment here ranks individual embedding dimensions using clean and masked versions of the same utterance, then checks whether they remain useful under different mask styles for binary sentiment. [Occlusion-aware region selection](https://pmc.ncbi.nlm.nih.gov/articles/PMC8573424/) · [Exposed-feature analysis for masked facial expression recognition](https://www.mdpi.com/2076-3417/15/19/10433)

The follow-up added the selected face features to a Whisper text and filtered-audio baseline. Pooled UAR rose from 68.2% to 69.4% for N95 and 69.0% for dark cloth. The paired accuracy intervals included zero for both masks, and calibration error increased. The retained signal is clearer in the visual-only probe than in full fusion. Both experiments use simulated masks and previously cached encoders. [Fusion results](stable_signal_fusion.md)

Run both modes from the project directory with the existing environment.

```bash
python research/experiments/run_stable_signal_probe.py
python research/experiments/run_stable_signal_probe.py --fusion
```

## 2. Compare simulated acoustics with recordings of actual masks

Use measured attenuation curves for surgical, respirator, and cloth masks in place of a shared cutoff. Compare Whisper errors from simulated and actual masks using matched sentences where possible. The German BELMASK matrix sentences have known transcripts and allow an acoustic and ASR validation. The English Audio-Visual Face Cover Corpus is another candidate for testing generalization of speech effects. A claim about downstream sentiment under actual masks requires sentiment labels or a separate paired sentiment recording study.

Actual masked audio, video, and ASR have already been studied for emotion recognition. The open question here is whether a simulation preserves the transcription errors and downstream behavior that matter for sentiment. [Masked multimodal emotion recognition](https://www.isca-archive.org/interspeech_2023/bujnowski23_interspeech.pdf) · [Measured attenuation by mask type](https://pubmed.ncbi.nlm.nih.gov/33138498/) · [BELMASK](https://doi.org/10.5281/zenodo.10730794) · [Audio-Visual Face Cover Corpus](https://www.isca-archive.org/interspeech_2012/fecher12_interspeech.pdf)

## 3. Test a small fusion policy after measuring the recovery signal

If audio or vision materially recovers corrupted text predictions on held-out data, train a policy to predict whether adding those modalities improves the text model's decision. Use source-grouped out-of-fold training predictions from matched degraded views to estimate the improvement. Use only signals available at inference, such as disagreement between ASR hypotheses or between modality predictions. Compare against always fusing, temperature-scaled softmax, and the existing evidential models. Evaluate net recovery and risk at matched coverage.

Reliability- and utility-aware routing are already active areas. The case for a method contribution depends on whether supervision from paired errors specific to this benchmark delivers an advantage on a held-out corruption or dataset. [Reliability-aware evidential sentiment fusion](https://www.mdpi.com/2079-9292/15/16/3624) · [Utility-aware adaptive expert routing](https://arxiv.org/abs/2612.20910)

## Evaluation prerequisites

Add clean and noisy Whisper controls, re-extract each audio feature family from the waveform assigned to its condition, and remove transcript-derived metadata whenever text is dropped or replaced. Document MELD as a transfer dataset with development-set model selection, or include its official training split before comparing against in-domain baselines. Freeze the follow-up design before generating the new MOSI conditions.

## Direction of prediction changes under occlusion

The [paired polarity audit](polarity_audit.md) and [class recall figure](../figures/polarity.png) show a more consistent change in predicted polarity than in aggregate performance. Across three fusion models, three seeds and three synthetic mask styles, mean predicted positive probability declined in 53 of 54 overlapping comparisons. On MELD the average positive recall loss was 6.80 points while negative recall rose 2.16 points. The training-only mean feature corrections failed to establish a UAR improvement. Keep these as controls.

Prior work reports [negative shifts in human judgments](https://www.nature.com/articles/s41598-023-31680-y) and studies [automatic masked expression classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC10067009/). The candidate contribution here is measuring how signed prediction changes persist in multimodal sentiment after fixing speech inputs, how opposing class effects can cancel in UAR, and whether patch location accounts for the shift across corpora.

For independent confirmation, lock the mask generator, estimands, matched audio/text, and sampling rules before evaluating a new cohort. Use a second visual encoder to check whether the common FER-ViT explains the result. Report positive and negative recall separately alongside UAR. A simple follow-up training objective would penalize the squared mean change in predicted positive probability within each true class between masked and clean views of a training batch. Compare against ordinary paired consistency and an unconditional mean penalty. Select the strength on development data and keep the existing tests exploratory.
