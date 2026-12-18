"""Generate the report from existing measured JSONs, never from paper numbers."""
import json
from pathlib import Path
import datetime

ROOT = Path(__file__).resolve().parents[1]
lines = ['# Measured project results','',
         'Generated from local experiment JSON files. Published paper scores are not mixed into these tables.','',
         '## Full-split MOSI: adapted upstream architectures','',
         'Three neural training seeds (42/43/44); official 1,284/229/686 split; MMSA BERT features; compact project hyperparameters. Mean ± population standard deviation. Binary accuracy below excludes targets with exact-zero sentiment.','',
         '| Model / training | Clean MAE ↓ | Pearson ↑ | Binary accuracy ↑ | Missing-visual MAE ↓ |',
         '|---|---:|---:|---:|---:|']
for file in sorted((ROOT/'results').glob('mosi_*/summary.json')):
    d = json.loads(file.read_text()); agg = d['aggregate']; c = agg['clean']; m = agg['missing_visual']
    def fmt(v,pct=False):
        scale = 100 if pct else 1
        return f"{v['mean']*scale:.3f} ± {v['std']*scale:.3f}"+('%' if pct else '')
    lines.append(f"| {d['model']} / {file.parent.name.rsplit('_',1)[-1]} | {fmt(c['mae'])} | {fmt(c['pearson'])} | {fmt(c['acc2_exclude_zero'],True)} | {fmt(m['mae'])} |")
lines += ['', 'These run unchanged MMSA architecture code with an adapted training harness. LMF/TFN pool audio/vision; MulT retains temporal sequences. They are not exact reproductions of published paper scores. Missing visual here means zeroed normalized features, not a face mask. Small ablation differences indicate weak visual reliance and cannot demonstrate face-mask robustness. Checkpoints, predictions and validation histories accompany each run.','',
          '## MELD: full-split text references','',
          'TF-IDF + logistic regression; training-only vocabulary, validation macro-F1 selects C; official 9,989/1,109/2,610 split.','',
          '| Task | Accuracy | Macro-F1 | Weighted-F1 | Majority accuracy |','|---|---:|---:|---:|---:|']
found = False
for file in sorted((ROOT/'results').glob('meld_text_*.json')):
    d = json.loads(file.read_text()); t = d['test']; found = True
    lines.append(f"| {d['task']} | {t['accuracy']*100:.2f}% | {t['macro_f1']*100:.2f}% | {t['weighted_f1']*100:.2f}% | {d['majority_test']['accuracy']*100:.2f}% |")
if not found: lines.append('| Pending | — | — | — | — |')
lines += ['', 'These are text-only references, not multimodal or masked-face results.','', '## Paired raw-video spatial-occlusion pilot','']
pilot = ROOT/'results/mosi_masked_pilot.json'
if pilot.exists():
    d = json.loads(pilot.read_text())
    lines += [f"Counts: {d['counts']}. Mean direct face-detection coverage: {d['mean_face_detection_coverage']:.3f}. Unavailable visual/audio examples: {d['unavailable_visual']}/{d['unavailable_audio']}.",'',
              'Frozen ImageNet ResNet18 face features + MFCC statistics + TF-IDF/SVD transcripts; ridge fusion. Each mask acts on pixels before encoding. Same source frames/audio/text are paired across conditions. Limited-subset engineering pilot, not a full benchmark.','',
              '| Inputs / training | Clean MAE ↓ | Lower-face polygon MAE ↓ | Lower rectangle MAE ↓ | Upper control MAE ↓ | Missing visual MAE ↓ |',
              '|---|---:|---:|---:|---:|---:|']
    for run in d['runs']:
        c = run['conditions']
        cells = ' | '.join(f"{c[k]['mae']:.3f}" for k in ('clean','lower_face','lower_rectangle','upper_face','missing_visual'))
        lines.append(f"| {run['modalities']} / {run['training']} | {cells} |")
    lines += ['', 'Sampling configuration and source coverage are recorded in the feature metadata; small subsets remain uncertain. YuNet tracking is not validated active-speaker ground truth. Ridge is deterministic; repeated seed values would not measure independent training variability. Inspect the QA contact sheet before interpreting occlusion scores. Synthetic visual overlays do not reproduce physical-mask speech attenuation.']
else:
    lines.append('Pending: no paired raw-video metrics file exists yet. Feature-only scores above must not be substituted for this experiment.')
spatial = sorted((ROOT/'results').glob('mosi_spatial_*/spatial_summary.json'))
lines += ['', '## Full-split MOSI: paired raw-video neural evaluation','']
if spatial:
    lines += ['Official 1,284/229/686 split. Cached BERT text + raw-video ResNet18 face features + MFCC audio; paired pixel occlusion before encoding. Mean MAE across three training seeds; lower is better. These are adapted baselines, not paper reproductions.','',
              '| Model / training | Clean | Lower face | Lower rectangle | Upper control | Missing visual |',
              '|---|---:|---:|---:|---:|---:|']
    for file in spatial:
        d = json.loads(file.read_text()); c = d['aggregate']
        cells = ' | '.join(f"{c[k]['mae']['mean']:.3f} ± {c[k]['mae']['std']:.3f}" for k in ('clean','lower_face','lower_rectangle','upper_face','missing_visual'))
        lines.append(f"| {d['model']} / {d['training']} | {cells} |")
    lines += ['', 'Detection coverage, exact feature metadata, per-condition classification metrics, validation histories and per-example predictions are saved beside each spatial summary. No physical-mask claim is made.']
else:
    lines.append('Pending: extraction/training stages have not yet produced a full spatial summary. See `logs/continue_public_work.log` and shard logs.')
lines += ['', '## MOSEI feature baseline','']
mosei = ROOT/'results/mosei_lmf_clean/summary.json'
if mosei.exists():
    d = json.loads(mosei.read_text()); a=d['aggregate']['clean']
    lines += [f"Official release counts: {d['counts']}. Adapted LMF, three seeds; clean MAE {a['mae']['mean']:.3f} ± {a['mae']['std']:.3f}, Pearson {a['pearson']['mean']:.3f}, binary accuracy excluding exact-zero targets {a['acc2_exclude_zero']['mean']*100:.2f}%. This is a feature baseline, not a masked-face result.",'']
analysis = ROOT/'results/robustness_analysis.json'
if analysis.exists():
    d=json.loads(analysis.read_text())
    lines += ['## Paired robustness analysis','',
              'Source-video cluster bootstrap (2,000 resamples of 31 held-out videos / 686 clips), averaging per-clip MAE effects across three trained seeds. These intervals condition on the trained runs and synthetic occlusion protocol.','',
              '| Run | Lower-face minus clean MAE | 95% cluster interval |',
              '|---|---:|---:|']
    for e in d['occlusion_effects']:
        if e['condition']=='lower_face':
            lines.append(f"| {e['run']} | {e['mae_difference']:+.3f} | [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}] |")
    lines += ['', 'Augmentation comparisons use the same test examples and error definition:']
    for e in d['augmentation_effects']:
        if e['condition']=='lower_face':
            lines.append(f"- {e['model']}: augmented minus clean training on masked test MAE = {e['mae_difference']:+.3f}, 95% cluster interval [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}].")
    lines += ['', 'MER2024 attention architecture is evaluated on MOSI, not on the MER2024 dataset. The adapter pools BERT text and changes only a constant auxiliary-loss CUDA allocation for CPU compatibility. Its augmented result may reflect reduced visual reliance; compare with AT and missing-visual controls before attributing improved facial reasoning.','']
meld_pilot=ROOT/'results/meld_attention_pilot/pilot_summary.json'
if meld_pilot.exists():
    d=json.loads(meld_pilot.read_text())
    lines += ['', '## MELD paired emotion pilot','',
              f"Limited source-balanced subset: {d['counts']}; three seeds, validation macro-F1 selects checkpoints. Official split membership is retained. This is not a full benchmark.",'',
              '| Inputs / training | Clean macro-F1 | Lower-face macro-F1 | Clean accuracy |',
              '|---|---:|---:|---:|']
    for row in d['aggregate']:
        c=row['conditions']
        lines.append(f"| {row['modalities']} / {row['training']} | {100*c['clean']['macro_f1']['mean']:.2f}% | {100*c['lower_face']['macro_f1']['mean']:.2f}% | {100*c['clean']['accuracy']['mean']:.2f}% |")
    lines += ['',f"Direct face detection coverage: {d['feature_metadata']['mean_detection_coverage']:.3f}; visual input available for {d['feature_metadata']['available_visual']} of 300 examples. Results are weak and cannot establish cross-dataset robustness. Generic encoders, small training data, class imbalance, and unvalidated speaking-face association are limitations. QA contact sheets and per-example predictions are retained."]
lines += ['', '## Data preparation findings','']
for name in ('mer2024_labeled','meld_extraction'):
    file=ROOT/f'data/manifests/{name}.json'
    if not file.exists(): continue
    d=json.loads(file.read_text())
    if name=='mer2024_labeled':
        lines += [f"- MER2024 labeled subset: {d['clips']} clips matched to emotion labels and official subtitles; {d['missing_valence_labels']} missing valence labels remain null. The observed nonmissing valence range is {d['valence_range']}; no MOSI-scale assumption is imposed. No MER masks were generated."]
    else:
        missing={key:len(value) for key,value in d['missing_expected_clips'].items()}
        lines += [f"- MELD archive extracted; missing expected clips by official split: {missing}. macOS metadata files are skipped. Prefixed auxiliary clips retain their source names because some differ from unprefixed clips with the same apparent ID; they are not silently substituted."]
mer2023=ROOT/'data/manifests/mer2023_tests.json'
if mer2023.exists():
    d=json.loads(mer2023.read_text())
    lines += [f"- MER2023 test1/test2 media and labels are independently checksum-verified and extracted: {d['available_videos_by_split']}. Test3 has labels only in these small archives; the large training/unlabeled release is still downloading."]
overlap=ROOT/'data/manifests/mer_cross_year_overlap.json'
if overlap.exists():
    d=json.loads(overlap.read_text())
    lines += [f"- Cross-year leakage risk: all {d['overlap_count']} MER2023 test IDs occur in the MER2024 labeled pool ({d['overlap_by_mer2023_split']}); emotion disagreements: {d['emotion_disagreements']}. Never train on the entire MER2024 labeled pool and claim MER2023 tests are independent held-out samples. The complete overlap list is saved locally."]
lines += ['', '## What remains','',
          '- Finish MER2023/MER2024 large archive transfers and whole-release verification; tmux session `mer-downloads` keeps them running.','- Resume MOSEI raw video after Google Drive quota clears; existing chunks are retained and tmux retries every 30 minutes.','- Connect authorized IEMOCAP/MAFW archives when provider approval and locations are available.','- Full protocol reproductions of MMIN/IF-MMIN/TFR-Net/MissModal/Social-MAE/MIME have not been run; cloned releases are for inspection. MissModal at the pinned commit contains no model/training source.','- Strengthen encoders, validate tracking, and compare recent methods under identical features.','']
out = ROOT/'results/REPORT.md'
out.write_text('\n'.join(lines))
print(out)
