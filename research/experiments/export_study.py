"""Collect reports, metrics, figures and scripts without video, transcripts or weights."""
from pathlib import Path
import zipfile
root=Path(__file__).resolve().parents[1]
R=root/'results'
files=[root/'findings'/f'{k}.md' for k in ['shared_noise','three_corpora','acoustic_direction','drift_decision','offset','beam_decision','crossed']]
files+=[R/f'paired{x}' for x in ['.md','_bank.csv','_metrics.csv','_effects.csv']]
for s in ['crossed','holdout','beam','redecode','alignment','offset','transfer_asr','orient','single_check','transcript_summary','path_balance','paired_probe','shared','noise','exact','channel','rank','anchor','drop','mosi','babble','drift','silent','severity','phase','replication','joint_speech','attenuation','confidence','three_corpora','seed_source','speech_noise_brief']:
    files.extend(p for p in R.glob(s+'*') if p.suffix in ['.csv','.md','.pdf'] and 'clip_effects' not in p.name)
files+=list((root/'figures').glob('three_corpora.png'))+[root/'figures'/f'{k}.png' for k in ['crossed','beam_validation','shared','channel_transfer','drift','severity']]
files+=list((root/'experiments').glob('*.py'))+list((root/'experiments').glob('*.sh'))+list((root/'experiments').glob('*protocol.md'))
files+=[R/'submission_reproducibility.md',root.parent/'experiments/run_submission_benchmark.py']
for name in ['extract_micro_fer_gpu','extract_hubert_er_gpu','run_real_masked_asr_eval_gpu','run_paired_whisper_wer','train_evidential_noisy_multimodal_gpu']:
    p=root.parent/'experiments'/f'{name}.py'
    if p.exists():files.append(p)
files += [R/'crossed_paper.zip', R/'primary_patterns.npz'] + [p for p in (root/'paper/crossed').iterdir() if p.suffix in ['.pdf','.bib','.tex','.md']]
with zipfile.ZipFile(R/'speech_study.zip','w',compression=zipfile.ZIP_DEFLATED) as f:
    f.writestr('START_HERE.md','''# Speech noise study

Start with [the paper](research/paper/crossed/main.pdf), [decision analysis](research/findings/crossed.md), [the control study](research/findings/beam_decision.md), [the validation comparison](research/results/holdout.md), [the transcript alignment study](research/findings/offset.md), [MOSI transfer](research/results/alignment_mosi.md) and [the acoustic correction decision](research/findings/drift_decision.md). Read [the three-corpus findings](research/findings/three_corpora.md), [the competing speech test](research/results/babble.md) and [training results](research/findings/shared_noise.md). The archive contains reports, score tables and source scripts for inspection. Full replay requires the original project environment, authorized source videos, frozen encoders, earlier benchmark files and feature caches. Per-clip prediction arrays and fitted model checkpoints remain in the project workspace. [Reproduction notes](research/results/submission_reproducibility.md).
''')
    for p in sorted(set(files)):
        if p.exists():f.write(p,p.relative_to(root.parent))
with zipfile.ZipFile(R/'speech_study.zip') as f:
    assert f.testzip() is None
    print(len(f.namelist()),'artifacts packaged')
