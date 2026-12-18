from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parents[2]
e=root/'research/experiments';r=root/'research/results'
files=[root/'research/findings/paired_severity.md',r/'selective_beam_boot.csv']
for stem in 'quota.py veto_analysis.py repair_analysis.py severity_decode_protocol.md severity_paths_protocol.md severity_replay.sh severity_bundle.py severity_words.py severity_wer.py severity_links.py severity_analysis.py severity_validate.py severity_paths.py severity_infer.py severity_data.py severity_project.py severity_cross.py severity_encode.py severity_audio.py severity_features.py severity_run.sh severity_ready.sh severity_finish.sh severity_cross_run.sh polarity_protocol.md polarity_analysis.py polarity_stability.py polarity_inputs.py polarity_transfer.sh'.split():
    files.append(e/stem)
for name in ['sibling','beam','holdout','lock','severity']:
    files.extend([r/f'{prefix}_{name}.npz' for prefix in ['veto','severity_score','polarity']])
files.extend([r/'severity_links.csv',r/'severity_word_counts.csv',r/'severity_wer.csv',r/'polarity_utility.npz',r/'polarity_stability.csv',r/'severity_cross.npz'])
for key in ['severity_prior','severity_decode','severity_paths','polarity_heads','polarity_snr']:
    for ext in (['boot','signals','metrics','summary'] if key in ['severity_prior','severity_decode'] else ['metrics','effects'] if key=='severity_paths' else ['boot','metrics']):
        files.append(r/f'{key}_{ext}.csv')
out=Path('/mnt/data/paired_severity.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    checks=[]
    for f in files:
        k=str(f.relative_to(root))
        z.write(f,k);checks.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+k)
    z.writestr('SHA256SUMS','\n'.join(checks)+'\n')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for row in z.read('SHA256SUMS').decode().splitlines():
        digest,key=row.split('  ',1)
        assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(len(z.namelist()),out.stat().st_size)
