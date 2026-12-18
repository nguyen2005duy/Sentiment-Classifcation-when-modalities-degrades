from pathlib import Path
import numpy as np,hashlib,zipfile,io
root=Path(__file__).resolve().parents[2]
e=root/'research/experiments';r=root/'research/results'
files=[e/'redecode_run.sh',e/'repair_analysis.py',e/'coupling_shift_analysis.py',root/'research/findings/protect.md',r/'coupling_utility.npz']
for stem in ['protect','agree','lock']:
    for ext in ['.py','.sh','.md']:files.extend(e.glob(stem+'*'+ext))
    for ext in ['.csv','.npz']:files.extend(r.glob(stem+'*'+ext))
for src in ['beam','holdout','alignment_mosi']:
    files.extend([r/f'coupling_{src}.npz',r/f'coupling_shift_{src}.npz'])
out=Path('/mnt/data/clean_speech_transfer.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    rows=[]
    for f in sorted(files):
        key=str(f.relative_to(root));z.write(f,key)
        rows.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+key)
    z.writestr('SHA256SUMS','\n'.join(rows)+'\n')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for row in z.read('SHA256SUMS').decode().splitlines():
        digest,key=row.split('  ',1)
        assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(len(z.namelist()),out.stat().st_size)
