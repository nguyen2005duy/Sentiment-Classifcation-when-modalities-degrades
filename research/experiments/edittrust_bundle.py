from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parents[2]
e=root/'research/experiments';r=root/'research/results'
files=[root/'research/findings/edittrust.md']
for name in ['quota.py','veto_analysis.py','repair_analysis.py','redecode_run.sh']:files.append(e/name)
for prefix in ['editqueue','edittrust','sharedterm']:
    for ext in ['.md','.py']:files.extend(e.glob(prefix+'_*'+ext))
    for ext in ['.csv','.npz']:files.extend(r.glob(prefix+'_*'+ext))
for name in ['beam','holdout','sibling','severity','lock','alignment_mosi']:files.append(r/f'veto_{name}.npz')
out=Path('/mnt/data/sentiment_edits.zip')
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
