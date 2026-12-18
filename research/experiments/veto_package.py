from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parents[2]
e=root/'research/experiments';r=root/'research/results'
files=[e/'redecode_run.sh',e/'repair_analysis.py',root/'research/findings/veto.md']
for stem in ['veto','sibling']:
    for ext in ['.py','.sh','.md']:files.extend(e.glob(stem+'*'+ext))
    for ext in ['.csv','.npz']:files.extend(r.glob(stem+'*'+ext))
out=Path('/mnt/data/transcript_veto.zip')
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED) as z:
    records=[]
    for f in sorted(files):
        key=str(f.relative_to(root));z.write(f,key)
        records.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+key)
    z.writestr('SHA256SUMS','\n'.join(records)+'\n')
with zipfile.ZipFile(out) as z:
    assert z.testzip() is None
    for row in z.read('SHA256SUMS').decode().splitlines():
        digest,key=row.split('  ',1)
        assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(len(z.namelist()),out.stat().st_size)
