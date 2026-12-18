from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
root=Path(__file__).resolve().parents[2]
r=root/'research';e=r/'experiments';out=Path('/mnt/data/transcript_utility.zip')
files=[r/'findings/transcript_utility.md',e/'repair_analysis.py',e/'redecode_run.sh']
for name in ['utility','stability']:
    files.extend(e.glob(name+'*.py'))
    files.extend(e.glob(name+'*.sh'))
    files.extend(e.glob(name+'*protocol.md'))
    files.extend((r/'results').glob(name+'*.csv'))
    files.extend((r/'results').glob(name+'*.npz'))
files.extend(r/'results'/k for k in ['beam.npz','holdout.npz','alignment_mosi.npz'])
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    hashes=[]
    for path in sorted(files):
        target=str(path.relative_to(root))
        z.write(path,target)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+target)
    z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with ZipFile(out) as z:
    assert z.testzip() is None
    for row in z.read('SHA256SUMS').decode().splitlines():
        digest,key=row.split('  ',1)
        assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(len(z.namelist()),out.stat().st_size)
