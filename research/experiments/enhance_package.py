from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib,io,numpy as np
root=Path(__file__).resolve().parents[2]
r=root/'research';e=r/'experiments';out=Path('/mnt/data/enhanced_second_decode.zip')
files=[r/'findings/enhance.md',e/'repair_analysis.py',e/'redecode_run.sh']
for pattern in ['enhance*.py','enhance*.sh','enhance_protocol.md']:files.extend(e.glob(pattern))
for pattern in ['enhance*.csv','enhance*.npz']:files.extend((r/'results').glob(pattern))
files.extend(r/'results'/k for k in ['beam.npz','holdout.npz','alignment_mosi.npz'])
with ZipFile(out,'w',ZIP_DEFLATED) as z:
    hashes=[]
    def add(key,data):
        z.writestr(key,data)
        hashes.append(hashlib.sha256(data).hexdigest()+'  '+key)
    for path in sorted(files):add(str(path.relative_to(root)),path.read_bytes())
    for src in ['beam','holdout','alignment_mosi']:
        f=r/'results'/f'utility_scores_{src}.npz'
        data=np.load(f)
        stream=io.BytesIO()
        np.savez_compressed(stream,**{k:data[k] for k in ['ids','utility','dataset']})
        add(str(f.relative_to(root)),stream.getvalue())
    z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with ZipFile(out) as z:
    assert z.testzip() is None
    for row in z.read('SHA256SUMS').decode().splitlines():
        digest,key=row.split('  ',1)
        assert hashlib.sha256(z.read(key)).hexdigest()==digest
    print(len(z.namelist()),out.stat().st_size)
