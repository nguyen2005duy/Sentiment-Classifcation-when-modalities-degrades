from pathlib import Path
import hashlib,zipfile
root=Path(__file__).resolve().parents[2]
e=root/'research/experiments';r=root/'research/results'
files=[e/x for x in ['redecode_run.sh','repair_analysis.py','veto_analysis.py','quota.py','quota_check.py','quota_protocol.md','bend_protocol.md','selective_beam.py','selective_beam_protocol.md','length_protocol.md','length_extract.py','length_check.py']]
files.extend([root/'research/findings/quota.md',r/'beam_cost.csv',r/'length_counts.npz'])
files.extend(r.glob('veto*.npz'))
for name in ['quota','selective_beam']:files.extend(r.glob(name+'*.csv'))
out=Path('/mnt/data/sentiment_decoding_controls.zip')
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
