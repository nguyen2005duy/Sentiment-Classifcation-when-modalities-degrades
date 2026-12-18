from pathlib import Path
import numpy as np,zipfile
root=Path(__file__).resolve().parents[1]
R=root/'results'
D=root/'paper/crossed'
out={}
for j,split in enumerate(['beam','holdout']):
    z=np.load(R/f'{split}.npz')
    codes=[]
    for arch in z['arch']:
        for s in z['seed']:
            with np.load(R/f'crossed_runs/{split}_{arch}_{s}.npz') as f:
                np.testing.assert_array_equal(f['ids'],z['ids'])
                codes.append(np.array([8,4,2,1])@f['p'][0,0,1:].argmax(-1))
    for h,ds in enumerate(['CMU-MOSEI','MELD']):
        sel=z['dataset']==ds
        assert len(set(z['source'][sel]))==sel.sum()
        k=2*j+h
        out[f'codes{k}']=np.asarray(codes,dtype=np.uint8).reshape(2,6,-1)[...,sel]
        out[f'label{k}']=z['label'][sel].astype(np.uint8)
np.savez_compressed(R/'primary_patterns.npz',**out)
with zipfile.ZipFile(R/'crossed_paper.zip','w',compression=zipfile.ZIP_DEFLATED) as f:
    for p in [*D.glob('*.bib'),D/'main.tex',D/'main.pdf',D/'switching.pdf',D/'README.md',R/'primary_patterns.npz',root/'experiments/crossed_public.py',root/'experiments/crossed_protocol.md',*R.glob('crossed*.csv')]:
        f.write(p,p.name)
with zipfile.ZipFile(R/'crossed_paper.zip') as f:assert f.testzip() is None
