from severity_data import *
import pandas as pd
rows=[]
for start in range(0,len(sids),4):
    raw=[json.loads((folder/f'decode_{start:04}.json').read_text()) for folder in [original.dest,dest]]
    for j,(old,new) in enumerate(zip(*raw,strict=True)):
        i=start+j
        assert old['sid']==new['sid']==sids[i] and old['donors']==new['donors']
        reference=normalize_text(man[sids[i]]['transcript'])
        for cond,row,h in [('original',old,0),('10',new,1),('5',old,1),('0',new,0)]:
            a,b1,c,d=map(normalize_text,row['text'][4*h:4*h+4])
            rows.append(dict(id=sids[i],dataset=datasets[i],condition=cond,words=len(reference),greedy=Levenshtein.distance(reference,a),shift=Levenshtein.distance(reference,b1),top=Levenshtein.distance(reference,c),runner=Levenshtein.distance(reference,d),align_change=int(a!=b1),beam_change=int(c!=d),align_distance=Levenshtein.distance(a,b1),beam_distance=Levenshtein.distance(c,d)))
assert len(rows)==4*len(sids)
pd.DataFrame(rows).to_csv(R/'severity_word_counts.csv',index=False)
