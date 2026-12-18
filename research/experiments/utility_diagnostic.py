"""Exploratory discrimination of switches, opportunities, and conditional wins."""
from repair_analysis import np,pd,R,sources
from utility_analysis import scores
from sklearn.metrics import roc_auc_score
def run():
    rows=[]
    for src in sources:
        for ds,y,g,p,mix,S,beam in scores(src):
            base=(p>.5)==y
            post=(mix[:,:,None]>.5)==y
            flip=base!=post
            fix=flip&~base
            harm=flip&base
            for name,rank in S.items():
                if name=='random':continue
                for ix in np.ndindex(p.shape[:-1]):
                    i,j,o,h=ix
                    target=fix[ix];f=flip[ix]
                    def auc(y,s):return roc_auc_score(y,s) if y.any() and (~y).any() else np.nan
                    rows.append(dict(split=src,dataset=ds,method=name,arch=['TMC','Softmax'][i],seed=j+42,order=o,condition=['original','white','speech'][h],
                        switch=auc(f,rank[ix]),opportunity=auc(target,rank[ix]),harm=auc(harm[ix],rank[ix]),
                        useful_given_switch=auc(target[f],rank[ix][f]),changes=f.sum(),fixes=target.sum()))
    df=pd.DataFrame(rows)
    df.to_csv(R/'utility_discrimination.csv',index=False)
    noisy=df[df.condition!='original']
    print(noisy.groupby(['split','dataset','method'])[['switch','opportunity','harm','useful_given_switch']].mean().round(3).to_string())
if __name__=='__main__':run()
