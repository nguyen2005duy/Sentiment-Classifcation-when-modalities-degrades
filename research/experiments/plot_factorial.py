"""Class-specific recall changes in the paired experiment."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
df=pd.read_csv(root/'results/factorial_metrics.csv')
df=df[df.model.isin(['TMC','Softmax','EF-TMC'])]
fig,axes=plt.subplots(1,2,figsize=(10,5.3))
cells=['V','A','T','VA','VT','AT','VAT']
for ax,(ds,sub) in zip(axes,df.groupby('dataset')):
    z=sub.groupby('condition')[['neg_recall','pos_recall','uar']].mean()
    diff=(z.loc[cells]-z.loc['C'])*100
    ax.imshow(diff,cmap='RdBu',vmin=-15,vmax=15,aspect='auto')
    for i,row in enumerate(diff.values):
        for j,v in enumerate(row):
            ax.text(j,i,f'{v:+.2f}',ha='center',va='center',color='white' if abs(v)>8 else '#14252e')
    ax.set_xticks(range(3),['Negative recall','Positive recall','UAR'])
    ax.set_yticks(range(7),cells)
    ax.tick_params(length=0)
    ax.set_title(ds,weight='bold')
    ax.spines[:].set_visible(False)
fig.suptitle('How each input change affects sentiment recognition',fontsize=16,weight='bold',y=.97)
fig.text(.5,.877,'Percentage points versus clean inputs, averaged over three models and three seeds',ha='center')
fig.text(.5,.064,'V = surgical overlay     A = low-pass audio     T = Whisper transcript from filtered speech',ha='center')
fig.text(.5,.021,'Red indicates a decrease in recall. UAR averages the two class recalls.',ha='center',fontsize=9)
fig.subplots_adjust(left=.075,right=.98,bottom=.18,top=.77,wspace=.21)
fig.savefig(root/'figures/factorial.png',dpi=140)
