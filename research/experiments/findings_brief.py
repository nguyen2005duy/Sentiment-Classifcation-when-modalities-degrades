from pathlib import Path
import fitz
import pandas as pd
import numpy as np
root=Path(__file__).resolve().parents[1]
read=lambda s:pd.read_csv(root/'results'/f'{s}.csv')
eff=read('severity_paths_effects').query("decoder=='greedy'").set_index(['dataset','contrast'])
cross=read('crossed_effects').query("view=='mask' and method=='matched' and metric=='difference'").set_index(['dataset','split'])
cnt=read('crossed_patterns').groupby(['split','dataset','view','method','arch','seed']).difference.mean()
assert len(cnt)==720 and (cnt>0).sum()==718 and (cross.family_low>0).all()
first=read('severity_decode_summary').query("split=='sibling' and method=='first'").set_index(['dataset','condition'])
doc=fitz.open()
ink='142D41';blue='315D80';muted='4C6275';sea='007569';rust='B44729';rule='CDDAD9';pale='E8F5F1'
color=lambda c:tuple(x/255 for x in bytes.fromhex(c))
fonts={name:fitz.Font(fontfile='/usr/share/fonts/truetype/noto/Noto'+style+'.ttf') for name,style in [('Reg','Sans-Regular'),('Bld','Sans-Bold'),('Ser','Serif-Bold')]}
def text(x,y,s,size=11,font='Reg',c=ink,right=False):
    w=fonts[font].text_length(s,fontsize=size)
    if right:x-=w
    assert x>=28 and x+w<583,(s,x+w)
    page.insert_text((x,y),s,fontsize=size,fontname=font,color=color(c))
def rect(x,y,w,h,c):
    page.draw_rect((x,y,x+w,y+h),fill=color(c),color=None)
def line(y):rect(40,y,532,.75,rule)
def para(y,s,size=11,width=529,x=40,leading=16):
    row=''
    for w in s.split():
        if fonts['Reg'].text_length(row+' '+w,fontsize=size)>width:
            text(x,y,row,size);y+=leading;row=''
        row=(row+' '+w).strip()
    text(x,y,row,size)
    return y
def start(i,label):
    global page
    page=doc.new_page(width=612,height=792)
    for k,f in fonts.items():page.insert_font(fontname=k,fontbuffer=f.buffer)
    rect(40,29,19,5,sea)
    text(68,35,'MULTIMODAL SENTIMENT    /    RESEARCH FINDINGS',9,'Bld',sea)
    text(572,35,label,9,'Bld',muted,True)
    line(750);text(40,769,'Binary sentiment    /    CMU-MOSEI and MELD',9,'Reg',muted)
    text(572,769,f'{i}   /   2',9,'Bld',sea,True)
def heading(y,s):text(40,y,s,15,'Bld')
data=[('CMU-MOSEI','MOSEI'),('MELD','MELD')]
start(1,'01    /    NOISE SEVERITY')
text(40,82,'How speech interference changes',24,'Ser')
text(40,112,'sentiment decisions',24,'Ser')
assert para(143,'Louder competing speech changed more predictions through the transcript than through the direct audio features on both datasets. On MOSEI, the transcript also accounted for most of the loss in class recall. On MELD, many changes fixed earlier mistakes.',11.5,leading=17)<205
heading(226,'When a prediction changes, does it get better or worse?')
text(40,248,'Class-balanced share of decisions that changed as the signal-to-noise ratio fell from 10 to 0 dB.',10,'Reg',muted)
for x,c,s in [(40,rust,'Correct to wrong'),(187,sea,'Wrong to correct')]:
    rect(x,266,9,9,c);text(x+15,274,s,10,'Bld',c)
text(483,274,'Switched',9,'Bld',muted,True);text(572,274,'UAR loss',9,'Bld',muted,True)
for i,(ds,name) in enumerate(data):
    val=lambda k:eff.loc[(ds,k),'delta']
    y=302+82*i
    for j,(prefix,word) in enumerate([('text','Transcript'),('audio','Direct audio')]):
        h=val(prefix+'_harm');b=val(prefix+'_benefit');s=val(prefix+'_switch');l=val(prefix+'_loss')
        np.testing.assert_allclose([h+b,h-b],[s,l])
        a=y+j*30
        if not j:text(40,a+4,name,10,'Bld')
        text(97,a+4,word,10)
        rect(169,a-7,h*7.65,14,rust);rect(169+h*7.65,a-7,b*7.65,14,sea)
        text(483,a+4,f'{s:.2f}%',10,'Bld',ink,True)
        text(572,a+4,f'{l:.2f} pts',10,'Bld',ink,True)
    np.testing.assert_allclose(val('total'),first.loc[(ds,'10'),'uar']-first.loc[(ds,'0'),'uar'])
    line(y+53)
text(40,456,'UAR is the mean recall of the two sentiment classes. Loss equals harm minus fixes.',9.5,'Reg',muted)
rect(40,473,532,99,pale)
text(54,496,'Why MELD had more reversals but a smaller net loss',12,'Bld',sea)
assert para(517,'Changing the transcript cost 18.53 points on MELD and recovered 13.63, leaving a 4.90-point loss. On MOSEI it cost 20.21 points and recovered only 7.47. That left a 12.74-point loss out of 13.42 points lost overall.',10.5,498,54,15)<565
heading(602,'How certain is the difference?')
assert para(625,'Subtracting the direct audio loss from the transcript loss gives 12.06 points on MOSEI [6.77, 17.08] and 5.13 on MELD [-2.11, 12.44]. The 97.5% paired interval for MELD includes zero. The data cannot establish which input caused the larger loss there.',10.7)<680
line(680)
assert para(699,'We paired 409 MOSEI clips and 196 MELD clips across noise levels. For each clip we crossed both transcripts with both sets of audio features, keeping the mask and speakers fixed. We averaged each input’s effect across both settings of the other input. Intervals use 12,000 paired source and seed resamples.',9.3,leading=13)<743
start(2,'02    /    ROBUSTNESS')
text(40,81,'Does the pattern hold across noise types?',21,'Ser')
assert para(110,'At a fixed 5 dB signal-to-noise ratio, we replaced white noise with competing speech. Across both datasets and splits, changing the transcript alone reversed more decisions than changing the direct audio features alone.',11)<159
heading(186,'Additional switches through the transcript')
text(40,206,'Difference in class-balanced switch rates, percentage points with 98.75% paired intervals.',10,'Reg',muted)
for x in range(0,26,5):
    rect(183+x*10,225,.65,119,rule)
    text(188+x*10,358,str(x),8.5,'Reg',muted,True)
for i,(ds,name) in enumerate(data):
    for j,split in enumerate(['beam','holdout']):
        y=240+(2*i+j)*30
        r=cross.loc[ds,split]
        text(40,y+3,name+[' test',' validation'][j],10,'Bld')
        rect(183+r.family_low*10,y-1,(r.family_high-r.family_low)*10,2,sea)
        page.draw_circle((183+r.score*10,y),4,color=color(sea),fill=color(sea))
        text(572,y+3,f'{r.score:.2f}  [{r.family_low:.2f}, {r.family_high:.2f}]',10,'Bld',ink,True)
assert para(386,'The same direction held in 718 of 720 comparisons across video settings, transcript methods, models and seeds. Many comparisons reuse clips, so this measures consistency within the study.',10.5,leading=15)<427
heading(452,'Can a second transcript fix the error?')
assert para(474,'We requested a second decode for the least confident quarter of clips in the 605-clip study. The control averages the two transcript embeddings after shifting the start of one recording by 320 ms of silence.',10.5,leading=15)<514
rect(40,520,532,24,ink)
for x,s in [(49,'5 dB competing speech  /  UAR (%)'),(462,'MOSEI'),(562,'MELD')]:text(x,536,s,9.5,'Bld','FFFFFF',x>100)
tbl=read('severity_decode_summary').query("split=='sibling' and condition=='5'").set_index(['dataset','method'])
for j,(key,name) in enumerate([('first','First transcript alone'),('mid','Shifted transcript average'),('beam','Beam search on the same requests')]):
    y=561+j*23;text(49,y,name,10)
    for x,ds in [(462,'CMU-MOSEI'),(562,'MELD')]:text(x,y,f"{tbl.loc[(ds,key),'uar']:.2f}",10,'Bld',ink,True)
    line(y+7)
assert para(635,'Averaging helped on MOSEI and hurt on MELD. Beam search reversed that ordering. No alternative reliably beat averaging on both datasets. The next test should ask which reversals will fix an error.',10.6,leading=15)<680
line(688)
assert para(706,'Scope • TMC and Softmax, six paired seeds, simulated interference and a fixed visual mask. The study reused foreground sources and explored multiple methods. Equal request counts can have different compute costs. The recognizer-confidence pilot has training results only.',9.3,leading=13)<744
doc.subset_fonts()
doc.save(root/'findings/sentiment_summary.pdf',garbage=4,deflate=True)
