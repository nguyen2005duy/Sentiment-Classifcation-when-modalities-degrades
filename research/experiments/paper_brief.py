"""Render the exploratory findings and per-corpus estimates as a seven-page brief."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import textwrap,pandas as pd
root=Path(__file__).resolve().parents[1]
R=root/'results'
ink='#102c43';blue='#126379';body='#263f50';line='#c7d7da'
def page(n,title,subtitle):
    f=plt.figure(figsize=(8.27,11.69),facecolor='white')
    def say(x,y,t,size=10,bold=False,col=body,**kw):
        f.text(x,y,t,fontsize=size,color=col,weight='bold' if bold else 'normal',va='top',**kw)
    say(.075,.952,'MULTIMODAL SENTIMENT    /    EXPERIMENTAL BRIEF',9,True,blue)
    say(.075,.911,title,20,True,ink)
    say(.075,.867,subtitle,10.2,False,blue)
    say(.075,.047,'EXPLORATORY RESULTS     •     MOSEI TRAINING ONLY     •     SIX SEEDS',8,True,blue)
    say(.895,.047,f'{n} / 7',8,True,blue)
    return f,say
def para(y,t):say(.075,y,textwrap.fill(t,width=93),10,linespacing=1.48)
def table(y,xs,labels,rows):
    for i,r in enumerate([labels]+rows):
        for x,t in zip(xs,r):say(x,y-.031*i,t,9.1,i==0,blue if i==0 else ink)
        f.add_artist(plt.Line2D([.075,.92],[y-.021-.031*i]*2,color=line,lw=.65))
def figure(name,y,h):
    ax=f.add_axes([.06,y,.88,h])
    ax.imshow(plt.imread(root/'figures'/name));ax.axis('off')
with PdfPages(R/'speech_noise_brief.pdf') as pdf:
    f,say=page(1,'Where speech noise hurts sentiment','A controlled comparison of the audio encoder and the transcript path')
    para(.817,'Changing the speech reaching Whisper hurt balanced recall more than changing the speech reaching HuBERT. This pattern held across all six training seeds on each corpus. The MOSEI interval still includes zero.')
    figure('three_corpora.png',.515,.245)
    say(.075,.487,'Extra UAR loss from the transcript path',13,True,ink)
    table(.447,[.075,.295,.409,.545,.782],['Corpus','Clips','Sources','UAR points [95%]','Below 10 s'],[
        ['CMU-MOSEI','128','109','+3.47 [−1.09, 8.08]','+4.36'],
        ['MELD','128','96','+9.29 [3.17, 15.25]','+8.74'],
        ['CMU-MOSI','656','31','+6.08 [3.94, 8.34]','+5.85']])
    para(.311,'Each clip kept its synthetic surgical mask. White noise at 5 dB reached one speech path at a time. The contrast subtracts acoustic loss from transcript loss. Intervals resample whole videos or dialogues and training seeds, keeping both architectures fixed. The final column excludes clips at the ten-second speech cap.')
    say(.075,.206,'Why the class breakdown matters',13,True,ink)
    para(.168,'On MELD the additional loss was 18.85 points for negative recall and −0.27 for positive recall. On MOSI the corresponding values were 9.72 and 2.44. These differences motivate checking both classes whenever a method looks more robust.')
    pdf.savefig(f);plt.close(f)
    f,say=page(2,'Which changes helped the model?','Paired training remains the reference for the next comparison.')
    say(.075,.814,'Paired baseline under shared noise and visual occlusion',12,True,ink)
    table(.772,[.075,.295,.441,.621,.786],['Corpus','UAR','Macro-F1','Acc-2','ECE'],[
          ['CMU-MOSEI','79.64','79.21','82.42','6.55'],['MELD','60.46','60.22','63.02','16.94'],['CMU-MOSI','76.14','76.19','76.84','8.00']])
    para(.637,'All figures are percentages. Lower expected calibration error (ECE) is better. The same noisy waveform reached both encoders. MOSEI and MELD used two draws per clip. MOSI used one. Models trained on 6,478 MOSEI examples with frozen feature extractors.')
    figure('channel_transfer.png',.315,.252)
    para(.296,'The archive comparison above combines a surgical mask with filtered audio and its transcript. The visual filter reduced clean MELD recall by 1.04 points. Under joint white noise, audio filtering raised UAR by 0.37 to 0.59 points across corpora, with all three intervals crossing zero. It improved negative recall while reducing positive recall.')
    say(.075,.177,'Evidence limits',12,True,ink)
    para(.14,'The corpora have been inspected before. Intervals are unadjusted for multiple comparisons. Results cover one recognizer and synthetic noise. A new method needs a stronger advantage over the simpler controls on fresh evaluation data.')
    pdf.savefig(f);plt.close(f)
    f,say=page(3,'A repeatable shift in acoustic features','White noise versus simulated competing speech at the same 5 dB signal-to-noise ratio')
    para(.816,'With video and transcript fixed, changing the noise type increased positive predictions in both true classes. A single direction estimated on 256 training clips captured much of this shift. The test uses 128 paired clips per corpus.')
    figure('drift.png',.491,.26)
    say(.075,.473,'Removing the direction during training',13,True,ink)
    table(.433,[.075,.286,.498,.726],['Corpus','Original drift','Retrained drift','Joint UAR Δ'],[
          ['CMU-MOSEI','+5.29','+0.75','−0.37'],['MELD','+7.60','+3.33','−0.18'],['CMU-MOSI','+4.54','+0.11','−0.23']])
    para(.303,'Drift measures the percentage-point change in positive decisions with equal weight for each class. The frozen-model diagnostic swaps one acoustic component between paired recordings. The retrained model needs only the observed input.')
    say(.075,.204,'What the evidence supports',13,True,ink)
    para(.167,'The correction reduced individual probability changes under direct acoustic noise. When the same noise also reached the recognizer, average UAR fell slightly in all three corpora. The strongest contribution is the controlled diagnosis of prediction instability. A robust accuracy gain remains unproven.')
    pdf.savefig(f);plt.close(f)
    f,say=page(4,'Does the stability result replicate?','586 other foreground sources and a separate pool of background recordings')
    para(.815,'The correction reduced sentiment switches on other test videos and dialogues at 5 dB. Each source supplied one utterance. The same reference or Whisper transcript was held fixed while the background changed. Earlier project work used the same corpora.')
    table(.711,[.075,.356,.535,.739],['Source and text','Switch Δ','Mean UAR Δ','Both correct Δ'],[
          ['MOSEI reference','−1.94','−0.23','+0.74'],['MOSEI Whisper','−2.31','+0.18','+1.33'],
          ['MELD reference','−2.51','+0.18','+1.44'],['MELD Whisper','−2.70','+0.72','+2.06']])
    para(.546,'Both correct is class-balanced recall requiring both answers to be correct. Its change equals the change in mean UAR minus half the change in switching. All four mean UAR intervals include zero. Neither this test nor the severity test changes the transcript along with the acoustic signal.')
    figure('severity.png',.222,.223)
    para(.19,'The earlier 384-clip sample also showed smaller probability shifts at 0, 5 and 10 dB. The correction beat simple input halving on switches. Muting audio or averaging predictions with and without audio remained competitive, limiting a claim of methodological superiority.')
    pdf.savefig(f);plt.close(f)
    f,say=page(5,'When one waveform changes two inputs','586 sources   /   5 dB white noise and competing speech   /   fixed surgical mask')
    para(.814,'Crossing the two audio inputs with the two Whisper transcripts lets us vary one path at a time. We average each change in positive probability over the other input before squaring. The transcript path accounts for the larger change on both corpora.')
    table(.711,[.075,.27,.579,.75],['Corpus','Squared change ratio [95%]','Audio before','Audio after'],[
          ['MOSEI','6.43 [4.34, 9.42]','95.61','30.65'],['MELD','5.19 [3.04, 8.75]','118.96','53.43']])
    para(.603,'The ratio divides transcript sensitivity by audio sensitivity under paired training. Audio values are mean squared percentage points before and after the acoustic correction. Transcript sensitivity changed little. The ratio measures sensitivity, not error counts.')
    say(.075,.49,'Joint UAR change from paired training',13,True,ink)
    rows=[]
    for name,study,key in [('Acoustic correction','joint_speech','contrast'),('Matched changes','paired_probe','shared'),('Inward changes','orient_probe','inward'),('Single white draw','paired_probe','single'),('Gaussian control','paired_probe','isotropic')]:
        df=pd.read_csv(R/f'{study}_effects.csv')
        v=df[(df.method==key)&(df.metric=='joint')&(df.control=='base')].sort_values('dataset')
        assert len(v)==2
        rows.append([name]+[f'{r.delta:+.2f} [{r.low:+.2f}, {r.high:+.2f}]' for r in v.itertuples()])
    table(.447,[.075,.368,.659],['Intervention','MOSEI [95%]','MELD [95%]'],rows)
    para(.243,'We trained 120 models using transcript perturbations derived from 256 training clips or Gaussian noise. Matching changes across backgrounds and orienting them toward ambiguous sentiment gave no reliable gain. All intervals resample seeds and sources.')
    para(.135,'Keep paired training as the baseline. On 656 MOSI clips, the single white draw changed joint UAR by −0.01 points [−0.58, +0.64]. All three corpora were previously examined.')
    pdf.savefig(f);plt.close(f)
    f,say=page(6,'Can two transcripts improve one decision?','A 320 ms shift inside the recognition window leaves the entire speech signal intact')
    para(.815,'We replaced 320 ms of trailing silence with leading silence. Both transcripts came from the same waveform. Averaging their embeddings before multimodal fusion gave the largest initial gain. We then repeated the baseline with matched decoder settings.')
    say(.075,.702,'Joint UAR change with two embeddings',13,True,ink)
    rows=[]
    for ds,study in [('CMU-MOSEI','alignment'),('MELD','alignment'),('CMU-MOSI','alignment_mosi')]:
        frame=pd.read_csv(R/f'{study}_effects.csv')
        if study=='alignment_mosi':frame=frame[frame.excluded==-1]
        else:frame=frame[frame.dataset==ds]
        def contrast(c,m='joint'):
            sub=frame[(frame.method=='blend')&(frame.control==c)&(frame.metric==m)]
            assert len(sub)==1
            return sub.iloc[0]
        q=contrast('matched')
        rows.append([ds,f'{q.delta:+.2f} [{q.low:+.2f}, {q.high:+.2f}]',f"{contrast('mean').delta:+.2f}",f"{contrast('matched','original').delta:+.2f}"])
    table(.655,[.075,.267,.551,.756],['Corpus','vs one [95%]','vs score avg.','Original Δ'],rows)
    para(.515,'Original measures change with unperturbed speech and masked video. MOSEI and MELD average white noise and competing speech. MOSI uses white noise alone and decodes both versions together. Intervals resample sources and seeds, conditional on cached transcripts.')
    say(.075,.396,'What the repeat checks showed',13,True,ink)
    para(.353,'All 192 same-batch duplicates produced identical strings. Only 69 shifted copies matched exactly. Separate decoder runs also differed on identical recordings. Averaging two unshifted embeddings improved UAR by 0.09 points on MOSEI and 0.27 on MELD.')
    para(.232,'On MOSEI and MELD, the embedding average beat one unshifted transcript in all six seeds after averaging architectures. Its advantage over averaging final scores remains uncertain. The method adds a second decode and text encoding. The same corpora informed development.')
    say(.075,.112,'The original audio and video tie-breaker failed against simple score averaging.',9.3,True,blue)
    pdf.savefig(f);plt.close(f)
    f,say=page(7,'The accuracy gain did not replicate reliably','Paired differences for the two-alignment embedding average under joint noise')
    para(.814,'Against greedy decoding, validation UAR changed by +0.91 points on 241 MOSEI videos and −0.21 on 101 MELD dialogues. Both 95% intervals include zero. The same clips showed 4.91× and 5.82× greater mean squared sensitivity through transcripts than direct audio.')
    figure('beam_validation.png',.448,.268)
    say(.075,.423,'What the second transcription costs',13,True,ink)
    para(.383,'Conventional beam search returned two hypotheses at once. The two greedy passes consumed 1.77 times as much decoder CPU time on 192 waveforms. This measurement excludes text encoding, classification and file access. It compares throughput on a shared CPU.')
    say(.075,.266,'Request a second transcript only at low confidence',12,True,ink)
    table(.221,[.075,.266,.495,.723],['Validation','Request rate','Selective UAR','Always UAR'],[
        [ds,f"{row.noisy:.1f}%",f"{m.loc[ds,'confidence']:.2f}",f"{m.loc[ds,'blend']:.2f}"]
        for m in [pd.read_csv(R/'holdout_metrics.csv').query("condition!='original'").groupby(['dataset','method']).uar.mean()]
        for ds,row in pd.read_csv(R/'holdout_requests.csv').query("method=='confidence'").set_index('dataset').iterrows()])
    para(.111,'Thresholds target 25% on training calibration examples. The request rates above are simulated. Actual latency depends on batching and input length.')
    pdf.savefig(f);plt.close(f)
