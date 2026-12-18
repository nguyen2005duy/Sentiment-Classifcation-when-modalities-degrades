"""Generate two final high-impact 'paper touch' figures (300 DPI):
  - fig0_architecture.png      : Clean end-to-end system diagram of Coupled Physical-Mask
                                 Pipeline + Visible Upper-Face Micro-Expressions + EF-TMC.
  - fig5_qualitative_cases.png : Real held-out test clips showing Clean / S1 Surgical / S3 N95 /
                                 Visible Upper-Face Crop + Provider Transcript vs. Real Whisper
                                 Muffled ASR (demonstrating real visual + ASR degradation).
"""
import csv
import os
import sys

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
ROOT = os.path.join(PROJ, 'unified_multimodal_emotion_v2')
EXP = os.path.join(PROJ, 'experiments')
FIG_DIR = os.path.join(PROJ, 'research/figures')
CROP_CACHE = os.path.join(EXP, 'cache_sent_face_crops')
sys.path.insert(0, EXP)

from extract_micro_fer_gpu import _render_mask_on_crop

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'figure.dpi': 300,
})


def make_fig0_architecture():
    fig, ax = plt.subplots(figsize=(13.2, 5.2))
    ax.set_xlim(0, 13.2)
    ax.set_ylim(0, 5.2)
    ax.axis('off')

    def box(x, y, w, h, text, fc='#F4F6F9', ec='#37474F', lw=1.4, fs=8.8, bold=False, tc='#1A202C'):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle='round,pad=0.08,rounding_size=0.12',
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
                fontsize=fs, fontweight='bold' if bold else 'normal', color=tc)

    def arrow(x1, y1, x2, y2, col='#455A64', lw=1.4):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=col, lw=lw, shrinkA=2, shrinkB=2))

    # Title banner
    ax.text(6.6, 4.95, 'Proposed Framework: Visible Upper-Face Micro-Expressions + Class-Balanced Evidential Fusion (EF-TMC)',
            ha='center', va='center', fontsize=11.5, fontweight='bold', color='#1A202C')

    # Column 1: Coupled Physical-Mask Inputs
    ax.text(1.35, 4.48, '1. Coupled Physical-Mask Inputs', ha='center', fontsize=9.2, fontweight='bold', color='#2C5282')
    box(0.2, 3.35, 2.3, 0.85, 'Spoken Text\nClean OR Real Whisper ASR\n(31% / 47% WER)', fc='#EBF8FF', ec='#2B6CB0')
    box(0.2, 2.25, 2.3, 0.85, 'Speech Audio\nClean OR 3.2 kHz Muffled\n(+ 5 dB Noise)', fc='#FFF5F5', ec='#C53030')
    box(0.2, 1.15, 2.3, 0.85, 'Masked Full Face\nLandmark-Aligned S1 / S3 /\nDark Cloth (12 frames)', fc='#F0FFF4', ec='#2F855A')
    box(0.2, 0.15, 2.3, 0.78, 'Visible Upper Face\nTop-54% Eyes/Brows +\n4-ROI Optical Flow', fc='#E6FFFA', ec='#2C7A7B', bold=True)

    # Column 2: Frozen / Train-Only Scaled Encoders
    ax.text(4.35, 4.48, '2. Multimodal Encoders', ha='center', fontsize=9.2, fontweight='bold', color='#2C5282')
    box(3.1, 3.40, 2.5, 0.75, 'RoBERTa-Large + Twitter\n+ MiniLM  (PCA 256-d)', fc='#EBF8FF', ec='#2B6CB0')
    box(3.1, 2.30, 2.5, 0.75, 'HuBERT-Large-ER\n+ wav2vec2  (PCA 192-d)', fc='#FFF5F5', ec='#C53030')
    box(3.1, 1.20, 2.5, 0.75, 'FER-ViT (12 frames)\nMean + Logit Stats (128-d)', fc='#F0FFF4', ec='#2F855A')
    box(3.1, 0.15, 2.5, 0.78, 'Upper-Face Micro-Expr.\nFER-ViT Velocity/Peak (128-d)\n+ 4-ROI Motion (48-d)', fc='#E6FFFA', ec='#2C7A7B')

    for y in (3.77, 2.67, 1.57, 0.54):
        arrow(2.55, y, 3.05, y)

    # Column 3: Per-Modality Dirichlet Evidential Opinions
    ax.text(7.35, 4.48, '3. Evidential Uncertainty', ha='center', fontsize=9.2, fontweight='bold', color='#975A16')
    box(6.2, 3.30, 2.3, 0.85, 'Text Dirichlet Opinion\n(b_T, u_T) + OOD Decay', fc='#FEFCBF', ec='#B7791F')
    box(6.2, 2.15, 2.3, 0.85, 'Audio Dirichlet Opinion\n(b_A, u_A) + OOD Decay', fc='#FEFCBF', ec='#B7791F')
    box(6.2, 0.65, 2.3, 1.10, 'Visual + Upper-Micro\nDirichlet Opinion\n(b_V, u_V) + OOD Decay', fc='#FEFCBF', ec='#B7791F')

    arrow(5.65, 3.77, 6.15, 3.72)
    arrow(5.65, 2.67, 6.15, 2.57)
    arrow(5.65, 1.57, 6.15, 1.35)
    arrow(5.65, 0.54, 6.15, 1.00)

    # Column 4: Uncertainty-Modulated Cross-Modal Attention + DS Fusion
    ax.text(10.85, 4.48, '4. Calibrated Fusion & Output', ha='center', fontsize=9.2, fontweight='bold', color='#553C9A')
    box(9.1, 2.45, 3.7, 1.65,
        'Uncertainty-Modulated\nCross-Modal Transformer (EF-TMC)\n• Scale tokens by (1 - u_m)\n• Suppress noisy channels pre-attn\n• Modality Dropout + Consistency',
        fc='#FAF5FF', ec='#6B46C1', lw=1.6, bold=False)
    box(9.1, 1.05, 3.7, 1.05,
        'Dempster-Shafer Combination\nFuse Cross-Modal + Unimodal Opinions\nClass-Balanced Evidential Loss (EDL)',
        fc='#FFF5F7', ec='#B83280', lw=1.6, bold=True)
    box(9.1, 0.15, 3.7, 0.65,
        'Output: Sentiment (Acc-2 / UAR)\n+ Calibrated Confidence (ECE 0.019) + (u_T, u_A, u_V)',
        fc='#EDF2F7', ec='#2D3748', lw=1.5, bold=True, fs=8.3)

    arrow(8.55, 3.72, 9.05, 3.45)
    arrow(8.55, 2.57, 9.05, 3.10)
    arrow(8.55, 1.25, 9.05, 2.75)
    # Direct unimodal DS consensus skip path
    arrow(8.55, 1.20, 9.05, 1.55, col='#B83280', lw=1.3)
    arrow(10.95, 2.40, 10.95, 2.15, col='#6B46C1', lw=1.5)
    arrow(10.95, 1.00, 10.95, 0.85, col='#2D3748', lw=1.5)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'fig0_architecture.png')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


def make_fig5_qualitative():
    asr = np.load(os.path.join(EXP, 'features_whisper_masked_asr_test.npz'), allow_pickle=True)
    man = {r['sample_id']: r for r in csv.DictReader(
        open(os.path.join(ROOT, 'metadata/near_frontal/master_manifest.csv'), encoding='utf-8'))}
    rob = np.load(os.path.join(EXP, 'features_roberta_sent.npz'), allow_pickle=True)
    sent_map = {s: int(y) for s, y in zip(rob['sample_id'], rob['sent_bin'])}

    # Pick 4 clean, diverse test examples (2 MOSEI + 2 MELD, 2 Pos + 2 Neg) where Whisper ASR has visible errors
    sids = list(asr['sample_id'])
    hyps = list(asr['hyps_muf'])
    chosen = []
    targets = [('CMU-MOSEI', 1), ('CMU-MOSEI', 0), ('MELD', 1), ('MELD', 0)]
    for ds_want, y_want in targets:
        best = None
        for sid, hyp in zip(sids, hyps):
            r = man.get(sid)
            if not r or r['source_dataset'] != ds_want or sent_map.get(sid) != y_want:
                continue
            ref = (r.get('transcript', '') or '').strip()
            hyp_s = str(hyp).strip()
            if 20 <= len(ref) <= 95 and len(hyp_s) >= 8 and ref.lower() != hyp_s.lower():
                p = os.path.join(CROP_CACHE, f'{sid}.npz')
                if os.path.exists(p):
                    best = (sid, ds_want, y_want, ref, hyp_s)
                    break
        if best:
            chosen.append(best)

    fig, axes = plt.subplots(len(chosen), 5, figsize=(13.0, 2.35 * len(chosen)),
                             gridspec_kw={'width_ratios': [1, 1, 1, 1, 2.15]})
    col_titles = ['Clean Face', 'S1 Surgical Mask', 'S3 N95 Mask', 'Visible Upper-Face\n(Micro-Expr. ROI)', 'Provider Transcript vs. Real Whisper Muffled ASR']
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=9.5, fontweight='bold', pad=8)

    for i, (sid, ds, yv, ref, hyp) in enumerate(chosen):
        z = np.load(os.path.join(CROP_CACHE, f'{sid}.npz'), allow_pickle=True)
        k = len(z['jpegs']) // 2
        bgr = cv2.imdecode(np.frombuffer(z['jpegs'][k], dtype=np.uint8), cv2.IMREAD_COLOR)
        lm = z['lms'][k]
        rng = np.random.RandomState(i + 42)

        im_clean = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im_s1 = cv2.cvtColor(_render_mask_on_crop(bgr, lm, 's1', rng), cv2.COLOR_BGR2RGB)
        im_s3 = cv2.cvtColor(_render_mask_on_crop(bgr, lm, 's3', rng), cv2.COLOR_BGR2RGB)
        im_up = cv2.cvtColor(cv2.resize(bgr[:122, :], (224, 224)), cv2.COLOR_BGR2RGB)

        for j, im in enumerate([im_clean, im_s1, im_s3, im_up]):
            axes[i, j].imshow(im)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
            for sp in axes[i, j].spines.values():
                sp.set_edgecolor('#CBD5E0'); sp.set_linewidth(0.8)

        lbl_str = 'POSITIVE' if yv == 1 else 'NEGATIVE'
        lbl_col = '#2F855A' if yv == 1 else '#C53030'
        ax_t = axes[i, 4]
        ax_t.axis('off')
        ref_short = (ref[:88] + '...') if len(ref) > 88 else ref
        hyp_short = (hyp[:88] + '...') if len(hyp) > 88 else hyp
        ax_t.text(0.02, 0.88, f'{ds}  |  Ground Truth: {lbl_str}', fontsize=9.2, fontweight='bold', color=lbl_col, va='top', transform=ax_t.transAxes)
        ax_t.text(0.02, 0.64, f'Oracle Text:\n"{ref_short}"', fontsize=8.3, color='#1A202C', va='top', wrap=True, transform=ax_t.transAxes)
        ax_t.text(0.02, 0.28, f'Whisper ASR (3.2 kHz Muffled):\n"{hyp_short}"', fontsize=8.3, color='#9B2C2C', va='top', wrap=True, transform=ax_t.transAxes)

    fig.tight_layout()
    out = os.path.join(FIG_DIR, 'fig5_qualitative_cases.png')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print('Saved:', out)


if __name__ == '__main__':
    make_fig0_architecture()
    make_fig5_qualitative()
