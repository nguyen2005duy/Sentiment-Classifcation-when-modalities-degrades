"""Generate publication-quality figures (300 DPI PNG + PDF) for the Masked-Face
Multimodal Sentiment Research Paper under research/figures/.

Figures generated:
  1. fig1_masked_asr_comparison.png : 5-seed Acc-2 / UAR & ECE under Real Physical-Mask
     Conditions (Clean, S1, S3 N95, Real Whisper Masked ASR 31% WER, Noisy 5dB 47% WER, AV_no_text, V_only).
  2. fig2_upper_micro_ablation.png  : Visible Upper-Face Micro-Expressions Ablation across
     Clean, S1 Surgical, S3 N95, and Dark Cloth masks (V_only & AV_no_text).
  3. fig3_ood_uncertainty_ece.png   : Dual-panel (a) Unseen OOD Noise Degradation (sigma=0..3)
     comparing M6_Softmax vs TMC_Evidential vs EF_TMC, and (b) Selective Epistemic Uncertainty
     Monotonicity (u_T, u_A, u_V vs sigma).
  4. fig4_method_landscape.png      : Comprehensive Method Landscape (Zero-Shot CLIP ->
     Adapted CLIP/SigLIP -> 2024-2026 Trending Architectures -> Evidential Hybrid Champion).
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

PROJ = '/mnt/data/duy-nguyen/additional_data/wav_transcript'
RES = os.path.join(PROJ, 'experiments/results')
FIG_DIR = os.path.join(PROJ, 'research/figures')
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 300,
})


def fig1_real_masked_asr():
    d = json.load(open(os.path.join(RES, 'paper_5seed_real_masked_asr.json')))
    agg = d['agg']
    conds = [
        ('Clean_AVT (Oracle Text)', 'Clean\n(Oracle)'),
        ('Masked_S1 (Oracle Text)', 'S1 Mask\n(Oracle)'),
        ('Masked_S3_N95 (Oracle Text)', 'S3 N95\n(Oracle)'),
        ('Real_PhysicalMask_S1 (Muffled + Whisper ASR)', 'Real Mask S1\n(Whisper 31% WER)'),
        ('Real_NoisyMask_5dB_S1 (Muffled+5dB + Whisper ASR)', 'Real Mask+5dB\n(Whisper 47% WER)'),
        ('AV_NoText_S1 (Muffled Audio + Masked Face)', 'AV Only\n(No Text)'),
        ('V_Only_S1 (Masked Face + Upper Micro Only)', 'V Only\n(Masked Face)'),
    ]
    models = [
        ('M6_Softmax_XModal', 'M6 Softmax XModal', '#4C78A8'),
        ('TMC_Evidential', 'TMC Evidential (CB)', '#F58518'),
        ('EF_TMC_Proposed', 'EF-TMC (Proposed)', '#54A24B'),
        ('ENS_EVIDENTIAL_HYBRID', 'Evidential Hybrid Ens.', '#E45756'),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw={'width_ratios': [1.45, 1.0]})
    x = np.arange(len(conds))
    w = 0.19
    for idx, (mkey, mlab, col) in enumerate(models):
        vals = [agg[mkey][c]['uar_mean'] * 100 for c, _ in conds]
        errs = [agg[mkey][c]['uar_std'] * 100 for c, _ in conds]
        ax1.bar(x + (idx - 1.5) * w, vals, w, yerr=errs, capsize=2, label=mlab, color=col, alpha=0.92)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in conds], fontsize=8.5)
    ax1.set_ylabel('Balanced Accuracy / UAR (%)')
    ax1.set_ylim(52, 88)
    ax1.set_title('(a) 5-Seed Masked-Face & Real Whisper ASR Sentiment UAR')
    ax1.grid(axis='y', linestyle='--', alpha=0.35)
    ax1.legend(frameon=False, fontsize=8.5, loc='lower left')

    # Panel (b): Expected Calibration Error (ECE, lower is better)
    ece_conds = conds[:6]
    x2 = np.arange(len(ece_conds))
    for idx, (mkey, mlab, col) in enumerate(models):
        vals = [agg[mkey][c]['ece_mean'] * 100 for c, _ in ece_conds]
        ax2.plot(x2, vals, marker='o', linewidth=2.0, label=mlab, color=col)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lbl.split('\n')[0] for _, lbl in ece_conds], fontsize=8.5, rotation=20, ha='right')
    ax2.set_ylabel('Expected Calibration Error — ECE (%, ↓ better)')
    ax2.set_title('(b) Probability Calibration Under Physical Masks')
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.5, loc='upper left')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig1_masked_asr_comparison.png'), bbox_inches='tight')
    plt.close(fig)


def fig2_upper_micro_ablation():
    d = json.load(open(os.path.join(RES, 'sent_phase2_gpu.json')))['agg']
    views = [('clean', 'Clean'), ('s1', 'S1 Surgical'), ('s3', 'S3 N95'), ('dark', 'Dark Cloth')]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.0))

    for ax, st, title in [
        (ax1, 'V_only_face', '(a) Face-Only (`V_only_face`) Acc-2 (%)'),
        (ax2, 'AV_no_text', '(b) Audio + Masked Face (`AV_no_text`) Acc-2 (%)'),
    ]:
        x = np.arange(len(views))
        w = 0.34
        no_up = [d['M6_no_upper_micro'][st][v]['acc2'] * 100 for v, _ in views]
        with_up = [d['M6_multitask_xmodal'][st][v]['acc2'] * 100 for v, _ in views]
        b1 = ax.bar(x - w / 2, no_up, w, label='Without Upper-Face Micro-Expr.', color='#9E9E9E')
        b2 = ax.bar(x + w / 2, with_up, w, label='With Visible Upper-Face Micro-Expr.', color='#2A9D8F')
        for i in range(len(views)):
            delta = with_up[i] - no_up[i]
            ax.text(x[i] + w / 2, with_up[i] + 0.35, f'+{delta:.2f}', ha='center', va='bottom', fontsize=8.5, fontweight='bold', color='#1D6F63')
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in views])
        ax.set_ylabel('Accuracy (Acc-2, %)')
        ax.set_ylim(56, 71.5)
        ax.set_title(title)
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.legend(frameon=False, fontsize=8.5, loc='lower left')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig2_upper_micro_ablation.png'), bbox_inches='tight')
    plt.close(fig)


def fig3_ood_uncertainty():
    d = json.load(open(os.path.join(RES, 'evidential_noisy_study.json')))['h2_ood']
    sigmas = [0.0, 1.0, 2.0, 3.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.2))

    # Panel (a): Unseen OOD Text noise degradation
    for mkey, lbl, col, mk in [
        ('M6_Softmax_XModal', 'M6 Softmax XModal', '#4C78A8', 's'),
        ('TMC_Evidential', 'TMC Evidential (CB)', '#F58518', 'o'),
        ('EF_TMC_Proposed', 'EF-TMC (Proposed)', '#54A24B', '^'),
    ]:
        uars = [d[mkey]['text'][str(s)]['uar'] * 100 for s in sigmas]
        ax1.plot(sigmas, uars, marker=mk, linewidth=2.2, label=lbl, color=col)
    ax1.set_xlabel('Unseen OOD Gaussian Noise Severity (σ on Text)')
    ax1.set_ylabel('Masked S1 Sentiment UAR (%)')
    ax1.set_title('(a) Unseen OOD Noise Robustness (Never Trained On)')
    ax1.set_xticks(sigmas)
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(frameon=False, fontsize=9)

    # Panel (b): Selective epistemic uncertainty monotonicity in EF-TMC
    ef_t = [d['EF_TMC_Proposed']['text'][str(s)]['u_t'] for s in sigmas]
    ef_a = [d['EF_TMC_Proposed']['audio'][str(s)]['u_a'] for s in sigmas]
    ef_v = [d['EF_TMC_Proposed']['vision'][str(s)]['u_v'] for s in sigmas]
    # Baseline unchanged uncertainty when another modality is corrupted
    ef_t_clean = [d['EF_TMC_Proposed']['vision'][str(s)]['u_t'] for s in sigmas]

    ax2.plot(sigmas, ef_t, marker='o', linewidth=2.2, color='#E45756', label='u_T (when Text corrupted)')
    ax2.plot(sigmas, ef_a, marker='s', linewidth=2.2, color='#F58518', label='u_A (when Audio corrupted)')
    ax2.plot(sigmas, ef_v, marker='^', linewidth=2.2, color='#54A24B', label='u_V (when Vision corrupted)')
    ax2.plot(sigmas, ef_t_clean, linestyle='--', linewidth=1.6, color='#888888', label='u_T (when Vision corrupted — flat)')
    ax2.set_xlabel('Unseen OOD Noise Severity (σ)')
    ax2.set_ylabel('Mean Dirichlet Epistemic Uncertainty (u_m)')
    ax2.set_title('(b) Selective Epistemic Uncertainty Monotonicity')
    ax2.set_xticks(sigmas)
    ax2.grid(True, linestyle='--', alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.5, loc='center right')

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig3_ood_uncertainty_ece.png'), bbox_inches='tight')
    plt.close(fig)


def fig4_method_landscape():
    clip = json.load(open(os.path.join(RES, 'vlm_clip_siglip.json')))
    trnd = json.load(open(os.path.join(RES, 'sent_trending_2025_gpu.json')))['agg']
    p2 = json.load(open(os.path.join(RES, 'sent_phase2_gpu.json')))['agg']
    p5 = json.load(open(os.path.join(RES, 'paper_5seed_real_masked_asr.json')))['agg']

    entries = [
        ('CLIP-L/14 (Zero-Shot V+T)', clip['CLIP-ViT-L/14']['zero_shot_VT']['s1']['acc2'] * 100, '#B0BEC5'),
        ('CLIP-L/14 (Masked-Adapted V+T)', clip['CLIP-ViT-L/14']['adapted_VT_mask_aug']['s1']['acc2'] * 100, '#90A4AE'),
        ('T2: Sparse MoE (2024–26)', trnd['T2_SparseMoE']['full_AVT']['s1']['acc2'] * 100, '#64B5F6'),
        ('T4: Rectified Flow Recon (2025)', trnd['T4_LatentFlowRecon']['full_AVT']['s1']['acc2'] * 100, '#4FC3F7'),
        ('T3: DQF / Q-Former (WACV 2026)', trnd['T3_DQF_QFormer']['full_AVT']['s1']['acc2'] * 100, '#29B6F6'),
        ('T6: Hybrid MoE+QFormer+Flow', trnd['T6_Hybrid_MoE_QFormer_Flow']['full_AVT']['s1']['acc2'] * 100, '#0288D1'),
        ('TMC Evidential (Class-Balanced)', p5['TMC_Evidential']['Masked_S1 (Oracle Text)']['acc2_mean'] * 100, '#F58518'),
        ('M6 Multi-Task XModal + Upper Micro', p2['M6_multitask_xmodal']['full_AVT']['s1']['acc2'] * 100, '#54A24B'),
        ('ENS Evidential Hybrid (5-Seed)', p5['ENS_EVIDENTIAL_HYBRID']['Masked_S1 (Oracle Text)']['acc2_mean'] * 100, '#E45756'),
    ]
    labels = [e[0] for e in entries]
    vals = [e[1] for e in entries]
    cols = [e[2] for e in entries]

    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    y = np.arange(len(entries))
    ax.barh(y, vals, color=cols, height=0.65, alpha=0.92)
    for i, v in enumerate(vals):
        ax.text(v + 0.3, i, f'{v:.2f}%', va='center', fontsize=8.8, fontweight='bold')
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(62, 87.5)
    ax.set_xlabel('Masked S1 (Surgical) Sentiment Acc-2 (%)')
    ax.set_title('Masked-Face Multimodal Sentiment Landscape (12,063 Clips, Held-Out Test)')
    ax.grid(axis='x', linestyle='--', alpha=0.35)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, 'fig4_method_landscape.png'), bbox_inches='tight')
    plt.close(fig)


if __name__ == '__main__':
    fig1_real_masked_asr()
    fig2_upper_micro_ablation()
    fig3_ood_uncertainty()
    fig4_method_landscape()
    print('Generated all 4 publication figures in', FIG_DIR)
