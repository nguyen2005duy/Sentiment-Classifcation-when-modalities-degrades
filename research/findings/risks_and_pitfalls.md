# Risks, Pitfalls & Methodological Caveats

Checklist of known failure modes discovered in literature and local audits. Review before publishing or interpreting any new run.

---

## 1. Evaluation & Modeling Pitfalls

1. **Weak visual reliance masquerading as "mask invariance":**
   * If a multimodal model ignores vision (e.g., text-dominated sentiment stackers or MOSI `LMF`/`TFN`), masking the face produces ~0 degradation.
   * **Rule:** Always report unimodal `V`-only performance, `AT` vs. `AVT` deltas, and paired degradation. Never claim facial robustness from a model that barely uses the face.
2. **Synthetic masks ≠ real physical masks:**
   * MSD-E cross-dataset transfer shows training on synthetically masked RAF-DB transfers poorly to real masked faces (especially `fear → surprise` confusion).
   * Synthetic overlays also do **not** simulate muffled speech, acoustic attenuation, or ASR degradation. Treat `S1`–`S3` numbers as an **upper bound** on real-world invariance.
3. **Mask augmentation backfiring or attending to the mask:**
   * Naive mixed training can hurt clean accuracy or cause the model to classify *from the mask boundary*.
   * **Rule:** Always report clean and masked metrics side-by-side and include the **matched-area random-erasing control**. High `S1`–`S3` accuracy with poor `erase` accuracy indicates shortcut learning.
4. **Accuracy hides minority-class collapse:**
   * Neutral dominates 7-class emotion datasets (e.g., MELD sadness F1 ~20 at ~60% accuracy).
   * **Rule:** Report **UAR and macro-F1** as primary metrics; report accuracy and weighted-F1 for external comparability.
5. **Multi-party speaker mismatch in MELD:**
   * MELD clips come from *Friends* and often contain multiple visible faces. YuNet largest/central-face tracking is **not** validated active-speaker association. Log `n_faces` and expect weaker visual signal on MELD.
6. **External masked benchmark gap:**
   * `MEFD` has elicitation-condition labels (chance-level ~25% in 4-way controls) and cannot serve as a 7-class masked-FER test. `MSD-E` distribution is currently paused by its authors. Real-masked evaluation requires `EmoHeVRDB`, synthetic `Masked-RAFDB`/`FERPlus`, or an approved `MSD-E` data request.

---

## 2. Data Leakage & Integrity Pitfalls

1. **MER2023 ↔ MER2024 overlap:**
   * All 1,657 MER2023 test IDs appear in MER2024's labeled pool. Never pool both editions or evaluate MER2023 tests after training on full MER2024. Always use `unified_multimodal_emotion_v2` splits or `data/manifests/mer_cross_year_overlap.json`.
2. **Actor / video / sitcom episode leakage:**
   * Keep source videos (MOSEI/MOSI), dialogues (MELD), and actors (RAVDESS) strictly within a single split. Note that MELD shares recurring sitcom actors across official splits; check speaker/episode effects before trusting ceiling scores.
3. **Heterogeneous label semantics across corpora:**
   * MOSEI canonical 7-class labels are thresholded from continuous intensities (`top ≥ 2×second AND top ≥ 1.0`; 5,950 ambiguous multi-emotion clips excluded). RAVDESS is acted studio data; MELD/MER2024/MSP-Face are natural/in-the-wild. Always report per-dataset breakdowns alongside pooled metrics.
4. **MELD ID collisions across splits:**
   * MELD's `original_sample_id` (`diaX_uttY`) restarts per split. Always join on globally unique `sample_id`.

---

## 3. Infrastructure & Licensing Constraints

1. **CPU contention on `dev-23`:**
   * External machine load (load average 80–120 during Dec 7–8) stalled full 30,937-clip deep feature extraction at 12,937 clips. Check system load and set `OPENBLAS_NUM_THREADS` / `--threads` conservatively before launching batch extraction.
2. **Non-redistributable raw media & labels:**
   * CMU-MOSI, CMU-MOSEI, MELD, MER2023/2024, RAVDESS, and MSP-Face are **non-redistributable** (research-access / CC BY-NC / gated EULA).
   * **Never** upload raw media, labels, transcripts, or synthesized masked frames to public or shared repositories (including private Kaggle datasets without explicit permission). Keep derived features inside `experiments/` and `data/processed/`, out of version control.
