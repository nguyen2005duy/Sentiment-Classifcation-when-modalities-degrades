# Dataset sources and access

Checked 2026-12-02. Live byte counts/statuses are in `data/manifests/*_features.json` and `*_video.json`; `configs/datasets.json` is the source registry. A source-registry entry does not mean that a dataset has finished downloading. Code licenses do not automatically grant redistribution rights for source media.

Session update: local Hugging Face login and access checks have succeeded for MER2023 and MER2024. Both releases are downloading in tmux session `mer-downloads`; their full releases are not yet verified. MER2024's 5,030-clip labeled ZIP is separately checksum-verified, extracted and joined to official subtitles/labels. IEMOCAP and MAFW archive locations remain pending. The provider requirements below are reference information, not a request to authorize MER again.

| Dataset | Public source / local plan | Access or interpretation |
|---|---|---|
| CMU-MOSI | [CMU SDK](https://github.com/CMU-MultiComp-Lab/CMU-MultimodalSDK), [MMSA release](https://github.com/thuiar/MMSA#2-datasets) | MMSA-linked aligned feature file and segmented raw ZIP. Features match published SHA-256. This release contains 2,199 clips and train/valid/test 1,284/229/686; principally sentiment intensity, not MOSEI's six-emotion labels |
| CMU-MOSEI | Same official CMU entry point and MMSA-linked release | Aligned features approximately 4.68 GB and raw ZIP approximately 27.3 GB. Preserve this release's actual ID lists rather than assuming every paper used the same filtered count. Sentiment and emotion-intensity tasks differ |
| MELD | [Author repository](https://github.com/declare-lab/MELD), [author HF release](https://huggingface.co/datasets/declare-lab/MELD) | Raw archive 10,878,146,150 bytes; metadata in author repository. Official splits have 9,989/1,109/2,610 utterances. Seven emotion classes plus three sentiment labels |
| IEMOCAP | [USC release page](https://sail.usc.edu/iemocap/iemocap_release.htm) | Electronic release request and institutional agreement. Blank agreement saved in `downloads/licenses/IEMOCAP_release.pdf`. User/institution must supply an approved release; no credentials or institutional signature supplied here |
| MER2023 | [Organizer README](https://github.com/zeroQiaoba/MERTools/tree/master/MER2023), [HF application](https://huggingface.co/datasets/MERChallenge/MER2023) | Signed EULA / approved access. Do not treat the challenge as an unrestricted public download |
| MER2024 | [Official HF access form](https://huggingface.co/datasets/MERChallenge/MER2024), [organizer README](https://github.com/zeroQiaoba/MERTools/tree/master/MER2024) | Log in to Hugging Face and complete its gated access form/EULA. The author HF card restricts modifications without written consent; ask organizers whether local synthetic masking is permitted |
| MAFW | [Author repository/application](https://github.com/MAFW-database/MAFW) | Non-commercial academic use; signed EULA and provider approval. Students require faculty endorsement. Blank agreement saved in `downloads/licenses/MAFW_academic.pdf`; follow the current author's instructions for submission |

The CMU `immortal.multicomp.cs.cmu.edu` HTTPS endpoint timed out during this setup; MMSA's provider-linked Google Drive release was reachable. Its feature hashes are checked before unpickling. Raw ZIP hashes are recorded locally; where no publisher hash exists, a recorded local hash provides provenance but is not independent publisher verification.

MELD archive SHA-256 comes from its author's Hugging Face LFS metadata. Downloads use public provider links, not unofficial copies of gated corpora. No requests or emails have been submitted on the user's behalf.

MAFW's bilingual text describes observed expressions; it is not necessarily spoken transcript. Supplying descriptions that explicitly name emotion cues can leak target information. Use ASR text for the spoken-text setting, and report descriptive-text experiments separately. MER editions also need their own language, label and split definitions; the table in the initial request should not be used as a universal label schema.

To unblock gated datasets, place an already-approved release under `data/raw/<dataset>/` or provide its authorized download location. Before modified MER clips are generated, resolve the organizer's editing restriction. Do not redistribute raw or derived media without the applicable rights.

## Local preparation findings

- The MER2024 labeled CSV contains 834 blank valence values. They remain null; its observed nonmissing valence range is -5.0 to 4.25. It is not forced into MOSI's [-3,3] scale.
- MER2023 test1/test2 archives and labels are independently verified and extracted using the passwords from the locally approved provider guide. There are 411/412 available clips; test3 contributes 834 labels but no media in these small archives. Transcripts are not supplied by those archives.
- Exact sample-ID audit finds all 1,657 MER2023 test IDs inside MER2024's 5,030 labeled examples, with matching emotion labels. Training on the full MER2024 labeled pool would leak these MER2023 tests. Keep the exclusion list in `data/manifests/mer_cross_year_overlap.json` when designing cross-year evaluation.
- The verified MELD raw archive lacks `dev/dia110_utt7.mp4`, despite that row existing in current official metadata. All expected training/test paths are present. Keep the metadata row and explicitly mark missing media.
- MELD contains macOS `._` sidecars and 132 `final_videos_*` auxiliary clips. Some auxiliary files differ from unprefixed clips with the apparent same ID. Preserve original names; do not silently merge or substitute. Earlier extraction artifacts were retained under `data/raw/meld/extraction_recovery/` before restoring canonical archive files.
- Google Drive currently reports a quota limit for the MOSEI raw ZIP. Existing 16 MiB chunks are retained; `resume_mosei_download.py` retries every 30 minutes in the `mosei` tmux window.
