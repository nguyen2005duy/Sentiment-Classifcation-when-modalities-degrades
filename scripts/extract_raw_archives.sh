set -u -o pipefail
cd /mnt/data/duy-nguyen/additional_data/wav_transcript
Z=/mnt/data/tools/7z/7zz
mkdir -p logs data/raw/mosei/videos data/raw/mer2023/full data/raw/mer2024/unlabeled/videos
rm -f logs/extract_raw.done
c(){ echo; echo "===== [$(date "+%F %T")] $* ====="; }
c "START raw extraction"; df -h /mnt/data | tail -1

# ---------- 1. MOSEI raw videos ----------
if [ "$(find data/raw/mosei/videos -name "*.mp4" 2>/dev/null | wc -l)" -ge 26082 ]; then
  c "MOSEI already extracted: $(find data/raw/mosei/videos -name "*.mp4" | wc -l) mp4"
else
  c "MOSEI unzip start"
  unzip -q -o downloads/MOSEI.Raw.zip -d data/raw/mosei/videos/ && echo "unzip ok" || echo "UNZIP FAILED"
  c "MOSEI mp4 count: $(find data/raw/mosei/videos -name "*.mp4" | wc -l)"
fi
df -h /mnt/data | tail -1

# ---------- 2. MER2023 train release (password from approved guide) ----------
PW=$(grep "mer2023train.zip" data/raw/mer2023/hf/README_AFTER_APPROVAL.md | grep -oE "[0-9]{6,12}" | head -1)
if [ "$(ls data/raw/mer2023/full/train 2>/dev/null | wc -l)" -ge 3373 ] && [ "$(ls data/raw/mer2023/full/test3 2>/dev/null | wc -l)" -ge 73000 ]; then
  c "MER2023 already extracted"
else
  if [ -z "${PW:-}" ]; then c "MER2023 PASSWORD NOT PARSED"; else
    c "MER2023 7z extract start (password parsed from approved README)"
    $Z x -y -p"$PW" data/raw/mer2023/hf/mer2023train.zip -odata/raw/mer2023/full/ && echo "7z ok" || echo "7Z FAILED"
    c "MER2023 train files: $(ls data/raw/mer2023/full/train 2>/dev/null | wc -l) ; test3 files: $(ls data/raw/mer2023/full/test3 2>/dev/null | wc -l)"
  fi
fi
df -h /mnt/data | tail -1

# ---------- 3. MER2024 unlabeled/test2noise release ----------
if [ "$(find data/raw/mer2024/unlabeled/videos -type f 2>/dev/null | wc -l)" -ge 1000 ]; then
  c "MER2024 unlabeled already extracted"
else
  c "MER2024 stage1: unwrap inner zip"
  $Z e -y data/raw/mer2024/hf/video-unlabeled-with-test2noise/video-unlabeled-with-test2noise_split.zip -odata/raw/mer2024/unlabeled/ && echo "unwrap ok" || echo "UNWRAP FAILED"
  ls -la data/raw/mer2024/unlabeled/ | head -5
  c "MER2024 stage2: extract media"
  $Z x -y data/raw/mer2024/unlabeled/video-unlabeled-with-test2noise.zip -odata/raw/mer2024/unlabeled/videos/ && echo "extract ok" || echo "EXTRACT FAILED"
  c "MER2024 unlabeled files: $(find data/raw/mer2024/unlabeled/videos -type f 2>/dev/null | wc -l)"
fi
df -h /mnt/data | tail -1
c "DONE raw extraction"
touch logs/extract_raw.done