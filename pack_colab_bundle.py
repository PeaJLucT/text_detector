import json
import os
import shutil
import zipfile
from pathlib import Path

import pandas as pd
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

PROJ = Path(r"C:\Users\SharagaPrime\.gemini\antigravity\scratch\text_detector")
RD = PROJ / "real_dataset"
STAGE = PROJ / "colab_bundle_stage"
OUT_ZIP = PROJ / "colab_ocr_pack.zip"

if STAGE.exists():
    shutil.rmtree(STAGE)
STAGE.mkdir(parents=True)

# 1. Code modules
code_dir = STAGE / "code"
code_dir.mkdir()
for fn in ("line_segmenter.py", "scan_quality.py", "text_detector.py", "functions.py", "llm_corrector.py"):
    src = PROJ / fn
    if src.exists():
        shutil.copy2(src, code_dir / fn)

# 2. YOLO weights
yolo_dir = STAGE / "weights"
yolo_dir.mkdir()
shutil.copy2(PROJ / "segmentation best weight" / "best_1.pt", yolo_dir / "best_1.pt")

# 3. Export model_lines in fp16 to save 670 MB upload size (lossless for bf16/fp16 fine-tuning)
ml_out = yolo_dir / "model_lines"
ml_out.mkdir()
src_ml = PROJ / "text_recognition_model" / "model_lines"
print("Converting model_lines to fp16 for compact upload...", flush=True)
proc = TrOCRProcessor.from_pretrained(str(src_ml), local_files_only=True)
mod = VisionEncoderDecoderModel.from_pretrained(str(src_ml), local_files_only=True, torch_dtype=torch.float16)
proc.save_pretrained(str(ml_out))
mod.save_pretrained(str(ml_out))
del mod

# 4. Scans (130 train good+degraded, 10 eval_readable, 5 eval_degraded — strictly disjoint!)
all_df = pd.read_csv(RD / "all_scans_manifest.csv")
qual = pd.read_csv(RD / "scans_quality_report.csv")
m = all_df.merge(qual[["scan_id", "tier"]], on="scan_id", how="left")
eval_read = set(pd.read_csv(RD / "eval_readable_scans.csv")["scan_id"].astype(str))
eval_deg = set(pd.read_csv(RD / "eval_degraded_scans.csv")["scan_id"].astype(str))
held = eval_read | eval_deg

scans_img_dir = STAGE / "data" / "scans"
scans_gt_dir = STAGE / "data" / "cleaned_gt"
scans_img_dir.mkdir(parents=True)
scans_gt_dir.mkdir(parents=True)

manifest_rows = []
for _, r in m.iterrows():
    sid = str(r["scan_id"])
    tier = str(r["tier"])
    if sid in eval_read:
        split = "eval_readable"
    elif sid in eval_deg:
        split = "eval_degraded"
    elif tier in ("good", "degraded"):
        split = "train"
    else:
        continue

    img_src = Path(r["image_path"])
    gt_src = Path(r["gt_txt_path"])
    if not img_src.exists() or not gt_src.exists():
        continue

    img_rel = f"data/scans/{img_src.name}"
    gt_rel = f"data/cleaned_gt/{gt_src.name}"
    shutil.copy2(img_src, STAGE / img_rel)
    shutil.copy2(gt_src, STAGE / gt_rel)
    manifest_rows.append(
        {
            "scan_id": sid,
            "split": split,
            "tier": tier,
            "image_rel": img_rel,
            "gt_rel": gt_rel,
        }
    )

pd.DataFrame(manifest_rows).to_csv(STAGE / "data" / "scans_manifest.csv", index=False, encoding="utf-8-sig")
print("Copied scans:", pd.DataFrame(manifest_rows)["split"].value_counts().to_dict(), flush=True)

# 5. CuttenWords (4877 word crops)
cw = pd.read_csv(RD / "cuttenwords_clean.csv")
cw_dir = STAGE / "data" / "cuttenwords"
cw_dir.mkdir(parents=True)
cw_rows = []
for idx, r in cw.iterrows():
    src = Path(r["image_path"])
    if not src.exists():
        continue
    dst_name = f"{r['doc_id']}_{idx:05d}{src.suffix.lower()}"
    shutil.copy2(src, cw_dir / dst_name)
    cw_rows.append(
        {
            "image_rel": f"data/cuttenwords/{dst_name}",
            "label": str(r["label"]).strip(),
            "doc_id": str(r["doc_id"]),
            "word_idx": int(r["word_idx"]),
        }
    )
pd.DataFrame(cw_rows).to_csv(STAGE / "data" / "cuttenwords_clean.csv", index=False, encoding="utf-8-sig")
print(f"Copied CuttenWords: {len(cw_rows)}", flush=True)

# 6. Zip (ZIP_STORED for jpg/safetensors is fast; deflate for text/py)
if OUT_ZIP.exists():
    OUT_ZIP.unlink()
print(f"Creating {OUT_ZIP}...", flush=True)
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_STORED) as zf:
    for root, _, files in os.walk(STAGE):
        for fn in files:
            full = Path(root) / fn
            rel = full.relative_to(STAGE).as_posix()
            zf.write(full, arcname=rel)

shutil.rmtree(STAGE)
print(f"DONE! Bundle size: {OUT_ZIP.stat().st_size / 1e6:.1f} MB", flush=True)
