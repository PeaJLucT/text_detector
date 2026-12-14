from __future__ import annotations

import os
from pathlib import Path
import random
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from jiwer import cer, wer
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

from line_segmenter import (
    auto_orient_page,
    cluster_words_into_lines,
    deskew_line_crop,
    detect_word_candidates,
    load_segmenter,
)

PROJECT_DIR = Path(__file__).resolve().parent
CUTTEN_CSV = PROJECT_DIR / "real_dataset" / "cuttenwords_clean.csv"
QUALITY_CSV = PROJECT_DIR / "real_dataset" / "scans_quality_report.csv"
READABLE_EVAL_CSV = PROJECT_DIR / "real_dataset" / "eval_readable_scans.csv"
DEGRADED_EVAL_CSV = PROJECT_DIR / "real_dataset" / "eval_degraded_scans.csv"

SYN_DIR = PROJECT_DIR / "real_dataset" / "synthetic_lines"
REAL_LINES_DIR = PROJECT_DIR / "real_dataset" / "real_train_lines"
LABELS_V2_CSV = PROJECT_DIR / "real_dataset" / "lines_labels_v2.csv"

YOLO_WEIGHTS = PROJECT_DIR / "segmentation best weight" / "best_1.pt"
BASE_MODEL_DIR = PROJECT_DIR / "text_recognition_model" / "model"
SAVE_LINES_DIR = PROJECT_DIR / "text_recognition_model" / "model_lines"

EPOCHS = 4
BATCH_SIZE = 2
ACCUMULATION_STEPS = 8
LR = 3e-5
MAX_LEN = 80


def _compose_line_canvas(word_imgs: List[Image.Image], rng: random.Random) -> Image.Image:
    heights = [im.height for im in word_imgs]
    target_h = max(24, min(96, int(np.median(heights))))
    resized: List[Image.Image] = []
    bg_samples = []

    for im in word_imgs:
        scale = target_h / max(1, im.height)
        nw = max(8, int(round(im.width * scale)))
        rim = im.convert("RGB").resize((nw, target_h), Image.Resampling.BICUBIC)
        arr = np.array(rim)
        border = np.concatenate([arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0)
        bg_samples.append(np.median(border, axis=0))
        resized.append(rim)

    bg_color = tuple(int(c) for c in np.median(bg_samples, axis=0))
    spacings = [
        rng.randint(max(6, int(0.25 * target_h)), max(12, int(0.60 * target_h)))
        for _ in range(len(resized) - 1)
    ]
    pad_x = max(10, int(0.25 * target_h))
    pad_y = max(8, int(0.22 * target_h))
    total_w = pad_x * 2 + sum(im.width for im in resized) + sum(spacings)
    total_h = target_h + pad_y * 2

    canvas = Image.new("RGB", (total_w, total_h), bg_color)
    x_cursor = pad_x
    jitter_max = max(1, int(0.05 * target_h))
    for idx, rim in enumerate(resized):
        jitter_y = rng.randint(-jitter_max, jitter_max)
        canvas.paste(rim, (x_cursor, pad_y + jitter_y))
        x_cursor += rim.width + (spacings[idx] if idx < len(spacings) else 0)
    return canvas


def _build_lines_for_docs(
    df_subset: pd.DataFrame,
    out_dir: Path,
    split_name: str,
    seeds: List[int],
) -> List[dict]:
    rows: List[dict] = []
    counter = 0

    for seed in seeds:
        rng = random.Random(seed)
        for doc_id, group in df_subset.groupby("doc_id", sort=False):
            items = [(r["image_path"], str(r["label"]).strip()) for _, r in group.iterrows() if str(r["label"]).strip()]
            pos = 0
            while pos < len(items):
                chunk_len = rng.randint(2, 6)
                chunk = items[pos : pos + chunk_len]
                pos += chunk_len
                if len(chunk) < 2 and len(items) >= 2:
                    continue

                imgs = []
                try:
                    for p, _ in chunk:
                        imgs.append(Image.open(p))
                    canvas = _compose_line_canvas(imgs, rng)
                finally:
                    for im in imgs:
                        im.close()

                out_path = out_dir / f"{split_name}_{counter:05d}.png"
                canvas.save(out_path)
                rows.append(
                    {
                        "image_path": str(out_path.resolve()),
                        "label": " ".join(lbl for _, lbl in chunk),
                        "doc_id": doc_id,
                        "split": split_name,
                        "source": "synthetic",
                    }
                )
                counter += 1
    return rows


def _extract_real_scan_lines(processor: TrOCRProcessor, trocr_model: VisionEncoderDecoderModel, device: str) -> List[dict]:
    if not QUALITY_CSV.exists():
        return []

    excluded: set[str] = set()
    for p_eval in (READABLE_EVAL_CSV, DEGRADED_EVAL_CSV):
        if p_eval.exists():
            excluded.update(pd.read_csv(p_eval)["scan_id"].astype(str).tolist())

    df_q = pd.read_csv(QUALITY_CSV)
    train_scans = df_q[(df_q["tier"] == "good") & (~df_q["scan_id"].astype(str).isin(excluded))].copy()
    if train_scans.empty:
        return []

    REAL_LINES_DIR.mkdir(parents=True, exist_ok=True)
    bundle = load_segmenter(str(YOLO_WEIGHTS), device=device)

    real_rows: List[dict] = []
    matched_scans = 0

    trocr_model.eval()
    for _, r in tqdm(train_scans.iterrows(), total=len(train_scans), desc="Извлечение реальных строк со сканов"):
        scan_id = str(r["scan_id"])
        gt_raw = Path(r["gt_txt_path"]).read_text(encoding="utf-8")
        gt_lines = [re.sub(r"\s+", " ", ln).strip() for ln in gt_raw.splitlines() if ln.strip()]
        if not gt_lines or any(len(ln) > 75 for ln in gt_lines):
            continue
        if any("[" in ln for ln in gt_lines):
            continue

        with Image.open(r["image_path"]) as im:
            orig_img = ImageOps.exif_transpose(im.convert("RGB"))

        orig_img, _ = auto_orient_page(orig_img, bundle, processor, trocr_model)
        word_boxes = detect_word_candidates(orig_img, bundle, conf=0.35)
        seg_lines = cluster_words_into_lines(word_boxes, *orig_img.size)

        if len(seg_lines) != len(gt_lines):
            continue

        matched_scans += 1
        for idx, (seg_ln, text_ln) in enumerate(zip(seg_lines, gt_lines)):
            crop = deskew_line_crop(orig_img, seg_ln)
            out_p = REAL_LINES_DIR / f"{scan_id}_line_{idx:03d}.png"
            crop.save(out_p)
            real_rows.append(
                {
                    "image_path": str(out_p.resolve()),
                    "label": text_ln,
                    "doc_id": scan_id,
                    "split": "train",
                    "source": "real_scan",
                }
            )

    # Освобождаем память сегментатора перед обучением TrOCR
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(f"Извлечено реальных строк: {len(real_rows)} (совпали по числу строк: {matched_scans}/{len(train_scans)} сканов)")
    return real_rows


def generate_line_datasets(processor: TrOCRProcessor, trocr_model: VisionEncoderDecoderModel, device: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if LABELS_V2_CSV.exists():
        df_cached = pd.read_csv(LABELS_V2_CSV).dropna(subset=["image_path", "label"])
        df_train = df_cached[df_cached["split"] == "train"].reset_index(drop=True)
        df_val = df_cached[df_cached["split"] == "val"].reset_index(drop=True)
        if not df_train.empty and not df_val.empty:
            print(f"Используем готовый датасет строк {LABELS_V2_CSV}: train={len(df_train)}, val={len(df_val)}")
            return df_train, df_val

    SYN_DIR.mkdir(parents=True, exist_ok=True)
    old_syn_csv = SYN_DIR / "lines_labels.csv"
    if old_syn_csv.exists():
        df_syn_all = pd.read_csv(old_syn_csv).dropna(subset=["image_path", "label"])
        df_syn_all["source"] = "synthetic"
        df_syn_train = df_syn_all[df_syn_all["split"] == "train"].reset_index(drop=True)
        df_syn_val = df_syn_all[df_syn_all["split"] == "val"].reset_index(drop=True)
    else:
        df = pd.read_csv(CUTTEN_CSV).dropna(subset=["image_path", "label"])
        df = df.sort_values(["doc_id", "word_idx", "image_path"]).reset_index(drop=True)
        docs = sorted(df["doc_id"].unique().tolist())
        rng_split = random.Random(42)
        rng_split.shuffle(docs)
        n_val_docs = max(4, int(round(len(docs) * 0.12)))
        val_docs = set(docs[:n_val_docs])
        train_docs = set(docs[n_val_docs:])
        df_syn_train = pd.DataFrame(_build_lines_for_docs(df[df["doc_id"].isin(train_docs)], SYN_DIR, "train", seeds=[42, 123]))
        df_syn_val = pd.DataFrame(_build_lines_for_docs(df[df["doc_id"].isin(val_docs)], SYN_DIR, "val", seeds=[42]))

    real_rows = _extract_real_scan_lines(processor, trocr_model, device=device)
    df_real = pd.DataFrame(real_rows) if real_rows else pd.DataFrame(columns=["image_path", "label", "doc_id", "split", "source"])

    # Небольшую долю реальных строк (15%) выделим в val, если их достаточно, не смешивая документы
    if len(df_real) >= 30:
        real_docs = sorted(df_real["doc_id"].unique().tolist())
        rng_r = random.Random(42)
        rng_r.shuffle(real_docs)
        n_r_val = max(1, int(round(len(real_docs) * 0.15)))
        r_val_docs = set(real_docs[:n_r_val])
        df_real_val = df_real[df_real["doc_id"].isin(r_val_docs)].copy()
        df_real_val["split"] = "val"
        df_real_train = df_real[~df_real["doc_id"].isin(r_val_docs)].copy()
        df_real_train["split"] = "train"
        df_train = pd.concat([df_syn_train, df_real_train], ignore_index=True)
        df_val = pd.concat([df_syn_val, df_real_val], ignore_index=True)
    else:
        df_train = pd.concat([df_syn_train, df_real], ignore_index=True)
        df_val = df_syn_val

    df_all = pd.concat([df_train, df_val], ignore_index=True)
    df_all.to_csv(LABELS_V2_CSV, index=False, encoding="utf-8-sig")
    print(f"Итоговый строчный датасет ({LABELS_V2_CSV}): train={len(df_train)}, val={len(df_val)}")
    return df_train, df_val


class LineDataset(Dataset):
    def __init__(self, paths: List[str], texts: List[str], processor: TrOCRProcessor, max_len: int = MAX_LEN) -> None:
        self.paths = paths
        self.texts = texts
        self.processor = processor
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        pv = self.processor(rgb, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            self.texts[idx],
            padding="max_length",
            max_length=self.max_len,
            truncation=True,
        ).input_ids
        labels = [tok if tok != self.processor.tokenizer.pad_token_id else -100 for tok in labels]
        return {"pixel_values": pv, "labels": torch.tensor(labels, dtype=torch.long)}


def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:", device)

    processor = TrOCRProcessor.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(str(BASE_MODEL_DIR), local_files_only=True).to(device)
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.eos_token_id
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id

    df_train, df_val = generate_line_datasets(processor, model, device=str(device))

    model.config.use_cache = False
    if hasattr(model, "encoder") and hasattr(model.encoder, "encoder") and hasattr(model.encoder.encoder, "layer"):
        for layer in model.encoder.encoder.layer[:6]:
            layer.requires_grad_(False)
    if hasattr(model.decoder, "get_input_embeddings") and model.decoder.get_input_embeddings() is not None:
        model.decoder.get_input_embeddings().requires_grad_(False)
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "encoder") and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable()

    train_ds = LineDataset(df_train["image_path"].tolist(), df_train["label"].astype(str).tolist(), processor)
    val_ds = LineDataset(df_val["image_path"].tolist(), df_val["label"].astype(str).tolist(), processor)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable_params):,} / {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(trainable_params, lr=LR, weight_decay=0.01)
    steps_per_epoch = max(1, (len(train_loader) + ACCUMULATION_STEPS - 1) // ACCUMULATION_STEPS)
    total_steps = steps_per_epoch * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(total_steps * 0.1)),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    SAVE_LINES_DIR.mkdir(parents=True, exist_ok=True)
    best_val_cer = float("inf")

    for epoch in range(EPOCHS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_loss_sum = 0.0

        for step, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Train]")):
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                outputs = model(pixel_values=pixel_values, labels=labels)
                loss = outputs.loss / ACCUMULATION_STEPS

            scaler.scale(loss).backward()
            train_loss_sum += float(outputs.loss.item())

            if (step + 1) % ACCUMULATION_STEPS == 0 or (step + 1) == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        model.eval()
        val_cers: List[float] = []
        val_wers: List[float] = []
        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{EPOCHS} [Val]"):
                pixel_values = batch["pixel_values"].to(device, non_blocking=True)
                labels = batch["labels"].clone()
                labels[labels == -100] = processor.tokenizer.pad_token_id
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                    gen_ids = model.generate(pixel_values, max_length=MAX_LEN, num_beams=2, early_stopping=True)
                preds = processor.batch_decode(gen_ids, skip_special_tokens=True)
                refs = processor.batch_decode(labels, skip_special_tokens=True)
                for r, p in zip(refs, preds):
                    r_clean = re.sub(r"\s+", " ", r).strip()
                    p_clean = re.sub(r"\s+", " ", p).strip()
                    if r_clean:
                        val_cers.append(float(cer(r_clean, p_clean)))
                        val_wers.append(float(wer(r_clean, p_clean)))

        mean_cer = float(np.mean(val_cers)) if val_cers else 1.0
        mean_wer = float(np.mean(val_wers)) if val_wers else 1.0
        avg_loss = train_loss_sum / max(1, len(train_loader))
        print(f"Epoch {epoch + 1}/{EPOCHS}: Train Loss={avg_loss:.4f} | Val CER={mean_cer*100:.2f}% | Val WER={mean_wer*100:.2f}%")

        if mean_cer < best_val_cer:
            best_val_cer = mean_cer
            model.save_pretrained(str(SAVE_LINES_DIR))
            processor.save_pretrained(str(SAVE_LINES_DIR))
            print(f"✅ Сохранена лучшая строчная модель в {SAVE_LINES_DIR} (Val CER={best_val_cer*100:.2f}%)")


if __name__ == "__main__":
    train()
