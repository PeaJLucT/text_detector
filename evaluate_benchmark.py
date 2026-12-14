from __future__ import annotations

import argparse
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from jiwer import cer, wer

from text_detector import (
    TROCR_MODEL_PATH,
    _recognize_crops_batched,
    detect_and_read,
    load_models,
    preprocess_word_crop,
)

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}

MODE_MAP: Dict[str, Tuple[str, str]] = {
    "legacy_yolo": ("legacy_yolo", "trocr_only"),
    "trocr_only": ("hybrid_lines", "trocr_only"),
    "trocr_llm": ("hybrid_lines", "trocr_llm"),
    "trocr_vlm": ("hybrid_lines", "trocr_vlm"),
    "full_lines": ("full_lines", "trocr_only"),
    "full_lines_llm": ("full_lines", "trocr_llm"),
    "full_lines_vlm": ("full_lines", "trocr_vlm"),
    "kansallisarkisto": ("kansallisarkisto", "trocr_only"),
    "kansallisarkisto_llm": ("kansallisarkisto", "trocr_llm"),
}


_TRAILING_NOTE_RE = re.compile(r"[\s\-\—\.,;:\(\)\[\]]*(?:правка|норма)[\s\.\!\?\)]*$", re.IGNORECASE)
_ILLEGIBLE_RE = re.compile(r"\[\s*(?:\.{2,}|\?+|нрзб\.?)\s*\]", re.IGNORECASE)


def _read_gt_text(path: str) -> str:
    with open(path, "rb") as f:
        raw = f.read()
    text = ""
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            text = raw.decode(enc)
            break
        except Exception:
            pass
    if not text:
        text = raw.decode("utf-8", errors="replace")
    text = _TRAILING_NOTE_RE.sub("", text.strip()).strip()
    return text


def normalize_text(text: str) -> str:
    if not text:
        return ""
    cleaned = _ILLEGIBLE_RE.sub(" ", str(text))
    return re.sub(r"\s+", " ", cleaned).strip()


def _load_manifest_dataset(manifest_csv: str) -> List[Tuple[str, str]]:
    df = pd.read_csv(manifest_csv)
    if "image_path" not in df.columns:
        raise ValueError("В manifest CSV должна быть колонка image_path.")
    samples: List[Tuple[str, str]] = []
    for _, row in df.iterrows():
        img_p = str(row["image_path"]).strip()
        if not os.path.exists(img_p):
            continue
        gt = ""
        if "gt_txt_path" in df.columns and pd.notna(row["gt_txt_path"]):
            txt_p = str(row["gt_txt_path"]).strip()
            if os.path.exists(txt_p):
                gt = _read_gt_text(txt_p)
        elif "label" in df.columns and pd.notna(row["label"]):
            gt = _TRAILING_NOTE_RE.sub("", str(row["label"]).strip()).strip()
        elif "text" in df.columns and pd.notna(row["text"]):
            gt = _TRAILING_NOTE_RE.sub("", str(row["text"]).strip()).strip()
        if gt.strip():
            samples.append((img_p, gt))
    return samples


def _load_pages_dataset(pages_dir: str, labels_file: Optional[str]) -> List[Tuple[str, str]]:
    samples: List[Tuple[str, str]] = []

    if labels_file:
        if labels_file.lower().endswith(".xlsx"):
            df = pd.read_excel(labels_file)
        else:
            df = pd.read_csv(labels_file)

        path_col = next((c for c in ("image_path", "path", "file", "image") if c in df.columns), None)
        text_col = next((c for c in ("label", "text", "ground_truth", "gt") if c in df.columns), None)
        if not path_col or not text_col:
            raise ValueError("Файл разметки должен содержать колонки image_path и label (или text).")

        for _, row in df.iterrows():
            raw_p = str(row[path_col]).strip()
            gt = str(row[text_col]) if pd.notna(row[text_col]) else ""
            cand = raw_p if os.path.isabs(raw_p) else os.path.join(pages_dir, raw_p)
            if not os.path.exists(cand):
                for ext in IMAGE_EXTS:
                    if os.path.exists(cand + ext):
                        cand = cand + ext
                        break
            if os.path.exists(cand) and gt.strip():
                samples.append((cand, gt))
        return samples

    for fname in sorted(os.listdir(pages_dir)):
        fpath = os.path.join(pages_dir, fname)
        if not os.path.isfile(fpath):
            continue
        stem, ext = os.path.splitext(fname)
        if ext.lower() not in IMAGE_EXTS:
            continue
        txt_path = os.path.join(pages_dir, f"{stem}.txt")
        if os.path.exists(txt_path):
            gt = _read_gt_text(txt_path)
            if gt:
                samples.append((fpath, gt))

    return samples


def evaluate_pages(
    pages_dir: str,
    modes: List[str],
    conf: float,
    labels_file: Optional[str],
    output_prefix: str,
    manifest_csv: Optional[str] = None,
) -> None:
    if manifest_csv:
        samples = _load_manifest_dataset(manifest_csv)
    else:
        samples = _load_pages_dataset(pages_dir, labels_file)
    if not samples:
        raise RuntimeError(
            f"Не найдено ни одной страницы с эталоном ({manifest_csv or pages_dir}). "
            "Добавьте одноимённые .txt файлы, --labels_file или --manifest."
        )

    print(f"Найдено страниц для бенчмарка: {len(samples)}")
    bundle, yolo_2, processor, trocr_model = load_models(trocr_model_path=TROCR_MODEL_PATH)

    summary_rows: List[Dict[str, Any]] = []
    detail_rows: List[Dict[str, Any]] = []

    for mode_key in modes:
        if mode_key not in MODE_MAP:
            print(f"⚠️ Неизвестный режим '{mode_key}', пропускаем.")
            continue
        seg_mode, corr_mode = MODE_MAP[mode_key]
        print(f"\n=== Запуск режима: {mode_key} (seg_mode={seg_mode}, mode={corr_mode}) ===")

        cers: List[float] = []
        wers: List[float] = []
        word_ratios: List[float] = []
        times: List[float] = []

        for img_path, gt_raw in samples:
            gt_norm = normalize_text(gt_raw)
            t0 = time.perf_counter()
            _, _, pred_text, detected_data, meta = detect_and_read(
                bundle,
                yolo_2,
                processor,
                trocr_model,
                img_path,
                conf=conf,
                seg_mode=seg_mode,
                mode=corr_mode,
                return_meta=True,
            )
            elapsed = time.perf_counter() - t0
            pred_norm = normalize_text(pred_text)

            page_cer = float(cer(gt_norm, pred_norm))
            page_wer = float(wer(gt_norm, pred_norm))
            gt_words = len(gt_norm.split())
            pred_words = len(pred_norm.split())
            ratio = pred_words / max(1, gt_words)

            cers.append(page_cer)
            wers.append(page_wer)
            word_ratios.append(ratio)
            times.append(elapsed)

            print(
                f"  {os.path.basename(img_path)}: CER={page_cer*100:.2f}% | WER={page_wer*100:.2f}% | "
                f"слов={pred_words}/{gt_words} | {elapsed:.2f}с"
            )

            detail_rows.append(
                {
                    "mode": mode_key,
                    "seg_mode": seg_mode,
                    "correction_mode": corr_mode,
                    "image": os.path.basename(img_path),
                    "cer": round(page_cer, 4),
                    "wer": round(page_wer, 4),
                    "char_accuracy_pct": round((1.0 - min(1.0, page_cer)) * 100.0, 2),
                    "gt_words": gt_words,
                    "pred_words": pred_words,
                    "word_ratio": round(ratio, 3),
                    "time_sec": round(elapsed, 2),
                    "warning": meta.get("timings", {}).get("correction_warning", ""),
                    "ground_truth": gt_norm,
                    "raw_ocr_text": normalize_text(meta.get("raw_text", "")),
                    "predicted_text": pred_norm,
                }
            )

        mean_cer = sum(cers) / len(cers)
        mean_wer = sum(wers) / len(wers)
        mean_ratio = sum(word_ratios) / len(word_ratios)
        mean_time = sum(times) / len(times)

        summary_rows.append(
            {
                "mode": mode_key,
                "seg_mode": seg_mode,
                "correction_mode": corr_mode,
                "pages": len(samples),
                "mean_cer_pct": round(mean_cer * 100.0, 2),
                "mean_wer_pct": round(mean_wer * 100.0, 2),
                "char_accuracy_pct": round((1.0 - min(1.0, mean_cer)) * 100.0, 2),
                "word_recall_ratio": round(mean_ratio, 3),
                "avg_time_sec": round(mean_time, 2),
            }
        )

    df_summary = pd.DataFrame(summary_rows)
    df_details = pd.DataFrame(detail_rows)

    summary_path = f"{output_prefix}_summary.csv"
    details_path = f"{output_prefix}_details.csv"
    df_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    df_details.to_csv(details_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print("ИТОГОВАЯ ТАБЛИЦА СРАВНЕНИЯ РЕЖИМОВ")
    print("=" * 78)
    print(df_summary.to_string(index=False))
    print(f"\nСохранено: {summary_path} и {details_path}")


def evaluate_words_csv(words_csv: str, words_root: str, limit: int, output_prefix: str) -> None:
    df = pd.read_csv(words_csv)
    path_col = next((c for c in ("image_path", "path", "file") if c in df.columns), None)
    text_col = next((c for c in ("label", "text") if c in df.columns), None)
    if not path_col or not text_col:
        raise ValueError("CSV должен содержать колонки image_path и label.")

    _, _, processor, trocr_model = load_models(trocr_model_path=TROCR_MODEL_PATH)

    crops: List[Image.Image] = []
    refs: List[str] = []
    paths: List[str] = []

    for _, row in df.iterrows():
        raw_p = str(row[path_col]).replace("\\", "/")
        gt = normalize_text(str(row[text_col])) if pd.notna(row[text_col]) else ""
        if not gt:
            continue
        rel = "/".join(raw_p.split("/")[-2:])
        cand = os.path.join(words_root, rel) if words_root else raw_p
        if not os.path.exists(cand):
            for ext in (".jpg", ".png", ".jpeg"):
                if os.path.exists(cand + ext):
                    cand = cand + ext
                    break
        if os.path.exists(cand):
            with Image.open(cand) as img:
                crops.append(preprocess_word_crop(img.convert("RGB")))
            refs.append(gt)
            paths.append(cand)
        if limit > 0 and len(crops) >= limit:
            break

    if not crops:
        raise RuntimeError("Не найдено ни одной картинки по путям из CSV.")

    preds = _recognize_crops_batched(crops, processor, trocr_model, batch_size=16, max_length=56, num_beams=4)
    rows = []
    cers, wers = [], []
    for p_path, ref, pred in zip(paths, refs, preds):
        c = float(cer(ref, normalize_text(pred)))
        w = float(wer(ref, normalize_text(pred)))
        cers.append(c)
        wers.append(w)
        rows.append({"image_path": p_path, "ground_truth": ref, "predicted": pred, "cer": c, "wer": w})

    out_csv = f"{output_prefix}_words.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"Проверено слов: {len(rows)} | Mean CER: {sum(cers)/len(cers)*100:.2f}% | Mean WER: {sum(wers)/len(wers)*100:.2f}%")
    print(f"Детали сохранены в {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение качества OCR (без LLM/VLM vs с LLM vs с VLM)")
    parser.add_argument("--pages_dir", type=str, default="", help="Папка со страницами документов (и .txt эталонами)")
    parser.add_argument("--manifest", type=str, default="", help="CSV манифест со столбцами image_path и gt_txt_path/label")
    parser.add_argument("--labels_file", type=str, default="", help="Опциональный CSV/XLSX с эталонами страниц")
    parser.add_argument("--modes", type=str, default="legacy_yolo,trocr_only,trocr_llm,trocr_vlm", help="Режимы через запятую")
    parser.add_argument("--conf", type=float, default=0.35, help="Порог уверенности детектора")
    parser.add_argument("--words_csv", type=str, default="", help="CSV с разметкой нарезанных слов")
    parser.add_argument("--words_root", type=str, default="", help="Корневая папка картинок слов")
    parser.add_argument("--limit", type=int, default=500, help="Максимум слов для проверки --words_csv")
    parser.add_argument("--output_prefix", type=str, default="benchmark", help="Префикс выходных CSV")
    args = parser.parse_args()

    if args.manifest or args.pages_dir:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        evaluate_pages(
            pages_dir=args.pages_dir,
            modes=modes,
            conf=args.conf,
            labels_file=args.labels_file or None,
            output_prefix=args.output_prefix,
            manifest_csv=args.manifest or None,
        )
    elif args.words_csv:
        evaluate_words_csv(
            words_csv=args.words_csv,
            words_root=args.words_root,
            limit=args.limit,
            output_prefix=args.output_prefix,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
