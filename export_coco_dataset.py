from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

sys.dont_write_bytecode = True

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageOps

from line_segmenter import (
    auto_orient_page,
    cluster_words_into_lines,
    crop_with_adaptive_padding,
    detect_word_candidates,
    load_segmenter,
)
from scan_quality import assess_scan_quality, enhance_faded_page
from text_detector import (
    DEVICE,
    TROCR_BATCH_SIZE,
    TROCR_MODEL_PATH,
    YOLO_MODEL_PATH,
    _CLEAN_TEXT_RE,
    _load_trocr_pair,
    preprocess_word_crop,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
DEFAULT_INPUT_DIR = r"C:\Users\SharagaPrime\Downloads\Dataset"
DEFAULT_OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "dataset_export_words_precision",
)
DEFAULT_CVAT_TEMPLATE = r"C:\Users\SharagaPrime\Downloads\Telegram Desktop\instances_default.json"

# Однобуквенные русские слова, которые можно оставлять при высокой уверенности
VALID_SINGLE_CHAR_WORDS = {"а", "в", "и", "к", "о", "с", "у", "я", "А", "В", "И", "К", "О", "С", "У", "Я"}
ALNUM_RE = re.compile(r"[а-яА-ЯёЁ0-9]")
ONLY_PUNCT_RE = re.compile(r"^[\s\.,\-\!\?\:\;\(\)«»\"№%/]+$")


# ---------------------------------------------------------------------------
# Геометрия и качество исходного изображения
# ---------------------------------------------------------------------------

def inv_box_to_orig(box: Sequence[float], w0: int, h0: int, angle: int) -> List[float]:
    """Переводит [x1, y1, x2, y2] с выпрямленного кадра в координаты исходного фото."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    if angle == 90:
        ox1, oy1, ox2, oy2 = w0 - y2, x1, w0 - y1, x2
    elif angle == 180:
        ox1, oy1, ox2, oy2 = w0 - x2, h0 - y2, w0 - x1, h0 - y1
    elif angle == 270:
        ox1, oy1, ox2, oy2 = y1, h0 - x2, y2, h0 - x1
    else:
        ox1, oy1, ox2, oy2 = x1, y1, x2, y2

    ox1 = max(0.0, min(float(w0), ox1))
    oy1 = max(0.0, min(float(h0), oy1))
    ox2 = max(ox1, min(float(w0), ox2))
    oy2 = max(oy1, min(float(h0), oy2))
    return [ox1, oy1, ox2, oy2]


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def compute_photo_quality(upright_img: Image.Image, quality_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Считает объективные числовые метрики качества исходного фото,
    нормализованные по масштабу (чтобы честно сравнивать фото разного разрешения).
    """
    w, h = upright_img.size
    gray = cv2.cvtColor(np.array(upright_img.convert("RGB")), cv2.COLOR_RGB2GRAY)

    # Приводим длинную сторону к 1200 px, чтобы резкость не зависела от мегапикселей камеры
    max_side = max(w, h)
    if max_side > 1200:
        scale = 1200.0 / max_side
        gray_norm = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        gray_norm = gray

    lap_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    p5, p95 = np.percentile(gray_norm, (5, 95))
    contrast_span = float(p95 - p5)
    std_val = float(np.std(gray_norm))
    mean_val = float(np.mean(gray_norm))

    tier = str(quality_info.get("tier", "unknown")).lower()
    tier_map = {"good": 1.0, "degraded": 0.45, "unreadable": 0.0}
    tier_score = tier_map.get(tier, 0.65)

    # Нормализация метрик в [0, 1]
    sharp_score = min(1.0, math.log1p(max(0.0, lap_var)) / math.log1p(450.0))
    contrast_score = min(1.0, contrast_span / 130.0)
    res_score = min(1.0, min(w, h) / 1400.0)

    # Штраф за слишком тёмные или выжженные сканы
    if 70.0 <= mean_val <= 230.0:
        exposure_score = 1.0
    else:
        dist = min(abs(mean_val - 70.0), abs(mean_val - 230.0))
        exposure_score = max(0.2, 1.0 - dist / 90.0)

    photo_score = (
        0.40 * tier_score
        + 0.25 * sharp_score
        + 0.20 * contrast_score
        + 0.10 * res_score
        + 0.05 * exposure_score
    )

    return {
        "tier": tier,
        "photo_score": round(photo_score, 4),
        "sharpness_lap": round(lap_var, 2),
        "contrast_p95_p5": round(contrast_span, 2),
        "gray_std": round(std_val, 2),
        "brightness_mean": round(mean_val, 2),
    }


# ---------------------------------------------------------------------------
# Распознавание слов TrOCR + извлечение уверенности (Precision)
# ---------------------------------------------------------------------------

def recognize_words_with_conf(
    crops: Sequence[Image.Image],
    processor,
    trocr_model,
    batch_size: int = TROCR_BATCH_SIZE,
    max_length: int = 48,
    num_beams: int = 3,
) -> List[Tuple[str, float]]:
    """
    Распознаёт батч отдельных слов через TrOCR и возвращает (cleaned_text, ocr_conf ∈ [0, 1]).
    При num_beams >= 2 и length_penalty=1.0 используется точный sequences_scores (geom mean token prob).
    """
    if not crops:
        return []

    model_dtype = next(trocr_model.parameters()).dtype
    model_device = next(trocr_model.parameters()).device
    tokenizer = processor.tokenizer
    special_ids = set(tokenizer.all_special_ids or [])

    results: List[Tuple[str, float]] = []

    for start in range(0, len(crops), batch_size):
        batch_crops = crops[start : start + batch_size]
        pixel_values = processor(batch_crops, return_tensors="pt").pixel_values.to(
            device=model_device,
            dtype=model_dtype,
        )

        gen_kwargs = dict(
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=1.0,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

        with torch.no_grad():
            if str(model_device).startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    gen_out = trocr_model.generate(pixel_values, **gen_kwargs)
            else:
                gen_out = trocr_model.generate(pixel_values, **gen_kwargs)

        sequences = gen_out.sequences
        batch_texts = processor.batch_decode(sequences, skip_special_tokens=True)

        # Извлекаем уверенность по каждому слову
        seq_scores = getattr(gen_out, "sequences_scores", None)
        confs: List[float] = []

        if seq_scores is not None and len(seq_scores) == len(batch_texts):
            for s in seq_scores.detach().float().cpu().tolist():
                if math.isnan(s) or math.isinf(s):
                    confs.append(0.0)
                else:
                    confs.append(max(0.0, min(1.0, math.exp(s))))
        else:
            # Фолбэк для greedy decoding (num_beams == 1)
            scores_tuple = getattr(gen_out, "scores", None) or ()
            bs = sequences.shape[0]
            seq_len = sequences.shape[1]
            offset = seq_len - len(scores_tuple)
            for b_idx in range(bs):
                log_probs: List[float] = []
                for step_i, step_logits in enumerate(scores_tuple):
                    tok_id = int(sequences[b_idx, offset + step_i].item())
                    if tok_id in special_ids:
                        continue
                    lp = F.log_softmax(step_logits[b_idx].float(), dim=-1)[tok_id].item()
                    if not (math.isnan(lp) or math.isinf(lp)):
                        log_probs.append(lp)
                if log_probs:
                    confs.append(max(0.0, min(1.0, math.exp(sum(log_probs) / len(log_probs)))))
                else:
                    confs.append(0.0)

        for raw_text, conf_val in zip(batch_texts, confs):
            cleaned = _CLEAN_TEXT_RE.sub("", raw_text)
            cleaned = " ".join(cleaned.split()).strip()
            if not cleaned or ONLY_PUNCT_RE.match(cleaned):
                results.append(("", 0.0))
            else:
                results.append((cleaned, round(float(conf_val), 4)))

    return results


# ---------------------------------------------------------------------------
# Фильтрация слов под Precision и ранжирование страниц
# ---------------------------------------------------------------------------

def is_clean_word_text(text: str, ocr_conf: float, min_conf: float, min_word_len: int) -> Tuple[bool, str]:
    t = text.strip()
    if not t:
        return False, "empty"
    if ONLY_PUNCT_RE.match(t) or not ALNUM_RE.search(t):
        return False, "punct_only"

    # Убираем краевую пунктуацию при проверке длины смысловой части
    core = re.sub(r"^[\.,\-\!\?\:\;\(\)«»\" ]+|[\.,\-\!\?\:\;\(\)«»\" ]+$", "", t)
    if not core:
        return False, "punct_only"

    if len(core) == 1:
        if core in VALID_SINGLE_CHAR_WORDS and ocr_conf >= max(min_conf, 0.90):
            return True, "ok"
        return False, "too_short"

    if len(core) < min_word_len:
        return False, "too_short"

    # Отбрасываем галлюцинации с 4+ одинаковыми символами подряд (напр. "ааааа", ".....")
    if re.search(r"(.)\1{3,}", core):
        return False, "repeat_noise"

    # Если в «слове» больше 2 пробелов — скорее всего детектор захватил кусок целой строки
    if len(core.split()) > 2:
        return False, "multi_word_blob"

    if ocr_conf < min_conf:
        return False, "low_ocr_conf"

    return True, "ok"


def filter_page_words(
    raw_items: List[Dict[str, Any]],
    upright_w: int,
    upright_h: int,
    min_ocr_conf: float,
    min_word_len: int = 2,
    max_box_width_ratio: float = 0.36,
    max_box_height_ratio: float = 0.14,
    max_height_mult: float = 2.8,
    nms_iou_thresh: float = 0.60,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Жёстко фильтрует слова страницы с упором на Precision:
      1) отсекает аномально большие боксы (случайный захват целой строки/абзаца),
      2) отсекает шум и низкую уверенность TrOCR,
      3) убирает дубли перекрывающихся рамок через NMS (оставляя слово с более высоким ocr_conf).
    """
    if not raw_items:
        return [], []

    heights = [
        max(1.0, it["upright_box"][3] - it["upright_box"][1])
        for it in raw_items
        if (it["upright_box"][2] - it["upright_box"][0]) >= 4.0
    ]
    med_h = statistics.median(heights) if heights else 40.0
    max_allowed_h = max(med_h * max_height_mult, upright_h * 0.04)
    max_allowed_h = min(max_allowed_h, upright_h * max_box_height_ratio)
    max_allowed_w = upright_w * max_box_width_ratio
    max_allowed_area = upright_w * upright_h * 0.055

    candidates: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for it in raw_items:
        x1, y1, x2, y2 = it["upright_box"]
        bw = x2 - x1
        bh = y2 - y1
        area = bw * bh
        ocr_conf = float(it.get("ocr_conf", 0.0))
        text = str(it.get("text", "")).strip()

        reason = "ok"
        if bw < 6.0 or bh < 6.0:
            reason = "tiny_box"
        elif bw > max_allowed_w or bh > max_allowed_h or area > max_allowed_area:
            reason = "oversized_box"
        elif (bh / max(1.0, bw)) > 3.5:
            # Вертикальная полоса / сгиб / край листа
            reason = "vertical_artifact"
        else:
            ok, txt_reason = is_clean_word_text(text, ocr_conf, min_ocr_conf, min_word_len)
            if not ok:
                reason = txt_reason

        item_copy = dict(it)
        item_copy["filter_reason"] = reason
        if reason == "ok":
            candidates.append(item_copy)
        else:
            rejected.append(item_copy)

    # NMS по перекрытию рамок: оставляем более уверенное распознавание
    candidates_sorted = sorted(candidates, key=lambda x: float(x.get("ocr_conf", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in candidates_sorted:
        if any(box_iou(cand["upright_box"], k["upright_box"]) >= nms_iou_thresh for k in kept):
            cand["filter_reason"] = "nms_duplicate"
            rejected.append(cand)
        else:
            kept.append(cand)

    # Возвращаем исходный порядок чтения (order_idx)
    kept.sort(key=lambda x: int(x.get("order_idx", 0)))
    return kept, rejected


def score_and_select_pages(
    records: List[Dict[str, Any]],
    top_k: int,
    min_ocr_conf: float,
    min_kept_words: int,
    min_word_len: int,
    allow_degraded: bool,
    max_box_width_ratio: float,
    max_box_height_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Применяет Precision-фильтр ко всем страницам, считает интегральный скор качества
    (исходное фото + уверенность OCR) и отбирает top_k лучших страниц.
    """
    evaluated: List[Dict[str, Any]] = []

    for rec in records:
        ow, oh = int(rec["width"]), int(rec["height"])
        ang = int(rec.get("orientation_deg", 0))
        uw, uh = (oh, ow) if ang in (90, 270) else (ow, oh)

        kept, rejected = filter_page_words(
            rec.get("raw_items", []),
            upright_w=uw,
            upright_h=uh,
            min_ocr_conf=min_ocr_conf,
            min_word_len=min_word_len,
            max_box_width_ratio=max_box_width_ratio,
            max_box_height_ratio=max_box_height_ratio,
        )

        total_raw = len(rec.get("raw_items", []))
        kept_cnt = len(kept)
        confs = [float(x["ocr_conf"]) for x in kept]
        mean_conf = statistics.mean(confs) if confs else 0.0
        median_conf = statistics.median(confs) if confs else 0.0
        keep_ratio = (kept_cnt / total_raw) if total_raw > 0 else 0.0

        # Компонент качества распознавания на странице
        volume_factor = min(1.0, kept_cnt / 75.0)
        ocr_score = 0.50 * mean_conf + 0.30 * keep_ratio + 0.20 * volume_factor

        photo_score = float(rec.get("photo_score", 0.5))
        tier = str(rec.get("quality_tier", "unknown")).lower()

        # Интегральный балл страницы
        page_score = 0.45 * photo_score + 0.55 * ocr_score

        reject_reason = ""
        if tier == "unreadable":
            reject_reason = "unreadable_scan"
        elif (not allow_degraded) and tier == "degraded":
            reject_reason = "degraded_scan"
        elif kept_cnt < min_kept_words:
            reject_reason = f"too_few_confident_words(<{min_kept_words})"

        ev = dict(rec)
        ev["kept_items"] = kept
        ev["rejected_items"] = rejected
        ev["raw_words_count"] = total_raw
        ev["kept_words_count"] = kept_cnt
        ev["keep_ratio"] = round(keep_ratio, 4)
        ev["mean_ocr_conf"] = round(mean_conf, 4)
        ev["median_ocr_conf"] = round(median_conf, 4)
        ev["ocr_score"] = round(ocr_score, 4)
        ev["page_score"] = round(page_score, 4)
        ev["eligible"] = reject_reason == ""
        ev["selection_status"] = "pending" if ev["eligible"] else f"filtered:{reject_reason}"
        ev["preview_kept_text"] = " ".join(x["text"] for x in kept)[:180]
        evaluated.append(ev)

    # Сортируем: сначала eligible по убыванию page_score, затем остальные
    evaluated.sort(key=lambda r: (1 if r["eligible"] else 0, r["page_score"]), reverse=True)

    selected: List[Dict[str, Any]] = []
    for rank, ev in enumerate(evaluated, start=1):
        ev["rank"] = rank
        if ev["eligible"] and (top_k <= 0 or len(selected) < top_k):
            ev["selected"] = True
            ev["selection_status"] = "selected"
            selected.append(ev)
        else:
            ev["selected"] = False
            if ev["eligible"]:
                ev["selection_status"] = f"below_top_{top_k}"

    return selected, evaluated


# ---------------------------------------------------------------------------
# Визуализация и экспорт в CVAT COCO 1.0 + отчёты
# ---------------------------------------------------------------------------

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_word_boxes(
    upright_img: Image.Image,
    kept_items: List[Dict[str, Any]],
    rejected_items: List[Dict[str, Any]],
    file_name: str,
    angle: int,
    page_score: float,
    draw_rejected: bool = False,
) -> Image.Image:
    """Рисует пословные рамки: зелёные = приняты (с confidence), красные = отсеяны (опционально)."""
    vis = upright_img.copy()
    draw = ImageDraw.Draw(vis)
    lw = max(2, vis.width // 800)
    font = _load_font(max(13, vis.width // 130))
    header_font = _load_font(max(20, vis.width // 75))

    if draw_rejected:
        for item in rejected_items:
            x1, y1, x2, y2 = item["upright_box"]
            draw.rectangle([x1, y1, x2, y2], outline=(220, 38, 38), width=max(1, lw - 1))

    for idx, item in enumerate(kept_items, start=1):
        x1, y1, x2, y2 = item["upright_box"]
        conf_v = float(item.get("ocr_conf", 0.0))
        draw.rectangle([x1, y1, x2, y2], outline=(22, 163, 74), width=lw)
        tag = f"{idx}:{conf_v:.2f}"
        tb = draw.textbbox((0, 0), tag, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = 2
        tx = max(0, int(x1))
        ty = max(0, int(y1) - th - pad * 2)
        draw.rectangle([tx, ty, tx + tw + pad * 2, ty + th + pad * 2], fill=(22, 163, 74))
        draw.text((tx + pad, ty + pad), tag, fill=(255, 255, 255), font=font)

    mean_c = statistics.mean([float(x["ocr_conf"]) for x in kept_items]) if kept_items else 0.0
    header = (
        f"{file_name} | rot:{angle}° | words:{len(kept_items)}/{len(kept_items) + len(rejected_items)} "
        f"| mean_conf:{mean_c:.2f} | score:{page_score:.3f}"
    )
    hb = draw.textbbox((0, 0), header, font=header_font)
    hw, hh = hb[2] - hb[0], hb[3] - hb[1]
    draw.rectangle([10, 10, 26 + hw, 24 + hh], fill=(24, 24, 27))
    draw.text((18, 16), header, fill=(255, 255, 255), font=header_font)
    return vis


def _pick_box_for_target_size(
    item: Dict[str, Any],
    orig_w: int,
    orig_h: int,
    upright_w: int,
    upright_h: int,
    target_w: int,
    target_h: int,
) -> List[float]:
    if (target_w, target_h) == (upright_w, upright_h):
        b = item["upright_box"]
    elif (target_w, target_h) == (orig_w, orig_h):
        b = item["orig_box"]
    else:
        sx = target_w / max(1, upright_w)
        sy = target_h / max(1, upright_h)
        u = item["upright_box"]
        b = [u[0] * sx, u[1] * sy, u[2] * sx, u[3] * sy]

    x1 = max(0.0, min(float(target_w), float(b[0])))
    y1 = max(0.0, min(float(target_h), float(b[1])))
    x2 = max(x1, min(float(target_w), float(b[2])))
    y2 = max(y1, min(float(target_h), float(b[3])))
    return [x1, y1, x2, y2]


def save_threshold_sweep(
    records: List[Dict[str, Any]],
    output_dir: str,
    top_k: int,
    min_kept_words: int,
    min_word_len: int,
    allow_degraded: bool,
    max_box_width_ratio: float,
    max_box_height_ratio: float,
) -> None:
    """Строит сводку по разным порогам уверенности TrOCR, чтобы удобно подобрать баланс Precision/объёма."""
    thresholds = [0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
    sweep_path = os.path.join(output_dir, "threshold_sweep.csv")
    rows = []

    print("\n--- Подбор порога уверенности TrOCR (упор на Precision) ---")
    print(f"{'ocr_conf':>8} | {'eligible_pages':>14} | {'selected':>8} | {'total_words':>11} | {'words/page':>10} | {'mean_conf':>9}")
    for th in thresholds:
        sel, ev = score_and_select_pages(
            records,
            top_k=top_k,
            min_ocr_conf=th,
            min_kept_words=min_kept_words,
            min_word_len=min_word_len,
            allow_degraded=allow_degraded,
            max_box_width_ratio=max_box_width_ratio,
            max_box_height_ratio=max_box_height_ratio,
        )
        elig_cnt = sum(1 for r in ev if r["eligible"])
        tot_w = sum(r["kept_words_count"] for r in sel)
        avg_w = (tot_w / len(sel)) if sel else 0.0
        all_confs = [float(it["ocr_conf"]) for r in sel for it in r["kept_items"]]
        m_conf = statistics.mean(all_confs) if all_confs else 0.0
        rows.append(
            {
                "ocr_conf_threshold": th,
                "eligible_pages": elig_cnt,
                "selected_pages": len(sel),
                "total_word_boxes": tot_w,
                "avg_words_per_page": round(avg_w, 1),
                "mean_word_conf": round(m_conf, 4),
            }
        )
        print(f"{th:8.2f} | {elig_cnt:14d} | {len(sel):8d} | {tot_w:11d} | {avg_w:10.1f} | {m_conf:9.4f}")

    with open(sweep_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def export_dataset(
    selected: List[Dict[str, Any]],
    evaluated: List[Dict[str, Any]],
    input_dir: str,
    output_dir: str,
    export_mode: str,
    cvat_template: Optional[Dict[str, Any]] = None,
    copy_selected_images: bool = True,
    render_boxed: bool = False,
    draw_rejected: bool = False,
) -> None:
    """
    Экспортирует:
      1) instances_default.json (CVAT COCO 1.0, пословные рамки),
      2) selection_report.csv (метрики и статус всех фото),
      3) selected_images/ (если export_mode == 'new_task' и copy_selected_images=True),
      4) boxed_images/ (если render_boxed=True).
    """
    sel_by_low = {r["file_name"].lower(): r for r in selected}
    images_out: List[Dict[str, Any]] = []
    anns_out: List[Dict[str, Any]] = []
    ann_id = 1

    if export_mode == "existing_cvat" and cvat_template and cvat_template.get("images"):
        for tpl_img in cvat_template["images"]:
            img_id = int(tpl_img["id"])
            tw = int(tpl_img["width"])
            th = int(tpl_img["height"])
            tfn = str(tpl_img["file_name"])
            images_out.append(
                {
                    "id": img_id,
                    "width": tw,
                    "height": th,
                    "file_name": tfn,
                    "license": 0,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": 0,
                }
            )
            rec = sel_by_low.get(os.path.basename(tfn).lower())
            if not rec:
                continue
            ow, oh = int(rec["width"]), int(rec["height"])
            ang = int(rec.get("orientation_deg", 0))
            uw, uh = (oh, ow) if ang in (90, 270) else (ow, oh)
            for item in rec["kept_items"]:
                x1, y1, x2, y2 = _pick_box_for_target_size(item, ow, oh, uw, uh, tw, th)
                bw, bh = round(x2 - x1, 2), round(y2 - y1, 2)
                if bw < 2.0 or bh < 2.0:
                    continue
                anns_out.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "segmentation": [],
                        "area": round(bw * bh, 2),
                        "bbox": [round(x1, 2), round(y1, 2), bw, bh],
                        "iscrowd": 0,
                        "attributes": {
                            "text": item["text"],
                            "occluded": False,
                            "rotation": 0.0,
                        },
                    }
                )
                ann_id += 1
    else:
        # Режим new_task: только отобранные 250–300 лучших фото (ориентация выпрямленная,
        # а копии в selected_images/ сохраняются уже в выпрямленном виде под точные bbox!)
        sel_img_dir = os.path.join(output_dir, "selected_images")
        if copy_selected_images:
            if os.path.exists(sel_img_dir):
                shutil.rmtree(sel_img_dir)
            os.makedirs(sel_img_dir, exist_ok=True)

        boxed_dir = os.path.join(output_dir, "boxed_images")
        if render_boxed:
            os.makedirs(boxed_dir, exist_ok=True)

        for img_id, rec in enumerate(selected, start=1):
            ow, oh = int(rec["width"]), int(rec["height"])
            ang = int(rec.get("orientation_deg", 0))
            uw, uh = (oh, ow) if ang in (90, 270) else (ow, oh)
            fn = rec["file_name"]

            images_out.append(
                {
                    "id": img_id,
                    "width": uw,
                    "height": uh,
                    "file_name": fn,
                    "license": 0,
                    "flickr_url": "",
                    "coco_url": "",
                    "date_captured": 0,
                }
            )

            for item in rec["kept_items"]:
                x1, y1, x2, y2 = item["upright_box"]
                bw, bh = round(x2 - x1, 2), round(y2 - y1, 2)
                if bw < 2.0 or bh < 2.0:
                    continue
                anns_out.append(
                    {
                        "id": ann_id,
                        "image_id": img_id,
                        "category_id": 1,
                        "segmentation": [],
                        "area": round(bw * bh, 2),
                        "bbox": [round(x1, 2), round(y1, 2), bw, bh],
                        "iscrowd": 0,
                        "attributes": {
                            "text": item["text"],
                            "occluded": False,
                            "rotation": 0.0,
                        },
                    }
                )
                ann_id += 1

            src_path = os.path.join(input_dir, fn)
            if (copy_selected_images or render_boxed) and os.path.exists(src_path):
                with Image.open(src_path) as raw_im:
                    im = ImageOps.exif_transpose(raw_im.convert("RGB"))
                    if ang == 90:
                        im = im.transpose(Image.Transpose.ROTATE_90)
                    elif ang == 180:
                        im = im.transpose(Image.Transpose.ROTATE_180)
                    elif ang == 270:
                        im = im.transpose(Image.Transpose.ROTATE_270)
                    if copy_selected_images:
                        im.save(os.path.join(sel_img_dir, fn), quality=95)
                    if render_boxed:
                        vis = draw_word_boxes(
                            im,
                            rec["kept_items"],
                            rec["rejected_items"],
                            fn,
                            ang,
                            rec["page_score"],
                            draw_rejected=draw_rejected,
                        )
                        vis.save(os.path.join(boxed_dir, fn), quality=90)

    coco = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {
            "contributor": "",
            "date_created": "",
            "description": "Word-level precision auto-annotation (top-K filtered)",
            "url": "",
            "version": "1.0-words-precision",
            "year": "",
        },
        "categories": [{"id": 1, "name": "box", "supercategory": ""}],
        "images": images_out,
        "annotations": anns_out,
    }

    coco_path = os.path.join(output_dir, "instances_default.json")
    tmp_path = coco_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(coco, f, ensure_ascii=True, separators=(",", ":"))
    os.replace(tmp_path, coco_path)

    # Полный отчёт по всем фото для преподавателя и анализа
    report_path = os.path.join(output_dir, "selection_report.csv")
    fieldnames = [
        "rank",
        "selected",
        "selection_status",
        "file_name",
        "page_score",
        "photo_score",
        "ocr_score",
        "quality_tier",
        "sharpness_lap",
        "contrast_p95_p5",
        "orientation_deg",
        "raw_words_count",
        "kept_words_count",
        "keep_ratio",
        "mean_ocr_conf",
        "median_ocr_conf",
        "time_sec",
        "preview_kept_text",
    ]
    with open(report_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for ev in evaluated:
            writer.writerow({k: ev.get(k, "") for k in fieldnames})

    print(
        f"\nЭкспорт завершён: выбрано {len(selected)}/{len(evaluated)} фото | "
        f"пословных боксов в JSON: {len(anns_out)} | папка: {output_dir}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Основной цикл обработки одного изображения и CLI
# ---------------------------------------------------------------------------

def process_single_image(
    img_path: str,
    file_name: str,
    bundle,
    processor,
    trocr_model,
    det_conf: float,
    num_beams: int,
    batch_size: int,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with Image.open(img_path) as raw_im:
        orig_img = ImageOps.exif_transpose(raw_im.convert("RGB"))
    w0, h0 = orig_img.size

    # 1. Автоориентация страницы
    upright_img, angle = auto_orient_page(orig_img, bundle, processor, trocr_model)

    # 2. Оценка качества исходного фото (ДО усиления контраста, чтобы честно ранжировать исходники)
    quality_info = assess_scan_quality(upright_img)
    photo_metrics = compute_photo_quality(upright_img, quality_info)

    # 3. Усиление выцветшего скана для лучшего OCR
    work_img, enhanced = enhance_faded_page(upright_img, quality_info)
    uw, uh = work_img.size

    # 4. Пословная детекция (YOLOv8 + CRAFT) и сортировка в порядке чтения через cluster_words_into_lines
    word_boxes = detect_word_candidates(work_img, bundle, conf=det_conf)
    lines = cluster_words_into_lines(word_boxes, img_width=uw, img_height=uh) if word_boxes else []

    ordered_word_boxes: List[List[float]] = []
    for ln in lines:
        for wb in ln.get("word_boxes", []):
            if len(wb) >= 4:
                ordered_word_boxes.append([float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3])])

    # 5. Кроп каждого отдельного слова + пословный TrOCR с confidence
    crops = [
        preprocess_word_crop(crop_with_adaptive_padding(work_img, wb, x_ratio=0.06, y_ratio=0.10, min_pad=3))
        for wb in ordered_word_boxes
    ]
    ocr_pairs = recognize_words_with_conf(
        crops,
        processor=processor,
        trocr_model=trocr_model,
        batch_size=batch_size,
        max_length=48,
        num_beams=num_beams,
    )

    raw_items: List[Dict[str, Any]] = []
    for order_idx, (wb, (txt, o_conf)) in enumerate(zip(ordered_word_boxes, ocr_pairs), start=1):
        obox = inv_box_to_orig(wb, w0, h0, angle)
        if (obox[2] - obox[0]) < 2.0 or (obox[3] - obox[1]) < 2.0:
            continue
        raw_items.append(
            {
                "order_idx": order_idx,
                "upright_box": [round(v, 2) for v in wb],
                "orig_box": [round(v, 2) for v in obox],
                "text": txt,
                "ocr_conf": o_conf,
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "file_name": file_name,
        "width": int(w0),
        "height": int(h0),
        "orientation_deg": int(angle),
        "quality_tier": photo_metrics["tier"],
        "photo_score": photo_metrics["photo_score"],
        "sharpness_lap": photo_metrics["sharpness_lap"],
        "contrast_p95_p5": photo_metrics["contrast_p95_p5"],
        "gray_std": photo_metrics["gray_std"],
        "brightness_mean": photo_metrics["brightness_mean"],
        "enhanced": bool(enhanced),
        "time_sec": elapsed,
        "raw_items": raw_items,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Пословная авторазметка под Precision + отбор 250–300 лучших фото в CVAT COCO 1.0."
    )
    ap.add_argument("--input_dir", default=DEFAULT_INPUT_DIR)
    ap.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR)
    ap.add_argument("--cvat_template", default=DEFAULT_CVAT_TEMPLATE)
    ap.add_argument("--limit", type=int, default=0, help="Сколько фото прогнать (0 = все)")
    ap.add_argument("--top_k", type=int, default=280, help="Сколько лучших фото оставить в итоговом датасете (250–300)")
    ap.add_argument("--det_conf", type=float, default=0.45, help="Порог уверенности детектора слов (выше = чище Precision)")
    ap.add_argument("--ocr_conf", type=float, default=0.80, help="Порог уверенности TrOCR по слову [0..1] (для Precision)")
    ap.add_argument("--min_kept_words", type=int, default=15, help="Минимум уверенных слов, чтобы страница попала в отбор")
    ap.add_argument("--min_word_len", type=int, default=2, help="Минимальная длина слова (символов)")
    ap.add_argument("--max_box_width_ratio", type=float, default=0.36, help="Макс. ширина рамки слова относительно ширины листа")
    ap.add_argument("--max_box_height_ratio", type=float, default=0.14, help="Макс. высота рамки слова относительно высоты листа")
    ap.add_argument("--allow_degraded", action="store_true", help="Разрешить добор из degraded, если good меньше top_k")
    ap.add_argument("--num_beams", type=int, default=3, help="Beam search в TrOCR (>=2 нужен для точного sequences_scores)")
    ap.add_argument("--batch_size", type=int, default=TROCR_BATCH_SIZE)
    ap.add_argument("--export_mode", default="new_task", choices=["new_task", "existing_cvat"])
    ap.add_argument("--no_copy_images", action="store_true", help="Не копировать выбранные фото в selected_images/")
    ap.add_argument("--render_boxed", action="store_true", help="Сохранять визуализации с рамками и confidence в boxed_images/")
    ap.add_argument("--draw_rejected", action="store_true", help="Подсвечивать отсеянные слова красным на визуализациях")
    ap.add_argument("--reset", action="store_true", help="Очистить чекпоинт и начать с нуля")
    ap.add_argument("--rebuild_only", action="store_true", help="Без прогона GPU: перефильтровать и пересобрать датасет из checkpoint_words.jsonl")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, "checkpoint_words.jsonl")

    cvat_tpl = None
    if args.cvat_template and os.path.exists(args.cvat_template):
        with open(args.cvat_template, "r", encoding="utf-8") as f:
            cvat_tpl = json.load(f)

    if args.reset and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    records: List[Dict[str, Any]] = []
    done_names = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records.append(rec)
                done_names.add(rec["file_name"].lower())

    if not args.rebuild_only:
        local_map = {
            fn.lower(): fn
            for fn in os.listdir(args.input_dir)
            if os.path.isfile(os.path.join(args.input_dir, fn))
            and os.path.splitext(fn)[1].lower() in IMAGE_EXTS
        }

        if cvat_tpl and cvat_tpl.get("images"):
            all_files = [
                local_map[os.path.basename(im["file_name"]).lower()]
                for im in cvat_tpl["images"]
                if os.path.basename(im["file_name"]).lower() in local_map
            ]
        else:
            all_files = sorted(local_map.values(), key=lambda x: x.lower())

        target_files = all_files[: args.limit] if (args.limit and args.limit > 0) else all_files
        todo_files = [fn for fn in target_files if fn.lower() not in done_names]

        print(
            f"Всего фото: {len(all_files)} | Цель прогона: {len(target_files)} | "
            f"Уже в чекпоинте: {len(records)} | Осталось: {len(todo_files)}",
            flush=True,
        )

        if todo_files:
            # Грузим только сегментатор слов и базовый пословный TrOCR (без тяжёлых строчных моделей)
            print(f"Загрузка сегментатора слов и пословного TrOCR на {DEVICE}...", flush=True)
            bundle = load_segmenter(YOLO_MODEL_PATH, device=DEVICE)
            processor, trocr_model = _load_trocr_pair(TROCR_MODEL_PATH, target_device=DEVICE)
            print("Модели загружены.", flush=True)

            with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
                for idx, file_name in enumerate(todo_files, start=1):
                    img_path = os.path.join(args.input_dir, file_name)
                    rec = process_single_image(
                        img_path=img_path,
                        file_name=file_name,
                        bundle=bundle,
                        processor=processor,
                        trocr_model=trocr_model,
                        det_conf=args.det_conf,
                        num_beams=args.num_beams,
                        batch_size=args.batch_size,
                    )
                    records.append(rec)
                    ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    ckpt_f.flush()

                    confs = [it["ocr_conf"] for it in rec["raw_items"] if it["text"]]
                    m_conf = statistics.mean(confs) if confs else 0.0
                    hi_cnt = sum(1 for it in rec["raw_items"] if it["ocr_conf"] >= args.ocr_conf and it["text"])
                    print(
                        f"[{idx}/{len(todo_files)}] {file_name} | rot={rec['orientation_deg']}° | "
                        f"tier={rec['quality_tier']} (photo={rec['photo_score']:.2f}) | "
                        f"words={len(rec['raw_items'])} (conf>={args.ocr_conf}: {hi_cnt}, mean={m_conf:.2f}) | "
                        f"{rec['time_sec']:.2f}s",
                        flush=True,
                    )

    if not records:
        print("Нет данных в чекпоинте — нечего экспортировать.")
        return

    # 1. Печатаем и сохраняем таблицу подбора порога уверенности
    save_threshold_sweep(
        records=records,
        output_dir=args.output_dir,
        top_k=args.top_k,
        min_kept_words=args.min_kept_words,
        min_word_len=args.min_word_len,
        allow_degraded=args.allow_degraded,
        max_box_width_ratio=args.max_box_width_ratio,
        max_box_height_ratio=args.max_box_height_ratio,
    )

    # 2. Финальный отбор топ-K и экспорт CVAT COCO 1.0
    selected, evaluated = score_and_select_pages(
        records=records,
        top_k=args.top_k,
        min_ocr_conf=args.ocr_conf,
        min_kept_words=args.min_kept_words,
        min_word_len=args.min_word_len,
        allow_degraded=args.allow_degraded,
        max_box_width_ratio=args.max_box_width_ratio,
        max_box_height_ratio=args.max_box_height_ratio,
    )

    export_dataset(
        selected=selected,
        evaluated=evaluated,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        export_mode=args.export_mode,
        cvat_template=cvat_tpl,
        copy_selected_images=not args.no_copy_images,
        render_boxed=args.render_boxed,
        draw_rejected=args.draw_rejected,
    )


if __name__ == "__main__":
    main()