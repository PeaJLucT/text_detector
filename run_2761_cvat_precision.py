from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import platform
import re
import shutil
import statistics
import subprocess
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
    "cvat_export_2761_precision",
)

VALID_SINGLE_CHAR_WORDS = {"а", "в", "и", "к", "о", "с", "у", "я", "А", "В", "И", "К", "О", "С", "У", "Я"}
ALNUM_RE = re.compile(r"[а-яА-ЯёЁ0-9]")
ONLY_PUNCT_RE = re.compile(r"^[\s\.,\-\!\?\:\;\(\)«»\"№%/]+$")


def clear_vram(aggressive: bool = False) -> None:
    if aggressive:
        gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass


def collect_images(input_dir: str, recursive: bool = False) -> List[Tuple[str, str]]:
    items: List[Tuple[str, str]] = []
    if recursive:
        for root, _, files in os.walk(input_dir):
            for fn in files:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    abs_p = os.path.join(root, fn)
                    rel_k = os.path.relpath(abs_p, input_dir).replace("\\", "/")
                    items.append((rel_k, abs_p))
    else:
        for fn in os.listdir(input_dir):
            abs_p = os.path.join(input_dir, fn)
            if os.path.isfile(abs_p) and os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                items.append((fn, abs_p))
    items.sort(key=lambda x: x[0].lower())
    return items


def flat_name(rel_key: str) -> str:
    return rel_key.replace("/", "__").replace("\\", "__")


def inv_box_to_orig(box: Sequence[float], w0: int, h0: int, angle: int) -> List[float]:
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
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def compute_photo_quality(img: Image.Image, quality_info: Dict[str, Any]) -> Dict[str, Any]:
    w, h = img.size
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    max_side = max(w, h)
    if max_side > 1200:
        scale = 1200.0 / max_side
        gray_norm = cv2.resize(
            gray,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
    else:
        gray_norm = gray

    lap_var = float(cv2.Laplacian(gray_norm, cv2.CV_64F).var())
    p5, p95 = np.percentile(gray_norm, (5, 95))
    contrast_span = float(p95 - p5)
    mean_val = float(np.mean(gray_norm))

    tier = str(quality_info.get("tier", "unknown")).lower()
    tier_score = {"good": 1.0, "degraded": 0.45, "unreadable": 0.0}.get(tier, 0.65)
    sharp_score = min(1.0, math.log1p(max(0.0, lap_var)) / math.log1p(450.0))
    contrast_score = min(1.0, contrast_span / 130.0)
    res_score = min(1.0, min(w, h) / 1400.0)
    exposure_score = (
        1.0
        if 70.0 <= mean_val <= 230.0
        else max(0.2, 1.0 - min(abs(mean_val - 70.0), abs(mean_val - 230.0)) / 90.0)
    )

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
        "brightness_mean": round(mean_val, 2),
    }


def recognize_words_with_conf(
    crops: Sequence[Image.Image],
    processor,
    trocr_model,
    device: str,
    batch_size: int = 4,
    max_length: int = 40,
    num_beams: int = 1,
) -> List[Tuple[str, float]]:
    """
    Распознаёт слова малыми батчами и возвращает (text, ocr_conf in [0..1]).
    num_beams=1 экономит VRAM на RTX 2050 (4 ГБ) и считает точный геометрический prob по токенам.
    """
    if not crops:
        return []

    model_dtype = next(trocr_model.parameters()).dtype
    tokenizer = processor.tokenizer
    special_ids = set(tokenizer.all_special_ids or [])
    results: List[Tuple[str, float]] = []

    for start in range(0, len(crops), batch_size):
        batch_crops = crops[start : start + batch_size]
        enc = processor(batch_crops, return_tensors="pt")
        pixel_values = enc.pixel_values.to(device=device, dtype=model_dtype)

        gen_kwargs = dict(
            max_length=max_length,
            num_beams=num_beams,
            length_penalty=1.0,
            early_stopping=True,
            return_dict_in_generate=True,
            output_scores=True,
        )

        with torch.no_grad():
            if device.startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    gen_out = trocr_model.generate(pixel_values, **gen_kwargs)
            else:
                gen_out = trocr_model.generate(pixel_values, **gen_kwargs)

        sequences = gen_out.sequences
        batch_texts = processor.batch_decode(sequences, skip_special_tokens=True)

        confs: List[float] = []
        seq_scores = getattr(gen_out, "sequences_scores", None)
        if seq_scores is not None and len(seq_scores) == len(batch_texts):
            for s in seq_scores.detach().float().cpu().tolist():
                confs.append(0.0 if (math.isnan(s) or math.isinf(s)) else max(0.0, min(1.0, math.exp(s))))
        else:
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
                confs.append(
                    max(0.0, min(1.0, math.exp(sum(log_probs) / len(log_probs)))) if log_probs else 0.0
                )

        for raw_text, conf_val in zip(batch_texts, confs):
            cleaned = _CLEAN_TEXT_RE.sub("", raw_text)
            cleaned = " ".join(cleaned.split()).strip()
            if not cleaned or ONLY_PUNCT_RE.match(cleaned):
                results.append(("", 0.0))
            else:
                results.append((cleaned, round(float(conf_val), 4)))

        del pixel_values, gen_out, sequences, enc
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    return results


def process_image_low_vram(
    abs_path: str,
    rel_key: str,
    bundle,
    processor,
    trocr_model,
    device: str,
    det_conf: float,
    num_beams: int,
    batch_size: int,
    max_det_side: int = 2600,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    with Image.open(abs_path) as raw_im:
        orig_img = ImageOps.exif_transpose(raw_im.convert("RGB"))
    w0, h0 = orig_img.size

    upright_img, angle = auto_orient_page(orig_img, bundle, processor, trocr_model)
    quality_info = assess_scan_quality(upright_img)
    photo_metrics = compute_photo_quality(upright_img, quality_info)
    work_img, enhanced = enhance_faded_page(upright_img, quality_info)

    # Ограничиваем сверхтяжёлые сканы при сегментации/кропе, чтобы не раздувать VRAM на 4 ГБ карте
    det_w, det_h = work_img.size
    scale_to_orig = 1.0
    if max(det_w, det_h) > max_det_side:
        scale = max_det_side / float(max(det_w, det_h))
        nw, nh = max(1, int(round(det_w * scale))), max(1, int(round(det_h * scale)))
        det_img = work_img.resize((nw, nh), Image.Resampling.BILINEAR)
        scale_to_orig = det_w / float(nw)
    else:
        det_img = work_img

    dw, dh = det_img.size
    word_boxes = detect_word_candidates(det_img, bundle, conf=det_conf)
    lines = cluster_words_into_lines(word_boxes, img_width=dw, img_height=dh) if word_boxes else []

    ordered_det_boxes: List[List[float]] = []
    for ln in lines:
        for wb in ln.get("word_boxes", []):
            if len(wb) >= 4:
                ordered_det_boxes.append([float(wb[0]), float(wb[1]), float(wb[2]), float(wb[3])])

    crops = [
        preprocess_word_crop(crop_with_adaptive_padding(det_img, wb, x_ratio=0.06, y_ratio=0.10, min_pad=3))
        for wb in ordered_det_boxes
    ]
    ocr_pairs = recognize_words_with_conf(
        crops,
        processor=processor,
        trocr_model=trocr_model,
        device=device,
        batch_size=batch_size,
        max_length=40,
        num_beams=num_beams,
    )

    raw_items: List[Dict[str, Any]] = []
    uw, uh = work_img.size
    for order_idx, (dwb, (txt, o_conf)) in enumerate(zip(ordered_det_boxes, ocr_pairs), start=1):
        uwb = [
            max(0.0, min(float(uw), dwb[0] * scale_to_orig)),
            max(0.0, min(float(uh), dwb[1] * scale_to_orig)),
            max(0.0, min(float(uw), dwb[2] * scale_to_orig)),
            max(0.0, min(float(uh), dwb[3] * scale_to_orig)),
        ]
        obox = inv_box_to_orig(uwb, w0, h0, angle)
        if (obox[2] - obox[0]) < 2.0 or (obox[3] - obox[1]) < 2.0:
            continue
        raw_items.append(
            {
                "order_idx": order_idx,
                "upright_box": [round(v, 2) for v in uwb],
                "orig_box": [round(v, 2) for v in obox],
                "text": txt,
                "ocr_conf": o_conf,
            }
        )

    heavy = len(crops) > 150 or max(w0, h0) > 3500
    del crops, det_img, work_img, upright_img, orig_img
    clear_vram(aggressive=heavy)

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "rel_key": rel_key,
        "file_name": flat_name(rel_key),
        "width": int(w0),
        "height": int(h0),
        "orientation_deg": int(angle),
        "quality_tier": photo_metrics["tier"],
        "photo_score": photo_metrics["photo_score"],
        "sharpness_lap": photo_metrics["sharpness_lap"],
        "contrast_p95_p5": photo_metrics["contrast_p95_p5"],
        "brightness_mean": photo_metrics["brightness_mean"],
        "enhanced": bool(enhanced),
        "time_sec": elapsed,
        "raw_items": raw_items,
    }


def is_clean_word(text: str, ocr_conf: float, min_conf: float, min_word_len: int) -> Tuple[bool, str]:
    t = text.strip()
    if not t or ONLY_PUNCT_RE.match(t) or not ALNUM_RE.search(t):
        return False, "punct_or_empty"

    core = re.sub(r"^[\.,\-\!\?\:\;\(\)«»\" ]+|[\.,\-\!\?\:\;\(\)«»\" ]+$", "", t)
    if not core:
        return False, "punct_or_empty"

    if len(core) == 1:
        if core in VALID_SINGLE_CHAR_WORDS and ocr_conf >= max(min_conf, 0.92):
            return True, "ok"
        return False, "too_short"

    if len(core) < min_word_len:
        return False, "too_short"
    if re.search(r"(.)\1{3,}", core):
        return False, "repeat_noise"
    if len(core.split()) > 2:
        return False, "multi_word_blob"
    if ocr_conf < min_conf:
        return False, "low_conf"
    return True, "ok"


def filter_page_words(
    raw_items: List[Dict[str, Any]],
    upright_w: int,
    upright_h: int,
    min_ocr_conf: float,
    min_word_len: int = 2,
    max_box_width_ratio: float = 0.34,
    max_box_height_ratio: float = 0.13,
    nms_iou_thresh: float = 0.55,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if not raw_items:
        return [], []

    heights = [
        max(1.0, it["upright_box"][3] - it["upright_box"][1])
        for it in raw_items
        if (it["upright_box"][2] - it["upright_box"][0]) >= 4.0
    ]
    med_h = statistics.median(heights) if heights else 40.0
    max_h = min(max(med_h * 2.6, upright_h * 0.04), upright_h * max_box_height_ratio)
    max_w = upright_w * max_box_width_ratio
    max_area = upright_w * upright_h * 0.05

    kept_pre: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for it in raw_items:
        x1, y1, x2, y2 = it["upright_box"]
        bw, bh = x2 - x1, y2 - y1
        if bw < 6.0 or bh < 6.0:
            rejected.append({**it, "reason": "tiny_box"})
        elif bw > max_w or bh > max_h or (bw * bh) > max_area:
            rejected.append({**it, "reason": "oversized_box"})
        elif (bh / max(1.0, bw)) > 3.5:
            rejected.append({**it, "reason": "vertical_artifact"})
        else:
            ok, reason = is_clean_word(str(it.get("text", "")), float(it.get("ocr_conf", 0.0)), min_ocr_conf, min_word_len)
            if ok:
                kept_pre.append({**it, "reason": "ok"})
            else:
                rejected.append({**it, "reason": reason})

    kept_pre.sort(key=lambda x: float(x.get("ocr_conf", 0.0)), reverse=True)
    kept: List[Dict[str, Any]] = []
    for cand in kept_pre:
        if any(box_iou(cand["upright_box"], k["upright_box"]) >= nms_iou_thresh for k in kept):
            rejected.append({**cand, "reason": "nms_duplicate"})
        else:
            kept.append(cand)

    kept.sort(key=lambda x: int(x.get("order_idx", 0)))
    return kept, rejected


def select_best_pages(
    records: List[Dict[str, Any]],
    top_k: int,
    min_ocr_conf: float,
    min_kept_words: int,
    min_word_len: int,
    allow_degraded: bool,
    max_box_width_ratio: float,
    max_box_height_ratio: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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

        raw_cnt = len(rec.get("raw_items", []))
        kept_cnt = len(kept)
        confs = [float(x["ocr_conf"]) for x in kept]
        mean_conf = statistics.mean(confs) if confs else 0.0
        keep_ratio = (kept_cnt / raw_cnt) if raw_cnt > 0 else 0.0
        volume_factor = min(1.0, kept_cnt / 70.0)

        ocr_score = 0.55 * mean_conf + 0.25 * keep_ratio + 0.20 * volume_factor
        photo_score = float(rec.get("photo_score", 0.5))
        tier = str(rec.get("quality_tier", "unknown")).lower()
        page_score = 0.40 * photo_score + 0.60 * ocr_score

        reject_reason = ""
        if tier in ("unreadable", "error"):
            reject_reason = "unreadable_scan"
        elif (not allow_degraded) and tier == "degraded":
            reject_reason = "degraded_scan"
        elif kept_cnt < min_kept_words:
            reject_reason = f"too_few_words(<{min_kept_words})"

        ev = dict(rec)
        ev["kept_items"] = kept
        ev["rejected_items"] = rejected
        ev["raw_words_count"] = raw_cnt
        ev["kept_words_count"] = kept_cnt
        ev["keep_ratio"] = round(keep_ratio, 4)
        ev["mean_ocr_conf"] = round(mean_conf, 4)
        ev["ocr_score"] = round(ocr_score, 4)
        ev["page_score"] = round(page_score, 4)
        ev["eligible"] = reject_reason == ""
        ev["selection_status"] = "pending" if ev["eligible"] else f"filtered:{reject_reason}"
        ev["preview_text"] = " ".join(x["text"] for x in kept)[:180]
        evaluated.append(ev)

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
    thresholds = [0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.93]
    rows = []
    print("\n--- Сводка по порогам уверенности TrOCR (Precision) ---")
    print(f"{'ocr_conf':>8} | {'eligible':>8} | {'selected':>8} | {'boxes':>7} | {'words/pg':>8} | {'mean_conf':>9}")
    for th in thresholds:
        sel, ev = select_best_pages(
            records,
            top_k=top_k,
            min_ocr_conf=th,
            min_kept_words=min_kept_words,
            min_word_len=min_word_len,
            allow_degraded=allow_degraded,
            max_box_width_ratio=max_box_width_ratio,
            max_box_height_ratio=max_box_height_ratio,
        )
        elig = sum(1 for r in ev if r["eligible"])
        tot_w = sum(r["kept_words_count"] for r in sel)
        avg_w = (tot_w / len(sel)) if sel else 0.0
        all_c = [float(it["ocr_conf"]) for r in sel for it in r["kept_items"]]
        m_c = statistics.mean(all_c) if all_c else 0.0
        rows.append(
            {
                "ocr_conf": th,
                "eligible_pages": elig,
                "selected_pages": len(sel),
                "total_boxes": tot_w,
                "avg_words_per_page": round(avg_w, 1),
                "mean_ocr_conf": round(m_c, 4),
            }
        )
        print(f"{th:8.2f} | {elig:8d} | {len(sel):8d} | {tot_w:7d} | {avg_w:8.1f} | {m_c:9.4f}")

    with open(os.path.join(output_dir, "threshold_sweep.csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (r"C:\Windows\Fonts\arialbd.ttf", r"C:\Windows\Fonts\arial.ttf"):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def draw_preview(
    upright_img: Image.Image,
    kept_items: List[Dict[str, Any]],
    rejected_items: List[Dict[str, Any]],
    file_name: str,
    page_score: float,
    draw_rejected: bool = True,
) -> Image.Image:
    vis = upright_img.copy()
    draw = ImageDraw.Draw(vis)
    lw = max(2, vis.width // 800)
    font = _load_font(max(13, vis.width // 130))
    header_font = _load_font(max(18, vis.width // 80))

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
        tx = max(0, int(x1))
        ty = max(0, int(y1) - th - 4)
        draw.rectangle([tx, ty, tx + tw + 4, ty + th + 4], fill=(22, 163, 74))
        draw.text((tx + 2, ty + 2), tag, fill=(255, 255, 255), font=font)

    mean_c = statistics.mean([float(x["ocr_conf"]) for x in kept_items]) if kept_items else 0.0
    header = f"{file_name} | kept:{len(kept_items)} | conf:{mean_c:.2f} | score:{page_score:.3f}"
    hb = draw.textbbox((0, 0), header, font=header_font)
    draw.rectangle([10, 10, 26 + (hb[2] - hb[0]), 24 + (hb[3] - hb[1])], fill=(24, 24, 27))
    draw.text((18, 16), header, fill=(255, 255, 255), font=header_font)
    return vis


def export_cvat_coco(
    selected: List[Dict[str, Any]],
    evaluated: List[Dict[str, Any]],
    file_map: Dict[str, str],
    output_dir: str,
    copy_images: bool = True,
    boxed_sample: int = 30,
    draw_rejected: bool = True,
) -> None:
    sel_dir = os.path.join(output_dir, "selected_images")
    if copy_images:
        if os.path.exists(sel_dir):
            shutil.rmtree(sel_dir)
        os.makedirs(sel_dir, exist_ok=True)

    boxed_dir = os.path.join(output_dir, "boxed_preview")
    if boxed_sample != 0:
        if os.path.exists(boxed_dir):
            shutil.rmtree(boxed_dir)
        os.makedirs(boxed_dir, exist_ok=True)

    render_idx = set()
    if boxed_sample < 0 or boxed_sample >= len(selected):
        render_idx = set(range(len(selected)))
    elif boxed_sample > 0:
        half = boxed_sample // 2
        render_idx.update(range(min(half, len(selected))))
        render_idx.update(range(max(0, len(selected) - (boxed_sample - half)), len(selected)))

    images_out: List[Dict[str, Any]] = []
    anns_out: List[Dict[str, Any]] = []
    ann_id = 1

    for i_sel, rec in enumerate(selected):
        img_id = i_sel + 1
        ow, oh = int(rec["width"]), int(rec["height"])
        ang = int(rec.get("orientation_deg", 0))
        uw, uh = (oh, ow) if ang in (90, 270) else (ow, oh)
        fn = rec["file_name"]
        rk = rec.get("rel_key", fn)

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

        src_path = file_map.get(rk)
        if (copy_images or (i_sel in render_idx)) and src_path and os.path.exists(src_path):
            with Image.open(src_path) as raw_im:
                im = ImageOps.exif_transpose(raw_im.convert("RGB"))
                if ang == 90:
                    im = im.transpose(Image.Transpose.ROTATE_90)
                elif ang == 180:
                    im = im.transpose(Image.Transpose.ROTATE_180)
                elif ang == 270:
                    im = im.transpose(Image.Transpose.ROTATE_270)
                if copy_images:
                    im.save(os.path.join(sel_dir, fn), quality=95)
                if i_sel in render_idx:
                    vis = draw_preview(
                        im,
                        rec["kept_items"],
                        rec["rejected_items"],
                        fn,
                        rec["page_score"],
                        draw_rejected=draw_rejected,
                    )
                    vis.save(os.path.join(boxed_dir, f"top{rec['rank']:03d}_{fn}"), quality=88)

    coco = {
        "licenses": [{"name": "", "id": 0, "url": ""}],
        "info": {
            "contributor": "",
            "date_created": "",
            "description": "CVAT COCO 1.0 auto-annotation (precision word filter, top-K selected)",
            "url": "",
            "version": "1.0",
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

    report_path = os.path.join(output_dir, "selection_report.csv")
    fields = [
        "rank",
        "selected",
        "selection_status",
        "rel_key",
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
        "time_sec",
        "preview_text",
    ]
    with open(report_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ev in evaluated:
            writer.writerow({k: ev.get(k, "") for k in fields})

    print(
        f"\nCVAT COCO готов: {len(selected)} фото | {len(anns_out)} аннотаций | папка: {output_dir}",
        flush=True,
    )


def trigger_shutdown(delay_sec: int = 30) -> None:
    print(f"\nПрогон завершён. Компьютер выключится через {delay_sec} сек (Ctrl+C чтобы отменить)...", flush=True)
    time.sleep(delay_sec)
    sys_name = platform.system().lower()
    if "windows" in sys_name:
        subprocess.run(["shutdown", "/s", "/t", "5", "/f"], check=False)
    elif "linux" in sys_name:
        if shutil.which("systemctl"):
            subprocess.run(["systemctl", "poweroff"], check=False)
        else:
            subprocess.run(["shutdown", "-h", "now"], check=False)
    elif "darwin" in sys_name:
        subprocess.run(["shutdown", "-h", "+1"], check=False)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Прогон датасета (2761 фото) на 4 ГБ VRAM с выгрузкой в CVAT COCO 1.0 и отбором 250–300 лучших фото."
    )
    ap.add_argument("--input_dir", default=DEFAULT_INPUT_DIR, help="Папка с 2761 изображением")
    ap.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR, help="Папка результатов")
    ap.add_argument("--recursive", action="store_true", help="Искать изображения во вложенных папках")
    ap.add_argument("--limit", type=int, default=0, help="Макс. число фото для прогона (0 = все найденные)")
    ap.add_argument("--top_k", type=int, default=280, help="Сколько лучших фото выбрать (рекомендуется 250–300)")
    ap.add_argument("--det_conf", type=float, default=0.45, help="Порог детектора слов")
    ap.add_argument("--ocr_conf", type=float, default=0.85, help="Порог уверенности TrOCR по слову [0..1] для Precision")
    ap.add_argument("--min_kept_words", type=int, default=15, help="Минимум уверенных слов на странице")
    ap.add_argument("--min_word_len", type=int, default=2, help="Минимальная длина слова")
    ap.add_argument("--max_box_width_ratio", type=float, default=0.34)
    ap.add_argument("--max_box_height_ratio", type=float, default=0.13)
    ap.add_argument("--allow_degraded", action="store_true", help="Разрешить добор из degraded, если good не хватает до top_k")
    ap.add_argument("--num_beams", type=int, default=1, help="1 = минимум VRAM на 4 ГБ карте; 2 = чуть выше точность")
    ap.add_argument("--batch_size", type=int, default=4, help="Размер батча TrOCR (для 4 ГБ VRAM оптимально 4)")
    ap.add_argument("--max_det_side", type=int, default=2600, help="Макс. сторона кадра при детекции/OCR (экономит VRAM)")
    ap.add_argument("--no_copy_images", action="store_true", help="Не копировать выбранные фото в selected_images/")
    ap.add_argument("--boxed_sample", type=int, default=30, help="Сколько превью с рамками сохранить (0 = не тратить время)")
    ap.add_argument("--no_draw_rejected", action="store_true")
    ap.add_argument("--reset", action="store_true", help="Начать чекпоинт с нуля")
    ap.add_argument("--rebuild_only", action="store_true", help="Пересобрать CVAT COCO из готового чекпоинта без GPU")
    ap.add_argument("--shutdown", action="store_true", help="Выключить компьютер после успешного завершения")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    ckpt_path = os.path.join(args.output_dir, "checkpoint_2761.jsonl")
    err_path = os.path.join(args.output_dir, "errors.log")

    if args.reset and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    all_files = collect_images(args.input_dir, recursive=args.recursive)
    file_map = {rk: apath for rk, apath in all_files}
    print(f"Найдено изображений: {len(all_files)} в {args.input_dir}", flush=True)

    records: List[Dict[str, Any]] = []
    done_keys = set()
    if os.path.exists(ckpt_path):
        with open(ckpt_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                records.append(rec)
                done_keys.add(rec.get("rel_key", rec["file_name"]))

    completed_cleanly = True

    if not args.rebuild_only:
        target_files = all_files[: args.limit] if (args.limit and args.limit > 0) else all_files
        todo_files = [(rk, ap) for rk, ap in target_files if rk not in done_keys]

        print(
            f"Цель прогона: {len(target_files)} | Уже в чекпоинте: {len(records)} | Осталось: {len(todo_files)}",
            flush=True,
        )

        if todo_files:
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            print(f"Загрузка моделей (только сегментатор слов + TrOCR) на {device}, batch_size={args.batch_size}, beams={args.num_beams}...", flush=True)
            bundle = load_segmenter(YOLO_MODEL_PATH, device=device)
            processor, trocr_model = _load_trocr_pair(TROCR_MODEL_PATH, target_device=device)
            clear_vram(aggressive=True)
            print("Модели загружены. Старт обработки...", flush=True)

            t_start = time.perf_counter()
            try:
                with open(ckpt_path, "a", encoding="utf-8") as ckpt_f:
                    for idx, (rk, abs_p) in enumerate(todo_files, start=1):
                        try:
                            rec = process_image_low_vram(
                                abs_path=abs_p,
                                rel_key=rk,
                                bundle=bundle,
                                processor=processor,
                                trocr_model=trocr_model,
                                device=device,
                                det_conf=args.det_conf,
                                num_beams=args.num_beams,
                                batch_size=args.batch_size,
                                max_det_side=args.max_det_side,
                            )
                            records.append(rec)
                            ckpt_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            ckpt_f.flush()

                            if idx % 20 == 0:
                                clear_vram(aggressive=True)

                            elapsed = time.perf_counter() - t_start
                            eta_h = ((elapsed / idx) * (len(todo_files) - idx)) / 3600.0
                            confs = [it["ocr_conf"] for it in rec["raw_items"] if it["text"]]
                            m_c = statistics.mean(confs) if confs else 0.0
                            hi = sum(1 for it in rec["raw_items"] if it["text"] and it["ocr_conf"] >= args.ocr_conf)
                            print(
                                f"[{idx}/{len(todo_files)}] {rk} | tier={rec['quality_tier']} (p={rec['photo_score']:.2f}) | "
                                f"words={len(rec['raw_items'])} (>={args.ocr_conf}: {hi}, mean={m_c:.2f}) | "
                                f"{rec['time_sec']:.1f}s | ETA ~{eta_h:.1f} ч",
                                flush=True,
                            )
                        except torch.cuda.OutOfMemoryError as oom_exc:
                            clear_vram(aggressive=True)
                            with open(err_path, "a", encoding="utf-8") as ef:
                                ef.write(f"{rk}\tCUDA_OOM: {oom_exc}\n")
                            print(f"[CUDA OOM] {rk}: память очищена, кадр пропущен", flush=True)
                        except Exception as exc:
                            with open(err_path, "a", encoding="utf-8") as ef:
                                ef.write(f"{rk}\t{exc}\n")
                            print(f"[ОШИБКА] {rk}: {exc} (пропущено)", flush=True)
            except KeyboardInterrupt:
                completed_cleanly = False
                print("\nОстановлено пользователем. Прогресс сохранён в checkpoint_2761.jsonl.", flush=True)

    if not records:
        print("Нет записей в чекпоинте для сборки CVAT COCO.")
        return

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

    selected, evaluated = select_best_pages(
        records=records,
        top_k=args.top_k,
        min_ocr_conf=args.ocr_conf,
        min_kept_words=args.min_kept_words,
        min_word_len=args.min_word_len,
        allow_degraded=args.allow_degraded,
        max_box_width_ratio=args.max_box_width_ratio,
        max_box_height_ratio=args.max_box_height_ratio,
    )

    export_cvat_coco(
        selected=selected,
        evaluated=evaluated,
        file_map=file_map,
        output_dir=args.output_dir,
        copy_images=not args.no_copy_images,
        boxed_sample=args.boxed_sample,
        draw_rejected=not args.no_draw_rejected,
    )

    if args.shutdown and completed_cleanly:
        trigger_shutdown(delay_sec=30)


if __name__ == "__main__":
    main()
