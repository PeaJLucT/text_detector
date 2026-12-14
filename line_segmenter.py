from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import easyocr
import numpy as np
from PIL import Image, ImageOps
import torch
from ultralytics import YOLO

from scan_quality import assess_scan_quality, enhance_faded_page

_RU_COMMON_WORDS = {
    "в", "и", "на", "не", "что", "с", "по", "к", "а", "из", "за", "от", "до", "о", "у", "то", "же", "бы", "но", "как",
    "он", "она", "они", "мы", "вы", "я", "его", "ее", "их", "мне", "нам", "вам", "все", "так", "для", "при", "или",
    "год", "года", "году", "лет", "руб", "рублей", "коп", "тов", "село", "села", "дер", "деревни", "района", "округа",
    "области", "газеты", "газета", "редакцию", "крестьян", "крестьянской", "крестьянская", "прошу", "совета",
    "с/с", "сельсовета", "было", "был", "была", "были", "есть", "нет", "только", "еще", "уже", "это", "этого", "этом",
    "который", "которая", "которые", "которых", "между", "после", "через", "под", "над", "перед", "без", "около",
}
_COMMON_ENDINGS = (
    "ого", "его", "ому", "ему", "ских", "ский", "ской", "ское", "ская",
    "ова", "ева", "ина", "ение", "ание", "ость", "ать", "ять", "ить", "еть",
    "али", "или", "ели", "вши", "тся", "ться", "ами", "ями",
)
_BAD_CLUSTERS_RE = re.compile(
    r"(?:[жшчщц][яюыэ]|[аоуэыиеяюё][ъ]|^[ъьы]|[а-яё][А-ЯЁ]|[бвгджзклмнпрстфхцчшщ]{5,})"
)


@dataclass
class DetectorBundle:
    """Хранит предзагруженные модели сегментации текста."""

    yolo_model: Optional[YOLO]
    craft_reader: Optional[easyocr.Reader]
    device: str = "cpu"


def load_segmenter(yolo_path: str, device: str = "cpu") -> DetectorBundle:
    """Один раз загружает YOLOv8 и CRAFT-детектор из EasyOCR."""
    use_gpu = str(device).startswith("cuda")
    yolo_model: Optional[YOLO] = None
    if yolo_path:
        yolo_model = YOLO(yolo_path, task="detect")
        try:
            yolo_model.to(device)
        except Exception:
            pass

    craft_reader = easyocr.Reader(
        ["ru"],
        recognizer=False,
        gpu=use_gpu,
        verbose=False,
    )
    return DetectorBundle(yolo_model=yolo_model, craft_reader=craft_reader, device=device)


def _clamp_box(box: Sequence[float], width: int, height: int) -> Optional[List[float]]:
    x1 = max(0.0, min(float(width), float(box[0])))
    y1 = max(0.0, min(float(height), float(box[1])))
    x2 = max(0.0, min(float(width), float(box[2])))
    y2 = max(0.0, min(float(height), float(box[3])))
    if (x2 - x1) < 5.0 or (y2 - y1) < 6.0:
        return None
    return [x1, y1, x2, y2]


def _box_area(box: Sequence[float]) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _box_iou_and_containment(box_a: Sequence[float], box_b: Sequence[float]) -> Tuple[float, float, float]:
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0, 0.0
    area_a = _box_area(box_a)
    area_b = _box_area(box_b)
    union = area_a + area_b - inter
    iou = inter / union if union > 0.0 else 0.0
    contain_a = inter / area_a if area_a > 0.0 else 0.0
    contain_b = inter / area_b if area_b > 0.0 else 0.0
    return iou, contain_a, contain_b


def _filter_border_noise(gray_full: np.ndarray, boxes: Sequence[Sequence[float]]) -> List[List[float]]:
    """Отбрасывает узкие тёмные рамки сканера по краям листа."""
    img_h, img_w = gray_full.shape
    kept: List[List[float]] = []
    for box in boxes:
        clamped = _clamp_box(box, img_w, img_h)
        if clamped is None:
            continue
        x1, y1, x2, y2 = clamped
        near_edge = (
            x1 < 0.015 * img_w
            or y1 < 0.015 * img_h
            or x2 > 0.985 * img_w
            or y2 > 0.985 * img_h
        )
        if near_edge:
            crop = gray_full[int(y1) : max(int(y1) + 1, int(y2)), int(x1) : max(int(x1) + 1, int(x2))]
            if crop.size > 0 and float(crop.mean()) < 45.0:
                continue
        kept.append(clamped)
    return kept


def split_wide_word_boxes(
    orig_img: Image.Image,
    boxes: Sequence[Sequence[float]],
    aspect_thresh: float = 6.5,
) -> List[List[float]]:
    """Делит аномально широкие боксы по минимумам вертикальной проекции чернил."""
    if not boxes:
        return []

    gray_full = np.array(orig_img.convert("L"))
    img_h, img_w = gray_full.shape
    result: List[List[float]] = []

    for box in boxes:
        clamped = _clamp_box(box, img_w, img_h)
        if clamped is None:
            continue
        x1, y1, x2, y2 = clamped
        bw = x2 - x1
        bh = max(1.0, y2 - y1)

        if bw / bh <= aspect_thresh or bw < 36:
            result.append(clamped)
            continue

        xi1, yi1, xi2, yi2 = int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))
        crop = gray_full[yi1:yi2, xi1:xi2]
        if crop.size == 0 or crop.shape[1] < 24:
            result.append(clamped)
            continue

        inv = 255 - crop
        _, binary = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        proj = (binary > 0).sum(axis=0).astype(np.float32)
        if proj.max() <= 0:
            result.append(clamped)
            continue

        k = max(3, int(round(bh * 0.12)) | 1)
        kernel = np.ones(k, dtype=np.float32) / k
        smooth = np.convolve(proj, kernel, mode="same")

        low_thresh = max(1.0, float(smooth.max()) * 0.04)
        is_valley = smooth <= low_thresh

        min_valley_w = max(4, int(round(bh * 0.30)))
        min_seg_w = max(10, int(round(bh * 0.45)))

        split_points: List[int] = []
        in_valley = False
        v_start = 0
        for idx, val in enumerate(is_valley):
            if val and not in_valley:
                in_valley = True
                v_start = idx
            elif not val and in_valley:
                in_valley = False
                v_end = idx
                if (v_end - v_start) >= min_valley_w:
                    mid = (v_start + v_end) // 2
                    if mid >= min_seg_w and (crop.shape[1] - mid) >= min_seg_w:
                        split_points.append(mid)

        if not split_points:
            result.append(clamped)
            continue

        boundaries = [0] + split_points + [crop.shape[1]]
        accepted_parts: List[List[float]] = []
        prev_cut = 0
        for cut in boundaries[1:]:
            if (cut - prev_cut) >= min_seg_w:
                accepted_parts.append([x1 + prev_cut, y1, x1 + cut, y2])
                prev_cut = cut

        if not accepted_parts:
            result.append(clamped)
        else:
            accepted_parts[-1][2] = x2
            result.extend(accepted_parts)

    return result


def _deduplicate_yolo_boxes(
    boxes_with_conf: Sequence[Tuple[List[float], float]],
    width: int,
    height: int,
) -> List[List[float]]:
    valid: List[Tuple[List[float], float]] = []
    for box, score in boxes_with_conf:
        c = _clamp_box(box, width, height)
        if c is not None:
            valid.append((c, float(score)))
    if not valid:
        return []

    valid.sort(key=lambda item: (item[1], _box_area(item[0])), reverse=True)
    kept: List[List[float]] = []

    for cand, _ in valid:
        duplicate = False
        for prev in kept:
            iou, contain_cand, contain_prev = _box_iou_and_containment(cand, prev)
            if iou >= 0.35 or contain_cand >= 0.70 or contain_prev >= 0.70:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)

    return kept


def _run_yolo_tiled(yolo_model: YOLO, gray_rgb: Image.Image, conf: float) -> List[Tuple[List[float], float]]:
    width, height = gray_rgb.size
    full_conf = max(0.26, conf * 0.80)
    tile_conf = max(0.30, conf * 0.88)
    boxes: List[Tuple[List[float], float]] = []

    full_res = yolo_model.predict(gray_rgb, imgsz=1280, conf=full_conf, verbose=False)
    if full_res and full_res[0].boxes is not None:
        for b in full_res[0].boxes:
            boxes.append((b.xyxy[0].tolist(), float(b.conf[0])))

    if max(width, height) > 1400:
        overlap_x = int(width * 0.15)
        overlap_y = int(height * 0.15)
        mid_x = width // 2
        mid_y = height // 2
        tiles = [
            (0, 0, min(width, mid_x + overlap_x), min(height, mid_y + overlap_y)),
            (max(0, mid_x - overlap_x), 0, width, min(height, mid_y + overlap_y)),
            (0, max(0, mid_y - overlap_y), min(width, mid_x + overlap_x), height),
            (max(0, mid_x - overlap_x), max(0, mid_y - overlap_y), width, height),
        ]
        for tx1, ty1, tx2, ty2 in tiles:
            tile_img = gray_rgb.crop((tx1, ty1, tx2, ty2))
            tile_res = yolo_model.predict(tile_img, imgsz=1280, conf=tile_conf, verbose=False)
            if tile_res and tile_res[0].boxes is not None:
                for b in tile_res[0].boxes:
                    bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                    boxes.append(([bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1], float(b.conf[0])))

    return boxes


def _run_craft(craft_reader: easyocr.Reader, orig_img: Image.Image) -> List[List[float]]:
    np_img = np.array(orig_img.convert("RGB"))
    horizontal_list, free_list = craft_reader.detect(
        np_img,
        canvas_size=2560,
        mag_ratio=1.5,
        text_threshold=0.5,
        low_text=0.3,
        link_threshold=0.25,
    )
    boxes: List[List[float]] = []

    if horizontal_list and len(horizontal_list) > 0:
        for item in horizontal_list[0]:
            x_min, x_max, y_min, y_max = item
            boxes.append([float(x_min), float(y_min), float(x_max), float(y_max)])

    if free_list and len(free_list) > 0:
        for poly in free_list[0]:
            xs = [float(p[0]) for p in poly]
            ys = [float(p[1]) for p in poly]
            if xs and ys:
                boxes.append([min(xs), min(ys), max(xs), max(ys)])

    return boxes


def _projection_hv_ratio(pil_img: Image.Image) -> float:
    g = np.array(pil_img.convert("L"))
    h, w = g.shape
    crop = g[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    if crop.size == 0:
        return 1.0
    inv = 255 - crop
    _, bw = cv2.threshold(inv, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    h_prof = bw.mean(axis=1)
    v_prof = bw.mean(axis=0)
    return float(np.var(h_prof)) / max(1e-6, float(np.var(v_prof)))


_RU_VOWELS_RE = re.compile(r"[аеёиоуыэюяАЕЁИОУЫЭЮЯ]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


def _ru_plausibility_score(texts: Sequence[str]) -> float:
    """Оценивает правдоподобность русского текста, чтобы отличать 0°/90° от переворота на 180°."""
    full = " ".join(texts)
    raw_tokens = full.split()
    if not raw_tokens:
        return -10.0

    score = 0.0
    valid_count = 0
    for raw_t in raw_tokens:
        if _LATIN_RE.search(raw_t):
            score -= 1.5
            valid_count += 1
            continue
        clean_t = re.sub(r"^[^\wа-яА-ЯёЁ]+|[^\wа-яА-ЯёЁ]+$", "", raw_t)
        if not clean_t:
            score -= 0.5
            valid_count += 1
            continue
        valid_count += 1
        low = clean_t.lower()
        is_cyr = bool(re.fullmatch(r"[а-яё\-]+", low))
        has_vowel = bool(_RU_VOWELS_RE.search(low))

        if low in _RU_COMMON_WORDS:
            score += 0.9 if len(low) >= 3 else 0.45
        elif is_cyr and has_vowel and len(low) >= 4 and not _BAD_CLUSTERS_RE.search(clean_t):
            score += 0.75 if low.endswith(_COMMON_ENDINGS) else 0.50

        if is_cyr and len(low) >= 2 and not has_vowel:
            score -= 0.7
        if _BAD_CLUSTERS_RE.search(clean_t):
            score -= 1.0
        if re.match(r"^[\.,;:\!\?]", raw_t):
            score -= 0.6
        if re.search(r"[\.,;:\!\?]$", raw_t) and len(clean_t) >= 2:
            score += 0.25
        if len(clean_t) >= 3 and clean_t[0].isupper() and clean_t[1:].islower():
            score += 0.35

    return score / float(max(6, valid_count))


def _rotate_by_angle(img: Image.Image, angle: int) -> Image.Image:
    if angle == 90:
        return img.transpose(Image.Transpose.ROTATE_90)
    if angle == 180:
        return img.transpose(Image.Transpose.ROTATE_180)
    if angle == 270:
        return img.transpose(Image.Transpose.ROTATE_270)
    return img


def auto_orient_page(
    orig_img: Image.Image,
    bundle: DetectorBundle,
    processor: Any,
    trocr_model: Any,
    preprocess_fn: Optional[Any] = None,
) -> Tuple[Image.Image, int]:
    """
    Двухэтапный 4-угловой детектор ориентации (0°, 90°, 180°, 270°):
      1) Выбор оси ({0, 180} или {90, 270}) по числу горизонтальных боксов YOLO на 0° vs 90°
         (с предварительным усилением выцветших сканов и hv_ratio как tie-breaker).
      2) Выбор направления вдоль выбранной оси по уверенности OCR и русской языковой правдоподобности.
    """
    if bundle.yolo_model is None or processor is None or trocr_model is None:
        return orig_img, 0

    q_info = assess_scan_quality(orig_img)
    work_img, _ = enhance_faded_page(orig_img, q_info)

    # Всегда сравниваем число явно горизонтальных боксов YOLO на 0° и 90° (быстрее и надёжнее Otsu на бледных листах)
    counts_wide = {}
    for ang in (0, 90):
        cand_im = _rotate_by_angle(work_img, ang)
        gray_rgb = ImageOps.grayscale(cand_im).convert("RGB")
        res = bundle.yolo_model.predict(gray_rgb, imgsz=960, conf=0.22, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            counts_wide[ang] = 0
        else:
            boxes = [b.xyxy[0].tolist() for b in res.boxes]
            counts_wide[ang] = sum(1 for b in boxes if (b[2] - b[0]) > 1.25 * max(1.0, b[3] - b[1]))

    if abs(counts_wide[0] - counts_wide[90]) > 3:
        axis_angles = [0, 180] if counts_wide[0] > counts_wide[90] else [90, 270]
    else:
        hv = _projection_hv_ratio(work_img)
        if hv >= 1.0:
            axis_angles = [0, 180]
        else:
            axis_angles = [90, 270]

    model_dtype = next(trocr_model.parameters()).dtype
    model_device = next(trocr_model.parameters()).device

    best_angle = axis_angles[0]
    best_img = _rotate_by_angle(orig_img, best_angle)
    best_score = -1e9

    for angle in axis_angles:
        cand_work = _rotate_by_angle(work_img, angle)
        gray_rgb = ImageOps.grayscale(cand_work).convert("RGB")
        res = bundle.yolo_model.predict(gray_rgb, imgsz=960, conf=0.20, verbose=False)[0]
        crop_source = cand_work

        if res.boxes is None or len(res.boxes) == 0:
            score = -999.0
        else:
            boxes = [b.xyxy[0].tolist() for b in res.boxes]
            confs = [float(b.conf[0]) for b in res.boxes]
            horiz_idx = [idx for idx, b in enumerate(boxes) if (b[2] - b[0]) > (b[3] - b[1]) * 1.05]
            if not horiz_idx:
                score = -500.0
            else:
                horiz_idx.sort(key=lambda idx: confs[idx], reverse=True)
                top_idx = horiz_idx[:8] if preprocess_fn is not None else horiz_idx[:16]
                crops = []
                for idx in top_idx:
                    c = crop_with_adaptive_padding(crop_source, boxes[idx]).convert("RGB")
                    if preprocess_fn is not None:
                        c = preprocess_fn(c)
                    crops.append(c)

                step_lps_all: List[float] = []
                texts: List[str] = []
                orient_bs = 4 if preprocess_fn is not None else 16
                for start in range(0, len(crops), orient_bs):
                    batch_c = crops[start : start + orient_bs]
                    pv = processor(batch_c, return_tensors="pt").pixel_values.to(device=model_device, dtype=model_dtype)
                    with torch.no_grad():
                        if str(model_device).startswith("cuda"):
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                out = trocr_model.generate(
                                    pv,
                                    max_length=24,
                                    num_beams=1,
                                    return_dict_in_generate=True,
                                    output_scores=True,
                                )
                        else:
                            out = trocr_model.generate(
                                pv,
                                max_length=24,
                                num_beams=1,
                                return_dict_in_generate=True,
                                output_scores=True,
                            )
                    step_lps_all.extend(
                        [torch.log_softmax(s.float(), dim=-1).max(dim=-1).values.mean().item() for s in out.scores]
                    )
                    texts.extend(processor.batch_decode(out.sequences, skip_special_tokens=True))

                mean_lp = float(np.mean(step_lps_all)) if step_lps_all else -10.0
                ru_score = _ru_plausibility_score(texts)
                prior = 0.15 if angle == 0 else 0.0
                score = 2.0 * mean_lp + 1.5 * ru_score + prior

        if score > best_score:
            best_score = score
            best_angle = angle
            best_img = _rotate_by_angle(orig_img, angle)

    return best_img, best_angle


def detect_word_candidates(
    orig_img: Image.Image,
    bundle: DetectorBundle,
    conf: float = 0.35,
    quality_info: Optional[dict] = None,
) -> List[List[float]]:
    """
    Приоритетно использует дообученный под архив YOLOv8 (best_1.pt) с тайлингом,
    а затем аккуратно добирает пропущенные слова через CRAFT с отсевом пунктиров и просвечивания.
    """
    width, height = orig_img.size
    gray_full = np.array(orig_img.convert("L"))
    is_degraded = bool(quality_info and quality_info.get("tier") in ("degraded", "unreadable"))
    eff_conf = min(conf, 0.25) if is_degraded else conf
    craft_contrast_min = 16.0 if is_degraded else 26.0

    # Слой 1 (приоритетный): архивный YOLOv8
    yolo_boxes: List[List[float]] = []
    if bundle.yolo_model is not None:
        gray_rgb = ImageOps.grayscale(orig_img).convert("RGB")
        raw_yolo = _run_yolo_tiled(bundle.yolo_model, gray_rgb, conf=eff_conf)
        dedup_yolo = _deduplicate_yolo_boxes(raw_yolo, width=width, height=height)
        split_yolo = split_wide_word_boxes(orig_img, dedup_yolo, aspect_thresh=6.5)
        yolo_boxes = _filter_border_noise(gray_full, split_yolo)

    med_h = float(np.median([max(1.0, b[3] - b[1]) for b in yolo_boxes])) if yolo_boxes else None

    # Слой 2 (добор пропусков): тяжёлый CRAFT (~9 с/стр) запускаем только на выцветших/сложных сканах
    # или если YOLO нашёл подозрительно мало слов (< 25)
    final_boxes = list(yolo_boxes)
    need_craft = is_degraded or len(yolo_boxes) < 25
    if bundle.craft_reader is not None and need_craft:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raw_craft = _run_craft(bundle.craft_reader, orig_img)
        if med_h is not None:
            raw_craft = [
                b for b in raw_craft if (0.48 * med_h) <= (b[3] - b[1]) <= (1.65 * med_h)
            ]
        split_craft = split_wide_word_boxes(orig_img, raw_craft, aspect_thresh=5.5)
        clean_craft = _filter_border_noise(gray_full, split_craft)
        clean_craft.sort(key=_box_area)

        for cand in clean_craft:
            bh = cand[3] - cand[1]
            if med_h is not None and not ((0.48 * med_h) <= bh <= (1.65 * med_h)):
                continue

            # Проверяем локальный контраст штриха (отсекает просвечивание с обратной стороны листа)
            cx1, cy1, cx2, cy2 = int(cand[0]), int(cand[1]), max(int(cand[0]) + 1, int(cand[2])), max(int(cand[1]) + 1, int(cand[3]))
            crop_gray = gray_full[cy1:cy2, cx1:cx2]
            if crop_gray.size == 0:
                continue
            p8, p92 = np.percentile(crop_gray, (8, 92))
            if float(p92 - p8) < craft_contrast_min:
                continue

            cand_cx = (cand[0] + cand[2]) * 0.5
            pad_x = 0.1 * med_h if med_h is not None else 4.0

            overlaps = False
            for existing in final_boxes:
                iou, contain_cand, contain_prev = _box_iou_and_containment(cand, existing)
                if iou >= 0.12 or contain_cand >= 0.20 or contain_prev >= 0.45:
                    overlaps = True
                    break
                if (existing[0] - pad_x) <= cand_cx <= (existing[2] + pad_x) and _core_y_overlap(cand, existing) >= 0.40:
                    overlaps = True
                    break
            if not overlaps:
                final_boxes.append(cand)

    return final_boxes


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _core_y_overlap(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """Вертикальное перекрытие по центральному ядру (65% высоты), игнорируя выносные элементы."""
    ha = max(1.0, box_a[3] - box_a[1])
    hb = max(1.0, box_b[3] - box_b[1])
    cya = (box_a[1] + box_a[3]) * 0.5
    cyb = (box_b[1] + box_b[3]) * 0.5
    ya1, ya2 = cya - 0.325 * ha, cya + 0.325 * ha
    yb1, yb2 = cyb - 0.325 * hb, cyb + 0.325 * hb
    inter = max(0.0, min(ya2, yb2) - max(ya1, yb1))
    return inter / max(1.0, min(0.65 * ha, 0.65 * hb))


def cluster_words_into_lines(
    word_boxes: Sequence[Sequence[float]],
    img_width: int,
    img_height: int,
) -> List[dict]:
    """
    Собирает слова в рукописные строки через взаимное сопоставление соседей
    (Mutual Nearest Neighbor) по ядру бокса и прикрепляет одиночные слова к базовым линиям.
    """
    if not word_boxes:
        return []

    boxes = [list(map(float, b)) for b in word_boxes]
    heights = [max(1.0, b[3] - b[1]) for b in boxes]
    med_h = float(np.median(heights))
    n = len(boxes)

    centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in boxes]
    best_right = [-1] * n
    best_left = [-1] * n

    for i in range(n):
        x1_i, _, x2_i, _ = boxes[i]
        cx_i, cy_i = centers[i]
        best_r_score = float("inf")
        best_l_score = float("inf")

        for j in range(n):
            if i == j:
                continue
            x1_j, _, x2_j, _ = boxes[j]
            cx_j, cy_j = centers[j]

            core_ov = _core_y_overlap(boxes[i], boxes[j])
            dy = abs(cy_i - cy_j)
            if core_ov < 0.35 and dy > 0.42 * med_h:
                continue

            if cx_j > cx_i:
                gap = x1_j - x2_i
                if -0.35 * med_h <= gap <= 4.2 * med_h:
                    score = max(0.0, gap) + 1.8 * dy
                    if score < best_r_score:
                        best_r_score = score
                        best_right[i] = j
            elif cx_j < cx_i:
                gap = x1_i - x2_j
                if -0.35 * med_h <= gap <= 4.2 * med_h:
                    score = max(0.0, gap) + 1.8 * dy
                    if score < best_l_score:
                        best_l_score = score
                        best_left[i] = j

    uf = _UnionFind(n)
    for i in range(n):
        j = best_right[i]
        if j != -1 and best_left[j] == i:
            uf.union(i, j)

    groups: dict[int, List[List[float]]] = {}
    for idx, box in enumerate(boxes):
        groups.setdefault(uf.find(idx), []).append(box)

    multi_groups: List[List[List[float]]] = []
    singles: List[List[float]] = []
    for grp in groups.values():
        if len(grp) >= 2:
            multi_groups.append(grp)
        else:
            singles.extend(grp)

    if multi_groups and singles:
        line_models = []
        for grp in multi_groups:
            cxs = np.array([(b[0] + b[2]) * 0.5 for b in grp], dtype=np.float64)
            cys = np.array([(b[1] + b[3]) * 0.5 for b in grp], dtype=np.float64)
            span = float(cxs.max() - cxs.min())
            slope = float(np.polyfit(cxs, cys, 1)[0]) if span > 1.5 * med_h else 0.0
            slope = max(-0.22, min(0.22, slope))
            intercept = float(np.mean(cys) - slope * np.mean(cxs))
            lx1 = min(b[0] for b in grp)
            lx2 = max(b[2] for b in grp)
            line_models.append((slope, intercept, lx1, lx2))

        remaining_singles: List[List[float]] = []
        for sb in singles:
            scx = (sb[0] + sb[2]) * 0.5
            scy = (sb[1] + sb[3]) * 0.5
            best_g = -1
            best_dist = float("inf")
            for g_idx, (slope, intercept, lx1, lx2) in enumerate(line_models):
                pred_y = slope * scx + intercept
                dy = abs(scy - pred_y)
                if dy > 0.45 * med_h:
                    continue
                if sb[2] < lx1:
                    hgap = lx1 - sb[2]
                elif sb[0] > lx2:
                    hgap = sb[0] - lx2
                else:
                    hgap = 0.0
                if hgap <= 4.2 * med_h:
                    dist = dy + 0.15 * hgap
                    if dist < best_dist:
                        best_dist = dist
                        best_g = g_idx
            if best_g != -1:
                multi_groups[best_g].append(sb)
            else:
                remaining_singles.append(sb)
        final_groups = multi_groups + [[sb] for sb in remaining_singles]
    else:
        final_groups = list(groups.values())

    final_groups = _merge_overlapping_line_groups(final_groups, med_h)

    slopes: List[float] = []
    for grp in final_groups:
        if len(grp) >= 2:
            grp_sorted = sorted(grp, key=lambda b: b[0])
            cxs = np.array([(b[0] + b[2]) * 0.5 for b in grp_sorted], dtype=np.float64)
            cys = np.array([(b[1] + b[3]) * 0.5 for b in grp_sorted], dtype=np.float64)
            if (cxs[-1] - cxs[0]) > 2.0 * med_h:
                slope = float(np.polyfit(cxs, cys, 1)[0])
                slopes.append(max(-0.25, min(0.25, slope)))

    page_slope = float(np.median(slopes)) if slopes else 0.0
    anchor_x = img_width * 0.1

    lines: List[dict] = []
    for grp in final_groups:
        grp_sorted = sorted(grp, key=lambda b: ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
        lx1 = min(b[0] for b in grp_sorted)
        ly1 = min(b[1] for b in grp_sorted)
        lx2 = max(b[2] for b in grp_sorted)
        ly2 = max(b[3] for b in grp_sorted)

        mean_cx = float(np.mean([(b[0] + b[2]) * 0.5 for b in grp_sorted]))
        mean_cy = float(np.mean([(b[1] + b[3]) * 0.5 for b in grp_sorted]))
        sort_y = mean_cy - page_slope * (mean_cx - anchor_x)

        lines.append(
            {
                "line_box": [lx1, ly1, lx2, ly2],
                "word_boxes": grp_sorted,
                "_sort_y": sort_y,
                "_sort_x": lx1,
            }
        )

    lines.sort(key=lambda item: (item["_sort_y"], item["_sort_x"]))
    # Группируем фрагменты на одной горизонтальной строке (|dy| <= 0.45 * med_h)
    # и сортируем внутри полосы строго слева направо, чтобы мелкий сдвиг Y не менял порядок частей строки.
    ordered_lines: List[dict] = []
    row_band: List[dict] = []
    band_ref_y: Optional[float] = None
    for item in lines:
        sy = item["_sort_y"]
        if band_ref_y is None or abs(sy - band_ref_y) <= 0.45 * med_h:
            row_band.append(item)
            if band_ref_y is None:
                band_ref_y = sy
        else:
            row_band.sort(key=lambda x: x["_sort_x"])
            ordered_lines.extend(row_band)
            row_band = [item]
            band_ref_y = sy
    if row_band:
        row_band.sort(key=lambda x: x["_sort_x"])
        ordered_lines.extend(row_band)

    lines = ordered_lines
    for item in lines:
        item.pop("_sort_y", None)
        item.pop("_sort_x", None)

    _attach_neighbor_y_limits(lines, img_height)
    return lines


def _dedup_group_boxes(boxes: Sequence[List[float]]) -> List[List[float]]:
    """Убирает почти совпадающие дубликаты боксов внутри одной объединённой строки."""
    if len(boxes) <= 1:
        return list(boxes)
    ordered = sorted(boxes, key=_box_area, reverse=True)
    kept: List[List[float]] = []
    for cand in ordered:
        dup = False
        for prev in kept:
            iou, contain_cand, contain_prev = _box_iou_and_containment(cand, prev)
            if iou >= 0.42 or contain_cand >= 0.72 or contain_prev >= 0.72:
                dup = True
                break
        if not dup:
            kept.append(cand)
    return kept


def _merge_overlapping_line_groups(
    groups: Sequence[List[List[float]]],
    med_h: float,
) -> List[List[List[float]]]:
    """Объединяет перекрывающиеся обломки одной и той же строки, чтобы не читать текст дважды."""
    if len(groups) <= 1:
        return list(groups)

    def _grp_stats(grp: Sequence[List[float]]) -> Tuple[List[float], float]:
        lx1 = min(b[0] for b in grp)
        ly1 = min(b[1] for b in grp)
        lx2 = max(b[2] for b in grp)
        ly2 = max(b[3] for b in grp)
        med_cy = float(np.median([(b[1] + b[3]) * 0.5 for b in grp]))
        return [lx1, ly1, lx2, ly2], med_cy

    work = [list(g) for g in groups if g]
    changed = True
    while changed and len(work) > 1:
        changed = False
        n_g = len(work)
        stats = [_grp_stats(g) for g in work]
        uf = _UnionFind(n_g)

        for i in range(n_g):
            box_i, cy_i = stats[i]
            for j in range(i + 1, n_g):
                box_j, cy_j = stats[j]
                h_overlap = min(box_i[2], box_j[2]) - max(box_i[0], box_j[0])
                if h_overlap < -0.25 * med_h:
                    continue

                core_ov = _core_y_overlap(box_i, box_j)
                dy = abs(cy_i - cy_j)
                _, contain_i, contain_j = _box_iou_and_containment(box_i, box_j)

                same_line_y = (core_ov >= 0.55) or (dy <= 0.40 * med_h)
                contained_frag = (max(contain_i, contain_j) >= 0.65) and (core_ov >= 0.45 or dy <= 0.55 * med_h)

                if same_line_y or contained_frag:
                    uf.union(i, j)
                    changed = True

        if changed:
            merged_map: dict[int, List[List[float]]] = {}
            for idx, grp in enumerate(work):
                merged_map.setdefault(uf.find(idx), []).extend(grp)
            work = [_dedup_group_boxes(g) for g in merged_map.values()]

    return work


def _attach_neighbor_y_limits(lines: Sequence[dict], img_height: int) -> None:
    """Вычисляет безопасные верхний и нижний пределы Y до ближайших соседних строк."""
    n = len(lines)
    if n == 0:
        return

    for i, ln in enumerate(lines):
        lx1, ly1, lx2, ly2 = ln["line_box"]
        cy_i = float(np.median([(b[1] + b[3]) * 0.5 for b in ln["word_boxes"]])) if ln.get("word_boxes") else (ly1 + ly2) * 0.5

        above_y2: Optional[float] = None
        below_y1: Optional[float] = None

        for j, other in enumerate(lines):
            if i == j:
                continue
            ox1, oy1, ox2, oy2 = other["line_box"]
            if min(lx2, ox2) <= max(lx1, ox1):
                continue

            for ob in other.get("word_boxes") or [other["line_box"]]:
                if min(lx2, ob[2]) <= max(lx1, ob[0]):
                    continue
                ocy = (ob[1] + ob[3]) * 0.5
                if ocy < cy_i:
                    if above_y2 is None or ob[3] > above_y2:
                        above_y2 = ob[3]
                elif ocy > cy_i:
                    if below_y1 is None or ob[1] < below_y1:
                        below_y1 = ob[1]

        if above_y2 is not None:
            y_min_lim = (ly1 + above_y2) * 0.5 if above_y2 <= ly1 else max(0.0, ly1 - 2.0)
        else:
            y_min_lim = 0.0

        if below_y1 is not None:
            y_max_lim = (ly2 + below_y1) * 0.5 if below_y1 >= ly2 else min(float(img_height), ly2 + 2.0)
        else:
            y_max_lim = float(img_height)

        ln["y_limits"] = [float(max(0.0, min(y_min_lim, ly1))), float(min(float(img_height), max(y_max_lim, ly2)))]


def crop_with_adaptive_padding(
    orig_img: Image.Image,
    box: Sequence[float],
    x_ratio: float = 0.12,
    y_ratio: float = 0.18,
    min_pad: int = 6,
) -> Image.Image:
    """Вырезает фрагмент с отступом, пропорциональным высоте строки/слова."""
    width, height = orig_img.size
    x1, y1, x2, y2 = box
    bh = max(8.0, y2 - y1)
    pad_x = max(min_pad, int(round(bh * x_ratio)))
    pad_y = max(min_pad, int(round(bh * y_ratio)))

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(width, int(math.ceil(x2 + pad_x)))
    cy2 = min(height, int(math.ceil(y2 + pad_y)))
    return orig_img.crop((cx1, cy1, cx2, cy2))


def _estimate_paper_bg(np_rgb: np.ndarray) -> Tuple[int, int, int]:
    """Оценивает цвет фона бумаги по светлым пикселям (75–95 перцентиль яркости)."""
    if np_rgb.size == 0:
        return (240, 240, 240)
    gray = cv2.cvtColor(np_rgb, cv2.COLOR_RGB2GRAY)
    p75, p95 = np.percentile(gray, (75, 95))
    mask = (gray >= p75) & (gray <= max(p75 + 1.0, p95))
    if np.any(mask):
        bg = np.median(np_rgb[mask], axis=0)
    else:
        bg = np.median(np_rgb.reshape(-1, 3), axis=0)
    return (int(round(bg[0])), int(round(bg[1])), int(round(bg[2])))


def _mask_outside_line_corridor(
    np_crop: np.ndarray,
    word_boxes: Sequence[Sequence[float]],
    cx1: int,
    cy1: int,
    med_h: float,
) -> np.ndarray:
    """Маскирует цветом фона обрывки соседних строк за пределами вертикального коридора текущей строки."""
    ch, cw = np_crop.shape[:2]
    if len(word_boxes) < 2 or ch <= int(round(1.25 * med_h)):
        return np_crop

    sorted_wb = sorted(word_boxes, key=lambda b: (b[0] + b[2]) * 0.5)
    xs = np.array([((b[0] + b[2]) * 0.5) - cx1 for b in sorted_wb], dtype=np.float64)
    y1s = np.array([b[1] - cy1 for b in sorted_wb], dtype=np.float64)
    y2s = np.array([b[3] - cy1 for b in sorted_wb], dtype=np.float64)

    # Убираем совпадающие X для корректной интерполяции
    uniq_x, idx = np.unique(xs, return_index=True)
    if len(uniq_x) < 2:
        return np_crop
    y1s = y1s[idx]
    y2s = y2s[idx]

    cols = np.arange(cw, dtype=np.float64)
    top_curve = np.interp(cols, uniq_x, y1s)
    bot_curve = np.interp(cols, uniq_x, y2s)

    pad_corr = max(4.0, 0.14 * med_h)
    top_lim = np.clip(np.floor(top_curve - pad_corr).astype(np.int32), 0, ch)
    bot_lim = np.clip(np.ceil(bot_curve + pad_corr).astype(np.int32), 0, ch)

    rows = np.arange(ch, dtype=np.int32)[:, None]
    outside = (rows < top_lim[None, :]) | (rows >= bot_lim[None, :])
    if not np.any(outside):
        return np_crop

    bg_color = np.array(_estimate_paper_bg(np_crop), dtype=np.uint8)
    out = np_crop.copy()
    out[outside] = bg_color
    return out


def deskew_line_crop(orig_img: Image.Image, line_item: dict) -> Image.Image:
    """Вырезает целую строку с изоляцией соседних строк и мягко выравнивает наклон базовой линии."""
    line_box = line_item["line_box"]
    word_boxes = line_item.get("word_boxes") or [line_box]
    width, height = orig_img.size
    x1, y1, x2, y2 = line_box
    med_h = float(np.median([max(8.0, b[3] - b[1]) for b in word_boxes]))

    pad_x = max(6, int(round(med_h * 0.14)))
    pad_y = max(4, int(round(med_h * 0.14)))

    cx1 = max(0, int(math.floor(x1 - pad_x)))
    cy1 = max(0, int(math.floor(y1 - pad_y)))
    cx2 = min(width, int(math.ceil(x2 + pad_x)))
    cy2 = min(height, int(math.ceil(y2 + pad_y)))

    # Ограничиваем вертикальный кроп серединой зазора до соседних строк
    y_limits = line_item.get("y_limits")
    if y_limits is not None and len(y_limits) == 2:
        lim_top, lim_bot = float(y_limits[0]), float(y_limits[1])
        cy1 = max(cy1, int(math.floor(lim_top)))
        cy2 = min(cy2, int(math.ceil(lim_bot)))
        cy1 = min(cy1, max(0, int(math.floor(y1))))
        cy2 = max(cy2, min(height, int(math.ceil(y2))))

    crop = orig_img.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))
    np_crop = np.array(crop.convert("RGB"))
    np_crop = _mask_outside_line_corridor(np_crop, word_boxes, cx1, cy1, med_h)

    if len(word_boxes) < 2:
        return Image.fromarray(np_crop)

    cxs = np.array([(b[0] + b[2]) * 0.5 for b in word_boxes], dtype=np.float64)
    cys = np.array([(b[1] + b[3]) * 0.5 for b in word_boxes], dtype=np.float64)

    if (cxs.max() - cxs.min()) <= 2.0 * med_h:
        return Image.fromarray(np_crop)

    slope = float(np.polyfit(cxs, cys, 1)[0])
    angle_deg = math.degrees(math.atan(slope))
    if abs(angle_deg) <= 1.5 or abs(angle_deg) >= 18.0:
        return Image.fromarray(np_crop)

    ch, cw = np_crop.shape[:2]
    mat = cv2.getRotationMatrix2D((cw * 0.5, ch * 0.5), angle_deg, 1.0)
    bg_color = _estimate_paper_bg(np_crop)
    rotated = cv2.warpAffine(
        np_crop,
        mat,
        (cw, ch),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=bg_color,
    )
    return Image.fromarray(rotated)
