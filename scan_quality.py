from __future__ import annotations

import re
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

_ILLEGIBLE_RE = re.compile(r"\[\s*(?:\.{2,}|\?+|нрзб\.?)\s*\]", re.IGNORECASE)


def assess_scan_quality(pil_img: Image.Image, gt_text: str = "") -> Dict[str, Any]:
    """
    Оценивает техническое качество скана: контраст, резкость (Laplacian),
    силу чернил относительно локального фона и количество пометок неразборчивости [...].
    Возвращает словарь с метриками и категорией ('good' | 'degraded' | 'unreadable').
    """
    gray = np.array(pil_img.convert("L"))
    h, w = gray.shape
    crop = gray[int(h * 0.15) : int(h * 0.85), int(w * 0.15) : int(w * 0.85)]
    if crop.size == 0:
        crop = gray

    p5, p95 = np.percentile(crop, (5, 95))
    contrast = float(p95 - p5)
    sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var())

    bg = cv2.GaussianBlur(crop, (0, 0), sigmaX=31, sigmaY=31)
    diff = np.clip(bg.astype(np.float32) - crop.astype(np.float32), 0.0, 255.0)
    ink_strength = float(np.percentile(diff, 98))

    illegible_markers = len(_ILLEGIBLE_RE.findall(gt_text)) if gt_text else 0

    if contrast < 25.0 or sharpness < 16.0 or ink_strength < 18.0 or illegible_markers >= 6:
        tier = "unreadable"
    elif contrast < 45.0 or sharpness < 32.0 or ink_strength < 30.0 or illegible_markers >= 2:
        tier = "degraded"
    else:
        tier = "good"

    return {
        "tier": tier,
        "contrast": round(contrast, 2),
        "sharpness": round(sharpness, 2),
        "ink_strength": round(ink_strength, 2),
        "illegible_markers": illegible_markers,
    }


def enhance_faded_page(pil_img: Image.Image, quality_info: Dict[str, Any]) -> Tuple[Image.Image, bool]:
    """
    Адаптивно восстанавливает выцветшие/бледные чернила в пространстве LAB:
    1) выравнивает неравномерный фон освещённости по L-каналу,
    2) растягивает контраст по процентилям центральной области листа (12%–88%),
       чтобы тёмные рамки сканера не «сжимали» контраст текста,
    3) при очень слабых чернилах мягко усиливает локальный контраст через CLAHE.
    Чёткие контрастные сканы возвращает без изменений.
    """
    if quality_info.get("contrast", 100.0) >= 48.0 and quality_info.get("ink_strength", 100.0) >= 32.0:
        return pil_img, False

    rgb = np.array(pil_img.convert("RGB"))
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    l_f = l_ch.astype(np.float32)
    sigma = float(max(35, min(h, w) // 35))
    bg = cv2.GaussianBlur(l_f, (0, 0), sigmaX=sigma, sigmaY=sigma)
    bg = np.maximum(bg, 16.0)
    normed = np.clip((l_f / bg) * 238.0, 0.0, 255.0)

    # Считаем процентили только по центральной области (исключая тёмные края сканера)
    cy1, cy2 = int(h * 0.12), max(int(h * 0.12) + 1, int(h * 0.88))
    cx1, cx2 = int(w * 0.12), max(int(w * 0.12) + 1, int(w * 0.88))
    center = normed[cy1:cy2, cx1:cx2]
    if center.size == 0:
        center = normed

    p_low, p_high = np.percentile(center, (0.5, 92.0))
    if p_high - p_low > 6.0:
        # Переносим чернила в диапазон ~25..248, сохраняя читаемый фон бумаги
        stretched = (normed - p_low) * (223.0 / (p_high - p_low)) + 25.0
        normed = np.clip(stretched, 0.0, 255.0)

    l_out = normed.astype(np.uint8)
    if quality_info.get("ink_strength", 100.0) < 28.0:
        clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_out)
        l_out = cv2.addWeighted(l_out, 0.55, l_clahe, 0.45, 0)

    merged_lab = cv2.merge([l_out, a_ch, b_ch])
    enhanced_rgb = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)
    return Image.fromarray(enhanced_rgb), True
