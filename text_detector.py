import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import (
    AutoConfig,
    AutoImageProcessor,
    AutoTokenizer,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)
from ultralytics import YOLO

from functions import detect as legacy_yolo_detect
from line_segmenter import (
    DetectorBundle,
    auto_orient_page,
    cluster_words_into_lines,
    crop_with_adaptive_padding,
    deskew_line_crop,
    detect_word_candidates,
    load_segmenter,
)
from scan_quality import assess_scan_quality, enhance_faded_page

# НАСТРОЙКИ МОДЕЛЕЙ
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "segmentation best weight", "best_1.pt")
YOLO_MODEL_PATH_2 = ""

TROCR_MODEL_PATH = os.path.join(BASE_DIR, "text_recognition_model", "model")
TROCR_LINE_MODEL_PATH = os.path.join(BASE_DIR, "text_recognition_model", "model_lines")
KANSALLISARKISTO_MODEL_PATH = os.path.join(BASE_DIR, "text_recognition_model", "model_kansallisarkisto")
TROCR_BATCH_SIZE = 8
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

# Папки для автономного запуска
example_images = "text_detector/examples"
images_output = "final_results"
words_output_dir = ""
text_file_output = "full_text1.txt"

_CLEAN_TEXT_RE = re.compile(r'[^а-яА-ЯёЁ0-9\.,\-\–\—\!\?\:\;\(\)«»\"\'№%/ ]')
_DIVIDER_LINE_RE = re.compile(r'^[\s\-\–\—_]{6,}$')

# Кэш опциональной строчной модели TrOCR (появляется после обучения в train_trocr_lines.ipynb)
_LINE_MODEL_CACHE: Dict[str, Any] = {
    "processor": None,
    "model": None,
    "loaded": False,
}

# Кэш опциональной модели Kansallisarkisto OCR (DINOv2-large 1022x182 + ruRoberta-large)
_KANS_MODEL_CACHE: Dict[str, Any] = {
    "processor": None,
    "model": None,
    "loaded": False,
}


class KansallisarkistoProcessor:
    """Обёртка AutoImageProcessor + AutoTokenizer с интерфейсом TrOCRProcessor."""

    def __init__(self, image_processor, tokenizer):
        self.image_processor = image_processor
        self.tokenizer = tokenizer

    def __call__(self, images, return_tensors: str = "pt"):
        return self.image_processor(images, return_tensors=return_tensors)

    def batch_decode(self, sequences, skip_special_tokens: bool = True):
        return self.tokenizer.batch_decode(sequences, skip_special_tokens=skip_special_tokens)


def _estimate_crop_bg(im: Image.Image) -> Tuple[int, int, int]:
    """Оценивает цвет фона бумаги по светлым пикселям (75–95 перцентиль яркости)."""
    arr = np.array(im.convert("RGB"))
    if arr.size == 0:
        return (240, 240, 240)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    p75, p95 = np.percentile(gray, (75, 95))
    mask = (gray >= p75) & (gray <= max(p75 + 1.0, p95))
    if np.any(mask):
        bg = np.median(arr[mask], axis=0)
    else:
        bg = np.median(arr.reshape(-1, 3), axis=0)
    return (int(round(bg[0])), int(round(bg[1])), int(round(bg[2])))


def pad_for_kansallisarkisto(crop: Image.Image, target_w: int = 1022, target_h: int = 182) -> Image.Image:
    """
    Подготовка кропа под вход 1022x182 с сохранением пропорций букв:
    масштабирует до высоты 182 и дополняет фоном справа до 1022px, чтобы
    BitImageProcessorFast не растягивал и не сжимал символы.
    """
    im = preprocess_word_crop(crop).convert("RGB")
    w, h = im.size
    if w <= 0 or h <= 0:
        return Image.new("RGB", (target_w, target_h), (240, 240, 240))

    bg = _estimate_crop_bg(im)
    scale = target_h / float(h)
    new_w = max(1, int(round(w * scale)))

    if new_w <= target_w:
        resized = im.resize((new_w, target_h), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (target_w, target_h), bg)
        canvas.paste(resized, (0, 0))
        return canvas

    # Широкие строки (>5.6:1): сохраняем полную высоту 182px для патчей DINOv2 (14x14),
    # чтобы буквы не сжимались в мелкую полосу с пустыми полями сверху и снизу.
    return im.resize((target_w, target_h), Image.Resampling.BICUBIC)


def split_line_into_chunks(
    line_item: Dict[str, Any],
    max_aspect: float = 5.4,
    max_words: int = 4,
) -> List[Dict[str, Any]]:
    """
    Делит длинную строку на сбалансированные фрагменты по самым широким пробелам,
    чтобы каждый фрагмент соответствовал целевому соотношению сторон 1022x182
    и домену обучения модели Kansallisarkisto.
    """
    w_boxes = list(line_item.get("word_boxes") or [])
    if len(w_boxes) <= 1:
        return [line_item]

    w_boxes.sort(key=lambda b: ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5))
    med_h = max(8.0, float(np.median([max(1.0, b[3] - b[1]) for b in w_boxes])))
    y_limits = line_item.get("y_limits")

    def _make_sub(part: List[List[float]]) -> Dict[str, Any]:
        sub: Dict[str, Any] = {
            "line_box": [
                min(b[0] for b in part),
                min(b[1] for b in part),
                max(b[2] for b in part),
                max(b[3] for b in part),
            ],
            "word_boxes": part,
        }
        if y_limits is not None:
            sub["y_limits"] = y_limits
        return sub

    def _rec_split(part: List[List[float]]) -> List[List[List[float]]]:
        if len(part) <= 1:
            return [part]
        span_w = max(b[2] for b in part) - min(b[0] for b in part)
        aspect = span_w / med_h
        too_wide = aspect > max_aspect
        too_many = max_words > 0 and len(part) > max_words
        if not too_wide and not too_many:
            return [part]

        if len(part) == 2:
            split_at = 1
        else:
            lo = max(1, len(part) // 3)
            hi = min(len(part) - 1, (2 * len(part)) // 3 + 1)
            if lo > hi:
                lo, hi = 1, len(part) - 1
            split_at = max(range(lo, hi + 1), key=lambda k: part[k][0] - part[k - 1][2])

        return _rec_split(part[:split_at]) + _rec_split(part[split_at:])

    parts = _rec_split(w_boxes)
    if len(parts) == 1:
        return [line_item]
    return [_make_sub(p) for p in parts]


def preprocess_word_crop(crop: Image.Image) -> Image.Image:
    """
    Мягкая предобработка кропа без разрушения штрихов.
    В отличие от старого MORPH_OPEN+inpaint на светлом фоне, сохраняет тонкие буквы
    и при очень низком контрасте аккуратно растягивает динамический диапазон.
    """
    rgb = crop.convert("RGB")
    arr = np.array(rgb)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)

    if float(np.std(gray)) < 22.0:
        p2, p98 = np.percentile(gray, (2, 98))
        if p98 - p2 > 8.0:
            stretched = np.clip((arr.astype(np.float32) - p2) * (255.0 / (p98 - p2)), 0, 255).astype(np.uint8)
            return Image.fromarray(stretched)

    return rgb


def _load_trocr_pair(model_dir: str, target_device: str = DEVICE) -> Tuple[TrOCRProcessor, VisionEncoderDecoderModel]:
    config_path = os.path.join(model_dir, "config.json")
    weights_path = os.path.join(model_dir, "model.safetensors")
    if not os.path.isdir(model_dir) or not os.path.exists(config_path):
        raise FileNotFoundError(f"Папка модели TrOCR не найдена: {os.path.abspath(model_dir)}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Файл весов TrOCR не найден: {os.path.abspath(weights_path)}")

    processor = TrOCRProcessor.from_pretrained(model_dir, local_files_only=True)
    trocr_model = VisionEncoderDecoderModel.from_pretrained(model_dir, local_files_only=True)
    if DEVICE.startswith("cuda"):
        trocr_model.half()
    trocr_model.to(target_device)
    trocr_model.eval()
    return processor, trocr_model


def load_optional_line_trocr(line_model_path: str = TROCR_LINE_MODEL_PATH) -> Tuple[Optional[TrOCRProcessor], Optional[VisionEncoderDecoderModel]]:
    """Загружает строчную модель TrOCR на CPU (для экономии VRAM), если она сохранена в model_lines."""
    if _LINE_MODEL_CACHE["loaded"]:
        return _LINE_MODEL_CACHE["processor"], _LINE_MODEL_CACHE["model"]

    _LINE_MODEL_CACHE["loaded"] = True
    if os.path.isdir(line_model_path) and os.path.exists(os.path.join(line_model_path, "config.json")):
        try:
            proc, mod = _load_trocr_pair(line_model_path, target_device="cpu")
            _LINE_MODEL_CACHE["processor"] = proc
            _LINE_MODEL_CACHE["model"] = mod
            print(f"✅ Строчная модель TrOCR загружена (CPU cache) из {line_model_path}")
        except Exception as exc:
            print(f"⚠️ Не удалось загрузить строчную модель TrOCR ({line_model_path}): {exc}")
    return _LINE_MODEL_CACHE["processor"], _LINE_MODEL_CACHE["model"]


def load_optional_kansallisarkisto(
    model_path: str = KANSALLISARKISTO_MODEL_PATH,
) -> Tuple[Optional[KansallisarkistoProcessor], Optional[VisionEncoderDecoderModel]]:
    """Загружает Kansallisarkisto OCR (DINOv2-large + ruRoberta-large) на CPU cache."""
    if _KANS_MODEL_CACHE["loaded"]:
        return _KANS_MODEL_CACHE["processor"], _KANS_MODEL_CACHE["model"]

    _KANS_MODEL_CACHE["loaded"] = True
    weights_main = os.path.join(model_path, "model.safetensors")
    weights_alt = os.path.join(model_path, "model-002.safetensors")
    if os.path.isdir(model_path) and os.path.exists(os.path.join(model_path, "config.json")) and (
        os.path.exists(weights_main) or os.path.exists(weights_alt)
    ):
        try:
            from safetensors.torch import load_file

            cfg = AutoConfig.from_pretrained(model_path, local_files_only=True)
            img_proc = AutoImageProcessor.from_pretrained(model_path, local_files_only=True)
            tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            mod = VisionEncoderDecoderModel(cfg)
            wfile = weights_main if os.path.exists(weights_main) else weights_alt
            raw_sd = load_file(wfile)
            fixed_sd = {}
            for k, v in raw_sd.items():
                nk = k.replace(".gamma", ".weight").replace(".beta", ".bias")
                if nk.startswith("encoder."):
                    nk = (
                        nk.replace(".attention.attention.query.", ".attention.q_proj.")
                        .replace(".attention.attention.key.", ".attention.k_proj.")
                        .replace(".attention.attention.value.", ".attention.v_proj.")
                        .replace(".attention.output.dense.", ".attention.o_proj.")
                    )
                fixed_sd[nk] = v
            mod.load_state_dict(fixed_sd, strict=True)
            if DEVICE.startswith("cuda"):
                mod.half()
            mod.to("cpu").eval()
            _KANS_MODEL_CACHE["processor"] = KansallisarkistoProcessor(img_proc, tok)
            _KANS_MODEL_CACHE["model"] = mod
            print(f"✅ Модель Kansallisarkisto OCR загружена (CPU cache, fp16) из {model_path}")
        except Exception as exc:
            print(f"⚠️ Не удалось загрузить Kansallisarkisto OCR ({model_path}): {exc}")
    return _KANS_MODEL_CACHE["processor"], _KANS_MODEL_CACHE["model"]


def _ensure_active_ocr_device(
    active_mod: Optional[Any],
    other_mods: Sequence[Optional[Any]],
    target_device: str = DEVICE,
) -> None:
    """Держит на GPU только активную OCR-модель без лишнего своппинга между вызовами."""
    moved_any = False
    for m in other_mods:
        if m is None or m is active_mod:
            continue
        try:
            cur_dev = str(next(m.parameters()).device)
            if cur_dev != "cpu":
                m.to("cpu")
                moved_any = True
        except Exception:
            pass
    if moved_any and torch.cuda.is_available():
        torch.cuda.empty_cache()

    if active_mod is not None:
        try:
            cur_dev = str(next(active_mod.parameters()).device)
            if cur_dev != str(torch.device(target_device)):
                active_mod.to(target_device)
        except Exception:
            pass


def load_models(trocr_model_path: str = TROCR_MODEL_PATH):
    """Загружает сегментаторы (YOLOv8 + CRAFT) и OCR-модели в память один раз при старте."""
    print(f"Загрузка моделей на {DEVICE}...")

    try:
        segmenter_bundle = load_segmenter(YOLO_MODEL_PATH, device=DEVICE)
        print(f"✅ Сегментаторы загружены (YOLOv8: {YOLO_MODEL_PATH} + CRAFT)")
    except Exception as exc:
        print(f"❌ Ошибка загрузки сегментаторов: {exc}")
        raise

    yolo_model_2 = None
    if YOLO_MODEL_PATH_2 and os.path.exists(YOLO_MODEL_PATH_2):
        try:
            yolo_model_2 = YOLO(YOLO_MODEL_PATH_2, task="detect")
            yolo_model_2.to(DEVICE)
            print(f"✅ Вторая YOLO модель загружена из {YOLO_MODEL_PATH_2}")
        except Exception as exc:
            yolo_model_2 = None
            print(f"⚠️ Ошибка загрузки второй YOLO модели: {exc}")

    load_optional_line_trocr()
    kans_proc, kans_mod = load_optional_kansallisarkisto()

    processor, trocr_model = None, None
    if os.path.isdir(trocr_model_path) and os.path.exists(os.path.join(trocr_model_path, "config.json")):
        trocr_target = "cpu" if kans_mod is not None else DEVICE
        try:
            print(f"Загрузка TrOCR из {os.path.abspath(trocr_model_path)}")
            processor, trocr_model = _load_trocr_pair(trocr_model_path, target_device=trocr_target)
            print(f"✅ TrOCR модель загружена ({trocr_target})")
        except Exception as exc:
            print(f"⚠️ Не удалось загрузить резервную TrOCR ({trocr_model_path}): {exc}")

    if kans_mod is not None:
        _ensure_active_ocr_device(kans_mod, [trocr_model], target_device=DEVICE)
        print(f"✅ Kansallisarkisto OCR закреплена на {DEVICE} (без своппинга CPU↔GPU)")
    elif trocr_model is None:
        raise FileNotFoundError(
            f"Не найдена ни основная модель ({KANSALLISARKISTO_MODEL_PATH}), ни резервная ({trocr_model_path})"
        )

    print("Модели успешно загружены")
    return segmenter_bundle, yolo_model_2, processor, trocr_model


def _recognize_crops_batched(
    crops: Sequence[Image.Image],
    processor: TrOCRProcessor,
    trocr_model: VisionEncoderDecoderModel,
    batch_size: int = TROCR_BATCH_SIZE,
    max_length: int = 64,
    num_beams: int = 2,
) -> List[str]:
    if not crops:
        return []

    model_dtype = next(trocr_model.parameters()).dtype
    model_device = next(trocr_model.parameters()).device
    results: List[str] = []

    for start in range(0, len(crops), batch_size):
        batch_crops = crops[start : start + batch_size]
        pixel_values = processor(batch_crops, return_tensors="pt").pixel_values.to(
            device=model_device,
            dtype=model_dtype,
        )

        with torch.no_grad():
            if str(model_device).startswith("cuda"):
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    generated_ids = trocr_model.generate(
                        pixel_values,
                        max_length=max_length,
                        num_beams=num_beams,
                        early_stopping=True,
                    )
            else:
                generated_ids = trocr_model.generate(
                    pixel_values,
                    max_length=max_length,
                    num_beams=num_beams,
                    early_stopping=True,
                )

        batch_texts = processor.batch_decode(generated_ids, skip_special_tokens=True)
        for text in batch_texts:
            cleaned = _CLEAN_TEXT_RE.sub("", text)
            cleaned = " ".join(cleaned.split())
            if _DIVIDER_LINE_RE.match(cleaned):
                cleaned = ""
            results.append(cleaned)

    return results


def _ensure_bundle(yolo_or_bundle: Any) -> DetectorBundle:
    if isinstance(yolo_or_bundle, DetectorBundle):
        return yolo_or_bundle
    return load_segmenter(YOLO_MODEL_PATH, device=DEVICE) if yolo_or_bundle is None else DetectorBundle(
        yolo_model=yolo_or_bundle,
        craft_reader=load_segmenter("", device=DEVICE).craft_reader,
        device=DEVICE,
    )


def detect_and_read(
    yolo_model,
    yolo_model_2,
    processor,
    trocr_model,
    image_path: str,
    conf: float = 0.35,
    output_folder: str = "",
    seg_mode: str = "hybrid_lines",
    mode: str = "trocr_only",
    return_meta: bool = False,
    rotate: str = "auto",
):
    """
    Находит текст на странице и распознаёт его в выбранном режиме.

    seg_mode:
      - 'hybrid_lines': CRAFT + тайлинг YOLOv8 -> сборка в наклонные строки -> TrOCR по словам внутри строк -> склейка строк
      - 'full_lines': CRAFT + тайлинг YOLOv8 -> сборка в строки -> выравнивание и распознавание целых строк TrOCR
      - 'legacy_yolo': исходная пословная сегментация YOLOv8 (для сравнения «было/стало»)

    mode:
      - 'trocr_only': автономный OCR без внешней LLM/VLM-постобработки
    """
    t_start = time.perf_counter()
    timings: Dict[str, Any] = {}

    try:
        orig_img = Image.open(image_path).convert("RGB")
        orig_img = ImageOps.exif_transpose(orig_img)
    except Exception as exc:
        print(f"Ошибка при открытии изображения: {exc}")
        empty_meta = {"timings": timings, "raw_text": "", "mode": mode, "seg_mode": seg_mode, "total_words": 0}
        return ([], None, "", [], empty_meta) if return_meta else ([], None, "", [])

    bundle = _ensure_bundle(yolo_model)
    line_proc, line_mod = load_optional_line_trocr()
    kans_proc, kans_mod = load_optional_kansallisarkisto()

    # Убеждаемся, что PyTorch-модели находятся на целевом устройстве
    if bundle.yolo_model is not None:
        try:
            bundle.yolo_model.to(DEVICE)
        except Exception:
            pass

    use_kans = (seg_mode == "kansallisarkisto" or trocr_model is None) and kans_mod is not None and kans_proc is not None
    if use_kans:
        _ensure_active_ocr_device(kans_mod, [trocr_model, line_mod], target_device=DEVICE)
    else:
        _ensure_active_ocr_device(trocr_model, [kans_mod, line_mod], target_device=DEVICE)

    orientation_deg = 0
    rotate_str = str(rotate).strip().lower()
    if rotate_str in ("0", "90", "180", "270"):
        orientation_deg = int(rotate_str)
        if orientation_deg == 90:
            orig_img = orig_img.transpose(Image.Transpose.ROTATE_90)
        elif orientation_deg == 180:
            orig_img = orig_img.transpose(Image.Transpose.ROTATE_180)
        elif orientation_deg == 270:
            orig_img = orig_img.transpose(Image.Transpose.ROTATE_270)
    elif seg_mode != "legacy_yolo":
        if use_kans:
            orig_img, orientation_deg = auto_orient_page(
                orig_img, bundle, kans_proc, kans_mod, preprocess_fn=pad_for_kansallisarkisto
            )
        else:
            orig_img, orientation_deg = auto_orient_page(orig_img, bundle, processor, trocr_model)
        if orientation_deg != 0:
            print(f"↻ Автоповорот страницы: {orientation_deg}°")

    quality_info = assess_scan_quality(orig_img)
    enhanced = False
    if seg_mode != "legacy_yolo":
        orig_img, enhanced = enhance_faded_page(orig_img, quality_info)
        if enhanced:
            print(f"✨ Усилен контраст выцветшего скана (tier={quality_info['tier']}, contrast={quality_info['contrast']})")

    width, height = orig_img.size
    timings["orientation_deg"] = orientation_deg
    timings["quality"] = quality_info
    timings["enhanced"] = enhanced

    finded_images: List[Image.Image] = []
    detected_data: List[Dict[str, Any]] = []

    t_seg0 = time.perf_counter()

    if seg_mode == "legacy_yolo":
        yolo_raw = bundle.yolo_model if bundle.yolo_model is not None else yolo_model
        finded_images, _, count_words, sorted_boxes = legacy_yolo_detect(
            model_path=yolo_raw,
            model_path_2=yolo_model_2 if yolo_model_2 is not None else None,
            conf=conf,
            threshold_value=0.9,
            image_path=image_path,
            output_folder=output_folder,
        )
        timings["segmentation_sec"] = round(time.perf_counter() - t_seg0, 3)

        if count_words == 0:
            empty_meta = {"timings": timings, "raw_text": "", "mode": mode, "seg_mode": seg_mode, "total_words": 0}
            return ([], orig_img, "", [], empty_meta) if return_meta else ([], orig_img, "", [])

        padding = 5
        crops = []
        boxes_coords = []
        for box in sorted_boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            crop = orig_img.crop(
                (max(0, x1 - padding), max(0, y1 - padding), min(width, x2 + padding), min(height, y2 + padding))
            )
            crops.append(preprocess_word_crop(crop))
            boxes_coords.append([x1, y1, x2, y2])

        t_ocr0 = time.perf_counter()
        word_texts = _recognize_crops_batched(crops, processor, trocr_model, batch_size=TROCR_BATCH_SIZE, max_length=50, num_beams=2)
        timings["ocr_sec"] = round(time.perf_counter() - t_ocr0, 3)

        for wt, box in zip(word_texts, boxes_coords):
            detected_data.append(
                {
                    "text": wt,
                    "raw_text": wt,
                    "box": box,
                    "line_box": box,
                    "word_boxes": [box],
                    "words_count": 1,
                }
            )
    else:
        # Новые построчные режимы: hybrid_lines / full_lines / kansallisarkisto
        word_boxes = detect_word_candidates(orig_img, bundle, conf=conf, quality_info=quality_info)
        lines = cluster_words_into_lines(word_boxes, img_width=width, img_height=height)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        timings["segmentation_sec"] = round(time.perf_counter() - t_seg0, 3)

        if not lines:
            empty_meta = {"timings": timings, "raw_text": "", "mode": mode, "seg_mode": seg_mode, "total_words": 0}
            return ([], orig_img, "", [], empty_meta) if return_meta else ([], orig_img, "", [])

        if output_folder:
            os.makedirs(output_folder, exist_ok=True)

        t_ocr0 = time.perf_counter()
        if use_kans:
            _ensure_active_ocr_device(kans_mod, [trocr_model, line_mod], target_device=DEVICE)
            line_crops = [pad_for_kansallisarkisto(deskew_line_crop(orig_img, ln)) for ln in lines]
            finded_images = line_crops
            kans_bs = 2 if (torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory < 5 * (1024 ** 3)) else 4
            line_texts = _recognize_crops_batched(
                line_crops,
                kans_proc,
                kans_mod,
                batch_size=kans_bs,
                max_length=110,
                num_beams=3,
            )

            for idx, (ln, ltext) in enumerate(zip(lines, line_texts)):
                if output_folder:
                    deskew_line_crop(orig_img, ln).save(os.path.join(output_folder, f"line_{idx}.png"))
                detected_data.append(
                    {
                        "text": ltext,
                        "raw_text": ltext,
                        "box": ln["line_box"],
                        "line_box": ln["line_box"],
                        "word_boxes": ln["word_boxes"],
                        "words_count": len(ln["word_boxes"]),
                    }
                )
        elif seg_mode in ("full_lines", "kansallisarkisto"):
            active_proc = line_proc if line_proc is not None else processor
            active_mod = line_mod if line_mod is not None else trocr_model
            swapped_to_line = active_mod is not trocr_model
            if swapped_to_line:
                try:
                    trocr_model.to("cpu")
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    active_mod.to(DEVICE)
                except Exception:
                    pass

            try:
                line_crops = []
                crop_owner_idx = []
                for idx, ln in enumerate(lines):
                    lx1, ly1, lx2, ly2 = ln["line_box"]
                    w_boxes = ln["word_boxes"]
                    aspect = (lx2 - lx1) / max(1.0, ly2 - ly1)
                    if aspect > 11.0 and len(w_boxes) >= 6:
                        # Делим слишком длинную строку на 2 полустроки по широчайшему пробелу в средней трети
                        lo = max(1, len(w_boxes) // 3)
                        hi = min(len(w_boxes) - 1, (2 * len(w_boxes)) // 3 + 1)
                        split_at = max(range(lo, hi), key=lambda k: w_boxes[k][0] - w_boxes[k - 1][2])
                        for part_boxes in (w_boxes[:split_at], w_boxes[split_at:]):
                            sub_ln = {
                                "line_box": [
                                    min(b[0] for b in part_boxes),
                                    min(b[1] for b in part_boxes),
                                    max(b[2] for b in part_boxes),
                                    max(b[3] for b in part_boxes),
                                ],
                                "word_boxes": part_boxes,
                            }
                            line_crops.append(preprocess_word_crop(deskew_line_crop(orig_img, sub_ln)))
                            crop_owner_idx.append(idx)
                    else:
                        line_crops.append(preprocess_word_crop(deskew_line_crop(orig_img, ln)))
                        crop_owner_idx.append(idx)

                finded_images = line_crops
                raw_part_texts = _recognize_crops_batched(
                    line_crops,
                    active_proc,
                    active_mod,
                    batch_size=max(4, TROCR_BATCH_SIZE // 2),
                    max_length=96,
                    num_beams=3,
                )
                merged_texts = [""] * len(lines)
                for owner_i, part_txt in zip(crop_owner_idx, raw_part_texts):
                    if part_txt.strip():
                        merged_texts[owner_i] = (merged_texts[owner_i] + " " + part_txt).strip()
                line_texts = merged_texts
            finally:
                if swapped_to_line:
                    try:
                        active_mod.to("cpu")
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        trocr_model.to(DEVICE)
                    except Exception:
                        pass

            for idx, (ln, ltext) in enumerate(zip(lines, line_texts)):
                if output_folder:
                    deskew_line_crop(orig_img, ln).save(os.path.join(output_folder, f"line_{idx}.png"))
                detected_data.append(
                    {
                        "text": ltext,
                        "raw_text": ltext,
                        "box": ln["line_box"],
                        "line_box": ln["line_box"],
                        "word_boxes": ln["word_boxes"],
                        "words_count": len(ln["word_boxes"]),
                    }
                )
        else:
            # hybrid_lines: распознаём слова внутри каждой строки с адаптивным паддингом и собираем обратно в строки
            word_crops: List[Image.Image] = []
            line_word_slices: List[Tuple[int, int]] = []
            for ln in lines:
                start_idx = len(word_crops)
                for wb in ln["word_boxes"]:
                    crop = preprocess_word_crop(crop_with_adaptive_padding(orig_img, wb))
                    word_crops.append(crop)
                line_word_slices.append((start_idx, len(word_crops)))

            finded_images = word_crops
            all_word_texts = _recognize_crops_batched(
                word_crops,
                processor,
                trocr_model,
                batch_size=TROCR_BATCH_SIZE,
                max_length=56,
                num_beams=2,
            )

            for idx, (ln, (s_i, e_i)) in enumerate(zip(lines, line_word_slices)):
                words_in_line = [w for w in all_word_texts[s_i:e_i] if w.strip()]
                raw_line_text = " ".join(words_in_line).strip()
                if output_folder:
                    deskew_line_crop(orig_img, ln).save(os.path.join(output_folder, f"line_{idx}.png"))
                detected_data.append(
                    {
                        "text": raw_line_text,
                        "raw_text": raw_line_text,
                        "box": ln["line_box"],
                        "line_box": ln["line_box"],
                        "word_boxes": ln["word_boxes"],
                        "words_count": len(ln["word_boxes"]),
                    }
                )

        timings["ocr_sec"] = round(time.perf_counter() - t_ocr0, 3)

    raw_text = "\n".join(item["raw_text"] for item in detected_data if item["raw_text"].strip()).strip()

    sep = " " if seg_mode == "legacy_yolo" else "\n"
    final_text = sep.join(item["text"] for item in detected_data if item["text"].strip()).strip()
    total_words = sum(item.get("words_count", 1) for item in detected_data)
    timings["total_sec"] = round(time.perf_counter() - t_start, 3)

    meta = {
        "timings": timings,
        "raw_text": raw_text,
        "mode": mode,
        "seg_mode": seg_mode,
        "total_words": total_words,
        "lines_count": len(detected_data),
    }
    return (finded_images, orig_img, final_text, detected_data, meta) if return_meta else (
        finded_images,
        orig_img,
        final_text,
        detected_data,
    )


def recognize_single_crop(
    processor: TrOCRProcessor,
    trocr_model: VisionEncoderDecoderModel,
    image_path: str,
    bbox_norm: Sequence[float],
    mode: str = "trocr_only",
    seg_mode: str = "kansallisarkisto",
) -> str:
    """Распознаёт один фрагмент, заданный в нормализованных координатах [ymin, xmin, ymax, xmax] (0..1000)."""
    with Image.open(image_path) as img:
        orig_img = ImageOps.exif_transpose(img.convert("RGB"))

    w, h = orig_img.size
    ymin, xmin, ymax, xmax = bbox_norm
    box = [
        (xmin / 1000.0) * w,
        (ymin / 1000.0) * h,
        (xmax / 1000.0) * w,
        (ymax / 1000.0) * h,
    ]
    raw_crop = crop_with_adaptive_padding(orig_img, box, x_ratio=0.08, y_ratio=0.12, min_pad=4)
    kans_proc, kans_mod = load_optional_kansallisarkisto()
    if seg_mode == "kansallisarkisto" and kans_mod is not None and kans_proc is not None:
        _ensure_active_ocr_device(kans_mod, [trocr_model], target_device=DEVICE)
        crop = pad_for_kansallisarkisto(raw_crop)
        raw = _recognize_crops_batched([crop], kans_proc, kans_mod, batch_size=1, max_length=96, num_beams=3)[0]
    else:
        _ensure_active_ocr_device(trocr_model, [kans_mod], target_device=DEVICE)
        crop = preprocess_word_crop(raw_crop)
        raw = _recognize_crops_batched([crop], processor, trocr_model, batch_size=1, max_length=64, num_beams=4)[0]

    return raw


if __name__ == "__main__":
    bundle, yolo_2, proc, trocr = load_models()
    os.makedirs(images_output, exist_ok=True)
    open(text_file_output, "w", encoding="utf-8").close()

    if os.path.isdir(example_images):
        for image_file in os.listdir(example_images):
            image_path = os.path.join(example_images, image_file)
            _, img_result, text_result, detected_data = detect_and_read(
                bundle,
                yolo_2,
                proc,
                trocr,
                image_path,
                conf=0.35,
                output_folder=words_output_dir,
            )
            if img_result:
                img_result.save(os.path.join(images_output, f"recognized_{image_file}"))
            if text_result:
                with open(text_file_output, "a", encoding="utf-8") as f:
                    f.write(f"=== {image_file} ===\n{text_result}\n\n")
