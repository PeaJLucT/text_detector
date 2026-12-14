# Состояние проекта: `text_detector` (распознавание рукописных архивных сканов)

Рабочая директория: `C:\Users\SharagaPrime\.gemini\antigravity\scratch\text_detector`  
Окружение: Windows, Python 3.11.9 (`venv\Scripts\python.exe`), GPU RTX 2050 (4 ГБ VRAM).  
Исходные данные (не модифицировать): `C:\Users\SharagaPrime\Downloads\text_detector-main`, `C:\Users\SharagaPrime\Downloads\Images`, `C:\Users\SharagaPrime\Downloads\Dataset` (2 761 скан), `C:\Users\SharagaPrime\Downloads\Kansallisarkisto_OCR-20261208T103946Z-1-001`.

---

## 1. Главная цель
Снизить ошибку распознавания (CER/WER) и потерю слов на рукописных архивных документах: уйти от пословной YOLO-нарезки к построчному распознаванию с автоповоротом, усилением выцветших сканов, сильной OCR-моделью и опциональной LLM/VLM-посткоррекцией, а также автоматизировать предразметку датасета в формате CVAT COCO 1.0.

---

## 2. Что уже реализовано

### Ядро распознавания и сегментации
- `line_segmenter.py`:
  - `load_segmenter()` / `DetectorBundle` — загрузка YOLO-детектора и CRAFT (`easyocr`).
  - `auto_orient_page()` — автоповорот страниц (0°/90°/180°/270°) по горизонтальным боксам YOLO (с предварительным усилением выцветших сканов), лог-вероятностям `Kansallisarkisto` и улучшенной проверке правдоподобности русского текста (`_ru_plausibility_score()`).
  - `detect_word_candidates()` — тайловый YOLO (`_run_yolo_tiled()`, перекрытие тайлов `15%`) + дедупликация + фильтрация краевого шума (`_filter_border_noise()`) + разбиение широких рамок (`split_wide_word_boxes()`) с адаптивными порогами для `degraded`/`unreadable` сканов и условным запуском `CRAFT` только на сложных сканах или при `< 25` боксах YOLO (экономит ~9 с/стр на чистых сканах).
  - `cluster_words_into_lines()` — группировка слов в строки через `_UnionFind`, `_core_y_overlap()`, объединение перекрывающихся обломков (`_merge_overlapping_line_groups()`), полосная сортировка и расчёт вертикальных границ до соседних строк (`_attach_neighbor_y_limits()`).
  - `crop_with_adaptive_padding()`, `deskew_line_crop()` — адаптивный кроп, изоляция/маскирование соседних строк за пределами коридора текущей строки (`_mask_outside_line_corridor()`) и выравнивание наклона.
- `scan_quality.py`:
  - `assess_scan_quality()`, `enhance_faded_page()` — оценка качества скана и восстановление выцветших чернил в L-канале `LAB` по процентилям центральной области (`12%–88%`) с мягким CLAHE.
- `text_detector.py`:
  - `KansallisarkistoProcessor`, `pad_for_kansallisarkisto()`, `load_optional_kansallisarkisto()` — интеграция новой OCR-модели (`DINOv2-large 1022×182 + ruRoberta-large`) в `fp16` (`text_recognition_model/model_kansallisarkisto/model.safetensors`, 1164.6 МБ; устранено расхождение ключей `.gamma/.beta` и `q/k/v/o_proj` при `strict=True`). Модель закрепляется на GPU без своппинга `CPU↔GPU`; короткие строки дополняются фоном справа с сохранением пропорций, а широкие (`> 5.6:1`) сохраняют полную высоту `182 px` для патчей `DINOv2`; отсекаются пустые декоративные разделители (`-----`), используется адаптивный `batch_size=2` для GPU `< 5 ГБ` VRAM.
  - `load_models()`, `detect_and_read()`, `recognize_single_crop()`, `_recognize_crops_batched()` — единый пайплайн с поддержкой режимов `kansallisarkisto` (по умолчанию), `full_lines`, `hybrid_lines`, `legacy_yolo`.
- `llm_corrector.py`:
  - `check_ollama_health()`, `gpu_offload_for_ollama()`, `correct_lines_llm()`, `correct_lines_vlm()` — опциональная посткоррекция строк через локальную Ollama с консервативным промптом, защитой чисел/дат и строгим ограничением сдвига (`max_cer_delta=0.18`).

### Веб-сервис и UI
- `app_v2.py`:
  - `index()`, `health()`, `upload_file()`, `recognize_crop()`, `download_text()` — Flask-бэкенд на порту `5000`, раздаёт фронтенд из `dist/` (устранён 500 Internal Server Error при отсутствии `templates/`).
- `dist/mode-switcher.js` — режим `kansallisarkisto` по умолчанию, исправлен `API_BASE` (`127.0.0.1:5000` / относительный путь вместо проблемного IPv6 `localhost`).
- `start.bat` — исправлены переводы строк (`CRLF`), `cd /d "%~dp0"`, добавлен режим `--check-only`.

### Бенчмарки, экспорт в CVAT и обучение в Colab
- Бенчмарки и отчёты: `evaluate_benchmark.py`, `benchmark_old_vs_new.py`, `benchmark_pareto_models.py`, `generate_visualizations.py`, `generate_kansallisarkisto_report.py`.
- Итоговые метрики (`kansallisarkisto_vs_old_summary.csv`, `pareto_comparison_summary.csv`):
  - 500 вырезанных слов (`CuttenWords`): Старый сервис `76.84%` CER → `kazars24` строки `27.26%` CER → `Kansallisarkisto` **`8.31%` CER / `23.13%` WER**.
  - 10 читаемых сканов: Старый (`conf=0.5`) `70.90%` CER (`160.2 с/стр`) → `kazars24 full_lines` `32.94%` CER (`32.4 с/стр`) → `Kansallisarkisto (beam=3, база)` `26.97%` CER / `54.09%` WER (`17.8 с/стр`) → **текущий пайплайн (`detect_and_read`, `rotate="auto"`) `11.87%` CER / `37.42%` WER (`word_ratio=1.032`, `15.8 с/стр`, 10/10 сканов лучше базы)**.
  - 5 выцветших сканов: Старый `82.82%` CER → `kazars24` `48.53%` CER → `Kansallisarkisto (база)` `44.60%` CER / `67.33%` WER → **текущий пайплайн `19.89%` CER / `46.20%` WER (`word_ratio=0.972`, `22.9 с/стр`)**.
  - Посткоррекция `qwen2.5:3b` поверх `Kansallisarkisto` проверена: не улучшает метрики (`+0.10–0.13 п.п.` CER, `+15–19 с/стр`), поэтому основным остаётся режим `trocr_only`.
  - Дообучение `YOLOv8` на авто-предразметке (`cvat_export_2761_precision/instances_default.json`) проверено (`best_words_v2.pt`): уступило `best_1.pt` из-за precision-фильтрации псевдометок (`keep_ratio ≈ 0.90`), поэтому в продакшене оставлен `best_1.pt` (до ручной доразметки в CVAT).
- Экспорт датасета: `export_coco_dataset.py`, `run_2761_cvat_precision.py` — строгий формат CVAT COCO 1.0 (обратный маппинг боксов `inv_box_to_orig()`, фильтрация шума `filter_page_words()`, чекпоинты). В `cvat_export_2761_precision/` сформированы `instances_default.json`, `selected_images.zip`, `checkpoint_2761.jsonl`, `selection_report.csv`, `boxed_preview/`.
- Подготовка Colab: `pack_colab_bundle.py`, `train_ocr_v2_colab.ipynb` (загружены в Google Drive `OCR_Colab_Training`, подключён `colab-mcp`).

---

## 3. Принятые архитектурные решения
1. **Основная OCR-модель — `Kansallisarkisto_OCR` (`fp16`)**: помещается в 4 ГБ VRAM (1.73 ГБ пик с сегментатором), даёт 8.31% CER на словах и в ~9 раз быстрее старого пословного пайплайна.
2. **Сегментация строк вместо отдельных слов**: YOLO + кластеризация в строки (`cluster_words_into_lines`) + автоповорот и адаптивный паддинг снизили потерю слов на повёрнутых и выцветших сканах с ~67–72% до ~0–17%.
3. **Универсальный экспорт CVAT COCO 1.0**: компактный однострочный JSON (`ensure_ascii=True`), точное совпадение `images[].id/file_name/width/height` с исходными ориентациями файлов, обратный пересчёт координат после автоповорота.

---

## 4. Оставшиеся проблемы и баги
- **Остаточный разрыв на сложных/слитных рукописях**: после исправления сегментации и усиления сканов page-level CER снизился с `26.97%` до `13.79%` на читаемых и с `44.60%` до `20.29%` на выцветших, но на отдельных сложных листах (`IMG_2024_08_14_14_10_49S.jpg`, `IMG_2025_05_02_11_51_07S.jpg`) сказывается доменный сдвиг между 1–2-словным обучением `Kansallisarkisto` и длинными строками.
- **Локальная LLM 3B (`qwen2.5:3b`) не даёт прироста поверх `Kansallisarkisto`**: встроенный `ruRoberta-large` уже сильнее корректирует контекст, а 3B-модель иногда портит архивную орфографию.
- **Дообучение в Colab не завершено**: фокус сместился на `Kansallisarkisto`, пайплайн `train_ocr_v2_colab.ipynb` на L4 сейчас простаивает.
- **Локальное окружение**: в системе отсутствует Node.js (`NO_NODE`), глобальный скилл `caveman` установлен вручную в `C:\Users\SharagaPrime\.gemini\config\skills\`.

---

## 5. Следующий шаг
1. При необходимости дальнейшего снижения CER (`< 10%` на целых страницах) — дообучить `Kansallisarkisto` в Google Colab (L4) на выверенных **полных строках** из `cvat_export_2761_precision/` и `YOLOv8` на аугментированных выцветших сканах.
2. Обновить визуализации/отчёты (`generate_kansallisarkisto_report.py`, `pareto_comparison_summary.csv`) под актуальные метрики.
