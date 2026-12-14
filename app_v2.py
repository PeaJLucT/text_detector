import base64
import io
import json
import os
import tempfile
import traceback
import uuid

from flask import Flask, jsonify, render_template, request, send_file
from flask_cors import CORS
from PIL import Image
import torch
from werkzeug.utils import secure_filename

from text_detector import (
    DEVICE,
    KANSALLISARKISTO_MODEL_PATH,
    TROCR_LINE_MODEL_PATH,
    TROCR_MODEL_PATH,
    YOLO_MODEL_PATH,
    detect_and_read,
    load_models,
    load_optional_kansallisarkisto,
    load_optional_line_trocr,
    recognize_single_crop,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DIST_DIR = os.path.join(BASE_DIR, "dist")

app = Flask(__name__, static_folder=DIST_DIR, static_url_path="")
CORS(app)

app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = tempfile.gettempdir()

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
VALID_MODES = {"trocr_only"}
VALID_SEG_MODES = {"kansallisarkisto", "full_lines", "hybrid_lines", "legacy_yolo"}

# Глобальные переменные для предзагруженных моделей
yolo_model = None
yolo_model_2 = None
processor = None
trocr_model = None


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(image: Image.Image) -> str:
    buffered = io.BytesIO()
    image.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode("ascii")
    return f"data:image/png;base64,{img_str}"


def ensure_models_loaded() -> None:
    global yolo_model, yolo_model_2, processor, trocr_model
    if yolo_model is None:
        yolo_model, yolo_model_2, processor, trocr_model = load_models(
            trocr_model_path=TROCR_MODEL_PATH,
        )


@app.route("/")
def index():
    return app.send_static_file("index.html")


@app.route("/health", methods=["GET"])
def health():
    ensure_models_loaded()
    line_proc, line_mod = load_optional_line_trocr()
    kans_proc, kans_mod = load_optional_kansallisarkisto()
    gpu_info = {
        "device": DEVICE,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    return jsonify(
        {
            "ok": True,
            "gpu": gpu_info,
            "models": {
                "yolo_loaded": getattr(yolo_model, "yolo_model", None) is not None,
                "craft_loaded": getattr(yolo_model, "craft_reader", None) is not None,
                "trocr_loaded": trocr_model is not None,
                "line_trocr_available": line_mod is not None and line_proc is not None,
                "kansallisarkisto_available": kans_mod is not None and kans_proc is not None,
            },
        }
    )


@app.route("/upload", methods=["POST"])
def upload_file():
    ensure_models_loaded()

    if "file" not in request.files:
        return jsonify({"error": "Файл не найден"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "Файл не выбран"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": "Неподдерживаемый формат файла"}), 400

    temp_path = None
    try:
        filename = secure_filename(file.filename) or "upload.png"
        temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex}_{filename}")
        file.save(temp_path)

        conf = float(request.form.get("conf", 0.35))
        mode = request.form.get("mode", "trocr_only")
        seg_mode = request.form.get("seg_mode", "kansallisarkisto")
        rotate = request.form.get("rotate", "auto")
        if mode not in VALID_MODES:
            mode = "trocr_only"
        if seg_mode not in VALID_SEG_MODES:
            seg_mode = "kansallisarkisto"

        print(f"Обработка: {filename} | seg_mode={seg_mode} | mode={mode} | rotate={rotate} | conf={conf}")
        finded_images, image_with_boxes, final_text, detected_data, meta = detect_and_read(
            yolo_model,
            yolo_model_2,
            processor,
            trocr_model,
            temp_path,
            conf=conf,
            output_folder="",
            seg_mode=seg_mode,
            mode=mode,
            return_meta=True,
            rotate=rotate,
        )

        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        if image_with_boxes is None:
            return jsonify({"error": "Ошибка при обработке изображения"}), 500

        img_width, img_height = image_with_boxes.size

        if not final_text.strip() and len(finded_images) > 0:
            final_text = "Текст не распознан. Попробуйте изменить параметр уверенности."
        elif not final_text.strip() and len(finded_images) == 0:
            final_text = "Слова не найдены на изображении."

        image_base64 = image_to_base64(image_with_boxes)

        lines_list = []
        for item in detected_data:
            raw_box = item["box"]
            xmin = max(0, min(1000, int((raw_box[0] / img_width) * 1000)))
            ymin = max(0, min(1000, int((raw_box[1] / img_height) * 1000)))
            xmax = max(0, min(1000, int((raw_box[2] / img_width) * 1000)))
            ymax = max(0, min(1000, int((raw_box[3] / img_height) * 1000)))

            lines_list.append(
                {
                    "text": item["text"],
                    "raw_text": item.get("raw_text", item["text"]),
                    "boundingBox": [ymin, xmin, ymax, xmax],
                    "words_count": item.get("words_count", 1),
                }
            )

        return jsonify(
            {
                "success": True,
                "text": final_text,
                "raw_text": meta.get("raw_text", final_text),
                "image": image_base64,
                "words_count": meta.get("total_words", len(lines_list)),
                "lines_count": len(lines_list),
                "lines": lines_list,
                "mode": mode,
                "seg_mode": seg_mode,
                "orientation_deg": meta.get("timings", {}).get("orientation_deg", 0),
                "quality": meta.get("timings", {}).get("quality", {}),
                "enhanced": meta.get("timings", {}).get("enhanced", False),
                "timings": meta.get("timings", {}),
            }
        )
    except Exception as exc:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        traceback.print_exc()
        return jsonify({"error": f"Ошибка обработки: {exc}"}), 500


@app.route("/recognize_crop", methods=["POST"])
def recognize_crop():
    ensure_models_loaded()

    if "file" not in request.files:
        return jsonify({"error": "Файл не найден"}), 400
    file = request.files["file"]
    if not file.filename or not allowed_file(file.filename):
        return jsonify({"error": "Некорректный файл"}), 400

    bbox_raw = request.form.get("boundingBox")
    if not bbox_raw:
        return jsonify({"error": "Не передан boundingBox"}), 400

    temp_path = None
    try:
        bbox = json.loads(bbox_raw) if isinstance(bbox_raw, str) else bbox_raw
        if not isinstance(bbox, list) or len(bbox) != 4:
            return jsonify({"error": "boundingBox должен быть [ymin, xmin, ymax, xmax]"}), 400

        mode = request.form.get("mode", "trocr_only")
        seg_mode = request.form.get("seg_mode", "kansallisarkisto")
        if mode not in VALID_MODES:
            mode = "trocr_only"
        if seg_mode not in VALID_SEG_MODES:
            seg_mode = "kansallisarkisto"

        filename = secure_filename(file.filename) or "crop.png"
        temp_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{uuid.uuid4().hex}_{filename}")
        file.save(temp_path)

        text = recognize_single_crop(processor, trocr_model, temp_path, bbox, mode=mode, seg_mode=seg_mode)
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

        return jsonify({"success": True, "text": text, "mode": mode})
    except Exception as exc:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
        traceback.print_exc()
        return jsonify({"error": f"Ошибка распознавания фрагмента: {exc}"}), 500


@app.route("/download", methods=["POST"])
def download_text():
    try:
        text = (request.json or {}).get("text", "")
        if not text:
            return jsonify({"error": "Текст пуст"}), 400

        temp_file = io.BytesIO()
        temp_file.write(text.encode("utf-8"))
        temp_file.seek(0)

        return send_file(
            temp_file,
            mimetype="text/plain; charset=utf-8",
            as_attachment=True,
            download_name="recognized_text.txt",
        )
    except Exception as exc:
        return jsonify({"error": f"Ошибка при создании файла: {exc}"}), 500


if __name__ == "__main__":
    if not os.path.exists(YOLO_MODEL_PATH):
        print("=" * 60)
        print("⚠️  ВНИМАНИЕ: Модель YOLO не найдена!")
        print(f"Ожидаемый путь: {os.path.abspath(YOLO_MODEL_PATH)}")
        print("=" * 60)
        raise SystemExit(1)

    has_kans = os.path.isdir(KANSALLISARKISTO_MODEL_PATH) and os.path.exists(
        os.path.join(KANSALLISARKISTO_MODEL_PATH, "config.json")
    )
    has_trocr = os.path.isdir(TROCR_MODEL_PATH) and os.path.exists(
        os.path.join(TROCR_MODEL_PATH, "config.json")
    )
    if not has_kans and not has_trocr:
        print("=" * 60)
        print("⚠️  ВНИМАНИЕ: OCR-модель не найдена!")
        print(f"Ожидаемый путь: {os.path.abspath(KANSALLISARKISTO_MODEL_PATH)}")
        print("=" * 60)
        raise SystemExit(1)

    print("Загрузка моделей...")
    ensure_models_loaded()
    print("✅ Модели загружены успешно!")
    print("Запуск веб-сервера на http://localhost:5000")
    app.run(debug=False, host="0.0.0.0", port=5000, use_reloader=False)
