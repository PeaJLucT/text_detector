import sys
sys.dont_write_bytecode = True
import os, shutil, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "visualizations")
ART = r"C:\Users\SharagaPrime\.gemini\antigravity\brain\62e70c43-b6e2-45ef-9a13-9cf84196678d"
os.makedirs(OUT, exist_ok=True)
for f in ("arial.ttf", "arialbd.ttf"):
    font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

C_OLD, C_OLD2, C_NEW, C_LLM = "#d9534f", "#f0ad4e", "#2e9e5b", "#3b82c4"
summ = pd.read_csv(os.path.join(HERE, "old_vs_new_summary.csv"))
per = pd.read_csv(os.path.join(HERE, "old_vs_new_per_scan.csv"))
words = pd.read_csv(os.path.join(HERE, "old_vs_new_words_500.csv"))

# ---------- 1. dashboard
groups = [("words_500", "500 слов"), ("readable_10_all", "10 читаемых"), ("readable_upright", "7 прямых"),
          ("readable_rotated", "3 повёрнутых"), ("degraded_5", "5 выцветших")]
variants = [("old_web_conf0.50", "Старый (conf=0.5)", C_OLD), ("old_cli_conf0.35", "Старый (conf=0.35)", C_OLD2),
            ("new_full_lines", "Новый (full_lines)", C_NEW), ("new_full_lines_llm", "Новый + LLM", C_LLM)]
words_map = {"old_web_conf0.50": "old_preprocess", "old_cli_conf0.35": None,
             "new_full_lines": "new_preprocess", "new_full_lines_llm": None}


def val(g, v, col):
    key = words_map[v] if g == "words_500" else v
    if key is None:
        return np.nan
    r = summ[(summ.group == g) & (summ.variant == key)]
    return float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else np.nan


# word ratio in % for pages
fig, axs = plt.subplots(2, 2, figsize=(17, 10.5))
panels = [("cer_pct", "Ошибка символов CER, % (меньше = лучше)", 1, 0),
          ("wer_pct", "Ошибка слов WER, % (меньше = лучше)", 1, 0),
          ("word_ratio", "Найдено слов от эталона, % (ближе к 100 = лучше)", 100, 0),
          ("time_sec", "Время на страницу, сек (меньше = лучше)", 1, 0)]
for ax, (col, title, mult, _) in zip(axs.ravel(), panels):
    gl = groups if col in ("cer_pct", "wer_pct") else groups[1:]
    x = np.arange(len(gl))
    w = 0.2
    for i, (v, lab, colr) in enumerate(variants):
        ys = [val(g, v, col) * mult for g, _ in gl]
        bars = ax.bar(x + (i - 1.5) * w, np.nan_to_num(ys), w, label=lab, color=colr)
        for b, y in zip(bars, ys):
            if not np.isnan(y):
                ax.text(b.get_x() + b.get_width() / 2, y + 1, f"{y:.0f}" if col != "time_sec" else f"{y:.0f}",
                        ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in gl], fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    if col == "word_ratio":
        ax.axhline(100, color="gray", ls="--", lw=1)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, fontsize=11, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Сравнение старого и нового сервиса (отложенная выборка)", fontsize=16, fontweight="bold")
fig.text(0.5, 0.005, "Слова: у режимов conf=0.35 и LLM для 500 слов значений нет (пословный тест). Время: RTX 2050 4 ГБ.",
         ha="center", fontsize=10, color="gray")
plt.tight_layout(rect=[0, 0.02, 1, 0.92])
fig.savefig(os.path.join(OUT, "vis_1_metrics_dashboard.png"), dpi=150)
plt.close(fig)
if "--only-chart" in sys.argv:
    shutil.copy(os.path.join(OUT, "vis_1_metrics_dashboard.png"), os.path.join(ART, "vis_1_metrics_dashboard.png"))
    print("chart done")
    sys.exit(0)

# ---------- models for scans
from benchmark_old_vs_new import load_mod, OLD_ROOT, DEVICE
from ultralytics import YOLO
from text_detector import YOLO_MODEL_PATH, preprocess_word_crop as new_prep
from line_segmenter import load_segmenter, detect_word_candidates, cluster_words_into_lines, _rotate_by_angle
from scan_quality import assess_scan_quality, enhance_faded_page

old_fn = load_mod("old_functions", os.path.join(OLD_ROOT, "functions.py"))
old_td = load_mod("old_td", os.path.join(OLD_ROOT, "text_detector.py"))
old_yolo = YOLO(os.path.join(OLD_ROOT, "segmentation best weight", "best_1.pt"), task="detect")
old_yolo.to(DEVICE)
bundle = load_segmenter(YOLO_MODEL_PATH, device=DEVICE)

# ---------- 2. word preprocess
cand = words[(words.old_cer >= 0.6) & (words.cer == 0.0) & (words.ground_truth.astype(str).str.len() >= 5)]
cand = cand.sample(n=min(6, len(cand)), random_state=3)
fig, axs = plt.subplots(len(cand), 3, figsize=(13, 2.1 * len(cand) + 1))
heads = ["Исходный кроп + эталон", "Старая предобработка → ответ старого", "Новая предобработка → ответ нового"]
for r, (_, row) in enumerate(cand.iterrows()):
    img = Image.open(row.image_path).convert("RGB")
    ims = [img, old_td.preprocess_word_crop(img), new_prep(img)]
    caps = [f"эталон: {row.ground_truth}", f"«{row.old_pred}»  CER {row.old_cer * 100:.0f}%",
            f"«{row.predicted}»  CER {row.cer * 100:.0f}%"]
    cols = ["black", C_OLD, C_NEW]
    for c in range(3):
        ax = axs[r, c]
        ax.imshow(ims[c])
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(caps[c], fontsize=12, color=cols[c], fontweight="bold")
        if r == 0:
            ax.text(0.5, 1.45, heads[c], transform=ax.transAxes, ha="center", fontsize=12, color="gray")
fig.suptitle("Слова: старая предобработка портит штрихи, новая сохраняет", fontsize=15, fontweight="bold", y=0.995)
plt.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(OUT, "vis_2_word_preprocess.png"), dpi=130)
plt.close(fig)


# ---------- 3-5 scans
def scan_fig(fname, image, out_name, tag):
    row = per[per.image == image].iloc[0]
    path = os.path.join(r"C:\Users\SharagaPrime\Downloads\Images\Scans", image)
    img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
    # old
    g = ImageOps.grayscale(img).convert("RGB")
    res = old_yolo.predict(g, imgsz=1280, conf=0.5, verbose=False)[0]
    ob = old_fn.filter_nested_boxes_robust(res.boxes, threshold=0.9)
    old_boxes = [b.xyxy[0].tolist() for b in ob]
    # new
    ang = int(row.angle)
    nimg = _rotate_by_angle(img, ang)
    nimg, _ = enhance_faded_page(nimg, assess_scan_quality(nimg))
    wb = detect_word_candidates(nimg, bundle, conf=0.35)
    lines = cluster_words_into_lines(wb, img_width=nimg.size[0], img_height=nimg.size[1])
    fig = plt.figure(figsize=(17, 13))
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.3])
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    a1.imshow(img); a2.imshow(nimg)
    for b in old_boxes:
        a1.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=C_OLD, lw=1.2))
    for ln in lines:
        b = ln["line_box"]
        a2.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=C_NEW, lw=1.8))
    for a in (a1, a2):
        a.axis("off")
    a1.set_title(f"СТАРЫЙ: пословные рамки YOLO (conf=0.5), без поворота\nCER {row.old_web_cer * 100:.1f}%  |  рамок {len(old_boxes)}, слов в эталоне {int(row.gt_words)}",
                 fontsize=13, color=C_OLD, fontweight="bold")
    d = (row.old_web_cer - row.new_full_lines_cer) * 100
    a2.set_title(f"НОВЫЙ: поворот {ang}° + строки (full_lines)\nCER {row.new_full_lines_cer * 100:.1f}% (−{d:.1f} п.п.)  |  строк {len(lines)}, слов распознано {int(row.new_full_lines_words)}",
                 fontsize=13, color=C_NEW, fontweight="bold")
    at = fig.add_subplot(gs[1, :]); at.axis("off")
    n = 230
    wr = lambda s: "\n".join(textwrap.wrap(str(s)[:n], 150))
    txt = (f"Эталон:   {wr(row.ground_truth)}\n\nСтарый:   {wr(row.old_web_text)}\n\nНовый:     {wr(row.new_full_lines_text)}")
    at.text(0, 1, txt, va="top", fontsize=11, family="Arial", linespacing=1.25)
    fig.suptitle(f"{tag}  ({image})", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(OUT, out_name), dpi=100)
    plt.close(fig)


scan_fig(None, "IMG_2024_08_08_10_55_53S.jpg", "vis_3_scan_upright.png", "Прямой скан")
scan_fig(None, "IMG_2025_05_21_10_13_35S.jpg", "vis_4_scan_rotated.png", "Повёрнутый скан")
scan_fig(None, "IMG_2025_05_02_11_33_08S.jpg", "vis_5_scan_faded.png", "Выцветший скан")

for f in os.listdir(OUT):
    if f.endswith(".png"):
        shutil.copy(os.path.join(OUT, f), os.path.join(ART, f))
print("done", os.listdir(OUT))
