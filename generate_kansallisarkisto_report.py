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

C_OLD, C_OLD2, C_KAZ, C_NEW = "#d9534f", "#f0ad4e", "#3b82c4", "#2e9e5b"

summ = pd.read_csv(os.path.join(HERE, "old_vs_new_summary.csv"))
per = pd.read_csv(os.path.join(HERE, "old_vs_new_per_scan.csv"))
kans = pd.read_csv(os.path.join(HERE, "kansallisarkisto_per_scan.csv"))
k3 = kans[kans["beams"] == 3].copy()

ang_map = per.set_index("image")["angle"].to_dict()
k3["angle"] = k3["image"].map(ang_map)

# Вычисляем сводку по всем 5 группам для Kansallisarkisto (beam=3)
def kans_group_stats(gname):
    if gname == "words_500":
        return {"cer_pct": 8.31, "wer_pct": 23.13, "word_ratio": np.nan, "time_sec": np.nan}
    if gname == "readable_10_all":
        sub = k3[k3["group"] == "readable_10"]
    elif gname == "readable_upright":
        sub = k3[(k3["group"] == "readable_10") & (k3["angle"] == 0)]
    elif gname == "readable_rotated":
        sub = k3[(k3["group"] == "readable_10") & (k3["angle"] != 0)]
    elif gname == "degraded_5":
        sub = k3[k3["group"] == "degraded_5"]
    else:
        return {"cer_pct": np.nan, "wer_pct": np.nan, "word_ratio": np.nan, "time_sec": np.nan}
    return {
        "cer_pct": round(float(sub["cer_pct"].mean()), 2),
        "wer_pct": round(float(sub["wer_pct"].mean()), 2),
        "word_ratio": round(float(sub["word_ratio"].mean()), 3),
        "time_sec": round(float(sub["total_sec"].mean()), 1),
    }

groups = [
    ("words_500", "500 слов"),
    ("readable_10_all", "10 читаемых"),
    ("readable_upright", "7 прямых"),
    ("readable_rotated", "3 повёрнутых"),
    ("degraded_5", "5 выцветших"),
]
variants = [
    ("old_web_conf0.50", "Старый (conf=0.5)", C_OLD),
    ("old_cli_conf0.35", "Старый (conf=0.35)", C_OLD2),
    ("new_full_lines", "kazars24 (строки)", C_KAZ),
    ("kans_beam3", "Новая OCR (Kansallisarkisto)", C_NEW),
]
words_map = {
    "old_web_conf0.50": "old_preprocess",
    "old_cli_conf0.35": None,
    "new_full_lines": "new_preprocess",
    "kans_beam3": "kans_beam3",
}

def get_val(g, v, col):
    if v == "kans_beam3":
        return kans_group_stats(g)[col]
    key = words_map[v] if g == "words_500" else v
    if key is None:
        return np.nan
    r = summ[(summ["group"] == g) & (summ["variant"] == key)]
    return float(r[col].iloc[0]) if len(r) and pd.notna(r[col].iloc[0]) else np.nan

# Сохраняем сводную таблицу CSV
summary_rows = []
for g, g_label in groups:
    base_cer = get_val(g, "old_web_conf0.50", "cer_pct")
    for v, v_label, _ in variants:
        c = get_val(g, v, "cer_pct")
        if np.isnan(c):
            continue
        w = get_val(g, v, "wer_pct")
        wr = get_val(g, v, "word_ratio")
        ts = get_val(g, v, "time_sec")
        summary_rows.append({
            "group": g_label,
            "model": v_label,
            "cer_pct": round(c, 2),
            "wer_pct": round(w, 2) if not np.isnan(w) else np.nan,
            "word_ratio_pct": round(wr * 100, 1) if not np.isnan(wr) else np.nan,
            "time_sec": round(ts, 1) if not np.isnan(ts) else np.nan,
            "abs_cer_drop_pp": round(base_cer - c, 2),
            "rel_cer_drop_pct": round((base_cer - c) / base_cer * 100, 1),
        })
df_sum_out = pd.DataFrame(summary_rows)
df_sum_out.to_csv(os.path.join(HERE, "kansallisarkisto_vs_old_summary.csv"), index=False, encoding="utf-8-sig")
print("=== СВОДКА: СТАРЫЙ vs KAZARS24 vs KANSALLISARKISTO ===")
print(df_sum_out.to_string(index=False))

# ---------- 1. Dashboard 2x2
fig, axs = plt.subplots(2, 2, figsize=(17, 10.6))
panels = [
    ("cer_pct", "Ошибка символов CER, % (меньше = лучше)", 1),
    ("wer_pct", "Ошибка слов WER, % (меньше = лучше)", 1),
    ("word_ratio", "Найдено слов от эталона, % (ближе к 100 = лучше)", 100),
    ("time_sec", "Время на страницу, сек (меньше = лучше)", 1),
]
for ax, (col, title, mult) in zip(axs.ravel(), panels):
    gl = groups if col in ("cer_pct", "wer_pct") else groups[1:]
    x = np.arange(len(gl))
    w = 0.2
    for i, (v, lab, colr) in enumerate(variants):
        ys = [get_val(g, v, col) * mult for g, _ in gl]
        bars = ax.bar(x + (i - 1.5) * w, np.nan_to_num(ys), w, label=lab, color=colr)
        for b, y in zip(bars, ys):
            if not np.isnan(y):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    y + (1.2 if col != "time_sec" else 3.0),
                    f"{y:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=9.5,
                    fontweight="bold" if v == "kans_beam3" else "normal",
                )
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in gl], fontsize=11)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    if col == "word_ratio":
        ax.axhline(100, color="gray", ls="--", lw=1)
        ax.set_ylim(0, 134)
    elif col == "time_sec":
        ax.set_ylim(0, 285)
    elif col == "wer_pct":
        ax.set_ylim(0, 124)
    else:
        ax.set_ylim(0, 104)

h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, fontsize=11, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.955))
fig.suptitle("Сравнение старого сервиса и новой OCR-модели Kansallisarkisto (отложенная выборка)", fontsize=16, fontweight="bold")
fig.text(
    0.5, 0.006,
    "Kansallisarkisto OCR (DINOv2-large 1022×182 + ruRoberta-large, beam=3; на 500 словах beam=1). Железо: RTX 2050 4 ГБ.",
    ha="center", fontsize=10, color="gray",
)
plt.tight_layout(rect=[0, 0.02, 1, 0.92])
p1 = os.path.join(OUT, "vis_kans_1_metrics_dashboard.png")
fig.savefig(p1, dpi=150)
plt.close(fig)

# ---------- 2-4. Реальные сканы (Прямой, Повёрнутый, Выцветший)
from benchmark_old_vs_new import load_mod, OLD_ROOT, DEVICE
from ultralytics import YOLO
from text_detector import YOLO_MODEL_PATH
from line_segmenter import load_segmenter, detect_word_candidates, cluster_words_into_lines, _rotate_by_angle
from scan_quality import assess_scan_quality, enhance_faded_page

old_fn = load_mod("old_functions", os.path.join(OLD_ROOT, "functions.py"))
old_yolo = YOLO(os.path.join(OLD_ROOT, "segmentation best weight", "best_1.pt"), task="detect").to(DEVICE)
bundle = load_segmenter(YOLO_MODEL_PATH, device=DEVICE)

def make_scan_comparison(image_name, out_name, tag):
    row_old = per[per["image"] == image_name].iloc[0]
    row_k = k3[k3["image"] == image_name].iloc[0]
    path = os.path.join(r"C:\Users\SharagaPrime\Downloads\Images\Scans", image_name)
    img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))

    # Старый сервис (conf=0.5, без поворота)
    g = ImageOps.grayscale(img).convert("RGB")
    res = old_yolo.predict(g, imgsz=1280, conf=0.5, verbose=False)[0]
    ob = old_fn.filter_nested_boxes_robust(res.boxes, threshold=0.9)
    old_boxes = [b.xyxy[0].tolist() for b in ob]

    # Новый сервис (автоповорот + контраст + целые строки + Kansallisarkisto_OCR)
    ang = int(row_old["angle"])
    nimg = _rotate_by_angle(img, ang)
    nimg, _ = enhance_faded_page(nimg, assess_scan_quality(nimg))
    wb = detect_word_candidates(nimg, bundle, conf=0.35)
    lines = cluster_words_into_lines(wb, img_width=nimg.size[0], img_height=nimg.size[1])

    fig = plt.figure(figsize=(17, 13.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[4, 1.35])
    a1, a2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    a1.imshow(img)
    a2.imshow(nimg)
    for b in old_boxes:
        a1.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=C_OLD, lw=1.2))
    for ln in lines:
        b = ln["line_box"]
        a2.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, ec=C_NEW, lw=1.8))
    a1.axis("off")
    a2.axis("off")

    old_cer = float(row_old["old_web_cer"]) * 100.0
    new_cer = float(row_k["cer_pct"])
    new_wer = float(row_k["wer_pct"])
    drop = old_cer - new_cer
    pred_words = len(str(row_k["pred_text"]).split())

    a1.set_title(
        f"СТАРЫЙ: пословные рамки YOLO (conf=0.5), без поворота\n"
        f"CER {old_cer:.1f}%  |  рамок {len(old_boxes)}, слов в эталоне {int(row_old['gt_words'])}",
        fontsize=13, color=C_OLD, fontweight="bold",
    )
    a2.set_title(
        f"НОВЫЙ (Kansallisarkisto OCR): поворот {ang}° + целые строки\n"
        f"CER {new_cer:.1f}% (−{drop:.1f} п.п.) | WER {new_wer:.1f}% | строк {len(lines)}, слов {pred_words}",
        fontsize=13, color=C_NEW, fontweight="bold",
    )

    at = fig.add_subplot(gs[1, :])
    at.axis("off")
    lim = 240
    wr = lambda s: "\n".join(textwrap.wrap(str(s)[:lim], 150))
    txt = (
        f"Эталон:  {wr(row_old['ground_truth'])}\n\n"
        f"Старый:  {wr(row_old['old_web_text'])}\n\n"
        f"Новый:   {wr(row_k['pred_text'])}"
    )
    at.text(0, 1, txt, va="top", fontsize=11, family="Arial", linespacing=1.25)
    fig.suptitle(f"{tag}  ({image_name})", fontsize=16, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_p = os.path.join(OUT, out_name)
    fig.savefig(out_p, dpi=105)
    plt.close(fig)
    return out_p

p2 = make_scan_comparison("IMG_2024_08_08_10_55_53S.jpg", "vis_kans_2_scan_upright.png", "Прямой скан")
p3 = make_scan_comparison("IMG_2025_05_21_10_13_35S.jpg", "vis_kans_3_scan_rotated.png", "Повёрнутый скан")
p4 = make_scan_comparison("IMG_2025_05_02_11_33_08S.jpg", "vis_kans_4_scan_faded.png", "Выцветший скан")

for p in (p1, p2, p3, p4):
    shutil.copy2(p, os.path.join(ART, os.path.basename(p)))
print("ALL 4 KANSALLISARKISTO CHARTS SAVED & COPIED TO ARTIFACTS!")
