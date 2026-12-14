from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

sys.dont_write_bytecode = True

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from jiwer import cer, wer
from safetensors.torch import load_file
from transformers import AutoConfig, AutoImageProcessor, AutoTokenizer, VisionEncoderDecoderModel

from evaluate_benchmark import _load_manifest_dataset, normalize_text
from line_segmenter import (
    _rotate_by_angle,
    cluster_words_into_lines,
    deskew_line_crop,
    detect_word_candidates,
    load_segmenter,
)
from scan_quality import assess_scan_quality, enhance_faded_page
from text_detector import YOLO_MODEL_PATH, preprocess_word_crop

HERE = Path(__file__).resolve().parent
RD = HERE / "real_dataset"
KANS_DIR = Path(r"C:\Users\SharagaPrime\Downloads\Kansallisarkisto_OCR-20261208T103946Z-1-001\Kansallisarkisto_OCR\best_model")
VIS_DIR = HERE / "visualizations"
ART_DIR = Path(r"C:\Users\SharagaPrime\.gemini\antigravity\brain\62e70c43-b6e2-45ef-9a13-9cf84196678d")
VIS_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def load_kansallisarkisto(model_dir: Path, device: str = DEVICE):
    cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    img_proc = AutoImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = VisionEncoderDecoderModel(cfg)
    raw_sd = load_file(str(model_dir / "model-002.safetensors"))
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
    model.load_state_dict(fixed_sd, strict=True)
    if device.startswith("cuda"):
        model.half()
    model.to(device).eval()
    return img_proc, tok, model


@torch.inference_mode()
def recognize_batch(crops: List[Image.Image], img_proc, tok, model, batch_size: int = 4, num_beams: int = 1) -> List[str]:
    out: List[str] = []
    dtype = next(model.parameters()).dtype
    for i in range(0, len(crops), batch_size):
        batch = [c.convert("RGB") for c in crops[i : i + batch_size]]
        pv = img_proc(batch, return_tensors="pt").pixel_values.to(DEVICE, dtype=dtype)
        ids = model.generate(pv, max_new_tokens=110, num_beams=num_beams, early_stopping=(num_beams > 1))
        out.extend([t.strip() for t in tok.batch_decode(ids, skip_special_tokens=True)])
    return out


def pad_to_wide_canvas(crop: Image.Image) -> Image.Image:
    """Мягкая предобработка без сжатия: для одиночных слов/коротких строк избегаем дикого растяжения по ширине."""
    im = preprocess_word_crop(crop).convert("RGB")
    w, h = im.size
    # Kansallisarkisto обучена на строках 1022x182 (aspect ~5.6). Если кроп очень узкий (1 слово),
    # дополним его фоном справа, чтобы буквы не растягивались в 5 раз по ширине.
    target_min_aspect = 3.2
    if w / max(1, h) < target_min_aspect:
        arr = np.array(im)
        bg = tuple(int(c) for c in np.median(np.concatenate([arr[0, :, :], arr[-1, :, :]], axis=0), axis=0))
        new_w = int(round(h * target_min_aspect))
        canvas = Image.new("RGB", (new_w, h), bg)
        canvas.paste(im, (0, 0))
        return canvas
    return im


def compute_pareto_front(df: pd.DataFrame, x_col: str, y_col: str) -> List[bool]:
    """Точка недоминируема, если нет другой точки с (x <= xi and y <= yi) и хотя бы одним строгим неравенством."""
    xs = df[x_col].values
    ys = df[y_col].values
    is_pareto = []
    for i in range(len(df)):
        dominated = False
        for j in range(len(df)):
            if i == j:
                continue
            if xs[j] <= xs[i] and ys[j] <= ys[i] and (xs[j] < xs[i] or ys[j] < ys[i]):
                dominated = True
                break
        is_pareto.append(not dominated)
    return is_pareto


def main():
    print("Загрузка Kansallisarkisto_OCR (DINOv2-large 1022x182 + ruRoberta-large)...", flush=True)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    img_proc, tok, model = load_kansallisarkisto(KANS_DIR, device=DEVICE)
    vram_model_gb = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    print(f"Модель загружена! VRAM весов: {vram_model_gb:.2f} ГБ", flush=True)

    # 1. Замер на 500 отдельных словах CuttenWords
    wdf = pd.read_csv(HERE / "real_words_eval_words.csv")
    t0 = time.perf_counter()
    word_crops = [pad_to_wide_canvas(Image.open(p)) for p in wdf["image_path"]]
    w_preds = recognize_batch(word_crops, img_proc, tok, model, batch_size=6, num_beams=1)
    w_sec = time.perf_counter() - t0
    w_cers = [float(cer(str(g), p)) if p.strip() else 1.0 for g, p in zip(wdf["ground_truth"], w_preds)]
    w_wers = [float(wer(str(g), p)) if p.strip() else 1.0 for g, p in zip(wdf["ground_truth"], w_preds)]
    print(
        f"[500 слов] Kansallisarkisto (beam=1): CER={np.mean(w_cers)*100:.2f}% | "
        f"WER={np.mean(w_wers)*100:.2f}% | {w_sec:.1f}s ({w_sec/len(wdf)*1000:.1f} ms/word)",
        flush=True,
    )

    # 2. Замер на 15 отложенных сканах (10 readable + 5 degraded)
    per_old = pd.read_csv(HERE / "old_vs_new_per_scan.csv")
    angle_map = per_old.set_index("image")["angle"].to_dict()
    bundle = load_segmenter(YOLO_MODEL_PATH, device=DEVICE)

    eval_sets = [
        ("readable_10", _load_manifest_dataset(str(RD / "eval_readable_scans.csv"))),
        ("degraded_5", _load_manifest_dataset(str(RD / "eval_degraded_scans.csv"))),
    ]

    # Предварительно сегментируем страницы на целые строки (Kansallisarkisto 1022x182 читает целые строки без деления!)
    prepared = []
    for grp_name, samples in eval_sets:
        for img_path, gt_raw in samples:
            fn = os.path.basename(img_path)
            t_s0 = time.perf_counter()
            im = ImageOps.exif_transpose(Image.open(img_path).convert("RGB"))
            ang = int(angle_map.get(fn, 0))
            im = _rotate_by_angle(im, ang)
            im, _ = enhance_faded_page(im, assess_scan_quality(im))
            wboxes = detect_word_candidates(im, bundle, conf=0.35)
            lines = cluster_words_into_lines(wboxes, img_width=im.size[0], img_height=im.size[1])
            seg_sec = time.perf_counter() - t_s0
            crops = [pad_to_wide_canvas(deskew_line_crop(im, ln)) for ln in lines]
            prepared.append((grp_name, fn, crops, normalize_text(gt_raw), seg_sec))

    # Освобождаем YOLO+CRAFT на время генерации, чтобы не было лишней VRAM
    del bundle
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kans_rows = []
    kans_per_scan = []
    for num_beams in (1, 3):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        by_grp: Dict[str, List[dict]] = {"readable_10": [], "degraded_5": []}
        for grp_name, fn, crops, gt_norm, seg_sec in prepared:
            t_ocr0 = time.perf_counter()
            line_texts = recognize_batch(crops, img_proc, tok, model, batch_size=4, num_beams=num_beams)
            ocr_sec = time.perf_counter() - t_ocr0
            pred_norm = normalize_text(" ".join(t for t in line_texts if t.strip()))
            c = float(cer(gt_norm, pred_norm)) if pred_norm else 1.0
            w = float(wer(gt_norm, pred_norm)) if pred_norm else 1.0
            gt_w = len(gt_norm.split())
            pr_w = len(pred_norm.split())
            rec = {
                "group": grp_name,
                "image": fn,
                "beams": num_beams,
                "cer_pct": round(c * 100, 2),
                "wer_pct": round(w * 100, 2),
                "word_ratio": round(pr_w / max(1, gt_w), 3),
                "total_sec": round(seg_sec + ocr_sec, 2),
                "ocr_sec": round(ocr_sec, 2),
                "pred_text": pred_norm,
            }
            by_grp[grp_name].append(rec)
            kans_per_scan.append(rec)
            print(f"  [beam={num_beams}] {fn}: CER={c*100:.2f}% | WER={w*100:.2f}% | {seg_sec+ocr_sec:.1f}s", flush=True)

        peak_vram_gb = (torch.cuda.max_memory_allocated() / 1e9) if torch.cuda.is_available() else 0.0
        for grp_name in ("readable_10", "degraded_5"):
            g = by_grp[grp_name]
            kans_rows.append(
                {
                    "group": grp_name,
                    "model_name": f"Kansallisarkisto (beam={num_beams})",
                    "cer_pct": round(float(np.mean([x["cer_pct"] for x in g])), 2),
                    "wer_pct": round(float(np.mean([x["wer_pct"] for x in g])), 2),
                    "word_ratio": round(float(np.mean([x["word_ratio"] for x in g])), 3),
                    "time_sec": round(float(np.mean([x["total_sec"] for x in g])), 1),
                    "vram_gb": round(peak_vram_gb + 0.35, 2),  # +YOLO/CRAFT при работе сервиса
                }
            )

    pd.DataFrame(kans_per_scan).to_csv(HERE / "kansallisarkisto_per_scan.csv", index=False, encoding="utf-8-sig")

    # 3. Собираем полную сравнительную таблицу всех моделей на 10 читаемых сканах для Парето-фронта
    old_sum = pd.read_csv(HERE / "old_vs_new_summary.csv")
    read_sum = pd.read_csv(HERE / "readable_scans_benchmark_summary.csv")

    def get_old(var, grp="readable_10_all"):
        r = old_sum[(old_sum["group"] == grp) & (old_sum["variant"] == var)].iloc[0]
        return float(r["cer_pct"]), float(r["wer_pct"]), float(r["word_ratio"]), float(r["time_sec"])

    vlm_r = read_sum[read_sum["mode"] == "trocr_vlm"].iloc[0]

    pareto_rows = [
        {"model_name": "Старый kazars24 (слова, conf=0.5)", "family": "old", "vram_gb": 3.9, **dict(zip(("cer_pct", "wer_pct", "word_ratio", "time_sec"), get_old("old_web_conf0.50")))},
        {"model_name": "Старый kazars24 (слова, conf=0.35)", "family": "old", "vram_gb": 3.9, **dict(zip(("cer_pct", "wer_pct", "word_ratio", "time_sec"), get_old("old_cli_conf0.35")))},
        {"model_name": "kazars24 hybrid_lines (без LLM)", "family": "kazars", "vram_gb": 1.6, **dict(zip(("cer_pct", "wer_pct", "word_ratio", "time_sec"), get_old("new_trocr_only")))},
        {"model_name": "kazars24 full_lines v1 (без LLM)", "family": "kazars", "vram_gb": 1.6, **dict(zip(("cer_pct", "wer_pct", "word_ratio", "time_sec"), get_old("new_full_lines")))},
        {"model_name": "kazars24 full_lines v1 + LLM 3B", "family": "kazars_llm", "vram_gb": 2.9, **dict(zip(("cer_pct", "wer_pct", "word_ratio", "time_sec"), get_old("new_full_lines_llm")))},
        {"model_name": "kazars24 hybrid + VLM 3B", "family": "kazars_llm", "vram_gb": 3.6, "cer_pct": float(vlm_r["mean_cer_pct"]), "wer_pct": float(vlm_r["mean_wer_pct"]), "word_ratio": float(vlm_r["word_recall_ratio"]), "time_sec": float(vlm_r["avg_time_sec"])},
    ]
    for kr in kans_rows:
        if kr["group"] == "readable_10":
            pareto_rows.append({"family": "kans", **{k: v for k, v in kr.items() if k != "group"}})

    df_p = pd.DataFrame(pareto_rows)
    df_p["pareto_cer_time"] = compute_pareto_front(df_p, "time_sec", "cer_pct")
    df_p["pareto_wer_time"] = compute_pareto_front(df_p, "time_sec", "wer_pct")
    df_p["pareto_cer_vram"] = compute_pareto_front(df_p, "vram_gb", "cer_pct")
    df_p.to_csv(HERE / "pareto_comparison_summary.csv", index=False, encoding="utf-8-sig")

    # Также сохраняем сравнение на 5 выцветших и 500 словах
    df_deg_k = pd.DataFrame([kr for kr in kans_rows if kr["group"] == "degraded_5"])
    df_deg_k.to_csv(HERE / "kansallisarkisto_degraded_summary.csv", index=False, encoding="utf-8-sig")

    print("\n=== ИТОГОВАЯ ТАБЛИЦА ПАРЕТО (10 ЧИТАЕМЫХ СКАНОВ) ===", flush=True)
    print(df_p[["model_name", "cer_pct", "wer_pct", "time_sec", "vram_gb", "pareto_cer_time", "pareto_wer_time"]].to_string(index=False), flush=True)
    print("\n=== 5 ВЫЦВЕТШИХ СКАНОВ (Kansallisarkisto) ===", flush=True)
    print(df_deg_k.to_string(index=False), flush=True)

    # 4. Визуализация Парето-фронта (2 панели: CER vs Время, WER vs Время)
    for f in ("arial.ttf", "arialbd.ttf"):
        font_manager.fontManager.addfont(os.path.join(r"C:\Windows\Fonts", f))
    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["axes.unicode_minus"] = False

    colors = {"old": "#d9534f", "kazars": "#3b82c4", "kazars_llm": "#8b5cf6", "kans": "#16a34a"}
    markers = {"old": "X", "kazars": "o", "kazars_llm": "s", "kans": "*"}

    fig, axs = plt.subplots(1, 2, figsize=(16.5, 7.2))
    configs = [
        (axs[0], "cer_pct", "pareto_cer_time", "Парето-фронт: Ошибка символов CER (%) vs Скорость"),
        (axs[1], "wer_pct", "pareto_wer_time", "Парето-фронт: Ошибка слов WER (%) vs Скорость"),
    ]

    for ax, ycol, pcol, title in configs:
        # Рисуем ломаную линию Парето-фронта
        pf = df_p[df_p[pcol]].sort_values("time_sec")
        ax.plot(pf["time_sec"], pf[ycol], color="#16a34a", ls="--", lw=2.2, alpha=0.85, zorder=2, label="Граница Парето (оптимальные)")
        ax.fill_between(pf["time_sec"], pf[ycol], df_p[ycol].max() + 8, color="#16a34a", alpha=0.05, zorder=1)

        for _, row in df_p.iterrows():
            fam = row["family"]
            sz = 260 if fam == "kans" else 130
            ec = "#111827" if row[pcol] else "none"
            ax.scatter(row["time_sec"], row[ycol], s=sz, c=colors[fam], marker=markers[fam], edgecolors=ec, linewidths=1.5, zorder=4)
            dx = 4
            dy = 2.0 if row["time_sec"] < 140 else -4.5
            if "beam=1" in row["model_name"]:
                dy = 2.5
            elif "beam=3" in row["model_name"]:
                dy = -5.0
            elif "hybrid_lines" in row["model_name"] and "VLM" not in row["model_name"]:
                dy = 2.5
            lbl = f"{row['model_name']}\n({row[ycol]:.1f}%, {row['time_sec']:.0f}с)"
            ax.annotate(
                lbl,
                (row["time_sec"], row[ycol]),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=9.5,
                fontweight="bold" if row[pcol] else "normal",
                color="#111827" if row[pcol] else "#4b5563",
            )

        ax.set_xlabel("Среднее время на страницу, сек (меньше = лучше → левее)", fontsize=11)
        ax.set_ylabel(f"{'CER' if ycol=='cer_pct' else 'WER'}, % (меньше = лучше → ниже)", fontsize=11)
        ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
        ax.grid(True, alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xlim(0, max(df_p["time_sec"].max() * 1.22, 235))
        ax.set_ylim(0, df_p[ycol].max() + 12)
        ax.legend(loc="lower right", fontsize=10)

    fig.suptitle("Сравнение моделей OCR по Парето-фронту (10 отложенных читаемых сканов, RTX 2050 4 ГБ)", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "Идеал — левый нижний угол (быстро и минимальная ошибка). Звёздочки — Kansallisarkisto OCR (DINOv2-large 1022×182 + ruRoberta-large).", ha="center", fontsize=10, color="gray")
    plt.tight_layout(rect=[0, 0.03, 1, 0.94])
    out_png = VIS_DIR / "vis_pareto_front.png"
    fig.savefig(out_png, dpi=150)
    shutil.copy2(out_png, ART_DIR / "vis_pareto_front.png")
    plt.close(fig)
    print(f"\nГрафик Парето сохранён: {out_png}", flush=True)


if __name__ == "__main__":
    main()
