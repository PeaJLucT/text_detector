"""Сравнение ОРИГИНАЛЬНОГО старого сервиса (Downloads/text_detector-main) с новым.

stage old  : слова(500) + 15 сканов старым пайплайном (conf=0.5 и conf=0.35)
stage new  : full_lines_llm на 15 сканах + ориентация страниц
stage report: сводные CSV
"""
import sys
sys.dont_write_bytecode = True
import argparse, importlib.util, os, re, time
import pandas as pd
import torch
from PIL import Image, ImageOps
from jiwer import cer, wer

OLD_ROOT = r"C:\Users\SharagaPrime\Downloads\text_detector-main"
HERE = os.path.dirname(os.path.abspath(__file__))
RD = os.path.join(HERE, "real_dataset")
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
OLD_RE = re.compile(r'[^а-яА-ЯёЁ0-9\.,\-\!\? ]')


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    cwd = os.getcwd()
    os.chdir(OLD_ROOT)
    try:
        spec.loader.exec_module(m)
    finally:
        os.chdir(cwd)
    return m


def samples():
    from evaluate_benchmark import _load_manifest_dataset
    out = []
    for grp, f in (("readable", "eval_readable_scans.csv"), ("degraded", "eval_degraded_scans.csv")):
        for p, gt in _load_manifest_dataset(os.path.join(RD, f)):
            out.append((grp, p, gt))
    return out


def stage_old():
    from ultralytics import YOLO
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel
    from evaluate_benchmark import normalize_text
    old_fn = load_mod("old_functions", os.path.join(OLD_ROOT, "functions.py"))
    old_td = load_mod("old_td", os.path.join(OLD_ROOT, "text_detector.py"))
    yolo = YOLO(os.path.join(OLD_ROOT, "segmentation best weight", "best_1.pt"), task="detect")
    yolo.to(DEVICE)
    mp = os.path.join(OLD_ROOT, "text_recognition_model", "model")
    proc = TrOCRProcessor.from_pretrained(mp, local_files_only=True)
    model = VisionEncoderDecoderModel.from_pretrained(mp, local_files_only=True).to(DEVICE).eval()

    def read_crops(crops):
        texts = []
        for i in range(0, len(crops), 8):
            pv = proc(crops[i:i + 8], return_tensors="pt").pixel_values.to(DEVICE)
            with torch.no_grad():
                ids = model.generate(pv, max_length=50, num_beams=6, early_stopping=True)
            texts += [OLD_RE.sub("", t) for t in proc.batch_decode(ids, skip_special_tokens=True)]
        return texts

    # --- words
    wdf = pd.read_csv(os.path.join(HERE, "real_words_eval_words.csv"))
    crops = [old_td.preprocess_word_crop(Image.open(p).convert("RGB")) for p in wdf["image_path"]]
    preds = read_crops(crops)
    wdf["old_pred"] = preds
    wdf["old_cer"] = [float(cer(g, p)) if p.strip() else 1.0 for g, p in zip(wdf["ground_truth"].astype(str), preds)]
    wdf["old_wer"] = [float(wer(g, p)) if p.strip() else 1.0 for g, p in zip(wdf["ground_truth"].astype(str), preds)]
    wdf.to_csv(os.path.join(HERE, "old_vs_new_words_500.csv"), index=False, encoding="utf-8-sig")
    print("words old CER", wdf.old_cer.mean(), "new CER", wdf.cer.mean(), flush=True)

    # --- pages
    rows = []
    for grp, path, gt in samples():
        for conf in (0.5, 0.35):
            t0 = time.perf_counter()
            img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
            g = ImageOps.grayscale(img).convert("RGB")
            res = yolo.predict(g, imgsz=1280, conf=conf, verbose=False)[0]
            boxes = old_fn.sort_boxes(old_fn.filter_nested_boxes_robust(res.boxes, threshold=0.9))
            W, H = img.size
            crops = []
            for b in boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                crops.append(old_td.preprocess_word_crop(img.crop((max(0, x1 - 5), max(0, y1 - 5), min(W, x2 + 5), min(H, y2 + 5)))))
            text = " ".join(read_crops(crops)).strip() if crops else ""
            gtn, pn = normalize_text(gt), normalize_text(text)
            r = dict(group=grp, image=os.path.basename(path), conf=conf, gt_words=len(gtn.split()),
                     pred_words=len(pn.split()), cer=float(cer(gtn, pn)) if pn else 1.0,
                     wer=float(wer(gtn, pn)) if pn else 1.0, time_sec=time.perf_counter() - t0,
                     ground_truth=gtn, old_text=pn)
            rows.append(r)
            print(f"{r['image']} conf={conf} CER={r['cer']:.3f} words={r['pred_words']}/{r['gt_words']}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "old_pages_raw.csv"), index=False, encoding="utf-8-sig")


def stage_new():
    from text_detector import TROCR_MODEL_PATH, detect_and_read, load_models
    from line_segmenter import auto_orient_page
    from evaluate_benchmark import normalize_text
    bundle, y2, proc, model = load_models(trocr_model_path=TROCR_MODEL_PATH)
    rows = []
    for grp, path, gt in samples():
        img = ImageOps.exif_transpose(Image.open(path).convert("RGB"))
        _, deg = auto_orient_page(img, bundle, proc, model)
        gtn = normalize_text(gt)
        for mode_key, mode in (("full_lines_llm", "trocr_llm"),):
            t0 = time.perf_counter()
            res = detect_and_read(bundle, y2, proc, model, path, conf=0.35,
                                  seg_mode="full_lines", mode=mode, return_meta=True)
            text = res[2]
            pn = normalize_text(text)
            rows.append(dict(image=os.path.basename(path), angle=int(deg), mode=mode_key,
                             cer=float(cer(gtn, pn)), wer=float(wer(gtn, pn)),
                             pred_words=len(pn.split()), time_sec=time.perf_counter() - t0, text=pn))
            print(rows[-1]["image"], deg, rows[-1]["cer"], flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "new_llm_raw.csv"), index=False, encoding="utf-8-sig")


def stage_report():
    old = pd.read_csv(os.path.join(HERE, "old_pages_raw.csv"))
    nl = pd.read_csv(os.path.join(HERE, "new_llm_raw.csv"))
    ang = nl.set_index("image")["angle"].to_dict()
    det = pd.concat([pd.read_csv(os.path.join(HERE, f), encoding="utf-8-sig") for f in
                     ("readable_scans_benchmark_details.csv", "degraded_scans_benchmark_details.csv")])
    old["angle"] = old["image"].map(ang)
    variants = {}
    for conf, name in ((0.5, "old_web_conf0.50"), (0.35, "old_cli_conf0.35")):
        o = old[old.conf == conf]
        variants[name] = o.rename(columns={"pred_words": "pw"})[["image", "cer", "wer", "pw", "gt_words", "time_sec"]]
    for m in ("trocr_only", "full_lines"):
        d = det[det["mode"] == m]
        variants["new_" + m] = d.rename(columns={"pred_words": "pw"})[["image", "cer", "wer", "pw", "gt_words", "time_sec"]]
    variants["new_full_lines_llm"] = nl.rename(columns={"pred_words": "pw"}).merge(
        old[old.conf == 0.5][["image", "gt_words"]], on="image")[["image", "cer", "wer", "pw", "gt_words", "time_sec"]]
    grp = old[old.conf == 0.5].set_index("image")["group"].to_dict()
    groups = {
        "readable_10_all": lambda i: grp[i] == "readable",
        "readable_upright": lambda i: grp[i] == "readable" and ang[i] == 0,
        "readable_rotated": lambda i: grp[i] == "readable" and ang[i] != 0,
        "degraded_5": lambda i: grp[i] == "degraded",
    }
    out = []
    for gname, f in groups.items():
        base = None
        for vname, df in variants.items():
            d = df[df.image.map(f)]
            if len(d) == 0:
                continue
            c = d.cer.mean() * 100
            if vname == "old_web_conf0.50":
                base = c
            out.append(dict(group=gname, variant=vname, samples=len(d), cer_pct=round(c, 2),
                            wer_pct=round(d.wer.mean() * 100, 2),
                            word_ratio=round((d.pw / d.gt_words).mean(), 3),
                            abs_drop_pp=round(base - c, 2) if base is not None else None,
                            rel_drop_pct=round((base - c) / base * 100, 1) if base else None,
                            time_sec=round(d.time_sec.mean(), 1)))
    wd = pd.read_csv(os.path.join(HERE, "old_vs_new_words_500.csv"))
    oc, nc = wd.old_cer.mean() * 100, wd.cer.mean() * 100
    out.insert(0, dict(group="words_500", variant="old_preprocess", samples=len(wd), cer_pct=round(oc, 2),
                       wer_pct=round(wd.old_wer.mean() * 100, 2)))
    out.insert(1, dict(group="words_500", variant="new_preprocess", samples=len(wd), cer_pct=round(nc, 2),
                       wer_pct=round(wd.wer.mean() * 100, 2), abs_drop_pp=round(oc - nc, 2),
                       rel_drop_pct=round((oc - nc) / oc * 100, 1)))
    pd.DataFrame(out).to_csv(os.path.join(HERE, "old_vs_new_summary.csv"), index=False, encoding="utf-8-sig")
    print(pd.DataFrame(out).to_string())
    # per scan
    ps = old[old.conf == 0.5][["group", "image", "angle", "gt_words", "pred_words", "cer", "ground_truth", "old_text"]].rename(
        columns={"pred_words": "old_web_words", "cer": "old_web_cer", "old_text": "old_web_text"})
    ps = ps.merge(old[old.conf == 0.35][["image", "cer", "pred_words"]].rename(columns={"cer": "old035_cer", "pred_words": "old035_words"}), on="image")
    for m in ("full_lines", "trocr_only"):
        d = det[det["mode"] == m][["image", "cer", "pred_words", "predicted_text"]].rename(
            columns={"cer": f"new_{m}_cer", "pred_words": f"new_{m}_words", "predicted_text": f"new_{m}_text"})
        ps = ps.merge(d, on="image")
    ps = ps.merge(nl[["image", "cer"]].rename(columns={"cer": "new_full_lines_llm_cer"}), on="image")
    ps.to_csv(os.path.join(HERE, "old_vs_new_per_scan.csv"), index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["old", "new", "report"])
    a = ap.parse_args()
    {"old": stage_old, "new": stage_new, "report": stage_report}[a.stage]()
