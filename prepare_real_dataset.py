from __future__ import annotations

import os
import random
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageOps

from scan_quality import assess_scan_quality

IMAGES_ROOT = Path(r"C:\Users\SharagaPrime\Downloads\Images")
CUTTEN_DIR = IMAGES_ROOT / "CuttenWords"
SCANS_DIR = IMAGES_ROOT / "Scans"

PROJECT_DIR = Path(__file__).resolve().parent
OUT_DIR = PROJECT_DIR / "real_dataset"
CLEANED_GT_DIR = OUT_DIR / "cleaned_gt"

_WORD_EXTS = ("", ".jpg", ".png", ".jpeg", ".JPG", ".PNG", ".JPEG")
_TRAILING_NOTE_RE = re.compile(r"[\s\-\—\.,;:\(\)\[\]]*(?:правка|норма)[\s\.\!\?\)]*$", re.IGNORECASE)


def _strip_trailing_note(text: str) -> str:
    cleaned = text.strip()
    # Удаляем возможную приписку "правка" / "норма" на самом конце текста (иногда с новой строки)
    while cleaned:
        new_cleaned = _TRAILING_NOTE_RE.sub("", cleaned).strip()
        if new_cleaned == cleaned:
            break
        cleaned = new_cleaned
    return cleaned


def _extract_word_idx(stem: str) -> int:
    m = re.search(r"(\d+)\s*\)?$", stem)
    return int(m.group(1)) if m else 0


def _resolve_cutten_image(xlsx_stem: str, raw_img_path: str) -> Optional[Path]:
    norm = str(raw_img_path).replace("\\", "/").strip()
    parts = [p for p in norm.split("/") if p]
    if not parts:
        return None
    filename = parts[-1]
    folder_candidates = []
    if len(parts) >= 2:
        folder_candidates.append(parts[-2])
    if xlsx_stem not in folder_candidates:
        folder_candidates.append(xlsx_stem)

    for folder in folder_candidates:
        for ext in _WORD_EXTS:
            cand = CUTTEN_DIR / folder / f"{filename}{ext}"
            if cand.is_file():
                return cand
    return None


def build_cuttenwords_csv() -> Tuple[pd.DataFrame, set[str]]:
    rows: List[dict] = []
    seen_paths: set[str] = set()
    doc_folders = {p.name for p in CUTTEN_DIR.iterdir() if p.is_dir()} if CUTTEN_DIR.is_dir() else set()

    if not CUTTEN_DIR.is_dir():
        raise FileNotFoundError(f"Папка CuttenWords не найдена: {CUTTEN_DIR}")

    for xlsx_path in sorted(CUTTEN_DIR.rglob("*.xlsx")):
        if xlsx_path.name.startswith("~$"):
            continue
        df = pd.read_excel(xlsx_path)
        if "image_path" not in df.columns or "label" not in df.columns:
            continue

        xlsx_stem = xlsx_path.stem
        for _, r in df.iterrows():
            if pd.isna(r["image_path"]) or pd.isna(r["label"]):
                continue
            resolved = _resolve_cutten_image(xlsx_stem, str(r["image_path"]))
            if resolved is None:
                continue
            res_str = str(resolved.resolve())
            if res_str in seen_paths:
                continue
            seen_paths.add(res_str)

            label = _strip_trailing_note(str(r["label"]))
            label = " ".join(label.split())
            if not label:
                continue

            doc_id = resolved.parent.name
            rows.append(
                {
                    "image_path": res_str,
                    "label": label,
                    "doc_id": doc_id,
                    "word_idx": _extract_word_idx(resolved.stem),
                }
            )

    df_out = pd.DataFrame(rows)
    if not df_out.empty:
        df_out = df_out.sort_values(["doc_id", "word_idx", "image_path"]).reset_index(drop=True)
    out_csv = OUT_DIR / "cuttenwords_clean.csv"
    df_out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"CuttenWords: сохранено {len(df_out)} слов в {out_csv}")
    return df_out, doc_folders


def _read_docx_text(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        xml_content = z.read("word/document.xml")
    tree = ET.fromstring(xml_content)
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paras: List[str] = []
    for p in tree.findall(".//w:p", ns):
        parts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        line = "".join(parts).strip()
        if line:
            paras.append(line)
    return "\n".join(paras)


def _read_txt_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1251"):
        try:
            return raw.decode(enc)
        except Exception:
            pass
    return raw.decode("utf-8", errors="replace")


def _transcript_priority_and_stem(filename: str) -> Tuple[int, str]:
    stem = Path(filename).stem
    lower = stem.lower()
    priority = 1
    if "правка" in lower:
        priority = 3
    elif "норма" in lower:
        priority = 2

    s = re.sub(r"^\d{4}_", "", stem)
    s = re.sub(r"\s*\(\d+\)$", "", s)
    s = re.sub(r"(?:[_\s]+|\.(?:txt|jpg)[_\s]*)(?:правка|норма)$", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\.(?:jpg|txt)$", "", s, flags=re.IGNORECASE)
    return priority, s.strip()


def build_scans_manifest(cutten_folders: set[str]) -> pd.DataFrame:
    if not SCANS_DIR.is_dir():
        raise FileNotFoundError(f"Папка Scans не найдена: {SCANS_DIR}")

    CLEANED_GT_DIR.mkdir(parents=True, exist_ok=True)
    all_files = sorted(p for p in SCANS_DIR.iterdir() if p.is_file() and not p.name.startswith("~$"))

    jpg_map: Dict[str, Path] = {
        p.stem: p for p in all_files if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    }

    # Сопоставляем все расшифровки со сканами; при дублях берём приоритет "правка" > "норма" > без приписки
    best_by_scan: Dict[str, Tuple[int, Path, Path]] = {}
    unmatched: List[str] = []

    for p in all_files:
        if p.suffix.lower() not in {".txt", ".docx"}:
            continue
        prio, cs = _transcript_priority_and_stem(p.name)
        img_path = jpg_map.get(cs) or jpg_map.get("I" + cs) or jpg_map.get(cs + "S")
        if img_path is None:
            unmatched.append(p.name)
            continue

        scan_id = img_path.stem
        prev = best_by_scan.get(scan_id)
        if prev is None or prio > prev[0]:
            best_by_scan[scan_id] = (prio, img_path, p)

    rows: List[dict] = []
    for scan_id in sorted(best_by_scan.keys()):
        _, img_path, tr_path = best_by_scan[scan_id]
        raw_text = _read_docx_text(tr_path) if tr_path.suffix.lower() == ".docx" else _read_txt_text(tr_path)
        lines = [ln.rstrip() for ln in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        cleaned = _strip_trailing_note("\n".join(lines))
        if not cleaned:
            continue

        gt_out = CLEANED_GT_DIR / f"{scan_id}.txt"
        gt_out.write_text(cleaned + "\n", encoding="utf-8")
        words = re.sub(r"\s+", " ", cleaned).split()
        rows.append(
            {
                "scan_id": scan_id,
                "image_path": str(img_path.resolve()),
                "gt_txt_path": str(gt_out.resolve()),
                "source_transcript": tr_path.name,
                "in_cuttenwords": scan_id in cutten_folders,
                "char_len": len(cleaned),
                "word_len": len(words),
            }
        )

    df_all = pd.DataFrame(rows)
    all_csv = OUT_DIR / "all_scans_manifest.csv"
    df_all.to_csv(all_csv, index=False, encoding="utf-8-sig")
    print(f"Scans: сопоставлено {len(df_all)} пар в {all_csv} (не сопоставлено: {len(unmatched)})")
    if unmatched:
        print("  Не сопоставлены:", unmatched)

    # Полный аудит технического качества всех 181 сканов
    quality_rows: List[dict] = []
    for _, r in df_all.iterrows():
        gt_raw = Path(r["gt_txt_path"]).read_text(encoding="utf-8")
        with Image.open(r["image_path"]) as im:
            im_t = ImageOps.exif_transpose(im)
            q = assess_scan_quality(im_t, gt_text=gt_raw)
        quality_rows.append(
            {
                "scan_id": r["scan_id"],
                "image_path": r["image_path"],
                "gt_txt_path": r["gt_txt_path"],
                "in_cuttenwords": r["in_cuttenwords"],
                "word_len": r["word_len"],
                "char_len": r["char_len"],
                **q,
            }
        )

    df_qual = pd.DataFrame(quality_rows)
    qual_csv = OUT_DIR / "scans_quality_report.csv"
    df_qual.to_csv(qual_csv, index=False, encoding="utf-8-sig")
    print("Распределение качества 181 скана:", df_qual["tier"].value_counts().to_dict())

    # Стратифицированные отложенные выборки (строго in_cuttenwords == False, 35 <= word_len <= 170)
    rng = random.Random(42)

    def _pick_bucket(pool_df: pd.DataFrame, mask, k: int, already: set[str]) -> List[dict]:
        sub = pool_df[mask & (~pool_df["scan_id"].isin(already))].to_dict("records")
        sub.sort(key=lambda r: r["scan_id"])
        rng.shuffle(sub)
        picked = sub[:k]
        already.update(r["scan_id"] for r in picked)
        return picked

    good_pool = df_qual[
        (~df_qual["in_cuttenwords"])
        & (df_qual["tier"] == "good")
        & (df_qual["word_len"] >= 35)
        & (df_qual["word_len"] <= 170)
    ].copy()
    chosen_good: set[str] = set()
    sel_good: List[dict] = []
    sel_good.extend(_pick_bucket(good_pool, good_pool["scan_id"].str.contains("2024_08_14|2025_05_02"), 4, chosen_good))
    sel_good.extend(_pick_bucket(good_pool, good_pool["scan_id"].str.contains("2024_08_08"), 3, chosen_good))
    sel_good.extend(_pick_bucket(good_pool, good_pool["scan_id"].str.contains("2025_03_05|2025_05_21"), 3, chosen_good))
    if len(sel_good) < 10:
        sel_good.extend(
            _pick_bucket(good_pool, pd.Series([True] * len(good_pool), index=good_pool.index), 10 - len(sel_good), chosen_good)
        )
    df_readable = pd.DataFrame(sel_good).sort_values("scan_id").reset_index(drop=True)
    readable_csv = OUT_DIR / "eval_readable_scans.csv"
    df_readable.to_csv(readable_csv, index=False, encoding="utf-8-sig")
    print(f"Отложенная выборка ЧИТАЕМЫХ сканов ({len(df_readable)} шт.) -> {readable_csv}")

    bad_pool = df_qual[
        (~df_qual["in_cuttenwords"])
        & (df_qual["tier"].isin(["degraded", "unreadable"]))
        & (df_qual["word_len"] >= 20)
        & (df_qual["word_len"] <= 170)
    ].copy()
    chosen_bad: set[str] = set()
    sel_bad: List[dict] = []
    sel_bad.extend(_pick_bucket(bad_pool, bad_pool["tier"] == "unreadable", 3, chosen_bad))
    sel_bad.extend(_pick_bucket(bad_pool, bad_pool["tier"] == "degraded", 2, chosen_bad))
    if len(sel_bad) < 5:
        sel_bad.extend(
            _pick_bucket(bad_pool, pd.Series([True] * len(bad_pool), index=bad_pool.index), 5 - len(sel_bad), chosen_bad)
        )
    df_degraded = pd.DataFrame(sel_bad).sort_values("scan_id").reset_index(drop=True)
    degraded_csv = OUT_DIR / "eval_degraded_scans.csv"
    df_degraded.to_csv(degraded_csv, index=False, encoding="utf-8-sig")
    print(f"Отложенная выборка СЛОЖНЫХ/ВЫЦВЕТИХ сканов ({len(df_degraded)} шт.) -> {degraded_csv}")

    # Оставляем совместимость с test_scans_manifest.csv (копия первых 6 читаемых или тест-пула)
    df_readable.head(6).to_csv(OUT_DIR / "test_scans_manifest.csv", index=False, encoding="utf-8-sig")
    return df_all


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, cutten_folders = build_cuttenwords_csv()
    build_scans_manifest(cutten_folders)


if __name__ == "__main__":
    main()
