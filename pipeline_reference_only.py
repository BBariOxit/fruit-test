"""REFERENCE ONLY - KHONG CHAY TRUC TIEP.

Phan cong CHINH THUC (khong chong cheo):
- Nguoi 1: chi sua nhom CRAWL (cp, gather_pairs, crawl_to_raw).
- Nguoi 2: chi sua nhom PREPROCESS CHUAN (ok_label, parse_ratio, write_yaml, preprocess_raw).
- Nguoi 3: KHONG sua file nay (chi lam preprocess_vn_fruits_reference_only.py).
- Nguoi 4: KHONG sua file nay (chi lam preprocess_vn_fruits_reference_only.py).
- Nguoi 5: chi review tich hop + test, co the xem main() de doi chieu flow.

Quy uoc uu tien:
- Neu md va py_ref khac nhau, lay md lam nguon su that.

Quy uoc bo cuc file:
- Cac ham duoc sap xep thanh block lien tuc theo thu tu owner: Nguoi 1 -> Nguoi 2 -> Nguoi 5.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import os
import random
import shutil

import yaml


random.seed(42)

# Cac duong dan cot loi cho du lieu nguon va thu muc ket qua.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
STUDY_ROOT = PROJECT_ROOT.parents[1]
SRC = STUDY_ROOT / "machinelearningBT" / "machinelearningBT" / "leaflogic object detection.v5i.yolov5pytorch"
WORK = PROJECT_ROOT / "demo_data"
RAW = WORK / "raw"
OUT = WORK / "processed"

DEFAULT_LIMIT = int(os.getenv("LIMIT", "1200"))  # <=0 => lay toan bo
DEFAULT_RATIO = (0.7, 0.2, 0.1)


# ============================================================
# OWNER: NGUOI 1 (CRAWL) - BLOCK LIEN TUC
# ============================================================
def cp(src: Path, dst: Path) -> None:
    # Sao chep an toan: luon tao san thu muc dich neu chua co.
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def gather_pairs() -> list[tuple[str, Path, Path]]:
    # Quet train/valid/test cua nguon va chi tra ve cac cap anh-nhan hop le.
    pairs: list[tuple[str, Path, Path]] = []
    for split in ("train", "valid", "test"):
        img_dir = SRC / split / "images"
        lb_dir = SRC / split / "labels"
        for im in img_dir.glob("*.*"):
            lb = lb_dir / f"{im.stem}.txt"
            if lb.exists():
                pairs.append((split, im, lb))
    return pairs


def crawl_to_raw(limit: int) -> dict[str, int]:
    # Lay mau cap anh-nhan tu nguon va luu vao vung RAW.
    if RAW.exists():
        shutil.rmtree(RAW)

    pairs = gather_pairs()
    random.shuffle(pairs)
    picked = pairs if limit <= 0 else pairs[: min(limit, len(pairs))]

    for split, im, lb in picked:
        stem = f"{split}_{im.stem}"
        cp(im, RAW / "images" / f"{stem}{im.suffix.lower()}")
        cp(lb, RAW / "labels" / f"{stem}.txt")

    return {
        "source_pairs": len(pairs),
        "crawled_pairs": len(picked),
        "raw_images": len(list((RAW / "images").glob("*.*"))),
        "raw_labels": len(list((RAW / "labels").glob("*.txt"))),
    }


# ============================================================
# OWNER: NGUOI 2 (PREPROCESS CHUAN) - BLOCK LIEN TUC
# ============================================================
def ok_label(lb: Path, nc: int) -> bool:
    # Kiem tra nhan YOLO hop le: class x y w h trong mien chuan hoa.
    try:
        lines = lb.read_text(encoding="utf-8", errors="ignore").splitlines()
        if not lines:
            return False
        for ln in lines:
            p = ln.split()
            if len(p) != 5:
                return False
            c = int(float(p[0]))
            xywh = list(map(float, p[1:]))
            if not (0 <= c < nc and all(0 <= v <= 1 for v in xywh)):
                return False
        return True
    except Exception:
        return False


def parse_ratio(text: str) -> tuple[float, float, float]:
    # Phan tich va chuan hoa ty le chia tu tham so CLI.
    vals = [float(v.strip()) for v in text.split(",") if v.strip()]
    if len(vals) != 3:
        raise ValueError("--ratio must have exactly 3 numbers, e.g. 0.7,0.2,0.1")
    if any(v < 0 for v in vals):
        raise ValueError("--ratio values must be non-negative")
    s = sum(vals)
    if s <= 0:
        raise ValueError("--ratio sum must be > 0")
    return (vals[0] / s, vals[1] / s, vals[2] / s)


def write_yaml(path: Path, names: list[str] | dict[int, str]) -> None:
    # Ghi file manifest du lieu phuc vu huan luyen YOLO.
    data = {
        "path": str(path),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (path / "data.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def preprocess_raw(ratio: tuple[float, float, float]) -> dict[str, int]:
    # Lam sach RAW, loai mau loi/trung, roi chia bo du lieu dau ra.
    raw_img_dir = RAW / "images"
    raw_lb_dir = RAW / "labels"

    if not raw_img_dir.exists() or not raw_lb_dir.exists():
        raise FileNotFoundError(
            f"RAW data not found at {RAW}. Run: python crawl_data/pipeline.py --mode crawl"
        )

    if OUT.exists():
        shutil.rmtree(OUT)

    meta = yaml.safe_load((SRC / "data.yaml").read_text(encoding="utf-8"))
    names = meta["names"]
    nc = len(names)

    raw_imgs = list(raw_img_dir.glob("*.*"))
    seen: set[str] = set()
    clean: list[tuple[Path, Path]] = []
    bad, dup = 0, 0

    for im in raw_imgs:
        lb = raw_lb_dir / f"{im.stem}.txt"
        if not lb.exists() or not ok_label(lb, nc):
            bad += 1
            continue

        # Dung hash anh de loai cac ban sao trung khop tuyet doi.
        h = hashlib.md5(im.read_bytes()).hexdigest()
        if h in seen:
            dup += 1
            continue

        seen.add(h)
        clean.append((im, lb))

    random.shuffle(clean)
    n = len(clean)
    n_tr = int(n * ratio[0])
    n_va = int(n * ratio[1])
    splits = {
        "train": clean[:n_tr],
        "valid": clean[n_tr : n_tr + n_va],
        "test": clean[n_tr + n_va :],
    }

    for split, items in splits.items():
        for im, lb in items:
            cp(im, OUT / split / "images" / im.name)
            cp(lb, OUT / split / "labels" / lb.name)

    write_yaml(OUT, names)

    return {
        "before_clean": len(raw_imgs),
        "after_clean": n,
        "removed_bad": bad,
        "removed_dup": dup,
        "train": len(splits["train"]),
        "valid": len(splits["valid"]),
        "test": len(splits["test"]),
    }


# ============================================================
# OWNER: NGUOI 5 (INTEGRATION REVIEW)
# ============================================================
def main() -> None:
    # Diem vao chinh: dieu phoi thuc thi theo mode crawl/preprocess/all.
    parser = argparse.ArgumentParser(description="Unified crawl + preprocess pipeline")
    parser.add_argument(
        "--mode",
        choices=("crawl", "preprocess", "all"),
        default="all",
        help="crawl: only collect RAW, preprocess: process RAW -> processed, all: both",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_LIMIT,
        help="max pairs to crawl/process; <=0 means all",
    )
    parser.add_argument(
        "--ratio",
        type=str,
        default="0.7,0.2,0.1",
        help="split ratio train,valid,test; example: 0.7,0.2,0.1",
    )
    args = parser.parse_args()

    ratio = parse_ratio(args.ratio)

    if args.mode in ("crawl", "all"):
        crawl_stats = crawl_to_raw(args.limit)
        print("=== Crawl Summary ===")
        print(f"Source pairs={crawl_stats['source_pairs']}")
        print(f"Crawled pairs={crawl_stats['crawled_pairs']}")
        print(f"RAW images={crawl_stats['raw_images']} | RAW labels={crawl_stats['raw_labels']}")
        print(f"RAW path: {RAW}")

    if args.mode in ("preprocess", "all"):
        prep_stats = preprocess_raw(ratio)
        print("=== Preprocess Summary ===")
        print(f"Before clean={prep_stats['before_clean']}")
        print(
            "After clean="
            f"{prep_stats['after_clean']} | Removed bad={prep_stats['removed_bad']}, dup={prep_stats['removed_dup']}"
        )
        print(
            "Split train/valid/test = "
            f"{prep_stats['train']}/{prep_stats['valid']}/{prep_stats['test']}"
        )
        print(f"Saved: {OUT / 'data.yaml'}")


if __name__ == "__main__":
    raise SystemExit(
        "Reference-only script: khong cho phep chay truc tiep. "
        "Hay su dung crawl_data/pipeline.py de thuc thi."
    )
