"""REFERENCE ONLY - KHONG CHAY TRUC TIEP.

Phan cong CHINH THUC (khong chong cheo):
- Nguoi 3: chi sua nhom CLASS/MAPPING (get_vn_class_order, canonical, load_name_map).
- Nguoi 4: chi sua nhom XU LY ANH + LOC CHAT LUONG (parse_yolo_label, xywh_to_xyxy, color_ok, draw_box, gather_pairs, main).
- Nguoi 1: KHONG sua file nay (chi lam pipeline_reference_only.py).
- Nguoi 2: KHONG sua file nay (chi lam pipeline_reference_only.py).
- Nguoi 5: chi review output, data.yaml, thong ke, khong doi logic.

Quy uoc uu tien:
- Neu md va py_ref khac nhau, lay md lam nguon su that.

Quy uoc bo cuc file:
- Cac ham duoc sap xep thanh block lien tuc theo thu tu owner: Nguoi 3 -> Nguoi 4 -> Nguoi 5.
"""

from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
from typing import Any

import cv2
import numpy as np
import yaml


# Các đường dẫn dùng chung cho dữ liệu nguồn và đầu ra preprocess VN.
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
STUDY_ROOT = PROJECT_ROOT.parents[1]
SRC = STUDY_ROOT / "machinelearningBT" / "machinelearningBT" / "leaflogic object detection.v5i.yolov5pytorch"
WORK = PROJECT_ROOT / "demo_data"
OUT = WORK / "processed_vn"

LIMIT = int(os.getenv("LIMIT", "1500"))  # <=0 => lấy toàn bộ
MIN_SAT = float(os.getenv("MIN_SAT", "22"))
MIN_VAL = float(os.getenv("MIN_VAL", "28"))
MIN_COLOR_STD = float(os.getenv("MIN_COLOR_STD", "12"))
MIN_MULTI_CLASSES = int(os.getenv("MIN_MULTI_CLASSES", "2"))
VN_SCOPE = os.getenv("VN_SCOPE", "extended27").strip().lower()

# Danh sách trắng trái cây dùng khi VN_SCOPE không phải all74.
FRUIT_KEYS = {
    "apple fruit",
    "avacado",
    "banana",
    "cashew",
    "coconut",
    "date palm",
    "dragon fruit",
    "figs anjeer",
    "grapes",
    "guava",
    "lemon",
    "lychee",
    "mango",
    "muskmelon",
    "orange",
    "papaya",
    "peach",
    "pear fruit",
    "pineapple",
    "pomegranate",
    "pomelo",
    "soursop",
    "starfruit carambola",
    "strawberry",
    "sugar apple",
    "watermelon",
}

VN_CLASS_CORE6 = [
    "banana",
    "mango",
    "pomelo",
    "dragon fruit",
    "durian",
    "watermelon",
]

VN_CLASS_EXTENDED27 = [
    "banana",
    "mango",
    "pomelo",
    "dragon fruit",
    "durian",
    "watermelon",
    "coconut",
    "guava",
    "papaya",
    "pineapple",
    "lychee",
    "lemon",
    "orange",
    "grapes",
    "starfruit carambola",
    "sugar apple",
    "soursop",
    "avacado",
    "apple fruit",
    "date palm",
    "peach",
    "pear fruit",
    "pomegranate",
    "strawberry",
    "muskmelon",
    "figs anjeer",
    "cashew",
]


# ============================================================
# OWNER: NGUOI 3 (CLASS/MAPPING) - BLOCK LIEN TUC
# ============================================================
def get_vn_class_order() -> list[str]:
    # Trả về thứ tự class mục tiêu theo scope đã chọn.
    if VN_SCOPE == "extended27":
        return VN_CLASS_EXTENDED27[:]
    if VN_SCOPE == "core6":
        return VN_CLASS_CORE6[:]
    if VN_SCOPE == "all74":
        # all74 được xử lý riêng trong main() theo metadata nguồn
        return []

    print(f"[WARN] VN_SCOPE='{VN_SCOPE}' khong hop le, fallback ve 'extended27'")
    return VN_CLASS_EXTENDED27[:]


VI_NAME = {
    "banana": "Chuoi",
    "mango": "Xoai",
    "pomelo": "Buoi",
    "dragon fruit": "Thanh long",
    "durian": "Sau rieng",
    "watermelon": "Dua hau",
    "coconut": "Dua coconut",
    "guava": "Oi",
    "papaya": "Du du",
    "pineapple": "Dua thom",
    "lychee": "Vai",
    "lemon": "Chanh",
    "orange": "Cam",
    "grapes": "Nho",
    "starfruit carambola": "Khe",
    "sugar apple": "Mang cau ta",
    "soursop": "Mang cau xiem",
    "avacado": "Bo",
    "apple fruit": "Tao",
    "date palm": "Cha la",
    "peach": "Dao",
    "pear fruit": "Le",
    "pomegranate": "Luu",
    "strawberry": "Dau tay",
    "muskmelon": "Dua luoi",
    "figs anjeer": "Qua sung",
    "cashew": "Hat dieu",
}


# ===== OWNER: NGUOI 3 (CLASS/MAPPING) =====
def canonical(text: str) -> str:
    # Chuẩn hóa tên class về key ổn định để map/so sánh.
    return re.sub(r"[^a-z0-9]+", " ", text.strip().lower()).strip()


# ===== OWNER: NGUOI 3 (CLASS/MAPPING) =====
def load_name_map(meta_names: Any) -> dict[int, str]:
    # Hỗ trợ cả 2 định dạng names trong data.yaml: list hoặc dict.
    if isinstance(meta_names, list):
        return {i: str(v) for i, v in enumerate(meta_names)}
    if isinstance(meta_names, dict):
        out: dict[int, str] = {}
        for k, v in meta_names.items():
            out[int(k)] = str(v)
        return out
    raise ValueError("Unsupported names format in data.yaml")


# ============================================================
# OWNER: NGUOI 4 (XU LY ANH) - BLOCK LIEN TUC
# ============================================================
def safe_name(text: str) -> str:
    # Tạo tên an toàn cho hệ thống file (thư mục/tệp).
    return re.sub(r"[^a-z0-9]+", "_", canonical(text)).strip("_")


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def parse_yolo_label(label_path: Path, nc: int) -> list[tuple[int, float, float, float, float]]:
    # Chỉ parse các dòng YOLO hợp lệ trong một file nhãn.
    rows: list[tuple[int, float, float, float, float]] = []
    for ln in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        p = ln.split()
        if len(p) != 5:
            continue
        cls = int(float(p[0]))
        x, y, w, h = map(float, p[1:])
        if 0 <= cls < nc and all(0 <= v <= 1 for v in (x, y, w, h)):
            rows.append((cls, x, y, w, h))
    return rows


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def xywh_to_xyxy(x: float, y: float, w: float, h: float, iw: int, ih: int) -> tuple[int, int, int, int]:
    # Chuyển box YOLO chuẩn hóa sang box pixel có clamp biên.
    x1 = max(0, int(round((x - w / 2) * iw)))
    y1 = max(0, int(round((y - h / 2) * ih)))
    x2 = min(iw, int(round((x + w / 2) * iw)))
    y2 = min(ih, int(round((y + h / 2) * ih)))
    return x1, y1, x2, y2


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def color_ok(crop: np.ndarray) -> bool:
    # Chỉ giữ crop nếu độ bão hòa/độ sáng/độ biến thiên màu đủ tốt.
    if crop.size == 0:
        return False
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    sat = float(hsv[..., 1].mean())
    val = float(hsv[..., 2].mean())
    std = float(crop.reshape(-1, 3).std())
    return sat >= MIN_SAT and val >= MIN_VAL and std >= MIN_COLOR_STD


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def draw_box(img: np.ndarray, box: tuple[int, int, int, int], text: str) -> None:
    # Vẽ annotation để kiểm tra trực quan trên ảnh đầu ra.
    x1, y1, x2, y2 = box
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(img, text, (x1, max(15, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 2)


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def gather_pairs() -> list[tuple[str, Path, Path]]:
    # Đọc toàn bộ cặp ảnh-nhãn nguồn từ train/valid/test.
    pairs: list[tuple[str, Path, Path]] = []
    for split in ("train", "valid", "test"):
        img_dir = SRC / split / "images"
        lb_dir = SRC / split / "labels"
        for img in img_dir.glob("*.*"):
            lb = lb_dir / f"{img.stem}.txt"
            if lb.exists():
                pairs.append((split, img, lb))
    return pairs


# ===== OWNER: NGUOI 4 (XU LY ANH) =====
def main() -> None:
    # Tạo bộ dữ liệu tập trung cho VN với lọc class và lọc chất lượng.
    if OUT.exists():
        shutil.rmtree(OUT)

    meta = yaml.safe_load((SRC / "data.yaml").read_text(encoding="utf-8"))
    src_name_map = load_name_map(meta["names"])
    nc = len(src_name_map)

    enforce_fruit_filter = VN_SCOPE != "all74"
    if VN_SCOPE == "all74":
        # Dùng toàn bộ class từ metadata nguồn, giữ nguyên thứ tự nguồn.
        src_key_order: list[str] = []
        src_display_names: list[str] = []
        seen_keys: set[str] = set()
        for i in sorted(src_name_map.keys()):
            raw = str(src_name_map[i])
            key = canonical(raw)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            src_key_order.append(key)
            src_display_names.append(VI_NAME.get(key, raw))

        vn_class_order = src_key_order
        vn_fruit_keys = set(src_key_order)
        out_name_map = {k: i for i, k in enumerate(src_key_order)}
        out_names = src_display_names
    else:
        # Dùng bộ class VN định nghĩa sẵn cho core6/extended27.
        vn_class_order = get_vn_class_order()
        vn_fruit_keys = set(vn_class_order)
        out_name_map = {k: i for i, k in enumerate(vn_class_order)}
        out_names = [VI_NAME.get(k, k) for k in vn_class_order]

    pairs = gather_pairs()
    if LIMIT > 0:
        pairs = pairs[: min(LIMIT, len(pairs))]

    total_boxes = 0
    kept_boxes = 0
    removed_non_fruit = 0
    removed_non_vn = 0
    removed_bad_color = 0
    saved_images = 0
    multi_images = 0

    for split, img_path, lb_path in pairs:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        ih, iw = img.shape[:2]
        labels = parse_yolo_label(lb_path, nc)
        total_boxes += len(labels)

        kept_rows: list[str] = []
        dets: list[tuple[tuple[int, int, int, int], str]] = []
        cls_in_image: set[str] = set()

        for idx, (cls, x, y, w, h) in enumerate(labels):
            key = canonical(src_name_map.get(cls, str(cls)))

            # Bước 1: lọc theo class.
            if enforce_fruit_filter and key not in FRUIT_KEYS:
                removed_non_fruit += 1
                continue
            if key not in vn_fruit_keys:
                removed_non_vn += 1
                continue

            x1, y1, x2, y2 = xywh_to_xyxy(x, y, w, h, iw, ih)
            crop = img[y1:y2, x1:x2]
            # Bước 2: lọc chất lượng ảnh theo thống kê màu.
            if not color_ok(crop):
                removed_bad_color += 1
                continue

            out_cls = out_name_map[key]
            kept_rows.append(f"{out_cls} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            dets.append(((x1, y1, x2, y2), VI_NAME.get(key, key)))
            cls_in_image.add(key)
            kept_boxes += 1

            crop_dir = OUT / "crops" / safe_name(VI_NAME.get(key, key))
            crop_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(crop_dir / f"{img_path.stem}_obj{idx}.jpg"), crop)

        if not kept_rows:
            continue

        out_img = OUT / split / "images" / img_path.name
        out_lb = OUT / split / "labels" / f"{img_path.stem}.txt"
        out_img.parent.mkdir(parents=True, exist_ok=True)
        out_lb.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(img_path, out_img)
        out_lb.write_text("\n".join(kept_rows) + "\n", encoding="utf-8")
        saved_images += 1

        ann = img.copy()
        for box, label in dets:
            draw_box(ann, box, label)

        ann_path = OUT / "annotated" / split / img_path.name
        ann_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(ann_path), ann)

        if len(cls_in_image) >= MIN_MULTI_CLASSES:
            # Lưu ảnh chẩn đoán multi-fruit cho ảnh có nhiều class.
            multi_images += 1
            mf_path = OUT / "multi_fruit" / split / img_path.name
            mf_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(mf_path), ann)

    write_yaml(out_names)

    print("=== VN Fruit Preprocessing Summary ===")
    print(f"VN scope: {VN_SCOPE} | Classes used: {len(vn_class_order)}")
    print(f"Source pairs: {len(gather_pairs())} | Processed pairs: {len(pairs)}")
    print(f"Boxes total: {total_boxes} | Kept: {kept_boxes}")
    print(f"Removed non-fruit: {removed_non_fruit}")
    print(f"Removed non-VN fruit: {removed_non_vn}")
    print(f"Removed by color-check: {removed_bad_color}")
    print(f"Saved images: {saved_images}")
    print(f"Multi-fruit images (>= {MIN_MULTI_CLASSES} classes): {multi_images}")
    print(f"Saved data.yaml: {OUT / 'data.yaml'}")


# ============================================================
# OWNER: NGUOI 5 (QA OUTPUT REVIEW) - BLOCK LIEN TUC CUOI FILE
# ============================================================
def write_yaml(names: list[str]) -> None:
    # Ghi file manifest của bộ dữ liệu đã preprocess cho VN.
    data = {
        "path": str(OUT),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "nc": len(names),
        "names": names,
    }
    (OUT / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(
        "Reference-only script: khong cho phep chay truc tiep. "
        "Hay su dung crawl_data/preprocess_vn_fruits.py de thuc thi."
    )
