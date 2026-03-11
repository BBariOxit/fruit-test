# Giải thích script `crawl_data/pipeline.py`

## Lưu ý phân công
- Phân công chính thức theo người nằm trong `crawl_data/PHAN_CONG_NGUOI_*.md`.
- `crawl_data/reference_only/pipeline_reference_only.py` chỉ là bản đồ tham khảo theo owner, không phải file chạy.
- File thực thi để tạo dữ liệu vẫn là `crawl_data/pipeline.py`.

## 1. Mục tiêu
`pipeline.py` là script tổng hợp crawl + preprocess tiêu chuẩn, thay thế cho 3 script cũ.

## 2. Nguồn crawl
- Nguồn dữ liệu: `SRC = STUDY_ROOT/machinelearningBT/machinelearningBT/leaflogic object detection.v5i.yolov5pytorch`
- Dữ liệu được quét từ 3 split: `train`, `valid`, `test`.
- Mỗi ảnh sẽ được ghép với nhãn cùng `stem` trong `labels/`.

## 3. Các mode chạy
- `--mode crawl`: chỉ lấy dữ liệu về `demo_data/raw`.
- `--mode preprocess`: chỉ làm sạch + dedup + chia split từ `demo_data/raw`.
- `--mode all`: chạy liên tiếp crawl rồi preprocess.

## 4. Nguyên lý xử lý
- Validate nhãn YOLO bằng `ok_label()`.
- Loại ảnh trùng bằng hash md5.
- Chia train/valid/test theo `--ratio` (mặc định `0.7,0.2,0.1`).
- Tạo `demo_data/processed/data.yaml`.

## 5. Ví dụ lệnh
- `python crawl_data/pipeline.py --mode crawl --limit 200`
- `python crawl_data/pipeline.py --mode preprocess`
- `python crawl_data/pipeline.py --mode all --limit 200`

## 6. Script liên quan thứ 2
- `crawl_data/preprocess_vn_fruits.py` là nhánh preprocess nâng cao riêng cho trái cây VN (lọc class VN, color-check, crops/annotated/multi_fruit).
