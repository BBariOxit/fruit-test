# Crawl Data Module

## Mục tiêu
Thư mục `crawl_data/` chứa toàn bộ script và tài liệu liên quan đến crawl + preprocess dữ liệu.

## Quy ước từ bây giờ
- Script nào thuộc crawl/preprocess thì đặt trong `crawl_data/`.
- Tài liệu `.md` liên quan crawl/preprocess đặt trong `crawl_data/`.
- Nếu phát sinh phần mới, tạo folder riêng và để script + tài liệu trong đúng module đó.

## Quy ước phân công (cập nhật)
- Nguồn phân công chính thức: `crawl_data/PHAN_CONG_NGUOI_1.md` -> `crawl_data/PHAN_CONG_NGUOI_5.md`.
- File `crawl_data/reference_only/*.py` chỉ dùng để khoanh vùng code theo owner, không chạy trực tiếp.
- Nếu có khác biệt nội dung giữa tài liệu tổng quan và file phân công: ưu tiên `PHAN_CONG_NGUOI_*.md`.
- File chạy chính vẫn là `crawl_data/pipeline.py` và `crawl_data/preprocess_vn_fruits.py`.

## Script hiện tại (rút gọn còn 2)
1. `crawl_data/pipeline.py` (pipeline chuẩn crawl + preprocess)
2. `crawl_data/preprocess_vn_fruits.py` (pipeline nâng cao cho trái cây VN)

## Nguồn crawl chung
Tất cả script crawl đều lấy dữ liệu nguồn từ:
`Study/machinelearningBT/machinelearningBT/leaflogic object detection.v5i.yolov5pytorch`

Cơ chế lấy dữ liệu:
- Duyệt 3 split `train/valid/test`.
- Quét ảnh trong `images/`.
- Tìm label cùng tên trong `labels/`.
- Chỉ giữ cặp `(image, label)` hợp lệ để đưa vào pipeline.

## Cách chạy nhanh
- Crawl RAW: `python crawl_data/pipeline.py --mode crawl --limit 200`
- Preprocess từ RAW: `python crawl_data/pipeline.py --mode preprocess`
- Full pipeline: `python crawl_data/pipeline.py --mode all --limit 200`
- VN preprocess nâng cao: `python crawl_data/preprocess_vn_fruits.py`
