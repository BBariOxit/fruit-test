# Tổng Quan 2 Script Trong `crawl_data`

## 1) Mục tiêu chung
Hai file `.py` phối hợp để tạo dữ liệu huấn luyện YOLO từ cùng một nguồn dataset, nhưng phục vụ hai hướng khác nhau:
- Hướng chuẩn, đơn giản, ổn định để train tổng quát.
- Hướng nâng cao, chuyên biệt cho trái cây Việt Nam.

## Quy ước phân công và tài liệu
- Phân công chính thức theo người: `crawl_data/PHAN_CONG_NGUOI_1.md` đến `crawl_data/PHAN_CONG_NGUOI_5.md`.
- File trong `crawl_data/reference_only/` là tài liệu khoanh vùng code theo owner, không dùng để chạy.
- Hai file chạy thật để tạo dữ liệu vẫn là `crawl_data/pipeline.py` và `crawl_data/preprocess_vn_fruits.py`.

---

## 2) File 1: `pipeline.py`

### Chức năng chính
Tạo pipeline chuẩn gồm 2 bước:
1. Crawl dữ liệu về `demo_data/raw`.
2. Preprocess dữ liệu từ RAW sang `demo_data/processed`.

### Công dụng thực tế
- Dùng khi cần bộ dữ liệu YOLO chuẩn nhanh, dễ tái lập.
- Hữu ích cho chạy hằng ngày hoặc CI vì luồng đơn giản và ổn định.

### Các hàm quan trọng
- `gather_pairs()`: quét và ghép cặp ảnh-nhãn từ `train/valid/test`.
- `crawl_to_raw(limit)`: lấy mẫu và copy về RAW.
- `ok_label(lb, nc)`: kiểm tra nhãn YOLO hợp lệ.
- `preprocess_raw(ratio)`: làm sạch, bỏ trùng (md5), chia train/valid/test.
- `write_yaml(...)`: tạo `data.yaml` cho YOLO.
- `main()`: điều phối mode `crawl|preprocess|all`.

---

## 3) File 2: `preprocess_vn_fruits.py`

### Chức năng chính
Preprocess nâng cao cho trái cây VN, có lọc theo class và chất lượng ảnh.

### Công dụng thực tế
- Dùng khi cần dữ liệu chuyên biệt trái cây Việt Nam.
- Hữu ích cho phân tích chất lượng dữ liệu và debug trực quan.

### Các hàm quan trọng
- `get_vn_class_order()`: chọn bộ class theo `VN_SCOPE` (`core6|extended27|all74`).
- `canonical()`, `load_name_map()`: chuẩn hóa tên class và map metadata.
- `parse_yolo_label(...)`: parse nhãn YOLO hợp lệ.
- `xywh_to_xyxy(...)`: đổi box YOLO -> box pixel.
- `color_ok(crop)`: lọc crop theo ngưỡng màu (sat/val/std).
- `draw_box(...)`: vẽ annotation phục vụ kiểm tra.
- `write_yaml(...)`: tạo `processed_vn/data.yaml`.
- `main()`: thực thi toàn bộ lọc class + lọc chất lượng + xuất artifact.

---

## 4) Liên quan với nhau như thế nào?

### Điểm chung
- Cùng nguồn dữ liệu: `leaflogic object detection.v5i.yolov5pytorch`.
- Cùng mục tiêu cuối: tạo dữ liệu YOLO có `images/labels` + `data.yaml`.
- Cùng có bước đọc nhãn và ghi cấu trúc split.

### Cách dùng cùng nhau
- Dùng `pipeline.py` để có bộ chuẩn nhanh (`demo_data/processed`).
- Dùng `preprocess_vn_fruits.py` để có bộ chuyên sâu VN (`demo_data/processed_vn`).
- Hai output tách riêng, không ghi đè nhau.

---

## 5) Điểm khác biệt cốt lõi (dễ nhớ)

| Tiêu chí | `pipeline.py` | `preprocess_vn_fruits.py` |
|---|---|---|
| Mục tiêu | Bộ dữ liệu chuẩn tổng quát | Bộ dữ liệu trái cây VN chuyên biệt |
| Độ phức tạp | Thấp, ổn định | Cao hơn, nhiều bước lọc |
| Lọc class | Không chuyên biệt VN | Có `VN_SCOPE` và whitelist trái cây |
| Lọc chất lượng màu | Không | Có (`MIN_SAT`, `MIN_VAL`, `MIN_COLOR_STD`) |
| Artifact phụ | Không | Có `crops`, `annotated`, `multi_fruit` |
| Output | `demo_data/processed` | `demo_data/processed_vn` |

---

## 6) Chọn file nào trong từng tình huống?
- Cần nhanh, gọn, dễ chạy: dùng `pipeline.py`.
- Cần tập trung trái cây VN và kiểm soát chất lượng mạnh: dùng `preprocess_vn_fruits.py`.
- Cần cả hai góc nhìn: chạy cả hai và so sánh chất lượng/hiệu quả huấn luyện.
