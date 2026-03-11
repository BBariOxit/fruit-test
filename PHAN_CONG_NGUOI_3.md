# Phân Công Người 3

## Script phụ trách chính
1. `crawl_data/preprocess_vn_fruits.py` (nhóm CLASS/MAPPING)

## Vai trò
Phụ trách chuẩn hóa tên class, chọn scope class và map class id đầu ra.

## Phạm vi được sửa
- `get_vn_class_order()`
- `canonical()`
- `load_name_map()`
- Danh sách class/scope: `VN_CLASS_CORE6`, `VN_CLASS_EXTENDED27`, `VN_SCOPE`
- Mapping tên hiển thị: `VI_NAME`

## Không sửa
- Các hàm xử lý ảnh/chất lượng: `parse_yolo_label()`, `xywh_to_xyxy()`, `color_ok()`, `draw_box()`
- Vòng lặp xử lý chính trong `main()`
- Toàn bộ `crawl_data/pipeline.py`

## Mục tiêu đầu ra
- `processed_vn/data.yaml` có `nc` và `names` đúng với scope.
- Class id đầu ra ổn định, không lệch mapping.

## Mục kiểm thử
- `VN_SCOPE=core6 python crawl_data/preprocess_vn_fruits.py`
- `VN_SCOPE=extended27 python crawl_data/preprocess_vn_fruits.py`
- So sánh `data.yaml` giữa các scope.

## Tham chiếu py ref
- `crawl_data/reference_only/preprocess_vn_fruits_reference_only.py` (các marker `OWNER: NGUOI 3 (CLASS/MAPPING)`)
