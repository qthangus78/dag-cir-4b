# Viết lại truy vấn MERIT cho tự nhiên hơn

**1.891 truy vấn đầu vào → 1.891 câu đầu ra. Mỗi `query_id` xuất hiện đúng một lần.**

Chỉnh câu tiếng Anh cho tự nhiên và giữ nguyên ý định tìm kiếm. Mỗi câu đã duyệt thay thế câu cũ trong cùng bản ghi. Bản gốc dùng để đối chiếu. Tổng số truy vấn của tập ghép vẫn là **31.116**.

## 1. Dữ liệu đầu vào

Ngày 17/12/2026 đã thay 800 câu trong các manifest train nghiên cứu. Lấy 428 ID từ hai lô cũ sau khi loại 72 ID trùng, ưu tiên 372 câu V3 và sửa 58 câu theo điều kiện gốc bằng quy tắc CPU. Còn 1.061 câu hai ảnh và 30 câu ba ảnh. Tệp cục bộ `data/external_cir/merit_rewrites.json` lưu câu gốc, câu mới và thứ tự tham chiếu sau khi ghép. Giữ tệp này khi chạy lại `scripts/export_cir_review.py` để đối chiếu teacher trên câu gốc. ZIP review đánh dấu câu đã xử lý bằng trường `rewritten_text` khác rỗng.

Bản sao manifest và ZIP review trước khi sửa (`outputs/merit_merge800/backup/`) đã được xóa ngày 24/12/2026 theo yêu cầu của nhóm. Câu gốc của 800 câu còn trong `data/external_cir/merit_rewrites.json`. Đối chiếu từng câu sửa tại `outputs/merit_merge800/repairs.jsonl`. Trong summary distillation của lần ghép này, `inputs_sha256` ghi đầu vào lịch sử, `merit_rewrites` ghi hash ngay trước và sau khi sửa. Chỉ sử dụng cho nghiên cứu ngoại tuyến khi Q7 còn mở. Chưa có kết quả chấm người độc lập cho toàn bộ 800 câu.

Trong `outputs/cir_review/MERIT_queries.zip`, cả 1.891 câu ở trường `text_to_rewrite` đều bắt đầu bằng “Find a product of” và không câu nào có dấu hỏi. Có 1.861 câu dùng hai ảnh và 30 câu dùng ba ảnh.

| Tệp trong ZIP | Tổng | Đã thay | Còn lại | Phạm vi |
|---|---:|---:|---:|---|
| `merit.jsonl` | 585 | 253 | 332 | Mẫu train gốc đã lọc |
| `merit_shoes.jsonl` | 150 | 64 | 86 | Mẫu giày |
| `merit_multi.jsonl` | 1.156 | 483 | 673 | Mẫu nhiều đích từ test công khai MERIT đã loại giao với hai tập đánh giá khóa riêng |
| **Tổng** | **1.891** | **800** | **1.091** | **Không gồm 80 truy vấn holdout và 30 truy vấn giày val** |

Mỗi dòng JSONL là một truy vấn. Khi chọn lô tiếp theo, chỉ lấy dòng có `rewritten_text` trống. Dùng `text_to_rewrite` để viết lại và `original_text` để đối chiếu khi cần. Giữ nguyên `query_id` và thứ tự `reference_ids`. Xem [quy trình ghép dữ liệu](external-cir-import.md) và [quyết định về nhãn distillation](../decisions/0010-offline-label-distillation.md).

## 2. Mẫu viết lại

Mỗi dòng minh họa kết quả duy nhất cho một truy vấn. Dùng các thẻ `[REF1]`, `[REF2]`, `[REF3]` như trong ZIP. Số trên thẻ chỉ vị trí ảnh trong `reference_ids`, bắt đầu từ 1.

| Query ID | Câu tiếng Anh đầu ra |
|---|---|
| `merit:train:10` | Find sleek, modern shoes that fasten like the ones in [REF1] and match the color of [REF2]. |
| `merit:train:89629` | I'd like a chair made of the same material as [REF1], in the color of [REF2], with extra padding on the seat. |
| `merit:test:428` | Can you find a suitcase with sleek vertical grooves, wheels like those in [REF1] and a lock like the one in [REF2]? |
| `merit:train:40199` | A quilted handbag with a brand logo, combining the color of [REF1], the material of [REF2] and the style of [REF3]. |

Với truy vấn ghế, “extra padding” giữ ý so sánh của “more cushioned”. Chỉ viết “a padded seat” sẽ làm mất yêu cầu tăng độ êm. Với truy vấn túi xách, cần giữ cả họa tiết chần bông và logo ngoài ba thuộc tính lấy từ ảnh.

## 3. Phân phối đề xuất trên 1.891 truy vấn

Chọn **một phong cách chính cho mỗi ID**. Phân bổ các phong cách giữa những truy vấn khác nhau, kể cả trong cùng danh mục sản phẩm. Bảng dưới đây là mục tiêu tham khảo. Ưu tiên giữ đủ nghĩa nếu một câu không phù hợp với phong cách dự kiến.

| Phong cách chính | Tỷ lệ dự kiến | Số truy vấn |
|---|---:|---:|
| Mô tả tự nhiên | 25% | 473 |
| Hội thoại dạng trần thuật | 25% | 473 |
| Mệnh lệnh | 25% | 473 |
| Câu hỏi | 20% | 378 |
| Sửa ngữ pháp sát câu gốc | 5% | 94 |
| **Tổng** | **100%** | **1.891** |

Không sinh dạng liệt kê từ khóa. Trong 300 câu mới, phân bổ lần lượt 75, 75, 75, 60 và 15 câu cho năm dạng trên. Giữ nguyên 72 câu lịch sử khi chấm lại. Không ép độ dài nếu phải bỏ thuộc tính.

### Dựng lại notebook V4 cho lô 300 + 72

Từ thư mục gốc, chạy `python kaggle/build_merit_paraphrase_v4.py`. Builder đọc dữ liệu nhúng trong `outputs/merit_v3/merit-300-new-72-recheck-v3.ipynb`, kiểm SHA-256 rồi ghi `merit-300-new-72-recheck-v4.ipynb` và `new300.jsonl` vào `outputs/merit_v4/`. Giữ notebook V3 khi chuyển máy vì Git không lưu `outputs/`. Lệnh này dùng lại danh sách ID của V3 và chỉ dựng notebook. Muốn chọn ID chưa xử lý, lọc ZIP review theo mục 1.

Các tỷ lệ trên là đề xuất cho MERIT. Theo DR-02, không dùng truy vấn, ảnh hay nhãn PinPoint để tạo mẫu train hoặc tinh chỉnh.

Với trang phục, dùng “garment” hoặc “clothing item”. Giữ “fabric” khi nói về chất liệu. Phân biệt họa tiết với chất liệu, loại sản phẩm với phong cách và yêu cầu lắp ráp với tình trạng đã lắp. Giữ cả hướng, mức độ so sánh và phạm vi phủ định. Khi trích xuất, chỉ chuẩn hóa REF1 thành [REF1] nếu chính đoạn trích chứa thẻ [REF1] nguyên văn. Thiếu bằng chứng phải chuyển sang kiểm tra lại.

## 4. Định dạng đầu ra

Trả về JSONL, mỗi dòng chỉ có `query_id` và `rewritten_text`. Giữ nguyên ba nhóm tệp đầu vào để đối chiếu. Dòng dưới đây minh họa cách lưu truy vấn giày ở mục 2.

```json
{"query_id":"merit:train:10","rewritten_text":"Find sleek, modern shoes that fasten like the ones in [REF1] and match the color of [REF2]."}
```

Khi ghép vào dữ liệu train, nối theo `query_id` và chỉ thay `modification_text` của dòng tương ứng. Giữ nguyên ID ảnh, thứ tự tham chiếu, nhãn dương, nhãn âm khó và split.

## 5. Kiểm tra trước khi ghép

- [ ] Khi hoàn tất toàn bộ MERIT, ba tệp lần lượt có 585, 150 và 1.156 dòng. Tổng cộng có đúng 1.891 ID duy nhất và tập ID khớp hoàn toàn với đầu vào.
- [ ] Mỗi `rewritten_text` là một chuỗi tiếng Anh không rỗng, chỉ chứa một yêu cầu tìm kiếm.
- [ ] Mỗi thẻ ảnh xuất hiện đúng một lần, đúng thứ tự và đúng thuộc tính. Có 1.861 câu dùng hai ảnh và 30 câu dùng ba ảnh.
- [ ] Giữ loại sản phẩm, điều kiện bổ sung, phủ định, quan hệ AND/OR và mức độ so sánh. Không tự thêm màu, chất liệu hoặc chi tiết từ tiêu đề sản phẩm.
- [ ] Có thể sửa ngữ pháp mà không cần xem ảnh. Nếu câu gốc mơ hồ, kiểm tra ảnh tham chiếu và sửa ngay trên cùng ID trước khi duyệt.
- [ ] Sau khi ghép, tập train vẫn có 31.116 truy vấn. Hai tập đánh giá MERIT đã khóa giữ nguyên.
