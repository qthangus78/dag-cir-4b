# Viết lại truy vấn MERIT cho tự nhiên hơn

**1.891 truy vấn đầu vào → 1.891 câu đầu ra. Mỗi `query_id` xuất hiện đúng một lần.**

Chỉnh câu tiếng Anh cho tự nhiên và giữ nguyên ý định tìm kiếm. Mỗi câu đã duyệt thay thế câu cũ trong cùng bản ghi. Bản gốc dùng để đối chiếu. Tổng số truy vấn của tập ghép vẫn là **31.116**.

## 1. Dữ liệu đầu vào

Trong `outputs/cir_review/MERIT_queries.zip`, cả 1.891 câu ở trường `text_to_rewrite` đều bắt đầu bằng “Find a product of” và không câu nào có dấu hỏi. Có 1.861 câu dùng hai ảnh và 30 câu dùng ba ảnh.

| Tệp trong ZIP | Số truy vấn | Phạm vi |
|---|---:|---|
| `merit.jsonl` | 585 | Mẫu train gốc đã lọc |
| `merit_shoes.jsonl` | 150 | Mẫu giày |
| `merit_multi.jsonl` | 1.156 | Mẫu nhiều đích từ test công khai MERIT đã loại giao với hai tập đánh giá khóa riêng |
| **Tổng** | **1.891** | **Không gồm 80 truy vấn holdout và 30 truy vấn giày val** |

Mỗi dòng JSONL là một truy vấn. Dùng `text_to_rewrite` để viết lại và `original_text` để đối chiếu khi cần. Giữ nguyên `query_id` và thứ tự `reference_ids`. Xem [quy trình ghép dữ liệu](external-cir-import.md) và [quyết định về nhãn distillation](../decisions/0010-offline-label-distillation.md).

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
| Hội thoại dạng trần thuật | 20% | 378 |
| Mệnh lệnh | 18,3% | 346 |
| Câu hỏi | 16,7% | 316 |
| Từ khóa ngắn | 15% | 284 |
| Sửa ngữ pháp sát câu gốc | 5% | 94 |
| **Tổng** | **100%** | **1.891** |

Về độ dài, có thể thử 10% câu từ 5–10 từ, 25% từ 11–15 từ, 40% từ 16–25 từ, 20% từ 26–35 từ và 5% trên 35 từ. Đếm theo khoảng trắng, mỗi thẻ ảnh tính là một từ. Cho phép câu dài hơn khi có ba ảnh hoặc nhiều điều kiện.

[Bài báo PinPoint, mục 3.1.2 và Bảng 2](https://arxiv.org/pdf/2603.04598#page=3) mô tả sự khác biệt về độ dài, dạng câu và công bố tỷ lệ câu hỏi 16,7%. Các tỷ lệ còn lại ở trên là đề xuất cho MERIT. Theo DR-02, không dùng truy vấn, ảnh hay nhãn PinPoint để tạo mẫu train hoặc tinh chỉnh.

## 4. Định dạng đầu ra

Trả về JSONL, mỗi dòng chỉ có `query_id` và `rewritten_text`. Giữ nguyên ba nhóm tệp đầu vào để đối chiếu. Dòng dưới đây minh họa cách lưu truy vấn giày ở mục 2.

```json
{"query_id":"merit:train:10","rewritten_text":"Find sleek, modern shoes that fasten like the ones in [REF1] and match the color of [REF2]."}
```

Khi ghép vào dữ liệu train, nối theo `query_id` và chỉ thay `modification_text` của dòng tương ứng. Giữ nguyên ID ảnh, thứ tự tham chiếu, nhãn dương, nhãn âm khó và split.

## 5. Kiểm tra trước khi ghép

- [ ] Ba tệp lần lượt có 585, 150 và 1.156 dòng. Tổng cộng có đúng 1.891 ID duy nhất và tập ID khớp hoàn toàn với đầu vào.
- [ ] Mỗi `rewritten_text` là một chuỗi tiếng Anh không rỗng, chỉ chứa một yêu cầu tìm kiếm.
- [ ] Mỗi thẻ ảnh xuất hiện đúng một lần, đúng thứ tự và đúng thuộc tính. Có 1.861 câu dùng hai ảnh và 30 câu dùng ba ảnh.
- [ ] Giữ loại sản phẩm, điều kiện bổ sung, phủ định, quan hệ AND/OR và mức độ so sánh. Không tự thêm màu, chất liệu hoặc chi tiết từ tiêu đề sản phẩm.
- [ ] Có thể sửa ngữ pháp mà không cần xem ảnh. Nếu câu gốc mơ hồ, kiểm tra ảnh tham chiếu và sửa ngay trên cùng ID trước khi duyệt.
- [ ] Sau khi ghép, tập train vẫn có 31.116 truy vấn. Hai tập đánh giá MERIT đã khóa giữ nguyên.
