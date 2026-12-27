# 0028. LoRA V11: danh sách 8B dài hơn và dữ liệu đa dạng hơn

- **Trạng thái:** Đã duyệt để train. Chưa có kết quả, chưa thay V10.
- **Ngày:** 2026-12-27
- **Yêu cầu liên quan:** CR-01, CR-03, CR-05, DR-02, DR-04

## Bối cảnh

- Nhóm có thêm điểm Qwen 8B trên top 50 của S1 cho [8.529 câu](../experiments/2026-12-27-s1-merit-resume.md) và [1.703 câu LaSCo](../experiments/2026-12-26-lasco-s1-rerank8b.md). V10 chỉ học top 20 của 5.930 câu.
- Ở các câu mà 8B xếp ảnh đích ngoài top 5, phần lớn ảnh đứng trên có điểm sát ảnh đích. Đây có thể là ảnh đúng chưa có nhãn, nên không loại các câu này.
- V10 học nguyên ký hiệu `[REF1]` của MERIT. [Phép đo ngày 27/12](../experiments/2026-12-27-reference-photo-probe.md) cho thấy đổi sang cách gọi tự nhiên không làm V10 kém đi, và nhãn chèn trước ảnh chưa có lợi ổn định.

## Quyết định

- **Student:** `Qwen/Qwen3-VL-Reranker-2B` gốc với adapter mới rank 32. Không train tiếp từ V10 và không dùng trọng số V10.
- **Dữ liệu:** 9.749 câu, 325.395 cặp, trong đó 6.405 câu V10 chưa học.

| Nguồn | Số câu |
| :--- | ---: |
| MERIT | 3.392 |
| CIRR | 2.400 |
| LaSCo | 1.694 |
| FashionIQ | 1.543 |
| M-FashionIQ | 431 |
| OACIRR Fashion | 220 |
| CIRCO | 69 |

- **Danh sách:** 32 ảnh gồm 16 ảnh 8B chấm cao nhất, 8 ảnh S1 xếp cao và 8 ảnh ngẫu nhiên, luôn có ảnh đích đã được chấm. Câu chỉ có top 20 thì dùng cả 20 ảnh. Sau khi lọc có 9.110 danh sách đủ 32 ảnh, còn lại ngắn hơn. Điểm 8B của các lượt trước được ghép vào, vì nhiều ảnh đích MERIT nằm ngoài top 50.
- **Ảnh đích bị 8B bác:** bỏ các ảnh đích phát hành mà 8B chấm dưới 0,08 khi câu còn ảnh đích khác, theo nhãn của [ADR 0025](0025-embed-train-data.md).
- **Cách gọi ảnh:** đổi toàn bộ `[REFn]` khi train, chia đều bốn cách như "the first image" và "photo 1". Khi suy luận, `query_normalizer.natural_references: true` đổi `[REFn]` thành `image n` bằng một luật cố định. Mặc định tắt nên V10 không đổi.
- **Loss và tối ưu:** giữ như [V10](0023-reranker-lora-v10.md), gồm KL 1,0, BCE 0,25, lr 1e-4, một epoch. Nhãn âm mà 8B chấm từ 0,5 bị bỏ.
- **Bộ nhớ:** lượt forward trên 21.504 token tính lại activation. Phần lớn là danh sách MERIT.
- **Tách tập đánh giá:** bỏ mọi câu có ảnh tham chiếu hoặc ảnh đúng trùng với câu val, và gỡ các ảnh đó khỏi mọi danh sách. Đối chiếu theo ID và SHA-256 nội dung. Ảnh LaSCo train chỉ đối chiếu theo ID COCO vì máy không có file. Ảnh khác trong kho tìm kiếm của val, gồm cả ảnh mang nhãn âm, vẫn có thể xuất hiện khi train. Nhãn val không được dùng để train.
- **Chọn bản nộp:** so V11 với V10 bằng Overall trên cả 1.403 câu của `data/cir/val`, cùng danh sách 100 ảnh của [WeMM](0027-wemm-v10.md). Bản cao hơn được chọn. Quy tắc này được chốt trước khi có điểm V11.
- **PinPoint:** cùng notebook, một tiến trình riêng chấm 1.000 câu cố định sau khi checkpoint đã khóa. Tiến trình train không nhận đường dẫn PinPoint. Notebook không đọc nhãn, điểm được tính trên máy. Kết quả chỉ để báo cáo.

Mọi con số nằm trong [reranker_lora_v11.yaml](../../configs/reranker_lora_v11.yaml).

## Hệ quả

- Tổng tham số không đổi so với V10 vì adapter cùng kích thước: 3.956.665.152 với WeMM đã cắt từ vựng, hoặc 4.883.206.976 nếu đếm theo trọng số phát hành. Cách đếm này vẫn chờ TA xác nhận.
- **Nguồn câu và nhãn chưa được TA xác nhận.** 2.565 trong 9.749 câu train (1.840 MERIT, 725 FashionIQ) do Claude (`claude-opus-5-6`), một model đóng, viết lại ngày 24/12/2026, theo trường `writer` của `data/external_cir/embed_v1/rewrites.json` và [ADR 0025](0025-embed-train-data.md). V10 không học câu nào trong số này. Một phần nhãn của LaSCo cũ, CIRCO và OACIRR do Codex đề xuất, như V10. Chưa nộp V11 khi TA chưa đồng ý, vì CR-01 và CR-02.
- V10 chưa có điểm trên 1.403 câu. Theo yêu cầu của Thắng, lượt này train V11 trước. Phải chấm V10 trên danh sách WeMM đã lưu rồi mới chọn được bản nộp. Điểm PinPoint không thay được phép so này.
- V10 đã học 271 câu có ảnh chung với câu val, còn V11 đã loại các câu này. Phép so vì vậy hơi có lợi cho V10.
- V11 đổi dữ liệu, độ dài danh sách và cách gọi ảnh cùng lúc, nên không tách được đóng góp của từng phần.
- 916 câu MERIT trong tập train đến từ split test đã phát hành của MERIT, như nhóm đã khai báo trong [báo cáo](../report/README.md). Không báo điểm độc lập trên toàn bộ MERIT test.
- Cứ 40 bước, nếu tốc độ đo được không kịp giờ thì epoch được cắt ngắn và lịch lr kết thúc sớm. Khi sắp hết giờ, train dừng ở bước vừa xong và vẫn xuất adapter. `summary.json` ghi `full_epoch`, `time_truncated` hoặc `kl_failed`. Trạng thái cuối không đi tiếp sang validation.
