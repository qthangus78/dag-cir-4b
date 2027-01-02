# 0028. Từ V11 đến gói train V11-C

Ngày 27–28/12/2026 · DR-02, DR-04, CR-03

**Gói đã dùng cho [WeMM V2-D và reranker V12-D](0037-wemm-v2d-v12d.md) là V11-C.** V11-B và V11-C là hai lần sửa dữ liệu. Trong ba gói này, nhóm chỉ đo riêng reranker V11 trên gói đầu tiên.

| Chỉ số của một epoch | V11 | V11-B | V11-C |
| :--- | ---: | ---: | ---: |
| Câu train | 9.749 | 9.770 | 10.493 |
| Câu CIRR có nhiều ảnh đúng | — | 0 | 1.397 |
| Nhãn dương | 11.837 | 18.135 | 24.838 |
| Nhãn âm | 28.342 | 35.887 | 48.570 |
| Câu LaSCo thiếu ảnh âm | 1.602 | 833 | 816 |
| Danh sách thiếu ảnh đúng | 203 | 37 | 0 |
| Câu thuộc lô viết lại ngày 24/12 | 2.565 | 2.580 | 2.738 |

Mỗi gói giữ riêng 160 câu để đo KL. Số nhãn tính trong gói trước khi cân trọng số BCE. Xem [quy tắc gộp nhãn, nguồn câu và khác biệt với dữ liệu hiện tại](0031-one-train-set.md).

## V11

[V11](../../configs/reranker_lora_v11.yaml) khởi tạo LoRA rank 32 mới trên Qwen3-VL-Reranker-2B gốc. Giữ KL 1,0, BCE 0,25 và tốc độ học 1e-4 của [V10](0023-reranker-lora-v10.md). Danh sách 32 ảnh gồm 16 ảnh điểm 8B cao nhất, 8 ảnh tiếp theo theo S1 và 8 ảnh ngẫu nhiên. Danh sách 20 ảnh dùng toàn bộ. Khi train, đổi `[REFn]` thành một trong bốn cách gọi ảnh tự nhiên. Khi truy hồi, dùng `image n`.

Nhóm chốt trước khi đo rằng sẽ chọn bản có Overall cao hơn trên cùng 100 ứng viên WeMM của 1.403 câu val. [V11 đạt 0,540747](../experiments/2026-12-28-reranker-lora-v12d.md#v11), thấp hơn V10 (0,547658). V11 dừng ở bước 530/610. V10 từng học 271 câu có ảnh chung với câu val mà V11 loại ra. Có 916 câu MERIT từ split test công khai trong tập train V11, nên không báo điểm độc lập trên toàn bộ MERIT test.

Trong 9.749 câu của V11 có 1.840 câu MERIT và 725 câu FashionIQ thuộc [lô viết lại ngày 24/12](../experiments/2026-12-28-reranker-lora-v12d.md#v12-d) do nhóm xác nhận dùng Qwen3.8-27B. V10 không học các câu này.

Bộ dựng đọc hai tập train theo thứ tự ưu tiên và bỏ sót 6.303 nhãn dương cùng 7.532 nhãn âm đã rà. Ở 5.837 câu, danh sách KL xếp ảnh khác cao hơn ảnh đúng. Bộ lọc 8B còn loại một phần ảnh âm khó đã rà. Nhiều yếu tố thay đổi cùng lúc nên chưa tách được tác động từng lỗi.

## V11-B

[Bộ dựng](../../kaggle/lora_v11_plan.py) chuyển sang [tập train chung](0031-one-train-set.md). Ảnh đúng trong danh sách KL nhận logit cao nhất, kể cả đích phát hành chưa có điểm 8B. Nhãn âm đã rà được ưu tiên khi 8B phản đối. Ảnh âm mâu thuẫn được giữ để học BCE và loại khỏi KL. Khi người rà bác đích phát hành, đích giữ điểm gốc và nhãn âm phải qua bộ lọc 8B.

[WeMM V2-B](../experiments/2026-12-28-wemm-query-v2.md#v2-b) dùng gói này. Nhóm hủy phiên reranker V12 khi phát hiện thiếu danh sách điểm 8B của các câu CIRR đã được Qwen 32B chấm. Phiên đó không có kết quả.

## V11-C

Sau khi bổ sung [nhãn 32B và điểm 8B](0031-one-train-set.md#nhãn-qwen-32b), [V11-C](../../configs/reranker_lora_v11c.yaml) ưu tiên 1.891 câu đã được 32B chấm trong 3.000 câu CIRR. Các nguồn còn lại gồm 3.405 MERIT, 1.637 LaSCo, 1.723 FashionIQ, 439 M-FashionIQ, 220 OACIRR và 69 CIRCO.

Nhãn âm 32B được ưu tiên như nhãn âm đã rà. Nếu người rà bác đích, cả hai nhóm âm phải qua bộ lọc 8B. Nếu chỉ 32B bác đích, bộ lọc áp dụng cho nhóm âm 32B. Đích phát hành vẫn là nhãn dương. Loại ảnh trùng tham chiếu hoặc đích val theo ID và SHA-256 khi có tệp, dùng ID COCO cho ảnh LaSCo thiếu tệp cục bộ.

Gói đã khóa có 331.328 cặp trước khi cân nhãn. Đối chiếu `outputs/reranker_lora_v11c/packs.json` với `train/v11_train.bin` có SHA-256 `36ae1c0f169dbe5f78b52c553011a6cf469128c82958ea08c3362bcb60365e6a`. Tập train hiện tại đã bỏ 1.139 nhãn âm OACIRR của lượt rà bổ sung mà gói này vẫn chứa.
