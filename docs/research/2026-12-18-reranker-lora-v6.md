# LoRA v6 trên Kaggle với một RTX PRO 6000

**Kế hoạch trước phiên GPU ngày 18/12/2026.** Lịch và thời gian dưới đây là dự kiến. Xem [nhật ký V6](../experiments/2026-12-18-reranker-lora-v6.md) để lấy bước checkpoint, cỡ mẫu và số đo thực tế.

Khởi tạo LoRA mới trên Qwen3-VL-Reranker-2B gốc. Dùng 52.201 lượt lấy mẫu và 259.200 cặp, tối ưu Weighted BCE + 0,3 MultiPosRank. Giữ nguyên retriever, top 50 và fusion để so với v5. Chọn checkpoint bằng CIRR val, báo riêng khả năng xử lý nhiều ảnh và nhiều đích trên MERIT.

**Giới hạn toàn phiên GPU là 6 giờ (21.600 giây)**, tính từ lúc khởi động notebook đến khi lưu xong kết quả. Mục tiêu hoàn tất trước phút 350, chừa 10 phút dự phòng. Đóng gói CPU trước khi cấp GPU. Các ước tính dựa trên [thiết kế ban đầu](2026-12-17-kaggle-reranker-lora.md) và [số đo v5](../experiments/2026-12-17-reranker-lora-7h.md).

## 1. V5 tốn thời gian ở đâu?

Kaggle v3 dừng sau bước 1.050. Phiên v5 tải lại bước 1.000, rồi chạy 953 bước còn lại. Để ước tính một lượt liên tục, chỉ tính v3 đến bước 1.000. Không cộng hai lần bước 1.001–1.050.

| Pha | Đến bước 1.000 ở v3 | Bước 1.001–1.953 ở v5 | Tổng |
|---|---:|---:|---:|
| Train và chi phí trong vòng lặp | ≈61,5 phút | 58,9 phút | ≈120,4 phút |
| Chấm nhanh 821 query mỗi mốc | 10,1 phút | 19,7 phút | 29,8 phút |
| CIRR val đầy đủ | — | 45,2 phút | 45,2 phút |
| Khởi động và phần còn lại | ≈2,5 phút | ≈2,2 phút | ≈4,7 phút |
| Tổng | 74,1 phút | 126,0 phút | ≈200,1 phút |

[Log v3](../../artifacts/kaggle/cir-reranker-lora/download-v3/output/cir_reranker/train.jsonl) ghi 4.444,3 giây tới bước 1.000, trong đó 604,8 giây chấm nhanh. Trừ khoảng 147 giây trước bước đầu cho ra ước lượng train v3, còn gồm chi phí lưu và ghi log. [Tổng kết v5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/summary.json) ghi 3.532,3 giây train, 1.183,9 giây chấm nhanh và 2.712,4 giây chấm cuối. Riêng phiên tiếp tục, validation chiếm 51,5%. Xét toàn bộ quá trình hữu ích, train chiếm khoảng 60%, validation 37,5%. Chưa tính thời gian chờ Kaggle, xử lý lỗi và tải lại.

- Phiên v5 xử lý thêm 154.746 − 79.167 = 75.579 cặp trong 3.532,3 giây train, đạt **21,4 cặp/s**. Tính trên cả lượt hữu ích cũng được khoảng 21,4 cặp/s. Cửa sổ cuối đạt 22,38 cặp/s. Lấy **18 cặp/s** để lập lịch v6 theo yêu cầu của nhóm, thấp hơn khoảng 16% so với mức đo v5. V6 tăng tỷ lệ lượt hai ảnh tham chiếu và phải giữ trọn nhóm khi tính ranking. Chưa đo được mức giảm tốc thực tế. Hai loss dùng chung một lần forward.
- GPU báo 94,97 GiB. Đỉnh bộ nhớ **reserved** khi train là 77,53 GiB ở v3 và 75,06 GiB ở v5, tương ứng khoảng 81,6% và 79,0%. Cả hai dưới 80 **GiB** nhưng tương đương 83,25 và 80,60 **GB** thập phân. Trường `vram` trong [trainer](../../kaggle/lora_train.py) lấy từ `max_memory_reserved()`. Số này không đo GPU utilization hay bộ nhớ tensor đang dùng. Không có OOM được ghi nhận, nguyên nhân v3 dừng vẫn chưa rõ.
- [Log v5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/train.jsonl) có trung vị tỷ lệ padding 12,8%, cache hit tích lũy 78,7% ở cuối train. Đỉnh allocated khi chấm cuối chỉ 8.695,25 MiB. Nên tối ưu batch đánh giá độc lập với train.

## 2. Tăng độ phủ với dữ liệu đã có

Đã đối chiếu ba tệp [lấy mẫu](../../artifacts/distill_merge_v1/sampling/) với [manifest train](../../data/cirr_distill/queries_train.json) có SHA-256 `da6c26333869b5f851e9ceb67a44a205eeb4aa7f685c168465605d14ba2a7730`. Đếm theo ID query và ID candidate. Số cặp phân biệt không đồng nghĩa số ảnh khác pixel.

| Lịch | Query riêng | Lượt query | Cặp đem chấm | Cặp phân biệt | Lượt nhiều positive | Lượt MERIT hai ảnh |
|---|---:|---:|---:|---:|---:|---:|
| V5 lấy lượt đầu mỗi ID | 31.245 | 31.245 | 154.746 | 154.746 | 3.254 | 1.847 |
| Giữ cả ba tệp gốc | 31.245 | 45.000 | 220.636 | 159.022 | 10.746 | 6.030 |
| Ba khối đã bổ sung dương | 31.245 | 45.000 | 223.454 | 161.840 | 10.746 | 6.030 |
| **V6 trong 6 giờ** | **31.245** | **52.201** | **259.200** | **161.840** | **12.286** | **6.905** |

V5 đã gặp đủ ID. Khôi phục lịch gốc thêm 65.890 lượt chấm, trong đó 4.276 cặp mới. V6 thêm tiếp 2.818 positive có sẵn trên 1.025 query, gồm 2.109 CIRR, 668 FashionIQ, 28 MERIT, 11 LaSCo và 2 M-FashionIQ. Khối 4 dùng thêm 35.746 lượt chấm từ các cặp đã có. So với v5, tổng lượt chấm tăng 67,5%, số cặp phân biệt tăng 4,6%. Trong 259.200 lượt có 97.360 lượt chấm lặp. Giữ checkpoint ngay trước khối 4 để kiểm tra nguy cơ quá khớp.

### Dựng lịch tái lập được

1. Giữ bất biến các file v5. Đọc lần lượt `epoch_1.jsonl`, `epoch_2.jsonl`, `epoch_3.jsonl`, giữ thứ tự dòng và gắn ID lượt riêng bằng số tệp và số dòng. Mỗi tệp là một khối 15.000 lượt, không phải một vòng qua đủ 31.245 ID.
2. Với mỗi query, lấy tập dương trong manifest trừ hợp dương đã có ở mọi lượt. Duyệt ID còn thiếu theo thứ tự từ điển. Mỗi lần thêm đúng một ID vào lượt hiện có ít candidate nhất của query đó, tính lại kích thước sau mỗi lần thêm. Khi bằng nhau chọn lượt đầu theo thứ tự gốc. Giữ các âm và dương cũ. Không tạo âm từ ảnh chưa có phán quyết.
3. Kiểm đếm trước khi xáo trộn. Các số dưới đây đã được tính lại trong bộ nhớ từ tệp cục bộ. Có thêm 240 ID ảnh ứng viên so với ba tệp gốc, đều có đường dẫn trên máy. [Packer](../../kaggle/pack_reranker_lora.py) lấy cả corpus. Kiểm checksum trong gói GPU, không giả định mọi ảnh đều đã đóng gói.
4. Trước khi xáo trộn từng khối, nối ba khối đã bổ sung dương theo thứ tự tệp và dòng. Tạo bản sao danh sách, dùng `random.Random(42).shuffle(pool)` của Python 3.13. Duyệt theo thứ tự mới với ngân sách 35.746 cặp. Bỏ qua lượt có query đã chọn trong khối 4 hoặc kích thước vượt phần còn lại. Sao chép trọn lượt được chọn, gắn ID lượt mới và trừ đúng số cặp. Dừng khi đủ. Kết quả kiểm đếm gồm 7.201 query riêng, trong đó có 5.609 CIRR, 875 MERIT, 363 M-FashionIQ, 241 FashionIQ, 62 LaSCo và 51 CIRCO.
5. Dùng RNG riêng seed 42 để xáo trộn lần lượt ba khối đầu, giữ thứ tự đã lấy cho khối 4. Lưu thứ tự và hash. Mỗi step có 16 lượt, nhóm cuối của mỗi khối đầu có 8 lượt. Khối 4 có 449 nhóm 16, chia 17 lượt cuối thành 8 và 9 để tránh cập nhật chỉ với một lượt. Nhóm loss theo ID lượt.

| Khối | Cặp gốc | Cặp v6 | So sánh dương–âm | Step kết thúc |
|---|---:|---:|---:|---:|
| 1 | 73.561 | 74.921 | 69.456 | 938 |
| 2 | 73.556 | 74.455 | 68.156 | 1.876 |
| 3 | 73.519 | 74.078 | 67.149 | 2.814 |
| 4, lấy mẫu lại | — | 35.746 | 32.174 | 3.265 |
| **Tổng** | **220.636** | **259.200** | **236.935** | **3.265** |

Tối đa 8 candidate/lượt. Có 50.053 lượt có âm và 2.148 lượt chỉ có dương. Không tự tăng thêm số vòng khi GPU chạy nhanh hơn dự kiến. Nếu cần dữ liệu thật sự mới ở phiên sau, ưu tiên tìm ứng viên từ retriever đang triển khai trên CIRR train, loại reference và dương đã biết, rà các ca khó rồi chỉ bổ sung nhãn đã xác nhận. Theo dõi riêng âm M-FashionIQ suy từ thứ hạng và độ tin cậy của nhãn bổ sung. Không dùng điểm 8B làm nhãn cứng.

## 3. Huấn luyện từ đầu

- Dùng đúng revision trong [kế hoạch gốc, mục 4](2026-12-17-kaggle-reranker-lora.md#4-mô-hình-và-cấu-hình-train). Nạp pretrained Qwen3-VL-Reranker-2B và khởi tạo adapter, optimizer, scheduler, RNG mới. Không nạp trọng số LoRA hay optimizer v5. Đóng băng retriever, vision, merger, embedding, LM head và toàn bộ trọng số nền.
- LoRA rank 16, alpha 32, dropout 0,05 trên 7 projection của mỗi lớp decoder. BF16 autocast, logit cuối, loss, LoRA và trạng thái AdamW ở FP32. LR đỉnh 5e-5, warmup 98 bước (3% lịch mới) rồi cosine về 0 tại bước 3.265, decay 0,01, clip 1,0. Giữ cùng instruction, processor, độ phân giải và fusion của [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml).
- Với lượt $q$ có $P_q$ dương, $N_q$ âm, dùng $s$ là logit yes trừ no trước sigmoid. Đặt $a=52201/50053$, $B$ là số lượt thực trong optimizer step. Ký hiệu $\bar b_q^+$ và $\bar b_q^-$ là trung bình BCEWithLogits trong từng lớp.

$$
L_{\rm BCE}=\frac{1}{2B}\sum_q \left(\bar b_q^+ + a\,\mathbf 1_{|N_q|>0}\bar b_q^-\right)
$$

$$
L_{\rm rank}=\frac{a}{B}\sum_{q:\,|N_q|>0}
\frac{\sum_{p\in P_q,n\in N_q}\operatorname{softplus}(s_n-s_p)}
{|P_q|\,|N_q|},\qquad
L=L_{\rm BCE}+0.3\,L_{\rm rank}.
$$

Bỏ hẳn vế âm và ranking khi thiếu âm, không chia cho tập rỗng. Hệ số $a$ chuẩn hóa theo tỷ lệ lượt có âm toàn lịch. Mỗi lượt có cùng trọng số trước khi lấy trung bình các so sánh. Hệ số 0,3 là giả thuyết ban đầu. Không đưa KL, prompt chọn vị trí hay thứ tự giữa các positive vào v6.

**Điểm cần sửa trước khi chạy.** [Mã v5](../../kaggle/lora_vision.py) chia microbatch theo từng cặp và [backward](../../kaggle/lora_train.py) ngay sau mỗi microbatch. V6 phải giữ trọn lượt trong cùng microbatch, gom logit bằng ID lượt rồi tính loss. Tính trọng số theo $B$ của cả step, cộng gradient đúng một lần, không chia lại theo số microbatch. Dùng lại cùng logit cho cả hai loss. Nếu một lượt không vừa, bật gradient checkpointing và thử lại nguyên lượt. Không tách làm mất so sánh chéo hoặc giữ graph của cả 16 lượt khi không cần.

## 4. Tối ưu thông lượng trên một GPU

### Train

V5 giữ 16.384 token và tối đa 32 cặp. Ở bước 50 v3 đã giữ 77,53 GiB, vượt điều kiện dưới 70% để thử mức 24.576 token. [Mã v5](../../kaggle/lora_train.py) cũng dùng đỉnh tích lũy. V6 đo từng cửa sổ riêng, thay đổi nhỏ và giữ cấu hình nhanh nhất đã đo an toàn.

1. **Giảm padding trước.** Trong 16 lượt đã chọn, tính độ dài token thật của từng cặp, sắp lượt theo độ dài lớn nhất. Xếp trọn lượt vào microbatch có ít padding tăng thêm nhất, kiểm cả số cặp và tích số cặp × độ dài lớn nhất làm tròn lên bội 8. Không đổi nội dung optimizer step. So với trung vị 12,8% của v5, ghi cả token hữu ích/s và cặp/s.
2. **Đo trên cùng dữ liệu.** Trước bước cập nhật đầu tiên, lưu trạng thái RNG và dùng cùng nhóm đại diện có lượt 1 ảnh, 2 ảnh, 7–8 candidate và chuỗi dài. Làm nóng cache, chạy forward và backward, không gọi optimizer hay scheduler. Xóa gradient, khôi phục RNG và mode, xác minh tham số chưa đổi. Dùng tối đa 5 phút cho phép thử. Kiểm lại sau khi AdamW đã cấp phát trạng thái ở 50 bước thật đầu tiên.
3. **Dò giới hạn train.** Bắt đầu 16.384 token / 32 cặp, thử 17.408 / 36 rồi 18.432 / 40 nếu còn dư. Thử 20.480 / 40 chỉ khi các mức trước có lợi và đủ bộ nhớ. Nếu nhóm nguyên làm mức gốc quá nặng, thử 14.336 / 28. Trước mỗi cửa sổ đồng bộ CUDA, reset peak stats và ghi allocated, reserved, bộ nhớ trống toàn GPU, thời gian, số microbatch và số token. Giữ mức nhanh nhất không OOM, reserved tối đa 90% VRAM (≈85,5 GiB), còn ít nhất 8 GiB trống tại các mốc đo. Khi chênh dưới 3% ưu tiên mức nhẹ hơn. Đây là ngưỡng thử, chưa có số đo v6.
4. **Giảm chờ dữ liệu.** Dùng lại cache đặc trưng vision đóng băng theo hash ảnh và cấu hình, RAM 8 GiB/cache như v5, tách train và val. Khử trùng ảnh trong step, chuẩn bị trước một nhóm CPU với giới hạn bộ nhớ, pin và copy bất đồng bộ. Chỉ cache feature đã tách gradient. Đối chiếu input, grid và logit với đường chuẩn, bắt đầu với atol 0,03 và rtol 0,01 khi dropout tắt. Đo thời gian chờ CPU, đọc shard và encode ảnh trước khi tăng worker. Theo dõi cả RSS, cgroup và dung lượng scratch.
5. **Phục hồi.** Khi OOM trước optimizer, hủy gradient dở, khôi phục RNG đầu step, giảm một mức và phát lại đúng nhóm. Nếu lỗi trong optimizer, nạp bản resume nguyên vẹn và phát lại từ bước đã lưu. Ghi số lần lùi. Không sửa batch hiệu dụng, bỏ ảnh, tăng scheduler hoặc bật fallback để vượt lỗi.

### Validation

- Tách hẳn giới hạn eval khỏi train. Dùng inference mode, tắt dropout, thử 32, 50, 64, 100, 128 cặp với giới hạn token tương ứng 16.384, 32.768, 40.960, 65.536, 81.920 trên cùng hỗn hợp query. Gom 4–8 query/lần. Giữ mức nhanh nhất có đủ bộ nhớ và tái tạo thứ hạng kiểm tra. Chốt cách chia batch cho mỗi tập ID trước khi so các checkpoint. Không ngoại suy tuyến tính từ 8,49 GiB. Nếu khác thứ hạng, kiểm logit và quay về batch chuẩn cho toàn phép so sánh.
- Chỉ tính Stage 1 một lần cho mỗi gallery. Giữ cố định 50 ID và các trường fusion. Hoãn chuyển điểm về CPU đến hết nhóm, tra theo ID query và ảnh. Không lấy điểm rerank từ adapter khác. Ghi thời gian indexing offline riêng với thời gian rerank và fusion, P95 và bộ nhớ theo [SystemProfiler](../../src/evaluation/profiler.py).
- Để tránh gián đoạn train và xung đột mode, lưu các adapter nhẹ trong lúc train, chấm tập trung sau bước 3.265 hoặc khi hết thời gian train. Giải phóng gradient và trạng thái optimizer sau khi xác minh checkpoint resume. Tạo lại model đánh giá nếu cần. Chỉ đánh giá checkpoint hoàn chỉnh.

## 5. Chọn checkpoint nhanh và kiểm tra khả năng tổng quát hóa

[Ba báo cáo v5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/) cho thấy thứ tự checkpoint phụ thuộc tập dữ liệu. Các số dưới đây là Overall sau fusion, tính riêng trên từng gallery.

| Bước v5 | CIRR tune, 561 | MERIT, 110 | MERIT nhiều đích, 46 | MERIT nhiều đích có âm, 31 |
|---|---:|---:|---:|---:|
| 651 | 74,34% | 68,51% | 58,08% | 58,25% |
| 1.302 | 74,34% | **71,77%** | **59,94%** | **60,58%** |
| 1.953 | **74,89%** | 70,66% | 58,35% | 58,30% |

CIRR chủ yếu đo một đích. MERIT có nhiều ảnh tham chiếu và nhiều đích nhưng nhóm nhỏ, thiên về sản phẩm. Chênh 0,55 điểm phần trăm trên 561 câu chưa đủ để khẳng định mô hình nào tổng quát hóa tốt hơn. Theo [quy tắc dữ liệu](../../.agents/rules/training-data.md), chọn checkpoint và tham số bằng CIRR val. Không dùng dữ liệu, nhãn hay điểm PinPoint cho bất kỳ bước chọn nào.

### Quy trình cố định trước khi train

1. **Lưu 5 adapter** tại bước 938, 1.876, 2.345, 2.814 và 3.265. Lưu bản resume riêng mỗi 200 bước và cuối từng khối.
2. **Sàng lọc trên 128/561 CIRR tune.** Chốt ID bằng seed 42 trước khi chấm model. Phân tầng theo hạng target ở Stage 1 (1, 2–5, 6–10, 11–25, 26–50, ngoài top 50), phân bổ theo tỷ lệ bằng phương pháp phần dư lớn nhất. Trộn trong từng tầng, ưu tiên đa dạng nhóm ảnh. Dùng đúng top 50, không ép đích vào. Tính Overall sau fusion theo [EV-04/05](../requirements.md#5-đánh-giá-evaluation). Luôn giữ bước cuối làm đối chứng và ứng viên có Overall cao nhất trong bốn bước trước. Nếu đồng điểm lấy mAP@10 rồi bước sớm hơn.
3. **Xác nhận trên đủ 561 câu.** Mỗi ứng viên chấm thêm 433 câu. Nếu thời gian còn đủ cho 433 câu nữa và hai ứng viên trước bước cuối xấp xỉ nhau trong một sai số chuẩn trên 128 câu, đưa cả hai vào vòng này. Không chọn bằng điểm trên 128 câu khi còn thiếu phần xác nhận.
4. **Xử lý chênh lệch nhỏ.** Tính bootstrap ghép cặp 2.000 lần trên 561 câu, lấy lại mẫu theo nhóm ảnh CIRR với seed 42. Dùng cùng mẫu cho mọi checkpoint, tính lại Overall từ mAP và Recall từng K trong mỗi lần. Lấy độ lệch chuẩn chênh lệch với ứng viên đứng đầu làm sai số chuẩn. Chọn bước sớm nhất trong số các ứng viên cách điểm cao nhất không quá một sai số chuẩn tương ứng. Công bố cả người dẫn đầu thô, khoảng 95% của chênh lệch và lựa chọn cuối. Đây là quy tắc ưu tiên ít cập nhật khi gần hòa, không bảo đảm điểm private tốt hơn.
5. **Khóa lựa chọn** trước khi xem các chẩn đoán dưới đây. Lưu hash adapter, processor, config, gallery, top 50, điểm Stage 1 và cách chia batch. Replay một batch sau khi nạp lại adapter. Nếu không khớp, tái chấm đồng nhất toàn bộ phần bị ảnh hưởng. Không dùng calibration, các tập ngoài 561 câu hay kết quả đối chứng bổ sung để chọn lại checkpoint hoặc chỉnh fusion.
6. **Chấm cuối một lần.** Dùng lại 561 ranking và điểm đã xác minh của adapter đã chọn, chấm thêm 3.620 câu CIRR val. Tách kết quả theo nhóm ảnh trên CPU. Hoàn tất đối chứng khối 4 nếu còn thiếu theo ngân sách mục 6.
7. **Chẩn đoán ngoài CIRR.** Chấm MERIT 110 câu cho adapter đã chọn và một ứng viên chính còn lại, báo riêng 46 câu nhiều đích, 67 câu có âm và 31 câu giao nhau. Ghi Overall, mAP@10, Recall@10 và NegRecall@10. Riêng NegRecall@10 càng thấp càng tốt. Chỉ chấm FashionIQ 120 và M-FashionIQ 30 một lần cho adapter đã chọn, ghi rõ các cặp ảnh trùng. Không cộng các gallery thành một chỉ số.

### Đối chứng khối 4 trên cùng 561 câu

So sánh trực tiếp bước **2.814** (223.454 lượt, đã gặp đủ 161.840 cặp phân biệt) với **3.265** (thêm 35.746 lượt lấy mẫu lại, không thêm cặp mới). Ba khối đầu đã có lặp. Phép so này đo thay đổi sau 451 bước cập nhật cuối trong cùng lịch LR.

- Tận dụng điểm của vòng sàng lọc và xác nhận. Nếu bước 2.814 bị loại sau 128 câu, chấm bù đúng 433 câu còn lại sau khi khóa lựa chọn. Giữ nguyên danh sách ứng viên đã dùng ở bước 4.
- Báo chênh lệch **3.265 trừ 2.814** về Overall sau fusion, mAP@10, Recall@10, Brier, ECE và tỷ lệ điểm sát hai đầu. Dùng bootstrap ghép cặp theo nhóm như bước 4 cho khoảng 95% của chênh lệch Overall. Nếu ranking tăng nhưng Brier hoặc ECE xấu đi, ghi riêng hai xu hướng. Suy giảm trên tập chọn chỉ là dấu hiệu cần kiểm tra thêm về quá khớp.
- Nếu train dừng sớm hoặc thiếu điểm của một trong hai mốc, ghi rõ mốc và số câu còn thiếu. Không thay bước 3.265 bằng checkpoint dừng sớm trong đối chứng này.

### CIRR val theo mức độ trùng nhóm ảnh

Trước khi train, nối `query_id` với `pairid` trong [CIRR val](../../data/CIRR/captions/cap.rc2.val.json). Lấy tập `img_set.id` và hợp các ID trong `img_set.members` của **toàn bộ 561 câu** chọn checkpoint. Lưu danh sách query, nhóm và hash từng tập. Đã đối chiếu với [tập chọn v5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/galleries.json).

| Tập báo cáo | Số câu | Cách xác định |
|---|---:|---|
| Chọn checkpoint | 561 | 302 nhóm đã dùng để chọn |
| Ngoài tập chọn, cùng nhóm | 1.983 | ID nhóm thuộc 302 nhóm trên |
| **Ngoài tập chọn, khác nhóm** | **1.637** | ID nhóm thuộc 201 nhóm còn lại |
| Trong 1.637 câu, không trùng ảnh thành viên | 1.007 | 120 nhóm có tập thành viên rời hoàn toàn với hợp ảnh của 302 nhóm |

Ba dòng đầu chia đúng 4.181 câu. Dòng cuối là tập con vì 630 câu khác nhóm vẫn có ít nhất một ảnh thành viên trùng. Điều kiện này chỉ xét nhóm ảnh gốc, không loại ảnh có thể xuất hiện trong top 50 của truy vấn khác.

Báo riêng từng dòng, tổng 3.620 câu ngoài tập chọn và toàn bộ 4.181 câu. So v6 đã chọn với v5 trên cùng query và shortlist, ghi Overall, mAP@K, Recall@K tại K = 1, 5, 10, 25, 50 và chênh lệch Overall kèm khoảng 95% theo nhóm. Recall@50 phải giữ nguyên khi chỉ sắp lại 50 ID. Nếu mức tăng tập trung ở 1.983 câu cùng nhóm, nêu rõ giới hạn khi suy rộng sang nhóm mới.

### Độ tin cậy của điểm reranker

[Fusion](../../configs/shared_qwen_huy_phuc.yaml) đặt trọng số 0,8 cho `p_yes`. Lưu xác suất sau sigmoid **trước fusion và phạt clone** cho đủ 50 ảnh mỗi query, kèm ID checkpoint, query, ảnh và thứ hạng Stage 1. Tính trên CPU cho từng tập CIRR ở trên, hai mốc đối chứng và các nhóm MERIT. Đối chiếu với [v5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/) bằng `candidates[].rerank_score` trong `final.jsonl` (CIRR) và `block_1953.jsonl` (MERIT). Dùng cùng độ chính xác 6 chữ số thập phân khi so với v5. Chỉ thêm Qwen gốc khi có điểm tương ứng trên cùng các cặp.

Với Brier và ECE, chỉ lấy cặp trong top 50 có nhãn xác định theo qrels, $y=1$ cho `positive_ids`, $y=0$ cho `hard_negative_ids`. Bỏ qua ảnh chưa được phán xét và đích mềm mơ hồ của CIRR. Báo số cặp từng lớp, số query có nhãn và tỷ lệ phủ trên top 50. Mỗi cặp có trọng số bằng nhau. Nếu không có cặp hợp lệ, ghi N/A. Các chỉ số này phản ánh tập có nhãn trong shortlist, không đại diện cho toàn gallery.

| Chỉ số | Cách tính và cách đọc |
|---|---|
| Brier Score | Trung bình $(p_{yes}-y)^2$ trên các cặp có nhãn. Càng thấp càng tốt. Báo thêm theo lớp để thấy lỗi trên ảnh đúng. |
| ECE | Chia 10 khoảng đều rộng 0,1, đóng trái mở phải, khoảng cuối chứa 1. Với mỗi khoảng có dữ liệu, lấy độ lệch tuyệt đối giữa trung bình `p_yes` và tỷ lệ dương thực tế. Lấy trung bình các độ lệch theo số cặp mỗi khoảng. Càng thấp càng tốt. Lưu cả số cặp và hai giá trị trung bình từng khoảng. |
| Phân bố điểm | Lưu histogram cùng 10 khoảng và tỷ lệ `p_yes ≤ 0,05`, `p_yes ≥ 0,95` trên toàn top 50, riêng dương và riêng âm có nhãn. |

Trên 46 câu MERIT nhiều đích, báo số câu còn ít nhất hai dương trong top 50. Với các câu đó, tách ảnh đúng điểm cao nhất (hòa thì lấy ảnh đứng trước ở Stage 1), báo điểm trung bình và tỷ lệ ≤ 0,05 của các ảnh đúng còn lại. Đọc cùng Recall@10 để phát hiện trường hợp LoRA xếp một đích lên đầu nhưng ép điểm các đích khác xuống thấp. Tách riêng số đích đã thiếu từ Stage 1.

### Chi phí validation

Với hai ứng viên xác nhận, có $5\times128 + 2\times433 + 2\times110 + 150 + 3620 = 5496$ lượt query, khoảng 59–68 phút ở 0,65–0,74 giây/query. Phần chọn checkpoint cần 1.506 lượt, khoảng 16–19 phút. Calibration và chia nhóm dùng lại điểm đã lưu, không cần thêm forward.

Mỗi checkpoint cần chấm bù 433 câu tốn khoảng 5–6 phút GPU. Nếu chỉ bổ sung bước 2.814 thì tổng là 5.929 lượt (64–73 phút). Nếu có cả ứng viên thứ ba và bước 2.814 chưa được xác nhận thì tối đa 6.362 lượt (69–79 phút). Không tính hai lần nếu bước 2.814 đã được xác nhận. Các ước lượng chưa gồm khởi tạo và replay. Chỉ nhận thêm lượt khi dự báo vẫn kịp hạn mục 6.

## 6. Ngân sách và điều kiện nghiệm thu

**Mức lập lịch là 18 cặp/s.** Trong 360 phút, dành 15 phút khởi động, 80 phút đánh giá, 15 phút lưu và 10 phút dự phòng. Còn 240 phút train, tương ứng $240 \times 60 \times 18 = 259.200$ lượt chấm. Khối 4 dùng khoảng 33 phút trước đây còn dư. Ưu tiên ba khối đầu và chọn checkpoint trên CIRR tune. Không tự mở thêm phiên GPU.

| Tốc độ trung bình | Train | Đánh giá dự trù | Tổng dự kiến, gồm 15 phút khởi động và 15 phút lưu |
|---|---:|---:|---:|
| 14 cặp/s | 295 phút, khoảng 247.800 cặp | 25 phút, chỉ chọn checkpoint | 5 giờ 50 phút |
| 16 cặp/s | 270 phút | Tối đa 50 phút, chọn checkpoint trước | 5 giờ 50 phút |
| **18 cặp/s** | **240 phút** | **80 phút, đầy đủ** | **5 giờ 50 phút + 10 phút dự phòng** |
| 21,4 cặp/s (v5) | 202 phút | 80 phút, đầy đủ | 5 giờ 12 phút |

### Mốc dừng tính từ khi notebook bắt đầu

- **Phút 0–15** dành cho khởi động, kiểm tra và dò batch. Dùng một đồng hồ xuyên suốt. Thời gian khởi động vượt dự trù sẽ trừ vào thời gian train.
- **Phút 255 (4 giờ 15)** là mốc kết thúc train để còn đủ 80 phút đánh giá. Nếu train xong sớm hơn thì chuyển ngay sang đánh giá. Nếu chưa xong thì tiếp tục đến khi đủ lịch hoặc đến hạn dừng train, giảm ngân sách đánh giá theo số phút đã dùng thêm. Luôn dành ít nhất 25 phút cho phần chọn checkpoint.
- **Phút 310 (5 giờ 10)** là hạn dừng train. Với 295 phút train, cần ít nhất 14,65 cặp/s để hoàn tất lịch. Sau 100 bước và mỗi 25 bước tiếp theo, cập nhật ETA bằng tốc độ trượt 100 bước. Trước mỗi step, kiểm tra còn đủ thời gian hoàn tất step và lưu trạng thái. Nếu thiếu, dừng ở bước hoàn chỉnh gần nhất, giữ adapter và resume, ghi rõ số cặp đã học. Khi đó dùng mốc hoàn chỉnh cuối thay cho bước 3.265 trong vòng chọn, bỏ mốc trùng hoặc chưa đạt. Ghi rõ số lượt khối 4 đã chạy.
- **Phút 335 (5 giờ 35)** là hạn dừng đánh giá. Ưu tiên chọn checkpoint, chấm đủ CIRR val, hoàn tất đối chứng 2.814 với 3.265, rồi chấm MERIT và hai tập thời trang. Khi cân nhắc ứng viên thứ ba, dự trù cả lượt chấm bù 2.814 nếu cần, khởi tạo và replay. Kiểm tra hạn trước mỗi batch. Chỉ so checkpoint trên tập ID hoàn chỉnh giống nhau. Nếu chưa xác nhận đủ 561 câu, lưu các ứng viên và đánh dấu chưa chọn xong. Không báo điểm toàn tập từ kết quả dở dang. Có thể tính các bảng chẩn đoán trên CPU sau khi tải kết quả về.
- **Phút 335–350** dành cho lưu, nạp lại và kiểm tra checksum. Đóng phiên ngay khi hoàn tất. **Phút 360** là giới hạn tuyệt đối. Khi triển khai, đặt timeout ngoài 21.600 giây và giữ nguyên 10 phút dự phòng cho việc kết thúc phiên.

### Việc cần triển khai trước khi mở phiên

| Thành phần | Thay đổi và kiểm chứng |
|---|---|
| [Cấu hình](../../configs/reranker_lora.yaml) và [builder](../../kaggle/build_reranker_lora.py) | Tách cấu hình v6, giữ khả năng tái lập v5. Khóa hash source, dữ liệu, lịch, tập tune, revisions và wheel. Chặn resume v5 vào v6. |
| [Dữ liệu](../../kaggle/lora_data.py) và [đóng gói](../../kaggle/pack_reranker_lora.py) | Thay đường lấy lượt đầu bằng lịch mục 2. Gọi `DatasetSplitGuard.assert_trainable` trước khi đọc và `assert_no_eval_overlap` sau khi nạp. Kiểm tra thứ tự reference, ảnh lỗi, nhãn giao nhau, số liệu từng khối và cặp phân biệt. Lưu riêng hash lịch gốc và lịch mở rộng. |
| [Trainer](../../kaggle/lora_train.py) và [vision](../../kaggle/lora_vision.py) | Thay kiểm tra cố định 1.953 bước, nhóm microbatch theo lượt, ghi từng loss và tỷ lệ đảo thứ tự dương–âm. Lưu RNG, optimizer, scheduler, vị trí lượt, ngưỡng batch, checksum, hai bản resume và các adapter. |
| [Validation](../../kaggle/lora_eval.py) | Hợp nhất ranking và điểm theo checkpoint, query và ảnh. Chặn thiếu/trùng ID, sai shortlist hoặc xác suất ngoài [0, 1]. Tách batch eval, lưu quyết định chọn trước khi chấm bù. Tính bootstrap, bảng theo nhóm, đối chứng khối 4 và calibration trên CPU từ kết quả lưu. |
| [Kiểm thử train](../../tests/test_reranker_lora.py) | Dùng unittest với ví dụ tính tay cho 1 dương, nhiều dương, không âm, trùng ID khác lượt, nhóm cuối 8 và 9, đảo thứ tự candidate. Đối chiếu loss và gradient giữa bản không chia và bản chia microbatch khi dropout tắt. Kiểm tra resume, OOM và cache. |
| Kiểm thử validation | Kiểm tra replay, bootstrap, khóa lựa chọn và tái sử dụng 128 + 433 câu. Kiểm tra nhóm khác ID nhưng trùng ảnh, các tổng 561 + 1.983 + 1.637 và 1.007 + 630. Dùng unittest tính tay Brier, ECE, histogram, kể cả điểm 0 và 1, biên khoảng, khoảng rỗng, nhãn thiếu và nhiều dương đồng điểm. |

Trước khi bàn giao code, chạy unit test, smoke test CPU và kiểm tra tuân thủ theo AGENTS.md. Bật strict mode, kiểm kê lại bằng PipelineComplianceAuditor, dự kiến 17.432.576 tham số LoRA và 3.554.374.656 tham số toàn pipeline. Theo [ADR 0015](../decisions/0015-offline-labeling-approval.md), được dùng mô hình lớn để gán nhãn train ngoại tuyến. Giữ tách biệt artifact nghiên cứu, khóa đánh giá và bài nộp. Không nộp output có cờ `valid_for_submission: false`.

**Giới hạn khi so sánh.** V6 đổi cả lịch lấy mẫu và loss. Nếu điểm tăng so với v5, chỉ kết luận cho cả cấu hình. Muốn tách tác dụng của ranking, chạy đối chứng cùng 259.200 cặp, cùng seed và quy tắc chọn, đặt hệ số ranking bằng 0. Chưa có số đo v6 hoặc bằng chứng về mức cải thiện trên PinPoint.
