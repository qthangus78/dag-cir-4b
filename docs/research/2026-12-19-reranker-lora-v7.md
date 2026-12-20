# Kế hoạch LoRA V7 cho reranker Shared Qwen

**Kế hoạch trước phiên GPU ngày 19/12/2026.** Lượt thực tế tiếp tục từ checkpoint bước 400, hoàn tất ở bước 936. Xem [nhật ký V7](../experiments/2026-12-19-reranker-lora-v7.md) để lấy kết quả và cấu hình của phiên khôi phục.

**Train một lần từ Qwen gốc trong một phiên RTX PRO 6000 tối đa 6 giờ.** Giữ một adapter và một lịch học xuyên suốt hai vòng dữ liệu, kết thúc tại bước 936. Chỉ dùng adapter cuối để đánh giá. Không chạy pilot, không train đối chứng, không dò batch hay so checkpoint. Tệp lưu giữa chừng chỉ phục vụ khôi phục khi bị ngắt.

Mỗi vòng dùng 1.455 câu CIRR nhiều đích, toàn bộ 3.020 câu ngoài CIRR và 3.000 câu CIRR một đích khác nhau giữa hai vòng. Dùng trọng số theo độ tin cậy nhãn. Sau khi khóa adapter cuối, chấm một lần trên toàn bộ CIRR val và các tập chẩn đoán.

**Câu hỏi chính** là liệu tăng tỷ lệ truy vấn nhiều đích và giảm ảnh hưởng của nhãn chưa xác minh có giúp reranker xếp nhiều ảnh phù hợp lên đầu mà vẫn phân biệt được các ảnh gần giống nhau. Các tỷ lệ và trọng số dưới đây là giả thuyết để kiểm chứng. Số lượng mẫu đã được tính trên tệp train hiện có. Thời gian GPU là dự toán.

## 1. Cơ sở chọn V7

[Đối chiếu V5 và V6](../experiments/2026-12-18-reranker-lora-v6.md) cho thấy V6 ở bước 2.814 đã xử lý 223.454 lượt cặp, trong đó 161.840 cặp phân biệt. So với V5 chỉ có thêm 6.557 cặp dương và 537 cặp âm khó, không có âm CIRR mới. Khối thứ tư diễn ra sau checkpoint đã chọn. Trên 508 câu đầu ngoài tập chọn, V6 hơn V5 0,46 điểm phần trăm Overall, khoảng bootstrap 95% từ −0,44 đến +1,39. Chưa thể quy thay đổi cho sampling hay loss riêng lẻ.

- Nếu đọc mỗi query một lần với trọng số bằng nhau, CIRR chiếm 90,33% và chỉ 10,41% query có nhiều đích. Trong 26.770 câu CIRR một đích, phần lớn chưa được teacher chấm. [Teacher chỉ chấm 2.280 câu CIRR train](external-cir-import.md). Số dương trong manifest phản ánh cả độ phủ gán nhãn.
- Nếu bỏ toàn bộ CIRR một đích, còn 4.475 query, tỷ lệ nhiều đích lên 72,72%. Đổi lại, mất 106.212 so sánh dương–âm sau lọc. Trong 14.286 cặp dương còn lại có 7.891 cặp bổ sung ngoài nhãn gốc. Giữ một phần CIRR một đích để bảo toàn tín hiệu phân biệt ảnh gần giống nhau.
- MERIT cung cấp 1.847 câu hai ảnh tham chiếu. Trong 1.182 query có nhiều đích **theo nhãn gốc** của cả bộ, 1.123 đến từ MERIT và 59 từ CIRCO. Cả 1.455 câu CIRR nhiều đích đều dựa vào nhãn bổ sung. Vì vậy cần đo riêng khả năng xếp nhiều đích trên MERIT.

V7 thay đổi hỗn hợp dữ liệu và độ tin cậy nhãn. Chưa khai thác thêm ứng viên top 50 ở lượt này. Nếu triển khai khai thác âm khó về sau, chỉ dùng CIRR train, loại tham chiếu và mọi dương đã biết, xác minh trước khi gán âm và giữ các ảnh chưa có phán quyết ở trạng thái chưa gán nhãn.

## 2. Khóa dữ liệu và kiểm tra nguồn nhãn

Dùng [manifest train](../../data/cirr_distill/queries_train.json) cùng [corpus](../../data/cirr_distill/corpus_train.json) và [caption CIRR train](../../data/CIRR/captions/cap.rc2.train.json). Không ghi đè manifest, lịch ba tệp hay gói Kaggle của V5/V6.

| Đầu vào | SHA-256 |
| --- | --- |
| `queries_train.json` | `da6c26333869b5f851e9ceb67a44a205eeb4aa7f685c168465605d14ba2a7730` |
| `cap.rc2.train.json` | `ca21ead38fb9487e432cb01339e5bc1a0693a982daff52197eab8e517e8c8a36` |

1. Gọi `DatasetSplitGuard.assert_trainable` trước khi đọc từng nguồn train và `assert_no_eval_overlap` sau khi nạp corpus, ID và đường dẫn tham chiếu như [loader hiện có](../../kaggle/lora_data.py). Chỉ nhận `train_eligible=true`. Kiểm tra thứ tự hai ảnh MERIT, ID trùng, xung đột dương–âm, ảnh tham chiếu lọt vào ứng viên và đường dẫn thiếu.
2. Nối CIRR theo `str(pairid) == query_id`. Kiểm tra khớp ảnh tham chiếu và `target_hard`. Từ 112.524 âm trong nhóm, bỏ khỏi cả BCE và ranking **1.004 cặp** có `target_soft >= 0.5` gồm 412 cặp mức 1,0 và 592 cặp mức 0,5, theo [loader CIRR gốc](../../src/data/cirr_dataset.py#L119). Không chuyển các ảnh này thành dương. Giữ 32 cặp mức 0,2 theo quy tắc hiện hành, ghi riêng để rà. Lọc trong bản dùng train V7.
3. [Packer cũ](../../kaggle/pack_reranker_lora.py) chỉ đóng gói caption CIRR val. Tạo trên CPU tệp phụ gồm ID query, ID ảnh và mức soft của các cặp bị loại, kèm hash hai đầu vào, hash tệp phụ và phiên bản quy tắc. Đưa vào gói V7 và kiểm lại hash, số cặp cùng các phép giao trên Kaggle. Dừng nếu thiếu tệp hoặc lệch số liệu.
4. MERIT dùng `gallery_positive_ids` và `gallery_hard_negative_ids` từ ba nguồn `merit`, `merit_shoes`, `merit_multi` sau khi chuẩn hóa ID. Khi đối chiếu 1.847 câu, 19 đích gốc và 22 âm khác ID sau gộp giữa các nguồn. Đã xác nhận tất cả khớp theo kích thước và SHA-256 pixel RGB sau chỉnh hướng EXIF. Bảo toàn bảng ánh xạ này khi đóng gói.
5. Đếm theo cặp `(query_id, image_id)`. Đích trong `target_hard` luôn được ưu tiên khi trùng nhãn teacher. Trên toàn bộ train có 33.165 dương gốc, 7.667 dương thêm từ Qwen 32B, 224 dương tạm thời của LaSCo và 119.780 âm sau lọc. Không coi ảnh chưa chấm là âm.

## 3. Lịch lấy mẫu V7

| Nguồn | Query mỗi vòng | Tỷ trọng | Query nhiều đích | Cặp dương | Cặp âm sau lọc |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIRR một đích luân phiên | 3.000 | 40,13% | 0 | 3.000 | 11.904 / 11.901 |
| CIRR nhiều đích | 1.455 | 19,46% | 1.455 | 7.144 | 5.308 |
| MERIT | 1.847 | 24,71% | 1.184 | 3.672 | 5.730 |
| FashionIQ | 500 | 6,69% | 388 | 2.172 | 0 |
| M-FashionIQ | 500 | 6,69% | 92 | 681 | 2.000 |
| LaSCo | 104 | 1,39% | 76 | 328 | 314 |
| CIRCO | 69 | 0,92% | 59 | 289 | 216 |
| **Tổng** | **7.475** | **100%** | **3.254** | **17.286** | **25.472 / 25.469** |

Dấu gạch chéo phân cách vòng 1 và vòng 2. Mỗi vòng có **43,53% query nhiều đích**, **40,40% ngoài CIRR** và **24,71% hai ảnh tham chiếu**. Có 6.853 query có âm, 622 query chỉ tính BCE dương, trong đó có toàn bộ 500 query FashionIQ. Có 2.845 query vừa nhiều đích vừa có âm.

### Tái lập thứ tự

Dùng Python 3.13, `rows` là các bản ghi sau lọc. Chia theo số `positive_ids` phân biệt. Sắp ID dạng chuỗi theo thứ tự từ điển trước khi xáo trộn. Không lấy lượt từ `epoch_*.jsonl` của V6.

```python
import hashlib
import random

single = sorted(r["query_id"] for r in rows
                if r["source"] == "CIRR" and len(r["positive_ids"]) == 1)
core = sorted(r["query_id"] for r in rows
              if r["source"] != "CIRR" or len(r["positive_ids"]) > 1)
random.Random(42).shuffle(single)
for i in range(2):
    ids = core + single[3000*i:3000*(i+1)]
    random.Random(43+i).shuffle(ids)
    digest = hashlib.sha256(("\n".join(ids) + "\n").encode("utf-8")).hexdigest()
    print(i + 1, len(ids), digest)
```

| Vòng | Lượt cặp | So sánh dương–âm | Bước cuối | SHA-256 thứ tự query |
| --- | ---: | ---: | ---: | --- |
| 1 | 42.758 | 53.402 | 468 | `4330d93440763806811ebc515af3d1c6b5553a8adab099b737398bc3f9c4122f` |
| 2 | 42.755 | 53.399 | 936 | `e04f45b2d08e56b312206daf051287afa5bcf0edb187a87f0d27182de50f2e3d` |

Hai vòng có 14.950 lượt, 10.475 query phân biệt, 85.513 lượt cặp và **57.659 cặp phân biệt**. Có 27.854 lượt cặp lặp do giữ nguyên 4.475 query ở cả hai vòng. V7 hy sinh độ phủ CIRR để giảm chi phí và tăng tỷ lệ nhiều đích. Tỷ lệ lặp vẫn là 32,6%, nên giới hạn ở hai vòng và không nhân thêm trọng số dataset. Không tự thêm vòng nếu còn GPU.

## 4. Loss và trọng số nhãn

**Mỗi query V7 có trọng số nguồn bằng 1.** Sampling đã tăng tỷ trọng MERIT. Trọng số bên dưới quyết định ảnh nào trong một query đóng góp nhiều vào gradient. Không yêu cầu mô hình xếp các ảnh dương theo độ tin cậy của nhãn.

### Dương

Với một query, chia tập dương thành $G$ là đích gốc và $T$ là các đích bổ sung sau khi trừ $G$. Mọi query hiện có ít nhất một đích gốc. Chia đều trọng số trong mỗi nhóm. Nếu $T$ rỗng thì $G$ nhận 100%. Nếu có nhãn bổ sung, dùng tỷ lệ sau.

| Nguồn của $T$ | Tổng trọng số $G$ | Tổng trọng số $T$ |
| --- | ---: | ---: |
| Qwen 32B bổ sung | 0,60 | 0,40 |
| LaSCo tạm thời | 0,70 | 0,30 |

Gọi trọng số từng ảnh là $u_p$, tổng bằng 1. Ví dụ một GT và tám dương Qwen nhận lần lượt 0,60 và 0,05 mỗi ảnh. Không chia đều cả chín ảnh vì khi đó nhãn bổ sung chiếm 8/9 phần loss dương. Một query MERIT có ba GT và không có teacher nhận 1/3 mỗi GT. Dừng kiểm tra dữ liệu nếu một nhãn bổ sung không xác định được nguồn hoặc cả hai loại bổ sung cùng xuất hiện trong một query, vì lịch hiện tại không có trường hợp đó.

### Âm

| Nguồn | Hệ số $v_n$ | Lý do |
| --- | ---: | --- |
| CIRR sau lọc, MERIT đã đối chiếu | 1,0 | Mức tham chiếu cho âm trong nhóm hoặc nhãn phát hành |
| M-FashionIQ | 0,2 | Top 4 của retriever, chưa xác minh từng cặp |
| CIRCO, LaSCo | 0,3 | Phán quyết tạm thời theo manifest |
| Ảnh mơ hồ bị loại, ảnh chưa gán nhãn | Bỏ khỏi tập $N$ | Không cho vào tử số hoặc mẫu số |

Các hệ số này là giả thuyết về mức tin cậy. Ví dụ, một query M-FashionIQ gồm bốn âm cùng hệ số 0,2 phải đóng góp 20% loss âm và ranking so với cùng bốn âm hệ số 1. Chia cho tổng hệ số sẽ làm mất tác dụng này.

### Công thức cho một bước optimizer

Đặt $s$ là logit yes trừ no trước sigmoid, $b$ là số query thực trong **cả bước**, $a=7475/6853$ bù tỷ lệ query có âm. Dùng BCEWithLogits và softplus ở FP32.

$$
P_q=\sum_{p\in G\cup T}u_p\,\mathrm{BCE}(s_p,1),\qquad
N_q=\frac{1}{|N|}\sum_{n\in N}v_n\,\mathrm{BCE}(s_n,0)
$$

$$
R_q=\frac{1}{|N|}\sum_{p\in G\cup T}\sum_{n\in N}
u_p v_n\,\mathrm{softplus}(s_n-s_p)
$$

$$
L=\frac{1}{b}\sum_q\left[\tfrac12(P_q+aN_q)+0.3\,aR_q\right].
$$

Khi không có âm, đặt $N_q=R_q=0$ trước khi chia. Giữ hệ số ranking 0,3 của V6 để hạn chế số thay đổi. Không chuẩn hóa lại theo tổng độ tin cậy âm. Ghi riêng BCE dương, BCE âm, ranking và tỷ lệ đảo thứ tự theo nguồn. Theo dõi Brier, ECE và phân bố điểm trên phần có nhãn vì giảm trọng số âm có thể làm điểm yes tăng.

## 5. Cấu hình và ngân sách một phiên

Giữ [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), [LoRA nền](../../configs/reranker_lora.yaml) và các thiết lập phù hợp của [V6](../../configs/reranker_lora_v6.yaml). Khi triển khai, ghi đè lịch, loss và thời gian trong YAML V7 riêng. Không dùng lại các hằng số số bước, số cặp và mốc 2.814 trong mã V6.

| Hạng mục | V7 dự kiến |
| --- | --- |
| Khởi tạo | Qwen3-VL-Reranker-2B gốc, adapter và AdamW mới, seed 42. Đóng băng retriever, vision, merger, embedding và trọng số nền |
| LoRA | Rank 16, alpha 32, dropout 0,05 trên 7 projection decoder như V6. Dự kiến 17.432.576 tham số học, 3.554.374.656 tổng |
| Optimizer | AdamW, LR đỉnh 5e-5, warmup 28 bước rồi cosine về 0 tại 936, decay 0,01, clip 1,0, BF16 native |
| Bước cập nhật | Mỗi vòng 466 nhóm 16 query rồi hai nhóm 9 và 10. Gắn ID lượt theo vòng và query |
| Microbatch | Giới hạn cố định 16.384 token và 32 cặp. Giữ trọn một query, chia theo độ dài đã đo, tích lũy gradient theo mẫu số của cả bước |
| Đánh giá | 4 query mỗi nhóm, top 50 cố định, cùng processor và instruction, fusion 0,8, giữ nguyên phạt ảnh sao chép |
| Lưu | Chỉ xuất adapter tại bước 936. Lưu trạng thái khôi phục mỗi 200 bước và cuối mỗi vòng, kèm optimizer, scheduler, RNG, vị trí lấy mẫu, hash mã và dữ liệu |

Có **853 query mỗi vòng vượt 8 ứng viên**, tối đa 16. Kiểm tra kích thước nhóm và độ dài token khi đóng gói trên CPU. Bắt đầu ngay với bước cập nhật thật đầu tiên trên GPU. Nếu OOM, khôi phục RNG, xóa gradient dở, giảm số nhóm trong microbatch và phát lại cả bước. Nếu riêng một query vẫn không vừa, dùng gradient checkpointing, kiểm tra lại với cùng logit và gradient. Không âm thầm cắt ứng viên hoặc bỏ so sánh chéo. Nếu chia lại microbatch vẫn không vừa, lưu vị trí và báo nhóm lỗi.

### Dự toán 360 phút trên RTX PRO 6000

V6 ghi khoảng 15,46 cặp/s tại bước 2.814 và 1,61 giây/query ở phần CIRR đánh giá cuối. V7 dự trù 12 cặp/s và 1,85 giây/query vì nhóm dài hơn và nhiều ảnh tham chiếu hơn. Ghi tốc độ từ các bước train thật và các lô đánh giá chính thức để ước tính thời gian còn lại.

| Pha | Khối lượng | Phút dự trù |
| --- | --- | ---: |
| Khởi động, kiểm tra, lập index proxy riêng | CIRR dùng lại Stage 1 | 20 |
| Train | 85.513 lượt cặp | 119 |
| CIRR val đầy đủ | 4.181 query × 1 adapter cuối | 129 |
| Chẩn đoán ngoài CIRR | MERIT 110, FashionIQ 120, M-FashionIQ 30 | 9 |
| Lưu, kiểm hash và tổng kết | Dành riêng cuối phiên | 20 |
| **Tổng** | **Dự phòng 63 phút** | **297** |

Tính thời gian từ khi notebook khởi động. Dành 20 phút cuối cho việc lưu kết quả. Nếu tiến độ chậm, ưu tiên hoàn tất bước 936, lưu và xác minh adapter, sau đó chấm CIRR val, MERIT rồi hai tập thời trang. Nếu hết giờ, lưu số bước hoặc số câu đã hoàn tất cùng trạng thái khôi phục. Không tự mở phiên thứ hai, không đổi mốc kết thúc theo thời gian còn lại, không báo điểm toàn tập khi chỉ chấm được một phần.

## 6. Đánh giá một lần sau khi train xong

1. Xác minh đủ 936 cập nhật AdamW và 85.513 lượt cặp. Lưu adapter cuối và SHA-256, nạp lại đúng tệp đã lưu, chuyển sang chế độ đánh giá và tắt dropout. Không chấm model giữa hai vòng. Nếu bị ngắt trước 936, đánh dấu train chưa hoàn tất.
2. Chấm **4.181 query CIRR val** theo `target_hard` gốc, dùng đúng 50 ID và thứ tự Stage 1 đã lưu. Mỗi query được rerank một lần. Lưu thứ hạng sau fusion và báo Overall theo [công thức CS419](../../src/evaluation/metrics.py). Dùng lại [phân hoạch cũ](../../artifacts/kaggle/cir-reranker-lora/download-v6/comparison/cir_reranker/eval/splits.json) để báo riêng 3.620 câu ngoài nhóm từng dùng để chọn V5/V6, chỉ lọc từ kết quả đã lưu.
3. Chấm MERIT 110 câu, báo thêm nhóm 46 câu nhiều đích và nhóm 31 câu vừa nhiều đích vừa có âm. Ghi tỷ lệ đích nằm trong top 50, Recall@10 và mAP@10 để nhận diện giới hạn của tập ứng viên. Chấm riêng FashionIQ 120 câu và M-FashionIQ 30 câu. Không gộp điểm giữa các gallery.
4. Mỗi tập ghi mAP và Recall tại 1, 5, 10, 25, 50, Overall, NegRecall@10 khi có âm và Ling_Sens khi có nhóm diễn đạt lại. Brier và ECE 10 khoảng chỉ tính trên cặp có nhãn, kèm tỷ lệ bao phủ. Dùng `SystemProfiler` ghi trung bình, P95, RAM và VRAM đỉnh cho rerank và fusion. Ghi chi phí lập index offline riêng.

Một phiên kết hợp nhiều thay đổi chỉ đo được hiệu quả chung của V7. Không thể quy mức tăng hoặc giảm cho riêng sampling, trọng số nhãn hay loss. Không chọn lại adapter sau khi xem điểm.

## 7. Checklist triển khai một phiên

- [ ] Tách YAML, lịch V7 và gói dữ liệu có tệp phụ khỏi V5/V6. Dùng lại kiểm tra của [loader](../../kaggle/lora_data.py). Thay lịch cố định ở [bộ dựng lịch V6](../../kaggle/lora_v6_plan.py), bỏ cơ chế thử batch trong [trainer](../../kaggle/lora_v6_train.py) và bỏ sàng lọc, chọn checkpoint trong [eval](../../kaggle/lora_v6_eval.py) khi viết bản V7.
- [ ] Trên CPU, kiểm tra hai hash thứ tự, giao hai vòng, số cặp, lọc soft, GT trùng teacher, nhóm không âm, nhóm 16 ảnh và bốn âm hệ số 0,2. Dùng `unittest` kiểm tra cách chia microbatch và việc nạp lại trạng thái. Không chạy train thử.
- [ ] Kiểm tra mã nhúng, seed, commit, trạng thái Git, hash dữ liệu, quyền sử dụng các nguồn trong [báo cáo](../report/README.md) và gói Kaggle riêng tư. Đặt giới hạn một phiên, 21.600 giây, Internet tắt.
- [ ] Chạy nghiêm ngặt với `allow_fallback=False` khi dựng backbone, `allow_local_fallback=False` cho pipeline. Dừng nếu có fallback, thiếu adapter khi đánh giá, thiếu kiểm kê hoặc vượt 4B theo `PipelineComplianceAuditor`. Giữ teacher 32B ngoài pipeline, chỉ dùng nhãn đã xuất.
- [ ] Lưu manifest, lịch đã băm, log train, trạng thái khôi phục, adapter cuối, ranking và báo cáo từng split. Ghi kết quả thực tế bằng `$log-experiment`. Phân biệt lượt đo đủ với lượt dừng sớm.

**Phạm vi nghiên cứu.** Giữ `valid_for_submission: false` cho lượt có nhãn bổ sung theo [ADR 0010](../decisions/0010-offline-label-distillation.md). Không dùng truy vấn, ảnh, nhãn hoặc điểm PinPoint để lập lịch, train, chọn phương pháp, checkpoint hay trọng số. Việc đánh giá riêng sau khi khóa phương pháp tuân theo [ADR 0016](../decisions/0016-pinpoint-evaluation.md). Tài liệu này chỉ mô tả phiên dự kiến. Chưa gửi lệnh Kaggle hay nộp Codabench.
