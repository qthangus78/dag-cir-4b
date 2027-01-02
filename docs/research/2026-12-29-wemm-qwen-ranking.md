# Giữ WeMM hay quay lại Qwen 2B khi không thêm nhãn?

Ngày 29/12/2026. [Số đo, kiểm kê và mã tái lập](../experiments/2026-12-29-lora-val-replay.md). Đây là khuyến nghị nghiên cứu. Chưa đổi pipeline chính [WeMM + V10](../decisions/0027-wemm-v10.md), chưa train, chưa nộp. Chỉ dùng val để chọn.

## Quyết định

1. **Giữ mốc nghiên cứu WeMM V2-D `keep_1` ở 0,5 + Qwen3-VL-Reranker-2B V12-D ở 1,0, một lần tìm, 80 ảnh.** [Val 1.403 câu](../experiments/2026-12-29-wemm-v2d-v12d-rounds.md) đạt Overall 0,567082, mAP@10 0,524914, Recall@10 0,717822. 80 ảnh giảm 20% số cặp so với 100 và đạt ngưỡng không thua đã đặt. Chưa chứng minh 80 tốt hơn 100.
2. **Nếu ưu tiên nộp đúng hạn, xử lý rủi ro luật và khả năng tái lập trước khi train.** Chỉ dành GPU cho một nhánh mới khi đã đủ giờ cho lượt chính và kiểm tra đầu ra. Nếu TA chưa chấp thuận cách tính của WeMM, ưu tiên chạy đối chứng Shared Qwen có sẵn. Rà riêng nguồn dữ liệu của từng adapter.
3. **Trước khi dành thêm một lượt train cho reranker**, kiểm tra thứ tự V12-D dự đoán trên các cặp đã có nhãn trong train và probe tách riêng. [Đối chiếu mục tiêu train](../experiments/2026-12-29-lora-val-replay.md) xác nhận cả 13.820 so sánh đều có hai nhãn cho BCE và 9.929 cặp cùng danh sách KL đều đã có thứ tự đích đúng. Nếu model còn đảo nhiều cặp, thử pairwise trên bản sao V12-D. Nếu model đã xếp đúng gần hết trong train, việc lặp lại nhãn này có rủi ro học thuộc. Nếu chỉ có thời gian cho inference ngắn, đo V2-D 0,75 đúng cách ở mục dưới.

## Các lần train embedding nói gì?

Cùng val 1.403 câu, gallery 62.434 ảnh, V10 chấm 100 ảnh. Đây là điểm **sau rerank và trộn**. Xem [V1](../experiments/2026-12-28-wemm-query-lora.md), [V2-B](../experiments/2026-12-28-wemm-query-v2.md#v2-b), [V2-C](../experiments/2026-12-28-wemm-query-v2.md#v2-c) và [V2-D](../experiments/2026-12-28-wemm-query-v2.md#v2-d).

| Truy hồi | Recall@100 trước rerank | Overall | Đọc kết quả |
| --- | ---: | ---: | --- |
| WeMM gốc | 0,894287 | 0,547658 | Mốc |
| V1 × 0,5 | 0,910028 | 0,550566 | Thêm ảnh đúng nhưng Δ Overall chưa chắc dương |
| V2-B × 1 | 0,909606 | 0,549174 | Thêm BCE và sửa nhãn, i-CIR giảm |
| V2-C × 0,5 | 0,910702 | 0,555346 | Gói V11-C, đồng bộ câu với teacher, cách D cho hai ảnh |
| V2-C × 1 | 0,915331 | 0,556273 | Cao nhất bảng theo điểm đơn |
| V2-D `keep_1` × 0,5 | 0,908823 | 0,555002 | Một epoch, thêm ràng buộc giữ vector gốc trên 4.000 câu |
| V2-D `keep_1` × 1 | 0,908226 | 0,553637 | Tăng hệ số không cải thiện điểm trung bình |

**Không có bằng chứng V2-D thắng V2-C** ở cùng 0,5. V2-C hơn 0,000344, khoảng 95% từ −0,002255 đến +0,002942. V2-D có lợi thế thực dụng là đã đo cùng V12-D. V2-C × 1 tăng Recall@100, nhưng so với chính nó ở 0,5 chỉ tăng 0,000928 Overall, khoảng chứa 0. Không cộng hiệu quả của V2-C với hiệu quả V12-D khi chưa chạy chung.

**Đừng quy toàn bộ mức tăng trên MERIT cho LoRA.** [Kết quả cách trình bày](../../artifacts/kaggle/cs419-wemm-query-lora-v2d/run-v1/wemm_lora_v2d/wording.json) ở Stage 1 trên 110 câu hai ảnh cho bảng sau.

| Overall trước rerank | Cách A gốc | Cách D có số ảnh và ký hiệu theo vị trí |
| --- | ---: | ---: |
| WeMM gốc | 0,273263 | 0,381191 |
| V2-D × 0,5 | 0,367824 | 0,489293 |

Giữ cách D, LoRA thêm 0,108102 ở Stage 1. Giữ WeMM gốc, riêng cách trình bày đã thêm khoảng 0,108. Ở phép đo đầu cuối [ADR 0037](../decisions/0037-wemm-v2d-v12d.md), gốc dùng A, V2-D dùng D. Chênh MERIT +0,072304 sau V12-D là tác động chung. Mọi câu hai ảnh của val đều thuộc MERIT. Không thể tách hiệu ứng miền dữ liệu khỏi số ảnh bằng phép chia này.

## Ba hệ số và phép thử còn thiếu

[Hàm set_strength](../../kaggle/embed_lora.py) nhân phần cập nhật trọng số với hệ số s, tức W + s × (α/r) × BA. Với α = 64 và r = 32, ba hệ số nhân BA là 1, 1,5 và 2. Số tham số giữ nguyên. Không thể suy ra kết quả 0,75 bằng trung bình vector hay điểm của hai đầu vì giữa các lớp có phi tuyến và danh sách ứng viên có thể thay đổi.

| Thứ được thay | Cố định | s = 0,5 | s = 0,75 | s = 1 |
| --- | --- | ---: | ---: | ---: |
| Embedding V2-C | V10, 100 ảnh | 0,555346 | Chưa đo | 0,556273 |
| Embedding V2-D `keep_1` | V10, 100 ảnh | 0,555002 | Chưa đo | 0,553637 |
| Embedding V2-D `keep_1` | V12-D × 1, 80 ảnh | 0,567082 | Chưa đo | Chưa đo |
| Reranker V12-D | V2-D × 0,5, 70 ảnh | 0,558507 | 0,561949 | 0,566928 |

[Phép đo độ mạnh V12-D](../../kaggle/wemm_strength_eval.py) cho thấy cả hai mức giảm đều kém mức 1,0 khi chấm 70 ảnh. Kết quả này chỉ áp dụng cho 70 ảnh. Độ mạnh của adapter độc lập với hệ số kéo vector ở vòng hai và trọng số trộn điểm.

Nếu muốn lấp hàng thứ ba, dùng [lora_queries](../../kaggle/wemm_lora_eval.py) trên đúng checkpoint `keep_1` và cách D. Chạy lại mốc 0,5, mã hóa truy vấn 0,75 và 1,0, giữ cùng gallery WeMM gốc, lấy top 80 riêng mỗi mức. Chỉ dùng lại điểm V12-D của cặp trùng khi cùng văn bản, ảnh, model và tiền xử lý. Đối chiếu mẫu điểm cũ và chấm các cặp thiếu như [compare](../../kaggle/wemm_v12d_eval.py). Tính lại cosine và fusion cho từng danh sách. So 0,75 với 0,5 làm phép thử chính, 1,0 là chẩn đoán. Giữ 0,5 nếu cận dưới 95% của Δ Overall không dương. Đây là thiết kế đề xuất, chưa có notebook chạy nguyên hàng đó.

## Tại sao ưu tiên thứ tự trong top 10?

[Replay ở độ sâu 100](../experiments/2026-12-29-lora-val-replay.md) cho thấy thay V10 bằng V12-D với cùng V2-D tăng 0,011477. Trên 1.293 câu một ảnh vẫn tăng 0,011181. Đổi nhánh embedding trên cùng reranker tăng 0,008032 toàn tập nhưng chỉ 0,002591 trên một ảnh. Trên 627 câu một tham chiếu có nhiều đáp án, hai mức tăng lần lượt là 0,007698 và 0,001671, chỉ mức đầu có khoảng 95% hoàn toàn dương. Các số này mô tả hai thay đổi đã đo, không dự báo lợi ích biên của lượt train tiếp.

Ở 80 ảnh, **424 câu đã có đáp án trong top 10 nhưng hạng đầu nằm ngoài nhãn dương**. Với 368 câu trong số này, P(yes) cũng xếp ảnh đầu cao hơn mọi đáp án có mặt trong top 10. Vì thế thay fusion đơn thuần khó sửa hết. Chỉ 53 ảnh đầu có nhãn âm khó tường minh. Không thể coi cả 424 ảnh đầu là âm thật. Đây cũng là lý do tránh tự biến các ảnh gần nhất thiếu nhãn thành âm.

### Giới hạn nếu xếp đúng các ảnh đầu

Các mức dưới đây giả định biết nhãn để sắp lại ảnh. Chúng cho biết có thể cải thiện đến đâu trên từng tập ứng viên.

| Giả sử | Overall val |
| :--- | ---: |
| Hiện tại | 0,5671 |
| Xếp đúng hoàn hảo 3 ảnh đầu | 0,6351 |
| Xếp đúng hoàn hảo 10 ảnh đầu | 0,7271 |
| Xếp đúng hoàn hảo cả 80 ảnh | 0,8449 |
| Chấm 200 ảnh và xếp đúng hoàn hảo | 0,8977 |

- Ảnh hạng 1 đúng ở 51,8% số câu. 7,9% số câu không có ảnh đúng nào trong 80 ảnh.
- 565 câu có ảnh đúng trong 80 ảnh nhưng hạng 1 sai. Ở 52,7% số đó, ảnh hạng 1 chỉ hơn ảnh đúng dưới 0,1 điểm `p_yes`.
- V12-D cho 82,3% ảnh đúng điểm từ 0,5. Nó nhận ra ảnh đúng, nhưng cho nhiều ảnh gần đúng điểm ngang nhau.
- Đây là mức trần. CIRR còn sót ảnh đúng chưa gán nhãn, nên một phần lỗi không phải lỗi thật.
- PinPoint khác val: Stage 1 mất nhiều hơn. WeMM gốc chỉ đưa 51,2% ảnh đúng vào top 100 ([lượt đủ 7.635 câu](../experiments/2026-12-26-wemm-pinpoint-full.md)), còn trên val là 89,4%.

### Các phép đo bổ sung ngày 29/12

Nhóm dùng điểm đã lưu và các script CPU dùng một lần. Validation đã tham gia chọn V2-D và V12-D. Các số đo trên PinPoint chỉ phục vụ báo cáo.

"Chia fold" nghĩa là chọn tham số trên 4 phần, đo trên phần còn lại, theo nhóm ảnh tham chiếu. Khoảng 95% bằng bootstrap 2.000 lần, riêng hàng trừ điểm ảnh trung tâm 1.000 lần.

| Cách | Chênh lệch trên val | Kết luận |
| :--- | :--- | :--- |
| Trộn bằng logit min-max, trọng số 0,7 | +0,0042 [+0,0008 đến +0,0077], chia fold | Tăng trên val, không tăng trên PinPoint. Loại |
| Đổi trọng số P(yes) | +0,0014 [−0,0033 đến +0,0058], chia fold | Trong sai số |
| Trung bình điểm V12-D và V10 | Mọi mức đều giảm | Loại |
| Học hệ số từ 7 đặc trưng | +0,0059 [−0,0005 đến +0,0125], chia fold | Chưa chắc, cùng loại với trộn logit |
| Làm mượt điểm theo ảnh giống nhau | −0,0032 [−0,0086 đến +0,0016], chia fold | Loại |
| Kéo về phía các ảnh điểm cao nhất | −0,0023 [−0,0049 đến +0,0001], chia fold | Loại |
| Cộng hoặc trừ ảnh tham chiếu vào vector | Overall Stage 1 giảm 0,007 đến 0,028 | Loại |
| Trừ điểm "ảnh trung tâm", hệ số 0,3 | Ảnh đúng trong top 80: 0,8874 → 0,9016, +0,0141 [+0,0059 đến +0,0229] | Chỉ có lợi khi câu có một ảnh đúng |

- **Trộn logit trên PinPoint.** Khóa mức 0,7 từ val rồi báo cáo một lần trên 1.000 câu, danh sách WeMM gốc + V12-D: 0,269095 → 0,268697, −0,0004 [−0,0022 đến +0,0014]. Danh sách V2-D không đo được vì notebook không lưu cosine của nó.
- **Ảnh trung tâm** là ảnh giống rất nhiều ảnh khác trong gallery, đo bằng cosine trung bình với 10 ảnh gần nhất trong 8.000 ảnh mẫu. Câu một ảnh đúng tăng 0,0281, câu từ 4 ảnh đúng −0,0001, FashionIQ −0,015. PinPoint có trung bình 9,1 ảnh đúng mỗi câu, nên nhiều khả năng không có lợi. Mức này chọn trên chính val, chưa chia fold.

### Các paper ảnh hưởng trực tiếp đến lựa chọn

| Bài | Điều có thể áp dụng | Giới hạn |
| --- | --- | --- |
| [WeMM-Embedding, §3.2](https://arxiv.org/html/2608.24053) | Tác giả dùng so sánh trong cùng truy vấn, tăng trọng số cho cặp có khoảng cách điểm teacher lớn và chỉ dùng teacher khi đáng tin. Nếu chỉ được sửa embed, ưu tiên thí nghiệm loss thứ tự trên cặp đã xác nhận. | Kết quả tổng hợp MMEB không quyết định model thắng trên val của nhóm. |
| [Qwen3-VL-Embedding và Reranker](https://arxiv.org/html/2601.04720) | Reranker chấm độc lập từng cặp. Có thể so sánh hai logit trong loss lúc train mà vẫn chấm độc lập khi chạy. | Báo cáo không kiểm chứng V12-D hoặc việc chia sẻ tham số trong repo. |
| [QuRe, ICML 2025](https://proceedings.mlr.press/v267/kwak25a.html) | False negative trong CIR khiến việc gán mọi ảnh khác là âm kém tin cậy. Dùng tập âm đã biết và loại tranh chấp. | Không áp dụng bước tạo dữ liệu hay học reward model mới. |
| [Candidate Set Re-ranking for CIR, §3.3](https://arxiv.org/html/2305.16304) | Trên thiết lập của họ, lấy âm ngẫu nhiên cùng batch tốt hơn chỉ huấn luyện trên top K. Giữ phần học rộng của V12-D. | Không kết luận rằng âm ngẫu nhiên an toàn với câu nhiều đáp án. |
| [RankT5](https://arxiv.org/abs/2210.10634) và [RankDistil](https://proceedings.mlr.press/v130/reddi21a.html) | Điểm từng ứng viên có thể học bằng loss thứ tự, ưu tiên phần đầu bảng. | Kết quả ngoài CIR. V12-D đã có KL theo danh sách, nên thử tín hiệu bổ sung từ nhãn thay vì lặp lại KL. |
| [Do Composed Image Retrieval Benchmarks Require Multimodal Composition?](https://arxiv.org/html/2605.14787) | Một số câu CIRR giải được bằng một modality. Cần nhìn kết quả theo nguồn và theo số đáp án khi thêm CIRR. | Tỷ lệ của bài không phải tỷ lệ trên tập val đã lọc của nhóm. |

### Đối chứng từ các lượt trước

- Trên 410 câu CIRR val, teacher 8B và LoRA V5 cùng đạt Recall@1 là 0,651. Ở [lượt listwise](../experiments/2026-12-23-v9c-core2b.md#thử-nghiệm-listwise), loss từ teacher chỉ chiếm 6–8% nên kết quả hòa chưa đủ để kết luận.
- [Chẩn đoán V5 và V7](../experiments/2026-12-24-reranker-lora-v10.md#chẩn-đoán-v5-đến-core) ghi mức tăng Overall CIRR val lần lượt 0,0099 và 0,0093 khi lấy trung bình logit của reranker gốc và LoRA. Phép đo này chưa cho biết tác dụng của việc giảm độ mạnh V12-D.
- Trên PinPoint, WeMM tăng 0,0100 trên toàn tập và V12-D tăng 0,0046 trên mẫu 1.000 câu trong các đối chứng tương ứng. Hai phép đo khác cỡ mẫu và chỉ dùng để báo cáo.

### Các nghiên cứu về cập nhật truy vấn và xếp hạng

| Bài | Kết quả liên quan | Dùng được không |
| :--- | :--- | :--- |
| [PinPoint](https://arxiv.org/html/2603.04598), Bảng 3 và 4 | Cách tốt nhất đạt mAP@10 0,290, reranker là Qwen2.5-VL-7B. Câu hai ảnh chỉ 0,067, và số không đổi sau rerank | Reranker 7B vượt 4B |
| [WiSE-FT](https://arxiv.org/html/2109.01903), Bảng 1 | Trộn 0,5 trọng số gốc và 0,5 đã train: trung bình trên dữ liệu lệch miền 68,6 → 76,9. Khuyên 0,5 khi không biết miền đích | **Có.** Phân loại ảnh, không phải CIR |
| [Trộn trọng số cho truy hồi](https://arxiv.org/html/2509.21966v1), Bảng 2 | nDCG@10 tăng 0,31 đến 3,09 trên 4 tập, 3 tập có ý nghĩa thống kê | **Có.** Là bi-encoder văn bản |
| [AMBER](https://arxiv.org/html/2610.02831), Bảng 2 | Cho model xem 10 ảnh một lượt. CIRR R@1 48,80 → 54,07 | Ý tưởng dùng được, model 8B thì không |
| [Rank-Nexus](https://arxiv.org/html/2601.20623), Bảng 2 | Reranker 2B, thêm bước học cả danh sách ảnh: nDCG@50 63,2 → 69,0 trên INQUIRE | Có, nhưng phải train |
| [ReCALL](https://arxiv.org/html/2602.01639), Bảng 1 | Viết câu mới cho đúng ảnh model hay nhầm. R@1 CIRR 51,23 → 55,52 | Có, nhưng phải tạo dữ liệu và train. Model 7B |
| [CORE](https://arxiv.org/html/2609.04083), Bảng 1 | Reranker 2B học 5 mức đúng dần. Điểm trung bình 0,676 → 0,776 | Có, nhưng phải train. Không đo trên CIR |
| [UniCVR](https://arxiv.org/html/2604.20318), Bảng 6 | Tìm lại bằng trung bình các ảnh điểm cao, CIRCO tăng | Model 33,9B. Nhóm đã thử ý này, val loại |
| [Chuẩn hóa ảnh trung tâm](https://arxiv.org/html/2508.02538v1), mục 4.3 | Chỉ dùng một ngân hàng thì tăng rất ít. Cần thêm ngân hàng câu hỏi | Không |

Một số bảng của UniCVR và AMBER chỉ được đối chiếu qua bản tóm tắt.

## Cách lấy dữ liệu không gán nhãn thêm

Nguồn duy nhất là [cir_train.py](../../src/data/cir_train.py). Đọc `load_queries()`, `load_teacher()`, `load_corpus()`, áp dụng `undisputed` rồi dùng [builder V11-C](../../kaggle/build_v11_pack.py) và [make_row, pick, balance](../../kaggle/lora_v11_plan.py). Giữ guard trước khi đọc, kiểm tra overlap trên toàn bộ ID, loại trùng nội dung và ảnh val, giữ nguyên 160 câu probe. Đoạn kiểm kê tái lập ở cuối [log](../experiments/2026-12-29-lora-val-replay.md). Không dùng bộ backup hoặc ảnh ngoài train để bù nhãn.

- Từ 36.221 câu có 19.417 câu với 734.402 điểm 8B. 16.804 câu còn lại đều là CIRR, có thể hỗ trợ ràng buộc giữ vector, không có âm đã rà hay âm 32B theo hai trường kiểm kê. 4.000 câu giữ của V2-D chỉ dùng ảnh tham chiếu và câu, không mặc định nằm hoàn toàn trong nhóm 16.804.
- Gói V11-C có 10.493 câu, 24.838 quan hệ dương và 48.570 âm trước cân bằng. Có 9.282 câu với cả hai phía. Lọc dương phát hành còn hợp lệ và âm đã rà hoặc 32B, loại câu bị bác đích, được 13.820 so sánh trong 3.278 câu. Không cộng 13.820 vào số nhãn. Nhiều cặp dùng chung ảnh.
- Trong đó 2.660 câu có âm đã xác nhận trong top 10 cũ của S1. Đây là độ khó theo model cũ. Muốn biết V12-D còn nhầm hay không, so logit của chính hai ảnh đã có nhãn. Không gọi teacher, không tạo nhãn mới.
- Bỏ giới hạn 3.000 CIRR trong bước chọn sẽ có thêm 8.294 câu sau lọc và probe nhưng không thêm cặp theo tiêu chí chặt. Vẫn có thể dùng điểm mềm của nhóm này về sau. Tăng số lượng ngay vừa đổi tỷ lệ nguồn vừa tăng chi phí.

### Một thí nghiệm nên thử nếu đủ thời gian

Tạo bản sao adapter V12-D rank 32 để train tiếp. Giữ bản gốc làm đối chứng. Trong từng câu có cặp hợp lệ, dùng z là logit yes trừ logit no, thêm trung bình `softplus(z_âm − z_dương)` theo các cặp hợp lệ vào KL + BCE đã cân. Trung bình theo câu để câu nhiều ảnh không lấn át. Không ép thứ tự giữa hai ảnh đúng. Giữ cả danh sách KL và các miền khác để tránh chỉ học các ví dụ khó. Có thể dùng lại logit của ảnh vốn đã trong batch nếu tính trên đủ nhóm truy vấn, không cắt cặp giữa các microbatch.

[V9-C](../experiments/2026-12-23-v9c-core2b.md#lora-v9-c) đã thử hinge từ điểm teacher trên cặp chưa rõ nhãn. Đề xuất này dùng thứ tự từ nhãn có sẵn. [V12-D](../experiments/2026-12-28-reranker-lora-v12d.md) hiện tối ưu [KL và BCE](../../kaggle/lora_v10_train.py), không có hạng tử này. Nếu chỉ chạy một nhánh tiếp tục, kết quả vẫn gộp tác động train lâu hơn và đổi loss. Muốn quy nguyên nhân cần nhánh train tiếp cùng số bước không thêm loss.

Đánh giá trên đúng shortlist V2-D 80 ảnh của toàn bộ val, giữ fusion và độ mạnh. Đặt trước một ứng viên chính, bootstrap như replay. Chỉ cân nhắc thay nếu cận dưới 95% của Δ Overall dương. Xem thêm mAP@1, mAP@10, Recall@50, âm khó, câu nhiều đáp án và từng nguồn. Không chọn trên PinPoint. Val đã được dùng lặp lại, nên diễn giải thận trọng. Một epoch V12-D cũ tốn 360 phút train trên RTX PRO 6000, chưa tính val. Không mặc định còn đủ giờ trước hạn.

## 4B và đường dự phòng Qwen

| Cấu hình | Tổng tham số | Còn lại dưới 4B |
| --- | ---: | ---: |
| WeMM đã rút gọn + Qwen reranker đã rút gọn kèm một adapter V10 hoặc V12-D | 3.956.665.152 | 43.334.848 |
| Thêm V2-D trên query | 3.987.925.824 | 12.074.176 |
| Thêm tiếp một adapter reranker rank 32 như V12-D | 4.022.790.976 | Vượt 22.790.976 |
| [Shared Qwen + V10 đã đo](../experiments/2026-12-24-reranker-lora-v10.md#đánh-giá-trên-toàn-bộ-pinpoint) | 3.571.807.232 | 428.192.768 |

V2-D dùng 31.260.672 tham số. V12-D dùng 34.865.152. Với đúng các projection của V12-D, rank 8 sẽ tốn 8.716.288, về số học còn vừa. Chưa có bằng chứng cần adapter thứ ba. Thay adapter cùng kích thước giữ ngân sách. Giảm độ mạnh, giảm precision hay chạy hai model lần lượt không giảm số tham số phải tính.

[Ngân sách suy luận](../decisions/0027-wemm-v10.md#ngân-sách-suy-luận) tính cả mô hình lập chỉ mục và các adapter. Khi tích hợp, đăng ký với auditor và kiểm kê trực tiếp bằng `exact_pytorch` trong chế độ nghiêm ngặt. [ADR 0031](../decisions/0031-one-train-set.md#nguồn-câu-viết-lại) đối chiếu nguồn 2.738 câu viết lại trong gói V11-C. [ADR 0015](../decisions/0015-offline-labeling-approval.md) chỉ xác nhận phạm vi teacher gán nhãn ngoại tuyến. Cần làm rõ nguồn câu và nhãn có công cụ AI hỗ trợ với TA trước khi nộp.

**Nếu cần thử Qwen**, ưu tiên Qwen3-VL-Embedding-2B nguyên bản với bộ chia sẻ đã kiểm kê, giữ cùng V12-D nếu nguồn và adapter được xác nhận. Kiểm tra module chia sẻ thực, đếm lại, dựng index Qwen mới, lấy 80 ảnh và so đầu cuối trên cùng val 1.403 câu. Chỉ dùng chung điểm reranker trên các cặp trùng có đầu vào giống nhau. Adapter query của WeMM không chuyển thẳng sang Qwen. Mốc chạy được bằng CLI là [Shared Qwen + V10](../../configs/shared_qwen_lora_v10_d100.yaml), cần đánh giá lại nếu đổi độ sâu. Không so thẳng các số cũ trên Visual 1.212 với val hiện tại. Chưa có kết quả cùng điều kiện để nói Qwen thua. Lý do giữ WeMM là bằng chứng sẵn có và chi phí chuyển đổi.
