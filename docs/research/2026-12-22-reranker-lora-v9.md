# LoRA V9 và V9-B học thứ tự từ điểm của teacher

Ngày 22/12/2026, nhóm phân tích các cặp ảnh chưa có nhãn và lập [kế hoạch V9-B](#kế-hoạch-v9-b). Các thống kê dưới đây lấy từ manifest, lịch train và điểm teacher. Xem [nhật ký thí nghiệm](../experiments/README.md) để tra kết quả chạy.

**Ưu tiên thử** giữ loss và LoRA của reranker V8, dùng S1 để tìm ứng viên, Qwen3-VL-Reranker-8B chấm từng ảnh, rồi dạy student phân biệt tối đa hai cặp chưa có nhãn trên mỗi query. Tín hiệu này chỉ cần sửa thứ tự khi student chưa tách được hai ảnh. Giữ nhãn đã duyệt và trọng số của nhãn yếu. MERIT vẫn học nhãn như cũ, tạm tắt KD cho nguồn này.

## 1. Mục tiêu cần cải thiện

[Quy chế §5](../requirements.md) lấy trung bình điều hòa giữa mAP và Recall đã gộp theo K = 1, 5, 10, 25, 50 với trọng số 30%, 20%, 20%, 15%, 15%. Vì vậy nên đo cả cạnh tranh vị trí đầu và số đích lọt top 5, top 10. Với cùng 50 ID, chỉ đổi thứ tự không tăng Recall@50. NegRecall@10 là chẩn đoán quan trọng về ảnh âm lọt top 10.

[V8 epoch 3](../experiments/2026-12-21-reranker-lora-v8.md) đạt Overall 0,545551, mAP@10 0,512074 và Recall@10 0,702263 trên Visual 1.212 sau fusion. [Đối chiếu fusion](../experiments/2026-12-21-reranker-lora-v8.md#phân-tích-trộn-điểm) cho thấy fusion tăng mAP@10 từ 0,484281 lên 0,512074, đồng thời NegRecall@10 tăng từ 0,09285 lên 0,11177. Với MERIT hai ảnh, mAP@10 giảm từ 0,394178 xuống 0,386303. Cần chấm riêng reranker và fusion để biết thay đổi đến từ đâu.

[Head so sánh ảnh](../experiments/README.md#các-nhật-ký-đã-gỡ-ngày-24122026) từng làm Overall giảm 0,000710. Trong 80 lần thay đổi ở biên top 10 có 64 lần cả hai ảnh đều chưa có nhãn. Đổi thứ tự giữa hai ảnh U có thể đúng về ngữ nghĩa mà điểm đánh giá vẫn đứng yên. Do đó cần xem cả những trường hợp đích đã biết bị đẩy ra ngoài và đánh giá mù một mẫu U–U trên train.

## 2. Bằng chứng từ các paper

Các số dưới đây chỉ so sánh trong cùng bảng của từng paper. Chưa có kết quả nào đo chính xác cấu hình S1 → 8B → LoRA 2B trên PinPoint của nhóm.

| Nghiên cứu | Benchmark và kết quả | Quyết định cho V9 |
|---|---|---|
| [PinPoint, bảng 3–4](https://arxiv.org/pdf/2603.04598) | Với MMRet-MLLM-S1, thêm Qwen2.5-VL-7B pointwise làm mAP@10 tăng 0,224 → 0,290 và NegRecall@10 giảm 0,091 → 0,056. mAP@10 hai ảnh vẫn 0,067. | Bằng chứng trực tiếp cho mô hình hai tầng và chấm độc lập từng ảnh. Teacher của paper khác 8B hiện tại. Nhiều đích đúng khiến việc ép toàn bộ thứ tự trở nên khó biện minh. |
| [RADI, CVPR 2024, bảng 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_Ranking_Distillation_for_Open-Ended_Video_Question_Answering_with_Insufficient_Labels_CVPR_2024_paper.pdf#page=6) | iVQA chỉ lộ một đáp án khi train. nDCG@5 lần lượt 49,6 baseline, 50,3 pseudo top 3, 51,2 vanilla KD, 52,7 RADI-P và RADI-L. | Gần nhất về tình trạng thiếu nhãn. Học có chọn lọc. RADI ước lượng bất định bằng nhiều lần dropout và dùng optimal transport. Khoảng logit một lượt của ta chỉ là chỉ dấu thực nghiệm. |
| [PairDistill, EMNLP 2024, bảng 1 và 3](https://aclanthology.org/2024.emnlp-main.1013.pdf) | BEIR-13 nDCG@10 trung bình 50,0 → 51,2 so với ColBERTv2. MS MARCO Dev RR@10 đạt 40,7, bỏ pair loss còn 39,7. | Đáng thử distill theo cặp. Paper dùng teacher so sánh cặp trong truy hồi văn bản. Ở đây suy ra cặp từ hai điểm độc lập để tránh lỗi thiên lệch vị trí. |
| [RD-Suite, NeurIPS 2023, bảng 4](https://proceedings.nips.cc/paper_files/paper/2023/file/701eba0f98c6f28ffee0de5969d8d034-Paper-Datasets_and_Benchmarks.pdf) | NQ transfer có nhãn, MRR@10 đạt 52,67 với nhãn, 56,23 với PairLog, 56,72 với Softmax. | Đối chứng mạnh là listwise KL chỉ trên U. Lợi thế của pairwise ở đây là khả năng bỏ từng quan hệ thiếu căn cứ. |
| [Rank-DistiLLM, bảng 1](https://arxiv.org/pdf/2405.07920) | Giữ retriever test ColBERTv2 và student monoELECTRA-base, đổi pool distill BM25 sang ColBERTv2 làm nDCG@10 TREC DL20 tăng 0,683 → 0,770. | Đo giao giữa S1 top 20 và shortlist thực tế của student trên train trước khi đầu tư chấm thêm. |
| [PILE, EMNLP Industry 2022](https://aclanthology.org/2022.emnlp-industry.60.pdf) | PNR đạt 3,11 ở base, 3,16 khi trung bình teacher, 3,18 với PILE. | Khi thật sự cần ensemble, dùng nhãn để học độ tin cậy theo nguồn. S1 đã chọn pool nên đồng thuận giữa S1 và 8B chịu thiên lệch chọn mẫu. |
| [Qwen3-VL Embedding và Reranker, bảng 5](https://arxiv.org/pdf/2601.04720) | MMEB-v2, cột Retrieval Image đạt 78,2 ở reranker 8B và 74,0 ở 2B. | Có cơ sở thử truyền tín hiệu xuống 2B. Khoảng cách benchmark này không dự báo mức tăng trên CIR. |

## 3. Kiểm tra dữ liệu đã gộp

[Dữ liệu Kaggle v2](https://www.kaggle.com/datasets/thngtrnnhquc/cir-v8-teacher-s1-rerank8b-9601/versions/2) gồm 4.801 + 4.800 + 2.040 query. Tệp teacher-v8-s1-rerank8b-11641.bin là ZIP, SHA-256 `3ef7a4694aba90f04bf45be11fc23bf262a6ee4c370a1bf674e554892082d95f`. Dùng reranked_top20.jsonl. Đối chiếu với queries_train.json của cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train, nhãn ignore V8 và lịch ba epoch.

- Cả 11.641 query thuộc lịch train mở rộng. ID, thứ tự ảnh tham chiếu và câu sửa đổi khớp. Có 603 query có danh sách dương hoặc âm trong file teacher khác bản train, kể cả ảnh ngoài top 20. Ghép bằng (query_id, image_id), lấy nhãn từ bản train. Không chép ngược nhãn từ file teacher.
- Trừ các ID bị ignore theo quy tắc bảo toàn đích gốc của [V8](../../kaggle/lora_v10_plan.py) (hàm `weighted_row`, nay nằm trong mã V10), 232.820 lượt ứng viên chia thành 10.387 P, 9.293 N, 213.027 U và 113 lượt bị bỏ qua. U chiếm 91,50%. 5.947 query có U đứng đầu theo 8B. 3.162 query không có P đã biết trong top 20.
- Đếm trên mọi tổ hợp P × N trong pool của 4.414 query. Đây là mức bất đồng với tập nhãn train gồm cả nhãn yếu, tính theo cặp. Một query có nhiều cặp đóng góp nhiều lần. Không suy ra độ chính xác trên U từ các tỷ lệ này.

| Điều kiện | Cặp xếp ngược / tổng | Bất đồng |
|---|---:|---:|
| S1 | 2.458 / 9.219 | 26,66% |
| 8B | 1.798 / 9.219 | 19,50% |
| S1 và 8B cùng thứ tự | 956 / 6.875 | 13,91% |
| 8B, chênh logit tuyệt đối ≤ 0,5 | 963 / 2.273 | 42,37% |
| 8B, chênh > 1 | 403 / 5.388 | 7,48% |
| 8B, chênh > 2 | 106 / 3.300 | 3,21% |
| 8B, chênh > 3 | 24 / 1.944 | 1,23% |

Khi hai model bất đồng, 8B khớp nhãn 1.502/2.344 lần (64,08%). Với chênh > 2, nếu S1 đồng ý, tỷ lệ đảo là 82/3.029, nếu S1 bất đồng là 24/271. Có thể thử giảm trọng số khi bất đồng. Ép đồng thuận tuyệt đối sẽ mất cả 247 cặp trong số 271 mà 8B khớp nhãn.

## 4. Bộ lọc đề xuất và độ phủ

Gọi p là rerank_score, z = log(p / (1 − p)) sau khi chặn p vào [10⁻⁶, 1 − 10⁻⁶]. Dùng hạng 8B trên đủ 20 ứng viên trước khi bỏ các ảnh đã gán nhãn. Chọn i, j đều U và pᵢ ≥ 0,30, zᵢ − zⱼ > 2. Ngưỡng điểm đầu giúp tránh việc cả hai điểm đều rất thấp. Các ngưỡng là điểm xuất phát thăm dò trên train.

| Cách chọn theo hạng 8B | Query có cặp U–U | Số cặp U–U | Đảo trên cặp P/N khi che nhãn để chọn |
|---|---:|---:|---:|
| Hạng 1–5 so với 6–15, mọi nguồn | 4.798 | 53.793 | 51 / 1.626 |
| Cùng điều kiện, trừ MERIT | 4.435 | 50.596 | 46 / 1.600 |
| Hạng 1 so với 2–5, trừ MERIT | 459 | 868 | 11 / 617 |

Cả 459 query hàng cuối đã thuộc 4.435 query hàng trước. Tổng cộng **51.464 cặp tiềm năng trên 4.435 query** trước giới hạn số cặp. Ưu tiên một cặp tranh hạng 1 nếu có. Các query còn lại tập trung vào thay đổi ở đầu danh sách. Trong 4.435 query có 860 query thiếu P trong pool và 4.094 thuộc CIRR. Giới hạn số cặp theo query và báo cáo từng nguồn vì độ phủ lệch mạnh về CIRR.

**Điểm dễ hiểu nhầm** khi che nhãn để chọn cặp hạng 1–5 so với 6–15 trên mọi nguồn, có 1.575 P>N, 51 N>P, 246 P>P và 305 N>N. Như vậy 551/2.177 cặp cùng nhãn. Nếu hai ảnh đều đúng, metric không thưởng việc xếp chúng theo sở thích của teacher. Nếu cả hai đều sai, tăng điểm một ảnh có thể làm hại top 10. Con số 3,14% chỉ tính trên 1.626 cặp khác nhãn. Còn 39/1.170 query có cặp khác nhãn được chọn gặp ít nhất một lần đảo.

Cùng bộ lọc này, đích gốc bị đảo 39/1.509, đích bổ sung 12/117. Cả 12 trường hợp sau đều thuộc FashionIQ. Khác biệt giữa các nguồn và cách gán nhãn có thể giải thích một phần chênh lệch. Giữ trọng số hiện có, không tự sửa nhãn. Riêng MERIT đảo 274/867 trước lọc và 5/26 sau lọc. Mẫu sau lọc quá nhỏ để kết luận về mọi query hai ảnh.

Đánh đổi độ phủ khi chỉ đổi ngưỡng pᵢ, mọi nguồn, hạng 1–5 so với 6–15, chênh > 2.

| Ngưỡng | Query có U–U | Đảo P/N |
|---|---:|---:|
| Không áp ngưỡng | 7.310 | 78 / 1.901 |
| 0,10 | 6.789 | 74 / 1.878 |
| 0,30 | 4.798 | 51 / 1.626 |
| 0,50 | 2.652 | 25 / 1.232 |

## 5. Giải quyết mâu thuẫn và thiết kế loss

| Quan hệ | Xử lý trong lần thử chính |
|---|---|
| P và N | Giữ BCE và pairwise có trọng số của V8. Nếu 8B đảo thứ tự, ghi log để rà soát. Không tạo thêm gradient KD cho cặp này. |
| Hai P hoặc hai N | Không ép thứ tự. Mỗi ảnh vẫn mang nhãn riêng. |
| Nhãn yếu, nhãn bổ sung hoặc ảnh bị loại | Giữ quy tắc giám sát cũ. Ảnh bị loại không được tái nhập dưới dạng U. |
| U và U | Chỉ dùng cặp qua bộ lọc. Không chuyển hai đầu thành nhãn BCE. |
| P và U, U và N | Tạm bỏ toàn bộ khỏi KD ở lần thử chính. |

Có 684 query có ít nhất một bộ ba 8B xếp N > U > P. Thêm cả hai cạnh vào P > N sẽ tạo vòng. Với thiết kế trên, cạnh nhãn chỉ nối P với N. Mọi cạnh KD nằm trong U và đi theo chiều giảm nghiêm ngặt của cùng một điểm z. Vì vậy không cần thuật toán phá vòng. Điều này bảo đảm tính nhất quán của quan hệ đích. Student vẫn có thể làm giảm chất lượng trên P/N do chia sẻ tham số.

Gọi s là logit yes trừ logit no của student trước sigmoid. Với B query trong một bước, E_q là tối đa hai cặp được lấy cho query q, d = zᵢ − zⱼ. Đề xuất khởi đầu bằng hinge một phía có trọng số.

```text
w_ij = min(1, d / 4)
L_UU(q) = sum_{(i,j) in E_q} w_ij * max(0, m - (s_i - s_j)) / max(1, |E_q|)
L = L_V8 + mu * sum_q L_UU(q) / B
m = 0.5, mu = 0.1
```

Giữ nguyên cách tính loss có nhãn (`terms` trong `lora_v7_train.py`, đã gỡ) và hệ số ranking của V8. Chỉ tính gradient KD khi student chưa đạt biên nhỏ. Chẳng hạn teacher cách nhau 5 logit, student cách nhau 0,8 theo đúng chiều thì loss KD bằng 0. Trọng số w giới hạn ảnh hưởng của chênh lệch rất lớn. Đây là phương án tự thiết kế, các giá trị khởi đầu cần được kiểm tra trên validation.

- Mỗi lượt lấy tối đa một cặp hạng 1 so với 2–5 nếu có, sau đó lấy cặp hạng 1–5 so với 6–15 cho đủ ngân sách. Lấy không hoàn lại trong lượt, đổi cặp theo epoch với seed cố định. Tái dùng logit của ảnh xuất hiện nhiều lần. Ghi số query và số cặp còn gradient theo nguồn.
- Hạn chế chính là nếu cộng cùng hằng số vào mọi s của U, loss không đổi. Ví dụ hai U đều nằm trên một P và đúng thứ tự với nhau thì loss không tự kéo chúng xuống. Do đó cần đo P bị U đẩy khỏi top 1, 5, 10. Nếu đây là lỗi còn lại, thử riêng U > N với N đã xác minh và P gốc > U có bằng chứng mạnh. Hai chiều này kết hợp với U > U và P > N vẫn không tạo vòng. Chỉ thêm từng cạnh có căn cứ, tránh áp đặt vị trí cho toàn bộ U.
- Nếu sau này cho phép cả N > U và U > P, giữ cạnh nhãn trước, xét quan hệ teacher theo độ tin cậy đã kiểm tra. Bỏ cạnh nếu có đường ngược, từ chối nhóm đồng mức đang tranh chấp. Đồ thị hết vòng vẫn có thể chứa nhiều cạnh sai cùng chiều.

Theo [ADR 0015](../decisions/0015-offline-labeling-approval.md), teacher lớn chỉ tạo tín hiệu nhãn ngoại tuyến. Giữ nguyên cờ dữ liệu thô, tạo bảng quan hệ train riêng qua guard và lưu nguồn từng cặp trước khi dùng. Không dùng PinPoint để sinh nhãn, chọn checkpoint hay dò ngưỡng. Pipeline cuối giữ giới hạn 4B, không đưa S1 7B hoặc reranker 8B vào inference.

## Kế hoạch V9-B

**Quyết định chính.** Khởi tạo một LoRA rank 32 mới trên Qwen3-VL-Reranker-2B gốc. Dùng lịch 3 epoch của snapshot 31.586 query. Giữ trọng số positive và BCE âm. Riêng FashionIQ, tăng trọng số pairwise của cặp đích gốc với âm đã lọc từ 0,30 lên 0,50. Học thêm quan hệ U–U bằng hinge một phía.

### 1. Trọng số trong dữ liệu hiện tại

Nguồn đối chiếu là [weighted_row](../../kaggle/lora_v10_plan.py), `terms` và `objective` của V7 (đã gỡ), [bộ lọc nhãn FashionIQ](../../scripts/prepare_fashioniq_train.py) và ba lịch trong [sampling](../../data/cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train/sampling). File YAML V8 cũ trỏ tới snapshot 380 FashionIQ. Khi triển khai, đọc snapshot mở rộng và kiểm tra hash lịch, không tái tạo bằng cấu hình cũ.

| Nguồn | Lượt query epoch 1 | Có âm | Số ảnh âm theo query cộng dồn | BCE âm | Rank với GT | Rank với dương bổ sung |
|---|---:|---:|---:|---:|---:|---:|
| CIRR | 4.680 | 4.677 | 18.029 | 1,00 | 1,00 | 1,00 |
| MERIT | 1.737 | 1.634 | 5.394 | 1,00 | 1,00 | 1,00 |
| FashionIQ | 500 | 251 | 571 | 0,30 | **0,50** | 0,30 |
| M-FashionIQ | 470 | 470 | 1.880 | 0,20 | 0,20 | 0,20 |
| LaSCo | 104 | 93 | 314 | 0,30 | 0,30 | 0,30 |
| CIRCO | 69 | 69 | 216 | 0,30 | 0,30 | — |
| OACIRR Fashion | 220 | 220 | 1.980 | 0,50 | 0,50 | 0,50 |
| Tổng | 7.780 | 7.414 | 28.384 | | | |

Các hệ số rank là giá trị tuyệt đối trước hệ số toàn cục 0,30. V8 dùng chung một hệ số cho âm BCE lẫn rank. V9-B cần tách hệ số theo loại cặp. Riêng thay một giá trị negative_weight trong YAML sẽ không thực hiện đúng đề xuất.

#### Positive

Giữ tổng trọng số dương bằng 1 cho mỗi query. G là tập đích gốc, X là tập dương bổ sung sau lọc, m = |X|. Dùng G từ target_hard của lịch, được dựng từ original_positive_ids với OACIRR Fashion.

- Khi m = 0, chia đều 1 cho G.
- Với dương bổ sung Qwen32B hoặc OACIRR đã rà, dùng M = 0,6m/(m+2). Chia đều 1−M cho G và M cho X.
- Với LaSCo provisional có m > 0, dùng M = 0,30. Giữ quy tắc ignore của V8.
- Cùng hệ số dương aᵢ áp dụng cho BCE và rank. Không xếp hạng nội bộ các ảnh đúng.

| m | Tổng GT | Tổng X | Mỗi X |
|---:|---:|---:|---:|
| 0 | 1,00 | 0 | — |
| 1 | 0,80 | 0,20 | 0,20 |
| 3 | 0,64 | 0,36 | 0,12 |
| 4 | 0,60 | 0,40 | 0,10 |
| 8 | 0,52 | 0,48 | 0,06 |

Trong epoch 1, có 8.374 dương bổ sung trên 17.990 ảnh dương theo lượt. Sau chuẩn hóa chúng chỉ nhận 800,41/7.780 = 10,29% tổng hệ số dương. Riêng FashionIQ có 1.461 dương bổ sung trên 1.961 lượt dương, chiếm 136,03/500 = 27,21% tổng hệ số. Hạ đồng loạt rho sẽ làm yếu tín hiệu nhiều đích vốn đã được giảm trọng số.

#### Negative và lý do tách hệ số

FashionIQ có 571 âm trên 251 query, tạo 1.591 so sánh P–N mỗi epoch. V8 lấy trung bình theo số âm trong query rồi mới lấy trung bình batch. Vì vậy tổng hệ số âm FashionIQ là 251 × 0,30 = 75,30, chỉ chiếm 1,13% trong 6.638,90 đơn vị hệ số âm của epoch 1. Đây là tỷ trọng hệ số trước loss, chưa đo độ lớn gradient.

Để so sánh công bằng, lấy các query FashionIQ mà top 20 teacher có ít nhất một G, một X và một N. Với mỗi query, tính riêng tỷ lệ 8B xếp ngược G–N và X–N trên cùng các N, rồi trung bình đều theo query. Trên 107 query thỏa điều kiện, tỷ lệ là 10,78% và 20,16%. Chênh lệch 9,38 điểm phần trăm, khoảng bootstrap ghép theo query 95% từ 3,46 đến 15,40 điểm, 10.000 mẫu, seed 42. Trong 107 query có 33 trường hợp X bất đồng nhiều hơn, 13 ít hơn và 61 bằng nhau. Đây là mức bất đồng với teacher trên tập đã qua chọn mẫu. Nó không xác định ai sai và không hiệu chuẩn được trọng số tối ưu.

Với 251 query FashionIQ có âm, tổng aᵢ của GT là 187,07 và của dương bổ sung là 63,93. Hệ số rank mới cộng dồn là 0,5 × 187,07 + 0,3 × 63,93 ≈ 112,71. Tăng 49,7% riêng FashionIQ, đưa tỷ trọng rank từ 1,13% lên 1,69%. Chỉ tăng lực phân biệt đích gốc với âm. Giữ BCE ở 0,30 vì đây vẫn là nhãn Qwen32B đã lọc, và việc thay đổi mức điểm tuyệt đối còn có thể ảnh hưởng fusion. M-FashionIQ có nguồn âm khác, giữ 0,20. Chưa oversample FashionIQ hay tăng đồng loạt hệ số âm.

### 2. Loss cần triển khai

s là logit yes trừ no trước sigmoid. sp(x) = log(1 + exp(x)). B là số query thực trong bước tối ưu, c = 7.780 / 7.414 ≈ 1,04937. b là trọng số âm BCE của nguồn. rᵢ là hệ số rank theo bảng trên, phụ thuộc nguồn và i có phải GT hay không.

```text
Pq = sum_i a_i * sp(-s_i)                              i in G ∪ X
Nq = b * mean_j sp(s_j)                                j in N
Rq = mean_j sum_i a_i * r_i * sp(s_j - s_i)           j in N, i in G ∪ X
Kq = mean_(i,j) w_ij * relu(0.5 - (s_i - s_j))        (i,j) in E_q
L  = sum_q [0.5 * (Pq + c*Nq) + 0.30*c*Rq + mu(t)*Kq] / B
```

Nq và Rq bằng 0 khi thiếu N. Kq bằng 0 khi E_q rỗng. Không dùng b lần thứ hai trong Rq. Không nhân c vào KD. Tái dùng logit của cùng query và ảnh trong một lượt. Dùng FP32 cho loss. Nhóm nhỏ vẫn chia theo B thực của cả bước, giữ nguyên quan hệ trong mỗi query khi chia nhỏ batch.

**Ví dụ kiểm thử** với một GT, ba X và hai N của FashionIQ, trọng số dương là 0,64 và 3 × 0,12. Tổng hệ số trong Rq là 0,64 × 0,50 + 0,36 × 0,30 = 0,428. Nếu mọi logit đều bằng 0, Pq = ln 2, Nq = 0,30 ln 2, Rq = 0,428 ln 2. Khi rᵢ = b và mu = 0, loss và gradient theo logit phải khớp V8 trên cùng batch.

### 3. Distillation

1. Dùng điểm S1 và rerank 8B đã có. S1 chọn pool, 8B cung cấp thứ tự pointwise. Dùng query_id và image_id để ghép, kiểm tra thứ tự tham chiếu, câu sửa đổi, ID ảnh, đường dẫn, ảnh trùng pixel và cờ nguồn. 603 query có danh sách nhãn khác giữa teacher và train. Tập nhãn có thẩm quyền là snapshot train mới.
2. Lập U bằng cách loại P, N, ignore, tham chiếu và các alias cần loại. Không đưa U vào BCE. Cấm KD trên P–N, P–U, U–N, P–P, N–N. Giữ supervised MERIT, tắt KD MERIT. Giữ cờ dữ liệu teacher thô, xuất bảng quan hệ riêng sau khi kiểm tra nguồn theo [ADR 0015](../decisions/0015-offline-labeling-approval.md).
3. Giữ thứ hạng 8B ban đầu trên 20 ảnh. Với p là rerank_score chặn vào [10⁻⁶, 1−10⁻⁶], z = logit(p), yêu cầu pᵢ ≥ 0,30 và d = zᵢ − zⱼ > 2. Lấy một cặp hạng 1 so với 2–5 nếu có. Lấy thêm cặp hạng 1–5 so với 6–15 đến tối đa hai cặp mỗi lượt. Lấy không hoàn lại, thứ tự xác định bằng seed 42, epoch và query_id. Tránh lặp cùng cặp qua các epoch khi còn lựa chọn khác.
4. Dùng wᵢⱼ = min(1, d/4). Đề xuất mu(t) = 0,10 × min(1, t/44) với t tính từ bước 1. Sau warmup giữ 0,10. Không bỏ KD cả epoch đầu vì nhiều query CIRR một đích chỉ xuất hiện một lần. Khi student đã hơn đối thủ ít nhất 0,5 logit, cặp đó không còn gradient KD.

| Epoch | Lượt query | Lượt có KD | Lượt cặp KD sau giới hạn | Bước lưu |
|---|---:|---:|---:|---:|
| 1 | 7.780 | 1.664 | 3.249 | 487 |
| 2 | 7.780 | 1.761 | 3.425 | 974 |
| 3 | 7.780 | 1.692 | 3.308 | 1.461 |
| Tổng | 23.340 | 5.117 | 9.982 | |

Dự toán theo ID, trước khi xác minh đầy đủ ảnh và alias. Có 51.464 quan hệ tiềm năng trên 4.435 query phân biệt. Sau giới hạn, CIRR chiếm 7.993/9.982 lượt cặp KD, FashionIQ 747/9.982. Một quan hệ có thể được lấy lại nếu query xuất hiện ở nhiều epoch. Tỷ lệ lượt query có KD là 21,92%. Ghi cả số cặp còn vi phạm margin và độ lớn gradient để biết KD có thực sự tác động.

### 4. Lịch vận hành

- **Trước khi train.** Dùng snapshot cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train. Chạy DatasetSplitGuard trên các nguồn, kiểm tra ảnh với tập eval, không dùng PinPoint. Chốt hash lịch và bảng quan hệ. Đối chiếu top 50 của retriever thực tế trên train với các cặp đã chọn. Kiểm tra mù một mẫu 240 cặp U–U, tách cả hai đúng, cả hai sai, có ưu tiên rõ và chưa kết luận. Báo mức đồng thuận theo nguồn. Nếu thiếu ảnh, báo lại độ phủ sau lọc trước khi chạy GPU.
- **Khởi tạo.** Đóng băng encoder và trọng số gốc, chỉ train một adapter mới ở q/k/v/o và gate/up/down của decoder, rank 32, alpha 64, dropout 0,05. Không nạp adapter, optimizer hay scheduler V8. Dự kiến 34.865.152 tham số train, 3.571.807.232 tổng, kiểm tra bằng auditor. Không cho phép fallback.
- **Tối ưu.** AdamW, LR đỉnh 5e−5, betas (0,9, 0,999), weight decay 0,01, clip 1,0, batch 16 query, BF16, seed 42, warmup 44 bước rồi cosine liên tục tới bước 1.461. Lịch 13.780 query phân biệt từ 31.586 query khả dụng. Không gọi đây là ba lượt đi qua toàn bộ manifest.
- **Kiểm tra chi phí.** Ba epoch có 139.097 lượt query–ảnh có nhãn, thêm tối đa 19.687 lượt ảnh U theo cận trên từ danh sách đủ điều kiện. Đo token sau padding và thời gian 50 bước đầu, kiểm tra query lớn nhất. Nếu thiếu VRAM, chia nhỏ theo query và giữ batch hiệu dụng. Lưu trạng thái khôi phục mỗi 200 bước cùng optimizer, scheduler, RNG, hash. Chỉ resume cùng phiên bản V9-B. Nếu thiếu giờ, tách chấm checkpoint sang phiên riêng.
- **Theo dõi.** Tách BCE dương gốc, dương bổ sung, BCE âm, rank G–N, rank X–N, hinge KD, tỷ lệ đảo, tỷ lệ cặp còn gradient theo nguồn. Ghi thời gian, RAM, VRAM, số lượt query, số ảnh và số lần khôi phục.

### 5. Chọn checkpoint và kiểm chứng

Chấm đủ ba epoch trên cùng Visual 1.212, gallery 32.334 ảnh, shortlist 50 cố định và fusion 0,8. Chọn theo Overall sau fusion, hòa thì mAP@10, Recall@10 rồi epoch sớm hơn. Đo cả trước fusion, tất cả K, NegRecall@10 khi có nhãn, nhóm nhiều đích 613, i-CIR 152, MERIT hai ảnh 110 và FashionIQ 120. FashionIQ validation không có âm tường minh nên không kết luận bằng NegRecall ở nhóm này.

Mốc V8 trên cùng shortlist là Overall toàn bộ 0,545551. FashionIQ đạt mAP@10 0,471112 ở Stage 1, 0,427687 với reranker và 0,489236 sau fusion. Xem reranker có thu hẹp khoảng cách với Stage 1, đồng thời kiểm tra Overall và Recall nhiều đích. Nếu Recall@50 thay đổi trên cùng 50 ID, kiểm tra quy trình chấm.

| Ưu tiên | Cấu hình | Câu hỏi |
|---|---|---|
| 1 | V9-B theo kế hoạch này | Kết quả tổng hợp có đáng giữ so với V8 lịch sử? |
| 2 | Cùng V9-B, đặt mu = 0, giữ rank GT FashionIQ = 0,50 | KD có giá trị gia tăng trên cùng loss có nhãn? |
| 3 | Cùng V9-B và KD, trả rank GT FashionIQ về 0,30 | Việc tăng hệ số rank GT có ích khi đã có KD? |
| 4 | Không KD và rank GT FashionIQ = 0,30 | Hoàn tất so sánh 2 × 2 để xem hai thay đổi có tương tác? |

Giữ cùng lịch query, khởi tạo, seed và cách chọn epoch. Dùng bộ sinh ngẫu nhiên riêng cho lấy cặp KD. Báo chênh lệch ghép cặp theo query và lặp seed nếu sát nhau. V8 cũ dùng manifest và tập chọn epoch khác, nên chỉ là mốc tham khảo. Không suy ra tác dụng riêng của một thay đổi từ lần chạy đầu tiên.

## Phụ lục — kiểm tra lại các số chính

Chạy Python từ thư mục gốc dự án với các tệp cục bộ đã nêu. Mã chỉ đọc dữ liệu. Các dòng rest gộp mọi nguồn trừ MERIT. Chạy kiểm tra này không tạo dữ liệu train.

```python
import json, math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
base = Path("data/cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train")
archive = Path("outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2/teacher-v8-s1-rerank8b-11641.bin")
def read_json(path):
    return json.loads(path.read_bytes())
train = {row["query_id"]: row for row in read_json(base / "queries_train.json")}
with ZipFile(archive) as z:
    teacher = {row["query_id"]:row for row in map(json.loads,z.open("reranked_top20.jsonl"))}
def logit(p):
    return math.log(max(p,1e-6)/max(1-p,1e-6))
counts=defaultdict(Counter)

ignore=read_json(Path("artifacts/kaggle/cir-reranker-lora/v8/labels.json"))["ignore"]
for q,t in teacher.items():
    r=train[q]
    src=r["source"]
    assert r["reference_ids"]==t["reference_ids"] and r["modification_text"]==t["modification_text"]
    c={v["image_id"]:v for v in t["candidates"]}
    p=set(r['positive_ids'])
    n=set(r['hard_negative_ids'])
    anchor=set(r['original_positive_ids'] if src=='OACIRR Fashion' else r["target_hard"])
    assert not p & n and anchor <= p
    bad=set(ignore.get(q,[]))-anchor
    u=c.keys()-p-n-bad
    p=(p & c.keys())-bad
    n=(n & c.keys())-bad
    assert all(0<=v["rerank_score"]<=1 for v in c.values())
    def z(i):
        return logit(c[i]['rerank_score'])
    def rank(i):
        return c[i]['rerank_rank']
    def qualifies(i,j):
        return rank(i)<=5 and 6<=rank(j)<=15 and z(i)-z(j)>2
    def keep(i,j):
        return qualifies(i,j) and c[i]['rerank_score']>=.3
    def head(i,j):
        return rank(i)==1 and 2<=rank(j)<=5 and z(i)-z(j)>2 and c[i]["rerank_score"]>=.3
    b=counts["total"]
    b.update(P=len(p),N=len(n),U=len(u),ignored=len(bad & c.keys()))
    b.update(cycle=int(any(z(j)>z(x)>z(i) for i in p for j in n for x in u)))
    for i in p:
        for j in n:
            diff=z(i)-z(j)
            s=c[i]["s1_score"]-c[j]["s1_score"]
            b.update(pairs=1,rev=int(diff<0),s1rev=int(s<0),agree=int(s*diff>0),
                     both=int(s<0 and diff<0),gap=int(abs(diff)>2),bad=int(diff< -2))
    for name,pick in (("cross",keep),("head",head)):
        edges=[(i,j) for i in u if rank(i)<=5 for j in u if pick(i,j)]
        known=[(i,j) for i in p|n if rank(i)<=5 for j in p|n if pick(i,j)]
        for group in ("all", "MERIT" if src=="MERIT" else "rest"):
            k=counts[name+" "+group]
            k.update(queries=int(bool(edges)),edges=len(edges))
            for i,j in known:
                k[("P" if i in p else "N")+("P" if j in p else "N")]+=1
for key,value in counts.items():
    print(key,dict(value))
```
