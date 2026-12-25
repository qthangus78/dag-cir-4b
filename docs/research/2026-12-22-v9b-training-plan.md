# V9-B · Kế hoạch train LoRA mới với ranking distillation

22/12/2026 · Kế hoạch cho lần chạy đầu tiên. Các thống kê dưới đây tính từ manifest, lịch train và điểm teacher có sẵn. Chưa chạy V9-B. Xem [nghiên cứu và mã kiểm tra teacher](2026-12-22-reranker-lora-v9.md).

**Quyết định chính.** Khởi tạo một LoRA rank 32 mới trên Qwen3-VL-Reranker-2B gốc. Dùng lịch 3 epoch của snapshot 31.586 query. Giữ trọng số positive và BCE âm. Riêng FashionIQ, tăng trọng số pairwise của cặp đích gốc với âm đã lọc từ 0,30 lên 0,50. Học thêm quan hệ U–U bằng hinge một phía. Nếu chỉ có một phiên GPU, chạy cấu hình này.

## 1. Trọng số trong dữ liệu hiện tại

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

### Positive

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

### Negative và lý do tách hệ số

FashionIQ có 571 âm trên 251 query, tạo 1.591 so sánh P–N mỗi epoch. V8 lấy trung bình theo số âm trong query rồi mới lấy trung bình batch. Vì vậy tổng hệ số âm FashionIQ là 251 × 0,30 = 75,30, chỉ chiếm 1,13% trong 6.638,90 đơn vị hệ số âm của epoch 1. Đây là tỷ trọng hệ số trước loss, chưa đo độ lớn gradient.

Để so sánh công bằng, lấy các query FashionIQ mà top 20 teacher có ít nhất một G, một X và một N. Với mỗi query, tính riêng tỷ lệ 8B xếp ngược G–N và X–N trên cùng các N, rồi trung bình đều theo query. Trên 107 query thỏa điều kiện, tỷ lệ là 10,78% và 20,16%. Chênh lệch 9,38 điểm phần trăm, khoảng bootstrap ghép theo query 95% từ 3,46 đến 15,40 điểm, 10.000 mẫu, seed 42. Trong 107 query có 33 trường hợp X bất đồng nhiều hơn, 13 ít hơn và 61 bằng nhau. Đây là mức bất đồng với teacher trên tập đã qua chọn mẫu. Nó không xác định ai sai và không hiệu chuẩn được trọng số tối ưu.

Với 251 query FashionIQ có âm, tổng aᵢ của GT là 187,07 và của dương bổ sung là 63,93. Hệ số rank mới cộng dồn là 0,5 × 187,07 + 0,3 × 63,93 ≈ 112,71. Tăng 49,7% riêng FashionIQ, đưa tỷ trọng rank từ 1,13% lên 1,69%. Chỉ tăng lực phân biệt đích gốc với âm. Giữ BCE ở 0,30 vì đây vẫn là nhãn Qwen32B đã lọc, và việc thay đổi mức điểm tuyệt đối còn có thể ảnh hưởng fusion. M-FashionIQ có nguồn âm khác, giữ 0,20. Chưa oversample FashionIQ hay tăng đồng loạt hệ số âm.

## 2. Loss cần triển khai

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

## 3. Distillation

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

## 4. Lịch vận hành

- **Trước khi train.** Dùng snapshot cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train. Chạy DatasetSplitGuard trên các nguồn, kiểm tra ảnh với tập eval, không dùng PinPoint. Chốt hash lịch và bảng quan hệ. Đối chiếu top 50 của retriever thực tế trên train với các cặp đã chọn. Kiểm tra mù một mẫu 240 cặp U–U, tách cả hai đúng, cả hai sai, có ưu tiên rõ và chưa kết luận. Báo mức đồng thuận theo nguồn. Nếu thiếu ảnh, báo lại độ phủ sau lọc trước khi chạy GPU.
- **Khởi tạo.** Đóng băng encoder và trọng số gốc, chỉ train một adapter mới ở q/k/v/o và gate/up/down của decoder, rank 32, alpha 64, dropout 0,05. Không nạp adapter, optimizer hay scheduler V8. Dự kiến 34.865.152 tham số train, 3.571.807.232 tổng, kiểm tra bằng auditor. Không cho phép fallback.
- **Tối ưu.** AdamW, LR đỉnh 5e−5, betas (0,9, 0,999), weight decay 0,01, clip 1,0, batch 16 query, BF16, seed 42, warmup 44 bước rồi cosine liên tục tới bước 1.461. Lịch 13.780 query phân biệt từ 31.586 query khả dụng. Không gọi đây là ba lượt đi qua toàn bộ manifest.
- **Kiểm tra chi phí.** Ba epoch có 139.097 lượt query–ảnh có nhãn, thêm tối đa 19.687 lượt ảnh U theo cận trên từ danh sách đủ điều kiện. Đo token sau padding và thời gian 50 bước đầu, kiểm tra query lớn nhất. Nếu thiếu VRAM, chia nhỏ theo query và giữ batch hiệu dụng. Lưu trạng thái khôi phục mỗi 200 bước cùng optimizer, scheduler, RNG, hash. Chỉ resume cùng phiên bản V9-B. Nếu thiếu giờ, tách chấm checkpoint sang phiên riêng.
- **Theo dõi.** Tách BCE dương gốc, dương bổ sung, BCE âm, rank G–N, rank X–N, hinge KD, tỷ lệ đảo, tỷ lệ cặp còn gradient theo nguồn. Ghi thời gian, RAM, VRAM, số lượt query, số ảnh và số lần khôi phục.

## 5. Chọn checkpoint và kiểm chứng

Chấm đủ ba epoch trên cùng Visual 1.212, gallery 32.334 ảnh, shortlist 50 cố định và fusion 0,8. Chọn theo Overall sau fusion, hòa thì mAP@10, Recall@10 rồi epoch sớm hơn. Đo cả trước fusion, tất cả K, NegRecall@10 khi có nhãn, nhóm nhiều đích 613, i-CIR 152, MERIT hai ảnh 110 và FashionIQ 120. FashionIQ validation không có âm tường minh nên không kết luận bằng NegRecall ở nhóm này.

Mốc V8 trên cùng shortlist là Overall toàn bộ 0,545551. FashionIQ đạt mAP@10 0,471112 ở Stage 1, 0,427687 với reranker và 0,489236 sau fusion. Xem reranker có thu hẹp khoảng cách với Stage 1, đồng thời kiểm tra Overall và Recall nhiều đích. Nếu Recall@50 thay đổi trên cùng 50 ID, kiểm tra quy trình chấm.

| Ưu tiên | Cấu hình | Câu hỏi |
|---|---|---|
| 1 | V9-B theo kế hoạch này | Kết quả tổng hợp có đáng giữ so với V8 lịch sử? |
| 2 | Cùng V9-B, đặt mu = 0, giữ rank GT FashionIQ = 0,50 | KD có giá trị gia tăng trên cùng loss có nhãn? |
| 3 | Cùng V9-B và KD, trả rank GT FashionIQ về 0,30 | Việc tăng hệ số rank GT có ích khi đã có KD? |
| 4 | Không KD và rank GT FashionIQ = 0,30 | Hoàn tất so sánh 2 × 2 để xem hai thay đổi có tương tác? |

Giữ cùng lịch query, khởi tạo, seed và cách chọn epoch. Dùng bộ sinh ngẫu nhiên riêng cho lấy cặp KD. Báo chênh lệch ghép cặp theo query và lặp seed nếu sát nhau. V8 cũ dùng manifest và tập chọn epoch khác, nên chỉ là mốc tham khảo. Không suy ra tác dụng riêng của một thay đổi từ lần chạy đầu tiên.
