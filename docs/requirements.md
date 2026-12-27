# Đặc tả yêu cầu — CS419 Final Project: Composed Image Retrieval

| | |
| :--- | :--- |
| **Môn học** | CS419 — Introduction to Information Retrieval (24APCS, Fall 2026) |
| **Giảng viên** | Trung-Nghia Le, Vinh-Tiep Nguyen |
| **Trợ giảng** | Thien-Phuc Tran, Minh-Quan Ho-Le |
| **Nguồn gốc** | [reference/CS419-Project-Description.pdf](reference/CS419-Project-Description.pdf) (13 slide), [Codabench](https://www.codabench.org/competitions/18798/) |
| **Cập nhật lần cuối** | 06/12/2026 |

> **Cách đọc tài liệu này.** Mọi yêu cầu đều có mã (`FR-`, `DR-`, `CR-`, ...) để dẫn chiếu từ code, PR và báo cáo. Từ khóa **PHẢI / KHÔNG ĐƯỢC / NÊN / CÓ THỂ** dùng theo nghĩa của [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119) (MUST / MUST NOT / SHOULD / MAY). Cột **Nguồn** ghi số slide trong PDF. Những gì đề **không** nói rõ được gom ở [§11 Câu hỏi mở](#11-câu-hỏi-mở-cần-hỏi-ta) và **không** được coi là yêu cầu.

---

## 1. Bối cảnh

**Composed Image Retrieval (CIR):** tìm ảnh đích trong một kho ảnh (*corpus*) dựa trên **ảnh tham chiếu + câu văn bản mô tả thay đổi**. Ví dụ: ảnh một chiếc váy + *"I want the dress to be black and more professional"* → ảnh chiếc váy đen công sở. Khung tổng quát gồm: trích xuất đặc trưng → hợp nhất ảnh–văn bản → so khớp với ảnh đích (metric learning, negative mining, re-ranking, ...) (Slide 2, theo *A Comprehensive Survey on Composed Image Retrieval*, Song et al., 2025).

**PinPoint** (Mahadev et al., 2026) là benchmark dùng làm **private test** (Slide 3–4):

| Thống kê | Giá trị |
| :--- | ---: |
| Số truy vấn gốc | 7,635 |
| Số ảnh trong corpus | 109,601 |
| Số ảnh đúng (positive) trung bình / truy vấn | 9.1 |
| Số ảnh sai tường minh (explicit negative) trung bình / truy vấn | 32.8 |
| Tỉ lệ truy vấn nhiều ảnh tham chiếu | 13.4% |
| Số câu diễn đạt lại (paraphrase) / truy vấn | 6 |
| Tỉ lệ truy vấn dạng câu hỏi | 16.7% |
| Số nhóm domain | 23 |
| Chú thích nhân khẩu học | Monk Skin Tones |

Số liệu trong bảng theo slide môn học. [Bản PinPoint dùng trên Kaggle](experiments/2026-12-15-pinpoint-holistic-head.md) tại `059d6e4` có 109.600 ID gallery. Lượt ngày 15/12 lập index cho 109.598 ảnh vì hai ảnh trả HTTP 403.

Hệ quả trực tiếp cho thiết kế: hệ thống phải nhận **1..N ảnh tham chiếu**, chịu được **câu hỏi / paraphrase**, xếp được **nhiều ảnh đúng** lên đầu và tránh **hard negative**.

---

## 2. Yêu cầu chức năng (Functional Requirements)

| Mã | Yêu cầu | Nguồn |
| :--- | :--- | :---: |
| **FR-01** | Đầu vào của một truy vấn là **một hoặc nhiều** ảnh tham chiếu và **một** câu truy vấn văn bản. | 5 |
| **FR-02** | Đầu ra là danh sách **K** ID ảnh ứng viên, với **1 ≤ K ≤ 50**. | 5 |
| **FR-03** | Danh sách PHẢI được **sắp xếp giảm dần theo độ ưu tiên** (ảnh phù hợp nhất đứng đầu). | 5 |
| **FR-04** | Ảnh trả về PHẢI thỏa **đồng thời** câu truy vấn văn bản và ảnh tham chiếu. | 5 |

---

## 3. Yêu cầu dữ liệu (Data Requirements)

| Mã | Yêu cầu | Nguồn |
| :--- | :--- | :---: |
| **DR-01** | Dùng **CIRR** cho **train** và **public test**. | 5 |
| **DR-02** | **PinPoint** là **private test**. Nhóm **KHÔNG ĐƯỢC train** (kể cả fine-tune) mô hình trên PinPoint. | 5 |
| **DR-03** | CÓ THỂ dùng dataset bên thứ ba **công khai** và có **license phù hợp** cho phát triển mô hình. | 5 |
| **DR-04** | Mọi dataset ngoài dùng để **train hoặc fine-tune mô hình cuối** PHẢI được **khai báo tường minh** trong báo cáo cuối. | 5 |
| **DR-05** | Nhóm tự chịu trách nhiệm kiểm tra license / điều khoản của mọi dataset cho phép dùng cho **nghiên cứu học thuật**. | 5 |

---

## 4. Ràng buộc hệ thống (Constraint Requirements)

| Mã | Yêu cầu | Nguồn |
| :--- | :--- | :---: |
| **CR-01** | CHỈ dùng mô hình **công khai, open-source và open-weight**, có license phù hợp. | 6 |
| **CR-02** | **Cấm** mọi việc gọi API của dịch vụ AI độc quyền (proprietary). | 6 |
| **CR-03** | **Tổng số tham số của tất cả mô hình neural** trong pipeline truy hồi cuối cùng **KHÔNG ĐƯỢC vượt quá 4 tỉ (4B)**. | 6 |
| **CR-04** | Mọi submission PHẢI sinh ra bởi một **hệ thống tự động (autonomous)**, chỉ dùng mô hình và thuật toán do nhóm triển khai. | 6 |
| **CR-05** | **Cấm can thiệp của con người** trong lúc inference, gồm (không giới hạn ở): sửa tay kết quả, viết prompt hay phản hồi thủ công về kết quả cho mô hình. | 6 |
| **CR-06** | Kết quả nộp lên Codabench PHẢI đến từ **chính phương pháp và mô hình mô tả trong báo cáo**. | 12 |

> **Lưu ý về baseline.** Bảng baseline ở Slide 4 có những phương pháp **không hợp lệ** theo CR-02 và CR-03. Ví dụ: `GPT-5-Text` dùng API độc quyền. Theo [team-masterplan.md](team-masterplan.md), `MMRet-MLLM-S1` có khoảng 7.57B tham số, con số này cần tự kiểm chứng. Baseline là **mốc để so sánh**, không phải cấu hình được phép dùng.

---

## 5. Đánh giá (Evaluation)

| Mã | Nội dung | Nguồn |
| :--- | :--- | :---: |
| **EV-01** | Mọi submission được chạy qua code đánh giá của ban tổ chức và trả về điểm. | 6 |
| **EV-02** | Có phản hồi điểm cho tập **train và dev** trong suốt cuộc thi. | 6 |
| **EV-03** | Điểm trên **private test** (PinPoint) **chỉ công bố sau khi cuộc thi kết thúc**. Nhóm dùng kết quả này để viết báo cáo kỹ thuật. | 6 |
| **EV-04** | Độ đo chính gồm **mAP@K** và **Recall@K** với **K ∈ {1, 5, 10, 25, 50}**, lấy trung bình trên mọi truy vấn đánh giá. | 6–7 |
| **EV-05** | Điểm tổng là trung bình điều hòa của mAP và Recall sau khi lấy trung bình có trọng số qua các K. | 7 |

**Cách tính chính thức** (Slide 7)

- `Recall@K = |{ảnh đúng trong top-K}| / |{ảnh đúng}|`
- `AP@K = Σ_{k=1..K} P@k · rel(k) / min(K, |positives|)`. Ảnh lặp chỉ được tính điểm ở lần xuất hiện đầu tiên. Truy vấn bỏ sót được 0 điểm.
- `mAP@K` là trung bình `AP@K` trên mọi truy vấn đánh giá.
- `A = Σ wK · mAP@K` và `R = Σ wK · Recall@K`, với trọng số lần lượt **30%, 20%, 20%, 15%, 15%** theo K tăng dần. Điểm tổng là `2AR / (A + R)`, bằng 0 nếu `A` hoặc `R` bằng 0.

**Baseline trên PinPoint** (Slide 4; ↓ nghĩa là càng thấp càng tốt):

| Phương pháp | mAP@10 | mAP@10 no-hn | ΔmAP (%) ↓ | NegRecall@10 ↓ | Ling. Sens. ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Meta CLIP 2 – Image Only | 0.017 | 0.030 | 77.09 | 0.164 | 0.037 |
| Meta CLIP 2 – Text Only | 0.031 | 0.033 | 4.95 | 0.018 | 0.087 |
| Meta CLIP 2 – SLERP | 0.043 | 0.065 | 48.78 | 0.084 | 0.115 |
| Meta CLIP 2 – Combined | 0.044 | 0.062 | 39.87 | 0.072 | 0.114 |
| Pic2Word | 0.046 | 0.068 | 45.63 | 0.153 | 0.106 |
| LinCIR | 0.110 | 0.135 | 23.47 | 0.141 | 0.152 |
| MagicLens-CLIP-B | 0.111 | 0.128 | 15.78 | 0.159 | 0.152 |
| MMRet-CLIP-B | 0.153 | 0.173 | 12.72 | 0.123 | 0.176 |
| MagicLens-CLIP-L | 0.155 | 0.178 | 14.41 | 0.151 | 0.182 |
| MMRet-CLIP-L | 0.178 | 0.197 | 10.89 | 0.120 | 0.188 |
| MMRet-MLLM-S2 | 0.203 | 0.239 | 18.03 | 0.151 | 0.149 |
| MMRet-MLLM-S1 | 0.224 | 0.238 | 6.38 | 0.091 | 0.162 |
| GPT-5-Text – Postmerge | 0.236 | 0.255 | 7.94 | 0.094 | 0.180 |
| GPT-5-Text – Premerge | 0.266 | 0.285 | 6.93 | 0.090 | 0.174 |
| Meta CLIP 2 – Combined + Reranking | 0.087 | 0.089 | 2.71 | 0.039 | 0.149 |
| MMRet-CLIP-L + Reranking | 0.236 | 0.244 | 3.45 | 0.074 | 0.208 |
| MagicLens-CLIP-L + Reranking | 0.231 | 0.238 | 3.14 | 0.078 | 0.201 |
| GPT-5-Text – Premerge + Reranking | 0.272 | 0.281 | 3.46 | 0.062 | 0.193 |
| MMRet-MLLM-S1 + Reranking | **0.290** | **0.295** | **2.01** | **0.056** | 0.191 |

`NegRecall@10` và `Ling. Sens.` là độ đo của bài báo PinPoint, **không** nằm trong độ đo chính EV-04. Chúng hữu ích cho phân tích trong báo cáo.

---

## 6. Nộp bài trên Codabench (Submission Requirements)

| Mã | Yêu cầu | Nguồn |
| :--- | :--- | :---: |
| **SR-01** | Nộp kết quả lên **server Codabench** của môn để nhận phản hồi trong suốt dự án. | 8 |
| **SR-02** | Có **giới hạn số lần nộp theo ngày và tổng cộng** cho mỗi nhóm. Xem Q4 để biết mức của phase hiện tại. | 8 |
| **SR-03** | Phase Training – Public Test nhận ZIP với `submission.csv` (UTF-8) ở thư mục gốc. Header chính xác là `input_id,image_ids`. Mỗi `input_id` từ `queries.csv` của phase có một dòng. `image_ids` là danh sách 0–50 ID ảnh trong gallery của phase theo thứ tự ưu tiên, dùng `[]` khi trống. | 9 |
| **SR-04** | Mỗi nhóm CHỈ được tham gia bằng **tài khoản của nhóm trưởng**. Cấm dùng tài khoản phụ để lách giới hạn nộp. | 12 |
| **SR-05** | **Cấm** tấn công server, **cấm** spam submission, cấm mọi hành vi giành lợi thế không công bằng. GV/TA có quyền dùng log của nền tảng để điều tra. | 12 |

Pipeline đặt `top_k` từ 1 đến 50 theo FR-02. Bộ xuất CSV chấp nhận `[]` theo SR-03 khi một truy vấn không có ảnh để ghi. Giữ ID dạng chuỗi, bảo toàn thứ tự xếp hạng và kiểm tra ID trùng khi xuất hoặc preflight.

---

## 7. Báo cáo kỹ thuật & mã nguồn (Report Requirements)

| Mã | Báo cáo / repo PHẢI có | Nguồn |
| :--- | :--- | :---: |
| **RR-01** | **Tính nguyên gốc:** nhóm đóng góp gì, cách tiếp cận khác baseline hay phương pháp hiện có ở điểm nào. | 10 |
| **RR-02** | **Phân tích sâu:** thực nghiệm và ví dụ cụ thể về dữ liệu, về bài toán, về chỗ hệ thống làm tốt và chỗ còn yếu. | 10 |
| **RR-03** | **So sánh với baseline.** Đề kỳ vọng hệ thống **ít nhất bằng hoặc vượt baseline**. | 10 |
| **RR-04** | **Pipeline diagnostics** và chỉ số hiệu năng, đủ để chứng minh tuân thủ CR-03 (số tham số từng mô hình). | 6 |
| **RR-05** | **Bộ nhớ đỉnh** (peak memory), **độ trễ truy hồi trung bình / truy vấn**, **phần cứng và thiết lập** dùng khi đo. | 10 |
| **RR-06** | Nếu có xây index offline: báo cáo **chi phí indexing tách riêng** khỏi độ trễ truy vấn. | 10 |
| **RR-07** | **Khai báo dataset ngoài** đã dùng để train hoặc fine-tune (DR-04). | 5 |
| **RR-08** | **Khai báo công cụ AI** đã dùng và mô tả ngắn cách dùng. | 12 |
| **RR-09** | **Trích dẫn** mọi nguồn và tài liệu bên ngoài. | 12 |
| **RR-10** | **README** hướng dẫn cài dependency, chạy code và **tái lập kết quả đã báo cáo**. Hướng dẫn thiếu thì TA có thể không kiểm chứng được kết quả. | 12 |

GV/TA **đọc cả báo cáo lẫn source code** khi chấm. Nhóm chịu trách nhiệm hoàn toàn về mọi artifact đã nộp.

---

## 8. Thang điểm

| Hạng mục | Trọng số | Nội dung |
| :--- | ---: | :--- |
| Tài liệu & báo cáo | **40%** | RR-01 tính nguyên gốc, RR-02 độ sâu phân tích, RR-03 ít nhất bằng baseline |
| Hiệu năng hệ thống | **60%** | Chất lượng truy hồi trên Codabench (so với các nhóm khác) + hiệu quả tính toán (RR-05, RR-06) |
| **Bonus** | **+20%** | Xem §9, chấm theo từng trường hợp |

---

## 9. Bonus (+20%)

Mở rộng từ mô hình truy hồi đã xây, ví dụ (Slide 11):

- Prototype / MVP biến mô hình thành sản phẩm;
- Cải tiến backbone, query expansion, re-ranker hoặc hệ gợi ý;
- Bài toán hoặc use case mới, có động lực thực tế rõ ràng.

PHẢI trình bày trong **báo cáo kỹ thuật** và có **demo** (video, web app, ...).

---

## 10. Liêm chính học thuật & mốc thời gian

- **Đạo văn** có thể dẫn đến **0 điểm** cho dự án. Nhóm phải tự phát triển giải pháp và trích dẫn mọi nguồn ngoài (Slide 12).
- Công cụ AI được phép dùng **để hỗ trợ brainstorm ý tưởng**, và phải khai báo trong báo cáo (RR-08).

| Ngày | Mốc |
| :--- | :--- |
| 18/11/2026 | Đăng ký nhóm trưởng |
| 04/12/2026 | Codabench mở phase Training – Public Test theo thông báo ngày 04/12 |
| 18/12/2026 | Dự kiến mở phase Private Test theo thông báo ngày 04/12 |
| **23/12/2026** | **Hạn nộp cuối trên Codabench** |
| **31/12/2026** | **Hạn nộp báo cáo kỹ thuật + source code** |

---

## 11. Câu hỏi mở (cần hỏi TA)

Ghi câu trả lời và nguồn khi ban tổ chức xác nhận. Các phần còn mở phụ thuộc vào quy cách của từng phase.

| # | Câu hỏi | Ảnh hưởng tới | Trả lời |
| :---: | :--- | :--- | :--- |
| Q1 | Định dạng nộp của từng phase? | SR-03, `src/submission/` | Slide 9 quy định CSV UTF-8 với header `input_id,image_ids`, một dòng mỗi truy vấn và tối đa 50 ID ảnh theo thứ tự xếp hạng. Slide xác nhận ZIP có `submission.csv` ở thư mục gốc cho Training – Public Test. Ngày 19/12/2026 đã xác nhận ID của Private Test theo Q6. Quy cách đóng gói Private Test còn chờ chỉ dẫn của phase. |
| Q2 | Công thức "aggregated score" cuối cùng là gì? | EV-05, ưu tiên tối ưu | 06/12/2026, Slide 7 xác nhận công thức trong §5. |
| Q3 | mAP@K chuẩn hóa mẫu số bằng `min(K, n_pos)` hay `n_pos`? | EV-04, `src/evaluation/metrics.py` | 06/12/2026, Slide 7 xác nhận `min(K, n_pos)`. `n_pos` là số ảnh đúng của truy vấn. Các độ đo chẩn đoán PinPoint theo [ADR 0003](decisions/0003-model-integration-and-training-fixes.md). |
| Q4 | Giới hạn nộp cụ thể theo ngày / tổng là bao nhiêu? | SR-02, kế hoạch nộp | 06/12/2026, [Codabench](https://www.codabench.org/competitions/18798/) công bố 5 lần/ngày và 50 lần tổng cộng cho mỗi participant ở Training – Public Test. Private Test sẽ có cấu hình riêng khi mở. |
| Q5 | Có tính vào 4B: mô hình chỉ dùng **offline** (encode corpus khi indexing), mô hình dùng để sinh dữ liệu train, tokenizer, model không phải neural? Có được đếm theo số tham số thực sự nạp không, khi bỏ lớp đầu ra không dùng và cắt bảng từ vựng còn token tiếng Anh? | CR-03 | Xác nhận một phần. Ngày 18/12/2026, nhóm báo TA cho phép dùng mô hình lớn chỉ để gán nhãn train ngoại tuyến. Các mục khác vẫn mở. Xem [ADR 0015](decisions/0015-offline-labeling-approval.md). Câu về tham số thực nạp thêm ngày 25/12/2026 cho [lượt thử WeMM](research/2026-12-25-wemm-embedding-trial.md), chưa hỏi. |
| Q6 | `input_id` và gallery của mỗi phase khớp bộ dữ liệu nào? | DR-01, EV-02, SR-03 | 08/12/2026 đã xác minh `public-inputs.zip` khớp CIRR `val` với 4.181 truy vấn (`cirr:val:q:<pairid>`) và 2.297 ảnh gallery `dev/` (`cirr:img:<image_id>`). `train-data.zip` khớp CIRR `train` với 28.225 truy vấn, 16.939 ảnh gallery và 28.225 nhãn target hard. Bốn caption train chỉ khác khoảng trắng ở đầu hoặc cuối. Ngày 19/12/2026 đã đối chiếu `CS419_18798_released-pirvate-data.zip` từ [Codabench](https://www.codabench.org/competitions/18798/) với PinPoint `059d6e4`. Toàn bộ 7.635 truy vấn khớp câu mô tả và thứ tự ảnh tham chiếu, với ID phase `pinpoint:q:<số 5 chữ số>`. Toàn bộ 109.600 ID gallery có dạng `pinpoint:img:<signature>` và khớp danh sách PinPoint. Gói Private Test chỉ chứa `queries.csv` và `images.csv`. |
| Q7 | Có được dùng dữ liệu train do LLM sinh ra (offline, bằng model open-weight) không? | DR-03, CR-02 | Theo xác nhận của TA do nhóm cung cấp ngày 18/12/2026, được dùng nhãn train do mô hình lớn tạo ngoại tuyến, kể cả nhãn Qwen 32B. Các hình thức sinh dữ liệu khác vẫn mở. Xem [ADR 0015](decisions/0015-offline-labeling-approval.md). |
| Q8 | Link "this retrieval challenge" ở Slide 6 trỏ tới đâu? | EV-05 | [SELab EVENTA](https://selab.hcmus.edu.vn/events/eventa). Cách tính điểm của môn theo Slide 7. |
| Q9 | Leaderboard cuối lấy submission nào: lần nộp cuối cùng hay lần có điểm cao nhất? Submission được tính phải là phương pháp chính trong báo cáo (CR-06), nên điều này quyết định có được nộp baseline/ablation lên Codabench hay không. | CR-06, SR-02, `docs/submissions/log.md` | |

---

## 12. Ma trận truy vết (yêu cầu → codebase)

| Yêu cầu | Được xử lý ở | Ghi chú / lỗ hổng đã biết |
| :--- | :--- | :--- |
| FR-01 | `src/data/schemas.py` (`CIRQuery.reference_ids`), `src/pipeline/cir_pipeline.py` | Shared Qwen mã hóa danh sách ảnh theo thứ tự. Nhánh BGE có DAG head tùy cấu hình. |
| FR-02, FR-03, SR-03 | `src/submission/codabench_exporter.py`, `scripts/check_retrieval_export.py` | CSV/ZIP theo Slide 9. Preflight đối chiếu `queries.csv` và gallery của phase. |
| EV-04, EV-05 | `src/evaluation/metrics.py` (`evaluate_predictions`) | `Overall_Score` theo Slide 7. |
| DR-02 | `src/data/schemas.py` (`DatasetSplitGuard`), `src/data/pinpoint_dataset.py`, `src/data/cirr_dataset.py` | Guard 3 lớp: tên/đường dẫn đã resolve, file đánh dấu `.cs419_eval_only`, registry ID ảnh (ADR 0002). Chạy `python -m src.data.pinpoint_dataset <dir>` để áp dụng marker và đăng ký ID sau khi tải. |
| CR-02, CR-03 | `src/models/param_auditor.py` (`PipelineComplianceAuditor`) | Đếm chính xác (`counted_mode = exact_pytorch`) khi đã load module PyTorch. Nếu chưa load được thì dùng số khai báo trong config (`declared_architecture`). Số đưa vào báo cáo PHẢI là `exact_pytorch` |
| CR-04, CR-05 | `scripts/run_retrieval.py` (chạy một lệnh, không tương tác) | — |
| CR-06 | `src/pipeline/cir_pipeline.py` (`FallbackModelError`, `_detect_fallbacks`), `scripts/run_retrieval.py`, `scripts/build_index.py` | Script mặc định chạy nghiêm ngặt và đánh dấu bản xuất fallback là cấm nộp. Lượt xuất mới truy vết YAML đã nạp trong `run_config`. Đối chiếu thêm model và checkpoint với báo cáo. [ADR 0002](decisions/0002-strict-mode-and-eval-guard.md) · [ADR 0018](decisions/0018-yaml-submission-trace.md) |
| RR-04 → RR-06 | `src/evaluation/profiler.py`, `scripts/build_index.py` (`index_metadata.json`) | — |
| RR-10 | `README.md` | Cập nhật mỗi khi thay đổi lệnh chạy |
