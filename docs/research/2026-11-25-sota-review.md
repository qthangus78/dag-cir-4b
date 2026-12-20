# Rà soát SOTA cho CIR và đề xuất áp dụng vào `DAG-CIR-4B`

- **Ngày:** 2026-11-25
- **Phạm vi:** mô hình, dữ liệu, index, truy xuất, rerank, tối ưu độ trễ
- **Trạng thái:** đề xuất. Mọi thay đổi bộ model phải có ADR riêng (CR-03) trước khi code.

Đây là rà soát trước khi chọn cấu hình mặc định. Đề xuất bộ viết lại Qwen 0,8B dừng sau pilot. Cấu hình hiện tại dùng Shared Qwen cho cả truy hồi và rerank. [Log pilot](../experiments/README.md#spike-rewriter-qwen) · [ADR 0008](../decisions/0008-shared-qwen-retrieval-verifier.md)

---

## 1. Tóm tắt cho người bận

1. **PinPoint thưởng cho "mô tả trạng thái đích bằng chữ", không chỉ cho embedding composed.** Trong bảng của chính bài báo, GPT-5-Text Premerge (VLM viết mô tả ảnh đích, rồi retrieval text→image bằng *chỉ* text tower của Meta CLIP 2) đạt mAP@10 0,266. Con số này cao hơn MMRet-MLLM-S1 7,57B (0,224) và BGE-VL-large mà ta đang dùng (0,178). Ta không được dùng GPT-5, nhưng có thể thay bằng một VLM nhỏ open-weight: **Qwen3.5-0.8B** (Apache-2.0, card ghi khoảng 0,9B, có vision encoder).
2. **Truy vấn nhiều ảnh là điểm yếu lớn nhất của mọi phương pháp.** mAP@10 trên truy vấn 2 ảnh thấp hơn truy vấn 1 ảnh khoảng 4 lần (MMRet-MLLM-S1: 0,324 so với 0,067). Phần lớn chỗ hụt nằm ở tầng 1. Reranker không cứu được ảnh đúng nếu nó không có trong pool.
3. **Hard negative của PinPoint là "near-miss" theo thuộc tính** (sai màu, sai loại đồ, ví ví da đỏ thay vì túi da đỏ), **không phải bản sao ảnh tham chiếu.** Vì vậy reranker đáng tiền nhất: trong bảng baseline, nó giảm NegRecall@10 của MMRet-CLIP-L từ 0,120 xuống 0,074. Ngược lại, `clone_penalty` chỉ nên coi là chi tiết phụ.
4. **Ngân sách:** đề xuất đổi nhánh SigLIP2 dự phòng trong masterplan thành bộ viết lại truy vấn Qwen3.5-0.8B. Tổng khoảng 3,44B, vẫn dưới 4B. SigLIP2-so400m thực tế khoảng 1,1B chứ không phải 0,88B, nên không thể có cả hai.
5. **Thêm tập dev đại diện cho PinPoint:** CIRCO val (nhiều ảnh đúng, đo bằng mAP@K, ảnh COCO) và FashionIQ val (gần domain Pinterest). Chỉ chọn cấu hình trên CIRR val là có nguy cơ overfit vào domain NLVR2 và vào metric chỉ một ảnh đúng.

---

## 2. PinPoint: những gì quyết định điểm

Nguồn: Mahadev et al., CVPR 2026 (arXiv 2603.04598).

| Đặc điểm | Chi tiết từ bài báo | Hệ quả cho thiết kế |
| :--- | :--- | :--- |
| Ảnh đúng | Trung bình 9,1 ảnh/truy vấn. Chỉ giữ ứng viên được cả 3 MLLM đánh "Very Relevant". Ảnh lấy từ web theo *mô tả đích* do MLLM sinh ra. | Ảnh đúng là **ảnh khác** khớp mô tả đích, không phải bản sửa của ảnh tham chiếu. Retrieval text→image theo mô tả đích khớp đúng cách dữ liệu được tạo. |
| Hard negative | 32,8 ảnh/truy vấn, "category-level near-miss": sai thuộc tính hoặc sai loại vật. | Cần mô hình kiểm được từng thuộc tính: reranker cross-encoder, và mô tả đích liệt kê đủ thuộc tính. |
| Loại chỉ dẫn | Explore, Swap, Negation, Context Fit, Complement. | *Complement* và *Context Fit* (vd "tìm giày hợp với váy này") có ảnh đích là **vật khác**, nên công thức ảnh + văn bản dạng cộng vector sẽ hỏng. Negation thì CLIP vốn yếu. |
| Nhiều ảnh | 13,4% truy vấn, cố định 2 ảnh. Baseline không có cơ chế ghép thì lấy trung bình embedding. | Trung bình embedding làm mờ ý định. Cần một bước hiểu cả hai ảnh cùng chỉ dẫn. |
| Paraphrase | 6 bản/truy vấn (ngắn/dài × mệnh lệnh/câu hỏi), dùng chung nhãn. `Ling. Sens.` = max − min của mAP@10 giữa các bản, lấy trung bình. | Đưa mọi cách diễn đạt về một dạng chuẩn trước khi encode, để điểm ổn định giữa các bản. |
| Rerank baseline | Qwen2.5-VL-7B pointwise, `σ(ℓ_yes − ℓ_no)`, khoảng 120 ms/ứng viên trên vLLM. | Reranker 2B của ta cùng họ, cùng cách chấm. Bài báo ghi nhận rerank **làm tăng** `Ling. Sens.` ở mọi model. |
| Index | 109.601 ảnh, FAISS `FlatIndexIP`. | FlatIP là lựa chọn đúng. Không cần ANN. |

Bảng 4 của bài báo (tách 1 ảnh / 2 ảnh) có chỗ không nhất quán: dòng có rerank giống hệt dòng không rerank. Chỉ dùng tỉ lệ khoảng 4 lần làm định hướng, không trích số tuyệt đối vào báo cáo.

---

## 3. Toàn cảnh SOTA liên quan

### 3.1. CIR có giám sát trên CIRR

- Đầu bảng CIRR test R@1 hiện khoảng 55–57 (WRF4CIR, ReCALL, MCoT-MVS năm 2026; SPRC khoảng 52 trên val). Hầu hết dùng BLIP-2 ViT-G và train trên CIRR.
- **Không nên đuổi theo hướng này.** Các model này tối ưu cho domain NLVR2, chỉ một ảnh tham chiếu và một ảnh đúng. Bài báo PinPoint đo toàn model zero-shot, và tác giả khuyên dùng dữ liệu đa dạng ngôn ngữ, dữ liệu dạng xếp hạng và nhiều ảnh đúng, chứ không khuyên fine-tune sâu trên CIRR.

### 3.2. Zero-shot CIR dùng MLLM (hướng hợp với PinPoint nhất)

| Phương pháp | Ý chính | Bằng chứng | Áp dụng được |
| :--- | :--- | :--- | :--- |
| **ASAP-CIR** (arXiv 2610.05993) | MLLM chuyển truy vấn thành **mô tả trạng thái đích tĩnh** ("a single dog is visible"), không phải câu sửa đổi ("remove the dog"). | Chẩn đoán text-only: câu tĩnh R@1 81–86%, câu sửa đổi 29–33%, và câu sửa đổi dạng xóa đạt 0%. Phần lớn tín hiệu nằm ở 3 caption tổng thể; atomic fact chỉ thêm khoảng 0,3 điểm. | Có. Đây chính là prompt cho bộ viết lại. |
| **LM-CIR** (arXiv 2610.27538) | Caption đích *ngắn gọn* (bỏ vật bị phủ định, chỉ giữ chủ thể và thuộc tính bị sửa), trộn `S_TI + 0,2·S_II`, sau đó critic chấm EDIT/PRESERVE trên top-20. | CIRR R@1 tăng từ 39,25 lên 47,47 (ViT-G). Riêng phần caption ngắn đạt 41,33. Critic càng lớn càng tốt (32B > 7B > 3B). | Áp dụng phần caption ngắn và công thức trộn. Critic thì dùng reranker sẵn có. |
| **SQUARE** (arXiv 2509.26330) | Trộn mô tả đích do MLLM sinh vào truy vấn embedding. Rerank theo batch: ghép top-K thành lưới ảnh có đánh số, gọi MLLM một lần. | Thắng CIReVL trên CIRCO. | Phần trộn: có. Phần rerank lưới cần MLLM lớn; model 2B pointwise không được train cho kiểu này. **Không áp dụng.** |
| **UniCVR** (arXiv 2604.20318) | Rerank MLLM với ngân sách thích nghi và dừng sớm. | — | Củng cố ý tưởng gate sẵn có. Có thể thêm dừng sớm. |
| MM-Embed (ICLR 2025) | Reranker MLLM zero-shot tăng hơn 7 điểm trên CIRCO, **không tăng** trên CIRR và FashionIQ. | — | Cảnh báo: CIRR val có thể đánh giá thấp lợi ích của rerank. Phải đo thêm trên CIRCO. |

### 3.3. Embedding và reranker đa phương thức nhỏ

| Model | Tham số | License | Ghi chú |
| :--- | ---: | :--- | :--- |
| `BAAI/BGE-VL-large` (đang dùng) | 0,428B (đã đo) | MIT | PinPoint 0,178 mAP@10. Train trên MegaPairs. Text tower dùng được cho truy vấn text→image. |
| `Qwen/Qwen3-VL-Reranker-2B` (đang dùng) | 2,128B (đã đo) | Apache-2.0 | Pointwise yes/no. Trên MMEB-V2 Image, reranker 2B **không** vượt embedding 2B (74,0 so với 74,8); chưa có số riêng cho CIR. |
| `Qwen/Qwen3-VL-Embedding-2B` | khoảng 2,13B | Apache-2.0 | MMEB-V2 73,2–73,4, MRL 64–2048 chiều. Ghép với reranker 2B thì vượt 4B. |
| `Qwen/Qwen3.5-0.8B` | khoảng 0,9B (card) | Apache-2.0 | VLM sinh văn bản có vision encoder. MMBench 68–70, RealWorldQA 62–63. **Ứng viên cho bộ viết lại truy vấn.** |
| `Qwen/Qwen3.5-2B` | khoảng 2B | Apache-2.0 | Tốt hơn hẳn (MMBench 81–83) nhưng không vừa ngân sách khi đã có reranker. |
| `google/siglip2-so400m-patch14-384` | **khoảng 1,1B** (card ghi 1B) | Apache-2.0 | Masterplan ghi 0,88B là số của SigLIP v1. Vocab 256k của SigLIP2 thêm khoảng 0,3B. |
| `facebook/PE-Core-L14-336` | khoảng 0,63B | Apache-2.0 | COCO T2I 57,1. Có thể làm nhánh text→image thứ hai, nhưng phải dùng repo `perception_models`. |
| CORE-Emb/Reranker (Alibaba, 2609.04083) | 2B / 8B | cần kiểm tra | Chưng cất reranker vào embedding bằng Rank-KL cho khả năng kết hợp. Cần đọc kỹ card bản 2B. |
| WeMM-Embedding-2B | 2B | trang HF bị khóa (401) | MMEB-V2 77,9, nhưng chưa xác nhận được weights công khai. **Không dùng.** |

### 3.4. Dữ liệu train

| Dataset | Quy mô | License (cần xác nhận lại trước khi dùng) | Nhận xét |
| :--- | ---: | :--- | :--- |
| CIRR | khoảng 28k triplet | theo NLVR2 | Bắt buộc (DR-01). Domain ảnh tự nhiên, chỉ một ảnh tham chiếu. |
| FashionIQ | khoảng 18k triplet | nghiên cứu | Gần các domain Fashion/Beauty của PinPoint. Val dùng làm tập dev thứ hai. |
| CIRCO | 1.020 truy vấn (val 220) | xem repo `miccunifi/CIRCO` | **Chỉ dùng để đánh giá**: nhiều ảnh đúng, mAP@K, giống PinPoint nhất. |
| MegaPairs | 26M (có tập con) | annotation MIT, ảnh CC BY 4.0 | Chính là dữ liệu train BGE-VL. Thêm một tập con sẽ ít lệch phân phối của backbone. Có nhiều ảnh đích cho mỗi ảnh tham chiếu, hợp với loss nhiều ảnh đúng. |
| CIRHS | 534k triplet tổng hợp | chưa rõ | Nhóm tác giả nói "sẽ phát hành"; cần kiểm tra lại. |
| LaSCo | khoảng 389k | theo VQA2 | Văn bản sinh bởi GPT-3 nên có thể vướng câu hỏi Q7. |

Mọi dataset ngoài dùng để train phải khai báo trong `docs/report/README.md` (DR-04).

---

## 4. Đề xuất áp dụng, xếp theo lợi ích trên công sức

Hạn Codabench 23/12/2026 (còn khoảng 4 tuần). Thứ tự dưới đây theo ước lượng mAP tăng trên mỗi ngày công.

### P0. Baseline và tập dev đại diện (tuần này)

1. **Nộp Codabench ngay** với BGE-VL gốc (`dag_head.enabled: false`) + reranker top-50. Theo bảng PinPoint, cấu hình tương đương (MMRet-CLIP-L + rerank) đạt khoảng 0,236 mAP@10, cao hơn mọi baseline hợp lệ khác.
2. **Thêm loader và đánh giá cho CIRCO val và FashionIQ val.** Mọi quyết định cấu hình phải dựa trên cả ba tập: CIRR val (R@K), CIRCO val (mAP@K, nhiều ảnh đúng), FashionIQ val (domain). Đây cũng là chứng cứ chống overfit cho báo cáo (RR-02).
3. **Tạo tập kiểm paraphrase cục bộ:** dùng model open-weight viết lại câu của CIRR val thành dạng câu hỏi hoặc dài, rồi đo `Ling. Sens.` trên đó. Cờ dữ liệu: việc này đụng câu hỏi Q7 nếu dùng để *train*. Chỉ dùng để *đánh giá* thì an toàn hơn, nhưng vẫn nên hỏi TA.

### P1. Bộ viết lại truy vấn thành trạng thái đích (đóng góp lớn nhất)

Thêm **Stage 0' (Target-State Rewriter)** bằng `Qwen/Qwen3.5-0.8B`, chế độ non-thinking, decode greedy, prompt cố định trong config (CR-05):

- **Input:** 1..N ảnh tham chiếu (độ phân giải thấp, khoảng 256 token/ảnh) + câu gốc.
- **Output:** JSON gồm `canonical_edit` (câu mệnh lệnh chuẩn) và 2–3 `target_captions` tĩnh, ngắn, đủ thuộc tính, không chứa vật bị phủ định (theo quy tắc của ASAP-CIR và LM-CIR).
- **Dùng ở tầng 1:** encode caption bằng **text tower của BGE-VL** (không thêm tham số; cùng không gian với index ảnh hiện có, **không cần index mới**). Lấy trung bình như Premerge, rồi trộn điểm:
  `s = w_c·z(composed) + w_t·z(text_target) + w_i·z(image_only)`, trong đó `z` là chuẩn hóa z-score theo truy vấn trên pool.
- **Dùng ở tầng 2:** đưa `canonical_edit` (và tùy chọn caption đích) vào `<Query>` của reranker. Mục tiêu là giảm `Ling. Sens.`, vốn bị rerank làm tăng theo bài báo.
- **Phải có fallback tất định:** nếu JSON hỏng, dùng `QueryNormalizer` hiện có và câu gốc. Ghi số lần fallback vào diagnostics.

Lý do ưu tiên: khắc phục cùng lúc 4 bẫy (câu hỏi/paraphrase, negation, complement/context-fit, nhiều ảnh), và có bằng chứng trực tiếp từ bảng PinPoint (Premerge 0,266). Rủi ro: model 0,8B có thể bỏ sót hoặc bịa thuộc tính (ASAP thấy đổi parser có thể mất khoảng 6 điểm). Vì vậy giữ nhánh composed trong công thức trộn thay vì chỉ dùng text.

Ngân sách: 0,428 + 0,010 + 2,128 + khoảng 0,87 ≈ **3,44B**. Cần ADR mới, đếm `exact_pytorch`, và đăng ký với `PipelineComplianceAuditor`. Độ trễ thêm ước khoảng 0,3–0,8 s/truy vấn trên RTX 4050 (cần đo). So với khoảng 14 s rerank 50 ứng viên thì không đáng kể.

### P1. Xử lý truy vấn nhiều ảnh

- **Tầng 1, tăng recall:** chạy song song (a) truy vấn từ caption đích (VLM đã đọc cả 2 ảnh), (b) composed của từng ảnh tham chiếu, (c) composed tổng hợp từ head. Gộp bằng RRF hoặc z-score, pool 100 thay vì 50. Cả ba đều tra trên cùng index FlatIP, mỗi lần chỉ vài ms.
- **Tầng 2:** reranker nhận cả 2 ảnh trong `<Query>` (đã hỗ trợ). Gate luôn rerank toàn bộ pool cho truy vấn nhiều ảnh (đã có luật này).
- **Báo cáo:** tách metric 1 ảnh và 2 ảnh, so với tỉ lệ khoảng 4 lần của baseline.

### P2. Tinh chỉnh tầng 2 và trộn điểm

- **Độ sâu rerank:** metric gồm mAP@25 và mAP@50, và trung bình có 9,1 ảnh đúng. Vì vậy `min_rerank_k: 15` có thể quá thấp. Quét {15, 30, 50} trên CIRCO val, vẽ đường cong độ trễ – mAP (ablation #4 trong masterplan).
- **Trộn điểm:** bài báo PinPoint dùng điểm reranker một mình. Ta trộn tuyến tính log với `alpha`. Quét `alpha` trên CIRCO và CIRR. Đuôi chưa rerank phải luôn xếp dưới phần đã rerank để không phá thứ tự.
- **Hạ ưu tiên `clone_penalty`:** PinPoint không dùng bản sao làm negative. Ngoại lệ là chỉ dẫn *Complement*, khi ảnh trùng ảnh tham chiếu chắc chắn sai. Giữ lại, nhưng không tốn công tinh chỉnh.

### P2. Độ trễ và bộ nhớ (60% điểm có phần hiệu năng, RR-05)

1. **Dùng chung prefix của truy vấn:** system + instruct + ảnh tham chiếu + câu giống nhau cho cả 50 ứng viên. Tính KV của prefix một lần rồi nhân bản cho batch ứng viên. Với 256 token/ảnh, phần tính toán giảm khoảng một nửa (nhiều hơn với truy vấn 2 ảnh). Lưu ý M-RoPE: HF Qwen3-VL có báo lỗi vị trí khi tái dùng cache chứa ảnh. vLLM (`--runner pooling`, có prefix caching tự động) chạy được trên Linux (Kaggle/Colab), không chạy trên Windows.
2. **Độ phân giải bất đối xứng:** ảnh tham chiếu khoảng 512 token (mỗi truy vấn tính một lần), ảnh ứng viên khoảng 128–256 token. Đo ảnh hưởng tới mAP trên CIRCO.
3. **Dừng sớm** (kiểu UniCVR): rerank theo khối 10 ứng viên. Dừng khi khối vừa chấm không còn ứng viên nào có `P(yes)` trên ngưỡng.
4. **Index:** giữ FlatIP. 110k × 768 float32 chỉ khoảng 340 MB, tìm chính xác mất vài ms trên CPU. HNSW hay PQ chỉ làm giảm độ chính xác mà không bớt được độ trễ đáng kể. Có thể lưu float16 để giảm RAM. Báo cáo chi phí build index tách riêng (RR-06).
5. **Không cache đặc trưng ảnh của corpus cho reranker:** 110k × 256 token × 2048 chiều × 2 byte ≈ 115 GB, không khả thi.

### P3. Train DAG head: làm có điều kiện

- Head 10M tham số train trên CIRR có thể **kéo BGE-VL lệch khỏi domain gốc** (MegaPairs, open-domain). Giữ thiết kế residual (`native_blend_weight`) và **chỉ bật head khi nó thắng baseline trên cả CIRCO và FashionIQ**, không chỉ trên CIRR.
- Nếu train: trộn thêm tập con MegaPairs (MIT, ảnh CC BY 4.0, phải khai báo) và dùng loss nhiều ảnh đúng (multi-positive InfoNCE). Augmentation 2 ảnh hiện tại (thêm ảnh nhiễu làm tham chiếu thứ hai) chỉ dạy head *bỏ qua* nhiễu, chưa dạy *ghép* hai ảnh.
- **Stretch (đóng góp mới cho báo cáo):** chưng cất reranker vào head theo ý của CORE. Chấm top-30 của khoảng 5k truy vấn train bằng reranker (offline, khoảng 12 giờ GPU), rồi train head bằng KL listwise. Cách này tăng recall tầng 1 và giảm độ phụ thuộc vào gate.

### Không khuyến nghị lúc này

| Ý tưởng | Lý do |
| :--- | :--- |
| Thêm nhánh SigLIP2-so400m | Khoảng 1,1B, không vừa ngân sách cùng bộ viết lại. Bằng chứng PinPoint nghiêng về mô tả đích hơn ensemble CLIP. |
| Đổi tầng 1 sang Qwen3-VL-Embedding-2B | Không còn chỗ cho reranker 2B. Bảng PinPoint: MLLM-embedder không rerank (0,224) thấp hơn CLIP-L + rerank (0,236). |
| Fine-tune (LoRA) reranker trên CIRR | Có rủi ro lệch domain, khó chạy trên 6 GB, chưa có tập dev đại diện cho PinPoint để kiểm. Chỉ cân nhắc sau P0–P2. |
| Rerank dạng lưới ảnh hoặc listwise | Model 2B pointwise không được train cho kiểu này. |
| Gộp các paraphrase *của tập test* với nhau | Dùng cấu trúc tập test là transductive. Ngoài ra, các truy vấn khác nhau trên cùng ảnh tham chiếu (3–5 chỉ dẫn/ảnh) sẽ bị trộn sai. Nếu muốn, phải hỏi TA trước. Bộ viết lại ở P1 đạt mục tiêu tương tự mà không đụng tới test. |
| Tách LoRA delta từ Embedding-2B và Reranker-2B để dùng chung base | Ý tưởng tiết kiệm ngân sách thú vị, nhưng cách đếm tham số chưa rõ (Q5), weights đã được merge, và rủi ro kỹ thuật cao. |

---

## 5. Kế hoạch ablation cho báo cáo (bổ sung masterplan §5)

| # | So sánh | Tập đo |
| :---: | :--- | :--- |
| A1 | BGE-VL gốc ↔ + caption đích (text→image) ↔ trộn cả hai | CIRR val, CIRCO val, FashionIQ val |
| A2 | Mô tả đích tĩnh ↔ câu sửa đổi chuẩn hóa ↔ câu gốc | như trên, và tập paraphrase cục bộ (`Ling. Sens.`) |
| A3 | Nhiều ảnh: trung bình ↔ head ↔ caption từ VLM ↔ RRF cả ba | tách số theo 1 ảnh / 2 ảnh trên PinPoint (chỉ sau cuộc thi) |
| A4 | Độ sâu rerank 15/30/50 và gate, vẽ đường cong độ trễ – mAP | CIRCO val |
| A5 | Prefix dùng chung, độ phân giải bất đối xứng: ms/truy vấn, VRAM đỉnh | 200 truy vấn cố định |

Metric PinPoint chỉ tính sau khi cuộc thi kết thúc, với `--final-pinpoint-eval` (DR-02).

---

## 6. Việc cần xác minh trước khi dùng

- [ ] Số tham số `exact_pytorch` của Qwen3.5-0.8B (card ghi "0,9B", khoảng 0,87B nếu tính cả vision).
- [ ] License của CIRCO, FashionIQ, tập con MegaPairs và CIRHS.
- [ ] Hỏi TA: Q5 (đếm tham số), Q7 (dữ liệu sinh bởi LLM open-weight), có được gộp paraphrase của tập test không.
- [ ] Phiên bản transformers hỗ trợ Qwen3.5 có tương thích với bản sửa `_restore_checkpoint_weights` cho BGE-VL không (ADR 0003).

---

## Nguồn

- PinPoint: [arXiv 2603.04598](https://arxiv.org/html/2603.04598v1), [CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Mahadev_PinPoint_Evaluation_of_Composed_Image_Retrieval_with_Explicit_Negatives_Multi-Image_CVPR_2026_paper.pdf)
- Qwen3-VL-Embedding/Reranker: [arXiv 2601.04720](https://arxiv.org/pdf/2601.04720), [Embedding-2B](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B), [Reranker-2B](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B)
- Qwen3.5: [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
- ASAP-CIR: [arXiv 2610.05993](https://arxiv.org/abs/2610.05993). LM-CIR: [arXiv 2610.27538](https://arxiv.org/abs/2610.27538)
- SQUARE: [arXiv 2509.26330](https://arxiv.org/pdf/2509.26330). UniCVR: [arXiv 2604.20318](https://arxiv.org/pdf/2604.20318)
- CORE: [arXiv 2609.04083](https://huggingface.co/papers/2609.04083). MM-Embed: [arXiv 2411.02571](https://arxiv.org/pdf/2411.02571)
- MegaPairs / BGE-VL: [arXiv 2412.14475](https://arxiv.org/pdf/2412.14475), [BGE-VL-large](https://huggingface.co/BAAI/BGE-VL-large), [BGE-VL docs](https://bge-model.com/bge/bge_vl.html)
- CIRHS: [arXiv 2507.05970](https://arxiv.org/html/2507.05970v3)
- SigLIP2: [so400m](https://huggingface.co/google/siglip2-so400m-patch14-384). PE: [PE-Core-L14-336](https://huggingface.co/facebook/PE-Core-L14-336)
- Bảng xếp hạng CIRR: [SOTA2](https://www.sota2.com/research/sota/composed-image-retrieval-on-cirr-test). CSMCIR: [ACL Findings 2026](https://aclanthology.org/2026.findings-acl.216/)
- WeMM-Embedding: [arXiv 2608.24053](https://arxiv.org/pdf/2608.24053)
- Prefix caching cho Qwen3-VL: [HF forum](https://discuss.huggingface.co/t/multimodal-prefix-caching-with-qwen3-vl/170849), [vLLM Qwen3-VL-Reranker](https://docs.vllm.ai/projects/ascend/en/v0.23.0/tutorials/models/Qwen3-VL-Reranker.html)
