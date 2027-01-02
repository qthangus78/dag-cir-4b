# Thiết kế và định hướng đồ án CS419 — `DAG-CIR-4B`

Tài liệu ghi lý do thiết kế hệ thống Composed Image Retrieval (CIR), ngân sách tham số và các hướng đối chứng cho báo cáo. Xem [kế hoạch ba tuần](three-week-execution-plan.md) để theo dõi công việc và [nhật ký thí nghiệm](experiments/README.md) để tra số đo.

---

## 1. Mốc thời gian

Theo dõi lịch chạy, mốc khóa cấu hình và ngày nộp trong [kế hoạch ba tuần §5](three-week-execution-plan.md#5-timeline-và-mốc-ra-quyết-định). Các hạn chính thức nằm trong [yêu cầu môn học §10](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian).

---

## 2. Tóm tắt Bài toán & Giải mã Tập Private Test

### 2.1. Đầu vào — Đầu ra của hệ thống
* **Input:** **Một hoặc nhiều ảnh tham chiếu** (*Reference Images*) + **Câu truy vấn văn bản** mô tả yêu cầu thay đổi (*Modification Text*, ví dụ: ảnh chiếc gối trắng + *"Add black vertical stripes"*).
* **Output:** Danh sách `K` (`1 ≤ K ≤ 50`) **ID ảnh ứng viên** lấy từ kho ảnh (*Corpus*), **sắp xếp giảm dần theo độ ưu tiên**.
* **Độ đo chính:** `mAP@K` và `Recall@K` tại `K ∈ {1, 5, 10, 25, 50}`.

### 2.2. Khác biệt giữa CIRR và PinPoint
CIRR cung cấp dữ liệu train và phase Public Test đối chiếu với CIRR `val`. Gói PinPoint của Private Test có 7.635 truy vấn và 109.600 ID ảnh. Lượt ngày 15/12 lập index cho 109.598 ảnh do hai ảnh CDN trả HTTP 403. [Đối chiếu Q4](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) · [Lượt PinPoint](experiments/2026-12-15-cirr-condition-compare.md#chấm-toàn-câu-trên-pinpoint)

Slide mô tả bốn khác biệt quan trọng với CIRR. Khoảng 13,4% truy vấn dùng nhiều ảnh tham chiếu, 16,7% ở dạng câu hỏi, và mỗi truy vấn có sáu câu diễn đạt lại. Trung bình có 9,1 ảnh đúng và 32,8 ảnh âm khó mỗi truy vấn. Cần đo độ bao phủ shortlist và chất lượng xếp hạng nhiều đáp án, đồng thời dùng NegRecall và Ling. Sens. để phân tích lỗi. [Độ đo và baseline](requirements.md#5-đánh-giá-evaluation)

---

## 3. Ràng buộc của bài thi

PinPoint chỉ dùng để đánh giá (DR-02). Pipeline cuối dùng mô hình open-source và open-weight, có tổng tham số neural tối đa 4B và chạy inference tự động (CR-01 đến CR-05). Xem chi tiết tại [yêu cầu dữ liệu §3](requirements.md#3-yêu-cầu-dữ-liệu-data-requirements) và [ràng buộc hệ thống §4](requirements.md#4-ràng-buộc-hệ-thống-constraint-requirements).

---

## 4. Kiến trúc và ngân sách tham số

### WeMM V2-D và V12-D trên Kaggle

Nhóm chọn WeMM Query V2-D `keep_1` ở độ mạnh 0,5 và reranker V12-D ở 1,0. Với 1.403 câu validation, một lượt 80 ứng viên đạt Overall **0,567082** và giảm 20% số cặp cần chấm so với 100 ứng viên. Bước cuối trộn 20% điểm truy hồi và 80% điểm reranker rồi trả tối đa 50 ID. [Chọn cặp](decisions/0037-wemm-v2d-v12d.md) · [Độ sâu truy hồi](decisions/0038-second-round-v12d.md)

| Thành phần | Số tham số |
| --- | ---: |
| WeMM và reranker sau rút gọn, đã gồm V12-D | 3.956.665.152 |
| LoRA truy vấn V2-D | 31.260.672 |
| **Tổng khi suy luận** | **3.987.925.824** |
| Còn lại dưới 4B | 12.074.176 |

[Ngân sách](decisions/0027-wemm-v10.md#ngân-sách-suy-luận) tính cả mô hình dựng chỉ mục. Nguồn câu và nhãn train do AI hỗ trợ vẫn chờ TA xác nhận. [Thử nghiệm 50 + 20 và gộp](experiments/2026-12-30-full-rounds.md) chỉ dùng để báo cáo. Cần xác nhận riêng việc dùng chung kết quả giữa các truy vấn trước khi nộp.

### CLI và web demo

Mặc định dùng [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) để truy hồi bằng FAISS rồi chấm lại đủ 50 ứng viên và trộn điểm. Cấu hình này tắt DAG head và gate. [Phạm vi mặc định trong ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md#phạm-vi-mặc-định)

### Nhánh BGE và DAG head

Thiết kế dùng BGE-VL và FAISS để lấy tập ứng viên, sau đó dùng Qwen để chấm lại và trộn điểm. DAG head nằm trong thiết kế và được bật trong [`default_4b_pipeline.yaml`](../configs/default_4b_pipeline.yaml). Chế độ nghiêm ngặt của cấu hình này yêu cầu checkpoint đã train. Các lượt P0/P1 dùng head tắt. [Thử nghiệm P0](experiments/2026-11-25-p0-rerank-cirr-val-subset.md)

```mermaid
flowchart LR
    subgraph Input["Input Query"]
        IMG["1..N Reference Images"]
        TXT["Modification Text"]
    end

    subgraph S0["Stage 0: Linguistic Normalizer (0 Params)"]
        NORM["Question Canonicalizer + Negation/Swap Detector"]
    end

    subgraph S1["Stage 1: DAG-CIR Fast Retriever (~0.438B)"]
        BB["BAAI/BGE-VL-large (0.428B, MIT)"]
        DAG["Optional DAG-CIR Head (0.010B): Multi-Ref Attention + Orthogonal Repulsion"]
        FAISS[("Offline FAISS FlatIP Index")]
    end

    subgraph Gate["Uncertainty Gate"]
        GATE{"Confidence Margin & Entropy Gate"}
    end

    subgraph S2["Stage 2: Cross-Modal Reranker (~2.128B)"]
        VLM["Qwen3-VL-Reranker-2B (Apache-2.0): Pointwise P('yes' | Q, C)"]
    end

    subgraph S3["Stage 3: Calibrated Score Fusion"]
        FUS["Linear Score Fusion + Reference-Clone Penalty -> Ranked IDs"]
    end

    TXT --> NORM
    IMG --> BB
    NORM --> BB
    BB -- "Head enabled" --> DAG
    DAG --> FAISS
    BB -- "Head disabled" --> FAISS
    FAISS --> GATE
    FAISS -- "Stage 1 scores" --> FUS
    GATE -- "Confident: Top-15" --> VLM
    GATE -- "Ambiguous / Multi-Img / Negation: Top-50" --> VLM
    VLM --> FUS
```

### Thành phần thiết kế và kết quả kiểm chứng

1. **Attention đa ảnh theo câu truy vấn.** DAG head dùng vector văn bản để tính trọng số cho từng ảnh tham chiếu. Mức cải thiện cần được đo bằng đối chứng bật và tắt head.
2. **Orthogonal Repulsion và Hard-Negative Margin Loss.** Head điều chỉnh thành phần ảnh gốc vuông góc với hướng sửa đổi. Thiết kế huấn luyện dùng ảnh gây nhiễu trong `img_set.members` của CIRR.
3. **Gate chọn độ sâu rerank.** Gate có thể dùng chênh lệch điểm top-1 và top-5, entropy và cờ phủ định hoặc đa ảnh. P1 tắt tiêu chí entropy.
4. **Trộn điểm và phạt ảnh gần trùng tham chiếu.** Fusion kết hợp tuyến tính điểm tầng 1 đã hiệu chỉnh với xác suất `P(yes)` của reranker, sau đó áp mức phạt theo cấu hình.

### Bảng ngân sách tham số của nhánh BGE

| Vai trò | Model / module | License | Số tham số | Nguồn số liệu |
| :--- | :--- | :--- | ---: | :--- |
| Backbone tầng 1 | `BAAI/BGE-VL-large` (`MMRet-CLIP-L`) | MIT | 427.616.513 | Đếm bằng PyTorch |
| Ghép nhiều ảnh tầng 1 | `DAG-CIR-MultiRef-Head` | MIT | 10.429.952 | Số khai báo trong ADR |
| Reranker tầng 2 | `Qwen/Qwen3-VL-Reranker-2B` | Apache-2.0 | 2.127.532.032 | Đếm bằng PyTorch |
| **Tổng hai tầng với head tắt** | | | **2.555.148.545** | **63,9%** trần 4B |
| **Tổng hai tầng gồm head** | | | **2.565.578.497** | **64,1%** trần 4B |

Nguồn số tham số và điều kiện kiểm chứng GPU nằm trong [ADR 0003](decisions/0003-model-integration-and-training-fixes.md).

---

### Ngân sách Shared Qwen mặc định

| Thành phần | Tham số |
| --- | ---: |
| Bộ mã hóa ảnh dùng chung | 406.957.056 |
| Embedding token dùng chung | 311.164.928 |
| Decoder truy hồi | 1.409.410.048 |
| Decoder xác minh | 1.409.410.048 |
| **Tổng** | **3.536.942.080** |
| **Còn lại dưới trần 4B** | **463.057.920** |

Hai checkpoint dùng giấy phép Apache-2.0. Xem [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md) để biết revision và cách audit.

### Shared Qwen với LoRA V10

| Thành phần | Tham số |
| --- | ---: |
| Shared Qwen, bảng trên | 3.536.942.080 |
| LoRA V10 trong decoder xác minh | 34.865.152 |
| **Tổng** | **3.571.807.232** |
| **Còn lại dưới trần 4B** | **428.192.768** |

Cấu hình là [shared_qwen_lora_v10.yaml](../configs/shared_qwen_lora_v10.yaml), chọn theo [ADR 0024](decisions/0024-choose-lora-v10.md). `PipelineComplianceAuditor` đếm adapter trực tiếp trên model đã nạp.

### Các nhánh đã thử, không dùng để nộp

Nhánh [LoRA nghiên cứu](decisions/0013-reranker-lora.md) cộng 17.432.576 tham số decoder, dự kiến tổng 3.554.374.656 và còn 445.625.344 dưới trần.

[V8 nghiên cứu](decisions/0019-reranker-lora-v8.md) dùng một adapter rank 32 gồm 34.865.152 tham số. Tổng dự kiến 3.571.807.232, còn 428.192.768. Kiểm kê lại trên model khi chạy.

[CORE 2B nghiên cứu](decisions/0021-core2b-ap10.md) dùng decoder CORE CC BY 4.0, chia sẻ bộ mã hóa ảnh và bảng token đã kiểm chứng với Qwen Embed. Với adapter rank 32, tổng dự kiến là 3.571.807.232 tham số. Notebook train và notebook đánh giá đều kiểm kê model trực tiếp.

Bản nghiên cứu [Huy A9 và LoRA V7](decisions/0017-huy-a9-lora-v7-cache.md) cộng 6.422.528 tham số cho hai adapter truy hồi. Tổng dự kiến 3.560.797.184, còn 439.202.816 dưới trần. Notebook kiểm kê cả hai adapter và các module dùng chung trước khi xuất ranking.

## 5. Thí nghiệm và nội dung báo cáo

- **Chất lượng truy hồi.** So Stage 1 với rerank + fusion trên toàn bộ CIRR val. Dùng cùng top 50 để so các adapter. [Benchmark Shared Qwen](experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) · [So sánh LoRA](experiments/2026-12-19-reranker-lora-v7.md#so-sánh-trên-cirr-val)
- **Độ sâu rerank và bộ tách.** Nhóm thử các mức rerank trên 299 truy vấn với nhánh BGE. Đối chứng bộ tách theo mệnh đề dùng Shared Qwen trên toàn bộ CIRR val. [Thử nghiệm gate P0](experiments/2026-11-25-p0-rerank-cirr-val-subset.md) · [Holistic và per-condition](experiments/2026-12-15-cirr-condition-compare.md)
- **Hiệu năng.** Báo riêng thời gian dựng index từ `index_metadata.json` và chi phí truy vấn. Ghi phần cứng, cách gom batch, độ trễ trung bình, P95 và RAM/VRAM đỉnh. Phân biệt số đo với ước tính khi replay.
- **Báo cáo và demo.** Trích bảng kết quả kèm split, cỡ mẫu và cấu hình. Dùng ComposeSearch Studio để minh họa truy vấn nhiều ảnh và phép tinh chỉnh bằng kết quả trước. [Checklist](report/README.md) · [Lệnh mở demo](../README.md#4-launch-bonus-20-mvp-web-app-composesearch-studio)

Các đối chứng Query Normalizer, attention đa ảnh và loss của DAG head thuộc kế hoạch nghiên cứu. Tra [thiết kế phép thử](three-week-execution-plan.md#3-thí-nghiệm-và-điều-kiện-kết-luận) và [log](experiments/README.md) trước khi đưa vào kết luận.

---

## 6. Phân công

[Kế hoạch ba tuần §4](three-week-execution-plan.md#4-phân-công-và-bàn-giao-song-song) ghi trách nhiệm và đầu ra bàn giao của năm thành viên.

---

## 7. Chạy thử

Xem README để [chạy unit test và demo end-to-end](../README.md#2-quick-verification--unit-tests) hoặc [mở ComposeSearch Studio](../README.md#4-launch-bonus-20-mvp-web-app-composesearch-studio).
