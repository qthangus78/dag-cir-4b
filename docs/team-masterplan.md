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

### 2.2. Tại sao tập Private Test (`PinPoint`) là "cái bẫy" với các nhóm làm CIR truyền thống?
Đề bài cho phép dùng **[CIRR](https://www.zheyuanliu.me/CIRR/)** làm *Train + Public Test*, nhưng chấm điểm chung cuộc ẩn trên **[PinPoint (Pinterest, 2026)](https://github.com/pinterest/pinpoint-dataset)** (7,635 câu truy vấn gốc, 109,601 ảnh). Nếu chỉ code theo format CIRR thông thường, hệ thống sẽ gãy ở 4 điểm sau trên PinPoint:

1. **`13.4%` là Truy vấn Đa ảnh (*Multi-Image Queries*):** Người dùng đưa vào 2+ ảnh tham chiếu cùng lúc (ví dụ: *"Lấy màu đỏ của ảnh 1 kết hợp họa tiết sọc của ảnh 2"*). Code nào chỉ nhận `1` ảnh sẽ lỗi hoặc mất trắng 13.4% tập test!
2. **`32.8` *Explicit Hard Negatives* trên mỗi truy vấn:** Kho ảnh gài sẵn rất nhiều ảnh "gần đúng nhưng sai bản chất" (ví dụ: ảnh gốc không đổi, hoặc ảnh gối đen trơn thay vì gối trắng sọc đen). Trên bảng baseline của đề, CLIP cộng vector thường bị tụt tới **`77%` `mAP`** vì dính bẫy này!
3. **`16.7%` Truy vấn dạng Câu hỏi & `6` câu diễn đạt lại (*Paraphrases*) mỗi truy vấn:** Ví dụ *"Can you put black vertical stripes on this?"* thay vì câu mệnh lệnh ngắn gọn.
4. **Trung bình `9.1` đáp án đúng (*Multi-Positives*) / truy vấn:** Không chỉ cần tìm trúng Top-1 mà phải xếp đều cả ~9 ảnh đúng lên đầu bảng xếp hạng để tối ưu **`mAP@10`, `mAP@25`, `mAP@50`**.

---

## 3. Ràng buộc của bài thi

PinPoint chỉ dùng để đánh giá (DR-02). Pipeline cuối dùng mô hình open-source và open-weight, có tổng tham số neural tối đa 4B và chạy inference tự động (CR-01 đến CR-05). Xem chi tiết tại [yêu cầu dữ liệu §3](requirements.md#3-yêu-cầu-dữ-liệu-data-requirements) và [ràng buộc hệ thống §4](requirements.md#4-ràng-buộc-hệ-thống-constraint-requirements).

---

## 4. Kiến trúc và ngân sách tham số

Mặc định dùng [Shared Qwen](../configs/shared_qwen_huy_phuc.yaml) để truy hồi bằng FAISS rồi chấm lại đủ 50 ứng viên và trộn điểm. Cấu hình này tắt DAG head và gate. [ADR 0009](decisions/0009-shared-qwen-default.md) ghi phạm vi áp dụng.

### Nhánh BGE và DAG head

Thiết kế dùng BGE-VL và FAISS để lấy tập ứng viên, sau đó dùng Qwen để chấm lại và trộn điểm. DAG head nằm trong thiết kế và được bật trong [`default_4b_pipeline.yaml`](../configs/default_4b_pipeline.yaml). Chế độ nghiêm ngặt của cấu hình này yêu cầu checkpoint đã train. Các lượt P0/P1 được ghi trong [onboarding](onboarding.md#63-những-chỗ-tài-liệu-hoặc-config-lệch-với-thực-tế) chạy với DAG head tắt.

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
3. **Gate chọn độ sâu rerank.** Gate có thể dùng chênh lệch điểm top-1 và top-5, entropy và cờ phủ định hoặc đa ảnh. P1 tắt tiêu chí entropy. Trong đối chứng giữ nguyên fusion trên shard CIRR val `7/14` gồm 299 truy vấn, P1 chấm trung bình **21,56 thay cho 50 ứng viên** (giảm khoảng **57% lượt chấm**) và `mAP@10` giảm từ **0,6559 xuống 0,6459**. Độ trễ của phép so được ước tính từ cache. [Log đối chứng gate](experiments/2026-11-25-p1-heldout-shard7.md#đối-chứng-gate-cùng-fusion)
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

Nhánh [LoRA trên MERIT](decisions/0013-merit-pairwise-lora.md) chỉ phục vụ nghiên cứu. Khi chạy, auditor cộng số tham số adapter thực đo vào ngân sách Shared Qwen trên và dừng nếu vượt 4B. Cấu hình nộp giữ nguyên.

Hai checkpoint dùng giấy phép Apache-2.0. Xem [ADR 0008](decisions/0008-shared-qwen-retrieval-verifier.md) để biết revision và cách audit.

## 5. Chiến lược Chinh phục Điểm Tối đa (`100% + 20% Bonus`)

Xem [kế hoạch ba tuần §3](three-week-execution-plan.md#3-thí-nghiệm-và-điều-kiện-kết-luận) để biết các phép đối chứng được ưu tiên và tiêu chí kết luận.

1. **60% System Performance (Chất lượng + Hiệu năng tính toán):**
   * Codebase đã tách riêng **Offline Indexing Cost** (`build_index.py` lưu vào `index_metadata.json`) và **Online Query Latency + Peak RAM/VRAM** (`SystemProfiler` trong `profiler.py`) đúng từng chữ theo yêu cầu trang 8 của đề bài.
2. **40% Documentation & Technical Report:**
   * Chuẩn bị sẵn 6 thực nghiệm đối chứng (*Ablation Studies*):
     1. Baseline `bge-vl-large` gốc vs `+ Query Normalizer`
     2. Cộng trung bình ảnh vs `+ Multi-Reference Attention`
     3. InfoNCE thường vs `+ Hard-Negative Margin & Orthogonal Repulsion`
     4. Không Rerank vs `Full Top-50 Rerank` vs `Adaptive Gate Rerank` (vẽ biểu đồ đánh đổi *Latency vs mAP@10*)
     5. Phân tích theo nhóm câu hỏi (*Question vs Imperative*, *Single vs Multi-Image*, *Explicit Hard Negatives `ΔmAP`*)
     6. Trực quan hóa các ca thành công & thất bại (*Qualitative Case Studies*).
3. **+20% Điểm Cộng Bonus — Sản phẩm MVP `"ComposeSearch Studio"`:**
   * Đã xây dựng sẵn Web App tương tác bằng **FastAPI + Modern UI** tại `app/server.py`!
   * Hỗ trợ: Chọn nhiều ảnh tham chiếu cùng lúc, tải ảnh ngoài lên, xem trực tiếp thanh điểm Stage-1 vs `P(yes)` Reranker, đo Latency trực tiếp, và đặc biệt là tính năng **"Use as Next Reference"** (*Truy vấn tinh chỉnh lặp nhiều bước — Multi-turn Conversational Shopping*).

---

## 6. Phân công

[Kế hoạch ba tuần §4](three-week-execution-plan.md#4-phân-công-và-bàn-giao-song-song) ghi trách nhiệm và đầu ra bàn giao của năm thành viên.

---

## 7. Chạy thử

Xem README để [chạy unit test và demo end-to-end](../README.md#2-quick-verification--unit-tests) hoặc [mở ComposeSearch Studio](../README.md#4-launch-bonus-20-mvp-web-app-composesearch-studio).
