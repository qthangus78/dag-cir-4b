# Thiết kế và định hướng đồ án CS419 — `DAG-CIR-4B`

Tài liệu ghi lý do thiết kế hệ thống Composed Image Retrieval (CIR), ngân sách tham số và các hướng đối chứng cho báo cáo. Xem [kế hoạch ba tuần](three-week-execution-plan.md) để theo dõi công việc và [nhật ký thí nghiệm](experiments/README.md) để tra số đo.

[ADR0020](decisions/0020-shared-candidate-pool-ablation.md) bổ sung BGE50/RRF50/BGE100/union100
và fusion replay từ score cache dùng chung, giữ ngân sách2.555.148.545/3.796.768.770param,
không thêm pretrained model. [Review NewIdeas](research/2026-12-11-new-ideas-review.md) loại
Qwen2.5-VL-3B+BGE (metadata≈4,182B) và hoãn GME/InternVL tới khi có adapter/audit.

T4x2 chuyển sang [native-preserving residual DAG, ADR0019](decisions/0019-t4-native-preserving-dag.md):
BGE427.616.513 + head11.019.776 = **438.636.289param**, stage1 không reranker/teacher.
Hai nhánh λ0/λ1 và native baseline,3seed, chưa có kết quả GPU. RTX6000 giữ ensemble offline.

Thử nghiệm Kaggle mới theo [ADR0018](decisions/0018-separated-kaggle-ensemble-notebooks.md):
đối chứng BGE+Qwen2.555.148.545param và ensemble BGE+Clipstral+Qwen3.796.768.770param,
giữ ngân sách ADR0013. Hai notebook tách offline/online; RTX6000 BF16 fullval,
T4x2 FP16 pilot. Chưa có kết quả GPU cho hai notebook này, chưa thay pipeline chính.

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

Teacher chỉ sinh dữ liệu CIRR train offline được miễn giới hạn tham số theo [ADR 0007](decisions/0007-unrestricted-offline-teachers.md). Bảng dưới vẫn là ngân sách pipeline cuối, gồm model indexing; chưa thay model hoặc giới hạn auditor. [Model teacher lớn đang đề xuất](offline-teacher-plan.md), chưa được chạy.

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
3. **Gate chọn độ sâu rerank.** Gate có thể dùng chênh lệch điểm top-1 và top-5, entropy và cờ phủ định hoặc đa ảnh. P1 tắt tiêu chí entropy. Trong đối chứng giữ nguyên fusion trên shard CIRR val `7/14` gồm 299 truy vấn, P1 chấm trung bình **21,56 thay cho 50 ứng viên** (giảm khoảng **57% lượt chấm**) và `mAP@10` giảm từ **0,6559 xuống 0,6459**. Độ trễ của phép so được ước tính từ cache. [Log đối chứng gate](experiments/2026-12-03-gate-full-top50-control.md#kết-quả)
4. **Trộn điểm và phạt ảnh gần trùng tham chiếu.** Fusion kết hợp tuyến tính điểm tầng 1 đã hiệu chỉnh với xác suất `P(yes)` của reranker, sau đó áp mức phạt theo cấu hình.

### Bảng ngân sách tham số

| Vai trò | Model / module | License | Số tham số | Nguồn số liệu |
| :--- | :--- | :--- | ---: | :--- |
| Backbone tầng 1 | `BAAI/BGE-VL-large` (`MMRet-CLIP-L`) | MIT | 427.616.513 | Đếm bằng PyTorch |
| Ghép nhiều ảnh tầng 1 | `DAG-CIR-MultiRef-Head` | MIT | 10.429.952 | Số khai báo trong ADR |
| Reranker tầng 2 | `Qwen/Qwen3-VL-Reranker-2B` | Apache-2.0 | 2.127.532.032 | Đếm bằng PyTorch |
| **Tổng hai tầng với head tắt** | | | **2.555.148.545** | **63,9%** trần 4B |
| **Tổng hai tầng gồm head** | | | **2.565.578.497** | **64,1%** trần 4B |

Nguồn số tham số và điều kiện kiểm chứng GPU nằm trong [ADR 0003](decisions/0003-model-integration-and-training-fixes.md).

Nhánh thí nghiệm tiếp theo theo [ADR0021](decisions/0021-next-depth-and-residual-rerank.md)
dùng native-residual head11.019.776tham số (thêm zero-projection589.824 so DAG cũ):
BGE + một residual head + Qwen = **2.566.168.321**. Shared experiment tính cả3head
khác seed một lần = **2.588.207.873**, vẫn dưới4B; đây không phải ensemble3head.
Default pipeline ở bảng trên chưa đổi và checkpoint thí nghiệm chưa được promote.

Theo [ADR0022](decisions/0022-public-pretrained-t4-submissions.md), các public job
pretrained-only T4 có budget riêng: BGE+Qwen2.555.148.545; BGE+Clipstral+Qwen3.796.768.770;
BGE+SigLIP2+Qwen3.691.704.243 (SigLIP2=1.136.555.698). Từng job đếm exact lại và
tính cả indexing; không gộp cả3backbone+Qwen. Không head, train hoặc checkpoint mới.

---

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

## Các tổ hợp thử nghiệm local (chưa thay pipeline chính)

Backend QwenReranker2B có thêm [vLLM pilot](decisions/0017-vllm-reranker-pilot.md), chưa đoGPUthực. Giữ BGE/HF, budgetoriginalcheckpoint2.555.148.545; conversionhead đếm lại trong worker và cộng BGE, cap4B không đổi. Không coi vLLM là neuralmodel mới hoặc cộng hai implementation đối chứng thànhensemble.

Xem [ADR0013](decisions/0013-local-retrieval-pipeline-lab.md) và [hướng dẫn lab](../pipeline_lab/README.md). Ngân sách chưa head: Clipstral+Qwen2B **3.369.152.257**; SigLIP2+Qwen2B **3.264.087.730**; BGE+Clipstral+Qwen2B **3.796.768.770**. Model mới Apache2.0, revision cố định trong `pipeline_lab/suite.yaml`; phải đếm thực khi load. Đây là cấu hình thí nghiệm, chưa có bằng chứng thay baseline.
