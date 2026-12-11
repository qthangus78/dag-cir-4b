2. **Bằng chứng từ Bảng Baseline (Table 3):** Trên tập PinPoint, mọi phương pháp khi kết hợp thêm **Reranking** đều tăng vọt hiệu năng (ví dụ: `MMRet-CLIP-L` tăng $\text{mAP}@10$ từ `0.178` lên `0.236` và giảm tỷ lệ dính hard negative $\Delta\text{mAP}$ từ `10.89%` xuống `3.45%`; `MMRet-MLLM-S1 + Reranking` đạt đỉnh `0.290`).


3. **Ràng buộc kỹ thuật & Thời gian:** Tổng tham số của tất cả neural models chạy ở bước inference **$\le 4\text{B}$**, **cấm tuyệt đối gọi API của các mô hình đóng (OpenAI, Claude, Gemini...)** kể cả lúc xử lý dữ liệu (Mục 5 yêu cầu chỉ dùng mô hình *open-source-and-weight* có license hợp lệ), và hạn chót nộp bài trên Codabench là **23/12/2026** (còn 12 ngày).



Dưới đây là **3 kiến trúc Pipeline tối ưu nhất** (đều đảm bảo tổng tham số $\le 4\text{B}$ và giải quyết được khoảng cách giữa CIRR và PinPoint) để nhóm lựa chọn theo tài nguyên GPU hiện có.

---

### Pipeline 1 (Khuyên dùng nhất): Two-Stage Coarse-to-Fine (Bi-Encoder + VLM Reranker)

Đây là kiến trúc bám sát kết quả tốt nhất trên bảng Benchmark của PinPoint (`MMRet + Reranking`), tối ưu trực tiếp cho trọng số 70% ở Top-10 và xử lý tốt truy vấn đa ảnh.

* **Tổng tham số:** **~3.43B** ($\le 4\text{B}$)
* **Giai đoạn 1 — Fast Bi-Encoder Retriever (~0.43B params):**
* **Backbone:** Dùng sẵn checkpoint chuyên biệt cho CIR như **`MMRet-CLIP-L`** (~428M) hoặc **`MagicLens-CLIP-L`** (~428M) (đã được pre-train trên hàng triệu cặp CIR nên kháng domain shift tốt hơn CLIP thường).
* Xử lý đa ảnh (Multi-image queries - 13.4% trên PinPoint): Nếu truy vấn có $N$ ảnh tham chiếu, trích xuất embedding của từng ảnh rồi dùng *Attention Pooling* hoặc *Weighted Average* trước khi đưa qua lớp Fusion với text.


* **Đầu ra:** Truy xuất nhanh **Top-50** (hoặc Top-100) ứng viên từ gallery bằng FAISS.


* **Giai đoạn 2 — VLM Cross-Encoder Reranker (~3.0B params):**
* **Backbone:** **`Qwen2.5-VL-3B-Instruct`** (3.0B) hoặc **`InternVL2.5-2B`** (2.2B) fine-tune bằng LoRA (sau đó merge weight LoRA vào base model để không phát sinh thêm tham số).
* **Cơ chế hoạt động:** Đưa đồng thời `[Ảnh tham chiếu 1, (Ảnh tham chiếu 2...), Câu truy vấn, Ảnh ứng viên]` vào chung một ngữ cảnh (VLM thế hệ mới hỗ trợ multi-image input tự nhiên). Fine-tune mô hình phân loại nhị phân (lấy xác suất token `Yes` vs `No`) để chấm điểm lại Top-50 ứng viên từ Giai đoạn 1.
* **Tại sao thắng trên PinPoint:** Reranker nhìn thấy trực tiếp cả ảnh gốc và ảnh ứng viên cùng lúc nên dễ dàng loại bỏ các **Hard Negatives** (những ảnh giống màu sắc/bố cục nhưng sai vật thể hoặc sai điều kiện phủ định) — điểm yếu chí mạng của Bi-Encoder.



---

### Pipeline 2 (Gọn nhẹ, tốc độ inference nhanh): Universal MLLM Embedder + Ensemble

Nếu nhóm lo ngại giai đoạn Reranking chạy chậm khi gallery/query lớn và muốn hệ thống đơn giản, độ trễ thấp để ăn điểm tiêu chí *Computational efficiency* (Mục 8).

* **Tổng tham số:** **~2.6B – 3.5B** ($\le 4\text{B}$)
* **Mô hình chính (~2.2B – 3.0B):** Sử dụng các MLLM đã được huấn luyện theo hướng Multimodal Embedding như **`GME-Qwen2-VL-2B-Instruct`** (~2.2B) hoặc **`VLM2Vec-Qwen2VL-2B`** (~2.2B) (hoặc tự fine-tune `Qwen2.5-VL-3B` với InfoNCE Loss + Hard Negative Mining).
* MLLM mã hóa trực tiếp tổ hợp `(1 hoặc nhiều ảnh tham chiếu + câu hỏi/câu phủ định phức tạp)` thành một vector duy nhất, còn toàn bộ Gallery được encode offline thành vector trước.


* **Kết hợp Ensemble (~0.43B):** Cộng có trọng số (ví dụ $0.75 \times \text{Score}_{\text{GME-2B}} + 0.25 \times \text{Score}_{\text{MMRet-CLIP-L}}$) với tổng tham số chỉ **~2.63B**.
* **Ưu điểm:** Không cần chạy cross-attention từng cặp ở lúc test, độ trễ mỗi query chỉ tính bằng mili-giây (rất lợi khi viết báo cáo mục Latency/Peak Memory), đồng thời MLLM hiểu ngữ nghĩa câu hỏi (16.7% PinPoint) và đa ảnh tốt hơn hẳn CLIP.



---

### Pipeline 3 (Tận dụng thế mạnh Text-Bridge): VLM Query Rewriter + Hybrid Dual-Encoder

Trong Bảng 3 của đề bài, phương pháp **`GPT-5-Text - Premerge`** đạt tới **`0.266` $\text{mAP}@10$** (cao nhất trong nhóm không dùng Reranking). Ý tưởng là biến bài toán CIR khó thành bài toán tìm kiếm ảnh bằng mô tả chi tiết của ảnh đích.

* **Tổng tham số:** **~3.4B – 3.8B** ($\le 4\text{B}$)
* **Bước 1 — Target Description Generator (~3.0B):** Fine-tune **`Qwen2.5-VL-3B-Instruct`** trên tập dữ liệu tổng hợp để nhận đầu vào `[Ảnh tham chiếu + Lệnh chỉnh sửa]` và sinh ra **mô tả văn bản chi tiết của ảnh đích mong muốn** (giữ nguyên các thuộc tính không đổi từ ảnh gốc, thay thế các thuộc tính được yêu cầu).
* **Bước 2 — Dual-Path Retrieval (~0.43B – 0.87B):** Dùng **`SigLIP-SO400M`** (~878M) hoặc **`MMRet-CLIP-L`** (~428M) tính độ tương đồng kết hợp giữa:
1. *Text-to-Image:* Vector của đoạn mô tả ảnh đích vừa sinh ra $\leftrightarrow$ Vector ảnh trong Gallery.
2. *Composed-to-Image:* Vector tổng hợp truyền thống $\leftrightarrow$ Vector ảnh trong Gallery.


* **Lưu ý quan trọng:** Tuyệt đối **không** dùng VLM để sinh caption cho Gallery ở lúc chạy Private Test nếu VLM đó làm tổng tham số vượt 4B (vì Gallery của Private Test chỉ có lúc chấm bài). Chỉ dùng VLM cho phía Query và để CLIP/SigLIP encode ảnh Gallery.

---

### Chiến lược "Chữa bệnh lệch Domain" (CIRR $\rightarrow$ PinPoint) bằng Data Engineering

Vì giảng viên **không giới hạn mô hình/công cụ ở khâu xử lý dữ liệu** (chỉ cần là mô hình open-weight, không dùng API thương mại), đây chính là đòn bẩy lớn nhất để nhóm vượt các đội chỉ train thuần trên CIRR:

1. **Mở rộng sang miền Thương mại & Đời sống (Domain Adaptation):**
* CIRR chỉ là ảnh đời thực ngẫu nhiên (NLVR2), trong khi PinPoint là 23 danh mục thương mại/phong cách sống (thời trang, nội thất, làm đẹp...).


* Hãy kết hợp thêm các bộ dữ liệu mở được phép dùng (Mục 4) như **FashionIQ** (thời trang) và một phần **ABO (Amazon Berkeley Objects)** hoặc **LAION** (đồ gia dụng, nội thất) để fine-tune. Nhớ khai báo đầy đủ tên và license các bộ dữ liệu này trong báo cáo.




2. **Dùng VLM lớn (7B–32B open-weight) để tái cấu trúc nhãn CIRR theo chuẩn PinPoint:**
* **Khai phá Đa đáp án (Multi-Positives) & Hard Negatives:** CIRR chỉ gán 1 đáp án đúng (`target_hard`), khiến nhiều ảnh đúng khác trong tập train bị phạt oan. Hãy dùng một VLM mạnh (như `Qwen2.5-VL-7B` hoặc `32B` chạy offline trên Kaggle/Colab) để chấm lại Top-20 ảnh gần nhất trong CIRR: ảnh nào thực sự thỏa mãn caption thì chuyển thành **Soft Positive**, ảnh nào giống ảnh gốc nhưng sai điều kiện text thì đánh dấu làm **Explicit Hard Negative** để đưa vào hàm loss (Contrastive Loss với Hard Negatives).
* **Tổng hợp Truy vấn Đa ảnh (Multi-Image Queries - 13.4%):** Lấy 2 ảnh từ cùng một danh mục, dùng VLM trích xuất vật thể từ ảnh 1 và màu sắc/chất liệu/bối cảnh từ ảnh 2, sau đó sinh câu truy vấn kết hợp (ví dụ: *"Tìm sản phẩm có kiểu dáng như ảnh 1 nhưng dùng họa tiết của ảnh 2"*).
* **Đa dạng hóa Paraphrase & Dạng câu hỏi (16.7% Question-format):** Dùng LLM mở (như `Qwen2.5-14B` / `Llama-3.1-8B`) viết lại các câu lệnh cộc lốc của CIRR thành 5–6 biến thể: câu hỏi (*"Can you find..."*), câu phủ định (*"without stripes"*), và câu mô tả tự nhiên để giảm chỉ số nhạy cảm ngôn ngữ (`Ling. Sens.`).
