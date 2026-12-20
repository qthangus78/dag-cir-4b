# Attention hai chiều và LoRA cho Qwen3-VL-Embedding-2B

**17/12/2026 · Đề xuất nghiên cứu cho stage 1 · Chưa chạy thử nghiệm**

**Câu hỏi chính** — Khi mã hóa ảnh tham chiếu trước câu mô tả thay đổi, việc cho các token ảnh nhìn thấy cả câu có giúp đưa ảnh đích vào top 50 thường xuyên hơn không? Nếu có, liệu chỉ cần điều chỉnh nhánh truy vấn để vẫn dùng được index ảnh hiện tại?

## Hai cách dùng chung backbone

| Phương án | Truy vấn (ảnh + câu thay đổi) | Gallery (ảnh) | Chi phí và rủi ro |
| --- | --- | --- | --- |
| Đối xứng | Attention hai chiều + LoRA | Attention hai chiều + cùng LoRA | Hai nhánh cùng học. Phải mã hóa lại gallery theo checkpoint |
| Bất đối xứng | Attention hai chiều + LoRA | Causal, đóng băng, tắt LoRA | Có thể lưu sẵn vector ảnh và bỏ backward qua gallery. Hai nhánh có thể lệch không gian biểu diễn |

Biến thể bất đối xứng là giả thuyết riêng cần kiểm chứng. Chỉ tái sử dụng index khi toàn bộ cách mã hóa gallery giữ nguyên, gồm trọng số, tiền xử lý, mask, pooling và chuẩn hóa. Kiểm tra lại vector trên một mẫu ảnh trước khi dùng cache.

## Cấu hình thử đầu tiên

- Đóng băng vision encoder và token embeddings. Kiểm tra mask thực tế của checkpoint gốc trước khi đặt tên baseline. Thử attention hai chiều trong từng mẫu ở cả 28 lớp decoder, vẫn che padding và ngăn tương tác giữa các mẫu.
- Gắn LoRA vào các phép chiếu Q, K, V, O. Thử rank 16 trước, cân nhắc 32 nếu đủ thời gian. Dự kiến BF16, 2–3 epoch.
- Lấy trạng thái token hợp lệ cuối cùng, chuẩn hóa L2 vector 2.048 chiều rồi tìm top 50 bằng FAISS. Giữ causal attention cho reranker dự đoán yes/no. Khi dùng chung trọng số, tắt adapter truy hồi lúc rerank.
- Thay mask không thêm tham số. Trước khi chọn cấu hình cuối, kiểm kê toàn bộ trọng số và adapter bằng `PipelineComplianceAuditor`, xác nhận tổng ≤ 4B và lập ADR nếu đổi bộ model hoặc ngân sách.

### InfoNCE một chiều từ truy vấn đến ảnh

Với truy vấn $q_i$, ảnh đích $p_i$, nhiệt độ $\tau$ và tập ứng viên $C_i$, tối ưu

$$
\mathcal L_i = -\log
\frac{\exp(\mathrm{cos}(q_i,p_i)/\tau)}
{\sum_{c\in C_i}\exp(\mathrm{cos}(q_i,c)/\tau)}.
$$

Đưa ảnh đích trong batch, ảnh tham chiếu và các mẫu âm khó vào tập ứng viên. Khử trùng theo ID, giữ ảnh đích đúng một lần và loại các ảnh dương khác đã biết khỏi tập âm của từng truy vấn.

Ví dụ, với yêu cầu “đổi chó đen thành chó trắng, giữ nguyên nền cỏ”, ảnh gốc giúp phạt trường hợp bỏ qua thay đổi màu lông. Ảnh chó trắng trong nhà giúp phạt trường hợp đổi đúng màu nhưng làm mất bối cảnh.

## Kế hoạch cho 9 giờ trên RTX PRO 6000

Đo tốc độ train và thời gian dựng index trước khi chốt số epoch. Chạy theo thứ tự dưới đây với cùng dữ liệu, seed, cách lấy mẫu âm và ngân sách cập nhật cho các lượt LoRA.

| ID | Attention truy vấn / gallery | LoRA | Pooling | Mục đích |
| --- | --- | --- | --- | --- |
| E0 | Causal / causal | Tắt | Cuối | Mốc đóng băng |
| E1 | Causal / causal | Dùng chung | Cuối | Đo tác dụng của fine-tuning |
| E3 | Hai chiều / hai chiều | Dùng chung | Cuối | So với E1 để tách tác dụng của mask |
| E2 | Hai chiều / causal | Chỉ truy vấn | Cuối | So với E3 để đánh giá chất lượng và chi phí khi giữ gallery cố định |
| E4 | Hai chiều / hai chiều | Dùng chung | `<EMB>` | Nếu còn giờ, so với E3 để đo tác dụng của token riêng |
| E5 | Hai chiều / hai chiều | Dùng chung | Cuối | Nếu còn giờ, thêm self-distillation và so với E3 |

E2 và E3 thay đổi cả mask lẫn vị trí bật LoRA. Nếu cần tách riêng hiệu ứng của mask truy vấn, bổ sung một lượt causal / causal với LoRA chỉ ở truy vấn và cùng gallery cố định như E2.

Chỉ huấn luyện và khai thác mẫu âm trên **CIRR train**. Đánh giá trên **CIRR val**, không dùng PinPoint để chọn cấu hình.

- Ưu tiên **Recall@50 trước rerank** vì reranker chỉ xếp lại các ứng viên đã lọt vào top 50. Đối chiếu thêm R@1 để xem thứ hạng đầu có cải thiện không.
- Ghi Recall@K, mAP@K với K ∈ {1, 5, 10, 25, 50} và điểm tổng CS419. Giữ nguyên reranker khi so sánh kết quả cuối.
- Đo độ trễ và VRAM đỉnh theo truy vấn riêng với thời gian và bộ nhớ dựng index offline. Ghi thêm thời gian train để lượng hóa lợi ích của E2.

## Cơ sở tham khảo

Các số liệu dưới đây được ghi lại từ nội dung đề xuất, chưa đối chiếu bản gốc. Cần kiểm tra trước khi trích vào báo cáo.

- [CoCo-IR, bảng 4](https://arxiv.org/pdf/2608.05149#page=14) là động lực chính. Với loss một chiều và token `<EMB>` giữ nguyên, TIE được báo cáo tăng CIRR R@1 từ 33,9 lên 37,7 (**+3,8 điểm phần trăm**) khi chuyển sang attention hai chiều. Backbone Gemma3-4B và quy mô huấn luyện khác đáng kể, nên chưa thể dự báo mức tăng trên Qwen 2B.
- [Nemotron ColEmbed V2](https://arxiv.org/abs/2602.03992) gợi ý cách áp dụng trên họ Qwen3-VL cho truy hồi tài liệu bằng nhiều vector. Cần kiểm chứng riêng cho CIR dùng một vector.
- [CoCoA](https://arxiv.org/abs/2603.01471) gợi ý warm-up bằng dự đoán token bị che và tái tạo ảnh nếu fine-tuning trực tiếp sau đổi mask gặp khó khăn. Ưu tiên thử trực tiếp trước trong quỹ 9 giờ.
- [DeKR, bảng 2](https://openaccess.thecvf.com/content/CVPR2025/papers/Cui_Incorporating_Dense_Knowledge_Alignment_into_Unified_Multimodal_Representation_Models_CVPR_2025_paper.pdf#page=6) ghi nhận xu hướng khác nhau giữa ảnh và video, nên giữ đối chứng causal. Xem thêm [NV-Embed](https://arxiv.org/abs/2405.17428) và [LLM2Vec](https://arxiv.org/abs/2404.05961) về chuyển decoder thành encoder.

## Hướng khác — Học quan hệ giữa ảnh tham chiếu, câu thay đổi và ứng viên

Có thể giữ nguyên hai checkpoint Qwen và chỉ huấn luyện một mạng nhỏ trên các vector đã mã hóa. Câu hỏi lúc này là **ảnh đích bị bỏ sót khi tìm kiếm hay đã có trong danh sách nhưng bị xếp quá thấp?**

[Benchmark ngày 12/12 trên 4.181 truy vấn CIRR val](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) cho kết quả sau.

| Cách xếp hạng | R@1 | R@10 | R@50 | mAP@10 |
| --- | ---: | ---: | ---: | ---: |
| Cosine của Qwen Embedding | 48,39% | 87,20% | 97,08% | 61,00% |
| Qwen Reranker | 49,08% | 88,09% | 97,08% | 62,26% |
| Trộn điểm hiện tại | 52,16% | 89,40% | 97,08% | 64,79% |

Sau trộn điểm, khoảng **44,92%** truy vấn có ảnh đích ở hạng 2–50 và **2,92%** có ảnh đích ngoài top 50. Vì vậy, ưu tiên thử mạng chấm điểm sau FAISS. Các tỷ lệ này mô tả vị trí ảnh đích trên CIRR val, chưa cho biết mạng mới có thể sửa được bao nhiêu trường hợp.

### Lấy vector và điểm ở đâu trong Qwen?

Các ảnh tham chiếu đi qua cùng một vision encoder và merger. Câu thay đổi đi qua tokenizer và lớp embedding văn bản. Decoder xử lý chung chuỗi token ảnh và văn bản. Lấy hidden state của token hợp lệ cuối rồi chuẩn hóa L2 để được vector truy vấn $q$ có 2.048 chiều.

- Mã hóa từng ảnh gallery riêng để lấy $c$. FAISS dùng tích vô hướng $q^\top c$ để tìm 50 ứng viên sau khi loại ảnh tham chiếu.
- Mạng mới còn cần vector riêng $r_i$ của từng ảnh tham chiếu và $t$ của câu thay đổi. Có thể tra $r_i$ trong cache nếu cách mã hóa trùng khớp. Tính thêm chi phí mã hóa riêng văn bản và các ảnh thiếu trong cache vào độ trễ truy vấn.
- Qwen Reranker đã có điểm khớp $s_\mathrm{ver}=\sigma(\ell_\mathrm{yes}-\ell_\mathrm{no})$ khi xem cả truy vấn và ảnh ứng viên. Cần đo xem điểm học từ các vector có bổ sung thông tin cho verifier hay có thể thay thế nó để giảm thời gian chạy.

### A. Điều chỉnh truy vấn trước FAISS

Mạng học phần hiệu chỉnh $z$ từ ảnh tham chiếu và câu thay đổi. Với một ảnh, dùng

$$
z = \mathrm{RN}_A(r_1,t,q), \qquad
q' = \frac{q+\alpha z}{\|q+\alpha z\|_2}.
$$

Huấn luyện bằng InfoNCE ở phần trên với $q'$ thay cho $q$. Giữ nguyên gallery và so với $\alpha=0$ trên cùng index. **R@50 trước rerank** là chỉ số chính. Đếm riêng số truy vấn đưa được ảnh đích vào top 50 và số truy vấn làm rơi ảnh đích khỏi top 50. Đây là hướng nên thử nếu muốn cải thiện độ bao phủ mà vẫn đóng băng decoder.

### B. Chấm từng ứng viên sau FAISS

Ví dụ, với ảnh chó trắng trên cỏ và yêu cầu “đổi lông thành đen, giữ nguyên nền cỏ”, ảnh chó trắng trên cỏ giữ đúng nền nhưng bỏ qua thay đổi. Ảnh chó đen trong nhà đổi đúng màu nhưng mất nền. Đưa cả hai kiểu mẫu âm khó vào tập huấn luyện để kiểm tra mạng có học được đồng thời hai điều kiện hay không.

```mermaid
flowchart TD
    Q["Qwen đóng băng → q"] --> F["FAISS top 50"]
    F --> C["Vector ứng viên c"]
    F --> S["Điểm cosine"]
    F --> V["Qwen Reranker trên ảnh ứng viên và truy vấn gốc"]
    C --> R["Relation Network"]
    Q --> R
    T["Vector riêng của ảnh tham chiếu và câu thay đổi"] --> R
    R --> H["Matching Head"]
    H --> M["Trộn điểm và phạt ảnh gần trùng"]
    S --> M
    V --> M
    M --> K["Top K"]
```

Với một ảnh tham chiếu $r$, bắt đầu bằng phép ghép $[r,t,q,c]$. Sau đó thêm từng nhóm đặc trưng để đo đóng góp riêng.

| Đặc trưng | Giả thuyết cần kiểm tra |
| --- | --- |
| $|c-r|,\ c\odot r$ | So sánh ứng viên với ảnh gốc để nhận biết thuộc tính được giữ lại |
| $|q-c|,\ q\odot c$ | Đo độ khớp với yêu cầu tổng hợp theo từng chiều |
| $(c-r)\odot t$ | Kiểm tra hướng thay đổi từ ảnh gốc sang ứng viên có phù hợp với câu hay không |

$\odot$ là phép nhân từng phần tử. Không có gì đảm bảo hiệu hai vector ảnh biểu diễn đúng thao tác mô tả bằng lời. So sánh hai lượt chỉ khác nhau ở việc bật hoặc tắt nhóm cuối.

Một cấu hình thử gọn là dùng chung phép chiếu tuyến tính từ 2.048 xuống 256 chiều cho cả bốn vector, rồi tính các đặc trưng trên vector đã chiếu. Ghép chín khối thành 2.304 chiều. Relation Network dùng hai lớp 1.024 và 256 chiều với GELU, thêm dropout sau GELU đầu. Matching Head ánh xạ 256 chiều thành logit $u_c$, cho điểm $s_\mathrm{rel}(c)=\sigma(u_c)$. Cấu hình một ảnh này có **3.147.521 tham số** nếu mỗi lớp tuyến tính có bias.

Theo [ADR 0008](../decisions/0008-shared-qwen-retrieval-verifier.md), hai checkpoint dùng chung một phần trọng số có 3.536.942.080 tham số duy nhất. Cộng mạng trên được 3.540.089.601, chưa tính LoRA hay attention nhiều ảnh. Khi triển khai, đăng ký và đo lại toàn bộ pipeline bằng `PipelineComplianceAuditor` trước khi chốt phương án.

### Mở rộng cho nhiều ảnh tham chiếu

Với yêu cầu “giữ con chó ở ảnh 1, thêm kính đỏ như ảnh 2”, cần phân biệt ảnh cung cấp chủ thể và ảnh cung cấp phụ kiện. Đưa vị trí ảnh vào mỗi nhánh, dùng chung mạng để tạo $h_i$ cho từng cặp ảnh tham chiếu và ứng viên, rồi tổng hợp trước Matching Head.

$$
h_i=\mathrm{RN}_B(r_i,t,q,c,e_i),\qquad
a_i=\mathrm{softmax}_i(g(h_i,t,q)),\qquad
h=\sum_i a_i h_i.
$$

$e_i$ mã hóa vị trí ảnh. Che các vị trí đệm khi tính softmax. So sánh với trung bình các $h_i$ trên cùng tập nhiều ảnh có nhãn hợp lệ. Kiểm tra riêng các ứng viên chỉ thỏa điều kiện từ một ảnh. Với một ảnh, $a_1=1$ nên kết quả CIRR một ảnh chưa kiểm chứng được lợi ích của attention nhiều ảnh.

### Huấn luyện và trộn điểm

Khai thác top 50 trên **CIRR train** bằng Qwen đóng băng. Loại ảnh tham chiếu, ảnh đích và mọi ảnh dương đã biết khỏi tập âm. Lưu ý có thể còn ảnh phù hợp chưa được gán nhãn. Nếu thiếu ảnh đích, thêm nó vào nhóm ứng viên **chỉ khi train**. Khi đánh giá, giữ nguyên danh sách do FAISS trả về.

Thử loss xếp hạng trên từng nhóm trước, rồi thêm binary cross-entropy (BCE) để kiểm tra tác dụng của giám sát từng cặp. Với ảnh đích $p$, tập ứng viên $C$ và nhãn $y_c$,

$$
\mathcal L =
-\log\frac{\exp(u_p)}{\sum_{c\in C}\exp(u_c)}
+\frac{\lambda}{|C|}\sum_{c\in C}\mathrm{BCEWithLogits}(u_c,y_c).
$$

Khi suy luận, giữ cách chuẩn hóa min–max điểm retrieval và chỉ trừ mức phạt ảnh gần trùng một lần.

$$
S(c)=w_r\,s_\mathrm{ret}^{\mathrm{norm}}(c)
+w_m\,s_\mathrm{rel}(c)+w_v\,s_\mathrm{ver}(c)-P_\mathrm{clone}(c).
$$

Chọn trọng số không âm có tổng bằng 1 trên **CIRR val**. Với $w_v=0$, bỏ hẳn lượt gọi verifier khi đo tốc độ. Không dùng PinPoint để train, khai thác mẫu âm hay chọn tham số.

### Thứ tự thử nghiệm độc lập với E0–E5

| ID | Cấu hình | Câu hỏi cần trả lời |
| --- | --- | --- |
| R0 | Cosine | Thứ hạng ban đầu ra sao? |
| R1 | Trộn cosine và verifier như benchmark | Mốc chất lượng và độ trễ hiện tại là bao nhiêu? |
| R2 | Cosine + mạng B, bỏ verifier | Tiết kiệm bao nhiêu thời gian và thay đổi chất lượng thế nào so với R1? |
| R3 | Cosine + mạng B + verifier | Điểm quan hệ có cải thiện R1 khi giữ nguyên tập ứng viên? |
| R4 | Mạng A trước FAISS | Có tìm thêm được ảnh đích so với R0? |

Dùng cùng danh sách top 50 cho R0–R3. R@50 phải giữ nguyên nếu chỉ đổi thứ tự. So sánh **R@1, mAP@10 và điểm CS419**, đồng thời đếm số lần sửa đúng và làm sai top 1 so với R1. Đo độ trễ trung bình, p95 và VRAM đỉnh theo truy vấn, tách khỏi chi phí dựng index. Mốc **1,182 giây/truy vấn** của benchmark chỉ gồm verifier và trộn điểm. Đo cả pipeline khi kết luận R2 nhanh hơn bao nhiêu.

R2–R4 là đề xuất chưa chạy. Thử riêng trên Qwen gốc trước khi kết hợp với LoRA để xác định phần cải thiện đến từ đâu.
