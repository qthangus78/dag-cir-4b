# Lượt thử đổi embedder Stage 1 sang WeMM-Embedding-2B

Ngày 25/12/2026 · Kế hoạch và mã đã sẵn sàng. **Chưa chạy lượt thử trên Visual và CIRCO.** Đã đo [1.000 câu](../experiments/2026-12-26-wemm-pinpoint-1000.md) và [đủ 7.635 câu PinPoint](../experiments/2026-12-26-wemm-pinpoint-full.md) để báo cáo. Sau [lượt thử MegaPairs](../experiments/2026-12-25-megapairs-pilot.md), nhóm dừng kế hoạch train LoRA truy vấn v2 và reranker V11 để thử WeMM.

**Quyết định ngày 26/12 (Thắng):** chọn WeMM thay Qwen ở Stage 1 theo số công bố trong bảng dưới. Lượt đo trên tập val không còn là điều kiện để chọn. Quyết định này được đưa ra sau khi đã biết WeMM + V10 cao hơn Qwen + V10 0,0100 Overall trên PinPoint. Báo cáo cần nêu rõ trình tự đó, vì [ADR 0016](../decisions/0016-pinpoint-evaluation.md) cấm chọn phương pháp theo điểm PinPoint. Nhóm đã ghi [ADR 0027](../decisions/0027-wemm-v10.md). Cách tính tham số còn chờ TA xác nhận.

**Mục đích của lượt thử (không bắt buộc):** biết WeMM có tìm được ứng viên tốt hơn embedder đang dùng hay không. Reranker V10 và độ sâu 100 ảnh ([ADR 0026](../decisions/0026-rerank-100-candidates.md)) giữ nguyên.

## Vì sao đổi hướng

- **Train tiếp reranker không còn nhiều lợi.** Trên MegaPairs, V10 đã thu hẹp 65% khoảng cách KL tới 8B, nhưng MRR không tăng so với bản gốc: 0,6641 và 0,6679. [Log thử MegaPairs](../experiments/2026-12-25-megapairs-pilot.md)
- **Stage 1 bỏ sót ảnh đúng mà V10 không cứu được.** Trên 512 câu Visual ngoài CIRR, dù V10 đã chấm 100 ảnh, 13% ảnh đúng vẫn không vào 50 ảnh trả về: MERIT 26%, LaSCo 35%, FashionIQ 14%. Phân tích lỗi trên PinPoint cũng cho thấy điểm yếu này ([log 24/12](../experiments/2026-12-24-pinpoint-gap-diagnosis.md)).
- **Stage 1 tốt hơn thì điểm cuối tốt hơn.** Bảng 3 của [paper PinPoint](https://arxiv.org/html/2603.04598) dùng một reranker cho nhiều Stage 1. Đổi MMRet-CLIP-L sang MMRet-MLLM-S1 thì mAP@10 của Stage 1 tăng 0,178 → 0,224, điểm sau rerank tăng 0,236 → 0,290.

| Recall@1 trên MMEB, theo [OpenEmbed](https://arxiv.org/html/2612.02432v1) | Qwen3-VL-Embedding-2B (đang dùng) | WeMM-Embedding-2B | Qwen3-VL-Embedding-8B |
| :--- | ---: | ---: | ---: |
| FashionIQ | 38,3 | **47,6** | 44,3 |
| CIRR | 65,3 | **71,1** | 74,7 |

Trên phần ảnh của MMEB-v2, WeMM-Embedding-2B đạt 79,6 và Qwen3-VL-Embedding-2B đạt 75,0, theo [trang model WeMM](https://huggingface.co/tencent/WeMM-Embedding-2B) (nhóm WeMM tự công bố).

Ngày 25/11 nhóm loại WeMM vì trang tải còn khóa. Nay [trang model](https://huggingface.co/tencent/WeMM-Embedding-2B) đã mở, giấy phép Apache-2.0.

## Cách đo

| | Bên hiện tại | Bên mới |
| :--- | :--- | :--- |
| Stage 1 | Qwen3-VL-Embedding-2B | WeMM-Embedding-2B, từ vựng đã cắt |
| Reranker | V10 | V10, từ vựng đã cắt |
| Độ sâu, α | 100 ảnh, 0,8 | 100 ảnh, 0,8 |
| Tổng tham số | 3.571.807.232 | 3.956.665.152 |

- **Tập val gộp (1.303 câu):** Visual 1.212 cộng 91 câu CIRCO val mới. CIRCO val có 220 câu: bỏ 69 câu V10 đã học, 60 câu đã nằm trong Visual.
- **Ảnh để tìm (62.334 ảnh):** 32.334 ảnh cũ cộng 30.000 ảnh COCO, xem mục [Nguồn gốc tập val gộp](#nguồn-gốc-tập-val-gộp). Các ảnh này chỉ vào bộ ảnh tìm kiếm, không được chèn vào top 100 của reranker.
- **Việc còn lại:** notebook thử WeMM hiện vẫn tự gộp tập bằng Qwen theo cách cũ. Phải sửa cho nó đọc tập đã chốt rồi mới được chạy.
- **Bước kiểm tra lại (nếu chạy lượt thử):** khi WeMM đạt trên tập gộp thì đo 151 câu CIRCO trên đủ 123.403 ảnh.
- Không đọc PinPoint: notebook bỏ qua thư mục kết quả PinPoint của lượt embedder cũ.
- **Câu chỉ dẫn cho WeMM:** thử hai câu, một theo bài CIRR trong bộ đo chính thức, một theo pipeline hiện tại. Chọn bằng Recall@100 trên 700 câu CIRR. Tiêu chí đọc kết quả bên dưới không dùng nhóm này.
- **Ngưỡng phạt ảnh trùng:** chỉnh cho WeMM sao cho số cặp ảnh bị phạt bằng số cặp ở ngưỡng 0,965 hiện tại. Bước này không dùng nhãn.

**Tiêu chí đọc kết quả.** Đây từng là luật nhận WeMM, chốt ngày 25/12 và bỏ ngày 26/12 theo quyết định ở đầu tài liệu, khi chưa có điểm WeMM nào trên Visual hay CIRCO. Notebook thử vẫn tính theo hai điều kiện trên Overall sau V10:

1. Trên 603 câu ngoài CIRR của tập gộp, mức tăng có cận dưới 95% lớn hơn 0. Khoảng tin cậy gom theo ảnh tham chiếu, riêng i-CIR gom theo vật thể.
2. Trên 151 câu CIRCO với đủ 123.403 ảnh, mức tăng không âm.

Với 151 câu CIRCO, điều kiện 2 chỉ xét mức tăng trung bình vì mẫu nhỏ. Nếu điều kiện 1 không đạt, notebook dừng và WeMM không phải mã hóa đủ 123.403 ảnh.

Các điểm cần nhớ khi đọc kết quả:

- **Ảnh COCO do CLIP chọn,** một model ngoài hai bên được so. Cách cũ để Qwen chọn sẽ nghiêng về WeMM, vì bộ ảnh có đủ ảnh Qwen dễ nhầm nhưng thiếu ảnh riêng WeMM dễ nhầm. CLIP vẫn có thể bỏ sót ảnh khó của cả hai, nên giữ điều kiện 2.
- **Hai điều kiện không hoàn toàn độc lập,** vì cả 151 câu CIRCO có trong cả hai, chỉ khác bộ ảnh.
- **Điểm của tập gộp không so được với các lượt đo Visual 1.212 cũ,** vì bộ ảnh lớn hơn. Hai embedder đều được đo lại trên tập gộp. Nhóm `earlier_non_CIRR` là 512 câu cũ ngoài CIRR, nhóm `new` là 91 câu mới. Hai nhóm này chỉ để xem.
- **Trên Visual, CIRCO và i-CIR gần chạm trần** (98–99% ảnh đúng đã vào 50 ảnh trả về), nên mức tăng ở đó chủ yếu đến từ FashionIQ, MERIT và LaSCo. CIRCO với 123.403 ảnh mới là phép thử miền lạ.

## Nguồn gốc tập val gộp

Bản đã dựng nằm trong `data/cir/val/` trên máy nhóm, chỉ dùng để đánh giá. Dùng `CIRRDataset("data/cir/val", split="val")` để đọc tập này. Từ 27/12/2026 tập có 1.403 câu và 62.434 ảnh, vì thêm 100 câu LaSCo giữ riêng. Các bước dưới đây mô tả bản 1.303 câu. Nhóm đã bỏ các script dựng tập này sau khi đóng gói.

1. [CLIP ViT-B/32 của LAION](https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K) (MIT, revision `1a25a446712ba5ee05982a381eed697ef9b435cf`) mã hóa 123.403 ảnh COCO unlabeled2017. CLIP chỉ dùng để chuẩn bị dữ liệu, không nằm trong pipeline và không tính vào 4B.
2. Mỗi câu trong 151 câu CIRCO chọn tối đa 250 ảnh gần nhất với ảnh tham chiếu, ảnh đúng hoặc câu mô tả. Các câu chọn lần lượt theo thứ hạng.
3. Thêm mọi ảnh đúng và ảnh tham chiếu, rồi bù ảnh COCO ngẫu nhiên (seed 42) cho đủ 30.000 ảnh mới. Không chọn ảnh của 69 câu CIRCO mà V10 đã học, trừ khi ảnh đó cũng là ảnh đúng hoặc ảnh tham chiếu của 151 câu này. `summary.json` ghi số ảnh mỗi loại.

Điểm trên tập này cao hơn điểm trên đủ 123.403 ảnh và không so được với điểm CIRCO trong paper. Chỉ dùng để so các cấu hình với nhau.

## Cách chạy

Chạy bằng tài khoản `thngtrnnhquc`, vì dữ liệu Visual và điểm V10 cũ nằm ở đó.

```powershell
# 1. Dựng hai notebook trên máy.
python kaggle/build_wemm_trial.py

# 2. Notebook CPU: tải WeMM và 20 GB ảnh COCO rồi thu nhỏ. Không tốn quota GPU, chạy trước được.
kaggle kernels push -p "$PWD\outputs\wemm_trial\inputs" --timeout 21600
kaggle kernels status thngtrnnhquc/cs419-wemm-inputs

# 3. Khi bước 2 báo COMPLETE và đã có quota: notebook GPU.
kaggle kernels push -p "$PWD\outputs\wemm_trial\run" --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle kernels status thngtrnnhquc/cs419-wemm-trial

# 4. Tải kết quả.
kaggle kernels output thngtrnnhquc/cs419-wemm-trial -p outputs/wemm_trial/output
```

Lệnh `kaggle` cần đang đăng nhập đúng tài khoản. Kiểm tra bằng `kaggle config view`.

**Thời gian GPU ước tính: 2 đến 3 giờ**, hoặc khoảng 1,5 đến 2 giờ nếu dừng sau tập gộp. Cách tính: V10 chấm 33 cặp/giây và embedder Qwen mã hóa khoảng 106 ảnh/giây, đều đo trên cùng loại GPU. WeMM mã hóa 79,5 ảnh/giây, đo ở lượt 1.000 câu PinPoint. Nếu notebook không tìm thấy file điểm V10 cũ (`p_yes_new.jsonl`), nó chấm lại và mất thêm khoảng 1 giờ. Thời gian notebook CPU chưa đo, nên để giới hạn 6 giờ.

**Log cần thấy.** Hai dòng đầu xuất hiện sau khi Qwen mã hóa xong ảnh COCO, khoảng 20 phút. Nếu một dòng không đạt, notebook tự dừng:

- `Model card cosines [0.0685, 0.7829] found [...]`: hai số lệch không quá 0,02. Đây là phép thử xem WeMM có được nạp đúng không.
- `Vocabulary 115183 rows, ... lowest cosine`: từ 0,999 trở lên.
- `V10 check on ... pairs: mean gap`: không quá 0,02.

### Theo dõi tốc độ V10

Khi nạp reranker, xem dòng `V10: ... GiB free` để biết giới hạn token sau khi đệm và số cặp tối đa mỗi lô. Các mức trong [cấu hình WeMM + V10](../../configs/wemm_v10.yaml) là giá trị thử ban đầu. Số cặp thực tế còn phụ thuộc độ dài truy vấn và số ảnh. Nếu gặp `V10 OOM`, chương trình giảm giới hạn, chấm lại nhóm đang dở và giữ giới hạn mới cho các nhóm tiếp theo của cùng reranker.

CPU chuẩn bị trước một lô ảnh khi GPU đang tính. Để đối chiếu tốc độ trên Visual, giữ nguyên danh sách cặp cần chấm, GPU và trạng thái cache ban đầu. Đặt `prefetch_images: false` để tắt chuẩn bị trước và `vram_tiers: []` để dùng giới hạn cũ. Thay từng tùy chọn riêng, dựng lại notebook và so sánh số cặp mới mỗi giây. Kiểm tra cả `Vision parity`, độ lệch điểm và thứ hạng vì đổi cách ghép lô có thể làm tròn khác nhau khi dùng BF16.

## Đọc kết quả

Mở `summary.json` trước.

| `accepted` | Nghĩa | Việc tiếp theo |
| :--- | :--- | :--- |
| `true` | Đạt cả hai điều kiện | Ghi vào báo cáo |
| `false` | Không đạt | Ghi kết quả âm vào báo cáo, nhóm xem lại lựa chọn |
| `null` | Tập gộp đạt nhưng chưa đo lại trên đủ ảnh COCO | Xem `status.json`. Nếu WeMM quá chậm, tăng `max_circo_minutes` trong [thiết lập đối chứng](../experiments/2026-12-26-wemm-offline.yaml) ở mục `comparison` rồi chạy lại |

`visual.json` là tập gộp, `circo.json` là 151 câu CIRCO trên đủ 123.403 ảnh, `visual_set.json` ghi câu và ảnh đã thêm. Hai file đầu có điểm từng nhóm ở `stage1`, `final` và mức tăng ở `gain`. Dù đạt hay không, ghi một log vào `docs/experiments/`.

## Việc cần làm để nộp WeMM

**Điều kiện trước tiên:** TA đồng ý cách đếm tham số ở mục dưới. Chưa có câu trả lời thì bản an toàn là Qwen + V10 với 100 ảnh.

1. Viết ADR đổi bộ model, thêm lớp WeMM và phần cắt từ vựng vào `src/models/`, đăng ký với `PipelineComplianceAuditor`, thêm test, chạy `compliance-auditor`.
2. Mã hóa lại 109.600 ảnh PinPoint và chạy đủ 7.635 câu đúng một lần (27–28/12). Khóa cấu hình trưa 29/12.
3. Khai báo WeMM trong [báo cáo](../report/README.md). Cập nhật ngân sách trong [thiết kế hệ thống](../team-masterplan.md).
4. Chỉ train LoRA truy vấn trên WeMM nếu còn thời gian. Dưới trần còn 43.334.848 tham số. LoRA hiện tại của reranker có 34.865.152, nhưng WeMM dùng decoder khác nên phải đếm lại.

## Vì sao phải cắt từ vựng

WeMM không dùng chung bộ mã hóa ảnh và bảng từ vựng với reranker như Qwen, nên hai model cộng lại **vượt trần 4B**. Tổng được giảm qua hai bước:

| Bước | Tổng với V10 |
| :--- | ---: |
| Đủ mọi trọng số như bản phát hành | 4.883.206.976 |
| Bỏ lớp đầu ra của WeMM (508.063.744), vì tạo vector không chạy qua lớp này | 4.375.143.232 |
| Cắt hai bảng từ vựng | **3.956.665.152** |

Bảng từ vựng chứa nhiều token của ngôn ngữ khác. [vocab_prune.py](../../kaggle/vocab_prune.py) chỉ giữ token tiếng Anh, số, dấu câu và mọi byte đơn:

| Model | Số dòng gốc | Còn lại |
| :--- | ---: | ---: |
| WeMM | 248.078 | 115.183 |
| Reranker | 151.936 | 80.496 |

- Các dòng được giữ không đổi giá trị, nên câu có cùng token cho kết quả y như cũ.
- Trong 42.635 câu của các tập train và val, chỉ 31 câu bị tách token khác đi. Chữ ngoài tiếng Anh vẫn đọc được nhưng bị tách thành từng byte.
- **Cần hỏi TA** xem 4B có được đếm theo số tham số thực sự nạp không.

Vision Cache dùng chung đặc trưng của từng ảnh và kiểm tra riêng theo số ảnh tham chiếu. Nếu kiểm tra điểm hoặc tensor đầu vào của nhóm hai ảnh thất bại, nhóm đó chấm trực tiếp. Nhóm một ảnh vẫn dùng cache khi đã đạt kiểm tra. Mỗi nhóm chỉ kiểm tra cặp đầu tiên. Khi đổi bảng từ vựng, reranker kiểm tra lại từ đầu.

## Đã kiểm tra và chưa kiểm tra

**Đã kiểm tra trên máy**

- Lớp nạp WeMM chạy đúng với trọng số Qwen3.5-0.8B (cùng kiến trúc) và tokenizer, processor thật của WeMM. Vector trước và sau khi cắt từ vựng có cosine 1,000000.
- transformers 5.24.1 tự thay tokenizer của WeMM bằng bản chung và làm mất một luật chuẩn hóa. Mã đã nạp lại đúng `tokenizer.json` gốc.
- V10 chạy trên CPU, hai cặp ảnh thật (một câu một ảnh tham chiếu, một câu hai ảnh): điểm trước và sau khi cắt từ vựng giống hệt nhau. Tổng tham số đếm được đúng 3.956.665.152.
- Test chạy lần lượt mọi cell của notebook GPU với model giả lập.
- Trọng số thật của WeMM trên RTX PRO 6000: nạp đúng và mã hóa 79,5 ảnh/giây, đo ở [lượt 1.000 câu PinPoint](../experiments/2026-12-26-wemm-pinpoint-1000.md).

**Chưa kiểm tra**

- WeMM không công bố đủ dữ liệu train. Báo cáo của họ không nhắc PinPoint, nhưng nhóm không thể khẳng định là không có. Điểm FashionIQ cao có thể do đã học nguồn này, vì vậy lượt thử có thêm CIRCO.
- Chưa có số đo nào của WeMM trên CIRCO. Trên PinPoint đã có [điểm toàn tập](../experiments/2026-12-26-wemm-pinpoint-full.md).
