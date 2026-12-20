# Báo cáo kỹ thuật: checklist làm việc

Hạn nộp **31/12/2026**, cùng với source code. Chiếm 40% điểm (tài liệu) và tối đa +20% (bonus). Mã yêu cầu tham chiếu `../requirements.md`.

## Bắt buộc phải có

- [ ] **Tính nguyên gốc** (RR-01): đóng góp của nhóm so với baseline và các phương pháp có sẵn
- [ ] **Phân tích** (RR-02): thực nghiệm và ví dụ thành công/thất bại cụ thể (dữ liệu, bài toán, điểm mạnh, điểm yếu)
- [ ] **So sánh baseline** (RR-03): ít nhất bằng các baseline ở Slide 4
- [ ] **Chất lượng truy hồi** (EV-04, EV-05): mAP và Recall tại K = 1, 5, 10, 25, 50 cùng `Overall_Score` theo Slide 7
- [ ] **Pipeline diagnostics** (RR-04): từng model, license, số tham số **chính xác** (`exact_pytorch`), tổng ≤ 4B
- [ ] **Hiệu năng** (RR-05): bộ nhớ đỉnh, độ trễ trung bình mỗi truy vấn, phần cứng và thiết lập
- [ ] **Chi phí indexing** báo cáo tách riêng khỏi độ trễ truy vấn (RR-06)
- [ ] **Khai báo dataset ngoài** (RR-07), xem bảng bên dưới
- [ ] **Khai báo công cụ AI** (RR-08), xem bảng bên dưới
- [ ] **Trích dẫn** mọi nguồn bên ngoài (RR-09)
- [ ] **README** tái lập được mọi con số đã báo cáo (RR-10); thử trên máy sạch
- [ ] Phân tích kết quả private test (PinPoint) khi được công bố (EV-03)
- [ ] Bonus: phần viết + demo (video / web app) (§9)

Với cấu hình mặc định Shared Qwen, báo cáo revision của hai checkpoint, bốn mục tham số rời nhau và tổng `exact_pytorch` đo được là 3.536.942.080. Bộ tách điều kiện tự động dựa trên vai trò ảnh tường minh trong câu, với verifier tổng thể cho trường hợp mơ hồ. Benchmark dùng toàn bộ 4.181 query CIRR val và ghi thời gian indexing, mã hóa query và rerank theo từng pha. [ADR 0008](../decisions/0008-shared-qwen-retrieval-verifier.md) · [Benchmark](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md)

[ADR 0012](../decisions/0012-clause-condition-splitter.md) giữ bộ tách theo vai trò ảnh tường minh sau phép so sánh với bộ tách theo mệnh đề trên CIRR val. [Lượt PinPoint ngày 15/12](../experiments/2026-12-15-pinpoint-holistic-head.md) đi đường holistic cho cả 7.635 truy vấn, Overall Score cục bộ 0,2360. Ghi riêng chi phí indexing 109.598 ảnh và thời gian verifier cộng trộn điểm. Phân biệt kết quả chấm cục bộ với điểm Codabench. Dùng `--ablations` để báo cáo riêng theo [ADR 0016](../decisions/0016-pinpoint-evaluation.md).

Các lượt LoRA dưới đây là đối chứng với Shared Qwen gốc. Cả ba giữ top 50 và dùng một adapter reranker. Đọc kết quả theo đúng cỡ mẫu và split của từng log. [Đối chiếu trên CIRR val](../experiments/2026-12-20-cirr-val-lora-v5-v6-v7.md)

| Biến thể | Bước adapter | Nhật ký huấn luyện | Chấm PinPoint cục bộ |
| :--- | ---: | :--- | :--- |
| V5 | 1.953 | [Huấn luyện V5](../experiments/2026-12-17-reranker-lora-7h.md) | [PinPoint V5](../experiments/2026-12-18-pinpoint-lora-v5.md#kết-quả-frozen-v5-trên-toàn-bộ-pinpoint) |
| V6 | 2.814 | [Huấn luyện V6](../experiments/2026-12-18-reranker-lora-v6.md) | [PinPoint V6](../experiments/2026-12-19-pinpoint-lora-v6.md) |
| V7 | 936 | [Huấn luyện V7](../experiments/2026-12-19-reranker-lora-v7.md) | [PinPoint V7](../experiments/2026-12-19-pinpoint-lora-v7.md#kết-quả-v7-trên-đủ-7635-câu) |

Shared Qwen với một adapter reranker được kiểm kê ở mức **3.554.374.656 tham số**. Khi có bản nộp, ghi YAML thực tế từ `run_config`, định danh checkpoint, revision, manifest và số đếm từ audit của chính lượt sinh ZIP. Commit là thông tin bổ sung. [ADR 0018](../decisions/0018-yaml-submission-trace.md)

## Dataset ngoài dùng để train hoặc fine-tune (DR-04)

[Tập đã chuẩn bị](../research/external-cir-import.md) ở `data/cirr_augmented_multi/` có 31.116 truy vấn, 27.017 ảnh gallery và 3.878 ảnh chỉ tham chiếu. Gallery gồm 16.939 ảnh CIRR, 2.500 ảnh chung của FashionIQ và M-FashionIQ, 7.578 ảnh MERIT. Shared Qwen mặc định dùng checkpoint phát hành và tắt DAG head. Báo cáo LoRA theo manifest từng lượt vì các adapter dùng bản đóng gói riêng. [Đối chiếu tập dữ liệu LoRA](../research/external-cir-import.md#bản-đóng-gói-cho-lora)

| Dataset | URL | License | Dùng cho | Người kiểm tra / ngày |
| :--- | :--- | :--- | :--- | :--- |
| LaSCo val | [LaSCo](https://github.com/levymsn/LaSCo), [bộ lọc CIRCUS](https://github.com/EdinburghNLP/CIRCUS) | [MIT cho LaSCo](https://github.com/levymsn/LaSCo/blob/main/LICENSE.md). Giữ thông báo bản quyền trong `data/external_cir/lasco/LICENSE_LaSCo.md`. | Dùng chỉ mục CIRCUS đã kiểm tra để chọn mẫu. Đối chiếu từng bộ ba với JSON gốc LaSCo, giữ 77 câu nội thất và 27 câu ẩm thực theo ước lượng dựa trên caption. Loại các câu này khỏi đánh giá LaSCo độc lập. | Codex / 17/12/2026 |
| COCO cho LaSCo | [COCO 2017](https://cocodataset.org/#download) | [Caption CC BY 4.0, ảnh theo giấy phép Flickr từng ảnh](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm). Lưu nguồn, giấy phép và hash trong `lasco_provenance.json`. | Dùng ID COCO val2014 của LaSCo để tìm ảnh gốc trong train2017 và val2017. Phần ghép bổ sung 615 ảnh gallery và 102 ảnh chỉ tham chiếu, dùng cục bộ cho nghiên cứu phi thương mại. | Codex / 17/12/2026 |
| CIRCO val | [Miccunifi](https://github.com/miccunifi/CIRCO) | [CC BY-NC 4.0](https://github.com/miccunifi/CIRCO/blob/main/LICENSE) cho annotation | Chuẩn bị 69 truy vấn và 289 cặp dương cho bản train riêng. Nếu dùng để train, loại các truy vấn này khỏi đánh giá độc lập. | Codex / 17/12/2026 |
| COCO 2017 | [COCO Consortium](https://cocodataset.org/#download) | [Annotation CC BY 4.0, ảnh theo Flickr](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm). Lưu URL nguồn và giấy phép CC 2.0 từng ảnh trong `circo_provenance.json`. Giữ ảnh gốc cục bộ, chỉ phục vụ nghiên cứu phi thương mại. | 352 ảnh unlabeled2017 cho CIRCO và 214 ảnh train2017 chọn qua caption để tạo 216 cặp âm khó đề xuất. | Codex / 17/12/2026 |
| CIRR | https://www.zheyuanliu.me/CIRR/ | Chú thích: MIT (repo CIRR). Ảnh: NLVR2, điều khoản nghiên cứu của NLVR2 (TODO: xác nhận) | Train, đánh giá val và public test theo gói dữ liệu Codabench. Bản dùng trên máy tải ngày 25/11/2026 từ mirror Kaggle `anhngzv/cirr-cir`; nhãn "apache-2.0" của mirror không phải license của ảnh. Số lượng khớp bản chính thức: val 4.181 truy vấn / 2.297 ảnh, test1 4.148 / 2.315, train 28.225 truy vấn / 16.939 ảnh, không thiếu ảnh nào | TODO |
| FashionIQ | [Repo phát hành](https://github.com/XiaoxiaoGuo/fashion-iq), [công bố CVPR](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Wu_Fashion_IQ_A_CVPR_2021_supplemental.pdf) | CDLA theo repo. Tác giả cho phép nghiên cứu học thuật. Biến thể CDLA chưa được xác nhận. | Chuẩn bị 500 query train dùng caption gốc, 120 query val, và kho ảnh cho cả hai bộ caption FashionIQ. | Codex / 13/12/2026 |
| M-FashionIQ | [Bản phát hành TEMA](https://huggingface.co/datasets/iLearn-Lab/ACL26-TEMA-MCIR-Data/tree/b5051d0e668d09a65ba6b29490fb72d81d43db0e/M-FashionIQ) | Apache-2.0 cho annotation. Ảnh lấy từ nguồn FashionIQ và theo điều khoản của FashionIQ. | Chuẩn bị 500 query train dùng MMT và 30 biến thể val trên chính các cặp FashionIQ val. | Codex / 13/12/2026 |
| MERIT | [Bản phát hành MERIT](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8) | Apache-2.0 theo dataset card. | Mẫu gốc và giày gồm 585 + 150 truy vấn train. Bản mở rộng chọn thêm từ test công khai có nhiều ảnh đúng và nhiều âm khó, loại giao ID và pixel với 80 holdout và 30 giày val. Khi dùng bản này chỉ đánh giá MERIT trên hai tập đã khóa, không báo điểm độc lập trên toàn bộ MERIT test. Xem [quy trình lọc](../research/external-cir-import.md#merit-nhiều-ảnh-đúng-và-nhiều-âm-khó). | Codex / 15/12/2026 |

Bản gốc dùng nhãn phát hành. Nhóm chỉ đối chiếu [annotation Shoes](https://github.com/XiaoxiaoGuo/fashion-retrieval/tree/master/dataset) và [tài liệu i-CIR](https://vrg.fel.cvut.cz/icir/). Mẫu giày trong tập ghép lấy từ MERIT.

Trước khi ghép LaSCo, bản riêng `data/cirr_augmented_multi_circo/` có 31.185 truy vấn và 27.517 ảnh gallery. Codex lọc theo `shared_concept`, nối với `relative_caption` và giữ mọi `gt_img_ids`. Với mỗi truy vấn, Codex xem bốn ứng viên chọn theo từ khóa caption COCO train2017, giữ ảnh gần chủ đề nhưng sai điều kiện và dùng lại hai ảnh cho truy vấn liên quan. Xem `review.html` và `hard_negatives.csv` trong thư mục này. Các nhãn âm do Codex đề xuất chưa qua xác nhận độc lập. Loader dùng trực tiếp `hard_negative_ids` nếu chọn bản này. Các cặp còn lại là `unjudged`. Chưa chạy train với bản ghép này.

Ngày 17/12, nhóm ghép trực tiếp 104 truy vấn LaSCo vào `data/cirr_augmented_multi_circo/`. Bản sau ghép có **31.289 truy vấn, 28.132 ảnh gallery và 4.046 ảnh chỉ tham chiếu**. Mỗi truy vấn giữ một đích LaSCo gốc. Để tìm ứng viên, nhóm kết hợp TF-IDF và cosine giữa các embedding LSA 144 chiều của caption COCO rồi xếp lại bằng đặc trưng hướng cạnh và màu ảnh. Codex xem 12 ứng viên mỗi câu, đề xuất thêm 224 cặp dương, 314 cặp âm khó và để 710 cặp chưa kết luận. Các nhãn bổ sung chưa được người xác nhận độc lập. Loader train đọc cả nhãn đề xuất. Có 76 câu với nhiều ảnh đúng, 86 câu với nhiều âm khó và 61 câu thỏa cả hai. Không ép đủ số âm cho từng câu. Xem `lasco_review.csv`, `lasco_review.html` và các trường `original_positive_ids`, `provisional_positive_ids` trong manifest. Không dùng bản ghép này để tuyên bố kết quả trên toàn bộ LaSCo val. Tập này chưa được dùng để chạy train trong lần cập nhật.

Ngày 17/12 đã thay [800/1.891 câu MERIT](../research/merit-query-paraphrases.md) trong hai manifest nghiên cứu. Khi mô tả dữ liệu train, ghi riêng nguồn nhãn và phiên bản câu. Việc thay văn bản giữ nguyên ID và thứ tự ảnh. Chưa có đánh giá độc lập của người cho toàn bộ 800 câu.

## Dataset ngoài dùng cho pilot nghiên cứu CIR

| Dataset | URL | License | Dùng cho | Người kiểm tra / ngày |
| :--- | :--- | :--- | :--- | :--- |
| Amazon Berkeley Objects (ABO) | https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html | CC BY 4.0 theo trang phát hành chính thức | Kho ảnh catalog cho pilot CIR trên Kaggle. Phiên chuẩn bị tạo 300 ảnh, 30 query nháp và 60 paraphrase nháp. | Codex / 06/12/2026 |

## Sinh dữ liệu đề xuất offline

Luồng nghiên cứu dùng 1.200 query CIRR train đã khóa. BGE-VL-MLLM-S1 lấy top 20, Qwen3-VL-Reranker-8B chốt shortlist 6+2, rồi Qwen3-VL 32B Instruct đề xuất nhãn từng cặp và cặp ranking. File đầu ra có cờ `train_eligible: false` và `valid_for_submission: false`. Khi đưa số liệu vào báo cáo, ghi số query, số cặp, phiên notebook, checksum shortlist và phạm vi checkpoint đã kiểm. [Quy trình và định dạng dữ liệu](../research/cir-labeling-kaggle.md#sinh-dữ-liệu-đề-xuất) · [Số đo](../experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md) · [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Ngày 15/12, nhóm chấp nhận toàn bộ phán quyết dương cuối của Qwen 32B cho [distillation ngoại tuyến](../decisions/0010-offline-label-distillation.md). Hai đợt CIRR train có 1.200 và 1.080 query riêng biệt. Giữ 750 query CIRR val để đánh giá. Bản `data/cirr_distill/` thêm 7.669 cặp dương vào tập ghép, gồm 5.689 CIRR, 1.672 FashionIQ, 181 M-FashionIQ và 127 MERIT. Không dùng âm khó do Qwen đề xuất. [Bảng tra cứu](../research/external-cir-import.md#bản-distillation-với-nhãn-qwen-32b) ghi các nguồn nhãn và rủi ro. Khi báo cáo phải phân biệt việc chuẩn bị dữ liệu với lượt huấn luyện thực tế. Ngày 18/12/2026, nhóm ghi nhận [TA cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến](../decisions/0015-offline-labeling-approval.md). Cờ của các bản xuất nghiên cứu trước đó vẫn giữ nguyên.

CIRR val có hai mẫu rà nhãn riêng. [450 truy vấn từ các nhóm ảnh khác nhau](../experiments/2026-12-12-cirr-val-checklist-retry-450.md) có 637 đề xuất dương bổ sung. [300 truy vấn khó](../experiments/2026-12-13-cirr-val-hard-300.md) có 502 đề xuất. Cả hai lô còn chờ rà nhãn. Đo kết quả chuẩn bằng `target_hard` trên 4.181 truy vấn CIRR val. Ghi riêng kết quả trên mẫu khó do tiêu chí chọn dựa vào lỗi của hai baseline.

Đợt [gallery ngoài và shortlist ngày 14/12](../experiments/2026-12-14-external-cir.md) dùng Qwen3-VL-Embedding-2B cho ảnh gallery mới. S1 và reranker 8B đã chấm 1.735 truy vấn train ngoài và 260 truy vấn đánh giá. Trong 2.891 truy vấn train ngoài hiện tại, 1.156 truy vấn MERIT bổ sung chưa nằm trong lượt này. Các ứng viên dành cho rà nhãn, giữ `train_eligible: false` và `valid_for_submission: false`. Tách số liệu đánh giá ngoài khỏi CIRR val chính thức.

## Công cụ AI đã dùng (RR-08)

| Công cụ | Dùng để làm gì | Ai dùng |
| :--- | :--- | :--- |
| Claude Code | Dựng cấu trúc tài liệu/agent, viết guard chống rò rỉ PinPoint và chế độ nghiêm ngặt cho fallback (24/11/2026) | |
| Claude Code | Rà soát tài liệu SOTA, spike Qwen3.5-0.8B làm bộ viết lại, tải CIRR và chạy baseline P0 (25/11/2026) | |
| Codex | Hỗ trợ phân công, thiết kế holdout theo cụm ảnh, triển khai prototype RRF và kiểm ZIP, chạy đối chứng gate và pilot CIRR (03/12/2026) | |
| Codex | Đối chiếu slide mới, cập nhật metric, bộ xuất và kiểm tra ZIP public test (06/12/2026) | |
| Codex | Hỗ trợ nhập và kiểm tra dữ liệu ngoài, chuẩn bị notebook Kaggle và kiểm thử xuất ứng viên để rà nhãn (13–14/12/2026) | Thắng |
| Codex | Đối chiếu annotation LaSCo, tìm ứng viên từ COCO, rà ảnh và gán nhãn đề xuất ngoại tuyến, kiểm tra bản ghép bằng loader train (17/12/2026) | |
| Codex | Đối chiếu manifest MERIT, hướng dẫn tái lập và khóa chấm PinPoint với mã nguồn sau khi dọn workspace (17/12/2026) | |
| Codex | Rà tính nhất quán của tài liệu, gộp nhật ký thí nghiệm và kiểm tra các liên kết nội bộ (20/12/2026) | |
