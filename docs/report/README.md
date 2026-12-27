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

V7 dùng một adapter reranker và chấm lại cùng top 50 của Shared Qwen. Đọc kết quả theo đúng cỡ mẫu của từng lượt. [Đánh giá CIRR val](../experiments/2026-12-19-reranker-lora-v7.md)

| Biến thể | Bước adapter | Nhật ký huấn luyện | Chấm PinPoint cục bộ |
| :--- | ---: | :--- | :--- |
| V7 | 936 | [Huấn luyện V7](../experiments/2026-12-19-reranker-lora-v7.md) | [PinPoint V7](../experiments/2026-12-19-pinpoint-lora-v7.md#kết-quả-v7-trên-đủ-7635-câu) |

Shared Qwen với một adapter reranker được kiểm kê ở mức **3.554.374.656 tham số**. Khi có bản nộp, ghi YAML thực tế từ `run_config`, định danh checkpoint, revision, manifest và số đếm từ audit của chính lượt sinh ZIP. Commit là thông tin bổ sung. [ADR 0018](../decisions/0018-yaml-submission-trace.md)

## Dataset ngoài dùng để train hoặc fine-tune (DR-04)

[Tập đã chuẩn bị](../research/external-cir-import.md) ở `data/cirr_augmented_multi/` có 31.116 truy vấn, 27.017 ảnh gallery và 3.878 ảnh chỉ tham chiếu. Gallery gồm 16.939 ảnh CIRR, 2.500 ảnh chung của FashionIQ và M-FashionIQ, 7.578 ảnh MERIT. Shared Qwen mặc định dùng checkpoint phát hành và tắt DAG head. Báo cáo LoRA theo manifest từng lượt vì các adapter dùng bản đóng gói riêng. [Đối chiếu tập dữ liệu LoRA](../research/external-cir-import.md#bản-đóng-gói-cho-lora)

| Dataset | URL | License | Dùng cho | Người kiểm tra / ngày |
| :--- | :--- | :--- | :--- | :--- |
| OACIRR Fashion val | [OACIRR](https://huggingface.co/datasets/HaHaJun1101/OACIRR/tree/f5d03b25219d65db18f902ffa0ae924d874d91cf/OACIRR-Subset/OACIRR-Fashion) | [CC BY 4.0 cho chú thích](https://huggingface.co/datasets/HaHaJun1101/OACIRR/blob/main/LICENSE). [DeepFashion2](https://github.com/switchablenorms/DeepFashion2/issues/3) cho mục đích nghiên cứu phi thương mại. | Chuẩn bị cục bộ 220 truy vấn và 1.600 ảnh cho train CIR. Giữ đích, câu chỉnh sửa và 9 âm theo danh tính từ nguồn. Thêm 8 cặp dương, xem [nguồn nhãn](#nhãn-bổ-sung-do-codex-gán). Split gốc là val. [Cách dựng mẫu](../research/external-cir-import.md#oacirr-fashion-val) | Codex / 20/12/2026 |
| LaSCo val | [LaSCo](https://github.com/levymsn/LaSCo), [bộ lọc CIRCUS](https://github.com/EdinburghNLP/CIRCUS) | [MIT cho LaSCo](https://github.com/levymsn/LaSCo/blob/main/LICENSE.md). Giữ thông báo bản quyền trong `data/external_cir/lasco/LICENSE_LaSCo.md`. | Dùng chỉ mục CIRCUS đã kiểm tra để chọn mẫu. Đối chiếu từng bộ ba với JSON gốc LaSCo, giữ 77 câu nội thất và 27 câu ẩm thực theo ước lượng dựa trên caption. Loại các câu này khỏi đánh giá LaSCo độc lập. | Codex / 17/12/2026 |
| COCO cho LaSCo | [COCO 2017](https://cocodataset.org/#download) | [Caption CC BY 4.0, ảnh theo giấy phép Flickr từng ảnh](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm). Lưu nguồn, giấy phép và hash trong `lasco_provenance.json`. | Dùng ID COCO val2014 của LaSCo để tìm ảnh gốc trong train2017 và val2017. Phần ghép bổ sung 615 ảnh gallery và 102 ảnh chỉ tham chiếu, dùng cục bộ cho nghiên cứu phi thương mại. | Codex / 17/12/2026 |
| CIRCO val | [Miccunifi](https://github.com/miccunifi/CIRCO) | [CC BY-NC 4.0](https://github.com/miccunifi/CIRCO/blob/main/LICENSE) cho annotation | Chuẩn bị 69 truy vấn và 289 cặp dương cho bản train riêng. Nếu dùng để train, loại các truy vấn này khỏi đánh giá độc lập. 151 truy vấn còn lại chỉ dùng đánh giá trong [lượt thử WeMM](../research/2026-12-25-wemm-embedding-trial.md) (chưa chạy). | Codex / 17/12/2026 |
| COCO 2017 | [COCO Consortium](https://cocodataset.org/#download) | [Annotation CC BY 4.0, ảnh theo Flickr](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm). Với các ảnh dùng để train, lưu URL nguồn và giấy phép CC 2.0 từng ảnh trong `circo_provenance.json`. Giữ ảnh gốc cục bộ, chỉ phục vụ nghiên cứu phi thương mại. | 352 ảnh unlabeled2017 cho CIRCO và 214 ảnh train2017 chọn qua caption để tạo 216 cặp âm khó đề xuất. Lượt thử WeMM (chưa chạy) dùng cả 123.403 ảnh unlabeled2017 làm gallery đánh giá trên Kaggle riêng tư. Tập val gộp 1.303 câu thêm 30.000 ảnh trong số này, do CLIP ViT-B/32 của LAION (`1a25a446`, MIT) chọn ngoại tuyến. CLIP không nằm trong pipeline. | Codex / 17/12/2026 |
| CIRR | https://www.zheyuanliu.me/CIRR/ | Chú thích: MIT (repo CIRR). Ảnh: NLVR2, điều khoản nghiên cứu của NLVR2 (TODO: xác nhận) | Train, đánh giá val và public test theo gói dữ liệu Codabench. Bản dùng trên máy tải ngày 25/11/2026 từ mirror Kaggle `anhngzv/cirr-cir`; nhãn "apache-2.0" của mirror không phải license của ảnh. Số lượng khớp bản chính thức: val 4.181 truy vấn / 2.297 ảnh, test1 4.148 / 2.315, train 28.225 truy vấn / 16.939 ảnh, không thiếu ảnh nào | TODO |
| FashionIQ | [Repo phát hành](https://github.com/XiaoxiaoGuo/fashion-iq), [công bố CVPR](https://openaccess.thecvf.com/content/CVPR2021/supplemental/Wu_Fashion_IQ_A_CVPR_2021_supplemental.pdf) | CDLA theo repo. Tác giả cho phép nghiên cứu học thuật. Biến thể CDLA chưa được xác nhận. | Chuẩn bị 500 query train dùng caption gốc, 120 query val, và kho ảnh cho cả hai bộ caption FashionIQ. | Codex / 13/12/2026 |
| M-FashionIQ | [Bản phát hành TEMA](https://huggingface.co/datasets/iLearn-Lab/ACL26-TEMA-MCIR-Data/tree/b5051d0e668d09a65ba6b29490fb72d81d43db0e/M-FashionIQ) | Apache-2.0 cho annotation. Ảnh lấy từ nguồn FashionIQ và theo điều khoản của FashionIQ. | Chuẩn bị 500 query train dùng MMT và 30 biến thể val trên chính các cặp FashionIQ val. | Codex / 13/12/2026 |

Bản mở rộng dùng split train phát hành của FashionIQ cho ba nhóm `dress`, `shirt` và `toptee`. Bản này bổ sung 500 câu được viết lại bằng mô hình open-weight và rà với ảnh, cùng 2.500 ảnh gallery lấy từ URL ASIN do tác giả công bố. Ảnh dùng cho nghiên cứu học thuật trong workspace và trên Kaggle riêng tư theo điều khoản nguồn. BGE-VL-MLLM-S1 và Qwen3-VL-Reranker-8B tạo điểm teacher ngoại tuyến. Nhãn top 6 dựa trên đối chiếu trực quan với câu sửa và ảnh tham chiếu. [Nguồn URL ảnh](https://github.com/hongwang600/fashion-iq-metadata) · [Điều khoản FashionIQ](https://competitions.codalab.org/competitions/22946) · [Q7 về văn bản do LLM sinh](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Bản train bổ sung FashionIQ lấy 120 truy vấn và ảnh đích từ split val phát hành của FashionIQ theo giấy phép nguồn ở trên. Caption huấn luyện được viết lại và đối chiếu với câu đã chấm cùng ảnh tham chiếu. Những câu cần giải nghĩa lại từ ảnh đích chỉ giữ nhãn phát hành. Các nhãn âm Qwen3-VL-32B-Instruct trên 380 câu FashionIQ cũ được chuyển khi hai caption đã được rà là cùng yêu cầu. Lịch LoRA dùng hệ số 0,3 cho nhãn âm Qwen bổ sung. Giữ 120 truy vấn FashionIQ của validation nội bộ `visual_1212` để chọn checkpoint. Mọi truy vấn FashionIQ val phát hành đã đưa vào train và các biến thể M-FashionIQ dùng chung cặp ảnh chỉ dùng để phân tích nội bộ cho mô hình học từ bản này. Xem [cách tái lập snapshot](../../README.md#fashioniq-training-supplement).

Bản LoRA CORE 2B bổ sung thêm 500 truy vấn từ split train phát hành của FashionIQ, với 2.500 ảnh gallery và 500 tệp ảnh tham chiếu. Nguồn ảnh dùng URL ASIN tác giả công bố theo điều kiện nghiên cứu học thuật của FashionIQ. Dùng nhãn đã rà để huấn luyện trên gói bổ sung riêng tư và dùng Visual 1.212 để chọn checkpoint. [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq) · [Nguồn URL ảnh](https://github.com/hongwang600/fashion-iq-metadata) · [ADR](../decisions/0021-core2b-ap10.md)
| LaSCo train | [LaSCo, commit `1b130fbc`](https://github.com/levymsn/LaSCo/blob/1b130fbc03723a2a08c9e9f400e5b68fefde43c5/downloads/lasco_train.json) | [MIT](https://github.com/levymsn/LaSCo/blob/main/LICENSE.md). Câu do GPT-3 sinh từ nhãn VQA 2.0, TA chưa xác nhận. | WeMM-Embedding-2B (`bbd6cd4b`, Apache-2.0) đã chọn 5.000 câu để [S1 và 8B chấm ngoại tuyến](../experiments/2026-12-26-lasco-s1-rerank8b.md), giữ 1.703 câu có danh sách điểm. Ngày 27/12/2026 tách 100 câu trong 5.000 câu này sang tập val `data/cir/val`, không dùng để train. V11 dùng 1.590 câu trong số còn lại ([ADR 0028](../decisions/0028-reranker-lora-v11.md)). | 26/12/2026 |
| COCO train2014 | [COCO Consortium](https://cocodataset.org/#download) | [Ảnh theo giấy phép Flickr từng ảnh](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/termsofuse.htm), chỉ dùng học thuật | 82.783 ảnh trên Kaggle riêng tư, đã chọn 30.000 ảnh cho LaSCo train. 200 ảnh của 100 câu LaSCo giữ riêng đã chuyển sang `data/cir/val` ngày 27/12/2026 và phải gỡ khỏi mọi danh sách train. Các ảnh còn lại không trùng ID với val. Chưa train. | 26/12/2026 |
| MERIT | [Bản phát hành MERIT](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8) | Apache-2.0 theo dataset card. | Mẫu gốc và giày gồm 585 + 150 truy vấn train. Bản mở rộng chọn thêm từ test công khai có nhiều ảnh đúng và nhiều âm khó, loại giao ID và pixel với 80 holdout và 30 giày val. Khi dùng bản này chỉ đánh giá MERIT trên hai tập đã khóa, không báo điểm độc lập trên toàn bộ MERIT test. Xem [quy trình lọc](../research/external-cir-import.md#merit-nhiều-ảnh-đúng-và-nhiều-âm-khó). | Codex / 15/12/2026 |

Bản train gốc dùng nhãn phát hành. Khi chuẩn bị bản train, nhóm chỉ đối chiếu [annotation Shoes](https://github.com/XiaoxiaoGuo/fashion-retrieval/tree/master/dataset) và [tài liệu i-CIR](https://vrg.fel.cvut.cz/icir/). Mẫu giày trong tập ghép lấy từ MERIT.

### Nhãn bổ sung do Codex gán

Codex gán nhãn ngoại tuyến cho một phần dữ liệu train LoRA, gồm LaSCo (224 cặp dương, 314 cặp âm khó), CIRCO (216 cặp âm khó) và OACIRR Fashion (8 cặp dương). Các nhãn này chưa được người kiểm tra độc lập. LoRA V5 đến V10 học 104 truy vấn LaSCo và 69 truy vấn CIRCO. Từ V8 có thêm 220 truy vấn OACIRR Fashion. Shared Qwen gốc không huấn luyện trên các dữ liệu này. Tập chọn checkpoint Visual 1.212 cũng có 525 cặp dương do Codex rà. Không dùng các truy vấn LaSCo, CIRCO và OACIRR đã train để báo điểm độc lập.

### Câu MERIT đã viết lại

Ngày 17/12 đã thay [800/1.891 câu MERIT](../research/merit-query-paraphrases.md) trong hai manifest nghiên cứu. Khi mô tả dữ liệu train, ghi riêng nguồn nhãn và phiên bản câu. Việc thay văn bản giữ nguyên ID và thứ tự ảnh. Chưa có đánh giá độc lập của người cho toàn bộ 800 câu.

### Bản train embedder Stage 1

[Bản này](../decisions/0025-embed-train-data.md) thêm 2.000 câu MERIT và 1.000 câu FashionIQ từ split train phát hành, theo nguồn và giấy phép trong bảng trên. Claude (`claude-opus-5-6`) viết lại các câu này ngoại tuyến. Tập cuối còn 2.846 câu như vậy (1.929 MERIT, 917 FashionIQ). TA chưa xác nhận cách làm này ([Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)). BGE-VL-MLLM-S1 (`455ac20c`) tìm ứng viên FashionIQ và Qwen3-VL-Reranker-8B (`b212dc8c`) chấm điểm ngoại tuyến. Không dùng LaSCo, CIRCO, OACIRR, CIRR val và FashionIQ val. Chưa có model nào train trên bản này. Khi train xong, cập nhật số câu thực dùng từ `data/embed_train_v1/summary.json`. LoRA V11 học 2.565 câu trong số này ([ADR 0028](../decisions/0028-reranker-lora-v11.md)).

## Dataset ngoài dùng cho pilot nghiên cứu CIR

| Dataset | URL | License | Dùng cho | Người kiểm tra / ngày |
| :--- | :--- | :--- | :--- | :--- |
| Amazon Berkeley Objects (ABO) | https://amazon-berkeley-objects.s3.us-east-1.amazonaws.com/index.html | CC BY 4.0 theo trang phát hành chính thức | Kho ảnh catalog cho pilot CIR trên Kaggle. Phiên chuẩn bị tạo 300 ảnh, 30 query nháp và 60 paraphrase nháp. | Codex / 06/12/2026 |
| MegaPairs | [Bản MegaPairs-Standard](https://huggingface.co/datasets/86Cao/MegaPairs-Standard/tree/6b3495050a847f2a0de98c70ea0ec0c5b8d36107), [bản gốc](https://huggingface.co/datasets/JUNJIE99/MegaPairs) | Apache-2.0 theo dataset card của MegaPairs-Standard. Bản gốc ghi CC BY 4.0 và yêu cầu người tải đồng ý chỉ dùng cho nghiên cứu. Ảnh web giữ điều khoản nguồn. | Tải 6 trong 1.751 tệp trên Kaggle riêng tư, còn 89.551 cặp sau khi bỏ ảnh hỏng và cặp trùng. Lượt thử dùng 3 tệp. Chọn 500 câu để Qwen3-VL-Reranker-8B, reranker 2B gốc và LoRA V10 cùng chấm, nhằm đo chất lượng nhãn. Chưa dùng để train. [Kết quả thử nghiệm](../experiments/2026-12-25-megapairs-pilot.md) | Claude Code / 25/12/2026 |

## Sinh dữ liệu đề xuất offline

Luồng nghiên cứu dùng 1.200 query CIRR train đã khóa. BGE-VL-MLLM-S1 lấy top 20, Qwen3-VL-Reranker-8B chốt shortlist 6+2, rồi Qwen3-VL 32B Instruct đề xuất nhãn từng cặp và cặp ranking. File đầu ra có cờ `train_eligible: false` và `valid_for_submission: false`. Khi đưa số liệu vào báo cáo, ghi số query, số cặp, phiên notebook, checksum shortlist và phạm vi checkpoint đã kiểm. [Quy trình và định dạng dữ liệu](../research/cir-labeling-kaggle.md#sinh-dữ-liệu-đề-xuất) · [Số đo](../experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md) · [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Ngày 15/12, nhóm chấp nhận toàn bộ phán quyết dương cuối của Qwen 32B cho [distillation ngoại tuyến](../decisions/0010-offline-label-distillation.md). Hai đợt CIRR train có 1.200 và 1.080 query riêng biệt. Giữ 750 query CIRR val để đánh giá. Bản `data/cirr_distill/` thêm 7.669 cặp dương vào tập ghép, gồm 5.689 CIRR, 1.672 FashionIQ, 181 M-FashionIQ và 127 MERIT. Không dùng âm khó do Qwen đề xuất. [Bảng tra cứu](../research/external-cir-import.md#bản-distillation-với-nhãn-qwen-32b) ghi các nguồn nhãn và rủi ro. Khi báo cáo phải phân biệt việc chuẩn bị dữ liệu với lượt huấn luyện thực tế. Ngày 18/12/2026, nhóm ghi nhận [TA cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến](../decisions/0015-offline-labeling-approval.md). Cờ của các bản xuất nghiên cứu trước đó vẫn giữ nguyên.

CIRR val có hai mẫu rà nhãn riêng. [450 truy vấn từ các nhóm ảnh khác nhau](../experiments/2026-12-12-cirr-val-checklist-retry-450.md) có 637 đề xuất dương bổ sung. [300 truy vấn khó](../experiments/2026-12-13-cirr-val-hard-300.md) có 502 đề xuất. Cả hai lô còn chờ rà nhãn. Đo kết quả chuẩn bằng `target_hard` trên 4.181 truy vấn CIRR val. Ghi riêng kết quả trên mẫu khó do tiêu chí chọn dựa vào lỗi của hai baseline.

Đợt [gallery ngoài và shortlist ngày 14/12](../experiments/2026-12-14-external-cir.md) dùng Qwen3-VL-Embedding-2B cho ảnh gallery mới. S1 và reranker 8B đã chấm 1.735 truy vấn train ngoài và 260 truy vấn đánh giá. Trong 2.891 truy vấn train ngoài hiện tại, 1.156 truy vấn MERIT bổ sung chưa nằm trong lượt này. Các ứng viên dành cho rà nhãn, giữ `train_eligible: false` và `valid_for_submission: false`. Tách số liệu đánh giá ngoài khỏi CIRR val chính thức.

## Dataset ngoài chỉ dùng đánh giá

| Dataset | URL | Giấy phép | Phạm vi sử dụng |
| --- | --- | --- | --- |
| i-CIR | [Trang dự án](https://vrg.fel.cvut.cz/icir/), [trình duyệt dữ liệu](https://vrg.fel.cvut.cz/icir/browser/) | [CC BY-NC-SA 4.0, chỉ dùng đánh giá](https://vrg.fel.cvut.cz/icir/#license). Ảnh giữ điều khoản nguồn gốc. | Thêm 152 truy vấn thuộc nội thất, trang trí và nghệ thuật vào Visual500 val mở rộng. Thêm 1.000 ảnh gallery và 70 ảnh chỉ làm tham chiếu. Dùng cục bộ cho đánh giá nghiên cứu. [Cách lấy mẫu và gộp](../research/external-cir-import.md#i-cir-trong-visual500-val) |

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
| Claude Code | Viết lại khoảng 3.000 câu MERIT và FashionIQ dùng để train embedder, viết script chọn câu, chọn ảnh và notebook chấm điểm 8B cho dữ liệu train embedder. Đọc mẫu câu để chỉnh luật và đề xuất ngưỡng chọn ảnh sai sau khi xem khoảng 120 cặp ảnh (24/12/2026) | |
| Claude Code | Phân tích kết quả LoRA embedder và V10, lập kế hoạch V11, viết mã và notebook thử chất lượng nhãn MegaPairs (25/12/2026) | Thắng |
| Claude Code | Viết mã và notebook thử WeMM-Embedding-2B, đo PinPoint với 100 ảnh cho reranker, tạo tập val gộp 1.303 câu với ảnh do CLIP chọn (26/12/2026) | Thắng |
