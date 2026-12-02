# Kế hoạch ba tuần cho nhóm CS419

Bản phân công đề xuất cho nhóm 5 người, cập nhật ngày **02/12/2026**. Hạn Codabench là **23/12/2026**, còn 21 ngày. Hạn báo cáo và mã nguồn là **31/12/2026**. Nhóm đặt hai mốc nội bộ: **chốt cấu hình ngày 16/12** và **nộp trước hoặc trong ngày 21/12**. [Yêu cầu và mốc chính thức của môn](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian)

## Pipeline chung

Dùng **BGE-VL-large → FAISS** làm baseline và **BGE-VL-large → FAISS → Qwen3-VL-Reranker-2B** làm ứng viên nộp bài. Khởi đầu bằng [`p0_stage1_only.yaml`](../configs/p0_stage1_only.yaml) để tái lập tầng truy hồi. Dùng [`p1_rerank_gate_margin.yaml`](../configs/p1_rerank_gate_margin.yaml) làm ứng viên gate. Giữ DAG head tắt cho lượt đầu vì chưa có checkpoint đã kiểm chứng.

Trên toàn CIRR val, tầng truy hồi đạt **Recall@50 95,15%**. Trên cùng một shard 299 truy vấn, thêm reranker theo cấu hình P0 nâng **mAP@10 từ 0,5467 lên 0,6543**. Cặp BGE-VL và Qwen đã được đếm **2.555.148.545 tham số**. Các kết quả này đủ để chọn điểm xuất phát. Khả năng xử lý nhiều ảnh và nhiều đáp án đúng cần đo riêng trước khi chốt. [Baseline CIRR val](experiments/2026-11-25-p0-stage1-baseline-cirr-val.md), [So sánh P0 và P1](experiments/2026-11-25-p1-heldout-shard7.md)

**Mốc bàn giao đầu tiên là commit chứa phiên bản đã chạy.** Bản bàn giao cần có config P0/P1, các script chạy nhiều pha, test, tài liệu và log. Người 5 nhờ một thành viên khác clone commit này rồi chạy kiểm tra ngắn bằng model thật. Để dữ liệu, checkpoint, cache và thông tin xác thực ngoài Git.

**Cập nhật 03/12.** Đã có công cụ tạo manifest theo cụm ảnh, config đối chứng top-50, prototype RRF và lệnh kiểm ZIP theo định dạng repo. Pilot Qwen thật đã chấm 800 cặp. Dùng phép đo này để chọn cỡ mẫu cho lượt holdout lớn hơn. [Đối chứng trên cache cũ](experiments/2026-12-03-gate-full-top50-control.md), [Pilot holdout mới](experiments/2026-12-03-grouped-holdout-gate-pilot.md)

## Nghiên cứu và phát triển hệ thống

**Hướng chính của nhóm là phát triển truy hồi đa ảnh trên cùng một index.** Câu hỏi nghiên cứu là liệu truy hồi từ cả vector gộp và từng ảnh riêng có đưa thêm ảnh đúng vào pool top-50 hay không, trong khi vẫn giữ cùng BGE-VL, Qwen và ngân sách tham số. Hướng phụ là giảm số ứng viên Qwen phải chấm sau khi đã có đối chứng rerank đủ top-50.

RRF là kỹ thuật đã công bố. Phần đóng góp của nhóm là cách áp dụng nó cho truy vấn có nhiều ảnh, cùng kết quả đối chứng cho biết khi nào việc mở rộng pool có ích. Người 1 và 3 chia bộ dev hai ảnh theo ảnh tham chiếu hoặc nhóm ảnh trước khi thử, giữ lại một phần để xác nhận. [RRF gốc](https://doi.org/10.1145/1571941.1572114)

| Hướng | Tính năng sẽ triển khai | Cách kiểm chứng và quyết định giữ |
| --- | --- | --- |
| **1. Truy hồi đa ảnh** · người 3 chủ trì, người 1 và 2 hỗ trợ | Thêm chế độ cho truy vấn từ hai ảnh. Dùng lại vector gộp và các vector composed theo từng ảnh, lấy ứng viên từ các lượt tìm trên cùng FAISS, rồi hợp nhất bằng Reciprocal Rank Fusion (RRF) để chọn 50 ID. Tái xếp pool đã chọn bằng cosine của vector gộp để bước gate và fusion tiếp tục nhận điểm cùng loại. Giữ cấu hình này trong `retriever` để cache tầng 1 nhận diện đúng phương pháp. | So với cách gộp hiện tại ở cùng kích thước pool, gallery và model. Dùng rerank đủ 50 khi so chất lượng cuối để tách ảnh hưởng của pool khỏi gate. Đo Recall@50, mAP cuối, tỉ lệ ảnh chỉ khớp một vế trong top đầu và độ trễ tầng 1 trên dev hai ảnh. Kiểm tra `chỉ A`, `chỉ B` và `A+B`. Giữ phương án nếu mAP cuối cải thiện hoặc Recall trong pool tăng và chất lượng cuối giữ trong biên nhóm đã thống nhất trên tập tune. |
| **2. Rerank theo độ khó** · người 4, phát triển sau đối chứng | Nếu cache cho thấy gate hiện tại thường đưa truy vấn có độ khó vừa phải lên top-50, thử gate ba mức **15 / 25 / 50** theo margin. Bản thử đầu giữ mức sâu cho đa ảnh và phủ định như hiện tại. | So với rerank đủ 50 và gate hai mức hiện tại, dùng cùng pool và fusion. Đo mAP, Recall và số ứng viên phải chấm. Chỉ tích hợp gate mới nếu mức tiết kiệm được xác nhận bằng thời gian chạy thật trên GPU đích. |
| **3. Kiểm tra đầu ra tự động** · người 5 chủ trì | Bổ sung một lệnh kiểm tra trước khi nộp. Đọc ZIP đã xuất, đối chiếu schema với mẫu Codabench, kiểm toàn bộ query ID, ID ảnh trong gallery và diagnostics của lượt chạy. Dùng lại logic validate hiện có khi phù hợp. | Có ca thử hợp lệ và ca phải báo lỗi, gồm thiếu query, ID ảnh ngoài gallery và artifact fallback. Chạy kiểm tra từ bản clone sạch bằng lệnh tái lập của nhóm. |

Đến **05/12**, người 3 đọc nguồn về hợp nhất danh sách và chốt thiết kế đối chứng. Người 4 đọc lại kết quả P0/P1 để xác định có cần prototype gate ba mức. Đến **12/12**, cần có truy hồi đa ảnh chạy được bằng CLI hoặc config thử nghiệm, kèm log so sánh. Nếu dev hai ảnh hoặc prototype chưa sẵn sàng, ưu tiên phép so gate và hoàn tất đường nộp trước. Đến **16/12**, kiểm lại phương án đã chọn trên holdout rồi quyết định merge vào config nộp. DAG head và backbone khác là thử nghiệm có điều kiện. Nếu train DAG head, giới hạn việc chọn checkpoint vào tập tune vì script hiện dùng cả CIRR val để chọn epoch. [PinPoint và truy vấn đa ảnh](https://arxiv.org/html/2603.04598v1), [WISER và hợp nhất bằng chứng truy hồi](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_WISER_Wider_Search_Deeper_Thinking_and_Adaptive_Fusion_for_Training-Free_CVPR_2026_paper.html), [RRF gốc](https://doi.org/10.1145/1571941.1572114), [Script train DAG head](../scripts/train_dag_head.py)

## Phân công 5 người

Mỗi thành viên phụ trách cả triển khai, thực nghiệm và kết luận của một phần. Đề ghi nhận AI được dùng để brainstorm. Nhóm trưởng xác nhận phạm vi hỗ trợ triển khai với TA và ghi đúng cách dùng trong báo cáo. Người phụ trách kiểm lại diff, số đo và điều kiện chạy trước khi bàn giao. Cả nhóm giữ chung baseline, tập đo và ngân sách GPU. [Quy định sử dụng AI](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian)

| Vai trò và phạm vi chính | Bắt đầu ngay đến 05/12 | Bàn giao trước hoặc trong 12/12 |
| --- | --- | --- |
| **1. Dữ liệu và đánh giá** · `src/data/`, `src/evaluation/` | Kiểm ảnh có mở được, ID, split và nhãn CIRR. Chốt danh sách tune/holdout có kiểm ảnh dùng chung giữa các `img_set` và bảng nhóm lỗi gồm loại thay đổi, độ dài câu và hard negatives. | Manifest query ID, mã lọc kết quả theo manifest và bảng số query đã chấm thực tế. Rà nhãn bộ dev hai ảnh cùng người 3. Dựng phép đo nhiều đáp án bằng CIRCO val khi dữ liệu và quyền sử dụng đã sẵn sàng. |
| **2. Embedding và chỉ mục** · `src/models/backbones.py`, `src/indexing/`, `scripts/build_index.py` | Tái lập `p0_stage1_only.yaml` bằng model thật. Kiểm độ phủ gallery, ID và tương thích giữa index với backbone. | Cache pool top-50, Recall@50 và các ca thiếu ảnh đúng. Đối chiếu `image-only`, `text-only` và `image+text` trên cùng gallery. Đo thêm top-100 nội bộ nếu cần xác định lợi ích của pool sâu hơn. |
| **3. Nghiên cứu và triển khai truy hồi đa ảnh** · pipeline tầng 1, `src/models/dag_cir_head.py` | Đọc phương pháp hợp nhất danh sách và chốt thiết kế dùng chung index BGE. Phác các ca hai ảnh cần đúng cả hai vế và ca chỉ đúng A hoặc B, rồi nhờ người 1 duyệt nhãn. | Prototype chọn được top-50 từ nhiều lượt truy hồi, kèm config và log so với cách gộp hiện tại. Báo cáo `chỉ A`, `chỉ B` và `A+B`. Nếu chất lượng pool vẫn là điểm nghẽn và còn GPU, thử DAG head trên CIRR train. |
| **4. Rerank và hiệu năng** · `src/models/reranker.py`, `scripts/sweep_fusion.py` | Dùng cache P0/P1 để xem ca thiếu ảnh đúng, gate bỏ qua ảnh đúng và Qwen kéo tụt hạng. Chạy thử ngắn trên GPU dự kiến để ước thời gian chấm. | Cache điểm, bảng so rerank đủ 50 với gate hiện tại và các độ sâu 15/25/50. Nếu có bằng chứng nhóm truy vấn độ khó vừa hưởng lợi, bàn giao thêm prototype gate ba mức và số đo. |
| **5. Tích hợp, kiểm chứng hệ thống và nộp** · CLI chung, exporter và config phát hành | Chốt commit và môi trường bàn giao. Xác nhận mẫu file Codabench và quyền dùng GPU. Chạy unit test, demo và lượt smoke strict bằng model thật. Đo thử tốc độ toàn luồng và thiết kế lệnh kiểm tra ZIP. | Bàn giao lệnh kiểm tra đầu ra tự động, kết quả đối chiếu các chế độ chạy, kiểm tra chạy tiếp sau gián đoạn và dự báo thời gian trên GPU đích. Nhờ một thành viên khác tái lập từ bản clone sạch. |

Người 1 và 3 cùng rà bộ dev hai ảnh. Người 2 và 4 cùng kiểm một lượt nhỏ từ pool đến bảng điểm trước khi chạy dài. Trong khi chưa có cache chính thức, người 3 dùng index sẵn có và người 4 dùng kết quả P0/P1 đã lưu. Việc tái lập và kiểm định dạng nộp của người 5 có thể bắt đầu ngay.

## Phối hợp giữa các nhánh và lượt chạy

- **Một commit chung, mỗi vai trò một nhánh.** Tạo config thí nghiệm riêng và giữ các config P0/P1 đã dùng trong log. Nếu hai nhánh cần sửa `src/pipeline/cir_pipeline.py`, `src/pipeline/stages.py` hoặc `scripts/run_retrieval.py`, người 5 thống nhất thay đổi chung và thứ tự merge trước. Người 3 có thể thử cách ghép, người 4 có thể thử gate trên cache trong lúc chờ tích hợp.
- **Bàn giao theo định dạng đã có.** Người 1 công bố danh sách query ID trước khi chọn cấu hình. CLI hiện chia `--shard` theo vị trí truy vấn. Ghép kết quả theo manifest để chấm đúng split, rồi đối chiếu số truy vấn đã chạy với số cần chấm. Người 2 bàn giao `stage1.jsonl` cùng `stage1_meta.json` và config. Cache có đường dẫn ảnh và chữ ký nội dung. Khi đổi máy hoặc chuyển từ Windows sang Kaggle, kiểm đường dẫn bằng lượt smoke hoặc sinh lại tầng 1 trên máy đích. Cache rerank chỉ dùng lại được với đúng pool và cấu hình chấm. So pool mới trên dev hai ảnh sẽ cần lượt chấm riêng. [Định dạng và kiểm tra cache trong CLI](../scripts/run_retrieval.py), [Hướng dẫn chạy từng pha](../README.md)
- **GPU là điểm nghẽn chung.** Tách `--work-dir` và `--output-dir` theo lượt chạy. Dùng chung cache bất biến cho các đối chứng tương thích. Ưu tiên một lượt chấm top-50 trên tập CIRR đã chốt để tái sử dụng điểm. Nếu tốc độ đo thử cho thấy lượt chạy vượt thời gian, chia shard theo lịch người 5 và lưu output từng phần. RTX PRO 6000 là lựa chọn tăng tốc khi đã xác minh quyền dùng cho CIR.
- **Mỗi thay đổi có số đo và người kiểm lại.** Ghi commit, config, manifest, số query thực sự đã chấm, metric và ca sai vào log. Đề xuất merge cần nêu ảnh hưởng đã đo và phần kiểm thử. Giữ điểm holdout cho lần xác nhận các phương án đã chọn từ tập tune.

## Kiểm chứng hệ thống

Người 4 đo tác động của gate, độ sâu và cách trộn điểm. Người 5 kiểm xếp hạng và hiệu năng khi đưa cấu hình đó qua toàn bộ pipeline trên môi trường sẽ dùng để nộp.

1. **Đối chiếu các chế độ chạy.** Trên một bộ dev nhỏ, dùng cùng model, dtype, gallery và config để so `--phase all` với `stage1 → rerank → fuse` có chia shard. So danh sách ID theo thứ tự và điều tra khác biệt do điểm sát nhau, thiếu query hoặc dùng nhầm cache. Thử dừng rồi chạy tiếp một shard. Repo đã có unit test tương ứng với model dự phòng, nên lượt này cần dùng model thật ở strict mode. [Unit test các chế độ chạy](../tests/test_pipeline_and_metrics.py)
2. **Đo chi phí trên máy sẽ chạy bản nộp.** Đo trên mẫu dev cố định, có ca một ảnh, hai ảnh và ca rerank sâu. Ghi thời gian indexing offline, độ trễ truy vấn thực đo của chế độ chạy đầy đủ trên mẫu, P95, RAM/VRAM đỉnh và tốc độ theo pha. Ghi riêng độ trễ suy ra khi replay cache. Dùng tốc độ trên GPU đích và số query dự kiến để lập lịch, đặt thời điểm chuyển sang phương án dự phòng và chừa thời gian chạy lại. [Yêu cầu hiệu năng của môn](requirements.md#7-báo-cáo-kỹ-thuật--mã-nguồn-report-requirements)
3. **Kiểm tra ZIP bằng nguồn độc lập với exporter.** Khi có mẫu chính thức của Codabench, đọc lại ZIP và đối chiếu tên file, schema, toàn bộ query ID, ID ứng viên thuộc gallery và giới hạn số ảnh trả về. Exporter hiện đã kiểm query ID dự kiến và trùng lặp ứng viên, còn tư cách thuộc gallery cần được đối chiếu riêng. Kiểm thêm config, commit, checkpoint nếu có, audit `exact_pytorch` và cờ `valid_for_submission`. Dùng tập dev hoặc mẫu hợp lệ cho lần diễn tập tích hợp. [Exporter hiện tại](../src/submission/codabench_exporter.py), [Câu hỏi về định dạng nộp](requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Đầu ra của người 5 trước **12/12** gồm kết quả các phép kiểm, lệnh để thành viên khác chạy lại và lịch GPU dựa trên tốc độ đã đo. Sau khi khóa config ngày 16/12, chạy lại kiểm tra với đúng commit và môi trường của bản nộp.

## Phân tích kết quả trước khi khóa cấu hình

Ưu tiên dữ liệu đo được từ repo. Mỗi phép phân tích dưới đây giúp chốt một quyết định. Dùng chung tập tune và ghi số query trong mỗi nhóm. Chạy phương án đã chọn trên holdout để xác nhận trước ngày 16/12.

**Tách tune và holdout theo ảnh thuộc nhóm truy vấn.** Kiểm tra annotation CIRR val cho thấy **549 ảnh thuộc nhiều `img_set`**. Trong shard `7/14`, **264/299 truy vấn** có ít nhất một ảnh trong nhóm cũng xuất hiện ở shard `0/14`. Gom các `img_set` có chung ảnh thành cụm liên thông để tách chặt hơn. Có thể dùng cụm lớn nhất (**3.218/4.181 truy vấn**) để lấy mẫu tune và dùng các cụm còn lại để lấy mẫu holdout. Sau khi loại query ID đã dùng ở hai shard cũ, còn **826 truy vấn** trong các cụm holdout này. Chốt manifest trước khi xem điểm, giữ cùng gallery và báo cáo số query cùng phân bố loại lỗi trong hai phần. Nếu chỉ chạy được một tập con, chốt mẫu theo cụm trước khi đo. [Nguồn hai shard P0/P1](experiments/2026-11-25-p1-heldout-shard7.md)

**Giới hạn số lượt GPU trước khi xem điểm.** Chấm đủ 50 trên toàn CIRR val là **209.050 cặp** cho mỗi pool. Chạy thử ngắn trên GPU đích rồi chốt số query có thể chấm trước 12/12. Ưu tiên một cache cho đối chứng gate trên CIRR và hai pool được chấm đủ 50 trên mẫu dev đa ảnh đã chốt. Khi số đo cho thấy thời gian không đủ, giảm số query từ đầu bằng manifest hoặc chia shard. Đo riêng chi phí của từng pool. [Số đo rerank trong repo](experiments/2026-11-25-p0-rerank-cirr-val-subset.md)

| Ưu tiên | Việc cần làm | Quyết định từ kết quả |
| --- | --- | --- |
| **1. Tìm tầng gây lỗi** · người 1, 2 và 4 | Với mỗi query, ghi ảnh đúng có mặt ở đâu trong pool, gate đã chấm ảnh đó chưa và hạng cuối là bao nhiêu. Với truy vấn có nhiều ảnh đúng, ghi số ảnh đúng còn lại ở mỗi tầng. | Nếu mất ảnh đúng ngay ở pool, ưu tiên độ sâu pool hoặc cách ghép. Nếu gate bỏ qua ảnh đúng, thử lại độ sâu chấm. Nếu Qwen đã chấm mà vẫn xếp sai, xem điểm rerank và fusion. |
| **2. Kiểm phối hợp ảnh và chữ** · người 2 và 3 | So `image-only`, `text-only` và `image+text` trên CIRR. Trên bộ hai ảnh, so `chỉ A`, `chỉ B` và `A+B` ở các ca cần cả hai ảnh. Đọc một số ca chỉ đúng một vế và ca bị đảo vai trò ảnh. | Giữ cách ghép đơn giản nếu cả hai ảnh đã cải thiện độ phủ. Nếu A+B vẫn hay bỏ một vế, thử hợp nhất truy hồi theo từng ảnh hoặc DAG head và kiểm lại cùng bộ đo. |
| **3. Đo đánh đổi chất lượng và tốc độ** · người 4 và 5 | Dùng chung điểm top-50 để so rerank 15/25/50 và gate. Giữ nguyên fusion khi đo riêng gate. Đo lại một hoặc hai cấu hình cuối trên GPU đích. | Chọn gate nếu giữ được chất lượng đủ gần rerank đầy đủ và tiết kiệm thời gian thực tế. Nếu nhánh hai ảnh hoặc phủ định giảm mạnh, ưu tiên giữ độ sâu cho nhóm truy vấn đó. |

Mỗi lượt thử cần ghi nguồn phương pháp, đối chứng và điều kiện giữ hoặc bỏ. Nếu kết quả chưa cho thấy vấn đề cụ thể cần giải quyết, dùng phần thời gian còn lại để kiểm chứng hướng chính trên tập dev khác. [Tổng hợp hướng nghiên cứu đã có](research/2026-11-25-sota-review.md)

## Lịch thực hiện

| Thời gian | Kết quả cần có |
| --- | --- |
| **02–05/12** | Chốt commit bàn giao, nhánh làm việc, manifest holdout và ngân sách GPU dựa trên lượt chạy thử. Xác nhận với TA về phase, mẫu ZIP, giới hạn lượt nộp và cách chọn submission. Cả 5 người hoàn thành lượt kiểm tra đầu tiên của phần mình. Nhận đề xuất pipeline khác đến hết 05/12. |
| **06–12/12** | Tái lập baseline từ bản clone sạch. Có prototype truy hồi đa ảnh, điểm rerank đủ top-50 trên mẫu đã chốt và kết quả dev hai ảnh. Diễn tập xuất và kiểm ZIP bằng dữ liệu dev và mẫu chính thức nếu đã có. Nếu hướng đa ảnh chưa có số đo đủ, ưu tiên đối chứng gate và bản chạy strict để bảo vệ mốc 16/12. |
| **13–16/12** | Xác nhận phương án đã chọn trên holdout. So cách ghép ảnh, gate và fusion theo chất lượng–chi phí. **Khóa cấu hình ngày 16/12.** Nếu thử nghiệm mới chưa đủ bằng chứng, giữ cấu hình BGE-VL + Qwen có kết quả kiểm chứng tốt nhất. |
| **17–21/12** | Chạy strict đầy đủ từ commit sạch. Kiểm số query, ID, ZIP, audit `exact_pytorch`, cờ `valid_for_submission` và số đo hiệu năng. **Mục tiêu nộp trước hoặc trong 21/12.** |
| **22–23/12** | Dự phòng cho lỗi dữ liệu, lượt chạy lại và Codabench. Hạn nộp chính thức là **23/12**. |
| **24–31/12** | Hoàn thiện báo cáo, phân tích điểm private nếu đã công bố và kiểm lại hướng dẫn tái lập. Nộp báo cáo và mã nguồn trước hạn **31/12**. |

Mỗi người ghi log ngay khi chạy thí nghiệm, gồm split, commit, config, kết quả và một vài ca sai. Dùng CIRR và các tập dev hợp lệ để chọn mô hình, prompt, gate và checkpoint. PinPoint dành cho đánh giá cuối. [Yêu cầu dữ liệu và mô hình](requirements.md), [Mẫu log thí nghiệm](experiments/_template.md), [Nhật ký nộp](submissions/log.md)

## Đề xuất phương án khác

Gửi đề xuất trước **05/12** và ghi ngắn bốn điểm:

1. Lỗi cụ thể muốn giải quyết, chẳng hạn ảnh đúng vắng khỏi top-50 hoặc rerank quá chậm.
2. Mô hình, license và tổng ngân sách tham số của pipeline cuối. Trần là **4B**.
3. Phần tái sử dụng được từ repo và lượng công tích hợp.
4. Một phép thử có thể kết luận trước **12/12**, dùng cùng tập tune và metric với baseline chung. Dùng holdout để xác nhận phương án đã chọn.

Ưu tiên phương án cải thiện rõ chất lượng trên cùng tập đo, hoặc giữ chất lượng với ít thời gian xử lý hơn. Phương án được chọn phải kịp tích hợp và kiểm tra strict trước khi khóa cấu hình. Điểm từ bài báo hoặc benchmark khác giúp chọn ý tưởng để thử.
