# Kế hoạch ba tuần cho nhóm CS419

**Nhóm 5 người · 05–23/12/2026.** Khởi động ngày **05/12** và bàn giao theo từng lô. Dành **16/12** làm đệm và khóa cấu hình kiểm chứng. Chốt cấu hình nộp chậm nhất **18/12**, đặt mục tiêu nộp **21/12** và dành **22–23/12** để xử lý sự cố. Hạn báo cáo và mã nguồn là **31/12**. Đây là kế hoạch phân công ban đầu, gồm các mốc mục tiêu và giả thuyết cần kiểm chứng. [Mốc và yêu cầu của môn](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian)

**Tra trạng thái thực tế.** Pipeline mặc định dùng Shared Qwen và chấm đủ 50 ứng viên. Nhóm giữ bộ tách theo vai trò tường minh sau đối chứng trên CIRR val. Kết quả các lượt LoRA, PinPoint và lần nộp thực tế được cập nhật ở nguồn riêng. [Kiến trúc](team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số) · [Nhật ký thí nghiệm](experiments/README.md) · [Nhật ký nộp](submissions/log.md)

## 1. Câu hỏi và hướng nghiên cứu

**Khi một truy vấn cần lấy những thuộc tính khác nhau từ nhiều ảnh, biểu diễn đúng vai trò của từng ảnh có giúp đưa thêm ảnh thỏa đủ yêu cầu vào top 50 và xếp chúng cao hơn không?** Ví dụ, với “lấy dáng ghế từ ảnh A, lấy màu từ ảnh B và bỏ gối”, ảnh đích phải thỏa cả ba điều kiện. Ảnh đúng dáng hoặc đúng màu riêng lẻ có thể giúp hệ thống tìm ra vùng ứng viên hữu ích, nhưng gây nhiễu nếu đứng đầu kết quả.

CIRR cho một ảnh tham chiếu, một câu chỉnh sửa và một ảnh đích được gán nhãn. PinPoint đặt thêm bài toán nhiều ảnh tham chiếu, nhiều đáp án đúng, ứng viên gần đúng có nhãn âm và các cách diễn đạt tương đương. PinPoint lấy trung bình embedding ảnh làm đối chứng cho các mô hình thiếu cơ chế ghép nhiều ảnh và ghi nhận truy vấn đa ảnh vẫn khó sau khi rerank. i-CIR cho thấy thêm lý do để dùng ca đối chứng có ảnh gần đúng về hình hoặc chữ. Điểm tốt trên truy vấn thông thường có thể che việc hệ thống dùng một nguồn thông tin là đủ. [CIRR, ICCV 2021](https://arxiv.org/abs/2108.04024), [PinPoint, CVPR 2026](https://arxiv.org/html/2603.04598v1), [i-CIR, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6391a02f02dc529cfa3f242fb4343c6a-Abstract-Conference.html)

Kiến trúc nghiên cứu gồm **tìm một shortlist trên kho ảnh cố định → kiểm tra ứng viên với ảnh tham chiếu và câu chỉnh sửa → xếp hạng**. Nhóm dùng một bộ mã hóa chung để giữ ổn định không gian ảnh và ngân sách tham số. Thử nghiệm chính tập trung vào câu hai ảnh có vai trò phân biệt được. Pipeline chung xử lý toàn bộ đầu vào 1..N ảnh theo đề. Khi vai trò không xác định được một cách tự động, dùng đường ghép chung và ghi tỷ lệ truy vấn đi qua đường này.

```mermaid
flowchart TD
    accTitle: Sơ đồ truy hồi ảnh hai tầng
    accDescr: Mỗi lượt thử dùng một trong ba phương án truy hồi. Tầng hai chấm ứng viên và trộn điểm để trả danh sách ID ảnh.

    QUERY["Truy vấn<br/>1–N ảnh tham chiếu + câu mô tả"]
    INDEX[("FAISS FlatIP<br/>Kho ảnh mã hóa offline<br/>bằng BGE-VL-large")]

    subgraph RETRIEVAL["Tầng 1 · Truy hồi"]
        ENCODE["Chuẩn hóa câu và tạo truy vấn<br/>Cùng BGE-VL-large và FAISS"]
        ENCODE --> A0["A0 · Ghép chung<br/>Toàn bộ ảnh + cả câu<br/>Chọn theo cosine"]
        ENCODE --> A1["A1 · Tìm rộng<br/>Nhánh chung + từng ảnh với cả câu<br/>RRF chọn ứng viên"]
        ENCODE --> A2["A2 · Gắn vai trò<br/>Nhánh chung + từng ảnh với điều kiện riêng<br/>RRF · Vai trò mơ hồ → ghép chung"]
        A0 --> POOL["Shortlist riêng mỗi lượt thử<br/>Tối đa 50 ID và điểm cosine<br/>của truy vấn ghép chung"]
        A1 --> POOL
        A2 --> POOL
    end

    QUERY --> ENCODE
    INDEX -.-> ENCODE

    subgraph RERANK["Tầng 2 · Xếp hạng lại"]
        DEPTH["Chọn độ sâu chấm<br/>Cố định 15 / 25 / 50 hoặc gate thích ứng"]
        DEPTH --> VERIFY["Qwen3-VL-Reranker-2B<br/>Chấm ứng viên cùng truy vấn<br/>Tổng thể hoặc từng điều kiện"]
        VERIFY --> FUSION["Trộn điểm và xếp hạng<br/>Cosine + điểm verifier khi có"]
    end

    POOL --> RERANK
    POOL -. Điểm cosine .-> FUSION
    FUSION --> RESULT["Đầu ra · 1–50 ID ảnh theo thứ tự liên quan"]

    style RETRIEVAL fill:#edf4fc,stroke:#a7bdde,color:#192c42;
    style RERANK fill:#f2eff8,stroke:#bcadd3,color:#30264c;
    classDef default fill:#ffffff,stroke:#9bacbf,color:#192c42;
    classDef focus fill:#e4f3ee,stroke:#5f9688,color:#144d43;
    classDef output fill:#dce9fa,stroke:#779ac1,color:#203b59;
    class A2 focus;
    class POOL,RESULT output;
```

**Hình 1.** A1 và A2 dùng cùng ngân sách truy hồi và cùng RRF. Khi so cách chấm của verifier hoặc độ sâu chấm, giữ cố định shortlist. [Truy hồi và RRF](../src/pipeline/cir_pipeline.py#L394) · [Gate và trộn điểm](../src/pipeline/stages.py#L109)

| Giả thuyết | Bằng chứng cần có | Kết quả dẫn đến quyết định khác |
| --- | --- | --- |
| **H1 · Truy hồi theo vai trò giúp tìm thêm ảnh đúng.** Dùng từng ảnh cùng điều kiện tương ứng để mở rộng tìm kiếm. | Phương án gắn vai trò vượt phương án tìm nhiều nhánh cùng ngân sách về Recall@50. Khi dùng cùng verifier, ảnh tìm thêm có cơ hội lên hạng hữu ích. | Nếu tìm nhiều nhánh đã mang lại toàn bộ lợi ích, dùng cách ghép đơn giản hơn. Nếu Recall tăng mà mAP giảm, kiểm ứng viên chỉ đúng một vế và cách xếp hạng trước khi chọn. |
| **H2 · Kiểm từng điều kiện giúp phân biệt ảnh đúng đủ với ảnh gần đúng.** | Trên cùng shortlist, tỷ lệ xếp đúng cặp ảnh đầy đủ–gần đúng và mAP@10 cải thiện. Lợi ích còn thấy khi gán vai trò tự động. | Nếu chỉ có ích khi dùng điều kiện viết sẵn theo nhãn dev, kết luận giới hạn nằm ở khâu xác định điều kiện. Nếu tỷ lệ thắng cặp tăng mà thứ hạng cuối giảm, kiểm cách trộn điểm hoặc giữ chấm tổng thể. |
| **H3 · Chấm thích ứng có thể tiết kiệm thời gian mà giữ chất lượng.** | Gate giữ chất lượng gần mức chấm đủ và đạt lợi ích so với độ sâu cố định có ngân sách tương đương. Tiết kiệm được xác nhận trên máy đích. | Nếu chấm sâu ít giúp hoặc tín hiệu gate phân bổ sai, chọn một độ sâu cố định đã kiểm chứng. |

**H1 là hướng phát triển chính.** H2 kiểm xem hệ thống có tận dụng được ứng viên tìm thêm và cũng có thể đóng góp độc lập trên pool cơ sở. H3 quyết định chi phí khi vận hành cấu hình đã chọn. WISER là tiền lệ cho việc tìm bằng nhiều nguồn, còn RRF là một cách hợp nhất thứ hạng đã công bố. Đóng góp cần chứng minh ở đây là giá trị của **việc gắn điều kiện với đúng ảnh** và giới hạn của nó ở cùng số chỗ trong shortlist. [WISER, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_WISER_Wider_Search_Deeper_Thinking_and_Adaptive_Fusion_for_Training-Free_CVPR_2026_paper.html), [RRF, SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf)

## 2. Dữ liệu cho từng quyết định

- **CIRR val là phép đo mặt bằng.** Chạy chỉ ảnh, chỉ chữ và ảnh + chữ trên cùng kho ảnh và cùng quy tắc xử lý ảnh tham chiếu trong kết quả. Dùng để đo chất lượng chung và phát hiện giảm điểm ở truy vấn một ảnh. Khi cần huấn luyện, dùng CIRR train và chọn cấu hình trên phần phát triển đã định trước. [Bài báo và giao thức CIRR](https://cirr.zheyuanliu.me/)
- **Bộ dev đa ảnh độc lập kiểm cơ chế.** Người 1 và 3 chọn ảnh từ nguồn công khai có quyền sử dụng phù hợp. Mỗi nhóm ca có ảnh đúng đủ, ảnh chỉ đúng A, ảnh chỉ đúng B và ảnh vi phạm một yêu cầu cụ thể nếu có. Với phủ định, ghi rõ khi thuộc tính hiện diện, vắng mặt hoặc khó quan sát. Chọn một số ca có nhiều đáp án hợp lệ. Huy rà mẫu nhãn tune và kiểm ID, nhóm trùng trong manifest. Bảo xử lý ca bất đồng và quản lý nhãn holdout.
- **Mỗi biến thể phải có kết quả mong đợi rõ ràng.** Đổi ảnh B và giữ câu khi biết ảnh đích phải thay đổi theo B. Đảo thứ tự ảnh đồng thời cập nhật cách gọi A/B để giữ nguyên ngữ nghĩa, rồi kiểm việc giữ đáp án. Với paraphrase, giữ tập đáp án và kiểm cả chất lượng lẫn độ dao động giữa các cách diễn đạt. Một hệ thống xếp hạng sai giống nhau ở mọi paraphrase vẫn có độ dao động thấp.
- **Tách tinh chỉnh và kiểm chứng theo nhóm tình huống.** Giữ mọi biến thể, ảnh tham chiếu dùng chung và bản gần trùng liên quan ở cùng phần. Khóa danh sách query và tiêu chí chọn phương án trước khi mở kết quả kiểm chứng. Báo cáo số nhóm độc lập bên cạnh số query. Dùng chính phần kiểm chứng để xác nhận phương án đã chọn trên tập tinh chỉnh.
- **Ghi mức độ đầy đủ của nhãn.** Với ca đối chứng nhỏ, ưu tiên chấm toàn bộ ứng viên của ca để so trực tiếp. Với truy hồi trên kho rộng, nếu cần bổ sung nhãn thì lấy hợp các kết quả từ các phương án theo quy tắc đã định và ẩn nguồn phương án khi chấm. Báo cáo Recall theo tập đáp án đã biết và tỷ lệ ảnh chưa có nhãn ở top đầu. Một ảnh chưa được chấm có thể là đáp án mới. CIRCO val là phép kiểm bổ sung cho nhiều đáp án nếu nguồn và quyền sử dụng sẵn sàng. [Đánh giá với nhãn không đầy đủ, SIGIR 2004](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information), [CIRCO, ICCV 2023](https://arxiv.org/abs/2303.15247)

PinPoint dành cho đánh giá cuối. Nhóm dùng CIRR và dev hợp lệ để chọn mô hình, thiết kế câu lệnh tự động, tinh chỉnh và chốt ngưỡng. Ghi nguồn và quyền sử dụng cho dữ liệu ngoài, đồng thời khai báo các nguồn dùng để train hoặc fine-tune mô hình cuối trong báo cáo. [Quy định dữ liệu và sử dụng AI](requirements.md)

## 3. Thí nghiệm và điều kiện kết luận

### A. Tầng 1 · Tìm rộng hơn hay hiểu đúng vai trò?

| Phương án | Cách tạo một shortlist tối đa 50 ID | Phép so trả lời |
| --- | --- | --- |
| **A0 · Ghép chung** | Một truy vấn biểu diễn tất cả ảnh và toàn bộ câu. | Mốc để biết một lượt truy hồi bỏ sót bao nhiêu ảnh đúng. |
| **A1 · Tìm rộng** | Nhánh ghép chung và các nhánh theo từng ảnh, mỗi nhánh riêng dùng câu đầy đủ. Hợp nhất thứ hạng rồi chọn 50 ID. | A1 so với A0 cho biết lợi ích của việc có thêm lượt tìm. |
| **A2 · Gắn vai trò** | Giữ nhánh ghép chung. Các nhánh riêng dùng ảnh cùng điều kiện mà câu gán cho ảnh đó. Dùng cùng quy tắc hợp nhất với A1. | A2 so với A1 cho biết điều kiện riêng theo vai trò có đem thêm lợi ích. |

Giữ kho ảnh, bộ mã hóa, số lượt tìm giữa A1 và A2, số ứng viên tối đa mỗi nhánh và quy tắc hợp nhất cố định. Ghi thời gian mã hóa query và truy hồi vì các câu riêng có thể có chi phí khác nhau. Khởi đầu bằng cách tự động tách các mẫu quy chiếu rõ. Chạy thêm một đối chứng trên các ca đã gán nhãn, hoán đổi điều kiện giữa hai nhánh khi cả hai cách ghép vẫn có nghĩa. Nếu A2 cải thiện mà hoán đổi sai điều kiện vẫn cho kết quả tương tự, bằng chứng về vai trò còn yếu. Ghi riêng độ phủ của cách tách vai trò và tỷ lệ lỗi gán sai ảnh.

Báo cáo A1 và A2 trên cùng nhóm query mà A2 xác định được vai trò theo quy tắc đã khóa. Sau đó đo cả hệ thống trên toàn bộ tập hai ảnh, tính cả các query đi qua đường ghép chung. Phép đo đầu giúp giải thích cơ chế ở cùng ngân sách tìm kiếm. Phép đo sau cho biết cơ chế ấy hữu ích với bao nhiêu query trong thực tế.

Đo **Recall@50 với ảnh đúng đủ**, số ảnh đúng được thêm hoặc bị loại so với A0, và tỷ lệ ảnh chỉ đúng một vế trong top đầu. Nếu H1 có tín hiệu trên tập tune, so tác động lên thứ hạng cuối trên hai pool ưu tiên của cùng một mẫu. Dùng **một verifier đã chọn**, chấm đủ 50 hoặc toàn bộ shortlist nhỏ hơn, và tính điểm tầng 1 theo cùng quy tắc, chẳng hạn dùng điểm truy vấn ghép chung. Sau đó mới đo ảnh hưởng của việc giữ thứ tự hợp nhất cho pipeline cuối.

**Chẩn đoán A0 trước rerank.** Huy bàn giao hạng của ảnh đúng theo query và Recall@15/25/50 cho chỉ ảnh, chỉ chữ và ảnh + chữ trên cùng kho ảnh. Các mốc này cho biết ảnh đúng vắng khỏi top 50 hay nằm sau độ sâu verifier sẽ chấm. Trên các cặp Bảo đã xác nhận **đổi ảnh tham chiếu, giữ nguyên câu và đổi đáp án**, tính tỷ lệ cặp mà A0 xếp đáp án tương ứng cao hơn đáp án đối chứng ở cả hai lượt. Hai ảnh cùng vắng khỏi shortlist tính là trượt. Báo số cặp đủ nhãn và số cặp qua phép kiểm.

### B. Tầng 2 · Tìm thấy rồi thì xếp đúng không?

Người 4 chạy hai phép đo. Trên bộ cặp kiểm soát, xem **ảnh đúng đủ có được chấm cao hơn ảnh chỉ sai một điều kiện** và ghi tỷ lệ hòa. Phép so chính của H2 dùng **một pool A0 đã khóa theo query**. Trên pool đó, so **thứ hạng tầng 1**, **rerank theo mức phù hợp tổng thể** và **rerank có kiểm từng điều kiện**. Hai kiểu rerank dùng cùng ứng viên, model và quy tắc trộn điểm nếu áp dụng. Phúc dùng đầu ra tách điều kiện tự động của Thắng ngay cả khi shortlist do A0 tạo. Khi vai trò mơ hồ, dùng chấm tổng thể và ghi lượt fallback. Báo kết quả trên nhóm tách được vai trò và trên cả lô. Ghi số lượt chấm và thời gian phát sinh của cách kiểm từng điều kiện. Giữ yêu cầu bắt buộc và sở thích mềm riêng trong cách cho điểm. Nếu thuộc tính khó quan sát, ghi mức bất định để kiểm xem việc phạt có đẩy ảnh tốt xuống quá sâu.

Phân tích trước và sau trộn điểm. Nếu verifier cho ảnh đúng điểm cao hơn nhưng thứ hạng cuối vẫn tụt, xem lại fusion. Nếu verifier đã ưu tiên ảnh chỉ đúng một vế trong cùng một shortlist, xem khâu nhận diện thuộc tính hoặc gán nhầm ảnh. Khi dùng điều kiện do người gán nhãn viết để chẩn đoán, ghi rõ đây là phép đo tiềm năng trên dev. Chất lượng cấu hình cuối được đo bằng điều kiện tạo tự động.

Nếu cả H1 và H2 có tín hiệu tốt và còn ngân sách GPU, kiểm tương tác trên cùng một mẫu nhỏ bằng bốn cấu hình. Chấm tổng thể và chấm theo điều kiện trên cả pool cơ sở lẫn pool từ phương án truy hồi đã chọn. Phép đo này cho thấy verifier mới có giúp riêng với các ứng viên mới tìm được hay có ích ngay cả trên pool cơ sở. Nếu kiểm từng vế cần nhiều lượt gọi hơn, đối chiếu thêm với chấm tổng thể ở cùng thời gian cho phép khi ra quyết định triển khai.

### C. Gate · Chấm sâu thêm có đáng chi phí?

Dùng một pool cố định và điểm chấm đủ để thử các độ sâu **15, 25, 50** và một gate đơn giản. Mọi phương án giữ cùng quy tắc xếp ảnh chưa chấm và trộn điểm. Đo trên tập tinh chỉnh query nào hưởng lợi, chịu hại hoặc hầu như giữ nguyên khi chấm sâu. Một query khó vì thiếu ảnh đúng ở tầng 1 có thể hưởng lợi rất ít từ việc chấm sâu. Khoảng cách điểm giữa các ảnh đầu bảng, mức đồng thuận giữa các nhánh và số điều kiện là các tín hiệu cần kiểm. Nghiên cứu về xếp hạng văn bản cũng ghi nhận tín hiệu dự báo độ khó thông dụng có thể dự báo kém độ sâu hữu ích. [Optimal Re-Ranking Depth, SIGIR 2026](https://arxiv.org/abs/2611.05908)

So gate với **độ sâu cố định gần cùng số lượt chấm trung bình** và với **chấm đủ 50**. Nếu đủ thời gian, hoán đổi quyết định nông/sâu giữa các query để kiểm xem cách phân bổ có giá trị khi tổng lượt chấm giữ nguyên. Tính cả chi phí đọc ảnh, tiền xử lý và tín hiệu gate nếu nó cần chạy thêm model. Chọn một hoặc hai cấu hình để chạy trực tiếp trên cùng máy, cùng lô query, cùng cách warm-up và batching. Báo cáo số lượt chấm, độ trễ trung bình, P95 và RAM/VRAM đỉnh. Đo chi phí xây index offline riêng.

**Pool để quyết định gate.** Khoa thử replay trước với cache A0. Nếu A1 hoặc A2 là ứng viên trên tune, Thắng giao shortlist của phương án đó trên lô đã khóa, Phúc chấm đủ bằng **một cách chấm đã chọn**, rồi Khoa đo lại gate hoặc độ sâu cố định trên chính pool mới. Quyết định đem đi kiểm chứng dựa trên số đo tune của pool ứng viên. Nếu chưa đủ số đo để chọn gate, dùng cấu hình độ sâu cố định đã chạy trên tune để kiểm chứng. Trên holdout, Phúc cấp điểm chấm đủ cho đối chứng và Khoa đo trực tiếp pipeline ứng viên với cấu hình đã khóa.

### Cách đọc kết quả chung

- **Một bảng ghép nối theo query.** Ghi ảnh đúng có lọt shortlist không, hạng ban đầu, ứng viên nào đã được verifier chấm, hạng sau verifier và hạng cuối. Mỗi tầng có một lỗi cần sửa. Với nhiều đáp án, theo dõi số ảnh đúng đi qua từng tầng.
- **Một chỉ số chính cho mỗi quyết định.** Dùng Recall@50 cho tầng tìm kiếm, mAP@10 cho quyết định chất lượng cuối và độ trễ thực đo cho gate ở mức chất lượng chấp nhận được. Báo cáo thêm mAP và Recall ở các K theo đề. Kiểm riêng nhóm hai ảnh, phủ định và paraphrase vì điểm tổng có thể che suy giảm ở nhóm nhỏ. [Độ đo của môn](requirements.md#5-đánh-giá-evaluation)
- **So ghép cặp trên cùng query.** Báo cáo chênh lệch tuyệt đối, số ca cải thiện và suy giảm, cùng khoảng bất định theo nhóm query nếu mẫu đủ lớn. Với mẫu nhỏ, nêu số ca và phạm vi kết luận. Trước khi xem điểm kiểm chứng, ghi mức cải thiện đáng để tích hợp, mức giảm chất lượng cho phép của gate và mức suy giảm tối đa chấp nhận được ở nhóm quan trọng. Dùng các mốc này để chốt cấu hình.

## 4. Phân công và bàn giao song song

| Người và trách nhiệm | Khởi động 05–08/12 | Bàn giao chính 09–15/12 | Metric chính và tiêu chí bàn giao |
| --- | --- | --- | --- |
| **1 · Bảo · Dữ liệu và đánh giá** | Viết hướng dẫn gán nhãn. Giao lô nhỏ có đối chứng và chốt đơn vị chia nhóm. Bắt đầu rà nguồn ảnh và quyền sử dụng. | Danh sách tune/holdout, nhãn từng điều kiện, các nhóm lỗi và bảng chấm chung. Người 1 quản lý các nhãn kiểm chứng để cả nhóm chốt cấu hình trước khi xem điểm. | **Số nhóm tình huống độc lập hợp lệ** theo loại ca. Yêu cầu 0 nhóm trùng giữa tune và holdout. Ca kiểm vai trò có ảnh đúng đủ và ảnh chỉ đúng một vế. Huy rà mẫu nhãn tune. Bảo ghi số bất đồng cùng cách xử lý. |
| **2 · Huy · Retrieval cơ sở và chẩn đoán** | Chọn bộ mã hóa và kho ảnh dùng chung cùng người 3. Dựng đối chứng chỉ ảnh, chỉ chữ, ảnh + chữ và A0. | Shortlist A0, bảng hạng ảnh đúng, phép đổi ảnh giữ nguyên câu và thời gian truy hồi. Hỗ trợ Bảo kiểm manifest và rà mẫu nhãn tune. | **Recall@15/25/50 trước rerank** cho ba chế độ đầu vào trên cùng kho ảnh. Báo **tỷ lệ xếp đúng cả hai lượt** của cặp đổi ảnh, kèm số cặp đủ nhãn. Tái lập được A0 và bàn giao shortlist theo query ID. |
| **3 · Thắng · Phương pháp truy hồi đa ảnh** | Dựng khung A1/A2 và chốt đầu ra tách điều kiện với Phúc. Cùng Bảo viết ca đổi ảnh, đổi vai trò và paraphrase. | Cache A1/A2 dùng định dạng của A0, đầu ra tách điều kiện tự động và bảng truy hồi ghép cặp. Đề xuất phạm vi A2 dựa trên tune trước mốc khóa 16/12. | **ΔRecall@50 (A2 − A1)** trên ảnh thỏa đủ điều kiện, ở cùng ngân sách. Báo số ca thêm hoặc mất ảnh đúng, độ phủ gán vai trò và kết quả khi hoán đổi điều kiện. Đo cả nhóm xác định được vai trò lẫn toàn tập có tính fallback. |
| **4 · Phúc · Chất lượng verifier** | Thử reranker trên cặp có nhãn của Bảo. Chốt với Thắng cách nhận điều kiện tự động, gồm cả truy vấn mà A0 tạo shortlist. | So hai cách chấm trên pool A0 đã khóa, bàn giao cache chấm đủ cho Khoa theo từng lô. Nếu chọn A1/A2 làm ứng viên, chấm pool đó bằng một cách chấm đã chọn. | **Tỷ lệ ảnh đúng đủ thắng ảnh chỉ sai một vế**, kèm tỷ lệ hòa và **ΔmAP@10 sau trộn điểm**. So chấm tổng thể với kiểm từng điều kiện trên cùng shortlist và model. Bàn giao điểm theo từng cặp để Khoa chạy lại các độ sâu. |
| **5 · Khoa · Gate và hiệu năng** | Thiết kế phép so độ sâu và ngân sách. Dùng bảng điểm giả lập kiểm cách tính và bắt đầu đo thử chi phí một lô query trên máy đích. | Đường chất lượng–chi phí, kết quả so với độ sâu cố định, độ trễ và bộ nhớ thực đo. Nhận trách nhiệm ghép và tái lập cấu hình đã chọn cùng người 2–4. | **P95 độ trễ đầu-cuối thực đo**, kèm mAP@10 và số lượt chấm trung bình. So gate với chấm đủ 50 và độ sâu cố định gần cùng ngân sách. Giữ cùng máy, query, warm-up và batching. Ghi thêm độ trễ trung bình và RAM/VRAM đỉnh. |

**Cách xác nhận task đã hoàn thành.** Một thành viên khác có thể chạy lại phép đo từ lệnh, cấu hình và dữ liệu đã ghi. Kết quả bàn giao gồm bảng số, các ca lỗi và kết luận được phép đo hỗ trợ. Nhóm chốt ngưỡng để chọn cấu hình trước khi xem điểm holdout.

**Nhóm trưởng** quản lý tài khoản nộp, xác nhận định dạng, phase, hạn mức nộp và cách chọn lần nộp được tính.

**Đầu ra cần thống nhất trong giai đoạn 05–08/12.**

- **Huy và Thắng → Phúc.** Mỗi shortlist ghi `query_id`, thứ tự ảnh tham chiếu, câu chỉnh sửa, mã gallery, phương án A0/A1/A2, mã cấu hình và danh sách ID, hạng, điểm cosine của ứng viên.
- **Thắng → Phúc.** Với mỗi `query_id`, bước tách tự động trả trạng thái `ok` hoặc `ambiguous` và danh sách điều kiện. Mỗi điều kiện ghi `reference_id`, nội dung, cờ bắt buộc và cờ phủ định. Điều kiện chung như “bỏ gối” có `reference_id` rỗng. Khi kết quả là `ambiguous`, truy hồi dùng nhánh ghép chung và verifier chấm tổng thể. Thắng chịu trách nhiệm tạo đầu ra. Phúc dùng đầu ra này với shortlist từ bất kỳ phương án nào. Nhãn của Bảo dùng để kiểm chứng và đo đối chứng trên dev.
- **Phúc → Khoa.** Mỗi lô cache ghi mã lô, mã pool, `query_id`, `candidate_id`, điểm verifier, cách chấm, model và mã cấu hình. Giao điểm của toàn bộ shortlist đã khóa, tối đa 50 ứng viên mỗi query, để Khoa replay các độ sâu trên cùng lô.

**Chỉ xếp lịch GPU sau một lượt đo ngắn.** Với mỗi pool, một lượt chấm đủ có tối đa **số query × 50 cặp**. Cộng số cặp của các pool và các cách chấm được chọn, rồi dùng tốc độ thực đo để chừa thời gian cho lượt kiểm chứng và chạy lại. Dùng lại điểm cho cùng cặp query–ứng viên khi model, ảnh đầu vào và thiết lập chấm giống nhau. Nếu thời gian hạn chế, chốt trước một mẫu nhỏ hơn theo nhóm, dùng cùng mẫu và cùng độ sâu cho các phương án chính. Ưu tiên đủ đối chứng A0/A1/A2 ở tầng 1 và phép so verifier trên pool A0 đã khóa. Dành lượt chấm pool thứ hai cho phép xác nhận cấu hình truy hồi có tín hiệu.

## 5. Timeline và mốc ra quyết định

| Khoảng thời gian | Việc làm song song | Kết quả cần có |
| --- | --- | --- |
| **05–08/12 · Khởi động và chạy thử** | Ngày 05/12 bắt đầu phân công. Bảo chuẩn bị lô mẫu. Huy và Thắng chốt kho ảnh, Thắng và Phúc chốt đầu ra tách điều kiện, Phúc và Khoa chốt cache và đo thử một lô. | Có lô nhỏ chạy qua các bước chính và ước tính chi phí GPU. Có thể dùng lô dev hoặc fixture hiện có để thử trong lúc chờ lô của Bảo. |
| **08–12/12 · Chuẩn bị dữ liệu và giao shortlist dần** | Bảo chốt lô tune mục tiêu vào **10/12** và giữ nhãn holdout. Huy giao A0 trước. Thắng giao A1/A2 theo từng lô trong **09–12/12**. | Phúc nhận được cache A0 để bắt đầu chấm. Khóa danh sách query và pool của từng phép so trước khi tính kết quả chính. |
| **10–15/12 · Đối chứng và ghép thử** | Huy và Thắng hoàn tất bảng truy hồi. Phúc so hai cách chấm trên A0 và giao điểm dần cho Khoa. Khi A1/A2 có tín hiệu ở lô đầu, chuyển sớm một lô shortlist của pool đó cho Phúc và Khoa để kiểm bằng cách chấm đã chọn. | Có số liệu tune để chọn ứng viên và một cấu hình đơn giản đã chạy được. Ưu tiên mẫu chung đủ đối chứng khi một lô giao chậm. |
| **16/12 · Đệm và khóa cấu hình kiểm chứng** | Hoàn tất lượt chạy lại cần thiết, ghi ngưỡng đạt và đối chiếu thời gian chạy toàn bộ do Khoa ước tính với lịch GPU. Nếu phép thử mở rộng còn thiếu bằng chứng hoặc vượt khung chạy, chọn cấu hình đã chạy được trên tune và phù hợp thời gian còn lại. | Khóa ứng viên, phương án dự phòng, manifest và lệnh chạy trước khi Bảo mở nhãn holdout. |
| **17–18/12 · Xác nhận trên holdout** | Chạy các cấu hình đã khóa. Phúc cấp điểm chấm đủ từ pool ứng viên, Khoa đo đầu-cuối, Bảo chấm theo tiêu chí đã ghi. | Chốt cấu hình nộp chậm nhất **18/12**. Nếu ứng viên trượt tiêu chí, xác nhận phương án dự phòng đã chọn trên tune. |
| **19–21/12 · Chạy và nộp** | Bắt đầu chạy toàn bộ pipeline ngay khi đã chốt phương pháp. Kiểm hợp lệ đầu ra, lưu diagnostics và viết các phần báo cáo từ kết quả đã có. | Mục tiêu có lần nộp hợp lệ vào **21/12** từ tài khoản nhóm trưởng. |
| **22–23/12 · Dự phòng** | Xử lý gián đoạn GPU, lỗi dữ liệu hoặc định dạng theo quy cách chính thức. | Hạn Codabench **23/12**. |
| **24–31/12 · Báo cáo và tái lập** | Mỗi người viết phương pháp, đối chứng, ca thất bại và giới hạn của mình. Thành viên khác chạy lại quy trình từ hướng dẫn. | Hạn **31/12** có báo cáo và mã nguồn khớp với phương pháp đã nộp, kèm số đo và hướng dẫn tái lập. |

**Cách bàn giao khi lịch bị trễ.** Giao lô chạy được trước, kèm mã manifest, phạm vi dữ liệu và cấu hình. Phúc có thể chấm từ A0 và Khoa có thể thử replay từ cache mẫu trong lúc Thắng hoàn thiện A2. Nếu cần thu nhỏ lượt so chính, chốt một mẫu chung theo nhóm tình huống rồi chạy các đối chứng trên chính mẫu đó. Phép so hai cách chấm trên hai pool và các nhánh nghiên cứu bổ sung chỉ thực hiện khi còn ngân sách.

**Mốc khóa trước khi mở holdout.** Chậm nhất **16/12**, lưu phiên bản ứng viên và dự phòng, phạm vi A2 và fallback, cách chấm và trộn điểm, ngưỡng gate hoặc độ sâu cố định, cùng các mức chất lượng, độ trễ và suy giảm theo nhóm chấp nhận được. Từ **17–18/12**, holdout dùng để xác nhận các lựa chọn đã khóa. Mọi tinh chỉnh thuộc giai đoạn tune.

### Timeline theo từng người

#### Bảo · Dữ liệu và đánh giá

- **05–08/12.** Giao lô mẫu có ảnh đúng đủ, ảnh chỉ đúng A và ảnh chỉ đúng B. Chốt cách gán nhãn và ghi nguồn ảnh.
- **08–10/12.** Hoàn thiện lô tune chính, cùng Huy rà mẫu nhãn và kiểm nhóm trùng. Giao manifest và nhãn tune đã khóa, đồng thời giữ nhãn holdout.
- **11–15/12.** Kiểm bộ chấm trên tune và báo số nhóm hợp lệ theo loại ca. Giao lô đã kiểm trước nếu lô mở rộng cần thêm thời gian.
- **17–18/12.** Chấm các cấu hình đã khóa bằng tiêu chí ngày 16/12. Giao kết quả đạt hoặc trượt, bảng điểm theo nhóm và độ phủ nhãn.
- **19–21/12.** Đối chiếu query ID và quy cách đánh giá với bản nộp cùng nhóm trưởng.
- **24–31/12.** Viết phần nguồn dữ liệu, cách chia nhóm, quy tắc gán nhãn và giới hạn của bộ kiểm chứng.

#### Huy · Retrieval cơ sở và chẩn đoán

- **05–08/12.** Chốt encoder, kho ảnh và định dạng shortlist với Thắng. Chạy thử A0 trên lô nhỏ.
- **09–12/12.** Giao cache A0 theo từng lô cho Phúc. Tái lập ba chế độ đầu vào trên CIRR val, kiểm manifest và rà mẫu nhãn tune cùng Bảo.
- **13–15/12.** Bàn giao bảng hạng ảnh đúng, Recall@15/25/50, tỷ lệ cặp đổi ảnh xếp đúng cả hai lượt, thời gian truy hồi và cấu hình tái lập.
- **17–18/12.** Xác nhận truy vấn một ảnh và phép đổi ảnh trên các lô holdout tương ứng. Kiểm tra encoder và chỉ mục của ứng viên.
- **19–21/12.** Xác nhận chỉ mục chạy bản nộp khớp encoder và danh sách ảnh. Bàn giao log truy hồi và chi phí lập chỉ mục offline.
- **24–31/12.** Viết phần baseline, các ca hụt pool và lệnh tái lập.

#### Thắng · Phương pháp truy hồi đa ảnh

- **05–08/12.** Chốt đầu ra tách điều kiện với Phúc và ca đối chứng với Bảo. Dựng A1/A2 trên lô mẫu.
- **09–12/12.** Giao cache A1/A2 theo từng lô với định dạng của A0. Kiểm đổi ảnh, hoán đổi điều kiện và paraphrase ở cùng ngân sách.
- **13–15/12.** Bàn giao ΔRecall@50, độ phủ tách vai trò và số ca thêm hoặc mất ảnh đúng. Đề xuất phạm vi A2 dựa trên tune. Nếu nhóm chọn A1/A2, giao shortlist ứng viên cho Phúc và Khoa.
- **17–18/12.** Chạy cấu hình và đối chứng đã khóa trên holdout. Báo độ phủ và mức đạt theo tiêu chí ngày 16/12.
- **19–21/12.** Kiểm log gán vai trò và fallback của bản nộp.
- **24–31/12.** Viết phương pháp A2, phân tích ca cải thiện và suy giảm, cùng giới hạn của cách tự gán vai trò.

#### Phúc · Chất lượng verifier

- **05–08/12.** Chốt đầu ra điều kiện với Thắng và định dạng cache với Khoa. Thử reranker và gửi một cache mẫu để đo chi phí.
- **09–12/12.** Nhận A0 theo lô và bắt đầu so hai cách chấm trên shortlist đã khóa. Giao điểm chấm đủ từng lô cho Khoa.
- **13–15/12.** Bàn giao tỷ lệ thắng, tỷ lệ hòa và ΔmAP@10 sau trộn điểm. Nếu dùng A1/A2 làm ứng viên, chấm đủ lô tune trên pool đó bằng một cách đã chọn.
- **17–18/12.** Chấm đủ lô đối chứng holdout trên pool ứng viên bằng cách chấm đã khóa, giao cache cho Khoa và kiểm ca thứ hạng tụt sau trộn.
- **19–21/12.** Chạy verifier theo cấu hình đã chốt và kiểm log ứng viên được chấm.
- **24–31/12.** Viết phần thiết kế phép chấm, chi phí và các ca khó nhận diện đủ điều kiện.

#### Khoa · Gate và hiệu năng

- **05–08/12.** Chốt định dạng cache với Phúc, dựng replay cho mốc 15/25/50 và đo thử một lô nhỏ trên máy đích.
- **09–12/12.** Thử replay trên cache mẫu hoặc A0 giao sớm. Đo warm-up, batching và thời gian mỗi lượt chấm để lập lịch GPU.
- **13–15/12.** So gate với độ sâu cố định và chấm đủ trên pool ứng viên. Kiểm thử đóng gói trên dev và dự trù thời gian chạy toàn bộ, kiểm đầu ra và nộp trước hạn.
- **17–18/12.** Đo trực tiếp cấu hình đã khóa và đối chứng trên cùng pool, máy và lô holdout. Bàn giao mAP@10, độ trễ trung bình, P95 và RAM/VRAM đỉnh.
- **19–21/12.** Chạy pipeline đã chốt, lưu log và diagnostics, rồi bàn giao đầu ra cho nhóm trưởng nộp.
- **24–31/12.** Viết phần hiệu năng, phần cứng, thiết lập đo và hướng dẫn tái lập.

**22–23/12 là mốc dự phòng chung.** Khi có lỗi chạy hoặc lỗi đầu ra, người phụ trách công đoạn đó xử lý cùng Khoa và nhóm trưởng theo cấu hình đã khóa.

### Phạm vi và điều kiện bản nộp

**Giới hạn phạm vi trước mốc khóa 16/12.** Nếu bộ đa ảnh chưa đủ để kết luận, giữ hướng đó ở mức thử nghiệm và dùng các đối chứng đã đủ dữ liệu để ra quyết định. Chỉ mở nhánh đặc trưng vùng hoặc huấn luyện thêm khi có lỗi rõ ràng, dữ liệu hợp lệ và đủ thời gian hoàn tất đối chứng trên tune trong khung 10–15/12.

**Điều kiện bản nộp.** Kiểm tổng tham số neural thực tế **≤ 4B**, quyền sử dụng và trạng thái open-source/open-weight, inference tự động bằng model thật, toàn bộ query ID và ID ứng viên hợp lệ, và schema chính thức do Codabench xác nhận. Đối chiếu YAML đã nạp, model và checkpoint đã dùng với phương pháp trong báo cáo. Ghi commit nếu có theo [ADR 0018](decisions/0018-yaml-submission-trace.md). Lưu log thí nghiệm, diagnostics, cách dùng AI và nhật ký nộp theo quy định của repo. [Yêu cầu hệ thống, đánh giá và báo cáo](requirements.md), [Mẫu log thí nghiệm](experiments/_template.md), [Nhật ký nộp](submissions/log.md)
