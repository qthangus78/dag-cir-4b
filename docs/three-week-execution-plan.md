# Kế hoạch ba tuần của nhóm CS419

Đây là lịch phân công ban đầu của năm thành viên, từ 05 đến 23/12/2026. Các mốc là mục tiêu nội bộ. Tra [yêu cầu của môn](requirements.md#10-liêm-chính-học-thuật--mốc-thời-gian), [thiết kế hiện tại](team-masterplan.md#4-kiến-trúc-và-ngân-sách-tham-số), [kết quả đã đo](experiments/README.md) và [lịch sử nộp](submissions/log.md) để xác nhận tiến độ.

## 1. Câu hỏi và hướng nghiên cứu

**Khi một truy vấn cần lấy những thuộc tính khác nhau từ nhiều ảnh, biểu diễn đúng vai trò của từng ảnh có giúp đưa thêm ảnh thỏa đủ yêu cầu vào top 50 và xếp chúng cao hơn không?** Ví dụ, với “lấy dáng ghế từ ảnh A, lấy màu từ ảnh B và bỏ gối”, ảnh đích phải thỏa cả ba điều kiện. Ảnh đúng dáng hoặc đúng màu riêng lẻ có thể giúp hệ thống tìm ra vùng ứng viên hữu ích, nhưng gây nhiễu nếu đứng đầu kết quả.

[CIRR, ICCV 2021](https://arxiv.org/abs/2108.04024) · [PinPoint, CVPR 2026](https://arxiv.org/html/2603.04598v1) · [i-CIR, NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6391a02f02dc529cfa3f242fb4343c6a-Abstract-Conference.html)

## 2. Dữ liệu cho từng quyết định

Dùng CIRR val để đo chất lượng chung. Với bộ đánh giá đa ảnh, giữ các biến thể, ảnh tham chiếu chung và ảnh gần trùng trong cùng nhóm khi chia tập. Đánh giá riêng ảnh đúng đủ, ảnh chỉ đúng một điều kiện và ảnh vi phạm phủ định. Ghi tỷ lệ ảnh chưa có nhãn trong top đầu và số nhóm độc lập.

PinPoint dành cho đánh giá cuối. Nhóm dùng CIRR và dev hợp lệ để chọn mô hình, thiết kế câu lệnh tự động, tinh chỉnh và chốt ngưỡng. Ghi nguồn và quyền sử dụng cho dữ liệu ngoài, đồng thời khai báo các nguồn dùng để train hoặc fine-tune mô hình cuối trong báo cáo. [Quy định dữ liệu và sử dụng AI](requirements.md)

[Bài báo và giao thức CIRR](https://cirr.zheyuanliu.me/) · [Đánh giá với nhãn không đầy đủ, SIGIR 2004](https://www.nist.gov/publications/retrieval-evaluation-incomplete-information) · [CIRCO, ICCV 2023](https://arxiv.org/abs/2303.15247)

## 3. Thí nghiệm và điều kiện kết luận

| Phương án | Cách tạo một shortlist tối đa 50 ID | Phép so trả lời |
| --- | --- | --- |
| **A0 · Ghép chung** | Một truy vấn biểu diễn tất cả ảnh và toàn bộ câu. | Mốc để biết một lượt truy hồi bỏ sót bao nhiêu ảnh đúng. |
| **A1 · Tìm rộng** | Nhánh ghép chung và các nhánh theo từng ảnh, mỗi nhánh riêng dùng câu đầy đủ. Hợp nhất thứ hạng rồi chọn 50 ID. | A1 so với A0 cho biết lợi ích của việc có thêm lượt tìm. |
| **A2 · Gắn vai trò** | Giữ nhánh ghép chung. Các nhánh riêng dùng ảnh cùng điều kiện mà câu gán cho ảnh đó. Dùng cùng quy tắc hợp nhất với A1. | A2 so với A1 cho biết điều kiện riêng theo vai trò có đem thêm lợi ích. |

- **Truy hồi.** So Recall@50 giữa A1 và A2 với cùng bộ mã hóa, số lượt tìm và cách hợp nhất thứ hạng. Đo riêng nhóm xác định được vai trò và cả tập hai ảnh.
- **Xếp hạng.** Giữ nguyên danh sách ứng viên. So mAP@10 và tỷ lệ xếp ảnh đúng đủ trên ảnh chỉ đúng một vế khi chấm tổng thể hoặc theo điều kiện.
- **Chi phí.** So gate với các độ sâu cố định 15, 25 và 50. Đo độ trễ thực tế, P95 và bộ nhớ trên cùng máy. Tách thời gian dựng chỉ mục.

[WISER, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/html/Wang_WISER_Wider_Search_Deeper_Thinking_and_Adaptive_Fusion_for_Training-Free_CVPR_2026_paper.html) · [RRF, SIGIR 2009](https://cormack.uwaterloo.ca/cormack/cormacksigir09-rrf.pdf) · [Optimal Re-Ranking Depth, SIGIR 2026](https://arxiv.org/abs/2611.05908)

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
