# 2026-12-11 — Đối chiếu hạng 1 Qwen8B với nhãn Qwen32B trên CIRR train

- **Người chạy** Codex.
- **Câu hỏi** Bao nhiêu ảnh đứng đầu theo Qwen3-VL-Reranker-8B được Qwen3-VL 32B Instruct chấm dương trước quy tắc giữ ảnh đích? Bao nhiêu ảnh dương có nội dung khác ảnh đích CIRR?
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 600 query CIRR train thuộc năm lô Thắng 01–02 và Phúc 01–03, gồm 4.800 cặp shortlist 6+2. Archive rerank có SHA-256 `a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31`.
- **Cấu hình** Ba lô đầu dùng direct 96 token. Phúc 03 và Thắng 02 dùng direct 900 token và prompt yêu cầu căn cứ cho nhãn âm. Kết quả theo từng lô, với tập query khác nhau. [Ba lô đầu](2026-12-11-cirr-candidate-judge-sources-top8-direct.md) · [Hai lô sau](2026-12-11-cirr-top8-wave2.md)
- **Phần cứng** AMD Ryzen 7 7435HS, Python 3.13.5 và Pillow khi hậu kiểm kết quả đã lưu. Thông số các phiên GPU nằm trong log của từng lô.
- **Chế độ model** Dùng thứ hạng và phán quyết từ các phiên model thật đã lưu, trước khi ép ảnh đích thành dương.
- **Trạng thái xuất** Các artifact giữ `train_eligible: false` và `valid_for_submission: false` do thuộc quá trình hậu kiểm nhãn offline.
- **Phạm vi báo cáo** Số đo đồng thuận trên 600/1.200 query đã khóa. Tập nhãn do người rà trên probe 30541 chỉ có một query.

## Lệnh đã chạy

`python -B -` trong PowerShell, với đoạn Python hậu kiểm truyền qua stdin. Đọc archive `cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip`, ba thư mục checkpoint và hai ZIP hoàn chỉnh dưới `cirr-candidate-judge/sources-top8-direct/verified-output/`, cùng annotation và đường dẫn ảnh CIRR train.

Ghép khóa `(query_id, candidate_id)` với archive, kiểm thứ hạng trên `reranked_top20.jsonl` và kiểm SHA-256 nội dung của hai ZIP 32B theo manifest. Tính `pair_id` từ 24 ký tự đầu của `digest([query_id, candidate_id])`. Với checkpoint, gọi `original_label` trên `first_pass` và dùng `visual_label` ở `direct` nếu lượt đầu chưa cho phán quyết. Với ZIP hoàn chỉnh, lấy trực tiếp `visual_label` trong `proposals.jsonl`. Đối chiếu số cặp có nhãn, cặp thiếu và xung đột ảnh đích theo từng manifest. Khi ảnh top 1 có ID khác ảnh đích, so kích thước và SHA-256 của pixel RGB sau khi áp EXIF orientation.

## Kết quả

| Lô | Dương | Âm | Thiếu nhãn ở hạng 1 | Dương trên số đã chấm |
| :--- | ---: | ---: | ---: | ---: |
| Thắng 01 | 45 | 73 | 2 | 38,14% |
| Phúc 01 | 47 | 73 | 0 | 39,17% |
| Phúc 02 | 49 | 68 | 3 | 41,88% |
| Phúc 03 | 67 | 53 | 0 | 55,83% |
| Thắng 02 | 64 | 56 | 0 | 53,33% |
| **Tổng** | **272** | **323** | **5** | **45,71% (272/595)** |

Trung bình mỗi lô có trọng số bằng nhau là 45,67%. Tỷ lệ giữ trên toàn bộ 600 query là 45,33%. Ba lô direct 96 token đạt 141/355 (39,72%) và hai lô direct 900 token đạt 131/240 (54,58%). Hai nhóm có cohort và prompt khác nhau.

| Quan hệ của ảnh hạng 1 với `target_hard` | Dương 32B | Âm 32B | Thiếu | Tổng |
| :--- | ---: | ---: | ---: | ---: |
| Cùng ID | 127 | 129 | 2 | 258 |
| Khác ID, trùng pixel RGB | 15 | 15 | 1 | 31 |
| Khác pixel RGB | 130 | 179 | 2 | 311 |

Recall@1 chính thức theo ID trên đúng 600 query là 258/600 (43,00%). Tỷ lệ chạm ảnh đích khi tính thêm ảnh trùng pixel là 289/600 (48,17%). Trong 272 ca đạt điều kiện giao, có 130/600 query (21,67%) thu được ảnh dương khác pixel so với ảnh đích. Có 61/600 query đồng điểm cao nhất theo reranker. Phép đo dùng hạng 1 ghi trong archive.

Trên toàn shortlist đã chấm, 32B có 1.258 nhãn dương thô. Hạng 1 lấy được 272/1.258 (21,62%) số cặp dương này. Số query có ít nhất một dương là 272/600 ở hạng 1, 351/600 (58,50%) trong top 3 theo reranker và 375/600 (62,50%) trong shortlist 6+2. Trong 486 cặp ảnh đích chính thức có phán quyết, 251 (51,65%) bị 32B chấm âm trước quy tắc giữ ảnh đích.

### Phán quyết trên shortlist khi ảnh đích bị chấm âm

Đọc danh sách và chi tiết query qua `/api/cirr-review/queries` bằng `.venv/Scripts/python.exe -B -` từ cùng năm lô đã lưu. Chọn query có ảnh đích trong shortlist và đủ tám `visual_label` thô, gộp `hard_negative` với `negative`. Có 483 query đạt điều kiện. Bảy query khác có ảnh đích và thiếu phán quyết ở ít nhất một ứng viên.

| Phán quyết 32B trên ảnh đích | Query | Cặp âm trong 7 ảnh còn lại | Query có ít nhất 4/7 ảnh còn lại âm | Query có cả 7 ảnh còn lại âm |
| :--- | ---: | ---: | ---: | ---: |
| Âm | 251 | 1.628/1.757 (92,66%) | 242/251 (96,41%) | 182/251 (72,51%) |
| Dương | 232 | 1.005/1.624 (61,88%) | 156/232 (67,24%) | 49/232 (21,12%) |

Trong nhóm ảnh đích bị chấm âm, tỷ lệ cả tám ảnh đều âm là 123/162 (75,93%) ở ba lô direct 96 token và 59/89 (66,29%) ở hai lô direct 900 token. Hai nhóm dùng prompt và query khác nhau. Kết quả mô tả sự tập trung của nhãn âm theo query. Sai số trên từng cặp cần lượt rà ảnh độc lập.

## Nhận xét

Query 30541 có cùng top 1 ở archive và score probe. Thắng 02 chấm ảnh này âm. Cả hai điều kiện direct của score probe đều chấm dương, khớp lượt rà ảnh. Ảnh hạng 1 trùng pixel với ảnh đích chính thức ở hạng 2. Bảng gộp dùng cấu hình đã chạy theo từng lô. [Score probe 30541](#lỗi-nhãn-ở-truy-vấn-30541)

## Bước tiếp theo

Rà độc lập các cặp chấp nhận dương, chấp nhận âm và bất đồng trên một tập query giữ riêng. Báo precision từng nhãn, độ phủ và số mẫu. Đối chiếu phiên bản prompt trên cùng cặp để đo tác động của thay đổi cấu hình.

## Lỗi nhãn ở truy vấn 30541

- **Người chạy** Codex qua Kaggle `thngtrnnhquc`.
- **Câu hỏi** Việc thêm điểm S1 và reranker vào prompt có làm thay đổi phán quyết trực tiếp trên cùng tám ứng viên không?
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** Một query CIRR train, `cirr:train:30541`, và tám cặp 6+2 lấy nguyên từ Thắng 02. Nội dung chỉnh sửa là “Show three dogs.”
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px, trần 900 token. Hai lượt dùng cùng prompt direct và cùng ảnh. Lượt thứ hai có điểm và hạng từ S1 cùng reranker. Cosine ứng viên với ảnh đích được tính để hậu kiểm cục bộ.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, notebook private, Internet Off, timeout 1.800 giây. Quota Thắng trước khi chạy là 0,95 giờ.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Kết quả thuộc phạm vi chấm offline.

### Lệnh đã chạy

```powershell
python artifacts/kaggle/cirr-candidate-judge/score-probe-30541/stage_score_probe.py
python -m unittest discover -s tests -q
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/score-probe-30541/notebook --accelerator NvidiaRtxPro6000 --timeout 1800
```

76 test đạt, 3 bỏ qua. Notebook phiên 1 `cirr-top8-score-probe-30541.ipynb` kiểm đủ chín đường dẫn ảnh train và tám cặp khóa. Kaggle đã hoàn tất phiên này. Script dựng và notebook đã được dọn, các bản ghi trong `verified-output/` vẫn còn.

### Rà ảnh và kết quả lịch sử

Rà ảnh trực tiếp cho bảy dương và một âm. Ảnh 4 có bốn chó. Cả ảnh 1 và ảnh 2 cho ba chó pug và giống hệt nhau ở mức pixel. Hai ID có cùng vector S1, cùng điểm reranker. Pipeline Thắng 02 chấm âm cả hai trước quy tắc giữ ảnh đích rồi gán dương cho ảnh 2.

Theo lượt rà này, nhãn cuối Thắng 02 có 2 dương đúng, 1 âm đúng và 5 dương bị gán âm. Precision dương là 2/2, precision âm là 1/6. RRF với hệ số 60 trên hai nguồn điểm đưa ảnh đích lên hạng 4 trong tám ứng viên. S1 và reranker có ảnh đích ở hạng 5 và 2 tương ứng.

### Kiểm tra trên các lô đã tải

Trên shortlist 6+2 của 1.200 query train, Recall@1 của S1, reranker và RRF với hệ số 60 lần lượt là 414/1.200 (34,50%), 529/1.200 (44,08%) và 517/1.200 (43,08%). Cả ba dùng cùng tập tám ứng viên nên Recall@8 là 987/1.200 (82,25%). Xếp hạng dựa trên điểm truy hồi và Recall dùng ảnh đích chính thức làm mốc.

Kiểm tra trùng ảnh trên 4.800 cặp query–ứng viên của 600 query dùng cosine S1 từ 0,9999 để lọc và SHA-256 của pixel RGB cùng kích thước để xác nhận. Có 137 cặp ứng viên trùng trong cùng query. Trong 134 cặp có đủ hai nhãn cuối, 33 cặp có nhãn trái nhau, đều phát sinh khi chỉ một ID được giữ nhãn ảnh đích. Bảng kết quả nằm ở `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/duplicate-image-audit-600.json`.

Chỉ số rà nhãn là giá trị nhỏ hơn giữa precision của nhãn dương và precision của nhãn âm trên các cặp đã được xác minh độc lập. Báo thêm tỷ lệ cặp có thể tính chỉ số và số mẫu ở từng nhãn. Với query 30541, chỉ số thử là 1/6 (16,67%) vì nhóm âm có năm ảnh đáp ứng yêu cầu. Script `evaluate_audit.py` và bảng `audit-30541.csv` nằm cùng thư mục bộ ảnh rà.

### Kết quả hai điều kiện direct

Đã đối chiếu SHA-256 của [cấu hình](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/run_config.json) và [16 phản hồi](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/rows.jsonl) với [manifest phiên 1](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/manifest.json). Mỗi điều kiện trả bảy A và một B hợp lệ, khớp cả tám nhãn rà ảnh. Cả hai chỉ chấm ảnh 4 âm vì thấy bốn chó. Thêm điểm S1 và reranker không làm đổi nhãn cặp nào.

| Điều kiện | Token đầu vào | Token sinh | Thời gian sinh theo batch |
| --- | ---: | ---: | ---: |
| Hai ảnh và modification | 3.656 | 235 | 15,35 giây |
| Thêm điểm và hạng S1/rerank | 4.451 | 204 | 3,67 giây |

Tải Qwen 32B mất 672,54 giây. Hai điều kiện chạy theo thứ tự cố định với một lần tải model. Tỷ lệ thời gian sinh giữa hai điều kiện có thể chịu ảnh hưởng khởi động. Một query dùng để chẩn đoán khác biệt giữa prompt, chưa đủ để ước lượng độ tin cậy của cả tập. [Bảng đối chiếu cục bộ](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/comparison.json)
