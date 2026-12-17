# 2026-12-11 — Đối chiếu điểm truy hồi và phán quyết Qwen cho CIRR query 30541

- **Người chạy** Codex qua Kaggle `thngtrnnhquc`.
- **Câu hỏi** Việc thêm điểm S1 và reranker vào prompt có làm thay đổi phán quyết trực tiếp trên cùng tám ứng viên không?
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** Một query CIRR train, `cirr:train:30541`, và tám cặp 6+2 lấy nguyên từ Thắng 02. Nội dung chỉnh sửa là “Show three dogs.”
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, cạnh ảnh tối đa 672 px, trần 900 token. Hai lượt dùng cùng prompt direct và cùng ảnh. Lượt thứ hai có điểm và hạng từ S1 cùng reranker. Cosine ứng viên với ảnh đích được tính để hậu kiểm cục bộ.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, notebook private, Internet Off, timeout 1.800 giây. Quota Thắng trước khi chạy là 0,95 giờ.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Kết quả thuộc phạm vi chấm offline.

## Lệnh đã chạy

```powershell
python artifacts/kaggle/cirr-candidate-judge/score-probe-30541/stage_score_probe.py
python -m unittest discover -s tests -q
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/score-probe-30541/notebook --accelerator NvidiaRtxPro6000 --timeout 1800
```

76 test đạt, 3 bỏ qua. Notebook phiên 1 `cirr-top8-score-probe-30541.ipynb` kiểm đủ chín đường dẫn ảnh train và tám cặp khóa. Kaggle đã hoàn tất phiên này. Script dựng và notebook đã được dọn, các bản ghi trong `verified-output/` vẫn còn.

## Rà ảnh và kết quả lịch sử

Rà ảnh trực tiếp cho bảy dương và một âm. Ảnh 4 có bốn chó. Cả ảnh 1 và ảnh 2 cho ba chó pug và giống hệt nhau ở mức pixel. Hai ID có cùng vector S1, cùng điểm reranker. Pipeline Thắng 02 chấm âm cả hai trước quy tắc giữ ảnh đích rồi gán dương cho ảnh 2.

Theo lượt rà này, nhãn cuối Thắng 02 có 2 dương đúng, 1 âm đúng và 5 dương bị gán âm. Precision dương là 2/2, precision âm là 1/6. RRF với hệ số 60 trên hai nguồn điểm đưa ảnh đích lên hạng 4 trong tám ứng viên. S1 và reranker có ảnh đích ở hạng 5 và 2 tương ứng.

## Kiểm tra trên các lô đã tải

Trên shortlist 6+2 của 1.200 query train, Recall@1 của S1, reranker và RRF với hệ số 60 lần lượt là 414/1.200 (34,50%), 529/1.200 (44,08%) và 517/1.200 (43,08%). Cả ba dùng cùng tập tám ứng viên nên Recall@8 là 987/1.200 (82,25%). Xếp hạng dựa trên điểm truy hồi và Recall dùng ảnh đích chính thức làm mốc.

Kiểm tra trùng ảnh trên 4.800 cặp query–ứng viên của 600 query dùng cosine S1 từ 0,9999 để lọc và SHA-256 của pixel RGB cùng kích thước để xác nhận. Có 137 cặp ứng viên trùng trong cùng query. Trong 134 cặp có đủ hai nhãn cuối, 33 cặp có nhãn trái nhau, đều phát sinh khi chỉ một ID được giữ nhãn ảnh đích. Bảng kết quả nằm ở `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/duplicate-image-audit-600.json`.

Chỉ số rà nhãn là giá trị nhỏ hơn giữa precision của nhãn dương và precision của nhãn âm trên các cặp đã được xác minh độc lập. Báo thêm tỷ lệ cặp có thể tính chỉ số và số mẫu ở từng nhãn. Với query 30541, chỉ số thử là 1/6 (16,67%) vì nhóm âm có năm ảnh đáp ứng yêu cầu. Script `evaluate_audit.py` và bảng `audit-30541.csv` nằm cùng thư mục bộ ảnh rà.

## Kết quả hai điều kiện direct

Đã đối chiếu SHA-256 của [cấu hình](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/run_config.json) và [16 phản hồi](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/rows.jsonl) với [manifest phiên 1](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/manifest.json). Mỗi điều kiện trả bảy A và một B hợp lệ, khớp cả tám nhãn rà ảnh. Cả hai chỉ chấm ảnh 4 âm vì thấy bốn chó. Thêm điểm S1 và reranker không làm đổi nhãn cặp nào.

| Điều kiện | Token đầu vào | Token sinh | Thời gian sinh theo batch |
| --- | ---: | ---: | ---: |
| Hai ảnh và modification | 3.656 | 235 | 15,35 giây |
| Thêm điểm và hạng S1/rerank | 4.451 | 204 | 3,67 giây |

Tải Qwen 32B mất 672,54 giây. Hai điều kiện chạy theo thứ tự cố định với một lần tải model. Tỷ lệ thời gian sinh giữa hai điều kiện có thể chịu ảnh hưởng khởi động. Một query dùng để chẩn đoán khác biệt giữa prompt, chưa đủ để ước lượng độ tin cậy của cả tập. [Bảng đối chiếu cục bộ](../../artifacts/kaggle/cirr-candidate-judge/score-probe-30541/verified-output/comparison.json)
