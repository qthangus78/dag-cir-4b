# 2026-12-11 — Chấm tiếp 600 query CIRR Top 8 trên Kim và Thắng

- **Người chạy** Codex qua Kaggle `thienkimtranvan` và `thngtrnnhquc`.
- **Mục tiêu** Mở thêm ba phiên cho phần shortlist đã khóa chưa chạy, với tối đa hai phiên trên Kim và một phiên trên Thắng.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** CIRR train, 600 query và 4.800 cặp 6+2. Hai lô Kim chia lại phần còn trống của Thắng 03–05 và Phúc 04–05 để mỗi notebook có các nhóm ảnh khác nhau. Thắng 02 lấy nguyên lô khóa. Cả ba lô không giao nhau và không giao với Thắng 01 hay Phúc 01–03.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, ảnh tối đa 672 px, trần 900 token ở cả hai lượt. Prompt và bộ kiểm lượt ID nguồn theo pilot. Direct dùng prompt yêu cầu dẫn điều kiện cụ thể cho nhãn âm và so P(A)/P(B) cùng lượt sinh khi cần.
- **Phần cứng yêu cầu** NVIDIA RTX PRO 6000 trong Generalist Gaming Agent. Notebook private, Internet Off. Quota báo trước khi đẩy là 30,00 giờ GPU của Kim và 3,60 giờ của Thắng.
- **Trạng thái xuất** `train_eligible: false`, `valid_for_submission: false`. Dữ liệu nhãn đề xuất dùng để hậu kiểm offline.

## Lệnh đã chạy

Chạy các lệnh push với tài khoản sở hữu notebook tương ứng.

```powershell
python -m unittest discover -s tests -q
$env:PYTHONPATH = (Get-Location).Path
python artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-wave2/stage_wave.py
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-wave2/kim-01 --accelerator NvidiaRtxPro6000 --timeout 25200
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-wave2/kim-02 --accelerator NvidiaRtxPro6000 --timeout 25200
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-wave2/thang-02 --accelerator NvidiaRtxPro6000 --timeout 12780
```

## Kết quả kiểm tra

78 test chạy, 75 đạt và 3 bỏ qua. Bộ nạp CIRR xác minh đường dẫn train và bộ kiểm split cho cả 4.800 cặp. Manifest `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-wave2/plan.json` lưu ID query, SHA-256 của danh sách cặp và notebook, cùng 120 query dự phòng chưa khởi chạy.

| Phiên | Query | Cặp | Timeout | Trạng thái đầu tiên sau khi đẩy |
| --- | ---: | ---: | --- | --- |
| [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-judge-32b-sources-top8-direct-kim-01/versions/1/log) | 240 | 1.920 | 7 giờ | `QUEUED`, v1 |
| [Kim 02](https://www.kaggle.com/code/thienkimtranvan/cirr-judge-32b-sources-top8-direct-kim-02/versions/1/log) | 240 | 1.920 | 7 giờ | `QUEUED`, v1 |
| [Thắng 02](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-sources-top8-direct-thang-02/versions/1/log) | 120 | 960 | 3 giờ 33 phút | `QUEUED`, v1 |

## Kết quả Thắng 02 và đối chiếu Phúc 03

Đã kiểm SHA-256 của ZIP kết quả hai lô và đối chiếu đủ 1.920 cặp duy nhất với annotation CIRR train. [Log Phúc 03](2026-12-11-cirr-direct-evidence-prompt.md)

| Độ đo | Phúc 03 | Thắng 02 |
| --- | ---: | ---: |
| Cặp có nhãn cuối | 960 | 960 |
| Nhãn cuối dương / âm | 341 / 619 | 333 / 627 |
| Qua bộ kiểm lượt checklist | 356 (37,08%) | 371 (38,65%) |
| Vi phạm bộ kiểm / JSON lỗi / checklist hợp lệ nhưng `uncertain` | 570 / 34 / 15 | 568 / 21 / 7 |
| Direct có A / B / U hợp lệ / sai định dạng | 202 / 402 / 7 / 8 | 193 / 381 / 5 / 17 |
| So xác suất ra dương / âm | 2 / 13 | 0 / 22 |
| Checklist / direct chạm 900 token | 36 / 2 | 21 / 4 |
| `target_hard` bị chấm âm ở checklist | 17/34 | 20/34 |
| `target_hard` bị chấm âm ở direct | 27/65 | 25/67 |
| `target_hard` bị chấm âm tổng | 44/99 | 45/101 |
| `target_soft=1.0` bị chấm âm trước quy tắc giữ nhãn | 42/95 | 46/99 |
| `target_soft=0.5` bị chấm âm | 5/5 | 7/8 |
| Thời gian đo | 9.732,11 giây | 9.544,26 giây |

Trong các cặp có lỗi hợp đồng, Phúc 03 có 564/570 cặp thiếu căn cứ giữ và 384/570 cặp có ID ngoài danh sách. Thắng 02 lần lượt có 568/568 và 377/568. Toàn bộ ca có ID ngoài danh sách đồng thời thiếu căn cứ giữ.

Hai ca checklist hợp lệ nhưng bằng chứng mâu thuẫn với trạng thái `edit: fail` là Phúc 03 query `9566` về chó trong lồng và Thắng 02 query `30541` về ba con chó. Bảng chi tiết theo cặp và thống kê máy đọc được nằm trong `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/phuc03-thang02-comparison.csv` và `phuc03-thang02-comparison.json`.

## Kết quả Kim 01 và Kim 02

Kaggle xác nhận cả hai phiên v1 hoàn tất ngày 11-12 giờ Việt Nam. Hậu kiểm cục bộ ngày 12-12 dùng `python -B artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/audit-wave2-coverage.py`. Đã xác minh checksum, manifest của ZIP, danh sách cặp khóa, ảnh đích và hạng reranker. Hai lô có cùng cấu hình Qwen3-VL 32B Instruct BF16, ảnh 672 px, batch 8 và trần 900 token ở cả hai lượt. GPU thực tế là RTX PRO 6000 Blackwell Server Edition, 94,97 GiB. [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-judge-32b-sources-top8-direct-kim-01/versions/1/output) · [Kim 02](https://www.kaggle.com/code/thienkimtranvan/cirr-judge-32b-sources-top8-direct-kim-02/versions/1/output)

| Chỉ số | Kim 01 | Kim 02 | Gộp |
| :--- | ---: | ---: | ---: |
| Query / cặp | 240 / 1.920 | 240 / 1.920 | 480 / 3.840 |
| Source-ID qua bộ kiểm | 699 | 688 | 1.387 (36,12%) |
| Source-ID có nhãn cụ thể / chưa quyết định | 661 / 38 | 652 / 36 | 1.313 / 74 |
| Lỗi checklist / lỗi JSON | 1.173 / 48 | 1.175 / 57 | 2.348 / 105 |
| Chuyển Direct | 1.259 | 1.268 | 2.527 (65,81%) |
| Direct A / B / U / sai định dạng | 396 / 814 / 16 / 33 | 435 / 778 / 24 / 31 | 831 / 1.592 / 40 / 64 |
| Phân xử xác suất ra dương / âm | 5 / 44 | 5 / 50 | 10 / 94 |
| Source-ID / Direct chạm trần token | 48 / 0 | 57 / 1 | 105 / 1 |
| Nhãn 32B thô dương / âm | 607 / 1.313 | 631 / 1.289 | 1.238 / 2.602 |
| Nhãn cuối dương / âm | 680 / 1.240 | 706 / 1.214 | 1.386 / 2.454 |
| Cặp ranking đề xuất | 1.768 | 1.780 | 3.548 |
| Thời gian toàn lô, giây | 19.904,42 | 19.483,97 | — |
| Thời gian Source-ID / Direct, giây | 16.786,95 / 2.499,32 | 16.774,87 / 2.237,81 | — |
| VRAM giữ đỉnh, GiB | 69,83 | 70,22 | — |

Trong 2.348 cặp lỗi checklist, 2.336 (99,49%) thiếu căn cứ giữ và 1.573 (66,99%) dùng ID ngoài danh sách. Toàn bộ 1.573 ca dùng ID ngoài danh sách đồng thời thiếu căn cứ giữ. Cả 105 lỗi JSON xảy ra ở lượt Source-ID chạm trần token. Direct dùng xác suất cho 104/2.527 lượt (4,12%) và phân xử 94 lượt thành âm, gồm 32/40 lượt trả U và 62/64 lượt sai định dạng.

### Ảnh đích và sự tập trung của nhãn âm

| Chỉ số trước quy tắc giữ ảnh đích | Kim 01 | Kim 02 | Gộp |
| :--- | ---: | ---: | ---: |
| `target_hard` có mặt trong shortlist | 194 | 202 | 396 |
| `target_hard` bị chấm âm | 73/194 (37,63%) | 75/202 (37,13%) | 148/396 (37,37%) |
| `target_hard` bị chấm âm ở Source-ID | 29/75 | 27/49 | 56/124 (45,16%) |
| `target_hard` bị chấm âm ở Direct | 44/119 | 48/153 | 92/272 (33,82%) |
| `target_soft=1.0` bị chấm âm | 70/187 | 75/200 | 145/387 (37,47%) |
| `target_soft=0.5` bị chấm âm | 9/14 | 8/15 | 17/29 (58,62%) |
| Cả shortlist âm khi ảnh đích âm | 49/73 | 56/75 | 105/148 (70,95%) |
| Cả bảy ảnh còn lại âm khi ảnh đích dương | 25/121 | 28/127 | 53/248 (21,37%) |

Khi ảnh đích bị chấm âm, 956/1.036 ảnh còn lại nhận nhãn âm (92,28%). Khi ảnh đích được chấm dương, tỷ lệ là 1.053/1.736 (60,66%). Có 133/480 query cả tám nhãn thô đều âm. Sau quy tắc giữ ảnh đích, 28 query còn toàn âm và ảnh đích của cả 28 đều nằm ngoài shortlist. Trong 92 phán quyết âm của Direct trên ảnh đích, 64 có P(B) từ 0,90 trở lên, 9 dùng phân xử xác suất và không ca nào chạm trần 900 token. Tỷ lệ ảnh đích bị chấm âm trong các cohort trước là 162/286 ở ba lô 96 token và 89/200 ở Phúc 03 cùng Thắng 02. Các cohort khác nhau.

Qwen ghi `edit: fail` cho Kim 01 query `7609` dù bằng chứng của nó mô tả hai Labrador trưởng thành theo yêu cầu. Kim 02 query `8474` có kết quả tương tự khi bằng chứng mô tả bốn đôi giày chạy đúng câu sửa. Cả hai ca có checklist qua bộ kiểm. Đây là mâu thuẫn giữa trạng thái và bằng chứng trong cùng phản hồi.

### Đối chiếu với hạng 1 của 8B

Trong 480 query Kim, 278 ảnh hạng 1 được 32B chấm dương thô (57,92%). Gồm 134 ảnh đúng ID đích, 13 ảnh khác ID nhưng trùng pixel RGB và 131 ảnh khác pixel. Sau khi loại ảnh trùng theo pixel, điều kiện top 1 và dương đề xuất 131 ứng viên khác ảnh đích (27,29% số query). Recall@1 của 8B theo ID chính thức là 207/480 (43,13%). Tỷ lệ giao hai model đo độ đồng thuận trên các nhãn đề xuất.

### Đối chiếu đủ 1.200 query

Lô Phúc few-shot 01 đã hoàn tất 928/928 cặp. Toàn bộ artifact đã kiểm có 1.196 query đã chạy, 1.189 query đủ tám nhãn và 9.558/9.600 cặp có phán quyết (99,56%). Bốn query chưa chạy là `19037`, `20151`, `2143`, `31278`. Còn 10 cặp chưa có nhãn trong bảy query thuộc ba lô cũ. Hai nhóm cộng thành 42 cặp thiếu. [Kết quả Phúc few-shot](2026-12-11-cirr-direct-few-shot.md)

Trên 976 query có đủ tám phán quyết và có ảnh đích trong shortlist, khi ảnh đích âm thì cả tám ảnh âm ở 313/444 query (70,50%). Khi ảnh đích dương, cả bảy ảnh còn lại âm ở 109/532 query (20,49%). Các tỷ lệ dùng phán quyết thô và kết quả gốc từng lô.

Các số theo cặp và checksum ZIP nằm trong `kim-wave2-pair-audit.csv` và `kim-wave2-coverage-audit.json` dưới `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/`. Các lô giữ `train_eligible: false` và `valid_for_submission: false` theo phạm vi nhãn ngoại tuyến.
