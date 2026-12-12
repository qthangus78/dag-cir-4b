# 2026-12-12 — Chấm CIRR bằng Direct few-shot và checklist retry trên 1.080 query

- **Người chạy.** Codex qua ba tài khoản Kaggle của nhóm, hai notebook mỗi tài khoản.
- **Câu hỏi.** Đo phán quyết Qwen 32B với ảnh đích chính thức trên lô CIRR mới và số ảnh đích chuyển dương sau checklist retry.
- **Commit và cấu hình.** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi. Bundle khóa mã của lô 116 query và mã checklist retry lịch sử. Query ID, checksum notebook và SHA-256 của hai notebook nguồn nằm trong [kế hoạch](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/plan.json).
- **Dữ liệu.** 1.080 query CIRR train mới, sáu nhóm 180 query có `img_set` khác nhau. Giữ nguyên 8.640 cặp shortlist 6+2 từ S1/8B và thêm 445 ảnh đích ở vị trí 9 cho các query thiếu đích trong shortlist. Vị trí 9 được đánh dấu để tính riêng tỷ lệ xác minh ảnh đích và Recall@8.
- **Phương pháp.** Chấm Source-ID rồi gọi Direct fallback theo cấu hình 900 token có ba ví dụ và yêu cầu bằng chứng. Chỉ kích hoạt checklist retry khi phán quyết của `target_hard` là âm trước quy tắc giữ nhãn chính thức. Checklist retry gồm một lượt kiểm thuộc tính và tối đa ba lượt thử lại.
- **Phần cứng và chế độ model.** Yêu cầu NVIDIA RTX PRO 6000, Qwen3-VL-32B-Instruct BF16, batch chính 8, ảnh 672 px, ảnh 896 px ở các lượt retry chi tiết. Notebook private, Internet Off. Timeout 25.200 giây mỗi notebook. Manifest bên dưới ghi GPU thực tế, số tham số và VRAM đỉnh.
- **Trạng thái xuất.** `train_eligible: false` và `valid_for_submission: false` vì chạy judge ngoại tuyến trên CIRR train.
- **Phạm vi báo cáo.** Các số liệu đo trên đợt CIRR train đã chọn theo độ khó. Tỷ lệ xác minh ảnh đích dùng phán quyết thô của judge, trước khi giữ nhãn chính thức.

## Lệnh đã chạy

```powershell
$bundle = 'artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel'
$jobs = (Get-Content -Raw (Join-Path $bundle 'plan.json') | ConvertFrom-Json).jobs
$owner = 'thngtrnnhquc'  # Hoặc ducphuc16, thienkimtranvan với profile tương ứng.
foreach ($job in ($jobs | Where-Object { $_.id.StartsWith("$owner/") })) {
    kaggle -W kernels push -p (Join-Path $bundle $job.path) --accelerator NvidiaRtxPro6000 --timeout 25200
    kaggle -W kernels status $job.id
}
```

Các lệnh được chạy theo profile của chủ notebook. Ba tài khoản đều báo còn 30,00 giờ quota GPU trước khi đẩy.

## Trạng thái lần đẩy

| Notebook | Phiên bản | Query | Ảnh đích ở vị trí 9 | Kaggle nhận lúc UTC+7 | Trạng thái kiểm tra đầu |
| --- | ---: | ---: | ---: | --- | --- |
| [Thắng 01](https://www.kaggle.com/code/thngtrnnhquc/cirr-few-shot-checklist-retry-32b-180-thang-01/versions/1/log) | 1 | 180 | 83 | 10:23:40 | `QUEUED` |
| [Thắng 02](https://www.kaggle.com/code/thngtrnnhquc/cirr-few-shot-checklist-retry-32b-180-thang-02/versions/1/log) | 1 | 180 | 73 | 10:23:47 | `QUEUED` |
| [Phúc 01](https://www.kaggle.com/code/ducphuc16/cirr-few-shot-checklist-retry-32b-180-phuc-01/versions/1/log) | 1 | 180 | 73 | 10:23:41 | `QUEUED` |
| [Phúc 02](https://www.kaggle.com/code/ducphuc16/cirr-few-shot-checklist-retry-32b-180-phuc-02/versions/1/log) | 1 | 180 | 72 | 10:23:48 | `QUEUED` |
| [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-few-shot-checklist-retry-32b-180-kim-01/versions/1/log) | 1 | 180 | 72 | 10:23:42 | `QUEUED` |
| [Kim 02](https://www.kaggle.com/code/thienkimtranvan/cirr-few-shot-checklist-retry-32b-180-kim-02/versions/1/log) | 1 | 180 | 72 | 10:23:48 | `RUNNING` |

[Biên nhận và log push cục bộ](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/push-receipts).

## Kết quả sáu notebook v1

Kaggle báo `COMPLETE` cho cả sáu notebook. Hậu kiểm đối chiếu SHA-256 của từng notebook và từng file trong ZIP, cấu hình đã đóng gói, roster, annotation CIRR train và hạng trong ZIP mining. Có đúng 1.080 query từ 1.080 `img_set` khác nhau, 8.640 cặp shortlist và 445 cặp ảnh đích ở vị trí 9. Cả 9.085 cặp có phán quyết đầu và có dòng xuất cuối. Các ảnh vị trí 9 vắng mặt trong `ranking_proposals.jsonl`.

Sáu lô chạy Qwen3-VL-32B-Instruct BF16 trên NVIDIA RTX PRO 6000 Blackwell Server Edition (94,97 GiB). Manifest đếm 33.357.390.064 tham số bằng PyTorch và ghi Transformers 5.20.2. VRAM dưới đây là mức PyTorch giữ đỉnh. Thời gian là elapsed do code notebook đo, gồm nạp model và sinh output.

| Notebook | Cặp | Ảnh đích dương trước retry | Âm được retry | Chuyển dương | Dương / âm / chưa rõ cuối | Thời gian | VRAM đỉnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Thắng 01 | 1.523 | 93 | 87 | 30 | 123 / 22 / 35 | 5:14:10 | 74,92 GiB |
| Thắng 02 | 1.513 | 87 | 93 | 33 | 120 / 26 / 34 | 5:00:02 | 76,91 GiB |
| Phúc 01 | 1.513 | 96 | 84 | 28 | 124 / 24 / 32 | 4:51:05 | 74,25 GiB |
| Phúc 02 | 1.512 | 88 | 92 | 27 | 115 / 30 / 35 | 4:54:00 | 74,45 GiB |
| Kim 01 | 1.512 | 81 | 99 | 37 | 118 / 28 / 34 | 4:55:02 | 74,67 GiB |
| Kim 02 | 1.512 | 86 | 94 | 36 | 122 / 22 / 36 | 4:45:47 | 73,97 GiB |
| **Tổng** | **9.085** | **531** | **549** | **191** | **722 / 152 / 206** | **29,67 giờ cộng sáu lô** | **76,91 GiB** |

### Ảnh đích và hiệu quả từng lượt

Tỷ lệ ảnh đích được judge chấm dương tăng từ 49,17% lên 66,85% (+17,69 điểm phần trăm). Trong 549 ảnh đích âm ban đầu, 191 chuyển dương (34,79%), 152 còn âm và 206 chuyển chưa rõ. Có 358/1.080 query (33,15%) vẫn cần rà. Trong lô few-shot 116 query trước đó, 45/97 ảnh đích trong shortlist bị chấm âm. Đợt này tương ứng 286/635 (45,04%) trước retry. Kết quả trên hai cohort dùng để đối chiếu mô tả. [Lô few-shot trước](2026-12-11-cirr-direct-few-shot.md)

| Nhóm ảnh đích | Số query | Dương trước | Âm được retry | Chuyển dương trong nhóm retry | Dương cuối | Cần rà |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Có trong Top 8 6+2 | 635 | 349 (54,96%) | 286 | 114 (39,86%) | 463 (72,91%) | 172 |
| Thêm ở vị trí 9 để đối chứng | 445 | 182 (40,90%) | 263 | 77 (29,28%) | 259 (58,20%) | 186 |

Trong 549 ca gọi checklist, 377 tạo được danh sách điều kiện hợp lệ và có lượt chấm ảnh. Có 172 ca chuyển dương ở lượt checklist đầu, 8 ở retry 1, 8 ở retry 2 và 3 ở retry 3. Lượt đầu đóng góp 90,05% số ca chuyển dương. Ba retry sau cần thêm 591 lần chấm ảnh đích để tìm 19 ca dương. Cấu hình đổi đồng thời câu hướng dẫn quan sát và độ phân giải ở hai lượt cuối nên số này đo hiệu quả của các lượt thực tế.

Có 172/206 ca chưa rõ cuối dừng trước lượt chấm ảnh vì checklist rỗng hoặc không qua bộ kiểm sau hai lần sinh điều kiện bằng text. Output giữ 107 phản hồi cuối có danh sách rỗng và 65 phản hồi có điều kiện bị loại. Trong 65 phản hồi có điều kiện bị loại, 34 có Boolean với giá trị kỳ vọng khác `true`, 22 trích đoạn không khớp nguyên văn với caption và 12 thiếu số cần đếm trong trích đoạn. Một phản hồi có thể mắc nhiều lỗi. Trong 186 ca đã chấm ảnh đủ bốn lần mà vẫn chưa xác minh, 152 còn âm và 34 chưa rõ.

| Nhóm khó từ mining | Query | Dương trước → sau | Chuyển dương / đã retry |
| --- | ---: | ---: | ---: |
| S1 trượt Top 20 | 359 | 149 → 215 | 66/210 |
| Cả S1 và 8B trượt Top 8 | 41 | 15 → 20 | 5/26 |
| S1 và 8B bất đồng Top 8 | 201 | 104 → 139 | 35/97 |
| Cả S1 và 8B trượt Top 1 | 264 | 147 → 184 | 37/117 |
| S1 và 8B bất đồng Top 1 | 215 | 116 → 164 | 48/99 |

### Source-ID và Direct fallback

Source-ID qua bộ kiểm 3.827/9.085 cặp (42,12%). Có 3.711 cặp chốt nhãn ở nhánh này và 5.374 cặp sang Direct (59,15%), gồm 4.993 lỗi checklist, 265 lỗi JSON và 116 ca hợp lệ nhưng chưa quyết định. Trong 4.993 lỗi checklist, 4.983 thiếu căn cứ giữ nội dung và 3.421 dùng ID nguồn ngoài danh sách. Hai loại lỗi có thể cùng xuất hiện trên một cặp.

Direct trả 2.251 A, 2.938 B, 72 U hợp lệ và 113 phản hồi sai định dạng. So xác suất token A/B phân xử 185 ca thành 10 dương và 175 âm. Source-ID dùng median 373 token và P95 838 token, Direct dùng median 49 và P95 114. Có 265 lượt Source-ID và 12 lượt Direct chạm trần 900 token. Source-ID chiếm 22,08/29,67 giờ cộng sáu lô (74,42%). Toàn bộ giai đoạn checklist retry chiếm 3,77 giờ (12,70%).

Trên ảnh đích, Source-ID chấm âm 254/417 (60,91%) và Direct fallback chấm âm 295/663 (44,49%). Hai nhánh gặp các ca do bộ kiểm lượt đầu phân luồng nên chênh lệch này dùng để chẩn đoán. Có 205/295 phán quyết âm của Direct có P(B) từ 0,90 trở lên. Phân xử xác suất góp 21 trong 295 ca âm của Direct.

### Nhãn ứng viên và ảnh trùng

| Phạm vi và trường nhãn | Dương | Âm | Chưa rõ |
| --- | ---: | ---: | ---: |
| 9.085 cặp, phán quyết thô trước retry | 3.227 | 5.858 | 0 |
| 9.085 cặp, phán quyết thô cuối | 3.821 | 3.480 | 1.784 |
| 8.640 cặp Top 8, nhãn đề xuất cuối | 3.505 | 2.354 | 2.781 |
| 8.005 cặp khác ID ảnh đích trong Top 8, nhãn đề xuất cuối | 2.870 | 2.354 | 2.781 |

Trong 286 query có đích trong shortlist nhưng bị chấm âm lúc đầu, 183/286 (63,99%) có cả bảy ứng viên còn lại cũng bị chấm âm. Tỷ lệ tương ứng khi ảnh đích được chấm dương là 46/349 (13,18%). Trên toàn cohort có 326 query cả tám ứng viên bị chấm âm ở lượt đầu. Trong 191 query chuyển dương sau retry, 570 ứng viên ngoài ảnh đích chuyển từ âm sang dương thô và 33 đổi theo chiều ngược lại. Các thay đổi này cần nhãn đối chiếu để đo precision.

Quy tắc xuất giữ ảnh đích chính thức là dương và đưa toàn bộ 2.692 dòng ứng viên còn lại của 358 query chưa xác minh về `uncertain`. Trong 2.692 dòng này, phán quyết thô vẫn có 229 dương và 974 âm. Sáu ZIP xuất 6.683 cặp dương–âm trên 577 query, gồm 190 query có ảnh đích ngoài Top 8. Các cặp xếp hạng này dùng ứng viên trong shortlist.

So kích thước và SHA-256 của pixel RGB sau chuẩn hóa EXIF tìm thấy 20 cặp khác ID nhưng trùng ảnh đích. Trong số đó, 8 bị chấm âm ban đầu, 2 còn âm thô sau retry và cả 2 được đưa về `uncertain` khi xuất. Trong 2.870 đề xuất dương ngoài ID đích, 2.855 khác pixel với đích, trải trên 638 query. Kiểm 6.683 cặp xếp hạng không phát hiện ảnh âm trùng pixel với ảnh đích hoặc với ảnh dương cùng cặp.

So toàn bộ 9.085 dòng trong từng query tìm thấy 105 nhóm trùng pixel trên 102 query. Tất cả nhóm có cùng phán quyết thô ở cả lượt đầu và lượt cuối. Nhãn đề xuất khác nhau ở 5 nhóm `positive`/`uncertain` do quy tắc giữ ảnh đích chính thức. Có 0 nhóm `positive`/`negative`. [Chi tiết nhóm trùng pixel](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-within-query-pixel-audit.json)

Trong 876 query có ảnh hạng 1 của Qwen 8B khác ID đích, 393 ảnh được chấm dương thô ban đầu, 425 ảnh dương thô cuối và 392 ảnh giữ nhãn đề xuất dương. Sau loại các ảnh trùng pixel với đích, các số tương ứng là 392, 423 và 390. Đếm theo query, 390/1.080 (36,11%) có một ảnh Top 1 khác pixel đích và được đề xuất dương. Đây là độ đồng thuận để chọn ảnh rà.

### Đối chiếu hạng truy hồi

Các hạng dưới đây lấy từ ZIP mining đã khóa và dùng ID `target_hard`. Denominator là 1.080 query được chọn từ nhóm khó CIRR train.

| Cách xếp hạng | R@1 | R@5 | R@8 | R@10 | R@20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1 | 6,67% | 34,44% | 46,67% | 51,57% | 66,76% |
| Qwen 8B trên pool S1 | 18,89% | 52,96% | 60,65% | 63,24% | 66,76% |
| Shortlist 6+2 | 18,89% | 52,96% | 58,80% | — | — |

Shortlist 6+2 giữ 624 đích mà Top 8 thuần 8B cũng lấy được, thêm 11 đích và rơi 31 đích, chênh ròng 20/1.080. Trong 445 ảnh đích ở vị trí 9, có 359 ảnh vốn vắng khỏi Top 20 của S1. Thay đổi 531 → 722 là phán quyết ngoại tuyến về ảnh đích. Thứ hạng retrieval và Recall@8 của shortlist được lấy trực tiếp từ kết quả mining.

### Bốn ca rà ảnh trực tiếp

- **33622, thêm một con chó và bỏ quả bóng.** Ảnh tham chiếu có một con chó và quả bóng, ảnh đích có hai con chó và không thấy bóng. Source-ID mô tả đúng cả hai thay đổi nhưng ghi `edit: fail`. Checklist lần đầu xác minh được ảnh đích ở vị trí 9.
- **31599, chó nâu ở ngoài trên cỏ.** Ảnh đích có chó nâu trên cỏ. Source-ID cũng mô tả điều đó nhưng ghi `edit: fail`. Bộ sinh trả danh sách rỗng nên không có lượt chấm ảnh bằng checklist và ảnh đích vào hàng rà.
- **1486, đổi miếng chắn nhựa cứng thành đệm mềm có đường may.** Hai ảnh thể hiện thay đổi. Bộ sinh viết một điều kiện Boolean có `expected: false` để loại miếng chắn cứng. Bộ kiểm yêu cầu Boolean có `expected: true` và từ chối cả danh sách, nên ca này dừng trước lượt chấm ảnh.
- **19405, đặt lối vào bên phải tòa nhà.** Ảnh đích có lối đi phía bên phải khối nhà chính. Retry 3 xuất `value: true` và chốt dương, dù phần bằng chứng diễn giải lối vào trong ảnh tham chiếu rồi hai lần kết luận câu trả lời là false. Đây là ca đích được xác minh theo giá trị có cấu trúc với bằng chứng tự mâu thuẫn.

Các ví dụ trên minh họa ba điểm cần đo khi chọn giao thức tiếp theo gồm tính nhất quán giữa bằng chứng và nhãn, độ phủ của bước sinh checklist, và lợi ích biên của các lượt chấm ảnh sau. Đợt này có ground truth cho ảnh đích chính thức. Precision của nhãn đề xuất ngoài ảnh đích và tác động lên CIRR val vẫn cần đánh giá riêng.

Hậu kiểm 11 notebook cho thấy `attempt=3` chuyển dương 8/528 ảnh đích đã tới lượt này, gồm 1 ca checklist lịch sử, 4 ca Direct-first Kim và 3 ca của đợt này. Các bundle tạo sau lần hậu kiểm dùng một lượt đầu và tối đa hai lần retry. Kết quả v1 ở trên dùng cấu hình đã chạy với ba lần retry.

### Artifact hậu kiểm

ZIP và log tải về nằm dưới [`verified-output-v1`](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/verified-output-v1/). [JSON tổng hợp và checksum](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-output-audit.json) · [CSV 1.080 ảnh đích](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-anchor-audit.csv) · [JSON kiểm tra pixel và bộ kiểm](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-diagnostic-audit.json).

```powershell
python -B artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/audit-v1-output.py
```
