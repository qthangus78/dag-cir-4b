# 2026-12-14 — Source-ID 32B trên toàn bộ shortlist ngoài

Codex thực hiện theo yêu cầu của Thắng. Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Kaggle nhận cả bảy notebook v1 trong khoảng 15:51:04–15:51:07 (UTC+7). [Kế hoạch và SHA-256](../../artifacts/kaggle/external-cir/source32-v1/plan.json) · [Quota trước khi push](../../artifacts/kaggle/external-cir/source32-v1/quota_before.json).

## Phạm vi và mục tiêu

Đo tỷ lệ judge xác minh được các đích chính thức và phát hiện ảnh âm khó trước khi bảo toàn nhãn. Giữ đủ [shortlist S1 và Qwen 8B](2026-12-14-external-cir.md) gồm 15.960 cặp theo 6+2 và 927 đích bổ sung. Tổng 1.735 truy vấn train và 260 truy vấn val hoặc holdout. Trong 16.887 cặp có 2.090 GT, 450 HN và 14.347 cặp chưa gán nhãn. Có 46 truy vấn nhiều đích. Không dùng PinPoint, không tạo index mới. Judge vượt 4B chỉ dùng cho nghiên cứu ngoại tuyến. Giữ `train_eligible=false`, `valid_for_submission=false`, `fallback_mode=false`.

| Notebook | Chủ tài khoản | FashionIQ | M-FashionIQ | MERIT gồm giày | Tổng query | Cặp | Giới hạn |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [01 v1](https://www.kaggle.com/code/thngtrnnhquc/external-cir-source-32b-01/versions/1/log) | thngtrnnhquc | 78 | 51 | 96 | 225 | 1.904 | 3h48 |
| [02 v1](https://www.kaggle.com/code/ducphuc16/external-cir-source-32b-02/versions/1/log) | ducphuc16 | 77 | 72 | 111 | 260 | 2.200 | 4h20 |
| [03 v1](https://www.kaggle.com/code/ducphuc16/external-cir-source-32b-03/versions/1/log) | ducphuc16 | 91 | 58 | 111 | 260 | 2.199 | 4h20 |
| [04 v1](https://www.kaggle.com/code/thienkimtranvan/external-cir-source-32b-04/versions/1/log) | thienkimtranvan | 71 | 82 | 112 | 265 | 2.243 | 4h25 |
| [05 v1](https://www.kaggle.com/code/thienkimtranvan/external-cir-source-32b-05/versions/1/log) | thienkimtranvan | 72 | 82 | 111 | 265 | 2.248 | 4h25 |
| [06 v1](https://www.kaggle.com/code/qgiaaa/external-cir-source-32b-06/versions/1/log) | qgiaaa | 115 | 93 | 152 | 360 | 3.048 | 5h45 |
| [07 v1](https://www.kaggle.com/code/qgiaaa/external-cir-source-32b-07/versions/1/log) | qgiaaa | 116 | 92 | 152 | 360 | 3.045 | 5h45 |

## Cấu hình và kiểm tra

- Bốn gói ảnh private theo chủ sở hữu. Đối chiếu SHA-256 của 8.545 ID ảnh, tính hash pixel RGB sau chuẩn hóa EXIF. Kiểm tra 1.694 thuộc tính với thứ tự Product N. CPU tách điều kiện theo quy tắc văn bản. OR và phủ định nằm trong phạm vi mệnh đề gốc, model đánh giá cả mệnh đề. Kiểm tra tự động không chứng minh được mọi diễn giải ngữ nghĩa. Giữ nguyên câu và đánh dấu rà soát một trường hợp đánh số bất thường.
- Cache Direct v1 đủ điều kiện cho 15.686 cặp. Loại 567 kết quả của 66 query FashionIQ đã đổi caption và 634 phản hồi không đạt. Không chạy Direct mới. Chỉ dùng kết quả Direct dự phòng như tín hiệu riêng khi thiếu evidence. Giữ uncertain cho pseudo-label không đủ căn cứ.
- Qwen3-VL-32B-Instruct bản Kaggle 1, Transformers BF16 greedy, RTX PRO 6000 96 GB, Internet Off. Batch ban đầu 12/10/10/8 cho FashionIQ, M-FashionIQ và MERIT hai/ba ảnh. Source-ID và Checklist ở 672 px, retry tối đa một lần 896 px khi còn chi tiết nhỏ. Batch kiểm tra 12 và retry 6. Giới hạn 512 hoặc 768 token. Ghi checkpoint sau mỗi batch, dành 240 giây cho audit và xuất file. Mục tiêu 5,8 giây/cặp, mốc lịch sử 8,67 giây/cặp.
- Quy tắc âm khó dùng `judge_label` với một vi phạm cục bộ quyết định. Mã dùng bằng chứng từ ít nhất hai điều kiện đạt để nhận diện mức tương đồng. Cách suy ra từ câu trả lời compact này cần được xem xét khi diễn giải. Các query có anchor mâu thuẫn hoặc thiếu bằng chứng được cách ly khỏi pseudo-label tin cậy.

## Lệnh

Từ thư mục gốc, dùng các hồ sơ Kaggle cục bộ đã xác thực và helper của lượt Direct trong `artifacts/kaggle/external-cir/one-off-scripts/`. Bước push tạo phiên có tính quota.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/build_external_source.py stage
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_ops.py prepare
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_ops.py push
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_ops.py logs
.\.venv\Scripts\python.exe -B -X utf8 -u -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -B -X utf8 -u kaggle/external_source_ops.py collect
```

## Kết quả

110 test đạt. Kiểm tra CPU riêng trong thư mục tạm với 7 ZIP chưa có phán quyết xác nhận bộ gộp phân biệt đủ 16.887 dòng và 0 lượt hợp lệ. Dữ liệu thử này đã được dọn, không dùng để báo cáo hiệu năng.

Đã kéo lại mã Kaggle và metadata sau push. Cả bảy phiên khớp nội dung từng ô và tất cả trường cấu hình cục bộ, gồm private, Internet Off, nguồn model và dataset. Mỗi thư mục notebook lưu `remote/verification.json` và `receipt.json`. Tại thời điểm kiểm tra, quota của Thắng, Phúc, Kim, Gia lần lượt còn 4,10 / 9,25 / 9,43 / 25,74 giờ. [Tiến trình thu ZIP](../../artifacts/kaggle/external-cir/source32-v1/collector.log) chỉ kiểm tra trạng thái, đọc đúng phiên theo biên nhận và không tạo thêm phiên GPU.

<!-- wave-result -->
Đã kiểm tra 7 ZIP và gộp lúc 2026-12-14T20:16:37+07:00. [Báo cáo chi tiết](../../artifacts/kaggle/external-cir/source32-v1/external-cir-labels-32b/final_report.md)

Đã chấm hợp lệ 9575/16887 cặp, thử 16887 cặp. Tổng thời gian tiến trình GPU 15.312 giờ, chưa tính hàng đợi. Source-ID 1.663 giây/cặp, chênh -7.007 so với lịch sử và -4.137 so với mục tiêu.

Quota GPU còn lại theo giờ {'thngtrnnhquc': 2.36, 'ducphuc16': 5.34, 'thienkimtranvan': 5.25, 'qgiaaa': 20.22}. Chỉ nghiên cứu ngoại tuyến. GT và HN chính thức được bảo toàn.

## Tất cả
1995 truy vấn, 16887 cặp. Source-ID hợp lệ 9575/16887 (56.70%).
- positive 3162/16887 (18.72%)
- negative 972/16887 (5.76%)
- hard_negative 601/16887 (3.56%)
- uncertain 12152/16887 (71.96%)
- Truy vấn thêm dương 259, thêm âm khó 64, cả hai 43
- positive được xác minh theo source_id_label 358/2090 (17.13%)
- positive được xác minh theo visual_label 356/2090 (17.03%)
- hard_negative được xác minh theo source_id_label 69/450 (15.33%)
- hard_negative được xác minh theo visual_label 89/450 (19.78%)
- Tất cả any_gt_verified 353/1995 (17.69%)
- Tất cả all_gt_verified 351/1995 (17.59%)
- Nhiều đích any_gt_verified 3/46 (6.52%)
- Nhiều đích all_gt_verified 1/46 (2.17%)
- Bất đồng Direct 1653/8538 (19.36%)
- checklist giải quyết 1637/13983 (11.71%)
- retry giải quyết 0/5 (0.00%)
- Độ tin cậy {'medium': 344, 'conflict': 647, 'insufficient': 1001, 'low': 3}
- Phạm vi {'full': 6552, 'partial': 10335}
- Cần rà 14248, trùng pixel 1
- Nguyên nhân chưa chắc chắn [('anchor_unreliable', 11833), ('direct_fallback', 5201), ('direct_without_verified_evidence', 5201), ('U', 1154), ('evidence_conflict', 767), ('unresolved_direct', 458), ('N', 194), ('invalid', 104), ('numbering', 7), ('Z', 2)]
- Lỗi Source-ID [('wrong_reference', 3279), ('schema', 2219), ('alternatives_unresolved', 1556), ('empty_evidence', 940), ('weak_evidence', 780), ('non_visual', 646), ('untagged_reference', 271), ('absence_only', 76), ('Extra data', 25), ('source_ids', 17)]
- source 28081.4 giây phân bổ theo batch, 1.663 giây/cặp, 94.5 token đầu ra, batch theo cặp {12: 4908, 8: 104, 10: 10300, 9: 1152, 7: 70, 4: 44, 1: 17, 6: 96, 2: 34, 5: 85, 3: 33, 11: 44}, lỗi validator 7312/16887 (43.30%), bị cắt 5/16887 (0.03%)
- checklist 23487.4 giây phân bổ theo batch, 1.680 giây/cặp, 88.6 token đầu ra, batch theo cặp {12: 588, 11: 12991, 9: 72, 1: 10, 7: 28, 4: 36, 3: 18, 10: 100, 8: 56, 5: 40, 2: 20, 6: 24}, lỗi validator 8319/13983 (59.49%), bị cắt 3/13983 (0.02%)
- retry 24.2 giây phân bổ theo batch, 4.833 giây/cặp, 187.6 token đầu ra, batch theo cặp {4: 4, 1: 1}, lỗi validator 0/5 (0.00%), bị cắt 0/5 (0.00%)
<!-- /wave-result -->

## Phân tích 7 notebook Source-ID v1

Đã đối chiếu SHA-256 của 7 ZIP với biên nhận xác minh và kiểm tra các file trong ZIP cùng [bộ kết quả gộp](../../artifacts/kaggle/external-cir/source32-v1/external-cir-labels-32b/checksums.sha256). Có 16.887 ID cặp duy nhất và 1.995 truy vấn. Các bảng dưới chỉ dùng v1. Mỗi notebook xử lý một phần dữ liệu theo cùng phương pháp. Chênh lệch giữa các phần không cho biết cấu hình nào tốt hơn.

**Kết luận.** Cả 7 phiên chạy đủ. Vấn đề chính nằm ở khả năng xác minh ảnh đích (GT) và độ phủ của bằng chứng. Trong 3.162 nhãn dương cuối cùng, 2.090 đến từ dữ liệu gốc. Model đề xuất thêm 1.072 nhãn dương, trong đó 1.031 (96,18%) thuộc FashionIQ. Chưa có nhãn độc lập để đo độ chính xác của các đề xuất mới.

### Kết quả từng notebook

Đọc `checkpoint.jsonl` cho tính hợp lệ của lượt Source-ID, `final_labels.jsonl` cho phán quyết hình ảnh sau đối chiếu (`visual_label`) và `runtime_statistics.json` cho thời gian tiến trình cùng VRAM cấp phát đỉnh. Cột âm khó (HN) tính cả hai phán quyết âm thường và âm khó trên HN gốc. Các cột GT và HN đều đo trước khi trả lại nhãn gốc.

| Phiên | Source-ID hợp lệ / số cặp | GT chấm dương | HN chấm âm | Dương mới | Phút | VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 01 | 1.105/1.904 | 38/243 | 4/45 | 131 | 104,3 | 73,77 |
| 02 | 1.165/2.200 | 42/272 | 10/57 | 162 | 119,2 | 73,56 |
| 03 | 1.268/2.199 | 51/270 | 14/65 | 166 | 115,2 | 74,66 |
| 04 | 1.244/2.243 | 49/273 | 12/51 | 135 | 126,6 | 74,63 |
| 05 | 1.313/2.248 | 50/284 | 12/60 | 128 | 123,1 | 73,68 |
| 06 | 1.688/3.048 | 61/376 | 18/83 | 176 | 166,0 | 74,61 |
| 07 | 1.792/3.045 | 65/372 | 19/89 | 174 | 164,2 | 74,43 |
| **Tổng hoặc đỉnh** | **9.575/16.887** | **356/2.090** | **89/450** | **1.072** | **918,7** | **74,66** |

Cả 7 phiên dùng RTX PRO 6000 Blackwell Server Edition và model 33.357.390.064 tham số. Không có lỗi hết bộ nhớ. VRAM dự trữ đỉnh 90,57 GiB. Thời gian là tổng các tiến trình chạy song song, gồm cả nạp model và kiểm tra. Đây là chi phí chấm ngoại tuyến. Không có phép đo độ trễ truy hồi hay mAP từ lượt này.

### Độ phủ theo nguồn

| Nguồn | Source-ID hợp lệ | GT dương / tổng GT | GT âm | GT chưa rõ | Đề xuất mới dương / âm / âm khó | Tỷ lệ có đề xuất trên cặp chưa nhãn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FashionIQ | 96,33% | 292/620 (47,10%) | 240 | 88 | 1.031 / 823 / 101 | 1.955/4.607 (42,44%) |
| M-FashionIQ | 65,68% | 29/530 (5,47%) | 250 | 251 | 29 / 106 / 18 | 153/3.913 (3,91%) |
| MERIT | 22,47% | 35/940 (3,72%) | 197 | 708 | 12 / 43 / 32 | 87/5.827 (1,49%) |
| **Tổng** | **56,70%** | **356/2.090 (17,03%)** | **687** | **1.047** | **1.072 / 972 / 151** | **2.195/14.347 (15,30%)** |

- **MERIT** chiếm 5.595/7.312 phản hồi Source-ID bị loại. Trong 3.252 phản hồi MERIT có lỗi `wrong_reference`, 2.954 chỉ bị loại vì gắn thẻ ảnh vào điều kiện không chỉ định ảnh tham chiếu. Ví dụ ở `merit:test:73`, điều kiện s3 yêu cầu màu đơn sắc. Cặp `a16992749d8c…` có thêm R1 và R2 ở trường tham chiếu. Cặp `0cb02757744e…` bỏ trường này và bị lỗi `schema`. Hai trường hợp đều cần kiểm tra định dạng trước khi kết luận model nhầm ảnh. Không tự coi các phản hồi này là đúng.
- **M-FashionIQ** có trung vị 7 điều kiện mỗi truy vấn, so với 3 ở hai nguồn còn lại. Có 1.079/4.443 phản hồi Source-ID chưa loại trừ đủ các lựa chọn OR theo bộ kiểm tra và 2.224/4.032 phản hồi Checklist không khớp tập ID điều kiện. Ví dụ `fashioniq:B00B2SZLFS:B002BUX14E:mmt` yêu cầu “tag or label” nhưng phản hồi âm chỉ nhắc “tag”. Các số này đếm phản hồi, mỗi loại lỗi tối đa một lần mỗi phản hồi.
- **FashionIQ** có 604/620 GT với phản hồi Source-ID hợp lệ, nhưng sau đối chiếu còn 240 GT bị chấm âm. Chỉ 4/88 GT chưa rõ thiếu hoàn toàn phản hồi hợp lệ, so với 173/251 ở M-FashionIQ và 639/708 ở MERIT. Cần rà các điều kiện model bác bỏ trên GT FashionIQ kể cả khi JSON hợp lệ.

### Nhãn đối chứng và tác động của Checklist

- Trong 2.090 GT, 687 bị chấm âm và 1.047 chưa rõ. Từ Source-ID sang phán quyết hình ảnh cuối, 339 GT giữ dương, 19 chuyển từ dương sang chưa rõ, 17 được xác nhận thêm. Số GT dương giảm từ 358 xuống 356. Cách định tuyến có dùng nhãn đối chứng nên không thể suy ra tác động riêng của Checklist trên mẫu ngẫu nhiên.
- Toàn bộ 450 HN thuộc MERIT. Có 30 được nhận đúng là âm khó, 59 được chấm âm thường, 12 bị chấm dương và 349 chưa rõ. Vì vậy 89/450 đo đúng chiều âm, còn đúng loại âm khó là 30/450 (6,67%). Nhãn cuối giữ nguyên cả 2.540 cặp đối chứng.
- Đối chiếu với Direct trên cùng các cặp có cache hợp lệ và caption khớp. Phán quyết cuối dùng cả tín hiệu Direct khi xử lý bất đồng, nên hai kết quả có phụ thuộc lẫn nhau.

| Tập so sánh | Direct chấm dương | v1 sau đối chiếu chấm dương | v1 chưa rõ | Trên phần v1 quyết định được, Direct / v1 chấm dương |
| --- | ---: | ---: | ---: | ---: |
| 1.918 GT | 502 | 307 | 1.002 | 278 / 307 trên 916 |
| 444 HN | 68 | 12 | 344 | 8 / 12 trên 100 |

Trên 444 HN, số dương giả giảm từ 68 xuống 12 nhưng 60 trong 68 trường hợp Direct chấm dương chuyển thành chưa rõ. Khi giới hạn ở 100 HN mà v1 đưa ra phán quyết, v1 chấm dương nhiều hơn Direct 4 trường hợp. Chưa đủ bằng chứng để kết luận v1 phân biệt HN tốt hơn. Tập 100 này cũng chịu sai lệch chọn mẫu.

### Phạm vi sử dụng và ưu tiên kiểm tra

Trong 12.152 cặp chưa nhãn vẫn ở trạng thái chưa rõ, 11.833 (97,37%) có cờ `anchor_unreliable`. Một truy vấn có đích bị chấm sai hoặc thiếu bằng chứng có thể làm mất nhiều đề xuất. Cả 2.195 đề xuất mới đến từ 341 truy vấn mức `medium`, không có HN gốc để đối chứng trên chính các truy vấn này.

| Split | Cặp chưa nhãn | Truy vấn có đề xuất | Dương mới | Âm mới | Âm khó mới |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 12.569 | 285 | 902 | 817 | 116 |
| Val hoặc holdout | 1.778 | 56 | 170 | 155 | 35 |

Ưu tiên kiểm tra cấu trúc trường tham chiếu trên MERIT và độ đủ ID trên M-FashionIQ. Khi so với lần chấm tiếp theo, theo dõi riêng GT âm được sửa thành dương, HN chuyển thành dương và tỷ lệ chưa rõ trên cùng tập cặp. Rà mẫu theo từng nguồn và từng loại đề xuất trước khi đánh giá khả năng dùng nhãn. Toàn bộ v1 vẫn có `train_eligible=false` và `valid_for_submission=false`.
