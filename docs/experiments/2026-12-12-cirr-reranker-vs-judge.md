# 2026-12-12 — So trực tiếp Qwen8B và Qwen32B trên shortlist CIRR

- **Người chạy** Codex.
- **Câu hỏi** Reranker 8B và phán quyết thô của judge 32B đưa ảnh đích chính thức lên đầu tốt đến đâu trên cùng shortlist? Nâng ảnh dương của 32B lên trên có cải thiện thứ hạng không?
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 1.189 query CIRR train đã có đủ tám phán quyết trong các lô lưu. Có 976 query chứa ảnh đích chính thức trong shortlist.
- **Cấu hình và phần cứng** Hậu kiểm CPU bằng Python 3.13.5 trên AMD Ryzen 7 7435HS. Điểm và phán quyết lấy từ các phiên GPU đã lưu theo cấu hình từng lô. [Nguồn artifact và độ phủ](2026-12-11-cirr-top8-wave2.md#đối-chiếu-đủ-1200-query)
- **Trạng thái xuất** Kết quả hậu kiểm nhãn ngoại tuyến trên CIRR train. Các artifact nguồn có `valid_for_submission: false`.

## Lệnh đã chạy

```powershell
python -B artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/audit-reranker-vs-judge.py
```

Kết quả máy đọc được trong `reranker-vs-judge-metrics.json` cùng thư mục. Ba cách xếp hạng dùng cùng tám ảnh ở mỗi query. 8B dùng thứ hạng đã lưu. 32B đưa dương lên trước âm, gộp `hard_negative` vào âm và lấy kỳ vọng theo các vị trí đồng hạng. Phương án kết hợp đưa dương 32B lên trước và giữ hạng 8B trong từng nhóm nhãn. Tất cả dùng nhãn 32B trước quy tắc giữ ảnh đích chính thức. Query có thiếu phán quyết 32B được bỏ khỏi cả ba cách.

## Kết quả

| Cách xếp hạng trên 1.189 query | R@1 | R@3 | R@5 | mAP@5 | MRR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 8B | 44,15% | 71,83% | 78,89% | 58,28% | 58,77% |
| Nhãn 32B, kỳ vọng trong nhóm đồng hạng | 22,49% | 47,29% | 63,58% | 36,81% | 39,51% |
| Dương 32B lên trước, phá hòa bằng 8B | 42,05% | 70,40% | 79,23% | 56,88% | 57,30% |

R@8 của cả ba là 976/1.189 (82,09%). Với 976 query có ảnh đích trong shortlist, R@1 lần lượt là 53,79%, 27,39% và 51,23%. So với 8B, cách kết hợp đưa đích lên hạng 1 ở 35 query và làm đích rời hạng 1 ở 60 query. Chênh lệch R@1 là −2,56 điểm phần trăm trên 976 query, khoảng tin cậy bootstrap theo query 95% là [−4,51; −0,51]. Trong 313 query có đích nhưng 32B chấm cả tám ảnh âm, 8B vẫn xếp đúng ID đích hạng 1 ở 169 query.

### Hạng 8B khi 32B chấm âm ảnh đích

Hậu kiểm lại cùng output trên CPU. Sắp xếp tám ứng viên theo `rerank_rank`, lấy vị trí của `target_hard` trong shortlist và chia nhóm theo `visual_label` trước khi ép nhãn ảnh đích.

| Phán quyết thô của 32B | Hạng 1 | Hạng 2–3 | Hạng 4–8 | Tổng |
| :--- | ---: | ---: | ---: | ---: |
| Ảnh đích dương | 296 | 182 | 54 | 532 |
| Ảnh đích âm | 229 | 147 | 68 | 444 |
| ↳ Cả tám ảnh âm | 169 | 99 | 45 | 313 |
| ↳ Có ít nhất một ảnh khác dương | 60 | 48 | 23 | 131 |

Trong 444 ca 32B chấm âm ảnh đích, 229 (51,58%) đã có đúng ID ở hạng 1 theo 8B. Nhóm này ưu tiên sửa nhãn. 215 ca có ảnh đích ở hạng 2–8 cần kiểm tra cả nhãn và thứ tự ứng viên. 213 query thiếu ảnh đích trong shortlist nằm ngoài bảng và cần đánh giá ở bước lấy ứng viên.

### Phân biệt ảnh đích với hard negative của `img_set`

Có 372 query đồng thời có ảnh đích và ít nhất một hard negative của `img_set` trong shortlist. Mỗi hard negative theo loader hiện hành thuộc `img_set`, khác ảnh tham chiếu và ảnh đích, và nằm ngoài nhóm `target_soft ≥ 0.5`. Tập này có 372 cặp query–ảnh dương và 509 cặp query–ảnh âm. So thứ tự từng cặp ảnh đích với một ảnh âm cùng query rồi tính đồng hạng bằng nửa điểm. AP gộp dùng điểm 8B thô hoặc hai mức nhãn thô 32B.

| Chỉ số | 8B | 32B |
| :--- | ---: | ---: |
| Tỷ lệ xếp ảnh đích trên hard negative, tính nửa điểm khi hòa | 76,42% | 63,75% |
| AP dương | 62,60% | 52,02% |
| AP âm | 78,93% | 66,17% |

Trên tập con này 32B có TP 213, FP 146, TN 363 và FN 159. Điều này cho precision dương 213/359 (59,33%) và precision âm 363/522 (69,54%) theo nhãn proxy. Các ứng viên ngoài nhóm cần nhãn người rà để đo semantic relevance. [Loader CIRR](../../src/data/cirr_dataset.py)

## Nhận xét

Điểm 8B làm mốc xếp hạng và chọn cặp đưa đi rà. Dùng 32B để đọc bằng chứng về điều kiện bắt buộc, giữ phản hồi U và lỗi định dạng ở trạng thái chờ, rồi xác định nhãn từ thuộc tính nhìn thấy. Chấm mù ảnh đích và các ứng viên trong cùng query bằng cùng quy tắc. Khi ảnh đích vẫn trượt, rà lại điều kiện và phần ảnh liên quan rồi giữ các nhãn đề xuất ở trạng thái chờ xác minh. Giữ ảnh đích chính thức làm positive gốc.

Đề xuất so pipeline hiện tại, Direct giữ U và đọc thuộc tính rồi gán nhãn bằng quy tắc. Dùng cùng cặp đã được người rà, lấy mẫu cả nhóm ảnh đích âm và nhóm đối chứng ảnh đích dương. Đo tỷ lệ cứu ảnh đích trước ép nhãn, precision âm và dương, coverage và số nhãn âm đã xác minh mỗi query. Giữ riêng kết quả xếp hạng theo ID chính thức và kết quả chấm nhãn theo mức độ phù hợp với query. Ba phương án chấm nhãn chưa được chạy ablation trong lần hậu kiểm này.
