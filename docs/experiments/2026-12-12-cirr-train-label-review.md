# 11–12/12/2026 — Xếp hạng và rà nhãn trên CIRR train

**Qwen8B xếp ảnh đích lên đầu tốt nhất trong ba cách thử.** Khi ưu tiên ảnh được Qwen32B chấm dương, Recall@1 giảm từ 44,15% xuống 42,05%. Nhóm dùng điểm 8B làm mốc xếp hạng và kiểm tra lại các phán quyết của 32B mâu thuẫn với ảnh đích chính thức.

## Độ phủ trên 1.200 truy vấn

Ngày 11/12, nhóm chấm tiếp 600 truy vấn (4.800 cặp) trong ba lô Thắng 02, Kim 01 và Kim 02. Mỗi truy vấn có [sáu ảnh từ Qwen8B và hai ảnh từ S1](2026-12-10-cirr-s1-mining-qwen8b.md). Qwen3-VL-32B-Instruct kiểm tra điều kiện theo ID nguồn rồi [chấm trực tiếp khi cần](2026-12-11-cirr-direct-evidence-few-shot.md). Ba lô dùng BF16, batch 8, ảnh tối đa 672 px và giới hạn 900 token mỗi lượt.

Tính cả các lô trước và lô few-shot, **9.558/9.600 cặp có phán quyết (99,56%)** tại thời điểm đối chiếu. Trong 1.200 truy vấn, 1.189 có đủ tám nhãn, bảy thiếu tổng cộng mười nhãn và bốn chưa chạy. Đợt Hybrid v2 sau đó bổ sung [42 cặp còn thiếu](../research/external-cir-import.md).

[Đối chiếu độ phủ](../../artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/kim-wave2-coverage-audit.json) · [Đối chiếu Phúc 03 và Thắng 02](../../artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/phuc03-thang02-comparison.json)

## So sánh xếp hạng trên 1.189 truy vấn

Cả ba cách dùng cùng tám ảnh của từng truy vấn đủ nhãn, trước khi áp dụng quy tắc giữ ảnh đích chính thức. Với nhãn 32B, nhóm xếp ảnh dương trước ảnh âm và lấy kỳ vọng trên các vị trí đồng hạng. Khi kết hợp, nhóm dùng điểm 8B để phá hòa.

| Cách xếp hạng | Recall@1 | Recall@5 | mAP@5 | MRR |
| --- | ---: | ---: | ---: | ---: |
| Điểm Qwen8B | **44,15%** | 78,89% | **58,28%** | **58,77%** |
| Nhãn Qwen32B | 22,49% | 63,58% | 36,81% | 39,51% |
| Nhãn Qwen32B rồi điểm Qwen8B | 42,05% | **79,23%** | 56,88% | 57,30% |

Có 976 truy vấn chứa ảnh đích trong tám ứng viên. Với 213 truy vấn còn lại, cần cải thiện bước lấy ứng viên. Trong 444 trường hợp 32B chấm âm ảnh đích, 8B đã xếp đúng ảnh đó ở hạng nhất 229 lần. Trên 372 truy vấn có cả ảnh đích và ảnh âm khó cùng nhóm, 8B xếp ảnh đích cao hơn trong 76,42% số cặp, 32B đạt 63,75% khi tính nửa điểm cho mỗi lần hòa.

[Bảng điểm và số đếm](../../artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/reranker-vs-judge-metrics.json)

## Chấm lại 444 ảnh đích

Nhóm giữ nguyên tám ứng viên, ẩn vai trò ảnh đích và điểm truy hồi. Qwen32B kiểm tra các thuộc tính nhìn thấy theo cùng bộ câu hỏi cho từng ảnh. Nếu chưa đủ bằng chứng, nhóm giữ nhãn dương chính thức cho ảnh đích và để các đề xuất khác ở trạng thái chưa rõ.

| Lượt kiểm tra | Phạm vi | Ảnh đích được chấm dương | Còn cần rà |
| --- | ---: | ---: | ---: |
| Kiểm từng điều kiện | 444 | 174 | 270 |
| Chấm trực tiếp trước khi kiểm điều kiện (Direct-first) | 270 còn lại | 86 | 184 |

Hai lượt xác minh được **260/444 ảnh đích (58,56%)**. Lượt thứ hai chỉ xử lý các ca còn lại của lượt đầu. Cả hai quy trình cho phép thử lại tối đa ba lần, tăng kích thước ảnh từ 672 lên 896 px khi cần kiểm tra chi tiết.

[Ba lô kiểm điều kiện](../../artifacts/kaggle/cirr-hard-anchor-v1/historical-output/) · [Hai lô Direct-first](../../artifacts/kaggle/cirr-anchor-rejudge-kim-pending/)

## Kiểm tra trên 1.080 truy vấn khó

Từ 1.680 truy vấn thuộc các nhóm ảnh mới, nhóm ưu tiên ca S1 bỏ sót ảnh đích hoặc S1 và 8B cùng trượt hay bất đồng ở top 8 hoặc hạng nhất. Sáu lô, mỗi lô 180 truy vấn, có 8.640 cặp trong top 8. Nhóm thêm 445 ảnh đích bị bỏ sót ở vị trí thứ chín để đối chứng, nâng tổng lên 9.085 cặp. Các ảnh thêm này không tính vào Recall@8.

Qwen32B chấm theo ID nguồn, chuyển sang chấm trực tiếp với ba ví dụ khi cần và kiểm lại từng điều kiện nếu ảnh đích bị chấm âm.

| Vị trí ảnh đích | Số truy vấn | Dương ban đầu | Dương sau kiểm tra | Cần rà |
| --- | ---: | ---: | ---: | ---: |
| Trong top 8 | 635 | 349 | 463 | 172 |
| Thêm để đối chứng | 445 | 182 | 259 | 186 |
| **Tổng** | **1.080** | **531 (49,17%)** | **722 (66,85%)** | **358** |

Trong 549 ảnh đích bị chấm âm ban đầu, 191 chuyển dương, 152 vẫn âm và 206 chưa rõ. Lượt kiểm điều kiện đầu tiên tìm được 172/191 ca chuyển dương. Ba lần thử lại cần thêm 591 lượt chấm ảnh để tìm 19 ca còn lại. Sau khi đối chiếu 11 notebook, nhóm giảm giới hạn xuống hai lần thử lại cho các lô sau.

Trong 8.005 cặp top 8 khác ID đích, nhóm ghi nhận 2.870 đề xuất dương, 2.354 âm và 2.781 chưa rõ. Cần rà độc lập để xác định độ chính xác của các đề xuất ngoài ảnh đích.

[Kế hoạch và checksum](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/plan.json) · [Kết quả sáu lô](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-output-audit.json) · [Chi tiết 1.080 ảnh đích](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/v1-anchor-audit.csv)

## Nguồn và lệnh đối chiếu

Các lượt chấm ngoại tuyến dùng RTX PRO 6000 trên Kaggle tại commit `9e03a43`, cây Git có thay đổi. Các bản xuất giữ `train_eligible: false` và `valid_for_submission: false`. [Quy trình gán nhãn](../research/cir-labeling-kaggle.md) · [Dữ liệu S1 và 8B cho lô khó](../../artifacts/kaggle/cirr-hard-anchor-v1/mining-output/cirr-s1-mining-review.zip)

Nhóm dựng lô khó bằng `python -B kaggle/build_cir_hard_mining.py --output artifacts/kaggle/cirr-hard-anchor-v1/mining` và lô chấm lại bằng `python -B kaggle/build_cir_anchor_rejudge.py --output artifacts/kaggle/cirr-hard-anchor-v1`. Mã dựng lô chấm lại có trong Git tại `2c6b361`. Các lệnh sau đọc kết quả đã lưu.

```powershell
$review = 'artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output'
python -B "$review/audit-wave2-coverage.py"
python -B "$review/audit-reranker-vs-judge.py"
python -B artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/audit-v1-output.py
```
