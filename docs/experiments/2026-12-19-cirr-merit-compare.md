# 19/12/2026 — So sánh ba adapter MERIT với Qwen gốc trên CIRR val

Phúc yêu cầu, Codex thực hiện. Câu hỏi là liệu ba checkpoint được chọn trên [MERIT dev](2026-12-19-merit-three-losses.md) có cải thiện truy hồi khi giữ nguyên Top 50 và cách trộn điểm hay không. Chạy từ `70f93de` trên nhánh phuc/verifier-lora, cây có thay đổi gồm mã benchmark. SHA-256 mã nhúng là `cc3f9d109553b861acb46db154c3602d7575d0e258defe904ac4b6295b91469c`.

## Thiết lập

- [Phần 0](https://www.kaggle.com/code/tnina2612/cs419-cirr-merit-compare-0/versions/1/log) chạy 2.091 truy vấn, [phần 1](https://www.kaggle.com/code/tnina2612/cs419-cirr-merit-compare-1/versions/1/log) chạy 2.090 truy vấn. Mỗi notebook dùng một NVIDIA RTX PRO 6000 Blackwell Server Edition, torch 2.11.0+cu130, Transformers 4.57.6, PEFT 0.18.1, BF16, batch 25 có prefetch. Hai notebook riêng tư, tắt Internet, gắn Generalist Gaming Agent. Không nộp kết quả.
- Toàn bộ CIRR val, 2.297 ảnh. Dùng [Top 50 đã lưu](https://www.kaggle.com/code/tnina2612/cs419-cirr-condition-compare) với SHA-256 `27b7050e9561942076e7f2f93eede8d69556ea7cffdc0f64d4f14b5cfd7b0dc0`. Cùng fingerprint Stage 1 với `configs/shared_qwen_huy_phuc.yaml`. Chấm lại Qwen gốc trong cùng môi trường. Verifier holistic, hệ số trộn 0,8. Kiểm SHA-256 từng adapter v5 trước khi nạp. Mỗi lần chỉ nạp một verifier.
- Không fallback. `valid_for_submission: false` vì đây là benchmark trên dev. Tổng dự toán Qwen gốc 3.536.942.080 tham số, mỗi bản LoRA 3.538.547.712. Đếm trực tiếp verifier và adapter, dự phòng decoder riêng của Stage 1.

## Tái lập

Các nguồn Kaggle phải đúng phiên nêu trên và có quyền đọc. Hai tệp nhãn và danh sách ảnh tải riêng từ anhngzv/cirr-cir được đặt theo đường dẫn dưới đây. Kiểm hash với run.json của cache trước khi chấm.

```powershell
py -3.14 kaggle/build_cirr_merit_compare.py
foreach ($i in 0,1) {
    kaggle kernels push -p "outputs/cirr_lora/cs419-cirr-merit-compare-$i" --accelerator NvidiaRtxPro6000 --timeout 32400
}
# Sau khi cả hai notebook hoàn tất
foreach ($i in 0,1) {
    kaggle kernels output "tnina2612/cs419-cirr-merit-compare-$i" -p "outputs/cirr_lora/results/$i" -q
}
kaggle kernels output tnina2612/cs419-cirr-condition-compare -p outputs/cirr_lora/source --file-pattern ".*(stage1.jsonl|run.json)$" -q
kaggle datasets download anhngzv/cirr-cir -f CIRR/cirr/captions/cap.rc2.val.json -p outputs/cirr_lora/val/captions -q
kaggle datasets download anhngzv/cirr-cir -f CIRR/cirr/image_splits/split.rc2.val.json -p outputs/cirr_lora/val/image_splits -q
# Giải nén nếu cần và đặt hai tệp JSON trực tiếp trong val/captions và val/image_splits.
py -3.14 kaggle/collect_cirr_merit.py
```

## Kết quả

Đối chiếu nhãn và tính lại toàn bộ 16.724 bảng xếp hạng từ điểm thô, kiểm tra thứ tự ứng viên và kết quả trộn. Dùng 10.000 mẫu bootstrap ghép cặp theo truy vấn với seed 0. Các khoảng 95% riêng lẻ chưa hiệu chỉnh cho nhiều phép so. Thắng và thua tính theo AP@10 so với Qwen gốc sau trộn.

| Verifier | mAP@10 chỉ verifier | mAP@10 sau trộn | Δ điểm % [CI 95%] | Thắng / hòa / thua | Overall |
| --- | ---: | ---: | --- | --- | ---: |
| Gốc | 62,42 | 64,88 | — | — | 0,687762 |
| Pairwise E3 | 67,90 | 68,92 | +4,04 [3,41; 4,66] | 857 / 2.898 / 426 | 0,724313 |
| Hybrid E2 | 67,92 | **69,44** | +4,56 [3,93; 5,19] | 890 / 2.878 / 413 | 0,729122 |
| BCE E3 | 67,43 | 69,42 | +4,54 [3,87; 5,22] | 911 / 2.833 / 437 | **0,729371** |

| Hệ thống | Độ đo (%) | @1 | @5 | @10 | @25 | @50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Stage 1 | mAP | 48,43 | 59,82 | 61,02 | 61,48 | 61,56 |
| Stage 1 | Recall | 48,43 | 78,28 | 87,11 | 94,16 | 96,99 |
| Gốc trộn | mAP | 52,19 | 63,91 | 64,88 | 65,25 | 65,31 |
| Gốc trộn | Recall | 52,19 | 82,44 | 89,40 | 95,03 | 96,99 |
| Pairwise E3 trộn | mAP | 57,19 | 68,05 | 68,92 | 69,22 | 69,26 |
| Pairwise E3 trộn | Recall | 57,19 | 84,93 | 91,15 | 95,72 | 96,99 |
| Hybrid E2 trộn | mAP | 57,90 | 68,57 | 69,44 | 69,73 | 69,76 |
| Hybrid E2 trộn | Recall | 57,90 | 85,10 | 91,41 | 95,86 | 96,99 |
| BCE E3 trộn | mAP | 57,88 | 68,60 | 69,42 | 69,72 | 69,75 |
| BCE E3 trộn | Recall | 57,88 | 85,41 | 91,44 | 95,96 | 96,99 |

| Verifier và trộn | Trung bình (ms/query) | P95 (ms/query) | VRAM đỉnh PyTorch (GiB) |
| --- | ---: | ---: | ---: |
| Gốc | 1.284 | 1.533 | 6,38 |
| Pairwise E3 | 1.312 | 1.552 | 6,39 |
| Hybrid E2 | 1.322 | 1.567 | 6,39 |
| BCE E3 | 1.316 | 1.559 | 6,39 |

Hai notebook mất khoảng 185 và 184 phút, chạy song song. Thời gian trên không gồm tải model, ghi kết quả hay Stage 1. Dùng lại index và shortlist, lượt tạo cache gốc ghi 29,18 giây indexing offline và 41,88 giây Stage 1. Không đo RAM đỉnh. Không có nhóm paraphrase để tính Ling. Sens.

## Nhận xét

- NegRecall@10 sau trộn giảm từ 34,79% ở bản gốc xuống 30,67% với Pairwise, 29,67% với Hybrid và 28,73% với BCE. Đã đối chiếu với trung bình có trọng số theo số câu của hai phần.
- Hybrid hơn BCE 0,016 điểm phần trăm mAP@10, CI 95% [−0,30; +0,33]. Chưa phân biệt được hai bản theo tiêu chí này. BCE đưa thêm đúng một ảnh đích vào Top 10 so với Hybrid. Cả hai vượt Pairwise trên CIRR dù Pairwise đứng đầu phép đo xếp cặp MERIT.
- Truy vấn 14179 về mở cửa kính trượt có đích tăng từ hạng 13 lên 1 ở cả ba bản. Với 27064 về cốc đong khác và phông nền, đích từ hạng 1 tụt xuống 7, 8, 10 tương ứng Pairwise, Hybrid, BCE.
- Tệp tổng hợp nằm tại `outputs/cirr_lora/comparison.json`. Không ngoại suy sang PinPoint hoặc thay đổi cấu hình đã khóa. Có thể kiểm chứng lại hai ứng viên dẫn đầu trên holdout độc lập nếu cần.
