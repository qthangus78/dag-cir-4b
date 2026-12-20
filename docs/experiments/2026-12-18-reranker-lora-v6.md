# 18/12/2026 — LoRA V6 trên tài khoản Kaggle của Bảo

Codex gửi [phiên riêng tư 6](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora/versions/6/log) theo yêu cầu của nhóm. Kaggle xác nhận **QUEUED** ngay sau push. Dừng theo dõi tại đó.

## Thiết lập

- Kiểm tra liệu [lịch mới và loss MultiPosRank](../research/2026-12-18-reranker-lora-v6.md) có cải thiện xếp hạng và giữ độ tin cậy trên nhiều đích. Khởi tạo adapter từ Qwen gốc, không nạp checkpoint v5.
- Commit `c85e9af`, cây Git có thay đổi. SHA-256 mã nhúng `8ecbdf1034aba2e25d57f9572be8a4cbb9364d179adee494a535e98fb0a284b6`. SHA-256 notebook `f86f06343b14e797b0d4d8f3593a0a4130ba02d37fb40742721433c94d8aa71e`.
- [Cấu hình V6](../../configs/reranker_lora_v6.yaml) ghi đè [cấu hình V5](../../configs/reranker_lora.yaml). Dùng lại gói train và model offline của [v5](2026-12-17-reranker-lora-7h.md). Đã kiểm tra cục bộ 52.201 lượt, 259.200 cặp, 3.265 bước và đủ ảnh trong gói. Mỗi bước tối đa 16 lượt. Yêu cầu RTX PRO 6000, BF16 native, tối đa 21.600 giây.
- Chỉ chọn trên 561 câu CIRR val. Chẩn đoán theo nhóm ảnh, Brier, ECE, phân bố điểm và so bước 2.814 với 3.265 nếu đủ thời gian. MERIT và hai tập thời trang báo riêng. Không dùng PinPoint. Chế độ nghiêm ngặt, `valid_for_submission: false` vì đây là phiên nghiên cứu có nhãn bổ sung.

## Lệnh đã chạy

```powershell
python -X utf8 kaggle/build_reranker_lora_v6.py
kaggle kernels push -p artifacts/kaggle/cir-reranker-lora/run-v6 --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle kernels status bonguynvnl/cir-reranker-lora
```

## Kết quả

174 unit test đạt. Qwen thu nhỏ với trọng số ngẫu nhiên trên RTX 4050 kiểm tra cache, cập nhật gradient, lưu và nạp lại. Phát lại ranking v5 qua mã validation V6 cho metric fusion CIRR trùng với v5. Đây là kiểm tra kỹ thuật trước khi gửi.

### Kết quả GPU và chọn checkpoint

[Manifest](../../artifacts/kaggle/cir-reranker-lora/download-v6/output/cir_reranker/run_manifest.json) khớp commit và hash mã nhúng ở trên, xác nhận RTX PRO 6000 Blackwell Server Edition, 3.554.374.656 tham số, `fallback_mode: false`. [Tổng kết](../../artifacts/kaggle/cir-reranker-lora/download-v6/output/cir_reranker/summary.json) ghi 3.265 bước, 259.200 cặp và 20.104 giây cả phiên. Đã sàng lọc năm mốc trên 128 câu, chấm hai mốc trên đủ 561 câu. Overall của bước 2.814 đạt 0,753561 và bước 3.265 đạt 0,750316. Adapter được chọn ở bước 2.814 có SHA-256 `191bf49c66ec80338a9089aa1616cb468a9fcc8191944e10bad3a79708212c8d`, khớp [phiên đánh giá PinPoint](2026-12-19-pinpoint-lora-v6.md).

| CIRR val sau trộn | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP, 561 câu chọn checkpoint | 0,622103 | 0,714528 | 0,721688 | 0,723825 | 0,723948 |
| Recall, 561 câu chọn checkpoint | 0,622103 | 0,862745 | 0,916221 | 0,951872 | 0,955437 |
| mAP, 508 câu đầu ngoài tập chọn | 0,687008 | 0,773097 | 0,780785 | 0,782319 | 0,782380 |
| Recall, 508 câu đầu ngoài tập chọn | 0,687008 | 0,905512 | 0,960630 | 0,986220 | 0,988189 |

[Chẩn đoán 561 câu](../../artifacts/kaggle/cir-reranker-lora/download-v6/comparison/cir_reranker/eval/diagnostics.json) ghi Brier 0,09538 và ECE 0,08649 ở bước 2.814 trên các cặp có nhãn. [Profiler](../../artifacts/kaggle/cir-reranker-lora/download-v6/output/cir_reranker/eval/held_2814.json) ghi 508/3.620 câu ngoài tập chọn, trung bình 1.612,68 ms/câu và P95 1.901,633 ms cho rerank và trộn theo nhóm 4, RAM đỉnh 4.748,98 MiB và VRAM đỉnh 9.537,05 MiB. CIRR dùng lại Stage 1. TODO chi phí lập index proxy riêng chưa xác nhận. Chưa có kết quả toàn bộ CIRR val, MERIT và hai tập thời trang cho V6.

### Đối chiếu ngày 19/12 trên các thứ hạng đã lưu

Tải thêm tệp từ đúng phiên 6 rồi đối chiếu SHA-256 của `splits.json` với tổng kết. Không chạy lại suy luận.

```powershell
kaggle -W kernels output bonguynvnl/cir-reranker-lora/6 -p artifacts/kaggle/cir-reranker-lora/download-v6/comparison --file-pattern '^(?:.*/)?(?:held_2814\.jsonl|splits\.json|screen_2814\.jsonl|rest_2814\.jsonl|confirm_2814\.jsonl|diagnostics\.json)$' --page-size 200 -q
```

Ghép theo ID giữa [V6](../../artifacts/kaggle/cir-reranker-lora/download-v6/comparison/cir_reranker/eval/) và [V5](../../artifacts/kaggle/cir-reranker-lora/download-v5/output/cir_reranker/eval/), kiểm tra thứ tự 50 ứng viên Stage 1 trùng nhau. Dùng `target_hard` của CIRR val, tính lại Overall theo [trọng số CS419](../../src/evaluation/metrics.py). Bootstrap ghép cặp 2.000 lần theo `img_set.id`, seed 42, tính lại trung bình điều hòa mỗi lần như [hàm paired](../../kaggle/lora_v6_eval.py). Khoảng dưới đây là phân vị 2,5% và 97,5% của V6 trừ V5 sau trộn.

| Mẫu | V5 | V6 | Chênh và khoảng 95% (điểm phần trăm) |
| --- | ---: | ---: | ---: |
| 561 câu chọn, 302 nhóm, V5 từ block_1953 | 74,886% | 75,356% | +0,47 [−0,46 đến +1,47] |
| 508 câu đầu ngoài tập chọn, 88 nhóm, V5 từ final | 80,423% | 80,882% | +0,46 [−0,44 đến +1,39] |

Khi lấy 561 câu từ lượt đánh giá cuối của V5 thay cho lượt chọn, Overall V5 là 74,940% và khoảng chênh vẫn chứa 0. Mẫu 508 câu là phần đầu theo thứ tự xử lý, không đại diện cho cả 3.620 câu.

### Dữ liệu thực sự đi vào adapter

Phát lại [one_pass](../../kaggle/lora_data.py) và [expand](../../kaggle/lora_v6_plan.py) trên manifest đã kiểm tra hash. Chỉ lấy 2.814 bước đầu cho V6, khớp [log GPU](../../artifacts/kaggle/cir-reranker-lora/download-v6/comparison/cir-reranker-lora.log). Khối 4 chưa góp gradient cho checkpoint này.

| Theo ID truy vấn và ID ứng viên | V5 bước 1.953 | V6 bước 2.814 |
| --- | ---: | ---: |
| Truy vấn phân biệt | 31.245 | 31.245 |
| Lượt truy vấn | 31.245 | 45.000 |
| Lượt có nhiều ảnh dương | 3.254 | 10.746 |
| Lượt chấm cặp | 154.746 | 223.454 |
| Cặp dương phân biệt | 34.499 | 41.056 |
| Cặp âm khó phân biệt | 120.247 | 120.784 |

Trong 6.557 cặp dương thêm, 5.671 có ID ảnh trong trường `qwen32b_positive`. Trong 537 cặp âm khó thêm, 516 từ MERIT và 21 từ LaSCo. M-FashionIQ có 500 truy vấn, mỗi truy vấn xuất hiện sáu lần, 15.554 lượt chấm cho 2.681 cặp phân biệt. [Tài liệu dữ liệu](../../data/cirr_distill/README.md) ghi âm của nguồn này suy từ thứ hạng. Cần tách tác động của lấy mẫu lặp, nhãn bổ sung, lịch học và loss bằng đối chứng trên CIRR trước khi kết luận nguyên nhân.
