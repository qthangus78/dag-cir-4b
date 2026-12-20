# 19/12/2026 — Chấm PinPoint bằng LoRA V6 trên tài khoản Bảo

## Trạng thái và cách kiểm tra

Kaggle đã nhận [notebook riêng tư phiên 1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v6/versions/1/log) lúc 00:33 giờ Việt Nam. Khi kiểm tra sáng 19/12, phiên đã `COMPLETE`, đủ 7.635 câu, không gián đoạn. Không chạy phiên tiếp theo.

Sau khi đăng nhập đúng tài khoản Bảo, kiểm tra và tải phiên 1 về bằng PowerShell.

```powershell
$env:PYTHONUTF8 = "1"
kaggle kernels status bonguynvnl/cs419-pinpoint-lora-v6
kaggle kernels output bonguynvnl/cs419-pinpoint-lora-v6/1 -p outputs/kaggle_pinpoint/results/bao-v6-1 --page-size 100 -q
Get-Content outputs/kaggle_pinpoint/results/bao-v6-1/pinpoint_v6/run.json -Raw | ConvertFrom-Json | Select-Object complete,count,planned,interruption
```

- Nếu đủ 7.635 câu và `complete=true`, đọc `pinpoint_metrics.json`. Không cần chạy lại.
- Nếu còn thiếu, kiểm tra `progress.json`, `stage2.jsonl`, lý do dừng và quota. Nếu có kết quả một phần, xem `partial_metrics_DO_NOT_SUBMIT.json`. Đây là tập đầu theo ID, không đại diện cho toàn tập.
- Chỉ khi còn thiếu và phiên đầu đã lưu được output, dùng notebook chạy tiếp đã sinh sẵn. Giữ nguyên phiên nguồn và các tệp đã đóng gói. Notebook kiểm tra SHA-256 nguồn, Stage 1, adapter và chuỗi dòng đã lưu, tiếp tục từ dòng kế tiếp. Kết quả được lưu ở notebook mới. Nếu GPU bị ngắt cứng trước khi Kaggle lưu, cần kiểm tra output thực tế trước khi quyết định chạy lại.

```powershell
kaggle kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-lora-v6-resume --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Thiết lập

- Codex khởi chạy theo yêu cầu nhóm. Chấm ranking sau trộn của adapter đã chọn trên CIRR, không train, chọn mô hình hay dò tham số trên PinPoint.
- Commit `c85e9af`, cây có thay đổi. Mã nhúng SHA-256 `c088fd9174fcffb500ce100ba52fa04ac323b82dbb9d24c30acee4f52260ac96`. SHA-256 notebook `ba00a63a86754abd65e915dfc376ab981bea72969580524bc5871e55c1b392f4`.
- [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), [V6](2026-12-18-reranker-lora-v6.md) bước 2.814. SHA-256 adapter `191bf49c66ec80338a9089aa1616cb468a9fcc8191944e10bad3a79708212c8d`. GPU yêu cầu RTX PRO 6000 BF16, Internet tắt. Người dùng xác nhận quyền sử dụng của tài khoản cho CS419. Dừng khi có fallback hoặc kiểm kê khác 3.554.374.656 tham số.
- PinPoint `059d6e4`. Dùng lại đúng 7.635 danh sách Stage 1 của [lượt V5](2026-12-18-pinpoint-lora-v5.md), 50 ID riêng biệt mỗi câu, SHA-256 `2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c`. Chấm lại mọi cặp bằng V6. Không dùng điểm Stage 2 của V5. Nguồn Stage 1 và mã hiện tại có thay đổi chưa commit nên bản đánh giá này giữ `valid_for_submission: false`.
- Gom 4 câu mỗi nhóm, tối đa 16.384 token và 32 cặp mỗi lô theo benchmark thông lượng V5. Đọc trước lô CPU trong khi GPU xử lý, dùng lại ảnh tham chiếu đã giải mã trong nhóm. Dừng mềm ở 20.400 giây, chừa 1.200 giây trước timeout để lưu. Quota ban đầu 2,39 giờ. [Hướng dẫn của Kaggle](https://www.kaggle.com/discussions/product-feedback/173129) cho biết phiên cuối có thể vượt quota, không đảm bảo thời lượng cụ thể.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe kaggle/build_pinpoint_v6.py
kaggle -W kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-lora-v6 --accelerator NvidiaRtxPro6000 --timeout 21600
kaggle -W kernels status bonguynvnl/cs419-pinpoint-lora-v6
```

## Kết quả

179 kiểm thử đạt. Đã đối chiếu mã băm manifest Kaggle, cấu hình, checkpoint và 7.635 dòng Stage 1. Chi phí offline của V5 đã ghi riêng, phiên này bỏ qua lập index và tìm kiếm. Ước tính riêng Stage 2 khoảng 3 giờ 33 phút nếu đạt tốc độ V5 1,677 giây/câu.

### Kết quả thực đo và đối chiếu V5

[Điểm sau trộn](../../outputs/kaggle_pinpoint/results/bao-v6-1/pinpoint_v6/pinpoint_metrics.json) trên 7.635 câu đạt **Overall 0,225613**. [Manifest](../../outputs/kaggle_pinpoint/results/bao-v6-1/pinpoint_v6/run.json) xác nhận RTX PRO 6000 Blackwell Server Edition, BF16, 3.554.374.656 tham số, `fallback_mode: false`, `valid_for_submission: false` do dùng bản Stage 1 từ cây mã chưa commit. SHA-256 của [Stage 2](../../outputs/kaggle_pinpoint/results/bao-v6-1/pinpoint_v6/stage2.jsonl) khớp với tệp điểm và tiến độ, `ad4453593705e54af50b35b8b0c8dc6cfed051894d0031990fca6cf479213836`.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,316306 | 0,218177 | 0,194480 | 0,199640 | 0,208559 |
| Recall | 0,054843 | 0,171365 | 0,247766 | 0,345022 | 0,412605 |
| HitRate | 0,31631 | 0,52495 | 0,60210 | 0,67859 | 0,72574 |

NegRecall@10 đạt 0,05379, Ling_Sens 0,21723. Tổng thời gian phiên 11.515,86 giây. Riêng chấm lại và trộn theo nhóm 4 câu mất trung bình 1.505,555 ms/câu, P95 2.121,989 ms, RAM đỉnh 3.731,67 MiB và VRAM đỉnh 9.846,48 MiB. Dùng lại index và Stage 1 của [V5](2026-12-18-pinpoint-lora-v5.md), không phát sinh lượt lập chỉ mục mới.

Đối chiếu hai tệp Stage 2 theo từng dòng xác nhận cùng ID câu, cùng 50 ID ảnh theo thứ tự Stage 1 và cùng tập ảnh sau trộn. Hai phiên đều đặt trọng số reranker 0,8. Có 1.675 câu đổi ảnh đầu tiên. Số câu có ít nhất một ảnh đúng tăng 14 ở @1, giảm 53 ở @5 và giảm 30 ở @10, tính từ HitRate. Overall giảm 0,1627 điểm phần trăm.

Trong 381.750 cặp, số điểm `rerank_score > 0,9` tăng từ 23.374 lên 63.770. Trung vị khoảng cách điểm giữa ảnh thứ nhất và thứ mười theo reranker giảm từ 0,1081 xuống 0,0863, trong khi trung bình gần như giữ nguyên (0,1474 và 0,1478). Đây là mô tả phân bố, chưa xác định nguyên nhân giảm điểm. Chỉ đánh giá hai thứ hạng đã khóa theo [ADR 0016](../decisions/0016-pinpoint-evaluation.md).
