# 2026-12-12 — Chấm CIRR bằng Direct few-shot và checklist retry trên 1.080 query

- **Người chạy.** Codex qua ba tài khoản Kaggle của nhóm, hai notebook mỗi tài khoản.
- **Câu hỏi.** Đo phán quyết Qwen 32B với ảnh đích chính thức trên lô CIRR mới và số ảnh đích chuyển dương sau checklist retry.
- **Commit và cấu hình.** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi. Bundle khóa mã của lô 116 query và mã checklist retry lịch sử. Query ID, checksum notebook và SHA-256 của hai notebook nguồn nằm trong [kế hoạch](../../artifacts/kaggle/cirr-few-shot-checklist-retry-32b-180-parallel/plan.json).
- **Dữ liệu.** 1.080 query CIRR train mới, sáu nhóm 180 query có `img_set` khác nhau. Giữ nguyên 8.640 cặp shortlist 6+2 từ S1/8B và thêm 445 ảnh đích ở vị trí 9 cho các query thiếu đích trong shortlist. Vị trí 9 được đánh dấu để tính riêng tỷ lệ xác minh ảnh đích và Recall@8.
- **Phương pháp.** Chấm Source-ID rồi gọi Direct fallback theo cấu hình 900 token có ba ví dụ và yêu cầu bằng chứng. Chỉ kích hoạt checklist retry khi phán quyết của `target_hard` là âm trước quy tắc giữ nhãn chính thức. Checklist retry gồm một lượt kiểm thuộc tính và tối đa ba lượt thử lại.
- **Phần cứng và chế độ model.** Yêu cầu NVIDIA RTX PRO 6000, Qwen3-VL-32B-Instruct BF16, batch chính 8, ảnh 672 px, ảnh 896 px ở các lượt retry chi tiết. Notebook private, Internet Off. Timeout 25.200 giây mỗi notebook. GPU thực tế, số tham số và VRAM chờ manifest.
- **Trạng thái xuất.** `train_eligible: false` và `valid_for_submission: false` vì chạy judge ngoại tuyến trên CIRR train.
- **Phạm vi báo cáo.** Trạng thái bên dưới là số đo trạng thái từ Kaggle ngay sau push. TODO điền tỷ lệ cứu ảnh đích, độ phủ và số nhãn âm, dương, chưa rõ khi có ZIP.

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
