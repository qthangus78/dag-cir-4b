# 2026-12-14 — Checklist Qwen 32B trên 100 truy vấn ngoài

Codex chạy theo yêu cầu của Thắng bằng tài khoản `qgiaaa`. Kaggle nhận [notebook riêng tư v1](https://www.kaggle.com/code/qgiaaa/external-cir-checklist-32b-rtx/versions/1/log) lúc 11:10:53 (UTC+7). Commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Mã pilot và [biên nhận](../../artifacts/kaggle/external-cir/checklist-rtx-v1/receipt.json) nằm cục bộ trong `artifacts/kaggle/external-cir/checklist-rtx-v1/`. SHA-256 notebook là `68ef925f165824fe9fd3c417121cea885b9d4718fec90c6fdba1059687912605`.

## Mục tiêu và dữ liệu

Kiểm tra checklist có khôi phục được đích bị [Direct](2026-12-14-external-cir.md) chấm âm và làm tăng số ảnh âm khó bị chấm dương hay không. Giữ mẫu từ hai phần 06–07 của tài khoản này, ưu tiên truy vấn MERIT có nhiều đích hoặc có ảnh âm khó trong shortlist. Kết quả chỉ đại diện cho mẫu đã chọn.

| Nguồn | Train | Val hoặc holdout | Tổng |
| --- | ---: | ---: | ---: |
| FashionIQ | 18 | 12 | 30 |
| M-FashionIQ | 30 | 0 | 30 |
| MERIT | 28 | 12 | 40 |

Có 40 truy vấn hai ảnh tham chiếu và 9 truy vấn nhiều đích. Mỗi truy vấn có 8 ứng viên theo quy tắc 6+2. Thêm 50 đích đối chứng ngoài shortlist, tổng cộng 850 cặp, 942 ID ảnh. Trong 119 cặp dương phát hành, Direct chấm dương 27 và chấm âm 92. Direct chấm dương 9/46 ảnh âm khó. Chỉ chấm lại các cặp đã có, không lập chỉ mục mới.

## Thiết lập

- Qwen3-VL-32B-Instruct bản Kaggle 1, BF16, yêu cầu RTX PRO 6000 qua `generalist-gaming-agent`, Internet Off. Batch 8 lúc đầu và 6 khi thử lại, tự chia batch khi thiếu VRAM. Kiểm tra GPU và trọng số trước khi chấm. Giữ `fallback_mode: false`, `train_eligible: false`, `valid_for_submission: false`. Model vượt 4B chỉ dùng nghiên cứu ngoại tuyến.
- Qwen trả về chỉ số từ kết thúc mỗi điều kiện một lần cho mỗi truy vấn. Mã kiểm tra các đoạn liên tiếp phủ đủ câu sau khi chuẩn hóa số thứ tự và thay tiêu đề sản phẩm bằng dấu tham chiếu tương ứng. Kiểm tra này bảo đảm nguồn văn bản, chưa chứng minh cách tách đúng ngữ nghĩa. Nếu chỉ số sai, dùng toàn bộ câu đã chuẩn hóa thành một điều kiện và ghi riêng ID.
- Mỗi lần chấm đưa ảnh tham chiếu theo thứ tự rồi đến ứng viên. Prompt không chứa nhãn, điểm hoặc hạng. Tất cả điều kiện đạt mới chấm dương. Có điều kiện sai thì chấm âm. Các trường hợp còn lại và phản hồi lỗi được ghi là chưa chắc chắn.
- Nếu còn đích bị chấm âm, thử lại mọi ứng viên đang âm của truy vấn đó, tối đa hai lần. Cạnh ảnh tối đa theo lượt là 672, 672 và 896 px. Giữ nguyên checklist. Tỷ lệ khôi phục tính riêng trên 92 đích Direct chấm âm và trên các đích âm sau lượt checklist đầu. Tỷ lệ dương giả tính trên toàn bộ 46 ảnh âm khó.

## Lệnh đã chạy

Từ thư mục gốc với hồ sơ Kaggle `qgiaaa` đã xác thực, chỉ chạy lệnh push khi muốn tạo phiên mới.

```powershell
$pilot = 'artifacts/kaggle/external-cir/checklist-rtx-v1'
.\.venv\Scripts\python.exe -B -X utf8 "$pilot/src/build_external_checklist.py"
.\.venv\Scripts\python.exe -B -X utf8 "$pilot/src/test_pilot.py" -v
kaggle -W kernels push -p "$pilot/external-cir-checklist-32b-rtx" --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Kết quả

Ba unit test đạt. Đã mô phỏng 100 truy vấn và ba vòng chấm trên notebook đóng gói. Số liệu Direct ở trên lấy từ lượt trước. Thời gian đo cho lượt mới là thời gian thực thi trên máy GPU gồm nạp model và các bước xử lý, tách khỏi thời gian chờ cấp máy.

<!-- pilot-result -->
TODO — Đối chiếu GPU, số tham số, thời gian, VRAM, tỷ lệ khôi phục và dương giả từ kết quả v1.
<!-- /pilot-result -->
