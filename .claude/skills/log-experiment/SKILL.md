---
name: log-experiment
description: Ghi một lần chạy train, retrieval hoặc ablation thành một file có ngày trong docs/experiments/ theo mẫu của nhóm. Dùng sau khi chạy thí nghiệm hoặc khi người dùng muốn lưu kết quả.
argument-hint: "[short-slug]"
---

Ghi một thí nghiệm vào `docs/experiments/`.

1. Copy `docs/experiments/_template.md` thành `docs/experiments/YYYY-MM-DD-<slug>.md`. Dùng ngày hôm nay và `$ARGUMENTS` làm slug. Nếu không có tham số, tự đặt slug kebab-case 2–4 từ dựa trên lần chạy.
2. Điền mọi trường **chỉ từ artifact thật**:
   - commit: `git rev-parse --short HEAD`, kèm cây có bẩn không (`git status --porcelain`);
   - file config và các giá trị bị ghi đè;
   - đúng lệnh đã chạy;
   - metric từ output của lần chạy (`pipeline_diagnostics.json`, bảng metric in ra). Không bịa hay làm tròn những con số bạn không thấy;
   - `model_mode` trong diagnostics. Nếu `valid_for_submission` là `false`, ghi rõ **FALLBACK, không được dùng trong báo cáo**.
3. Trường nào không điền được thì để `TODO`, và liệt kê chúng cho người dùng.
4. Thêm một dòng vào bảng chỉ mục trong `docs/experiments/README.md`.
