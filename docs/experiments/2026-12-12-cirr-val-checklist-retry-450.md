# 2026-12-12 — Rà ứng viên CIRR val bằng Qwen 32B

- **Mục tiêu.** Đề xuất ảnh dương bổ sung để rà trước khi đo trên bộ nhãn mở rộng. Bộ nhãn chính thức dùng cho phép đo chuẩn.
- **Dữ liệu.** 450 query từ 450 `img_set`. Chấm 3.194 ứng viên 6+2 sau gộp ảnh trùng pixel và loại các nhóm ảnh trùng đích hoặc reference. Chấm thêm 450 `target_hard` để đối chứng, trong đó 50 ảnh nằm ngoài shortlist gốc. Tổng cộng 3.644 cặp. [Nguồn shortlist](2026-12-12-cirr-val-s1-rerank8b-450.md)
- **Cấu hình.** Commit `08d46b9c8dec3c8eaf74072e215f10d0e95eaa0a`, cây Git có thay đổi. Dùng Qwen3-VL-32B-Instruct BF16, Source-ID và Direct few-shot, rồi gọi checklist cho query có ảnh đích bị chấm âm. Mỗi ca checklist có một lượt đầu và tối đa hai retry. Giữ kích thước ảnh 672 px và tăng lên 896 px ở retry cuối. Đề xuất dương bổ sung vẫn chờ rà.
- **Môi trường.** Sáu notebook Kaggle private, Internet Off, yêu cầu RTX PRO 6000, timeout 16.200 giây mỗi notebook. Ba tài khoản Thắng, Phúc và Kim chạy hai notebook mỗi tài khoản. `train_eligible: false` và `valid_for_submission: false`.

## Lệnh đã chạy

```powershell
.\.venv\Scripts\python.exe -B kaggle/build_cir_val_candidate_review.py
kaggle -W kernels push -p "artifacts/kaggle/cirr-val-checklist-retry-32b-450/<shard>" --accelerator NvidiaRtxPro6000 --timeout 16200
```

## Kết quả

Sáu notebook v1 hoàn tất ngày 13/12, mỗi notebook xử lý 75 truy vấn. Đã kiểm tra CRC, checksum, cấu hình và danh sách cặp trong từng ZIP. Tệp đối chiếu cục bộ là `artifacts/kaggle/cirr-val-checklist-retry-32b-450/verified-results.json`.

Có 450 query và 3.644 cặp duy nhất. Qwen đề xuất 637 ảnh dương bổ sung trên 201 query. Các đề xuất đang chờ rà. Trong 232 ảnh đích bị chấm âm ban đầu, checklist chuyển 99 sang dương và 71 sang chưa rõ, còn 62 vẫn âm. Số ảnh đích được chấm dương tăng từ 218 lên 317 trên 450 query.

| Notebook | Đề xuất dương bổ sung | Ảnh đích dương trước → sau | Nạp Qwen 32B (giây) | Chạy (giây) | VRAM reserve đỉnh (GiB) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| [Thắng 01](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-checklist-retry-32b-thang-01/versions/1/log) | 95 | 31 → 52 | 583,37 | 7.848,23 | 70,92 |
| [Thắng 02](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-checklist-retry-32b-thang-02/versions/1/log) | 88 | 31 → 45 | 564,45 | 7.241,24 | 71,53 |
| [Phúc 01](https://www.kaggle.com/code/ducphuc16/cirr-val-checklist-retry-32b-phuc-01/versions/1/log) | 111 | 40 → 51 | 745,24 | 7.645,84 | 69,29 |
| [Phúc 02](https://www.kaggle.com/code/ducphuc16/cirr-val-checklist-retry-32b-phuc-02/versions/1/log) | 102 | 37 → 54 | 526,73 | 7.133,36 | 72,47 |
| [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-val-checklist-retry-32b-kim-01/versions/1/log) | 146 | 37 → 55 | 515,40 | 6.686,95 | 73,69 |
| [Kim 02](https://www.kaggle.com/code/thienkimtranvan/cirr-val-checklist-retry-32b-kim-02/versions/1/log) | 95 | 42 → 60 | 479,74 | 7.009,10 | 73,30 |

Sáu phiên dùng NVIDIA RTX PRO 6000 Blackwell Server Edition. Thời gian nạp lấy từ `qwen_load_seconds` trong manifest. Trung vị là 545,59 giây, trung bình 569,16 giây. Thời gian chạy lấy từ `elapsed_seconds` và không gồm thời gian chờ cấp GPU.

Xem [lô 300 truy vấn khó và gói dữ liệu 750 truy vấn](2026-12-13-cirr-val-hard-300.md#gói-dữ-liệu-github).
