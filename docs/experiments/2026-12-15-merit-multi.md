# 2026-12-15 — Mở rộng gallery MERIT theo nhãn từng truy vấn

Codex chạy trên Windows tại commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Mục tiêu là kiểm tra số truy vấn thực dùng được và độ giống thị giác của ảnh âm khó sau khi lọc. Đây là bước chuẩn bị dữ liệu và chẩn đoán tập train, `valid_for_submission: false`. Không huấn luyện hay chọn checkpoint.

## Dữ liệu và lệnh

> Lệnh cuối dùng `scripts/check_merit_gallery.py` tại commit `e1a758c`. Script chẩn đoán và `gallery_check.json` đã được dọn. Các bước nhập và ghép dữ liệu không phụ thuộc bước này.

Dùng [MERIT bản fd1c52c](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8) và hai nhóm đánh giá đã khóa. SHA-256 của `queries-test.json` là `826fc143f318e0b15847361c0a2a612680d89ba546cd5da0bd373db3a6c529b8`. Dùng CPU để đọc Parquet và kiểm tra ảnh. Lượt đầu gọi trực tiếp `index` với 24 luồng và `download_assets` với 16 luồng trên danh sách ID đã lọc. Các lệnh sau dùng lại cache đó.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe scripts/import_merit_multi.py --plan-only
.\.venv\Scripts\python.exe -u scripts/import_merit_multi.py
.\.venv\Scripts\python.exe -u scripts/merge_external_cir_train.py --include-merit-multi --fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -u scripts/check_merit_gallery.py
```

## Kết quả lọc

Trong 1.327 truy vấn ban đầu, 113 truy vấn dùng chung ít nhất một trong 573 ID ảnh đánh giá, gồm 24 truy vấn trùng trực tiếp. Giữ 1129 và 6814 thay cho hai bản sao 3306 và 7799. Loại cả hai cặp nhãn mâu thuẫn 4382/7990 và 6566/8997. Còn 1.208 truy vấn với 3.072 nhãn dương và 3.828 âm khó. Có 391 ID đổi vai trò giữa các truy vấn. 1.181 truy vấn dùng hai tham chiếu và 27 dùng ba.

Trước kiểm tra ảnh, phần mới gồm 5.698 ID gallery và 2.054 ID chỉ tham chiếu. Theo nhãn phát hành, 261 ID đã có trong 2.495 ID gallery cũ và 63 ID cũ chuyển từ chỉ tham chiếu sang gallery. Tổng dự kiến là 7.932 ID gallery trên 11.005 ID. Đây là số đếm trước lọc, bao gồm cả những nhãn âm cũ bị loại khi kiểm tra pixel.

Tìm được đủ 7.752 vị trí trong 104 shard test sau 177,78 giây. Tổng thời gian lập chỉ mục và tải lượt đầu là 2.322,52 giây. Sau lỗi HTTP 422 khi tải theo lô, tải riêng từng ID đã khôi phục đủ 16 ảnh còn thiếu. Các biên bản nằm ở `data/external_cir/merit_multi/{selection_plan,positions,download_failures,train_summary}.json`.

Lượt tiếp tục mất 197,04 giây kể cả tải lại, giải mã và kiểm tra pixel. Ba ID trùng pixel với tập đánh giá. Bốn truy vấn mất tham chiếu hoặc ảnh đúng, 48 truy vấn khác còn dưới hai ảnh đúng hoặc hai âm khó hợp lệ sau gộp. Còn 1.156 truy vấn, trong đó 1.130 dùng hai tham chiếu và 26 dùng ba. Có 7 truy vấn mới có một ảnh đúng trùng pixel với tham chiếu. Giữ nhãn dương theo quy ước của tập cũ. Các ID nằm trong `queries_with_positive_also_a_reference` của `data/cirr_augmented_multi/summary.json`.

| Phạm vi | Truy vấn | Nhãn dương | Nhãn âm khó | Ảnh gallery | Chỉ tham chiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phần mới | 1.156 | 2.900 | 3.651 | 5.434 | 1.956 |
| MERIT hợp nhất | 1.891 | 3.635 | 5.873 | 7.578 | 2.957 |

Đếm nhãn theo cặp truy vấn và ảnh, còn cột gallery đếm ảnh duy nhất. Trong phần mới có 382 ảnh vừa dương vừa âm ở các truy vấn khác nhau. Lượt ghép đầu với CIRR và 4.000 ảnh FashionIQ có 31.116 truy vấn và 28.517 ảnh gallery. Lệnh trên chỉ định kích thước và thư mục riêng để tái lập lượt này với script hiện tại. Không đổi tập đánh giá. Mô hình học trên bản này chỉ được báo kết quả MERIT độc lập trên hai nhóm đã khóa, vì phần mới lấy từ test công khai.

**Bản chốt sau khi giảm FashionIQ.** Lệnh `python scripts/merge_external_cir_train.py --include-merit-multi` hiện tạo [bản 27.017 ảnh](../research/external-cir-import.md) trong `data/cirr_augmented_multi/`. Giữ nguyên 31.116 truy vấn, 32.860 nhãn dương và 117.758 nhãn âm khó. Trong 1.500 ảnh rời gallery, 22 ảnh vẫn làm tham chiếu, đưa tổng số ảnh chỉ tham chiếu lên 3.878.

So với 2.408 ảnh MERIT trước đây, có 5.173 ảnh gia nhập gallery, gồm 62 ảnh cũ từng chỉ làm tham chiếu. Ba ảnh cũ rời gallery vì không còn nhãn hợp lệ sau khi loại âm trùng tham chiếu. Mức tăng ròng là 5.170 ảnh. Nạp lại qua `CIRRDataset(..., split="train", for_training=True)` đã xác nhận đủ đường dẫn, mỗi truy vấn mới còn ít nhất hai ảnh đúng và hai âm khó phân biệt, gallery MERIT đúng bằng hợp nhãn sau lọc.

## Độ giống thị giác của ảnh âm khó

Dùng riêng encoder ảnh [BGE-VL-large](https://huggingface.co/BAAI/BGE-VL-large/tree/40fb48217f521df22a2a5bf15edd52ed1146ef05) từ `retriever` của `configs/p0_native_rerank.yaml`. Trường revision do model trả về là null. Đã đối chiếu `refs/main` và snapshot duy nhất trong cache offline với revision ở liên kết. Auditor đếm 427.616.513 tham số bằng PyTorch, MIT, `fallback_mode: false`. Mã hóa 5.434 ảnh mất 70,21 giây trên RTX 4050 Laptop, BF16, batch 48. Đây là chi phí offline. Kết quả lúc chạy được ghi vào `artifacts/merit_multi/gallery_check.json`.

Với từng cặp truy vấn và âm khó, lấy cosine lớn nhất giữa ảnh âm và các ảnh đúng của truy vấn. Tính cùng điểm cho từng ảnh chưa gán nhãn cùng loại sản phẩm trong phần gallery mới, loại các tham chiếu và mọi nhãn của truy vấn. Phân vị là tỷ lệ ảnh đối chiếu có điểm thấp hơn cộng nửa tỷ lệ bằng điểm. Ba cặp không còn ảnh đối chiếu cùng loại.

- Trong 3.648 cặp có thể đối chiếu, phân vị trung vị là 97,44%.
- 3.397 cặp (93,12%) vượt trung vị của nhóm đối chiếu tương ứng.
- 2.476 cặp (67,87%) đạt từ phân vị 90% trở lên.

## Nhận xét và bước tiếp theo

Nên giữ nguyên quy mô hiện tại cho lượt train đầu. Nhiều âm khó đã rất giống ảnh đúng trong cùng loại sản phẩm. Phép đo này không đọc câu mô tả và không xác minh lại nhãn. Chưa đo mAP hoặc Recall sau train. Để quyết định bổ sung tiếp, so sánh hai bản train trên cùng CIRR val và báo riêng hai holdout MERIT.
