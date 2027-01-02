# 13–15/12/2026 — FashionIQ, M-FashionIQ và MERIT

[Bản nhập ngày 13/12](#nhập-dữ-liệu) gồm 1.735 câu train và 260 câu đánh giá. [Qwen 32B](#rà-nhãn-bằng-qwen-32b) rà nhãn trên bản này. [Đợt mở rộng MERIT](#mở-rộng-merit) thêm 1.156 câu sau đó, giữ riêng 110 câu đánh giá.

## Nhập dữ liệu

Ngày 13/12, nhóm chuẩn bị ba bộ dữ liệu nghiên cứu trên Windows tại `d8006813655ab67f092657974873500736d77caf` có thay đổi, `valid_for_submission: false`. [Nguồn, manifest và cách ghép với CIRR](../research/external-cir-import.md)

### FashionIQ và M-FashionIQ

Giữ 1.000 đích cho 1.000 câu train, loại ảnh val rồi tìm thêm ứng viên gần theo nhóm. `retriever` trong `configs/p0_native_rerank.yaml` dùng [BGE-VL-large](https://huggingface.co/BAAI/BGE-VL-large/tree/40fb48217f521df22a2a5bf15edd52ed1146ef05) (MIT, 427.616.513 tham số theo PyTorch) để mã hóa chung ảnh và câu sửa đổi, BF16 trên RTX 4050 Laptop.

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe -u scripts/mine_fashion_cir_gallery.py --batch-size 48
```

Trong 44.618 ID train đủ điều kiện, 44.237 có URL và 1.481 URL trả HTTP 404. Đã mã hóa 42.756 ảnh và kiểm tra 1.000 danh sách Top 30. Ảnh đích có mặt tự nhiên trong Top 30 ở 213/500 truy vấn gốc và 141/500 truy vấn MMT. Gallery train cuối có 4.000 ảnh, gallery đánh giá có 4.120 ảnh. Tổng cộng 5.139 file gồm cả ảnh tham chiếu.

Lượt tiếp tục dùng lại 6.615 vector từ 13 lô, chạy 462,63 giây. Đọc cache, tải và mã hóa ảnh chiếm 425,85 giây. VRAM cấp phát đỉnh là 1.232,22 MiB. Xem `data/external_cir/fashion_bge/{run_config,summary}.json`. Đây là chi phí chuẩn bị gallery.

### MERIT gốc

Dùng CPU và [bản phát hành MERIT](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8). Mẫu ban đầu gồm 600 truy vấn train và 80 truy vấn holdout. Các ID của holdout bị loại trước khi chọn train.

```powershell
.\.venv\Scripts\python.exe -u scripts/import_merit_cir.py --images-only train --workers 12
```

Sáu ID gặp HTTP 422 khi đọc theo lô. Gọi `fetch_assets` từng ID theo `positions.json` khôi phục đủ ảnh. Lượt xuất lại từ cache mất 12,00 giây. Có 25 ID train trùng pixel với holdout nên loại 15 truy vấn có tham chiếu hoặc ảnh đúng bị trùng. Còn 585 truy vấn và 1.901 ảnh gallery train sau gộp 1.969 ID. Có 1.011 ảnh tham chiếu duy nhất, gồm 839 ảnh chỉ dùng làm tham chiếu. Holdout giữ 80 truy vấn, 167 ID ảnh đúng và 284 ảnh gallery.

### MERIT giày

Cùng revision MERIT, chọn theo nhóm ảnh đích. Val dùng split test của bản phát hành. Trên CPU, lượt điền cache val dùng 16 luồng quét Parquet và 8 luồng lấy ảnh.

```powershell
.\.venv\Scripts\python.exe -u scripts/import_merit_shoes.py --workers 12 --index-workers 24
```

| Split | Mẫu xét | Đủ điều kiện | Truy vấn giữ lại | ID ảnh đúng | Ảnh tham chiếu | Chỉ tham chiếu | Gallery trước → sau gộp | File ảnh |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 180 | 179 | 150 | 150 | 301 | 293 | 517 → 507 | 800 |
| Val | 40 | 37 | 30 | 39 | 60 | 60 | 68 → 68 | 128 |

Đã tải đủ 974 ID train và 180 ID val. Train mất 1.177,11 giây kể cả chờ HTTP 429. Xuất lại train và val từ cache mất 7,68 và 0,90 giây, giữ nguyên SHA-256 mẫu đã khóa. Xem `run_config.json` và `val/run_config.json` trong `data/external_cir/merit_shoes/`.

Hai ID âm train trùng pixel với ảnh đúng của cùng truy vấn nên ID đại diện giữ nhãn dương. Đã đối chiếu hash pixel và ID giữa các split MERIT sau lọc, không còn ảnh chung. Các manifest MERIT gốc giữ nguyên checksum.

## Rà nhãn bằng Qwen 32B

Ngày 14–15/12, Qwen 32B xác nhận tối đa **614/2.090 cặp đích (29,38%)** sau hai lượt chấm lại. Khi tạo dữ liệu train, nhóm giữ nhãn gốc và lọc riêng các đề xuất theo [ADR 0010](../decisions/0010-offline-label-distillation.md).

### Tạo danh sách ứng viên

Ngày 14/12, gallery train có 23.347 ảnh. Nhóm rà 1.735 câu train và 260 câu đánh giá trước khi bổ sung MERIT.

- Qwen3-VL-Embedding-2B mã hóa thêm 6.408 ảnh train và 472 ảnh đánh giá cho index Qwen. [Manifest](../../artifacts/kaggle/external-cir/embed-v1/external_qwen/manifest.json)
- BGE-VL-MLLM-S1 tìm ứng viên sau khi loại ảnh tham chiếu. Qwen3-VL-Reranker-8B xếp lại 39.900 cặp. Mỗi truy vấn lấy [6 ảnh theo 8B và 2 ảnh còn lại theo S1](../decisions/0005-cirr-s1-offline-review.md). [Kết quả truy hồi](../../artifacts/kaggle/external-cir/mine-v1/verified.json)
- Nhóm bổ sung 927 đích còn thiếu vào 15.960 cặp đã chọn. Tổng cộng có 2.090 cặp dương, 450 âm khó và 14.347 cặp chưa có nhãn. Một truy vấn có thể có nhiều đích.

### Đối chiếu ba cách chấm

Qwen3-VL-32B-Instruct không thấy nhãn gốc. Bảng đo mức đồng thuận với ảnh đích công bố (GT) trên các cặp đã chọn, trước khi khôi phục nhãn gốc.

| Phương pháp | Đích được chấm dương | Đích bị chấm âm | Đích chưa rõ | Âm khó bị chấm dương |
| --- | ---: | ---: | ---: | ---: |
| Direct few-shot | 520 (24,88%) | 1.570 | 0 | 68/450 |
| Source-ID v1 | 356 (17,03%) | 687 | 1.047 | 12/450 |
| Checklist Retry v2 | 614 (29,38%) | 1.091 | 385 | 27/450 |

#### Direct few-shot

Model chấm trực tiếp từng cặp ở 672 px. Với 667 phản hồi chưa rõ hoặc sai định dạng, bộ đọc dùng xác suất A/B để chọn một trong hai nhãn. Vì vậy, cả 16.887 cặp đều có phán quyết dương hoặc âm. [Kết quả 7 phiên](../../artifacts/kaggle/external-cir/judge32-v1/verified.json)

#### Source-ID v1

Model đối chiếu từng điều kiện với ảnh tham chiếu và ảnh ứng viên. Chỉ 9.575/16.887 phản hồi Source-ID hợp lệ. MERIT thường có thẻ tham chiếu thừa, còn M-FashionIQ thường thiếu bằng chứng cho các điều kiện có nhiều lựa chọn. Nhóm loại kết quả Direct cũ của 66 truy vấn FashionIQ đã đổi mô tả. Sau khi rà, model đề xuất thêm 1.072 nhãn dương và 151 âm khó. [Kế hoạch và mã băm](../../artifacts/kaggle/external-cir/source32-v1/plan.json)

#### Checklist Retry v2

Nhóm sửa cách đọc trường tham chiếu thừa ở điều kiện MERIT độc lập rồi chọn lại các cặp cần rà dựa trên lỗi phản hồi và bất đồng với nhãn gốc. Cả bảy phiên đã được xác minh ngày 15/12. [Kế hoạch](../../artifacts/kaggle/external-cir/source32-retry-v2/plan.json) · [Thống kê](../../artifacts/kaggle/external-cir/merit-color-cpu-v3/merit-color-cpu-v3-08db15a9f4/v2-stats.json)

| Phán quyết | v1 | CPU trước retry | Sau 672 px | Sau 896 px |
| --- | ---: | ---: | ---: | ---: |
| GT dương / 2.090 | 356 | 429 | 609 | 614 |
| GT âm / 2.090 | 687 | 879 | 1.080 | 1.091 |
| Âm khó chấm âm / 450 | 89 | 223 | 343 | 356 |
| Âm khó chấm dương / 450 | 12 | 40 | 26 | 27 |

Lượt 896 px chỉ xác nhận thêm 5 đích, đều thuộc MERIT, và chấm dương nhầm thêm 1 âm khó. Trong 687 đích bị chấm âm ở v1, chỉ 128 chuyển sang dương. Vì vậy, không thể coi mọi phán quyết âm là nhãn âm đáng tin cậy.

### Lệnh rà nhãn

Lượt gốc dùng commit `d800681` có thay đổi cục bộ, RTX PRO 6000, BF16, tắt Internet. S1, 8B và 32B vượt ngân sách 4B, chỉ dùng ngoại tuyến. Các bản xuất giữ `train_eligible: false`, `valid_for_submission: false` và `fallback_mode: false`. Không dùng PinPoint.

Dùng mã `2c6b361`, [dữ liệu đúng phiên](../research/external-cir-import.md), cache S1 v4 và index CIRR train của Qwen. Cần đóng gói lại ZIP ảnh đã dọn, đối chiếu SHA-256 và chờ từng phiên Kaggle hoàn tất trước khi thu kết quả.

```powershell
# Gallery và truy hồi
python kaggle/build_external_cir.py --stage
python kaggle/build_external_cir.py --job embed
python kaggle/build_external_cir.py --job mine
python kaggle/collect_external_cir.py embed 1
python kaggle/collect_external_cir.py mine 1

# Direct few-shot
python -c "import sys; sys.path.insert(0, 'kaggle'); from build_external_judge import build; build()"

# Source-ID v1
python kaggle/build_external_source.py stage
python kaggle/external_source_ops.py prepare
python kaggle/external_source_ops.py collect

# Checklist Retry v2
python kaggle/external_source_retry.py build
python kaggle/external_source_retry.py verify
```

## Mở rộng MERIT

Ngày 15/12, nhóm lọc dữ liệu và đo độ giống thị giác trên Windows tại `d8006813655ab67f092657974873500736d77caf` có thay đổi. Lượt này không train hay chọn checkpoint, `valid_for_submission: false`.

### Dữ liệu và lệnh

> Đã dọn `scripts/check_merit_gallery.py` và `gallery_check.json`. Chỉ lệnh cuối cần script tại `e1a758c`.

Dùng [MERIT bản fd1c52c](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8), SHA-256 của `queries-test.json` là `826fc143f318e0b15847361c0a2a612680d89ba546cd5da0bd373db3a6c529b8`. CPU đọc Parquet và kiểm tra ảnh. Lượt đầu gọi `index` với 24 luồng, `download_assets` với 16 luồng trên ID đã lọc. Các lệnh dưới dùng lại cache.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe scripts/import_merit_multi.py --plan-only
.\.venv\Scripts\python.exe -u scripts/import_merit_multi.py
.\.venv\Scripts\python.exe -u scripts/merge_external_cir_train.py --include-merit-multi --fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000
$env:HF_HUB_OFFLINE = '1'
.\.venv\Scripts\python.exe -u scripts/check_merit_gallery.py
```

### Kết quả lọc

Từ 1.327 câu, loại 113 câu chung ID ảnh với tập đánh giá, 2 bản sao và 4 câu mâu thuẫn nhãn. Sau khi gộp ảnh trùng pixel, 4 câu mất tham chiếu hoặc đích và 48 câu còn dưới hai đích hoặc hai âm khó. **Giữ 1.156 câu mới**, trong đó 26 câu dùng ba ảnh tham chiếu.

Có 7 truy vấn mới có ảnh đúng trùng pixel với ảnh tham chiếu. Nhóm giữ nhãn dương theo quy ước cũ và ghi ID trong `queries_with_positive_also_a_reference` của `data/cirr_augmented_multi/summary.json`. Kế hoạch lọc và biên bản tải nằm ở `data/external_cir/merit_multi/`.

| Phạm vi | Truy vấn | Nhãn dương | Nhãn âm khó | Ảnh gallery | Chỉ tham chiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Phần mới | 1.156 | 2.900 | 3.651 | 5.434 | 1.956 |
| MERIT hợp nhất | 1.891 | 3.635 | 5.873 | 7.578 | 2.957 |

Nhãn đếm theo cặp, gallery đếm ảnh duy nhất. Trong phần mới, 382 ảnh mang nhãn dương ở câu này và nhãn âm ở câu khác. Lượt ghép với CIRR và 4.000 ảnh FashionIQ có 31.116 câu và 28.517 ảnh gallery. Lệnh trên dùng thư mục riêng để tái lập lượt này.

**Giới hạn đánh giá.** Phần thêm lấy từ test công khai. Với mô hình học trên bản này, chỉ báo cáo MERIT độc lập trên hai nhóm đã khóa gồm 110 câu.

Sau khi giảm FashionIQ, `python scripts/merge_external_cir_train.py --include-merit-multi` tạo [bản 27.017 ảnh](../research/external-cir-import.md) trong `data/cirr_augmented_multi/`, giữ 31.116 câu, 32.860 nhãn dương và 117.758 âm khó. Trong 1.500 ảnh rời gallery, 22 ảnh vẫn làm tham chiếu, nâng tổng ảnh chỉ tham chiếu lên 3.878.

Từ 2.408 ảnh MERIT, thêm 5.173 ảnh (62 ảnh từng chỉ làm tham chiếu), bỏ 3 ảnh hết nhãn hợp lệ sau khi loại âm trùng tham chiếu, tăng ròng 5.170 ảnh. `CIRRDataset(..., split="train", for_training=True)` xác nhận đủ đường dẫn, mỗi câu mới có ít nhất hai đích và hai âm khó phân biệt, gallery MERIT bằng hợp nhãn sau lọc.

### Độ giống thị giác của ảnh âm khó

Dùng riêng encoder ảnh BGE-VL-large của `configs/p0_native_rerank.yaml` như lượt FashionIQ. Model trả revision null, nhóm đối chiếu `refs/main` và snapshot duy nhất trong cache với [revision đã dùng](https://huggingface.co/BAAI/BGE-VL-large/tree/40fb48217f521df22a2a5bf15edd52ed1146ef05). Auditor đếm 427.616.513 tham số bằng PyTorch, MIT, `fallback_mode: false`. Mã hóa 5.434 ảnh ngoại tuyến mất 70,21 giây trên RTX 4050 Laptop, BF16, batch 48. Kết quả ghi ở `artifacts/merit_multi/gallery_check.json` lúc chạy.

Với mỗi âm khó, lấy cosine lớn nhất so với các đích của câu. Tính tương tự cho ảnh cùng loại sản phẩm chưa gán nhãn trong gallery mới, loại tham chiếu và ảnh có nhãn của câu. Phân vị bằng tỷ lệ ảnh có điểm thấp hơn cộng nửa tỷ lệ đồng điểm. Ba cặp thiếu ảnh đối chiếu.

- Trong 3.648 cặp có thể đối chiếu, phân vị trung vị là 97,44%.
- 3.397 cặp (93,12%) vượt trung vị của nhóm đối chiếu tương ứng.
- 2.476 cặp (67,87%) đạt từ phân vị 90% trở lên.

Chỉ đo độ giống ảnh. Chưa xét câu mô tả, xác minh lại nhãn hay đo mAP và Recall sau train.
