# Dữ liệu CIR bổ sung

## Tập train đã chốt ngày 15/12/2026

Đọc `data/cirr_augmented_multi/` để lấy bản dùng nhãn phát hành. Ngày 15/12 chốt tập ID và gallery. Ngày 17/12 đã thay [800 câu MERIT](merit-query-paraphrases.md) trong cả bản này và `data/cirr_distill/`, giữ nguyên số truy vấn và thứ tự ảnh tham chiếu. Xem [cách ghép](#merit-nhiều-ảnh-đúng-và-nhiều-âm-khó) và [nguồn, giấy phép](../report/README.md#dataset-ngoài-dùng-để-train-hoặc-fine-tune-dr-04).

| Nguồn | Truy vấn train | Ảnh gallery | Chỉ tham chiếu | Nhãn dương | Nhãn âm khó |
| --- | ---: | ---: | ---: | ---: | ---: |
| CIRR | 28.225 | 16.939 | 0 | 28.225 | 111.885 |
| FashionIQ và M-FashionIQ | 500 + 500 | 2.500 | 921 | 1.000 | 0 |
| MERIT | 1.891 | 7.578 | 2.957 | 3.635 | 5.873 |
| **Tổng** | **31.116** | **27.017** | **3.878** | **32.860** | **117.758** |

Hai cột nhãn đếm cặp truy vấn–ảnh. Hai cột ảnh đếm ID riêng biệt. MERIT có 1.861 truy vấn với hai ảnh tham chiếu và 30 truy vấn với ba ảnh. Bộ ghép xuất ba file.

- `corpus_train.json` chứa các ảnh có thể truy hồi. Đọc đường dẫn ảnh theo manifest vì thư mục nguồn có thể còn ảnh từ lần nhập trước.
- `queries_train.json` giữ văn bản, thứ tự ảnh tham chiếu, nhãn phát hành và ID đại diện sau gộp pixel. Loader đọc ảnh ngoài gallery từ `reference_paths`. Ảnh ngoài chưa có nhãn giữ trạng thái `unjudged`.
- `summary.json` ghi số lượng và các trường hợp trùng ảnh. Bộ ghép kiểm tra ID và pixel ảnh ngoài với dữ liệu đánh giá. CIRR gốc có 49 ảnh train trùng pixel với val hoặc test1, vẫn giữ ID theo split phát hành.

Để train head BGE với nhãn phát hành, thêm `--train-data-dir data/cirr_augmented_multi --save-path checkpoints/dag_cir_augmented.pt` vào [lệnh train](../../README.md#external-cir-data-import). Giữ `--data-dir data/CIRR` để chọn checkpoint trên CIRR val. Shared Qwen mặc định tắt head này.

## Bản distillation với nhãn Qwen 32B

Chạy `python scripts/export_cir_review.py` theo [ADR 0010](../decisions/0010-offline-label-distillation.md). Dùng `--train-data-dir data/cirr_distill --save-path checkpoints/dag_cir_distill.pt` cho bản đã nhận nhãn teacher. Bộ xuất kiểm tra nhãn teacher theo câu gốc và áp dụng các câu đã duyệt theo `query_id` cho bản train. Thứ tự ảnh tham chiếu phải khớp. Mỗi ID ảnh được tính một lần trong từng query.

| Nguồn | Query đã chấm / tổng | Qwen dương | Dương thêm | Tổng dương | Đích bị chấm âm giữ dương | Âm khó |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIRR | 2.280 / 28.225 | 7.211 | 5.689 | 33.914 | 327 | 112.524 |
| FashionIQ | 500 / 500 | 2.025 | 1.672 | 2.172 | 119 | 0 |
| M-FashionIQ | 500 / 500 | 226 | 181 | 681 | 314 | 0 |
| MERIT | 735 / 1.891 | 228 | 127 | 3.762 | 478 | 5.848 |
| **Tổng** | **4.015 / 31.116** | **9.690** | **7.669** | **40.529** | **1.238** | **118.372** |

CIRR train có [1.200 query đầu](cir-labeling-kaggle.md) với 9.600 cặp và [1.080 query khó](../experiments/2026-12-12-cirr-few-shot-checklist-retry-1080.md) với 9.085 cặp. Hai tập ID rời nhau. Các đợt chấm lại 444 và 270 query cập nhật phán quyết của đợt đầu. Hybrid v2 bổ sung 42 cặp thiếu phán quyết. [750 query val](../experiments/2026-12-13-cirr-val-hard-300.md) được giữ riêng cho đánh giá.

Trong `outputs/cir_review/`, mỗi thư mục nguồn có `queries.jsonl` và `labels.jsonl` nối bằng `query_id`. Tra `reference_ids` theo đúng thứ tự trong `images.jsonl`. **Ảnh chỉ tham chiếu** có `in_gallery=false`. Loader đọc ảnh đó từ `reference_paths` để hiểu yêu cầu, còn danh sách ứng viên tìm kiếm chỉ gồm ảnh trong `corpus_train.json`. Ví dụ, một ảnh giày dùng để chỉ màu có thể chỉ làm đầu vào. Nếu chính ảnh đó cũng là đáp án cho một query, nó phải có mặt trong gallery.

Bản distillation có **27.577 ảnh gallery** và **3.868 ảnh chỉ tham chiếu** (912 Fashion, 2.956 MERIT). Bổ sung 560 ID dương từ gallery train cũ, gồm 559 ảnh Fashion và một ảnh MERIT. Trong đó có 10 ảnh trước đây chỉ làm tham chiếu. Tất cả 550 cặp ngoài gallery và 211 cặp chờ rà của bản trước đều được nhận. Có 2.021 cặp dương Qwen đã nằm trong đích phát hành nên chỉ đếm một lần. MERIT giữ tám truy vấn có một đích phát hành cùng pixel với tham chiếu.

Không dùng Qwen để tạo âm khó. CIRR lấy `img_set.members` trừ tham chiếu và `multiple_positive`. Trong số này có **1.004 cặp** có rủi ro là âm giả, gồm 592 cặp với `target_soft = 0.5` và 412 cặp với `target_soft = 1.0`. MERIT giữ âm khó phát hành sau khi chuyển 25 cặp Qwen chấm dương sang `multiple_positive`. Hai bộ Fashion để trống âm khó.

`MERIT_queries.zip` chia riêng mẫu gốc, giày và tập nhiều đích. Khi chỉ sửa câu, dùng `text_to_rewrite`, giữ nguyên thứ tự và ý nghĩa của từng mã `[REF1]`, `[REF2]`, `[REF3]`. Nếu muốn gọi tên màu hay chi tiết cụ thể thay cho quan hệ với ảnh, cần xem ảnh tương ứng. Ghép câu đã sửa bằng `query_id`. Trong 1.891 dòng, 800 dòng đã có `rewritten_text`, còn 1.091 dòng trống.

## Bản đóng gói cho LoRA

Cùng tên thư mục `data/cirr_distill/` đã được dùng cho các lần ghép khác nhau. Bảng distillation phía trên mô tả bản xuất 31.116 truy vấn. Bản LoRA dùng gói có **31.245 truy vấn phân biệt** cho V5/V6. Gói này gồm CIRR, FashionIQ, M-FashionIQ, 1.847 truy vấn MERIT hai ảnh, 69 truy vấn CIRCO và 104 truy vấn LaSCo. Các lượt dùng lịch lấy mẫu riêng và V7 có thêm bước lọc nhãn. [Nguồn và lịch V5](2026-12-17-kaggle-reranker-lora.md#3-dữ-liệu-và-loss) · [Đối chiếu đầu vào V5/V6](../experiments/2026-12-18-reranker-lora-v6.md#dữ-liệu-thực-sự-đi-vào-adapter) · [Kiểm tra nhãn V7](2026-12-19-reranker-lora-v7.md#2-khóa-dữ-liệu-và-kiểm-tra-nguồn-nhãn)

Khi tái lập, dùng đúng manifest, lịch lấy mẫu và SHA-256 của gói được ghi trong log. Lệnh xuất bản distillation ở trên dựng bản 31.116 truy vấn.

## Các phiên bản trước

| Bản ghép | Truy vấn | Gallery | Chỉ tham chiếu | Mục đích |
| --- | ---: | ---: | ---: | --- |
| `data/cirr_augmented/` | 29.960 | 23.347 | 2.031 | [Kaggle 13–14/12](../experiments/2026-12-13-external-cir-import.md), 4.000 ảnh FashionIQ và 735 truy vấn MERIT |
| `artifacts/merit_multi/before_fashion_2500/` | 31.116 | 28.517 | 3.856 | Bản sao ba manifest sau mở rộng MERIT, trước giảm FashionIQ. Đường dẫn ảnh tương đối vẫn tính từ thư mục dữ liệu gốc. |

Index train ở `artifacts/kaggle/external-cir/embed-v1/indexes/train/` khớp bản 23.347 ảnh. So với bản đã chốt, index này thiếu 5.173 ID và chứa 1.503 ID đã rời gallery. Khi truy hồi trên bản hiện tại, dựng lại index bằng đúng backbone và manifest.

## Đánh giá bổ sung

| Tập | Truy vấn | Gallery | Nguồn nhãn |
| --- | ---: | ---: | --- |
| FashionIQ và M-FashionIQ val | 150 | 4.120 | 120 cặp gốc, thêm 30 câu MMT cho 30 cặp trong số đó |
| MERIT holdout | 80 | 284 | `test_*.json` của mẫu MERIT gốc |
| MERIT giày val | 30 | 68 | `val_*.json` của mẫu giày lấy từ MERIT test |

Ba tập này có **260 truy vấn**. Báo cáo kết quả riêng với CIRR val chính thức. Gallery đánh giá FashionIQ giữ 4.000 ảnh từ nguồn và 120 ảnh đích val, kể cả khi gallery train đã giảm còn 2.500. [Quy trình Qwen 2B và S1 + 8B ngày 14/12](../experiments/2026-12-14-external-cir.md) dùng 1.735 truy vấn train ngoài và ba tập đánh giá trên. Lượt đó chưa bao gồm 1.156 truy vấn MERIT bổ sung.

## FashionIQ và M-FashionIQ

`import_fashion_cir.py` chọn cặp tham chiếu và đích từ Dress, Shirt và Toptee. Train có lần lượt 334, 333 và 333 cặp, tổng cộng 500 câu gốc và 500 câu MMT. Mỗi cặp train dùng một câu. Val lấy 40 cặp mỗi nhóm, thêm câu MMT cho 10 cặp mỗi nhóm.

Với FashionIQ gốc ở cả train và val, script tách hai caption theo từ `and`, giữ lần xuất hiện đầu tiên của mỗi cụm rồi nối lại bằng ` and `. Khi so sánh, script bỏ qua hoa thường, khoảng trắng thừa, dấu câu ở hai đầu và `is` đầu cụm. Script giữ nguyên cụm đồng nghĩa khác cách viết và câu MMT. Mỗi truy vấn chỉ lưu câu được chọn trong `caption`. Khi ghép tập train, `caption` trở thành `modification_text`. Có thể tra lại cả hai caption gốc và câu MMT trong `sources/fashioniq/captions/` và `sources/m_fashioniq/` theo nhóm, split và cặp `candidate`, `target`.

`fashion/` chứa mẫu đầu vào cho `mine_fashion_cir_gallery.py`. BGE-VL-large mã hóa ảnh tham chiếu và câu sửa đổi với cửa sổ 77 token. Mỗi truy vấn lấy 30 ảnh khác pixel theo cosine trong cùng nhóm train sau khi loại ảnh tham chiếu. Bắt đầu với mọi ảnh đích, lần lượt lấy thêm ảnh theo thứ hạng đến khi đủ 4.000 ảnh. Kết quả dùng để ghép nằm trong `fashion_bge/`. File `shared_gallery.json` gộp 4.000 ảnh này và 120 ảnh đích val.

Lần làm sạch caption ngày 14/12/2026 giữ nguyên gallery và `top30_by_query.json` đã tạo từ hai caption nối trực tiếp bằng ` and `. Trong 500 truy vấn FashionIQ gốc ở train, 21 câu được loại cụm trùng và 32 câu được sửa khoảng trắng hoặc từ nối dư. Ở val, các số tương ứng là 7 và 6. Chạy lại bước chọn gallery bằng caption mới có thể thay đổi danh sách ảnh. Để so sánh trên cùng gallery, dùng trực tiếp `fashion_bge/` đã lưu. Chỉ cần tạo lại `fashion/` bằng `import_fashion_cir.py` nếu muốn chạy lại bước chọn gallery.

## MERIT

Chốt holdout 80 truy vấn trước khi chọn 600 truy vấn train gốc. Sau khi lọc trùng pixel với holdout, còn 585 truy vấn train. Gallery gồm các ảnh đúng và ảnh âm khó có trong mẫu. `gallery_positive_ids` và `gallery_hard_negative_ids` dùng ID đại diện sau gộp pixel. `positive_ids` và `hard_negative_ids` trong manifest nguồn giữ nhãn phát hành.

### Query giày từ MERIT

`import_merit_shoes.py` chọn theo nhóm của ảnh đích. Ảnh tham chiếu có thể thuộc nhóm khác. Script loại ID và ảnh trùng pixel với mẫu MERIT gốc và giữa hai split giày. `selection_plan.json` và `val/selection_plan.json` khóa hai mẫu.

Trong 735 truy vấn MERIT của bản gốc và giày, 731 có hai ảnh tham chiếu và 4 có ba ảnh. Truy vấn `merit:train:284` có ảnh đúng trùng một ảnh tham chiếu. Bản mở rộng có thêm 7 trường hợp này. Head nhận đủ ảnh và loại ảnh đúng khỏi thành phần loss đẩy xa tham chiếu. Sau khi bỏ ảnh tham chiếu khỏi nhãn âm, 626 trong 735 truy vấn cũ còn ảnh âm khó.

### MERIT nhiều ảnh đúng và nhiều âm khó

Sau khi tạo các nguồn gốc bên dưới, chạy hai lệnh sau để tạo bản mở rộng riêng. Giữ `data/cirr_augmented/` để tái lập các lượt Kaggle đã khóa theo số truy vấn và ảnh cũ.

```powershell
python scripts/import_merit_multi.py
python scripts/merge_external_cir_train.py --include-merit-multi
```

Truyền `--train-data-dir data/cirr_augmented_multi` khi train head. Cờ `--plan-only` của bước nhập cho phép kiểm tra `data/external_cir/merit_multi/selection_plan.json` trước khi tải. Chạy lại không có cờ để tiếp tục từ cache. Tệp `train_summary.json` ghi các truy vấn bị loại và các ID trùng pixel. Xem số liệu sau ghép trong `data/cirr_augmented_multi/summary.json`.

Với `--include-merit-multi`, bước ghép mặc định giữ 2.500 ảnh FashionIQ và M-FashionIQ. Script giữ tất cả ảnh đúng và âm khó, sau đó lấy luân phiên theo thứ hạng trong `top30_by_query.json` từ gallery đã lọc pixel. Hiện có 1.000 ảnh đúng và 1.500 ảnh chưa gán nhãn. Trong 1.500 ảnh rời gallery, 22 ảnh vẫn làm tham chiếu qua `reference_paths`. Để tái lập bản cũ có 4.000 ảnh FashionIQ, thêm `--fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000` vào lệnh ghép.

Nguồn bổ sung dùng `queries-test.json` công khai, giữ `original_split=test` và ID `merit:test:…` trong manifest train. Chỉ dùng 80 holdout và 30 giày val đã khóa để đánh giá MERIT. Không dùng toàn bộ MERIT test để báo kết quả độc lập cho mô hình học từ bản mở rộng.

1. Chọn mọi nhóm sản phẩm có ít nhất hai ID dương và hai ID âm khó khác nhau trong mỗi truy vấn. Loại truy vấn có bất kỳ ID nào chung với hai tập đánh giá, kể cả ảnh chỉ làm tham chiếu.
2. Nhóm theo thứ tự tham chiếu và nguyên văn chỉ dẫn. Giữ ID truy vấn nhỏ nhất khi hai tập nhãn giống nhau, bỏ cả nhóm nếu nhãn bất nhất.
3. So sánh SHA-256 của kích thước và pixel RGB sau chỉnh hướng EXIF. Loại ảnh chung với tập đánh giá. Bỏ truy vấn mất tham chiếu hoặc ảnh đúng, hoặc còn dưới hai ảnh đúng hay hai âm khó hợp lệ sau gộp. Ảnh âm trùng ảnh đúng hoặc tham chiếu của cùng truy vấn không được tính là âm.
4. Ghép ba nguồn MERIT theo pixel. Gallery lấy hợp tất cả ảnh đúng và âm khó hợp lệ của từng truy vấn, không giới hạn kích thước. Ảnh có thể đổi vai trò giữa các truy vấn. Ảnh chỉ dùng làm tham chiếu được đọc qua `reference_paths`. Ảnh chưa được chấm vẫn là `unjudged`.

Riêng phần MERIT mới có 1.156 truy vấn, 5.434 ảnh gallery và 1.956 ảnh chỉ làm tham chiếu. Sau gộp các nguồn, [bảng đầu trang](#tập-train-đã-chốt-ngày-15122026) đếm mỗi ID một lần.

Xem [kết quả lọc và chẩn đoán](../experiments/2026-12-15-merit-multi.md) để đối chiếu độ giống thị giác với các ảnh cùng loại chưa gán nhãn.

## Tái lập trong workspace

**Nếu đã có bộ ngày 17/12**, giữ ba tệp `train_queries.json` trong `data/external_cir/{merit,merit_shoes,merit_multi}/`, `data/external_cir/merit_rewrites.json` và `fashion_bge/` đã lưu. Chạy lại importer có thể ghi đè caption đã sửa. Chỉ cần xuất lại nhãn thì chạy `python scripts/export_cir_review.py` từ bản ghép hiện có với [đủ đầu vào teacher](../../README.md#offline-label-distillation).

**Khi dựng từ nguồn phát hành**, các lệnh dưới đây chuẩn bị bản cơ sở. Sau đó làm tiếp [bước ghép mở rộng](#merit-nhiều-ảnh-đúng-và-nhiều-âm-khó). Bộ ghép lấy trường `caption` từ manifest nguồn. Muốn tái lập đúng 800 câu ở bản ghép, dùng ba manifest đã sửa trước bước ghép. Bộ xuất distillation đọc thêm `merit_rewrites.json` nếu có và chỉ ghi bản train vào `data/cirr_distill/`. Nó không cập nhật ngược `data/cirr_augmented_multi/`.

Đặt `captions/cap.<nhóm>.<split>.json` và `image_splits/split.<nhóm>.<split>.json` của [FashionIQ](https://github.com/XiaoxiaoGuo/fashion-iq/tree/f71b16c3b09ef03b02c0fed160fa072fb3b8aa16) dưới `data/external_cir/sources/fashioniq/`, với nhóm `dress`, `shirt`, `toptee` và split `train`, `val`. Đặt `asin2url.<nhóm>.txt` từ [bảng URL chính thức](https://github.com/hongwang600/fashion-iq-metadata/tree/3bb39d7d9a024d92f1b0fd0929b38d73dff24a0a/image_url) cùng thư mục. Đặt sáu file `cap.<nhóm>.<split>.mmt.json` từ [M‑FashionIQ](https://huggingface.co/datasets/iLearn-Lab/ACL26-TEMA-MCIR-Data/tree/b5051d0e668d09a65ba6b29490fb72d81d43db0e/M-FashionIQ) dưới `data/external_cir/sources/m_fashioniq/`.

Đặt `queries-test.json` và `queries-train.json` từ [MERIT](https://huggingface.co/datasets/WeiChow/merit/tree/fd1c52c3ce3f1d53f7781afa64f350564cece6e8) dưới `data/external_cir/sources/merit/`. Lệnh quét các cột ID bằng HTTP Range rồi lấy ảnh theo ID từ trình xem chính thức của bản phát hành. Cache shard và cache ảnh cho phép chạy lại khi có lỗi mạng.

```powershell
$env:PYTHONIOENCODING = "utf-8"
python scripts/import_fashion_cir.py
python scripts/mine_fashion_cir_gallery.py --batch-size 48
python scripts/import_merit_cir.py
python scripts/import_merit_shoes.py
python scripts/merge_external_cir_train.py
```

Để tiếp tục tải MERIT từ `positions.json` và cache, dùng `python scripts/import_merit_cir.py --images-only all`. Khi chỉ cần kiểm tra mẫu, dùng `--plan-only`. Kiểm tra `excluded_queries` và `unavailable_ids` trong từng file tổng kết trước khi ghép.
