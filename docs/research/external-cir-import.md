# Dữ liệu CIR bổ sung

## Tập train đã chốt ngày 15/12/2026

Đọc `data/cirr_augmented_multi/` để lấy bản dùng nhãn phát hành. Ngày 15/12 chốt tập ID và gallery. Ngày 17/12 đã thay [800 câu MERIT](#viết-lại-truy-vấn-merit) trong cả bản này và `data/cirr_distill/`, giữ nguyên số truy vấn và thứ tự ảnh tham chiếu. Xem [cách ghép](#merit-nhiều-ảnh-đúng-và-nhiều-âm-khó) và [nguồn, giấy phép](../report/README.md#dataset-ngoài-dùng-để-train-hoặc-fine-tune-dr-04).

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

Bản distillation dưới đây ghép nhãn dương cuối do Qwen3-VL-32B-Instruct chấm ngoại tuyến với ảnh đích phát hành. Nguồn nhãn âm của bản này là quy tắc của từng dataset trong ADR 0010. Tập train chung về sau dùng thêm nhãn âm 32B và nhãn từ các lượt rà. [Quy tắc bản distillation](../decisions/0010-offline-label-distillation.md) · [Lần gộp V11-C](../decisions/0031-one-train-set.md#nhãn-qwen-32b)

Chạy `python scripts/export_cir_review.py` theo [ADR 0010](../decisions/0010-offline-label-distillation.md). Dùng `--train-data-dir data/cirr_distill --save-path checkpoints/dag_cir_distill.pt` cho bản đã nhận nhãn teacher. Bộ xuất kiểm tra nhãn teacher theo câu gốc và áp dụng các câu đã duyệt theo `query_id` cho bản train. Thứ tự ảnh tham chiếu phải khớp. Mỗi ID ảnh được tính một lần trong từng query.

| Nguồn | Query đã chấm / tổng | Qwen dương | Dương thêm | Tổng dương | Đích bị chấm âm giữ dương | Âm khó |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIRR | 2.280 / 28.225 | 7.211 | 5.689 | 33.914 | 327 | 112.524 |
| FashionIQ | 500 / 500 | 2.025 | 1.672 | 2.172 | 119 | 0 |
| M-FashionIQ | 500 / 500 | 226 | 181 | 681 | 314 | 0 |
| MERIT | 735 / 1.891 | 228 | 127 | 3.762 | 478 | 5.848 |
| **Tổng** | **4.015 / 31.116** | **9.690** | **7.669** | **40.529** | **1.238** | **118.372** |

CIRR train có [1.200 query đầu](cir-labeling-kaggle.md) với 9.600 cặp và [1.080 query khó](../experiments/2026-12-12-cirr-train-label-review.md#kiểm-tra-trên-1080-truy-vấn-khó) với 9.085 cặp. Hai tập ID rời nhau. Các đợt chấm lại 444 và 270 query cập nhật phán quyết của đợt đầu. Hybrid v2 bổ sung 42 cặp thiếu phán quyết. [750 query val](../experiments/2026-12-13-cirr-val-hard-300.md) được giữ riêng cho đánh giá.

Trong `outputs/cir_review/`, mỗi thư mục nguồn có `queries.jsonl` và `labels.jsonl` nối bằng `query_id`. Tra `reference_ids` theo đúng thứ tự trong `images.jsonl`. **Ảnh chỉ tham chiếu** có `in_gallery=false`. Loader đọc ảnh đó từ `reference_paths` để hiểu yêu cầu, còn danh sách ứng viên tìm kiếm chỉ gồm ảnh trong `corpus_train.json`. Ví dụ, một ảnh giày dùng để chỉ màu có thể chỉ làm đầu vào. Nếu chính ảnh đó cũng là đáp án cho một query, nó phải có mặt trong gallery.

Bản distillation có **27.577 ảnh gallery** và **3.868 ảnh chỉ tham chiếu** (912 Fashion, 2.956 MERIT). Bổ sung 560 ID dương từ gallery train cũ, gồm 559 ảnh Fashion và một ảnh MERIT. Trong đó có 10 ảnh trước đây chỉ làm tham chiếu. Tất cả 550 cặp ngoài gallery và 211 cặp chờ rà của bản trước đều được nhận. Có 2.021 cặp dương Qwen đã nằm trong đích phát hành nên chỉ đếm một lần. MERIT giữ tám truy vấn có một đích phát hành cùng pixel với tham chiếu.

Ở bước này, `make_labels` lấy âm khó từ dữ liệu phát hành. CIRR lấy `img_set.members` trừ tham chiếu và `multiple_positive`. Trong số này có **1.004 cặp** có rủi ro là âm giả, gồm 592 cặp với `target_soft = 0.5` và 412 cặp với `target_soft = 1.0`. MERIT giữ âm khó phát hành sau khi chuyển 25 cặp Qwen chấm dương sang `multiple_positive`. Hai bộ Fashion để trống âm khó.

`MERIT_queries.zip` chia riêng mẫu gốc, giày và tập nhiều đích. Khi chỉ sửa câu, dùng `text_to_rewrite`, giữ nguyên thứ tự và ý nghĩa của từng mã `[REF1]`, `[REF2]`, `[REF3]`. Nếu muốn gọi tên màu hay chi tiết cụ thể thay cho quan hệ với ảnh, cần xem ảnh tương ứng. Ghép câu đã sửa bằng `query_id`. Trong 1.891 dòng, 800 dòng đã có `rewritten_text`, còn 1.091 dòng trống.

## Bản đóng gói cho LoRA

Cùng tên thư mục `data/cirr_distill/` đã được dùng cho các lần ghép khác nhau. Bảng distillation phía trên mô tả bản xuất 31.116 truy vấn. Bản LoRA dùng gói có **31.245 truy vấn phân biệt** cho V5/V6. Gói này gồm CIRR, FashionIQ, M-FashionIQ, 1.847 truy vấn MERIT hai ảnh, 69 truy vấn CIRCO và 104 truy vấn LaSCo. Các lượt dùng lịch lấy mẫu riêng và V7 có thêm bước lọc nhãn. Nguồn và lịch V5 · Đối chiếu đầu vào V5/V6 · [Kiểm tra nhãn V7](../experiments/2026-12-19-reranker-lora-v7.md#khóa-dữ-liệu-và-kiểm-tra-nguồn-nhãn)

Khi tái lập, dùng đúng manifest, lịch lấy mẫu và SHA-256 của gói được ghi trong log. Lệnh xuất bản distillation ở trên dựng bản 31.116 truy vấn.

### Bản train đã lọc theo Visual500 val mở rộng

Bản cục bộ `data/cirr_distill_visual500_train/` có **30.985 truy vấn** và dùng chung corpus 28.562 ảnh với snapshot LoRA gốc. Danh sách loại có 260 ID xuất hiện trong Visual500 val mở rộng, gồm 120 FashionIQ, 30 M-FashionIQ và 110 MERIT. Cả ba file `sampling/epoch_*.jsonl` đã bỏ 901 lượt chứa các ID đó. `sampling/summary.json` khóa SHA-256 của manifest mới. Phạm vi đối chiếu là ID truy vấn.

| Điểm chạy | Manifest và lịch áp dụng |
| --- | --- |
| Tiền kiểm tra dữ liệu train cục bộ | Đọc cả `queries_train.json` và `corpus_train.json` từ `data/cirr_distill_visual500_train/`. Khi dùng lịch LoRA đã lọc, lấy cả ba epoch và summary cùng thư mục `sampling/` của bản này. |
| Tái lập LoRA V5/V6 | Các config đã lưu khóa SHA-256 của manifest 31.245 truy vấn và các bộ đếm của lịch gốc. Loader dùng cặp dữ liệu và config đúng phiên. |
| Tái lập LoRA V7 hoặc tiếp tục checkpoint V7 | Notebook khóa gói nền cũ, checksum của manifest và nhãn đi kèm của V7. Việc chuyển sang bản 30.985 truy vấn cho một lượt LoRA mới cần cấu hình và kế hoạch huấn luyện được tạo theo bản đó. |

Bản lọc và gói manifest bổ sung hiện lưu cục bộ. `cir-reranker-lora-data` trên Kaggle là snapshot dùng để tái lập các lượt đã ghi.

### Nơi đọc dữ liệu chung

Từ 26/12/2026, `data/cir/` là nơi đọc dữ liệu train và val: `train/` (36.221 câu, nguồn train duy nhất từ 28/12/2026, xem [ADR 0031](../decisions/0031-one-train-set.md)), `val/` (1.403 câu) và kho ảnh chung `photos/`. Tập val gồm 1.212 câu cũ, 91 câu CIRCO và 100 câu LaSCo train giữ riêng từ ngày 27/12/2026. 100 câu này lấy ngẫu nhiên (seed 42) trong 5.000 câu do WeMM chọn, có điểm 8B của ảnh đích từ 0,08, và ảnh không xuất hiện ở câu nào khác. Danh sách và luật chọn nằm trong `val/source_summary.json`. Khi train phải bỏ 100 câu này và gỡ ảnh của chúng khỏi mọi danh sách ứng viên. Tập val hiện tại đã chứa đủ 1.303 truy vấn và 62.334 bản ghi gallery của bản trước. Ảnh là hard link tới các thư mục gốc, nên sửa nội dung một ảnh ở nơi này sẽ đổi cả nơi kia. Các bản `cirr_distill_visual500_train`, `…_oacirr_query_aware_train`, `…_fashioniq500_train`, `…_fashioniq_plus500_train`, `external_train` và `embed_train_v1` đã bỏ ngày 26/12/2026 vì mọi câu đều có trong `data/cir/`. Lịch lấy mẫu của các bản cũ nằm ở `artifacts/old_train_sampling/`. Bảng dưới đây ghi cả các bản đã bỏ.

### Script dựng từng bản ghép

`outputs/` và `artifacts/` không có trong Git, nên cần giữ các script ở đó trên máy.

| Bản trong `data/` | Script dựng |
| --- | --- |
| `cirr_augmented/`, `cirr_augmented_multi/` | `scripts/merge_external_cir_train.py` |
| `cirr_distill/` (bản 31.116 truy vấn) | `scripts/export_cir_review.py` |
| `cirr_distill_visual500_train/` | `artifacts/kaggle/visual500-train-filter/build_filter.py` |
| `cirr_distill_visual500_oacirr_query_aware_train/` | `scripts/review_oacirr_fashion_queries.py` |
| `cirr_distill_visual500_oacirr_fashioniq500_train/` | `scripts/prepare_fashioniq_train.py` |
| `cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train/` | Không còn script. `summary.json` ghi SHA-256 của các file đầu vào. |
| `external_cir/fashioniq_train_500_addition/`, `cirr_distill_visual500_oacirr_fashioniq_plus500_train/` | `outputs/fashioniq_expansion_work/publish.py` và các script cùng thư mục |
| `cir_split_1212_val/` | `scripts/merge_icir_visual500_val.py` |
| `cir_split_1060_val/`, `cir_proxy_val/`, `cir_proxy_val_1200_cirr700/` | Các tập đánh giá cũ có 1.060 hoặc 1.200 câu. Tập hiện hành nằm tại `data/cir/val/`. |

## Các phiên bản trước

| Bản ghép | Truy vấn | Gallery | Chỉ tham chiếu | Mục đích |
| --- | ---: | ---: | ---: | --- |
| `data/cirr_augmented/` | 29.960 | 23.347 | 2.031 | [Kaggle 13–14/12](../experiments/2026-12-14-external-cir.md#nhập-dữ-liệu), 4.000 ảnh FashionIQ và 735 truy vấn MERIT |
| `artifacts/merit_multi/before_fashion_2500/` | 31.116 | 28.517 | 3.856 | Bản sao ba manifest sau mở rộng MERIT, trước giảm FashionIQ. Đường dẫn ảnh tương đối vẫn tính từ thư mục dữ liệu gốc. |

Index train ở `artifacts/kaggle/external-cir/embed-v1/indexes/train/` khớp bản 23.347 ảnh. So với bản đã chốt, index này thiếu 5.173 ID và chứa 1.503 ID đã rời gallery. Khi truy hồi trên bản hiện tại, dựng lại index bằng đúng backbone và manifest.

## Đánh giá bổ sung

| Tập | Truy vấn | Gallery | Nguồn nhãn |
| --- | ---: | ---: | --- |
| FashionIQ và M-FashionIQ val | 150 | 4.120 | 120 cặp gốc, thêm 30 câu MMT cho 30 cặp trong số đó |
| MERIT holdout | 80 | 284 | `test_*.json` của mẫu MERIT gốc |
| MERIT giày val | 30 | 68 | `val_*.json` của mẫu giày lấy từ MERIT test |

Ba tập này có **260 truy vấn**. Báo cáo kết quả riêng với CIRR val chính thức. Gallery đánh giá FashionIQ giữ 4.000 ảnh từ nguồn và 120 ảnh đích val, kể cả khi gallery train đã giảm còn 2.500. [Quy trình Qwen 2B và S1 + 8B ngày 14/12](../experiments/2026-12-14-external-cir.md) dùng 1.735 truy vấn train ngoài và ba tập đánh giá trên. Lượt đó chưa bao gồm 1.156 truy vấn MERIT bổ sung.

### i-CIR trong Visual500 val

Bảng nhóm cung cấp dùng ba nhóm đầu cho bản mở rộng. Cột giữa được giữ theo bảng gốc, chưa có tên cột để đối chiếu. Hai cột truy vấn ghép và ảnh gallery gốc khớp thống kê theo đối tượng trong trình duyệt i-CIR. [Trình duyệt dữ liệu chính thức](https://vrg.fel.cvut.cz/icir/browser/)

| Nhóm | Truy vấn ghép | Cột giữa của bảng gốc | Ảnh gallery gốc |
| --- | ---: | ---: | ---: |
| Đồ nội thất | 59 | 54 | 38.960 |
| Đồ trang trí | 50 | 50 | 46.174 |
| Nghệ thuật | 43 | 18 | 15.863 |
| **Tổng ba nhóm ưu tiên** | **152** | **122** | **100.997** |
| Đồ uống và đồ ăn nhẹ | 67 | 61 | 18.299 |

~~~powershell
python scripts/import_icir_eval.py
python scripts/merge_icir_visual500_val.py
~~~

Bản mẫu nhập đủ **152 truy vấn** thuộc 24 đối tượng. Gallery bổ sung đúng **1.000 ảnh** gồm 186 ảnh dương và 814 ảnh âm khó do nguồn công bố. **70 ảnh tham chiếu** chỉ đi vào đầu vào truy vấn. Script tải WebP từ trình duyệt chính thức, giữ các nhãn dương công khai ở đó và lấy lần lượt ảnh âm khó theo đối tượng từ ba danh sách hình ảnh, văn bản và kết hợp. Script thay 7 ảnh âm khó trùng nội dung WebP trong lượt nhập này. Truy vấn "next to a plant" của hộp thỏ có 11 đáp án theo nguồn, trong đó trình duyệt hiển thị 10 ảnh để tải. Manifest ghi số lượng phát hành và phần thiếu.

Bản gộp ở `data/cir_split_1212_val/` gồm **1.212 truy vấn và 32.334 ảnh gallery**. Các manifest trỏ đến ảnh hiện có của `data/cir_split_1060_val/` và ảnh i-CIR tại `data/icir_eval_1000/`. Khi đọc bằng loader val, `source` trong manifest định danh 152 dòng i-CIR và `group_members` lưu gallery con theo từng đối tượng i-CIR. Báo riêng kết quả trên mẫu rút gọn theo giao thức đã dùng. Để so sánh với số liệu công bố, cần bản phát hành đầy đủ, gallery riêng theo đối tượng và macro-mAP theo quy trình nhà phát hành. [Bài báo i-CIR](https://proceedings.neurips.cc/paper_files/paper/2025/hash/6391a02f02dc529cfa3f242fb4343c6a-Abstract-Conference.html)

Bản gộp dành cho đánh giá nội bộ với `train_eligible: false` và `valid_for_submission: false`. Bản phát hành i-CIR áp dụng CC BY-NC-SA 4.0 và chỉ cho phép đánh giá. Từng ảnh giữ điều khoản của nguồn gốc. [Giấy phép và điều khoản i-CIR](https://vrg.fel.cvut.cz/icir/#license)

Gói bổ sung riêng tư trên Kaggle của Bảo chứa manifest 1.212 truy vấn, ảnh i-CIR, giấy phép và script `materialize_visual500.py`. Script lấy ảnh Visual500 từ hai gói gốc theo hash đã khóa. Kiểm tra tải lại trên Kaggle khớp SHA-256 `c0f5f45d79b8ff95902a25c789544049d78420e31051c34632335ed71008795c`. [Gói bổ sung i-CIR](https://www.kaggle.com/datasets/bonguynvnl/cs419-cir-visual500-icir-val-delta)

## OACIRR Fashion val

Bản bổ sung cục bộ ở `data/external_cir/oacirr_fashion_val_220/` gồm 220 truy vấn và 1.600 ảnh khác nhau theo pixel. Câu chỉnh sửa và ảnh đích lấy từ OACIRR Fashion val. Lấy mẫu luân phiên theo mã đối tượng, ưu tiên cặp ảnh tham chiếu và ảnh đích khác nhau. Bản nguồn chỉ có hai nhóm chú thích `skirt` và `vest`. Giữ thông tin `original_split: val` và chỉ số dòng nguồn để đối chiếu. Ảnh DeepFashion2 phục vụ nghiên cứu phi thương mại, lưu cục bộ.

Mỗi truy vấn giữ chín âm từ `target_subset_vitL` theo tiêu chí khác danh tính của OACIRR. Chọn thêm bốn ảnh từ `candidate_expansion` theo cosine DINOv2-small với ảnh đích phát hành. Qwen3.5-0.8B chấm 13 ứng viên và một đích gốc để rà chất lượng. Bản train giữ mọi nhãn gốc và các cặp dương bổ sung trong `confirmed_top4_positives.json`. Các ứng viên còn lại ở ngoài qrels train.

Gói nguồn cần `val.zip`, `caption_full.val.json`, `split.val.json` và `LICENSE` theo [revision đã khóa](https://huggingface.co/datasets/HaHaJun1101/OACIRR/tree/f5d03b25219d65db18f902ffa0ae924d874d91cf/OACIRR-Subset/OACIRR-Fashion). Đặt chúng trong `data/external_cir/sources/oacirr_fashion_val/`. Tải trước `facebook/dinov2-small` tại `ed25f3a31f01632728cabb09d1542f84ab7b0056` và `Qwen/Qwen3.5-0.8B` tại revision bên dưới. Cả hai lệnh nạp trọng số cục bộ từ `artifacts/oacirr_fashion_220/hf/`.

```powershell
python -m scripts.import_oacirr_fashion
python -m scripts.judge_oacirr_fashion --revision 2fc06364715b967f1860aea9cf38778875588b17 --merge-base data/cirr_distill_visual500_train --merge-output data/cirr_distill_visual500_oacirr_train
```

Bản ghép có manifest riêng cho loader train, lấy nền từ Visual500 train đã lọc. Ngày 24/12/2026 đã bỏ bản ghép này vì bản `query_aware` bên dưới giữ đủ 220 truy vấn và mọi nhãn dương của nó. Mẫu nguồn trong `data/external_cir/oacirr_fashion_val_220/` vẫn còn. Muốn dựng lại thì tải lại gói nguồn và trọng số ở trên rồi chạy hai lệnh này. Các notebook LoRA V5–V7 dùng manifest và lịch lấy mẫu đã khóa của từng thí nghiệm. Ghi việc dùng OACIRR theo phiên train thực tế và loại OACIRR Fashion val khỏi phép đo độc lập của model đã học từ mẫu này. [Khai báo nguồn](../report/README.md#dataset-ngoài-dùng-để-train-hoặc-fine-tune-dr-04)

### Xếp hạng OACIRR bằng ảnh tham chiếu và câu chỉnh sửa

`rank_oacirr_fashion_queries.py` giữ 220 query cũ và dùng Qwen3-VL-Embedding-2B từ cấu hình Shared Qwen để mã hóa chung ảnh tham chiếu và `modification_text`. Mỗi vector query xếp hạng ảnh trong `candidate_expansion` bằng cosine. Gallery 1.600 ảnh giữ mọi nhãn đã có, lấy bốn ứng viên mỗi query rồi bổ sung các ảnh còn lại theo thứ hạng luân phiên. `composed_rankings.json` lưu thứ hạng và điểm trước khi chấm.

Đặt lại ZIP nguồn theo revision ở trên vào `artifacts/oacirr_fashion_220/query_aware/val.zip`. `--cache` trỏ tới cache Hugging Face có trọng số Qwen ở revision trong YAML. Lệnh đầu xuất gallery, lệnh sau tạo bảng ảnh trực quan.

```powershell
$env:HF_HUB_OFFLINE = '1'
python -m scripts.rank_oacirr_fashion_queries --cache 'D:\hf_cache\hub'
python -m scripts.review_oacirr_fashion_queries
```

Mẫu có 8 cặp dương bổ sung trên 5 truy vấn. [Nguồn nhãn](../report/README.md#nguồn-nhãn-và-câu-viết-lại). Dùng bản ghép `data/cirr_distill_visual500_oacirr_query_aware_train/` với 31.205 truy vấn và 30.162 ảnh.

Để xuất lại nhãn, chỉ áp dụng tệp quyết định khi SHA-256 của `composed_rankings.json` là `99a3f971e8463337c0e1f041c9a44321cb0d4e2438e74a9d4d2648399aa71ab4`.

```powershell
python -m scripts.review_oacirr_fashion_queries --decisions data/external_cir/oacirr_fashion_val_220_query_aware/visual_decisions.txt
```

Gói Kaggle riêng tư của Bảo gồm 220 truy vấn OACIRR, nhãn train đã rà và đúng 1.600 ảnh gallery. Khi chuẩn bị lượt train mới, gắn gói này cùng `cir-reranker-lora-data`. Giải nén `oacirr_fashion_220_train.bin` như ZIP để đọc `queries_train.json`, `corpus_train.json` và thư mục `images/`. Lịch lấy mẫu cố định của V5–V7 cần được tạo lại cho lượt dùng OACIRR. SHA-256 của gói đã tải lại và kiểm tra là `3ec29f5b9324410d4120c597469731402307df01c1d5f7c665835f153a49b21e`. [Gói OACIRR trên Kaggle](https://www.kaggle.com/datasets/bonguynvnl/cir-lora-oacirr-fashion-train/versions/1)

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

Truyền `--train-data-dir data/cirr_augmented_multi` khi train head. Cờ `--plan-only` của bước nhập cho phép kiểm tra `data/external_cir/merit_multi/selection_plan.json` trước khi tải. Chạy lại không có cờ sẽ tải lại ảnh, vì cache cục bộ `image_cache/` và `shards/` đã được dọn ngày 24/12/2026. Ảnh trong `images/train/` và `positions.json` vẫn còn. Bản proxy 1.200 từng đọc trực tiếp 77 ảnh còn lại trong `image_cache/test/`. Manifest `data/cir_proxy_val_1200_cirr700/` hiện đã được dọn khỏi workspace. Tệp `train_summary.json` ghi các truy vấn bị loại và các ID trùng pixel. Xem số liệu sau ghép trong `data/cirr_augmented_multi/summary.json`.

Với `--include-merit-multi`, bước ghép mặc định giữ 2.500 ảnh FashionIQ và M-FashionIQ. Script giữ tất cả ảnh đúng và âm khó, sau đó lấy luân phiên theo thứ hạng trong `top30_by_query.json` từ gallery đã lọc pixel. Hiện có 1.000 ảnh đúng và 1.500 ảnh chưa gán nhãn. Trong 1.500 ảnh rời gallery, 22 ảnh vẫn làm tham chiếu qua `reference_paths`. Để tái lập bản cũ có 4.000 ảnh FashionIQ, thêm `--fashion-gallery-size 4000 --output data/cirr_augmented_multi_4000` vào lệnh ghép.

Nguồn bổ sung dùng `queries-test.json` công khai, giữ `original_split=test` và ID `merit:test:…` trong manifest train. Chỉ dùng 80 holdout và 30 giày val đã khóa để đánh giá MERIT. Không dùng toàn bộ MERIT test để báo kết quả độc lập cho mô hình học từ bản mở rộng.

1. Chọn mọi nhóm sản phẩm có ít nhất hai ID dương và hai ID âm khó khác nhau trong mỗi truy vấn. Loại truy vấn có bất kỳ ID nào chung với hai tập đánh giá, kể cả ảnh chỉ làm tham chiếu.
2. Nhóm theo thứ tự tham chiếu và nguyên văn chỉ dẫn. Giữ ID truy vấn nhỏ nhất khi hai tập nhãn giống nhau, bỏ cả nhóm nếu nhãn bất nhất.
3. So sánh SHA-256 của kích thước và pixel RGB sau chỉnh hướng EXIF. Loại ảnh chung với tập đánh giá. Bỏ truy vấn mất tham chiếu hoặc ảnh đúng, hoặc còn dưới hai ảnh đúng hay hai âm khó hợp lệ sau gộp. Ảnh âm trùng ảnh đúng hoặc tham chiếu của cùng truy vấn không được tính là âm.
4. Ghép ba nguồn MERIT theo pixel. Gallery lấy hợp tất cả ảnh đúng và âm khó hợp lệ của từng truy vấn, không giới hạn kích thước. Ảnh có thể đổi vai trò giữa các truy vấn. Ảnh chỉ dùng làm tham chiếu được đọc qua `reference_paths`. Ảnh chưa được chấm vẫn là `unjudged`.

Riêng phần MERIT mới có 1.156 truy vấn, 5.434 ảnh gallery và 1.956 ảnh chỉ làm tham chiếu. Sau gộp các nguồn, [bảng đầu trang](#tập-train-đã-chốt-ngày-15122026) đếm mỗi ID một lần.

Xem [kết quả lọc và chẩn đoán](../experiments/2026-12-14-external-cir.md#mở-rộng-merit) để đối chiếu độ giống thị giác với các ảnh cùng loại chưa gán nhãn.

### Viết lại truy vấn MERIT

**Đợt 17/12 đã thay 800 trong 1.891 câu.** Mục tiêu ban đầu là một câu mới cho mỗi ID. Bảng sau ghi trạng thái tại lần ghép này.

Tài liệu của nhóm ghi **Qwen3.8-27B** cho luồng MERIT này. Đối chiếu câu viết lại với câu gốc theo `query_id` và thứ tự `reference_ids`. [Lô mở rộng ngày 24/12](../decisions/0031-one-train-set.md#nguồn-câu-viết-lại) có nguồn riêng theo từng bản ghi.

Nhóm lấy 428 ID từ hai lô cũ sau khi loại 72 ID trùng, ưu tiên 372 câu V3 và sửa 58 câu theo điều kiện gốc bằng quy tắc CPU. Còn 1.061 câu hai ảnh và 30 câu ba ảnh. Tệp cục bộ `data/external_cir/merit_rewrites.json` lưu câu gốc, câu mới và thứ tự tham chiếu sau khi ghép. Giữ tệp này khi chạy lại `scripts/export_cir_review.py` để đối chiếu teacher trên câu gốc. ZIP review đánh dấu câu đã xử lý bằng trường `rewritten_text` khác rỗng.

Bản sao manifest và ZIP review trước khi sửa (`outputs/merit_merge800/backup/`) đã được xóa ngày 24/12/2026 theo yêu cầu của nhóm. Câu gốc của 800 câu còn trong `data/external_cir/merit_rewrites.json`. Đối chiếu từng câu sửa tại `outputs/merit_merge800/repairs.jsonl`. Trong summary distillation của lần ghép này, `inputs_sha256` ghi đầu vào lịch sử, `merit_rewrites` ghi hash ngay trước và sau khi sửa. Bản ghép này dùng cho nghiên cứu ngoại tuyến. Chưa có kết quả chấm người độc lập cho toàn bộ 800 câu.

Trong `outputs/cir_review/MERIT_queries.zip`, cả 1.891 câu ở trường `text_to_rewrite` đều bắt đầu bằng “Find a product of” và không câu nào có dấu hỏi. Có 1.861 câu dùng hai ảnh và 30 câu dùng ba ảnh.

| Tệp trong ZIP | Tổng | Đã thay | Còn lại | Phạm vi |
|---|---:|---:|---:|---|
| `merit.jsonl` | 585 | 253 | 332 | Mẫu train gốc đã lọc |
| `merit_shoes.jsonl` | 150 | 64 | 86 | Mẫu giày |
| `merit_multi.jsonl` | 1.156 | 483 | 673 | Mẫu nhiều đích từ test công khai MERIT đã loại giao với hai tập đánh giá khóa riêng |
| **Tổng** | **1.891** | **800** | **1.091** | **Không gồm 80 truy vấn holdout và 30 truy vấn giày val** |

Mỗi dòng JSONL là một truy vấn. Khi chọn lô tiếp theo, chỉ lấy dòng có `rewritten_text` trống. Dùng `text_to_rewrite` để viết lại và `original_text` để đối chiếu khi cần. Giữ nguyên `query_id` và thứ tự `reference_ids`. Xem [quy trình ghép dữ liệu](external-cir-import.md) và [quyết định về nhãn distillation](../decisions/0010-offline-label-distillation.md).

#### Kiểm tra câu và định dạng

Giữ đúng vai trò của từng thẻ ảnh, mức độ so sánh, loại sản phẩm, phủ định và quan hệ AND/OR. Mỗi thẻ phải xuất hiện đúng một lần. Có 1.861 câu hai ảnh và 30 câu ba ảnh. Sau khi ghép, tập train vẫn có 31.116 truy vấn và hai tập đánh giá MERIT vẫn được giữ riêng.

Trả về JSONL, mỗi dòng chỉ có `query_id` và `rewritten_text`. Giữ nguyên ba nhóm tệp đầu vào để đối chiếu. Dòng dưới đây minh họa cách lưu truy vấn giày ở mục 2.

```json
{"query_id":"merit:train:10","rewritten_text":"Find sleek, modern shoes that fasten like the ones in [REF1] and match the color of [REF2]."}
```

Khi ghép vào dữ liệu train, nối theo `query_id` và chỉ thay `modification_text` của dòng tương ứng. Giữ nguyên ID ảnh, thứ tự tham chiếu, nhãn dương, nhãn âm khó và split.

#### Notebook V4 cho lô 300 + 72

Trong bản Git `2c6b361`, chạy `python kaggle/build_merit_paraphrase_v4.py` từ thư mục gốc. Bản hiện tại đã gỡ script này và `merit_paraphrase_rules.py`. Builder đọc dữ liệu nhúng trong `outputs/merit_v3/merit-300-new-72-recheck-v3.ipynb`, kiểm SHA-256 rồi ghi `merit-300-new-72-recheck-v4.ipynb` và `new300.jsonl` vào `outputs/merit_v4/`. Giữ notebook V3 khi chuyển máy vì Git không lưu `outputs/`. Lệnh này dùng lại danh sách ID của V3 và chỉ dựng notebook. Muốn chọn ID chưa xử lý, lọc ZIP review theo trường `rewritten_text` trống.

Chọn **một phong cách chính cho mỗi ID**. Phân bổ các phong cách giữa những truy vấn khác nhau, kể cả trong cùng danh mục sản phẩm. Bảng dưới đây là mục tiêu tham khảo. Ưu tiên giữ đủ nghĩa nếu một câu không phù hợp với phong cách dự kiến.

| Phong cách chính | Tỷ lệ dự kiến | Số truy vấn |
|---|---:|---:|
| Mô tả tự nhiên | 25% | 473 |
| Hội thoại dạng trần thuật | 25% | 473 |
| Mệnh lệnh | 25% | 473 |
| Câu hỏi | 20% | 378 |
| Sửa ngữ pháp sát câu gốc | 5% | 94 |
| **Tổng** | **100%** | **1.891** |

Không sinh dạng liệt kê từ khóa. Trong 300 câu mới, phân bổ lần lượt 75, 75, 75, 60 và 15 câu cho năm dạng trên. Giữ nguyên 72 câu lịch sử khi chấm lại. Không ép độ dài nếu phải bỏ thuộc tính.

Các tỷ lệ trên là đề xuất cho MERIT. Theo DR-02, không dùng truy vấn, ảnh hay nhãn PinPoint để tạo mẫu train hoặc tinh chỉnh.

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
