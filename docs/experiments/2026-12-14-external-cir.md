# 2026-12-14 — Gallery ngoài Qwen 2B và shortlist S1 + 8B

Codex chạy theo yêu cầu của Thắng, commit `d8006813655ab67f092657974873500736d77caf`, cây Git có thay đổi. Hai notebook riêng tư, Internet Off, yêu cầu RTX PRO 6000 qua `generalist-gaming-agent`. [Dữ liệu riêng tư](https://www.kaggle.com/datasets/thngtrnnhquc/external-cir-review-inputs) · [Qwen 2B v1](https://www.kaggle.com/code/thngtrnnhquc/external-cir-qwen-2b/versions/1/log) · [Mining v1](https://www.kaggle.com/code/thngtrnnhquc/external-cir-s1-rerank-8b/versions/1/log)

## Thiết lập

- Manifest có 9.243 ảnh gồm cả ảnh tham chiếu. Đã đối chiếu hash pixel với các manifest nhập, sau đó tính SHA-256 từng file. Digest JSON chuẩn hóa là `0320d4b995a4987127a72b822a4024dbd2253dccfdf181bf9c0b04e65c9520d5`.
- Qwen3-VL-Embedding-2B dùng retriever của `configs/shared_qwen_huy_phuc.yaml`, BF16, batch 64, 4 worker. Chỉ mã hóa thêm 6.408 ảnh train và 472 ảnh đánh giá. Không tạo cache query Qwen. Bộ thu kết quả kiểm chữ ký với index train CIRR 16.939 ảnh cũ. Digest mã notebook `75f444c2e1b72977867d1e73e4df7409251db35e8affcc6079d20bb2de430926`.
- Mining dùng BGE-VL-MLLM-S1 BF16 batch 12, cache FAISS CIRR train v4 đã khóa, Qwen3-VL-Reranker-8B BF16 batch 10. Digest mã `f0287ffebee764bd48c4bce82cbd9c12af79f4cbbd14eeb7609868a630221a72`. Cùng revision và [quy tắc chọn 6+2](../decisions/0005-cirr-s1-offline-review.md) với đợt CIRR. Hai mô hình vượt trần 4B, chỉ dùng cho nghiên cứu. Chế độ nghiêm ngặt, không fallback. Giữ `train_eligible: false` và `valid_for_submission: false`.
- Với nhiều ảnh, S1 ghép từng ảnh với chỉ dẫn đã bỏ token giữ chỗ `<image>`, cộng các vector rồi chuẩn hóa L2. 8B dùng toàn bộ ảnh theo thứ tự và câu gốc. Khi truy hồi, loại mọi ID tham chiếu. Sáu ảnh đầu theo 8B cộng hai ảnh S1 tốt nhất còn lại trong Top 10. File cho 32B bổ sung positive phát hành chưa có trong tám ảnh làm đối chứng, kể cả positive trùng ảnh tham chiếu của `merit:train:284`. Điểm và nhãn nằm ngoài dữ liệu đưa vào prompt.

| Phạm vi | Query | Gallery tìm kiếm |
| --- | ---: | ---: |
| Train FashionIQ, M-FashionIQ, MERIT và MERIT giày | 1.735 | 23.347 |
| Val FashionIQ và M-FashionIQ | 150 | 4.120 gồm 4.000 ảnh dùng chung với train |
| Holdout MERIT | 80 | 284 |
| Val MERIT giày | 30 | 68 |

## Tái lập

Lượt này dùng `data/cirr_augmented/` với 23.347 ảnh gallery train. [Bản hiện tại](../research/external-cir-import.md) có 27.017 ảnh. Sau khi dọn ngày 15/12, ZIP ảnh đầu vào `dataset/external_images.zip` và tám gói `inputs/review_images.zip` của `judge32-v1` và `source32-v1` không còn trên máy. Ảnh nguồn, điểm và nhãn vẫn còn. Khi tái lập từ đầu, cần khôi phục hoặc đóng gói lại các ZIP tương ứng rồi kiểm tra checksum theo phiên cũ.

Cần [tập ghép](../research/external-cir-import.md), thư mục `artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/` và `artifacts/cirr_train_shared_qwen_index/` trên máy. Kaggle cần quyền đọc dữ liệu riêng tư và các notebook chứa checkpoint đã ghim.

Chạy `--stage` để tạo ZIP và manifest cục bộ. Khối `Push-Location` đến `Pop-Location` ghi lại lần tạo dataset đầu tiên. Bỏ qua khối đó nếu dataset hiện có khớp digest ở trên. Thay số phiên trong hai lệnh thu kết quả bằng phiên Kaggle trả về.

```powershell
.\.venv\Scripts\python.exe -X utf8 kaggle/build_external_cir.py --stage
Push-Location artifacts/kaggle/external-cir/dataset
kaggle -W datasets create -p . --keep-tabular --quiet
Pop-Location
.\.venv\Scripts\python.exe -X utf8 kaggle/build_external_cir.py --job embed
.\.venv\Scripts\python.exe -X utf8 kaggle/build_external_cir.py --job mine
kaggle -W kernels push -p artifacts/kaggle/external-cir/embed --accelerator NvidiaRtxPro6000 --timeout 7200
kaggle -W kernels push -p artifacts/kaggle/external-cir/mine --accelerator NvidiaRtxPro6000 --timeout 32400
.\.venv\Scripts\python.exe -X utf8 -u kaggle/collect_external_cir.py embed 1
.\.venv\Scripts\python.exe -X utf8 -u kaggle/collect_external_cir.py mine 1
```

## Kết quả và phạm vi

Kaggle đã nhận dataset riêng tư và hai notebook v1. Tra trạng thái tại các liên kết đầu trang. Chỉ sử dụng đầu ra sau khi bộ thu kiểm tra xong checksum và danh sách ID.

Loader đọc lại ZIP và xác minh đủ 26.182 ảnh gồm 16.939 ảnh CIRR train và 9.243 ảnh ngoài. Đã đối chiếu ID và chuẩn L2 của ma trận S1 v4 kích thước 16.939 × 4.096. Dùng vector giả lập cho ảnh mới để thử ghép và nạp lại bốn index FAISS trong thư mục tạm. Đã kiểm tra luồng xuất ZIP và đọc lại trên 1.995 query với điểm giả lập. Dự kiến chấm 39.900 cặp và chọn 15.960 dòng, chưa tính đối chứng. Các số này tính từ kích thước cohort và quy tắc chọn.

Đã kiểm tra [Qwen 2B v1](../../artifacts/kaggle/external-cir/embed-v1/external_qwen/manifest.json) và dựng lại bốn index FAISS FlatIP. [Mining v1](../../artifacts/kaggle/external-cir/mine-v1/verified.json) hoàn tất lúc 05:21 (UTC+7). Thời gian lập chỉ mục offline là 1.239,00 giây. Mã hóa query mất 671,30 giây, tìm kiếm 21,14 giây và rerank 39.900 cặp mất 8.088,76 giây. S1 và 8B lần lượt có 7.566.264.320 và 8.767.123.696 tham số. Đã xác minh 15.960 cặp shortlist và 927 đối chứng bổ sung.

Để chuẩn bị lượt 32B, đọc từng dòng `mine-v1/judge_train.jsonl` hoặc `mine-v1/judge_val.jsonl` bằng [direct_request](../../kaggle/external_judge_input.py) cùng hàm đọc ảnh theo ID. Ảnh tham chiếu giữ thứ tự trong truy vấn và ảnh ứng viên đứng cuối.

## Tự động chấm toàn bộ shortlist và đối chứng bằng Qwen 32B

Bộ theo dõi trên Windows khởi động lúc 01:47 ngày 14/12 (UTC+7), cùng commit và cây Git có thay đổi. Khi đó phiên mining v1 còn xếp hàng. [Nhật ký theo dõi](../../artifacts/kaggle/external-cir/judge32-v1/watch.log) ghi nhận đã xác minh đủ 16.887 cặp lúc 08:49.

Để dựng lại bảy notebook trên bản sao workspace chưa có thư mục `judge32-v1/`, chuẩn bị kết quả mining v1 như trên rồi chạy `python -c "import sys; sys.path.insert(0, 'kaggle'); from build_external_judge import build; build()"` từ thư mục gốc. Lệnh chỉ tạo gói ảnh, notebook và kế hoạch cục bộ. Script tự động gửi và thu kết quả dành riêng cho đợt này đã được bỏ khỏi repo.

Sau khi kiểm lại ZIP v1, chia theo truy vấn, mỗi phần 285 truy vấn. Giữ tất cả ứng viên 6+2 và các positive phát hành chưa có trong shortlist. Cân bằng theo số lượt ảnh đầu vào. Tài khoản Thắng nhận phần 01, Phúc 02–03, Kim 04–05 và qgiaaa 06–07. Mỗi tài khoản dùng gói ảnh riêng tư giới hạn theo phần được giao. Tệp `plan.json` ghi ID, checksum và danh sách cặp. Từng thư mục notebook lưu `receipt.json` khi xác nhận phiên trên Kaggle.

Dùng Qwen3-VL-32B-Instruct BF16 bản Kaggle 1, Direct few-shot, cạnh ảnh tối đa 672 px, batch 8, tự chia nhỏ batch nếu thiếu VRAM. Yêu cầu RTX PRO 6000, Internet Off, giới hạn 21.600 giây mỗi notebook. Giữ nhãn gốc và đánh dấu trường hợp dùng xác suất A/B khi câu trả lời không chắc chắn hoặc sai định dạng. Không chạy checklist retry. Chỉ rà ngoại tuyến, vượt 4B, không thay model khi thiếu trọng số. Giữ `train_eligible: false` và `valid_for_submission: false`.

## Kết quả chấm thực tế

Kaggle nhận đủ bảy phiên v1 từ 05:24 đến 05:33 (UTC+7). Cả bảy đã hoàn tất trên NVIDIA RTX PRO 6000 Blackwell Server Edition. Qwen có 33.357.390.064 tham số, `fallback_mode: false`. Mỗi phiên mất trung bình 1 giờ 49 phút 38 giây, gồm nạp model, chưa tính xếp hàng. Tổng thời gian của bảy tiến trình là 12,79 giờ. Số liệu lấy từ `judge32-v1/*/*/output/review_manifest.json`.

| Phần | Cặp | Nhãn dương | Thời gian (giây) | VRAM đỉnh (GiB) |
| --- | ---: | ---: | ---: | ---: |
| 01 | 2.411 | 337 | 6.377,26 | 71,50 |
| 02 | 2.411 | 340 | 6.531,36 | 71,32 |
| 03 | 2.410 | 339 | 6.691,04 | 71,47 |
| 04 | 2.411 | 236 | 6.665,91 | 71,58 |
| 05 | 2.416 | 267 | 7.145,21 | 69,64 |
| 06 | 2.415 | 311 | 6.130,09 | 69,73 |
| 07 | 2.413 | 299 | 6.506,75 | 69,71 |

Đã so checksum và toàn bộ ID với [kế hoạch](../../artifacts/kaggle/external-cir/judge32-v1/plan.json), không trùng hay thiếu cặp. [Train](../../artifacts/kaggle/external-cir/judge32-v1/labels_train.jsonl) có 1.829 dương và 12.853 âm. [Val](../../artifacts/kaggle/external-cir/judge32-v1/labels_val.jsonl) có 300 dương và 1.905 âm. [Tổng hợp](../../artifacts/kaggle/external-cir/judge32-v1/verified.json) ghi đủ 16.887 cặp.

Có 667 cặp dùng xác suất A/B, gồm 195 câu trả lời không chắc chắn và 472 câu sai định dạng. Có 45 lần sinh chạm giới hạn token. Cần phân biệt các đề xuất này qua `probability_fallback` và `finish_reason` khi rà chất lượng. Chưa dùng nhãn để huấn luyện hoặc nộp bài.

## Hậu kiểm quy trình và nhãn ngày 14/12

**Kết luận.** Đây là lượt Direct few-shot trên mọi cặp. Chỉ dùng như phán quyết thô. Không lấy các dòng `visual_label=negative` làm tập âm huấn luyện. Trong 1.735 cặp dương phát hành của train, 1.311 bị chấm âm.

### Bằng chứng thực thi

- Tải log theo phiên v1 của cả bảy notebook. Kaggle trả về 403 khi kéo mã bằng đường dẫn có hậu tố `/1`, nên tải mã theo slug của từng tài khoản. Kiểu và nội dung từng ô trùng với notebook cục bộ đã kiểm SHA-256 theo biên nhận. Kaggle biểu diễn nguồn ô bằng chuỗi thay cho danh sách dòng nên SHA-256 cả file khác nhau. Đối chiếu tiếp `run_id` tính từ cấu hình, mã và điểm vào với manifest in trong log v1 và bản tải về. Mỗi log có 24 mốc tiến độ từ 100 đến 2.400 cặp.
- Cả bảy cấu hình gắn duy nhất `qwen-lm/qwen-3-vl/Transformers/32b-instruct/1`. Đối chiếu mã [nạp model và sinh câu trả lời](../../kaggle/cir_candidate_generation.py), [cách đưa ảnh vào prompt](../../kaggle/external_judge_input.py) và [hàm chạy](../../kaggle/external_judge.py). Đếm trực tiếp 33.357.390.064 tham số BF16. Không có checksum độc lập của từng shard trọng số trên máy cục bộ.
- Kiểm tra SHA-256 gói ảnh theo từng ảnh, đối chiếu 8.545 ID với manifest ngoài và file CIRR. Dựng lại yêu cầu để kiểm thứ tự tham chiếu rồi ứng viên. Kiểm tra hai file nhãn gộp với 16.887 cặp duy nhất trong ZIP mining. Tái tính kết quả bộ đọc từ câu trả lời, token đầu và xác suất lưu được, khớp toàn bộ. Đây là kiểm tra dữ liệu và logic, không chạy lại GPU hay xác nhận thủ công toàn bộ nội dung ảnh.
- Transformers cảnh báo 4.228 lần về cách truyền tham số cho processor qua `**kwargs`. Cần kiểm tra đường truyền `processor_kwargs` nếu thay phiên bản. Không có bằng chứng cảnh báo này làm mất bản ghi. Các prompt dài 501–2.321 token, trung vị 797.

### Vì sao thời gian ngắn

[Lô 1.080 truy vấn train](2026-12-12-cirr-few-shot-checklist-retry-1080.md) và [lô 450 truy vấn val](2026-12-12-cirr-val-checklist-retry-450.md) chạy Source-ID trước, dùng Direct khi cần, sau đó kiểm checklist nếu đích bị chấm âm. Quy trình đó còn giữ nhãn dương chính thức và loại khỏi tập âm các trường hợp cần rà. Lần này áp dụng Direct cho từng cặp, không có các bước bảo vệ nhãn đó. Bộ đọc chốt A/B theo xác suất khi cần, trong 667 ca này có 656 âm.

Đối chiếu manifest sáu ZIP của lô 450, trong 43.564,71 giây cộng dồn có 30.951,95 giây cho Source-ID và 5.578,45 giây cho checklist. Riêng Direct chạy 2.210 lần trong 3.550,83 giây. Lô ngoài xử lý 2.114 batch, mỗi batch tối đa 8 cặp. Thời gian xử lý batch cộng dồn 40.458,80 giây, bình quân 2,40 giây/cặp. Trung vị sinh 65 token, P95 là 191 token, trần 900. Tính cả nạp model và các chi phí khác, mỗi cặp tốn 2,73 giây so với 11,96 giây của lô 450. Hai lô khác dữ liệu và số ảnh tham chiếu nên không thể suy ra mức tăng tốc của cùng một quy trình.

### Đối chiếu nhãn phát hành

| Nguồn | Cặp dương phát hành | Qwen chấm dương | Qwen chấm âm | Tỷ lệ giữ dương |
| --- | ---: | ---: | ---: | ---: |
| FashionIQ | 620 | 247 | 373 | 39,84% |
| M-FashionIQ | 530 | 57 | 473 | 10,75% |
| MERIT gồm cả giày | 940 | 216 | 724 | 22,98% |
| Tổng | 2.090 | 520 | 1.570 | 24,88% |

Trong 1.163 cặp dương nằm trong shortlist, 365 được chấm dương. Trong 927 đối chứng bổ sung, 155 được chấm dương. Có 1.500 truy vấn có ít nhất một đích bị chấm âm, 1.488 truy vấn không có đích nào được chấm dương. Trong 450 cặp hard negative phát hành được chấm, Qwen gán dương cho 68 cặp. Trong 2.129 phán quyết dương, 520 trùng đích phát hành, 68 trùng hard negative và 1.541 chưa có nhãn ở hai danh sách này. Tỷ lệ đồng thuận trên cặp đã biết không đo độ chính xác toàn bộ shortlist.

Ví dụ `fashioniq:B001GS7OEU:B00AKEBVRC:mmt`, Qwen nhận ra cổ áo và họa tiết đúng yêu cầu nhưng chấm âm vì không chắc độ dài váy. Đối chiếu [ảnh tham chiếu](../../data/external_cir/fashion_bge/images/B001GS7OEU.jpg) và [ảnh đích](../../data/external_cir/fashion_bge/images/B00AKEBVRC.jpg), cả hai đều có gấu váy trên đầu gối. Chi tiết mô tả về chiều dài có thể mâu thuẫn với ảnh đích. Cần giữ riêng bất đồng với dữ liệu phát hành và lỗi đã được xác minh.

[Danh sách 2.225 cặp cần rà](../../artifacts/kaggle/external-cir/judge32-v1/audit/review_queue.csv) lấy hợp không trùng của các ca mâu thuẫn, dùng xác suất A/B hoặc chạm trần token. [Bản đầy đủ](../../artifacts/kaggle/external-cir/judge32-v1/audit/review_queue.jsonl) · [Thống kê](../../artifacts/kaggle/external-cir/judge32-v1/audit/audit_summary.json) · [Bằng chứng theo phiên](../../artifacts/kaggle/external-cir/judge32-v1/audit/evidence.json).

Chạy lại hậu kiểm từ thư mục gốc khi có mã, log, ảnh, gói kết quả và ZIP đối chiếu cục bộ.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 artifacts/kaggle/external-cir/judge32-v1/audit/verify.py
```
