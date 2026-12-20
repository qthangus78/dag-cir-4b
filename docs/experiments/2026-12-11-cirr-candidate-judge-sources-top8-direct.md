# 2026-12-11 — Chấm CIRR Top 8 bằng ID nguồn và một lượt trực tiếp

- **Người chạy** Codex trên hai tài khoản Kaggle `thngtrnnhquc` và `ducphuc16`.
- **Câu hỏi** Bao nhiêu cặp có phán quyết cụ thể từ checklist của pilot, và bao nhiêu cặp cần nhánh trực tiếp hoặc xác suất token để có nhãn cuối.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, ảnh tối đa 672 px, trần 900 token ở lượt ID nguồn và 96 token ở lượt trực tiếp. Dùng lại prompt, cách sinh ID, parser và bộ kiểm của pilot 40 query. Nhánh trực tiếp dùng xác suất token đầu từ cùng lượt sinh khi Qwen trả U hoặc sai định dạng.
- **Dữ liệu** CIRR train với 1.200 query và 9.600 cặp shortlist 6+2 đã khóa. Mỗi lô có 120 query và 960 cặp. SHA-256 của archive mining là `a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31`.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, Internet Off, notebook private, timeout 21.600 giây.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false` vì đây là nhãn đề xuất offline.

## Lệnh đã chạy

```powershell
python -m unittest discover -s tests -v
python kaggle/build_cir_candidate_judge.py --sourced-full
kaggle -W quota --format json
kaggle -W kernels push -p <thu-muc-lo> --accelerator NvidiaRtxPro6000 --timeout 21600
```

## Trạng thái khi khởi chạy

Kiểm thử cục bộ có 115 test đạt và 3 test bỏ qua do thiếu dependency. Smoke test CPU đạt. Đã biên dịch 10 bundle, đối chiếu 9.600 cặp với shortlist đã khóa và xác nhận trùng ID nguồn ở cả 40 query của pilot. Lần push đầu bị từ chối do tiêu đề lệch slug. Kaggle nhận cả ba notebook phiên 1 sau khi sửa tiêu đề và build lại.

| Tài khoản | Lô | Trạng thái cuối |
| --- | --- | --- |
| Thắng | [01 v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-sources-top8-direct-thang-01/versions/1/log) | Kaggle COMPLETE, manifest `incomplete` |
| Phúc | [01 v1](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-sources-top8-direct-phuc-01/versions/1/log) | Kaggle COMPLETE, manifest `incomplete` |
| Phúc | [02 v1](https://www.kaggle.com/code/ducphuc16/cirr-judge-32b-sources-top8-direct-phuc-02/versions/1/log) | Kaggle COMPLETE, manifest `incomplete` |

Quota trước khi chạy còn 6,48 giờ GPU trên Thắng và 10,81 giờ trên Phúc. Bảy lô còn lại đã build cục bộ và chờ khe GPU. Danh sách đầy đủ nằm trong `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/shards.json`.

## Kết quả đo của Thắng 01 v1

Kaggle báo `COMPLETE`. Dòng `Top 8 summary` trong log ghi manifest `status: incomplete`. Phần cứng thực tế là RTX PRO 6000 Blackwell Server Edition, 94,97 GiB, CUDA 13.0 và Transformers 5.20.2. Kiểm tra BF16 đạt. Mô hình có 33.357.390.064 tham số theo `exact_pytorch`. [Log Kaggle v1](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-sources-top8-direct-thang-01/versions/1/log)

| Chỉ số | Giá trị |
| --- | ---: |
| Cặp qua bộ kiểm lượt Source-ID | 455/960 (47,40%) |
| Cặp có phán quyết ngay lượt Source-ID | 444/960 (46,25%) |
| Chuyển lượt trực tiếp do lỗi hoặc do chưa quyết định | 505 do lỗi, 11 do uncertain |
| Cặp có phán quyết sau hai lượt | 957/960 (99,69%) |
| Dùng xác suất token A/B để quyết định | 1 |
| Ảnh đích chính thức bị phán âm trước quy tắc giữ anchor | 57 |
| Nạp model | 485,61 giây |
| Lượt Source-ID | 7.618,34 giây |
| Lượt trực tiếp | 577,89 giây |
| Tổng thời gian do runtime đo | 8.693,63 giây |
| VRAM giữ đỉnh | 74,46 GiB |

Ba cặp thiếu hoặc có xác suất token A/B không hợp lệ. Notebook lưu checkpoint và chưa xuất ZIP đề xuất cuối. `run_id` là `7af7dcf305c67573a9d4aa7441f6703c513ec2f4ae54d9cfc3db2b89d996cecc`. SHA-256 danh sách cặp là `015c11d6f28189eb79ede991433a718daad0b72d4b33c79f6c145f5020c2721f`. Tỷ lệ qua bộ kiểm đo hợp lệ của phản hồi và 99,69% đo độ phủ nhãn. Chưa có số đo độ chính xác trên bộ nhãn đối chiếu.

Hai lô Phúc đã được đối chiếu từ checkpoint tải về. Bảng bên dưới gộp riêng ba lô v1 đã chạy. Kết quả toàn đợt chờ đủ 9.600 `pair_id` duy nhất. [Tiếp tục bằng checkpoint](../research/cir-labeling-kaggle.md#tiếp-tục-lô-đã-chạy)

## Chi tiết lỗi của ba lô v1

Phân tích 2.880 cặp duy nhất từ toàn bộ checkpoint đã tải của Thắng 01, Phúc 01 và Phúc 02. Tỷ lệ từng lô tính trên 960 cặp. Tỷ lệ gộp tính trên 2.880 cặp.

Đầu ra đã tải nằm dưới `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/`. Log Thắng 01 nằm tại `thang-01/v1/kaggle.log` trong thư mục đó. Manifest từng lô nằm trong `<lô>/v1/cirr_candidate_judge/<run-id-prefix>/run/`. Đã đếm đủ 960 checkpoint lượt đầu theo `pair_id` mỗi lô, xác nhận không trùng cặp giữa các lô và đối chiếu `direct_errors/` với `incomplete_pair_ids`.

| Lô | Qua bộ kiểm lượt ID nguồn | Có nhãn sau lượt trực tiếp | Dương sau quy tắc giữ ảnh đích | Âm sau quy tắc giữ ảnh đích | Cặp còn thiếu |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thắng 01 | 455/960 | 957/960 | 270 | 687 | 3 |
| Phúc 01 | 375/960 | 959/960 | 310 | 649 | 1 |
| Phúc 02 | 357/960 | 954/960 | 255 | 699 | 6 |
| Tổng đã kiểm | 1.187/2.880 (41,22%) | 2.870/2.880 (99,65%) | 835 | 2.035 | 10 |

Các số này lấy từ checkpoint và manifest đã tải của ba lô v1. Báo cáo toàn bộ 9.600 cặp chờ đủ output của mười lô.

| Kết quả lượt ID nguồn | Thắng 01 | Phúc 01 | Phúc 02 | Tổng |
| --- | ---: | ---: | ---: | ---: |
| Vi phạm quy tắc checklist | 486 (50,63%) | 553 (57,60%) | 579 (60,31%) | 1.618 (56,18%) |
| JSON không đọc được | 19 (1,98%) | 32 (3,33%) | 24 (2,50%) | 75 (2,60%) |
| **Tổng lỗi lượt đầu** | **505 (52,60%)** | **585 (60,94%)** | **603 (62,81%)** | **1.693 (58,78%)** |
| Checklist hợp lệ, phán quyết `uncertain` | 11 (1,15%) | 6 (0,63%) | 16 (1,67%) | 33 (1,15%) |

### Mã lỗi checklist

Mỗi dòng đếm số cặp có mã lỗi ít nhất một lần. Mẫu số là 1.618 cặp vi phạm quy tắc checklist. Một cặp có thể có nhiều mã lỗi.

| Mã lỗi | Ý nghĩa | Thắng 01 | Phúc 01 | Phúc 02 | Tổng (% trên 1.618) |
| --- | --- | ---: | ---: | ---: | ---: |
| `missing_reference_preserve_basis` | Điều kiện giữ dùng nguồn ảnh tham chiếu mà bộ kiểm không xác định được nhóm hoặc chủ thể được phép giữ. | 480 | 553 | 573 | 1.606 (99,26%) |
| `unknown_for_query` | ID được dẫn nằm ngoài danh sách ID nguồn của query. | 369 | 386 | 371 | 1.126 (69,59%) |
| `uncovered_required_source` | Checklist bỏ sót ít nhất một ID nguồn bắt buộc. | 2 | 22 | 34 | 58 (3,58%) |
| `missing_reference_observation` | Thiếu mô tả điều quan sát được trên ảnh tham chiếu. | 17 | 20 | 17 | 54 (3,34%) |
| `expected_indexed_reference_subject` | Chủ thể trong checklist lệch chủ thể đã khóa trong nguồn. | 6 | 0 | 6 | 12 (0,74%) |
| `expected_edit_or_preserve` | Loại điều kiện nằm ngoài hai giá trị `edit`, `preserve`. | 0 | 1 | 1 | 2 (0,12%) |
| `expected_pass_fail_or_uncertain` | Trạng thái điều kiện nằm ngoài danh sách hợp lệ. | 0 | 1 | 0 | 1 (0,06%) |
| `expected_at_most_two_names` | Trường chủ thể so sánh vượt giới hạn hai tên. | 0 | 0 | 1 | 1 (0,06%) |

Cả 1.126 cặp có ID ngoài danh sách đều đồng thời bị báo thiếu căn cứ giữ. Có 480 cặp chỉ có mã thiếu căn cứ giữ trong hai mã phổ biến nhất, và 12 cặp lỗi checklist nằm ngoài cả hai mã. Cả 75 lỗi JSON xảy ra khi lượt đầu chạm trần 900 token.

Ví dụ từ checkpoint Thắng 01:

- **Dính cả hai lỗi.** Cặp `b339fbdc3554a9102e029b5e`, query `cirr:train:5477`, yêu cầu ảnh đích có hai chó trước gốc cây. ID được cấp là `s1_c29952f8`. Điều kiện `c2` tự dùng `reference_group` làm ID rồi chấm không đạt vì ảnh tham chiếu chỉ có một chó. Bộ kiểm không phân giải được ID này và không tìm được căn cứ giữ tương ứng.
- **ID đúng nhưng thiếu căn cứ giữ.** Cặp `1b9e524390c0804cc7eafcdf`, query `cirr:train:22790`, yêu cầu ngựa vằn ngừng gặm cỏ và đổi cảnh. Điều kiện `c3` dẫn đúng `s1_c0200a57` nhưng dùng ID đó để chấm đạt tiêu chí giữ hoạt động gặm cỏ. Nguồn này chỉ cung cấp câu chỉnh sửa, không xác định nhóm hay chủ thể được giữ.

### Lượt trực tiếp

Mẫu số là 1.726 cặp được chấm trực tiếp. Ba phản hồi U và bảy phản hồi sai định dạng đều được phân xử bằng xác suất và nhận nhãn âm.

| Hiện tượng | Thắng 01 | Phúc 01 | Phúc 02 | Tổng (% trên 1.726) |
| --- | ---: | ---: | ---: | ---: |
| Sai định dạng | 1 | 4 | 2 | 7 (0,41%) |
| U đúng định dạng | 0 | 0 | 3 | 3 (0,17%) |
| Xác suất bị bộ kiểm từ chối | 3 | 1 | 6 | 10 (0,58%) |
| Chạm trần 96 token | 68 | 86 | 91 | 245 (14,19%) |

Cả bảy phản hồi sai định dạng đều bắt đầu bằng B. Năm phản hồi viết thêm dòng sau quan sát, trong đó bốn phản hồi có thêm chữ A ở một dòng sau. Hai phản hồi chèn dòng trống ngay sau B. Trong 245 lượt chạm trần token, bốn lượt thuộc nhóm sai định dạng.

Trong 10 cặp bị bộ kiểm xác suất từ chối, cả 10 đều có A đúng định dạng và đủ hai giá trị xác suất. Ví dụ cặp `60e9f9418b0810a5b70ae5c5` có P(A) = 0,9999962449 và P(B) = 0,0000054222. Tổng 1,0000016671 vượt ngưỡng 1,000001. Sai số này để lại 10/2.880 cặp (0,35%) chờ xử lý và chặn xuất file cuối của cả ba lô.

### Phán quyết trên ảnh đích chính thức

Đếm 290 cặp chứa ảnh `target_hard` trong shortlist trước quy tắc giữ nhãn dương. Có 286 cặp đã có phán quyết và 4 cặp chờ xử lý. Tỷ lệ phán âm tính trên số cặp đã có phán quyết trong từng nhánh.

| Nơi tạo phán quyết | Dương | Âm | Chờ xử lý | Tỷ lệ âm |
| --- | ---: | ---: | ---: | ---: |
| Checklist ID nguồn hợp lệ của cặp | 60 | 47 | 0 | 47/107 (43,93%) |
| Direct sau lỗi checklist | 60 | 108 | 4 | 108/168 (64,29%) |
| Direct sau lỗi JSON | 3 | 4 | 0 | 4/7 (57,14%) |
| Direct sau `uncertain` | 1 | 3 | 0 | 3/4 (75,00%) |
| **Tổng** | **124** | **162** | **4** | **162/286 (56,64%)** |

Direct tạo 115/162 phán quyết âm (70,99%). Hai nhánh chấm những tập cặp khác nhau theo quy tắc chuyển nhánh, nên chênh lệch tỷ lệ là số đo quan sát theo nhánh. Lượt ID nguồn chấm checklist riêng cho từng cặp ảnh.

Trong 115 phán quyết âm của direct, 36 chạm trần 96 token và 79 đã sinh đến token kết thúc. Cả 115 phản hồi qua bộ kiểm định dạng direct. Có 114 phản hồi trả B và một phản hồi U được phân xử bằng xác suất. 83/115 có P(B) từ 0,90 trở lên. Lô chấm lại 245 cặp có chứa 36 ca này. [Lô chấm lại](#chấm-lại-245-cặp-chạm-trần-token)

Ở cặp `05c28689da61376437195b22` của query `cirr:train:5477`, câu chỉnh sửa yêu cầu hai chó trước cây. Direct trả B với lý do hai chó không mặc trang phục như chó ở ảnh tham chiếu, dù câu chỉnh sửa không yêu cầu giữ trang phục. Phản hồi này đã sinh đến token kết thúc.

## Chấm lại 245 cặp chạm trần token

- **Người chạy** Codex qua tài khoản Kaggle `thngtrnnhquc`.
- **Câu hỏi** Phán quyết và tỷ lệ sai định dạng thay đổi thế nào khi nâng trần direct từ 96 lên 900 token trên các cặp đã chạm trần cũ.
- **Commit** `9e03a4388b2559f9496e32b72f7e1819ac0632d3`, cây làm việc có thay đổi.
- **Dữ liệu** 245 cặp CIRR train thuộc shortlist 6+2, gồm 68 từ Thắng 01, 86 từ Phúc 01 và 91 từ Phúc 02. Điều kiện chọn là `finish_reason: length` và `generated_tokens: 96`. SHA-256 danh sách `pair_id` đã sắp xếp là `a93ea54f0411b070e0956d2beb0c58c0971d4dfa6797b55c1a83be9d51d1cf23`.
- **Cấu hình** Qwen3-VL 32B Instruct BF16 qua Transformers, batch 8, ảnh tối đa 672 px. Mỗi cặp gọi direct một lần với trần 900 token và dùng cùng prompt v1. Tính một phân phối softmax ở độ chính xác kép cho token đầu để tránh sai số chuẩn hóa giữa A và B. Lưu phán quyết cũ và mới cùng xác suất để đối chiếu.
- **Phần cứng yêu cầu** RTX PRO 6000 trong Generalist Gaming Agent, notebook private, Internet Off, timeout 6 giờ. Quota Thắng trước lần đẩy là 4,06 giờ GPU.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false` vì dùng để đối chiếu phán quyết offline trên tập con đã chọn.

### Lệnh đã chạy

> Builder `kaggle/build_cir_direct_rejudge.py` và runtime `kaggle/cir_candidate_direct_rejudge.py` của lô 245 ca đã được dọn. Có thể xem cả hai tại commit `e1a758c`.

```powershell
python kaggle/build_cir_direct_rejudge.py
python -m unittest discover -s tests -v
kaggle -W kernels push -p artifacts/kaggle/cirr-candidate-judge/direct-rejudge-245 --accelerator NvidiaRtxPro6000 --timeout 21600
```

### Kết quả

Kiểm thử cục bộ có 75 test đạt và 3 test bỏ qua do thiếu dependency. Bộ kiểm notebook xác nhận đúng 245 cặp và trần 900 token. Cả 245 cặp đều có phán quyết âm trước quy tắc giữ ảnh đích ở lượt v1. Kaggle nhận notebook phiên 1. [Log Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-direct-rejudge-245/versions/1/log)

Đã tải `manifest.json`, `run_config.json` và `rejudged_pairs.jsonl` về `artifacts/kaggle/cirr-candidate-judge/direct-rejudge-245/verified-output/v1/`. SHA-256 của hai file dữ liệu khớp manifest và 245 `pair_id` đều duy nhất. Kết quả chỉ áp dụng cho các cặp đã chạm trần 96 token. [Output Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-32b-direct-rejudge-245/versions/1/output)

| Độ đo | Kết quả |
| --- | ---: |
| Cặp có nhãn cụ thể | 245/245 |
| Âm → âm trước quy tắc giữ ảnh đích | 244 |
| Âm → dương trước quy tắc giữ ảnh đích | 1 |
| Phản hồi chạm trần 900 token | 0 |
| Phản hồi sai định dạng | 47 (19,18%) |
| Phân xử bằng xác suất | 48 (19,59%) |
| Ảnh đích còn bị phán âm | 35/36 |
| Tổng token sinh | 35.531 |
| Token sinh trung bình / trung vị / lớn nhất | 145,02 / 114 / 686 |
| Thời gian nạp model | 691,69 giây |
| Thời gian toàn lô | 1.593,11 giây |

Cặp đổi sang dương là ảnh đích của query `cirr:train:31451`, pair `14072daddfdf9cb911a32119`. Lượt direct mới của cặp này sinh 38 token. Đỉnh VRAM PyTorch giữ trước là 69,30 GiB, trên RTX PRO 6000 Blackwell Server Edition có 94,97 GiB VRAM.
