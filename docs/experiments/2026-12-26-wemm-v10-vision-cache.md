# 2026-12-26 — Vision Cache theo số ảnh tham chiếu của WeMM + V10

- Thắng, [Kaggle riêng tư v1](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-v10-vision-cache/versions/1/log). Commit `6c6b052` có thay đổi cục bộ.
- Mục tiêu là đo tốc độ rerank khi tách kiểm tra Vision Cache theo số ảnh tham chiếu, chọn trần batch theo VRAM trống và chuẩn bị trước một lô ảnh trên CPU. Lượt đo gộp cả ba thay đổi.
- Dùng lại danh sách WeMM của [mẫu 1.000 câu PinPoint](2026-12-26-wemm-pinpoint-1000.md). Đã đối chiếu nội dung, ID và thứ tự của 49.113 cặp một ảnh và 8.247 cặp hai ảnh. Chỉ chấm 57.360 cặp mới bằng Qwen3-VL-Reranker-2B và LoRA V10 đóng băng, với 80.496 dòng từ vựng. Không chạy lại Stage 1 hay đọc nhãn. Không dùng để chọn tham số hoặc nộp bài. Notebook đặt `valid_for_submission: false`.
- [Cấu hình WeMM](../../configs/wemm_trial.yaml) và [V10](../../configs/shared_qwen_lora_v10_d100.yaml). Giữ `cache_atol=0.03`, `cache_rtol=0.01`, bật `prefetch_images`. Trần ban đầu là 18.432 token và 48 cặp, tăng lên 27.648 và 72 khi trống từ 32 GiB, 36.864 và 96 khi trống từ 64 GiB. Yêu cầu RTX PRO 6000, BF16.
- SHA-256 của mã nguồn `d0a327318e58d3d36a0ca8f7b446e34765d85f0132e17d1e2586ae7a81e945a8`, dữ liệu replay `24370384fa02eb4278c9a695cb763a8ed400f4ff9c0efde1ae3822890b05b08a`. Đã tải lại và đối chiếu cả năm cell code trên Kaggle.

## Lệnh đã chạy

```powershell
python -B kaggle/build_wemm_pinpoint.py --owner thngtrnnhquc --replay outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint
kaggle kernels push -p outputs/wemm_pinpoint/replay --accelerator NvidiaRtxPro6000 -t 14400
```

## Kết quả

V1 chạy trong môi trường riêng chỉ suy luận, có marker `.cs419_eval_only` khi giải nén gallery. Sau khi push v1, bản cục bộ bổ sung đăng ký ID của toàn bộ corpus bằng `DatasetSplitGuard.register_eval_only` trước khi đo. Dựng lại từ bản này sẽ đổi SHA-256 nguồn.

Lượt gốc chấm 57.360 cặp trong 2.028 giây, tương đương 28,28 cặp/giây. Khi kiểm tra hai ảnh thất bại, lượt gốc tắt cache cho toàn bộ các lô còn lại. Lượt v1 bắt đầu với cache trống, còn lượt gốc dùng lại đặc trưng từ phép kiểm tra ban đầu trên 50 cặp. Thời gian lập chỉ mục không nằm trong phép so sánh.

Kaggle báo `CANCEL_ACKNOWLEDGED` cho v1 với lý do `Canceled by request.`. Khi kiểm tra, phiên v1 không có file đầu ra hay log lưu lại, luồng log trực tiếp cũng trống. Chưa xác định được phiên đã chấm bao nhiêu cặp. Không có số đo tốc độ, VRAM hoặc trạng thái cache của v1 để so sánh với lượt gốc.

## Chạy lại v2 ngày 26/12

Đã lấy lại nguyên notebook v1 bằng `kaggle kernels pull thngtrnnhquc/cs419-wemm-v10-vision-cache -p outputs/wemm_pinpoint/replay -m`. Sau hai lần CLI bị ngắt kết nối, đã kiểm tra Kaggle vẫn chỉ có v1, bỏ các trường metadata phụ `id_no`, `keywords`, `model_sources`, `dataset_sources` và dùng Kaggle SDK `api.kernels_push(d, 14400, 'NvidiaRtxPro6000')` với thư mục đóng gói tạm. [Phiên bản 2](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-v10-vision-cache/versions/2/log) đã vào hàng đợi, riêng tư và tắt Internet. Cả năm cell mã khớp v1, gồm cùng dữ liệu 57.360 cặp và cùng mã nguồn trước khi bổ sung đăng ký ID ở bản cục bộ.

## Kết quả từ log Thắng gửi khi chưa Quick Save được

Kaggle API báo v2 đã hủy và không có output. Đoạn log Thắng sao chép có báo cáo hoàn tất bên dưới. Chưa xác định được mã phiên của đoạn log. SHA-256 nguồn khớp mã v1/v2. Đã dựng lại dữ liệu replay từ các tệp gốc và xác nhận SHA-256 trùng `pairs_sha256`. Cấu hình, danh sách và thứ tự 57.360 cặp khớp lượt đối chứng.

| Đo riêng pha rerank V10 | [Lượt gốc](../../outputs/kaggle_runs/wemm_pinpoint_1000/cs419-wemm-pinpoint-1000.log) | Replay tối ưu |
| --- | ---: | ---: |
| Số cặp | 57.360 | 57.360 |
| Thời gian | 2.028 giây | 1.377,02 giây |
| Thông lượng | 28,28 cặp/giây | 41,66 cặp/giây |

Thông lượng tăng 47,3%, thời gian giảm 32,1%, tiết kiệm khoảng 10 phút 51 giây. Phép đo gộp ba thay đổi, không tách được đóng góp riêng của từng thay đổi. Không tính thời gian nạp model, lập chỉ mục hoặc tìm kiếm WeMM. PyTorch ghi nhận VRAM cấp phát đỉnh 10,33 GiB trong pha rerank. Không đo RAM đỉnh hoặc P95 từng query.

| Mốc số cặp tích lũy | Giây tích lũy | Cặp một ảnh trong đoạn | Cặp hai ảnh trong đoạn | Cặp/giây trong đoạn |
| ---: | ---: | ---: | ---: | ---: |
| 555 | 18 | 555 | 0 | 30,83 |
| 9.821 | 224 | 9.212 | 54 | 44,98 |
| 18.666 | 419 | 8.393 | 452 | 45,36 |
| 27.558 | 605 | 8.808 | 84 | 47,81 |
| 36.654 | 793 | 9.096 | 0 | 48,38 |
| 46.801 | 1.169 | 2.490 | 7.657 | 26,99 |
| 56.032 | 1.349 | 9.231 | 0 | 51,28 |
| 57.360 | 1.377 | 1.328 | 0 | 47,43 |

Số ảnh là số ảnh tham chiếu. Tốc độ từng đoạn tính theo mốc giây làm tròn. Đoạn từ 36.654 đến 46.801 tập trung 7.657/8.247 cặp hai ảnh. Những cặp này có thêm ảnh đầu vào và phải chấm trực tiếp. Tốc độ phục hồi ở đoạn một ảnh tiếp theo, phù hợp với việc cache một ảnh vẫn bật. Tỷ lệ đọc trúng là 15.301/44.010 = 34,77% trên số lượt tra đặc trưng sau khi gộp các đường dẫn trùng trong nhóm.

Logit trực tiếp và dùng cache ở cặp kiểm tra đầu tiên của từng nhóm được giữ lại dưới đây. Nhóm một ảnh đạt ngưỡng. Nhóm hai ảnh vượt ngưỡng nên dùng đường chấm trực tiếp của chính V10. Cảnh báo PEFT về torchao 0.10.0 chỉ vô hiệu hóa hỗ trợ lượng tử hóa torchao trong phiên BF16 này.

```text
V10: 89.5 GiB free, up to 36864 padded tokens / 96 pairs, prefetch_images=True
Vision parity 1 2.1332919597625732 2.1607401371002197 True
Vision parity 2 0.10871362686157227 0.19621062278747559 False
```

### Báo cáo cuối phiên do Thắng cung cấp

```json
{
  "source_sha256": "d0a327318e58d3d36a0ca8f7b446e34765d85f0132e17d1e2586ae7a81e945a8",
  "git_commit": "6c6b052f82cb186440cc681b64c2938c1d8079c6",
  "git_dirty": true,
  "pairs_sha256": "24370384fa02eb4278c9a695cb763a8ed400f4ff9c0efde1ae3822890b05b08a",
  "previous_source": "2039eb9bf9e10048934e3cfd2df92a31f68f8ada018a5415b4e8dcd2cfbf575b",
  "valid_for_submission": false,
  "labels_scored": false,
  "complete": true,
  "queries": 1000,
  "pairs": 57360,
  "seconds": 1377.017701045,
  "pairs_per_s": 41.65523795116815,
  "cache_by_refs": {"1": true, "2": false},
  "hits": 15301,
  "lookups": 44010,
  "tokens": 36864,
  "max_pairs": 96,
  "gpu": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
  "peak_vram_bytes": 11091754496,
  "reranker_parameters": 2016088064,
  "fallback_mode": false
}
```

TODO nếu lấy được `wemm_replay/p_yes_new.jsonl`, đối chiếu xác suất theo từng khóa query và ảnh với bản gốc, sau đó so thứ hạng. Chưa có bằng chứng rằng thứ hạng giữ nguyên. Phiên này không chấm nhãn hay đo mAP và Recall.
