# 26/12/2026 — WeMM + V10 trên PinPoint và tốc độ rerank

**WeMM + V10 đạt Overall 0,258488 trên 7.635 câu**, so với 0,248496 khi dùng Qwen ở Stage 1. Cả hai chấm 100 ứng viên theo cùng cách trộn. [Lượt Vision Cache](#vision-cache) đo riêng tốc độ trên mẫu 1.000 câu.

## Kết quả đủ tập

Thắng chạy hai notebook trên tài khoản `huytrnngl`, mỗi notebook một RTX PRO 6000, mất 120,1 và 120,7 phút. Kaggle không đọc nhãn. Nhóm chấm cục bộ trên 6.629 câu một ảnh và 1.006 câu hai ảnh, gallery 109.598 ảnh.

- Theo [ADR 0018](../decisions/0018-yaml-submission-trace.md#đánh-giá-pinpoint), PinPoint chỉ để báo cáo. Lúc chạy, nhóm dự kiến chọn theo val. Ngày 26/12 sau khi có điểm, Thắng bỏ điều kiện này và [chọn WeMM theo số công bố](../research/2026-12-25-wemm-embedding-trial.md). Giữ cấu hình [mẫu 1.000 câu](../../outputs/kaggle_runs/wemm_pinpoint_1000/compare.json).
- Commit `6c6b052` có thay đổi. SHA-256 nguồn `a2811eb5429b4c1b28a536c38d6e2b5a6a0bf5ad5b1b075410b9732482caae0a`.
- [WeMM](../../configs/wemm_v10.yaml) dùng `tencent/WeMM-Embedding-2B` bản `bbd6cd4bf52cfc6716f752a2df80b2706720bd95`, chỉ dẫn `mmeb`. [Qwen3-VL-Reranker-2B + V10](../../configs/shared_qwen_lora_v10_d100.yaml) chấm lại. Tổng sau cắt từ vựng là [3.956.665.152 tham số](../decisions/0027-wemm-v10.md#ngân-sách-suy-luận).

Hai phần dùng lại vector ảnh của mẫu và 329.701 điểm [V10](2026-12-24-reranker-lora-v10.md#đánh-giá-trên-toàn-bộ-pinpoint), chấm thêm 376.937 cặp. Lượt đầu dừng do kiểm tra cosine quá chặt, lượt thứ hai chạy đủ. Builder đã bỏ chế độ chia đôi và script so sánh dùng một lần đã gỡ.

| Cách xếp hạng | Overall | mAP@10 | Recall@10 | Recall@50 | NegRecall@10 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen, Stage 1 | 0,211691 | 0,177567 | 0,235553 | 0,412853 | 0,0894 |
| WeMM, Stage 1 | 0,223543 | 0,188950 | 0,245666 | 0,433378 | 0,0718 |
| Qwen, chỉ reranker | 0,246426 | 0,219430 | 0,274316 | 0,441282 | 0,0791 |
| WeMM, chỉ reranker | 0,252433 | 0,223524 | 0,279145 | 0,460115 | 0,0773 |
| Qwen + V10, sau trộn | 0,248496 | 0,221865 | 0,279961 | 0,446194 | 0,0832 |
| **WeMM + V10, sau trộn** | **0,258488** | 0,231770 | 0,287589 | 0,464060 | 0,0767 |

Chênh lệch WeMM trừ Qwen dùng bootstrap theo 1.058 nhóm ảnh tham chiếu.

| Độ đo | Qwen | WeMM | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| Overall Stage 1 | 0,2117 | 0,2235 | +0,0119 | [+0,0045; +0,0189] |
| Recall của 100 ứng viên | 0,4857 | 0,5117 | +0,0260 | [+0,0167; +0,0345] |
| Overall sau trộn | 0,2485 | 0,2585 | +0,0100 | [+0,0052; +0,0147] |
| Overall sau trộn, một ảnh tham chiếu | 0,2743 | 0,2850 | +0,0106 | [+0,0051; +0,0158] |
| Overall sau trộn, hai ảnh tham chiếu | 0,0782 | 0,0839 | +0,0057 | [+0,0004; +0,0124] |

- Overall tăng +0,0090 trên mẫu và +0,0100 trên toàn tập. WeMM tốt hơn ở 3.104 câu và kém hơn ở 2.537 câu. Hai danh sách 100 ứng viên trùng trung bình 43,4 ảnh.
- Nhóm hai ảnh chỉ đạt 0,0839. mAP@10 toàn tập 0,2318 thấp hơn mốc 0,290 trên slide 4.
- Khớp lại ngưỡng ảnh trùng không dùng nhãn (0,9667 và 0,9681) cho Overall 0,258480. Chấm lại các cặp cũ lệch tối đa 0,018 ở phần 1 và 0,025 ở phần 2. `gallery_missing` ghi hai ảnh thiếu trên Kaggle.

### Kiểm tra α 0,9

Sau lượt α 0,8, Thắng yêu cầu tính thêm duy nhất α 0,9 đã nêu trong [kết quả Visual](../decisions/0026-rerank-100-candidates.md#trọng-số-trộn-điểm-trên-visual). Chỉ báo cáo, không chọn α. Tính lại trên CPU từ điểm lưu sẵn khớp cả hai Overall ở α 0,8.

| | α 0,8 | α 0,9 | Chênh lệch | Khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| Qwen + V10 | 0,248496 | 0,249957 | +0,0015 | [−0,0001; +0,0029] |
| WeMM + V10 | 0,258488 | 0,258598 | +0,0001 | [−0,0015; +0,0015] |
| WeMM trừ Qwen | +0,0100 | +0,0086 | | [+0,0046; +0,0127] ở α 0,9 |

Khoảng tin cậy ở bảng này gom theo ảnh tham chiếu đầu tiên (1.158 nhóm), khác cách gom 1.058 nhóm ở trên. Script tính dùng một lần, không có trong repo.

### Tệp kết quả

- [Phần 1](../../outputs/kaggle_runs/wemm_pinpoint_full/part1/run.json), [phần 2](../../outputs/kaggle_runs/wemm_pinpoint_full/part2/run.json), [so sánh](../../outputs/kaggle_runs/wemm_pinpoint_full/compare.json).
- SHA-256 của `wemm_lists.npz`: phần 1 `318f4d5bffcc8526d3799e6ae316e4efbd0fc0f88be318d1d2d844f7dbe2698f`, phần 2 `16cd5eb39a6574e42a95f4c32ffc37aed85472012776391221b3a34f006a75bd`.
- [ZIP định dạng Codabench](../../outputs/kaggle_runs/wemm_pinpoint_full/export/codabench_submission.zip), SHA-256 `374ecffdbfaaf63736f88406120dfbad899de66b32e3d30c45070fd6df6f9b18`. Thắng yêu cầu bỏ nhãn cấm nộp khỏi tên file ngày 26/12. `pipeline_diagnostics.json` cạnh đó vẫn ghi `valid_for_submission: false`.

## Vision Cache

**Tốc độ rerank tăng từ 28,28 lên 41,66 cặp/giây.** Lượt đo thay đổi đồng thời cách kiểm tra cache theo số ảnh, cỡ lô theo VRAM và việc chuẩn bị trước một lô trên CPU. Chưa tách được tác động riêng hay xác nhận thứ hạng giữ nguyên.

Thắng dùng lại [1.000 câu PinPoint](../../outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint/wemm_stage1.jsonl), đối chiếu nội dung, ID và thứ tự 49.113 cặp một ảnh và 8.247 cặp hai ảnh. V10 đóng băng với 80.496 dòng từ vựng chấm 57.360 cặp. Không chạy lại Stage 1, đọc nhãn, đo mAP hay Recall. Lượt này chỉ đo hiệu năng, `valid_for_submission: false`.

| Đo riêng pha rerank V10 | [Lượt gốc](../../outputs/kaggle_runs/wemm_pinpoint_1000/cs419-wemm-pinpoint-1000.log) | Replay tối ưu |
| --- | ---: | ---: |
| Số cặp | 57.360 | 57.360 |
| Thời gian | 2.028 giây | 1.377,02 giây |
| Thông lượng | 28,28 cặp/giây | 41,66 cặp/giây |

Thông lượng tăng 47,3%, thời gian giảm 32,1% (10 phút 51 giây), chưa tính nạp model, lập index hay tìm kiếm WeMM. VRAM cấp phát đỉnh 10,33 GiB, chưa đo RAM đỉnh và P95 theo câu.

Lượt gốc dùng lại đặc trưng từ 50 cặp kiểm tra, sau đó tắt toàn bộ cache khi nhóm hai ảnh không đạt. Lượt mới bắt đầu với cache trống và chỉ giữ cache một ảnh, trúng 15.301/44.010 lượt tra (34,77%). Nhóm hai ảnh chấm trực tiếp bằng V10.

**Nguồn số đo.** [Kaggle v1](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-v10-vision-cache/versions/1/log) và [v2](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-v10-vision-cache/versions/2/log) đều báo hủy, không lưu đầu ra. Log Thắng gửi ghi hoàn tất, chưa xác định mã phiên. SHA-256 nguồn và dữ liệu khớp hai notebook. Thiếu `wemm_replay/p_yes_new.jsonl` để đối chiếu xác suất từng cặp và thứ hạng.

<details><summary>Cấu hình và lệnh Vision Cache</summary>

- [Cấu hình WeMM](../../configs/wemm_v10.yaml) và [V10](../../configs/shared_qwen_lora_v10_d100.yaml). Giữ `cache_atol=0.03`, `cache_rtol=0.01`, bật `prefetch_images`. Trần ban đầu là 18.432 token và 48 cặp, tăng lên 27.648 và 72 khi trống từ 32 GiB, 36.864 và 96 khi trống từ 64 GiB. Yêu cầu RTX PRO 6000, BF16.

```powershell
python -B kaggle/build_wemm_pinpoint.py --owner thngtrnnhquc --replay outputs/kaggle_runs/wemm_pinpoint_1000/wemm_pinpoint
kaggle kernels push -p outputs/wemm_pinpoint/replay --accelerator NvidiaRtxPro6000 -t 14400
```

Lấy lại v1 bằng `kaggle kernels pull thngtrnnhquc/cs419-wemm-v10-vision-cache -p outputs/wemm_pinpoint/replay -m`. Sau hai lần CLI ngắt kết nối, bỏ `id_no`, `keywords`, `model_sources`, `dataset_sources` và dùng `api.kernels_push(d, 14400, 'NvidiaRtxPro6000')`. V2 tắt Internet, cả năm cell mã khớp v1. Cả hai dùng `.cs419_eval_only` trước khi bản cục bộ bổ sung `DatasetSplitGuard.register_eval_only` cho toàn bộ ID, nên dựng lại sẽ đổi SHA-256 nguồn.

</details>

<details><summary>Thông lượng từng đoạn và log Thắng cung cấp</summary>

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

Các mốc giây làm tròn. Đoạn 36.654–46.801 có 7.657/8.247 cặp hai ảnh. Dưới đây là logit trực tiếp và qua cache của cặp kiểm tra đầu mỗi nhóm. Cảnh báo PEFT với torchao 0.10.0 chỉ ảnh hưởng hỗ trợ lượng tử hóa trong phiên BF16.

```text
V10: 89.5 GiB free, up to 36864 padded tokens / 96 pairs, prefetch_images=True
Vision parity 1 2.1332919597625732 2.1607401371002197 True
Vision parity 2 0.10871362686157227 0.19621062278747559 False
```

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

</details>
