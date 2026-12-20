# 2026-12-18 — Chấm LoRA v5 trên PinPoint bằng RTX cloud

- **Người chạy** Codex theo yêu cầu của người dùng trên tài khoản Kaggle riêng tư của Bảo.
- **Câu hỏi** Bản trộn điểm dùng LoRA đã chọn trên CIRR đạt kết quả nào khi chấm một lần trên 7.635 truy vấn PinPoint?
- **Commit** `c85e9af`, cây mã có thay đổi. Notebook v1 có SHA-256 `8cb89552269460d12cce851d679b69725637703a0b1b700d09621bc811a8391b`.
- **Cấu hình** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), [LoRA v5](2026-12-17-reranker-lora-7h.md) bước 1.953. SHA-256 trọng số `3c77965965b3cca7b9220d7c8f64234f66da66a6d455abdb2c237e5bcde84665`. Mã hóa truy vấn theo lô 32, 4 luồng đọc ảnh. Chấm 50 ứng viên/truy vấn, gom tối đa 4 truy vấn trước khi chia lô theo token.
- **Dữ liệu** [Gallery CPU v1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-gallery/versions/1/log) hoàn tất. PinPoint tại `059d6e4`, 109.598/109.600 ảnh, hai lỗi HTTP 403. [Manifest](../../outputs/kaggle_pinpoint/bao-gallery-result/pinpoint_gallery/pinpoint_gallery_manifest.json).
- **Phần cứng yêu cầu** RTX PRO 6000 có BF16 native trên Kaggle, Internet tắt. CPU chuẩn bị gallery riêng. Bài thử trước đó trên RTX 4050 dùng mô hình thu nhỏ và ảnh tổng hợp, không dùng để ước lượng tốc độ PinPoint.
- **Chế độ** Dừng nếu có fallback hoặc kiểm kê khác 3.554.374.656 tham số. Bản xuất nghiên cứu có `valid_for_submission: false`.
- **Phạm vi** Đã có điểm trộn trên 7.635 truy vấn. Điểm tập con v3 được ghi riêng bên dưới. Không sử dụng điểm để tinh chỉnh. [GPU v1](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5/versions/1/log).

Lượt này được phép chấm riêng theo yêu cầu nghiên cứu ngày 18/12, khi nhóm còn áp dụng quy ước nội bộ khóa một phương pháp. Tệp khóa và số liệu của phương pháp đã khóa được giữ nguyên. Việc dùng số liệu riêng này trong báo cáo chính thức chưa có xác nhận của TA tại thời điểm chạy. Các lượt mới áp dụng [ADR 0016](../decisions/0016-pinpoint-evaluation.md).

## Lệnh đã chạy

```powershell
kaggle kernels push -p outputs/kaggle_pinpoint/bao-gallery --timeout 21600
python kaggle/build_pinpoint_shared_qwen.py --owner bonguynvnl --lora-v5 --v5-research-report
kaggle kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-lora-v5 --accelerator NvidiaRtxPro6000 --timeout 25080
```

## Kết quả Frozen v5 trên toàn bộ PinPoint

**Overall đạt 0,227240 (22,724%) trên 7.635 truy vấn.** Đã đối chiếu dòng log `Frozen v5 research metrics` với [pinpoint_metrics.json](../../outputs/kaggle_pinpoint/results/bao-v5-full-7635/pinpoint_shared_qwen/pinpoint_metrics.json) của [notebook chạy tiếp](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5-resume). Đây là điểm trộn (`fused`) dành riêng cho nghiên cứu, `valid_for_submission: false`.

[run.json](../../outputs/kaggle_pinpoint/results/bao-v5-full-7635/pinpoint_shared_qwen/run.json) ghi commit `c85e9af`, `git_dirty: true`, `complete: true`, `fallback_mode: false`. Đã kiểm tra SHA-256 của Stage 1, Stage 2 và tệp metric. SHA-256 của [stage2.jsonl](../../outputs/kaggle_pinpoint/results/bao-v5-full-7635/pinpoint_shared_qwen/stage2.jsonl) toàn tập là `d5b43e9d09cc9893df697cdfb309f40418353ed61acea9c0a29f7a3ee3094cb5`.

Mỗi truy vấn có 50 ảnh khác nhau. Cả 381.750 cặp đều có `stage1_score`, `rerank_score`, `clone_penalty` và `final_score` trong `candidates`. Điểm `rerank_score` khớp `p_yes` theo ID ảnh. Thứ tự `image_ids` khớp với `predictions.jsonl` và `pinpoint_results_fused.json` trên toàn tập.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,314473 | 0,220322 | 0,197201 | 0,202590 | 0,211112 |
| Recall | 0,054890 | 0,175205 | 0,251272 | 0,347970 | 0,412605 |
| HitRate | 0,31447 | 0,53189 | 0,60602 | 0,68003 | 0,72574 |

| Chỉ số chẩn đoán | Giá trị |
| --- | ---: |
| `mAP@10_no_hn` | 0,2012 |
| `Delta_mAP_pct` | 2,026% |
| `NegRecall@10` | 0,05445 |
| `Ling_Sens` | 0,2127 |

Theo [công thức CS419](../../src/evaluation/metrics.py), trọng số cho K = 1, 5, 10, 25, 50 lần lượt là 30%, 20%, 20%, 15%, 15%. Từ các giá trị đã làm tròn trong bảng, mAP có trọng số M = 0,2399018 và Recall có trọng số R = 0,21584865. Trung bình điều hòa `2MR / (M + R)` ≈ 0,227240498, khớp với `Overall_Score` trong log khi làm tròn đến 6 chữ số thập phân.

## Kết quả tập con v3

[Bản lưu Version 3](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5/versions/3) có 7.635 dòng Stage 1 và 3.472 dòng Stage 2. Mỗi truy vấn đã chấm có 50 ứng viên khác nhau, dùng `lora_v5:holistic` và không có fallback. Mã băm SHA-256 của Stage 1 là `2a8e49142b169f4f5701653bacc055c69d4946b7d6c42f8c1e4c8d4bfdca4e6c` và của Stage 2 là `3a092d64bea9381322288424872612aa1e272a896b7ec6c1f541a210a6965ac2`.

[Notebook Kaggle CPU](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-v5-partial-3472/versions/1) dùng lại mã nguồn `1bc6369135e93db9960c9f4f51739eb6093c864714201f6bdbd76444d5806b10` của phiên v5 và chỉ tính điểm trộn theo yêu cầu. Bộ chấm đối chiếu mã băm dữ liệu và thứ tự 3.472 ID đầu tiên, kiểm tra top 50 rồi gọi `evaluate_predictions` với nhãn của đúng 3.472 ID này. Không suy luận lại hoặc điều chỉnh tham số. Đây là tập con theo thứ tự ID, không lấy mẫu ngẫu nhiên. Không so sánh trực tiếp với số liệu toàn tập hoặc dùng làm kết quả nộp.

| Metric | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 38,36% | 26,27% | 22,93% | 23,36% | 24,48% |
| Recall | 6,50% | 19,96% | 28,81% | 39,75% | 47,39% |
| HitRate | 38,36% | 63,97% | 72,67% | 80,27% | 84,07% |

**Overall trên tập con** đạt 0,265178. [File kết quả](../../outputs/kaggle_pinpoint/results/partial-3472/partial_3472_DO_NOT_SUBMIT.json) có `complete: false` và `valid_for_submission: false`.

## Hiệu năng và trạng thái

- Phiên tương tác v3 chạy trên RTX PRO 6000 Blackwell Server Edition. Lập chỉ mục ngoại tuyến mất 1.080,4454 giây. Mã hóa truy vấn mất 91,745 giây, đỉnh VRAM 9,857 GiB. Tìm kiếm Stage 1 mất 208,069 giây. Hiệu chỉnh tổng hợp chọn giới hạn 32 cặp và 16.384 token.
- Phiên GPU v1 ban đầu và [phiên chạy tiếp](https://www.kaggle.com/code/bonguynvnl/cs419-pinpoint-lora-v5-resume/versions/1) có trạng thái `CANCEL_ACKNOWLEDGED` khi kiểm tra. Phiên chạy tiếp yêu cầu khớp mã băm run.json và stage2.jsonl của v3 trước khi dùng lại đầu ra.
- Phiên hoàn tất dùng lại 3.472 truy vấn và chấm thêm 4.163 truy vấn trên RTX PRO 6000 Blackwell Server Edition. Riêng 4.163 truy vấn mới có độ trễ Stage 2 trung bình 1.755,506 ms, P95 2.482,193 ms, RAM đỉnh 5.355,82 MiB và VRAM đỉnh 9.706,97 MiB theo profiler.
- Trên cả 7.635 truy vấn, thời gian chấm lại và trộn điểm theo `rerank_fusion_ms` trung bình 1.676,895 ms/truy vấn, P95 2.452,39 ms. Thời gian này đã chia đều theo lô và không bao gồm lập chỉ mục, mã hóa truy vấn hoặc tìm kiếm Stage 1.

```powershell
python kaggle/build_pinpoint_shared_qwen.py --owner bonguynvnl --slug cs419-pinpoint-lora-v5-resume --lora-v5 --v5-research-report --resume-from bonguynvnl/cs419-pinpoint-lora-v5 --output outputs/kaggle_pinpoint/resume-v3
# Bản gửi có thêm bước kiểm tra Version 3 trước khi chấm.
kaggle kernels push -p outputs/kaggle_pinpoint/resume-v3/cs419-pinpoint-lora-v5-resume --accelerator NvidiaRtxPro6000 --timeout 25080
kaggle kernels push -p outputs/kaggle_pinpoint/cs419-pinpoint-v5-partial-3472 --timeout 1200
kaggle kernels output bonguynvnl/cs419-pinpoint-lora-v5-resume -p outputs/kaggle_pinpoint/results/bao-v5-full-7635 --file-pattern '^(?:.*/)?(?:run\.json|pinpoint_metrics\.json|pinpoint_results_fused\.json|predictions\.jsonl|stage[12]\.jsonl)$' --page-size 100 -q
```

## Căn cứ chọn batch

V5 có giới hạn 32 cặp và 16.384 token, đỉnh VRAM cấp phát khi đánh giá CIRR là 8.695,25 MiB. VRAM khi train còn chứa gradient và trạng thái optimizer. Notebook thử lần lượt 32, 50, 64, 100, 128 và 200 cặp trên ảnh tổng hợp. Chọn thông lượng cao nhất trong giới hạn bộ nhớ, ghi riêng thời gian đo thử. Khi gặp OOM, giảm giới hạn và chạy lại cùng nhóm truy vấn. Mọi truy vấn vẫn nhận đủ 50 điểm. Với batch nhiều truy vấn, độ trễ Stage 2 là thời gian chia đều cho từng truy vấn trong nhóm.
