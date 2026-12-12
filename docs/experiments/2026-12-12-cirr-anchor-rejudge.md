# 2026-12-12 — Chấm lại ảnh đích CIRR bằng Qwen 32B

- **Mục tiêu** Đo khả năng cứu các ca Qwen 32B từng chấm âm `target_hard` và mở rộng sang query khó theo S1 và reranker 8B.
- **Commit** `9e03a43`, cây làm việc có thay đổi.
- **Dữ liệu** CIRR train. Ba notebook chấm lại 444 query từng bị chấm âm ảnh đích và giữ nguyên shortlist cũ. Lô mining lấy 1.680 query từ các `img_set` chưa có trong cohort gốc 1.200 query. Pool 1.176 query khó sau mining là đầu vào của đợt chọn 1.080 query để chấm tiếp.
- **Môi trường** Kaggle private, Internet Off. Manifest của ba notebook chấm và notebook mining xác nhận NVIDIA RTX PRO 6000 Blackwell Server Edition. Mining dùng lại FAISS gallery S1 v4 và checkpoint BGE S1, Qwen3-VL-Reranker 8B đã khóa revision. Chấm ảnh dùng Qwen3-VL-32B-Instruct.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Các nhãn là đề xuất ngoại tuyến.

## Cách chấm và chọn query

Trong ba notebook v1, Qwen trích các câu hỏi quan sát gắn với câu sửa ở cấp query. Mỗi ảnh được hỏi cùng tập câu hỏi. Code suy ra nhãn từ các câu trả lời có bằng chứng, giữ ca không đủ quan sát hoặc lỗi định dạng là `uncertain`. Ảnh đích qua đúng prompt của các ứng viên, ẩn vai trò ảnh đích và điểm retrieval. Nếu chưa dương, thử lại tối đa ba lượt, đổi hướng kiểm tra và lên 896 px ở hai lượt sau. Các ứng viên được chấm với chế độ đã dùng ở lần cuối của ảnh đích. Nếu ảnh đích vẫn chưa dương, giữ ảnh đích chính thức là dương và chuyển nhãn đề xuất của các ảnh khác sang `uncertain`.

Sau ba phiên v1, đợt Direct-first của Kim đưa lượt Direct lên trước và chạy riêng trên 270 query còn cần rà. Đợt 1.080 query dùng Source-ID rồi Direct few-shot, chỉ kích hoạt checklist retry khi ảnh đích bị chấm âm. Các bundle checklist mới tạo sau hậu kiểm dùng một lượt checklist đầu và tối đa hai retry. [Direct-first](2026-12-12-cirr-anchor-direct-first-kim.md) · [Few-shot và giới hạn retry](2026-12-12-cirr-few-shot-checklist-retry-1080.md)

Với query mới, S1 lấy 20 ảnh rồi reranker 8B chấm pool thật. Ưu tiên S1 thiếu đích trong top 20, hai model cùng trượt top 8, bất đồng tại top 8, rồi các ca trượt hoặc bất đồng top 1. Khi S1 bỏ sót ảnh đích, log để trống hạng 8B của ảnh đích. Ảnh đích ngoài shortlist được đưa qua ca đối chứng riêng, giữ nguyên tám ảnh shortlist 6+2.

## Lệnh

```powershell
python -B kaggle/build_cir_hard_mining.py --output artifacts/kaggle/cirr-hard-anchor-v1/mining
kaggle -W kernels push -p artifacts/kaggle/cirr-hard-anchor-v1/mining --accelerator NvidiaRtxPro6000 --timeout 12600
python -B kaggle/build_cir_anchor_rejudge.py --output artifacts/kaggle/cirr-hard-anchor-v1
kaggle -W kernels push -p <thu-muc-lo> --accelerator NvidiaRtxPro6000 --timeout 16200
pwsh -NoProfile -ExecutionPolicy RemoteSigned -File kaggle/watch_cir_anchor_wave.ps1 -Bundle artifacts/kaggle/cirr-hard-anchor-v1 -MaxConcurrent 2
```

## Trạng thái

| Notebook v1 | Query | Trạng thái kiểm chứng |
| :--- | ---: | :--- |
| [Mining S1 và 8B](https://www.kaggle.com/code/thngtrnnhquc/cirr-hard-mining-s1-rerank8b/versions/1/log) | 1.680 quét | Đủ 33.600 cặp rerank và 13.440 dòng shortlist |
| [Thắng 01](https://www.kaggle.com/code/thngtrnnhquc/cirr-anchor-rejudge-32b-thang-01/versions/1/log) | 148 chấm lại | ZIP hoàn tất, 69 ảnh đích được chấm dương |
| [Phúc 01](https://www.kaggle.com/code/ducphuc16/cirr-anchor-rejudge-32b-phuc-01/versions/1/log) | 148 chấm lại | ZIP hoàn tất, 45 ảnh đích được chấm dương |
| [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-rejudge-32b-kim-01/versions/1/log) | 148 chấm lại | ZIP hoàn tất, 60 ảnh đích được chấm dương |

Ba ZIP chấm lại có CRC và checksum thành phần hợp lệ. Sau lượt cuối, có 174/444 ảnh đích chấm dương, 123 âm và 147 chưa rõ trước quy tắc giữ nhãn chính thức. Mỗi notebook mất khoảng 69–74 phút, với VRAM giữ đỉnh khoảng 69–70 GiB. [Ba ZIP chấm lại](../../artifacts/kaggle/cirr-hard-anchor-v1/historical-output/)

Từ ZIP mining, đợt sau chọn 1.080 query và chạy sáu notebook, mỗi notebook 180 query. Kết quả của đợt này được ghi riêng theo cấu hình thực tế. [ZIP mining](../../artifacts/kaggle/cirr-hard-anchor-v1/mining-output/cirr-s1-mining-review.zip) · [Kết quả 1.080 query](2026-12-12-cirr-few-shot-checklist-retry-1080.md)
