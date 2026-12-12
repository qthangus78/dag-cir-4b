# 2026-12-12 — Chấm lại ảnh đích CIRR bằng Qwen 32B

- **Mục tiêu** Đo khả năng cứu các ca Qwen 32B từng chấm âm `target_hard` và mở rộng sang query khó theo S1 và reranker 8B.
- **Commit** `9e03a43`, cây làm việc có thay đổi.
- **Dữ liệu** CIRR train. Có 444 query từng bị chấm âm ảnh đích, khóa giữ nguyên shortlist cũ. Lô mining mới lấy 1.680 query từ các `img_set` chưa có trong cohort gốc 1.200 query. Kế hoạch chọn thêm 1.176 query sau mining, tổng 1.620 query.
- **Môi trường** Kaggle private, Internet Off, RTX PRO 6000. Mining dùng lại FAISS gallery S1 v4 và hai checkpoint BGE S1, Qwen3-VL-Reranker 8B đã khóa revision. Chấm ảnh dùng Qwen3-VL-32B-Instruct. Thời gian và VRAM thực tế chờ manifest.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Các nhãn là đề xuất ngoại tuyến.

## Cách chấm và chọn query

Trong ba notebook v1, Qwen trích các câu hỏi quan sát gắn với câu sửa ở cấp query. Mỗi ảnh được hỏi cùng tập câu hỏi. Code suy ra nhãn từ các câu trả lời có bằng chứng, giữ ca không đủ quan sát hoặc lỗi định dạng là `uncertain`. Ảnh đích qua đúng prompt của các ứng viên, ẩn vai trò ảnh đích và điểm retrieval. Nếu chưa dương, thử lại tối đa ba lượt, đổi hướng kiểm tra và lên 896 px ở hai lượt sau. Các ứng viên được chấm với chế độ đã dùng ở lần cuối của ảnh đích. Nếu ảnh đích vẫn chưa dương, giữ ảnh đích chính thức là dương và chuyển nhãn đề xuất của các ảnh khác sang `uncertain`.

Mã cập nhật thêm Direct độc lập để kiểm soát sai lệch do bước sinh câu hỏi. Direct chỉ nhận caption gốc, ảnh tham chiếu và ảnh cần chấm. Điều kiện không qua kiểm tra thì chạy Direct từ lượt đầu. Khi có điều kiện, lượt đầu dùng câu hỏi quan sát và Direct kiểm chéo ở lượt sau, kể cả khi ảnh đích đã được chấm dương. Nếu chỉ Direct cứu được ảnh đích, dùng Direct cho cả shortlist. Nếu hai nhánh cùng chấm dương ảnh đích ngay lần đầu mỗi nhánh, dùng câu hỏi chung và chạy Direct kiểm chéo các ứng viên bị chấm âm hoặc chưa rõ. Hai nhánh mâu thuẫn thì giữ `uncertain`. Lỗi định dạng và U giữ nguyên, không phân xử bằng log-prob. Mỗi query có tối đa bốn lượt chấm ảnh đích như cũ. Bộ theo dõi dùng builder hiện hành khi khóa các query mới. Ba phiên v1 trên Kaggle vẫn là phiên đã gửi trước thay đổi này.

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

| Notebook v1 | Query | Trạng thái tại lần đẩy |
| :--- | ---: | :--- |
| [Mining S1 và 8B](https://www.kaggle.com/code/thngtrnnhquc/cirr-hard-mining-s1-rerank8b/versions/1/log) | 1.680 quét | Kaggle đã nhận |
| [Thắng 01](https://www.kaggle.com/code/thngtrnnhquc/cirr-anchor-rejudge-32b-thang-01/versions/1/log) | 148 chấm lại | Kaggle đã nhận |
| [Phúc 01](https://www.kaggle.com/code/ducphuc16/cirr-anchor-rejudge-32b-phuc-01/versions/1/log) | 148 chấm lại | Kaggle đã nhận |
| [Kim 01](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-rejudge-32b-kim-01/versions/1/log) | 148 chấm lại | Kaggle đã nhận |

Bộ theo dõi chờ ZIP mining rồi xác minh roster, hạng, ảnh đích, checkpoint nguồn và provenance CIRR train trước khi đẩy sáu lô mới, dự kiến 196 query/lô. Chạy tối đa hai phiên đã gửi mỗi tài khoản, tính cả phiên còn ở hàng chờ. Trạng thái mới nằm ở `artifacts/kaggle/cirr-hard-anchor-v1/fresh-launch.log` và biên nhận từng phiên nằm trong `fresh-receipts/`.

Chưa có metric từ Qwen 32B cho đợt này. Khi có artifact, đo số ảnh đích qua từ lượt đầu hoặc sau từng lượt retry, tỷ lệ nhóm còn chờ, số nhãn âm giữ được và precision theo nhãn người rà.
