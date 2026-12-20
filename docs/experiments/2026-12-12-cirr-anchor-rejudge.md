# 2026-12-12 — Chấm lại ảnh đích CIRR bằng Qwen 32B

- **Mục tiêu** Đo khả năng cứu các ca Qwen 32B từng chấm âm `target_hard` và mở rộng sang query khó theo S1 và reranker 8B.
- **Commit** `9e03a43`, cây làm việc có thay đổi.
- **Dữ liệu** CIRR train. Ba notebook chấm lại 444 query từng bị chấm âm ảnh đích và giữ nguyên shortlist cũ. Lô mining lấy 1.680 query từ các `img_set` chưa có trong cohort gốc 1.200 query. Pool 1.176 query khó sau mining là đầu vào của đợt chọn 1.080 query để chấm tiếp.
- **Môi trường** Kaggle private, Internet Off. Manifest của ba notebook chấm và notebook mining xác nhận NVIDIA RTX PRO 6000 Blackwell Server Edition. Mining dùng lại FAISS gallery S1 v4 và checkpoint BGE S1, Qwen3-VL-Reranker 8B đã khóa revision. Chấm ảnh dùng Qwen3-VL-32B-Instruct.
- **Trạng thái xuất** `train_eligible: false` và `valid_for_submission: false`. Các nhãn là đề xuất ngoại tuyến.

## Cách chấm và chọn query

Trong ba notebook v1, Qwen trích các câu hỏi quan sát gắn với câu sửa ở cấp query. Mỗi ảnh được hỏi cùng tập câu hỏi. Code suy ra nhãn từ các câu trả lời có bằng chứng, giữ ca không đủ quan sát hoặc lỗi định dạng là `uncertain`. Ảnh đích qua đúng prompt của các ứng viên, ẩn vai trò ảnh đích và điểm retrieval. Nếu chưa dương, thử lại tối đa ba lượt, đổi hướng kiểm tra và lên 896 px ở hai lượt sau. Các ứng viên được chấm với chế độ đã dùng ở lần cuối của ảnh đích. Nếu ảnh đích vẫn chưa dương, giữ ảnh đích chính thức là dương và chuyển nhãn đề xuất của các ảnh khác sang `uncertain`.

Sau ba phiên v1, đợt Direct-first của Kim đưa lượt Direct lên trước và chạy riêng trên 270 query còn cần rà. Đợt 1.080 query dùng Source-ID rồi Direct few-shot, chỉ kích hoạt checklist retry khi ảnh đích bị chấm âm. Các bundle checklist mới tạo sau hậu kiểm dùng một lượt checklist đầu và tối đa hai retry. [Direct-first](#direct-first-trên-270-truy-vấn-còn-lại) · [Few-shot và giới hạn retry](2026-12-12-cirr-few-shot-checklist-retry-1080.md)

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

## Direct-first trên 270 truy vấn còn lại

Codex gửi hai notebook bằng tài khoản Kaggle của Kim. Mục tiêu là đo số ảnh đích được Qwen3-VL-32B-Instruct xác minh sau khi bản sinh điều kiện trước vẫn chấm âm hoặc chưa rõ.

- Commit `9e03a4388b2559f9496e32b72f7e1819ac0632d3` với cây Git có thay đổi. Mỗi notebook đóng gói mã Python và config riêng, được kiểm tra SHA-256 trước khi gửi.
- Tập CIRR train gồm đúng 270 query có `needs_review=true` trong ba output đã hoàn thành của đợt 444 query. Trong số đó có 123 ảnh đích bị chấm âm và 147 ảnh đích ở trạng thái `uncertain`. Giữ tám ảnh shortlist gốc cho mỗi query và phân tách các query cùng `img_set` vào hai phiên.
- Giao thức `direct-first-v1` tối đa một lượt đầu và ba retry có ảnh cho ảnh đích. Sinh điều kiện text tối đa một lần khi Direct chưa xác minh được. Ảnh lần đầu có cạnh giới hạn 672 px, lượt kiểm tra chi tiết dùng 896 px.
- Cấu hình yêu cầu Qwen3-VL-32B-Instruct BF16 trên NVIDIA RTX PRO 6000, batch chính 8, batch kiểm lại 2 và giới hạn 16.200 giây mỗi notebook.
- Nhãn đề xuất offline có `train_eligible=false` và `valid_for_submission=false`.

### Lệnh đã chạy

```powershell
kaggle -W kernels push -p artifacts/kaggle/cirr-anchor-rejudge-kim-pending/kim-pending-01 --accelerator NvidiaRtxPro6000 --timeout 16200
kaggle -W kernels push -p artifacts/kaggle/cirr-anchor-rejudge-kim-pending/kim-pending-02 --accelerator NvidiaRtxPro6000 --timeout 16200
```

### Trạng thái

| Notebook | Số query | Nhãn ảnh đích ở bản cũ | Kaggle đã nhận lúc UTC+7 |
| --- | ---: | --- | --- |
| [Kim 01, v1](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-direct-first-32b-kim-pending-01/versions/1/log) | 135 | 64 âm, 71 chưa rõ | 05:57:24 |
| [Kim 02, v1](https://www.kaggle.com/code/thienkimtranvan/cirr-anchor-direct-first-32b-kim-pending-02/versions/1/log) | 135 | 59 âm, 76 chưa rõ | 05:57:31 |

Kế hoạch chọn query, hash ba ZIP đầu vào và biên nhận gửi notebook nằm tại `artifacts/kaggle/cirr-anchor-rejudge-kim-pending/`.

### Kết quả đã xác minh

Hai notebook hoàn tất. Hai ZIP đầu ra khớp checksum trong manifest, bao phủ đúng 270 query và đủ 2.160 cặp shortlist gốc. Các số dưới đây là số đo thực trên Qwen3-VL-32B-Instruct với 33.357.390.064 tham số.

| Notebook | Ảnh đích chấm dương | Ảnh đích chấm âm | Ảnh đích chưa rõ | Thời gian chạy | VRAM reserved đỉnh |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kim 01 | 46/135 | 83 | 6 | 56 phút 24 giây | 70,36 GiB |
| Kim 02 | 40/135 | 89 | 6 | 53 phút 24 giây | 70,54 GiB |
| Tổng | 86/270 (31,85%) | 172 | 12 | — | — |

Trong 86 ảnh đích được xác minh, 26 qua Direct ngay lượt đầu và 60 qua sau retry. Lượt chốt dương dùng Direct cho 81 ca và dùng kiểm thuộc tính cho 5 ca. Tổng cộng có 903 lượt chấm ảnh đích, 244 lượt sinh điều kiện bằng text và 602 lượt chấm ứng viên. Trong 1.890 ứng viên ngoài ảnh đích, có 72 dương, 507 âm và 1.311 chưa rõ theo đề xuất. Cả 184 query chưa xác minh được ảnh đích tiếp tục ở hàng rà.

Với 123 ảnh đích bị bản cũ chấm âm, bản mới xác minh được 35. Với 147 ảnh đích mà bản cũ chấm `uncertain`, bản mới xác minh được 51. Quy trình nối tiếp hai bản xác minh tổng cộng 260/444 ảnh đích (58,56%), gồm 174 ca từ bản cũ và 86 ca bổ sung từ bản mới. Direct-first chỉ được chạy trên 270 ca bản cũ đưa vào hàng rà, nên tỷ lệ 31,85% có mẫu số khác tỷ lệ 174/444 của bản cũ.

Hai ZIP nằm trong các thư mục `output-01/` và `output-02/` dưới `artifacts/kaggle/cirr-anchor-rejudge-kim-pending/`.
