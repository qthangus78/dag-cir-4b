# 2026-12-14 — Inference PinPoint đủ 7.635 query với Qwen dùng chung

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-shared-qwen` v1)
- **Câu hỏi / giả thuyết:** Sinh xếp hạng top 50 cho toàn bộ PinPoint bằng phương pháp của `configs/shared_qwen_huy_phuc.yaml`, từ commit sạch, để nhóm chấm được khi đã chốt phương pháp.
- **Commit:** `33bf254` (sạch, `git_dirty: false`). Source SHA-256 `9ce6bf19…7289`.
- **Config:** `configs/shared_qwen_huy_phuc.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`: 7.635 query, trong đó 1.006 query có hai ảnh tham chiếu. Gallery có 109.598/109.600 ảnh. Hai ảnh CDN trả 403 (`1269714d…`, `a5b5625b…`) và nằm trong `gallery_missing`. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, bf16, tắt Internet. Chạy tiếp từ smoke, dùng lại index gallery mà [lượt smoke](#kiểm-tra-20-truy-vấn-và-dựng-index) đã sinh.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số. Không query nào có `fallback`.
- **Trạng thái xuất:** `complete: true`, `labels_scored: false`. `valid_for_submission: false` vì đây là xếp hạng phục vụ đánh giá cục bộ, không phải bản nộp Codabench.
- **Phạm vi báo cáo:** Mới có xếp hạng, chưa có metric. `scripts/score_pinpoint.py` chưa chạy, vì lần chấm đầu tiên sẽ khóa phương pháp cho cả nhóm tới 23/12.

## Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --resume-from tnina2612/cs419-pinpoint-shared-qwen-smoke
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.536.942.080 (PASS ≤ 4B) |
| Encode query | 96 s (79 query/s, batch 32), VRAM đỉnh 9,8 GiB |
| Tìm kiếm Stage 1 | 176 s cho 7.635 query (FAISS FlatIP, khoảng 23 ms/query) |
| Verifier và trộn điểm, trung bình / P50 / P95 | 1.397 / 1.335 / 1.982 ms mỗi query |
| Indexing offline (từ smoke) | 1.090 s cho 109.598 ảnh |
| Nạp model và audit | 912 s |
| Tổng thời gian notebook | 197,9 phút |

Output: `stage2.jsonl` (112 MB), `predictions.jsonl`, `pinpoint_results_fused.json` (7.635 khóa dạng `00001`, mỗi khóa đúng 50 ID) và `run.json`. `stage2_sha256` = `62df69b4…f5d2`. `check_run` trong `scripts/score_pinpoint.py` chấp nhận lượt chạy này (đã kiểm trên máy, không nạp nhãn).

## Nhận xét

- **Verifier per-condition không kích hoạt trên PinPoint.** `route` của cả 7.635 query là `gate_disabled:holistic`. Bộ tách `explicit-image-roles-v1` chỉ tách điều kiện khi câu mô tả nêu đích danh từng ảnh. Cả 1.006 query hai ảnh đều bị xếp `ambiguous_clause_reference`, vì câu chữ PinPoint dùng "this look", "the image", ví dụ "Design a bedroom that matches this outfit's vibe". Kết luận này chỉ dựa trên câu mô tả, không dùng nhãn. Vì vậy phương pháp thực chạy trên PinPoint gồm Stage 1, verifier holistic và trộn điểm. Báo cáo phải mô tả đúng như vậy (CR-06).
- Có một số đoạn chậm hơn bình thường, khoảng 1,9–2,0 s/query trong khoảng query 5.000–5.800. Nhiều khả năng do ảnh lớn hoặc nghẽn I/O. Không ảnh hưởng kết quả.

## Bước tiếp theo

- Nhóm quyết định thời điểm chấm bằng `scripts/score_pinpoint.py`. Nên chấm sau khi chốt cấu hình ngày 16/12, vì lần chấm đầu tiên sẽ khóa phương pháp.
- Nếu muốn per-condition có tác dụng trên PinPoint, cần một bộ tách điều kiện khác, rồi kiểm trên CIRR hoặc dữ liệu không phải PinPoint, không dò bằng nhãn PinPoint. Thay đổi này đổi phương pháp, nên phải xong trước khi chấm.

## Kiểm tra 20 truy vấn và dựng index

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-shared-qwen-smoke` v1)
- **Câu hỏi / giả thuyết:** Pipeline PinPoint offline chạy được hết trên Kaggle, từ gallery mirror tới index, Stage 1, verifier và trộn điểm, mà không cần Internet và không nạp nhãn. Đồng thời đo thời gian để ước lượng lượt chạy đủ.
- **Commit:** `d800681` (bẩn). Đây là code trước commit `33bf254`. Hash code xếp hạng của hai bản trùng nhau, nên lượt chạy đủ dùng lại được index gallery.
- **Config:** `configs/shared_qwen_huy_phuc.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`. Chạy 20 query đầu trên toàn bộ gallery, gồm 109.598/109.600 ảnh. Hai ảnh bị CDN trả 403 và không phải ảnh tham chiếu. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, 94,97 GiB, bf16, tắt Internet.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số (88,4% ngân sách 4B).
- **Trạng thái xuất:** `valid_for_submission: false`, `complete: false` vì đây là tập con 20 query và chạy từ code bẩn.
- **Phạm vi báo cáo:** Chỉ kiểm tra kỹ thuật và thời gian. Không có metric vì không chấm nhãn.

### Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --slug cs419-pinpoint-shared-qwen-smoke --query-limit 20
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen-smoke" --accelerator NvidiaRtxPro6000 --timeout 32400
```

### Kết quả

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.536.942.080 (PASS ≤ 4B) |
| Stage 2 trung bình / truy vấn | 1.315 ms (20 query, gồm verifier và trộn điểm) |
| VRAM đỉnh khi index | 8,2 GiB |
| Indexing offline | 1.090 s cho 109.598 ảnh (100,6 ảnh/s), FAISS FlatIP 2.048 chiều |
| Tổng thời gian notebook | 33,1 phút, gồm 14 phút nạp model, giải nén và audit |

Output gồm `gallery/` (index 0,9 GB), `stage1.jsonl`, `stage2.jsonl`, `predictions.jsonl`, `pinpoint_results_fused.json` và `run.json`. Không có dòng fallback nào.

### Nhận xét

- Pipeline chạy hết các bước mà không lỗi. 20/20 query có 50 ứng viên sau khi trộn điểm.
- Ước lượng lượt chạy đủ: 7.635 × 1,3 s ≈ 2,8 giờ cho Stage 2, cộng phần encode query. Thời gian này nằm trong giới hạn 9 giờ.

### Bước tiếp theo

- Đã đẩy lượt chạy đủ `tnina2612/cs419-pinpoint-shared-qwen` v1 từ commit sạch `33bf254`, có `--resume-from` smoke để dùng lại index.
- Chưa chạy `scripts/score_pinpoint.py`. Lần chấm đầu tiên sẽ khóa phương pháp tới 23/12.
