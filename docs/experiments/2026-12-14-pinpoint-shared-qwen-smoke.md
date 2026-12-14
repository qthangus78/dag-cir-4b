# 2026-12-14 — Smoke PinPoint với Qwen dùng chung trên RTX PRO 6000

- **Người chạy:** Phúc (Kaggle `tnina2612/cs419-pinpoint-shared-qwen-smoke` v1)
- **Câu hỏi / giả thuyết:** Pipeline PinPoint offline chạy được hết trên Kaggle, từ gallery mirror tới index, Stage 1, verifier và trộn điểm, mà không cần Internet và không nạp nhãn. Đồng thời đo thời gian để ước lượng lượt chạy đủ.
- **Commit:** `d800681` (bẩn). Đây là code trước commit `33bf254`. Hash code xếp hạng của hai bản trùng nhau, nên lượt chạy đủ dùng lại được index gallery.
- **Config:** `configs/shared_qwen_huy_phuc.yaml`. Chỉ ghi đè runtime: `image_loader_workers`, `reranker.batch_size 25`, `prefetch`.
- **Dữ liệu / split:** PinPoint, bản phát hành `059d6e4`. Chạy 20 query đầu trên toàn bộ gallery, gồm 109.598/109.600 ảnh. Hai ảnh bị CDN trả 403 và không phải ảnh tham chiếu. Không nạp nhãn (DR-02).
- **Phần cứng:** NVIDIA RTX PRO 6000 Blackwell, 94,97 GiB, bf16, tắt Internet.
- **Chế độ model:** `fallback_mode: false`. Audit chính xác 3.536.942.080 tham số (88,4% ngân sách 4B).
- **Trạng thái xuất:** `valid_for_submission: false`, `complete: false` vì đây là tập con 20 query và chạy từ code bẩn.
- **Phạm vi báo cáo:** Chỉ kiểm tra kỹ thuật và thời gian. Không có metric vì không chấm nhãn.

## Lệnh đã chạy

```powershell
py -3.14 kaggle/build_pinpoint_shared_qwen.py --slug cs419-pinpoint-shared-qwen-smoke --query-limit 20
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen-smoke" --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

| Hiệu năng | Giá trị |
| :--- | ---: |
| Tổng tham số | 3.536.942.080 (PASS ≤ 4B) |
| Stage 2 trung bình / truy vấn | 1.315 ms (20 query, gồm verifier và trộn điểm) |
| VRAM đỉnh khi index | 8,2 GiB |
| Indexing offline | 1.090 s cho 109.598 ảnh (100,6 ảnh/s), FAISS FlatIP 2.048 chiều |
| Tổng thời gian notebook | 33,1 phút, gồm 14 phút nạp model, giải nén và audit |

Output gồm `gallery/` (index 0,9 GB), `stage1.jsonl`, `stage2.jsonl`, `predictions.jsonl`, `pinpoint_results_fused.json` và `run.json`. Không có dòng fallback nào.

## Nhận xét

- Pipeline chạy hết các bước mà không lỗi. 20/20 query có 50 ứng viên sau khi trộn điểm.
- Ước lượng lượt chạy đủ: 7.635 × 1,3 s ≈ 2,8 giờ cho Stage 2, cộng phần encode query. Thời gian này nằm trong giới hạn 9 giờ.

## Bước tiếp theo

- Đã đẩy lượt chạy đủ `tnina2612/cs419-pinpoint-shared-qwen` v1 từ commit sạch `33bf254`, có `--resume-from` smoke để dùng lại index.
- Chưa chạy `scripts/score_pinpoint.py`. Lần chấm đầu tiên sẽ khóa phương pháp tới 23/12.
