# ADR0020 — Pool50/100 và fusion replay dùng chung score HF

- Ngày: 11/12/2026.
- Trạng thái: triển khai pilot; chưa chạy GPU, chưa đổi production/default alpha.
- Nguồn: review `NewIdeas.md`; kế thừa model/revision/license ADR0013/0018.

## Bối cảnh

Ensemble128query có Recall@50 cao hơn BGE nhưng mAP@10 thấp hơn. Đề xuất mới nhấn mạnh
reranking/pool100, song nhiều model được ước lượng tham số thiếu vision tower. Không
cần thay model đã đo để kiểm pool/fusion; không nên chấm lặp cùng cặp giữa nhiều arm.

## Quyết định

Giữ BGE/Clipstral/Qwen HF, cap gồm indexing: BGE+Qwen2.555.148.545;
ensemble3.796.768.770. Thêm BGE50, RRF50, BGE100, union(BGE50,Clipstral50) không cắt,
cùng query/gallery; output≤50ID. Union dùng RRF prior/order, max100 nhưng ghi số thực.
HF inference chấm duy nhất từng query-candidate cho cả job; warmup/calibration riêng.
Replay alpha0/0,5/0,68/1 bằng CPU, nhãn chỉ tính metric, không chọn winner tự động.

Notebook RTX6000 thêm tùy chọn `EXPERIMENT='candidate-pools'`, mặc định pilot128 khi
chọn nhánh này; nhánh top50 hiện có vẫn mặc định như trước. T4 tiếp tục residual DAG.
Giữ hai notebook hoạt động, không nhân bản notebook theo mỗi arm. Cài strict offline,
code ZIPv3 mới; reuse ảnh/weights/deps/Clipstral hiện có. Subprocess kế thừa một process
group của monitor notebook để huỷ job không bỏ worker GPU lại.

## Hệ quả

Pool100 đổi compute budget; phải so đối chứng cùng budget và báo số pair riêng.
Fusion dùng RRF/cosine prior khác nhau, phải công bố; alpha replay là tuning trên val.
Không có inference với API AI độc quyền, không thêm model/dataset mới, không PinPoint.
Mọi output validation-only, không submission. Cache/config/selection/retrieval hash
được kiểm trước replay; source snapshot đi kèm; không ghi đè comparison/cache đã đo.
Rerank memory/throughput là chi phí shared job, không latency online từng arm.
Model GME/InternVL/rewriter chỉ được review metadata, chưa đăng ký thành pipeline chạy.
