# ADR0019 — T4x2 chạy residual DAG thay ensemble trùng RTX6000

- Ngày: 11/12/2026.
- Trạng thái: triển khai notebook/thí nghiệm; chưa chạy GPU thật, chưa promote.
- Thay phần phân công T4 trong ADR0018; RTX6000 giữ ensemble offline và bundle cũ.

## Bối cảnh

Người dùng muốn T4x2 chạy pipeline khác để tránh lặp ensemble fullval. DAG cũ đã train
ba seed nhưng thấp hơn native. Cần kiểm init giữ native và regularization trước mở teacher.

## Quyết định

BGE frozen FP16 + residual DAG train FP32, stage1 CIRR train/val. Giữ DAG cũ bên trong,
thêm projection D×D không bias khởi tạo zero, residual scale0,25. Tổng head11.019.776,
backbone427.616.513, pipeline **438.636.289** tham số, đăng ký và đếm thực qua auditor.
Không thêm model pretrained, teacher/reranker; model/license BGE giữ nguyên MIT/revision.

Hai nhánh cùng init/order/steps/seeds42/43/44 và8epoch cuối cố định: λ0 và λ1 regularization
nửa khoảng cách bình phương output/native. Có baseline native. Featurecache chia train/val
trên hai GPU; training chia hai nhánh, một/GPU. Giữ reserve audit và guard chống overlap,
không dùng PinPoint. Không chọn best epoch/seed sau xem val; không promotion tự động.

Notebook online nhúng snapshot code và reservation, tải CIRR công khai/BGE; không code Dataset.
Notebook ensemble T4 cũ chuyển nguyên byte vào archive. Không ghi đè ZIP/checkpoint lịch sử.
Generator ensemble chỉ cập nhật RTX6000, generator DAG riêng cập nhật T4.

## Hệ quả

Đây là kiến trúc residual mới, không đồng nhất checkpoint DAG cũ. Chỉ hỗ trợ CIRR một
reference trong run này, không suy ra lợi ích multi-reference. FP16 và normalization
được công bố; không coi chênh điểm với BF16/ensemble cũ là ablation một yếu tố.
Chỉ validation experiment, `valid_for_submission:false`, không tạo submission.
Phải có test identity/gradient/guard và rà compliance; CPU test không chứng minh GPU chạy được.
