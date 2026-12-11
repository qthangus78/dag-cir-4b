# ADR0014 — Khóa phép đo BGE + Qwen trên full CIRR val

- Ngày:10/12/2026.
- Trạng thái: chuẩn bị notebook, chưa có kết quả GPU Kaggle của lượt này.

**Cập nhật:** v1 đã chạy BGE nhưng rerank lỗi dependency; batch32/8 dưới đây là quyết định v1 lịch sử. Bản sửa và policy96GB mới được ghi tại [ADR0015](0015-rtx6000-throughput-and-retrieval-deps.md), không thay artifact cũ.

Đo toàn4181query/2297ảnh bằng BGE native + Qwen Reranker2B, cùng công thức composition/fusion của pipeline lab128query. Không đưa head student chưa vượt baseline vào pipeline. Không gate/clone penalty hoặc QueryNormalizer trong phép đo riêng này. K50, alpha0,68, min/maxpixel4096/262144 giữ cố định. Đây không phải config production P0/P1.

Model/budget không đổi: BGE427.616.513 + Qwen2.127.532.032 =2.555.148.545. Dùng lại cirr-runtime có revision/checksum đúng; teacher-deps cung cấp overlay mới. Không teacher32B, không train, không PinPoint, không API AI hoặc submission. DAGhead tắt hoàn toàn.

Imagebatch32 và rerankerbatch8 được chọn trước run cho RTX6000, khác localbatch1 nên không hứa bit-identical hoặc tốc độ. Lưu config/source/model hash và snapshot. Runner kiểm fullval counts, fullquery/no-fallback, ngân sách gồm unloaded backbone; kết quả experiment không dùng nộp. Không suy chất lượng test ẩn hoặc tự tune lại fusion từ lượt fullval.
