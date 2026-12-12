# Thí nghiệm

Ghi mỗi lần chạy vào một file `YYYY-MM-DD-slug.md` theo [_template.md](_template.md). Khi gộp các log đã ghi theo cùng đợt, giữ một mục riêng cho mỗi lượt với cấu hình, lệnh, kết quả và nguồn artifact.

- **Nộp bài:** Chỉ dùng bản xuất có `model_mode.valid_for_submission: true` và đã qua kiểm tra theo phase. Xác minh commit sạch, phạm vi đủ truy vấn và phương pháp khớp với báo cáo. [Yêu cầu nộp bài](../requirements.md#6-nộp-bài-trên-codabench-submission-requirements)
- **Báo cáo:** Lượt chạy dùng model thật trên tập con có thể cung cấp số đo theo đúng split và cỡ mẫu dù bản xuất mang cờ `valid_for_submission: false`. Ghi lý do của cờ, phân biệt số đo với ước tính khi replay. Kết quả fallback chỉ dùng để minh họa hoặc kiểm tra kỹ thuật. Nhãn đề xuất offline giữ trạng thái sử dụng riêng theo Q5 và Q7. [Q5 và Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

Xem [hướng đối chứng dự kiến](../team-masterplan.md#5-chiến-lược-chinh-phục-điểm-tối-đa-100--20-bonus).

| Ngày | Thí nghiệm | Split | mAP@10 | R@10 | Ghi chú |
| :--- | :--- | :--- | ---: | ---: | :--- |
| 2026-11-25 và 12-03 | [Kiểm chứng P1 và đối chứng rerank đủ top-50](2026-11-25-p1-heldout-shard7.md) | CIRR val, shard 7/14 (299) | 0,6459 | 0,8696 | P1 chấm 21,56 ứng viên. mAP@10 của P0 lịch sử là 0,6543. Đối chứng giữ cùng fusion và chấm đủ top-50 đạt 0,6559. |
| 2026-12-03 | [Pilot holdout theo cụm ảnh](2026-12-03-grouped-holdout-gate-pilot.md) | CIRR val, holdout (16) | 0,6323 / 0,6479 | 0,9375 / 1,0000 | Chấm 800 cặp bằng Qwen thật, khoảng 4,06 cặp/s. Log cũng ghi [smoke test tích hợp RRF](2026-12-03-grouped-holdout-gate-pilot.md#kiểm-tra-tích-hợp-rrf), chạy Stage 1 trên 4 truy vấn tổng hợp. |
| 2026-11-25 | [P0 baseline tầng 1, BGE-VL gốc](2026-11-25-p0-stage1-baseline-cirr-val.md) | CIRR val | 0.5500 | 0.8225 | R@1 0.4195, R@50 0.9515; 117 ms/truy vấn |
| 2026-11-25 | [P0 reranker Qwen3-VL-Reranker-2B + quét fusion/gate](2026-11-25-p0-rerank-cirr-val-subset.md) | CIRR val, tập con shard 0/14 (299) | 0.6813 | 0.8796 | R@1 0.5719 (tầng 1 cùng tập 0.4482); 15,5 s/truy vấn. Gate mặc định chỉ cắt 8,7%. α 0,8 + margin 0,015 + min_k 15: mAP@10 0.6936 với 20,7 ứng viên (in-sample) |

## Thí nghiệm lịch sử

- Log trước khi gộp ở tháng 11 và đầu tháng 12 nằm trong [bản lưu cục bộ](../../outputs/artifact_archive/experiment-logs-originals.zip).

### Spike rewriter Qwen

Ngày 25/11, Qwen3.5-0.8B đạt P50 6,6–7,9 giây trên 20 truy vấn demo tổng hợp và thường chép placeholder hoặc ví dụ. Nhóm dừng thử nghiệm này.
