# 2026-12-24 — Vì sao LoRA V5 đến CORE không tăng điểm PinPoint

- **Người chạy:** Claude Code theo yêu cầu của Thắng.
- **Câu hỏi / giả thuyết:** Điểm bị chặn ở Stage 1, dữ liệu train, nhãn, trọng số hay teacher?
- **Commit:** `79ea9b6` (bẩn). Không sửa mã trong `src/`, `kaggle/` hay `configs/`.
- **Config:** [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml). Phép thử trộn điểm ghi đè cách chuẩn hóa và alpha khi replay.
- **Dữ liệu / split:** PinPoint 7.635 query và mẫu 1.000 của V9-C (chỉ chấm ranking đã khóa), CIRR val 4.181, Visual 1.212, snapshot train 31.586 query của V9-C.
- **Phần cứng:** CPU cục bộ. Không chạy model.
- **Chế độ model:** Không nạp model. Các lượt nguồn ghi `fallback_mode: false`.
- **Trạng thái xuất:** Không tạo bản xuất, `valid_for_submission: false`.
- **Phạm vi báo cáo:** Nhãn PinPoint chỉ dùng để phân rã lỗi và chấm một lần cách trộn đã chốt trên Visual 1.212. Không dò tham số trên PinPoint (DR-02).

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING = "utf-8"
$d = "outputs/pinpoint_diagnosis_20261224"
foreach ($s in "pinpoint_decomposition","train_audit","cirr_rrf","calibration","fusion_check") { .venv/Scripts/python.exe -B "$d/$s.py" }
```

Các script dùng một lần này và output của chúng đã được xóa ngày 2026-12-24 khi dọn file. Số liệu giữ trong log này.

## Kết quả

### PinPoint, 7.635 query

Hàng zero-shot lấy từ [log ngày 15/12](2026-12-15-pinpoint-holistic-head.md). Ranking của lượt đó không có trên máy nên chưa tính lại hay so ghép cặp được.

| Hệ thống | Overall | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: |
| Stage 1 Qwen embedding | 0,2115 | 0,1775 | 0,2352 | 0,4126 |
| Zero-shot reranker, sau trộn | **0,2360** | 0,2093 | 0,2672 | 0,4126 |
| V5, sau trộn | 0,2272 | 0,1972 | 0,2513 | 0,4126 |
| V6, sau trộn | 0,2256 | 0,1945 | 0,2478 | 0,4126 |
| V7, sau trộn | 0,2300 | 0,2005 | 0,2554 | 0,4126 |
| Xếp lại hoàn hảo top 50 | 0,3982 | 0,4551 | 0,3972 | 0,4126 |

- Trên bốn hệ thống có đủ hai số đo, mẫu 1.000 cho Overall cao hơn toàn tập 0,0041 đến 0,0060. V9-C đạt 0,2362 và CORE đạt 0,2358 trên mẫu này, nên không so trực tiếp với 0,2360 của toàn tập.
- V9-C trừ V7 là +0,0022 [−0,0008; +0,0049]. CORE trừ V9-C là −0,0005 [−0,0029; +0,0019]. Bootstrap theo nhóm ảnh tham chiếu.
- 39,5% ảnh đúng nằm trong top 50. 27,4% query không có ảnh đúng nào trong top 50. Với query hai ảnh tham chiếu là 12,8% và 60,7%.

### Dữ liệu và loss của V9-C

- 94,0% query CIRR có một ảnh đúng. PinPoint có trung bình 8,72 ảnh đúng mỗi query. 56,4% lượt train chỉ có một ảnh đúng.
- Tỷ trọng loss sau warmup là đích gốc 36,5%, dương bổ sung 4,4%, âm 44,5%, rank 13,7%, KD 0,9%. Theo nguồn, CIRR 55,9%, MERIT 34,2%, FashionIQ 3,6%. Đây là tỷ trọng giá trị loss, không phải độ lớn gradient.
- 20,1% lượt cặp KD còn gradient, 13,1% bị student xếp ngược. 14.094/26.453 cặp có cả hai ảnh trong top 50 của Stage 1.
- Trong top 20 của teacher, 14,4% ảnh âm CIRR và 24,4% ảnh âm MERIT có điểm 8B từ 0,5. Đây là nghi vấn âm giả, chưa rà bằng mắt.

### Ghép BGE-VL-large vào Stage 1, CIRR val

| Stage 1 | Overall | mAP@10 | Recall@10 | Recall@50 |
| :--- | ---: | ---: | ---: | ---: |
| Qwen embedding | 0,6533 | 0,6100 | 0,8720 | 0,9708 |
| BGE-VL-large | 0,5955 | 0,5500 | 0,8225 | 0,9514 |
| RRF k = 60 | 0,6630 | 0,6204 | 0,8811 | 0,9751 |

RRF trừ Qwen là +0,0097 [+0,0021; +0,0172]. BGE tìm lại 54 trong 122 query mà Qwen bỏ sót. Tổng tham số theo phép cộng là 3.964.558.593, thêm LoRA hạng 32 là 3.999.423.745. Chưa kiểm kê bằng auditor.

### Trộn bằng logit chuẩn hóa

Chọn alpha 0,75 theo trung bình ba model trên Visual 1.212, tăng Overall 0,0051 đến 0,0056 nhưng cả ba khoảng tin cậy chứa 0. Chấm một lần trên PinPoint cho V9-C +0,0002, CORE +0,0011, V7 +0,0013. Cả ba khoảng chứa 0.

## Nhận xét

- Stage 1 là giới hạn lớn nhất. Các lượt V5 đến CORE chỉ train reranker nên Recall@50 giữ nguyên.
- LoRA tăng CIRR val từ 0,6875 (zero-shot) lên 0,7491 (V5) nhưng giảm PinPoint từ 0,2360 xuống 0,2272. Chưa có hàng zero-shot trên Visual 1.212, nên quy trình chọn checkpoint không phát hiện được điều này.
- Cách trộn điểm không giải thích được khoảng cách.

## Bước tiếp theo

- Lấy `stage2.jsonl` của lượt zero-shot từ Phúc, so ghép cặp với V9-C trên cùng 1.000 query. Chấm zero-shot trên Visual 1.212.
- Kiểm tra RRF với BGE-VL-large trên Visual 1.212 và viết ADR nếu đổi bộ model.

## Bổ sung cùng ngày: teacher 8B so với LoRA

Chỉ dùng CIRR val, dữ liệu train, Visual 1.212 và 110 query MERIT giữ riêng. Không dùng nhãn PinPoint, không chạy model. Các script đã xóa gồm `teacher_quality`, `same_query`, `teacher_use`, `interp_ci`, `external_teacher`, `shortcut`, `teacher_mix`, `visual_by_source`.

| So trên cùng query và cùng tập ứng viên | 2B gốc | LoRA V5 | LoRA V7 | LoRA V8 | 8B gốc |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CIRR val, 410 query, Recall@1 | 0,563 | 0,651 | 0,634 | — | 0,651 |
| CIRR val, 410 query, MRR | 0,703 | 0,766 | 0,758 | — | 0,767 |
| MERIT giữ riêng, 97 query, MRR | — | 0,739 | 0,804 | 0,820 | 0,901 |
| Tương quan điểm với độ giống ảnh tham chiếu, 445 query CIRR val | +0,429 | −0,014 | −0,017 | — | +0,372 |

- MRR của 8B trừ V8 trên MERIT là +0,080 [+0,018; +0,141]. Trên CIRR, 8B trừ V5 là +0,0015 [−0,0308; +0,0339].
- Ảnh âm CIRR đều lấy từ nhóm ảnh của CIRR. 49,9% trong số đó giống ảnh tham chiếu hơn cả ảnh đích. Trong top 50 của Stage 1 trên CIRR val, ảnh đích đứng ở phân vị 0,698 về độ giống ảnh tham chiếu.
- Trung bình logit 50% reranker gốc và 50% LoRA trên CIRR val đạt Overall 0,7593 với V5, hơn V5 +0,0099 [+0,0057; +0,0139]. Với V7 là 0,7477, hơn V7 +0,0093 [+0,0053; +0,0133]. Đây là trộn điểm, chưa phải giảm hệ số adapter.
- V9-C dùng 24.174 trong 232.820 lượt chấm của 8B. KD bỏ MERIT hoàn toàn và chỉ chạm 129/500 query FashionIQ, 57/470 M-FashionIQ. Ngưỡng `min_p` 0,3 loại 57% và 86% query của hai nguồn này.
- Trên 120 query FashionIQ của Visual 1.212, V9-C chỉ rerank đạt Overall 0,4856, thấp hơn Stage 1 (0,5180). Sau trộn là 0,5366.
- Cộng thêm điểm S1 vào 8B không cho teacher tốt hơn (ngoài CIRR, MRR 0,7284 so với 0,7242 khi thêm trọng số 0,25).

Hướng đề xuất, chưa train: distill danh sách 20 ảnh của 8B làm loss chính, khởi động từ reranker gốc, cân bằng nguồn, rồi giảm hệ số LoRA. Chọn theo phần ngoài CIRR của Visual 1.212.
