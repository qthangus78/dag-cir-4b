# 2026-11-25 — Spike Qwen3.5-0.8B làm bộ viết lại trạng thái đích (P1)

- **Người chạy:** TODO
- **Câu hỏi / giả thuyết:** `Qwen/Qwen3.5-0.8B` có đủ nhanh (≤ 1,5 s/truy vấn) và đủ tốt để viết `canonical_edit` + caption trạng thái đích cho nhánh text→image hay không ([nghiên cứu](../research/2026-11-25-sota-review.md) §4 P1).
- **Commit:** `720b58b` (bẩn: 31 file thay đổi/chưa track)
- **Config:** không dùng config của pipeline. Script spike độc lập (ở scratchpad, không commit): ảnh thu về cạnh dài 448 px, `do_sample=False`, `enable_thinking=False`, bf16.
- **Dữ liệu / split:** `data/demo_benchmark` (ảnh tổng hợp). 20 truy vấn: 4 truy vấn của demo, 10 câu tự viết (câu hỏi, phủ định, complement, context fit), 6 truy vấn 2 ảnh. **Không** phải CIRR hay PinPoint.
- **Phần cứng:** RTX 4050 Laptop 6 GB, torch 2.14.1+cu126, transformers 5.24.1, batch 1. Không có `flash-linear-attention`/`causal_conv1d`, nên transformers chạy bản PyTorch tham chiếu cho các lớp linear attention.
- **Chế độ model:** không áp dụng (chỉ chạy riêng rewriter, không chạy pipeline). Không dùng cho báo cáo.

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe <scratchpad>\spike_rewriter.py "<repo>"     # prompt v1
.\.venv\Scripts\python.exe <scratchpad>\spike_rewriter_v2.py "<repo>"  # prompt v2
```

## Kết quả

Không có metric retrieval (spike chỉ đo rewriter).

| Hiệu năng | Prompt v1 | Prompt v2 |
| :--- | ---: | ---: |
| Prompt | Schema JSON có placeholder, 3 caption, `max_new_tokens` 160 | Có một ví dụ cụ thể, `max_new_tokens` 80 |
| JSON đọc được | 20/20 | 20/20 |
| Độ trễ P50 / truy vấn (ms) | 6598 | 7895 |
| Độ trễ P95 / truy vấn (ms) | 10362 | 8742 |
| VRAM đỉnh | 1,69 GB | 1,69 GB |

Tham số `exact_pytorch` của `Qwen3_5ForConditionalGeneration`:
- 852.985.920 (visual 100.592.896 + language_model 752.393.024; embedding dùng chung với `lm_head`);
- nếu thêm vào pipeline (ADR 0003 + rewriter), tổng là **3.418.564.417**, dưới 4B.

## Nhận xét

**Không đạt cả hai tiêu chí:**
- **Tốc độ:** P50 6,6–7,9 s, gấp hơn 4 lần mức 1,5 s. Một phần do thiếu kernel linear attention trên Windows.
- **Chất lượng:** JSON đọc được, nhưng nội dung không dùng được.

Ví dụ với prompt v1:
- `"Can you put black vertical stripes on this?"` → `targets: ["<caption 1>", "<caption 2>", "<caption 3>"]` (chép placeholder).
- `"Is there a version of this with polka dots?"` → `["orange circle", "orange circle", "orange circle"]` (bỏ qua yêu cầu, lặp caption).
- `"Use the color of image 2 with the pattern of image 1"` → `["Image 1", "Image 2"]` (không ghép được 2 ảnh).

Với prompt v2, model chép nguyên ví dụ `"make the dress black"` / `"a black knee-length dress with short sleeves"` ở đa số truy vấn, kể cả truy vấn về sọc hay cốc.

**Hạn chế:** ảnh demo là hình khối màu tổng hợp, model khó nhận ra vật thể. Kết quả trên ảnh thật có thể khác, nhưng lỗi chép placeholder và ví dụ là lỗi làm theo chỉ dẫn, không phụ thuộc vào ảnh.

## Bước tiếp theo

- Dừng P1 với Qwen3.5-0.8B. Chưa viết ADR, chưa đổi config hay code.
- Làm P0 trước: tải CIRR (+ CIRCO), dựng baseline BGE-VL + reranker, nộp Codabench.
- Sau đó spike lại trên ảnh thật. Ứng viên: model có attention chuẩn như InternVL3.5-1B (kiểm tra license), hoặc Qwen3.5-0.8B kèm kernel (Linux/Kaggle).
