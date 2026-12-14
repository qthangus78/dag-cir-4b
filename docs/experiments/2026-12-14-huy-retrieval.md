# 2026-12-14 — So sánh ba bản retrieval của Huy

- **Người chạy** — Trần Huy.
- **Câu hỏi** — Với cùng index Qwen, thêm BGE và LoRA có giúp lấy đủ 50 ứng viên cho verifier không?
- **Commit** — Notebook gốc chạy ngoài repo. TODO xác định trạng thái Git lúc train. Chạy lại phần ghép trên nền `d800681` có thay đổi cục bộ trước commit.
- **Config** — [Bộ notebook và thông số](../../kaggle/huy_retrieval/README.md). Không thay cấu hình Shared Qwen. BGE lấy hai ảnh âm cho từng câu trong 28.225 câu CIRR train. LoRA dùng 1.536 câu từ đó, seed 419.
- **Dữ liệu** — CIRR val, 4.181 câu, 2.297 ảnh. Nhãn `target_hard` dùng để đánh giá. Chia nội bộ bằng SHA-256 của ID ảnh tham chiếu lấy modulo 5, phần dư 0 vào tập kiểm tra. Đây là phân tích phát triển trên val, chưa đánh giá độc lập.
- **Phần cứng** — Kaggle Tesla T4 cho Qwen FP16, batch 8, gallery BF16 có sẵn. BGE top 100 dùng BF16 batch 24, adapter BGE dùng FP16 khi mã hóa. Ghép thứ hạng trên CPU.
- **Chế độ** — Dùng output model thật. Notebook độc lập không ghi trường `fallback_mode` của pipeline. Đầu ra `valid_for_submission: false` vì đây là kết quả thử nghiệm trên val trước verifier và chưa kiểm toán toàn pipeline.

## Các lượt chạy

[Skills V2](https://www.kaggle.com/code/huytrnngl/cirr-qwen-skills-v2) tạo `v2.npz`. [Train LoRA](https://www.kaggle.com/code/huytrnngl/cirr-qwen-lora-1536) đã lưu bốn checkpoint rồi dừng khi kiểm tra sai số từng phần tử FP16. [Đánh giá lại](https://www.kaggle.com/code/huytrnngl/cirr-qwen-lora-eval) kiểm tra cosine trên từng batch và hoàn thành 4.181 câu. Notebook chia sẻ đã áp dụng kiểm tra cosine. Các liên kết Kaggle có thể yêu cầu quyền xem.

## Lệnh đã chạy

```powershell
$d = "artifacts/huy/check"
foreach ($e in 0,2) {
    python kaggle/huy_retrieval/replay.py --index-dir $d --skills "$d/v2.npz" --bge "$d/image_text.jsonl" --adapter "$d/adapter.npz" --query "$d/qwen_lora.npz" --epoch $e --out "outputs/huy/epoch_$e"
}
```

## Kết quả

Tỷ lệ phần trăm tính từ hạng đã đo, mỗi câu một đáp án. Rà lại toàn bộ thứ hạng mục tiêu đến top 50 bằng replay CPU cho kết quả trùng từng câu. mAP@K ở đây là trung bình nghịch đảo hạng nếu đích trong top K, còn lại tính 0.

| Bản | Độ đo | @1 | @5 | @10 | @15 | @25 | @50 |
|---|---|---:|---:|---:|---:|---:|---:|
| Skills V2 | Recall | 47,74 | 79,12 | 87,44 | 90,86 | 94,40 | 97,18 |
| Skills V2 | mAP | 47,74 | 59,73 | 60,88 | 61,15 | 61,33 | 61,41 |
| Fusion V2 | Recall | 51,95 | 82,40 | 90,03 | 92,92 | 95,89 | 97,92 |
| Fusion V2 | mAP | 51,95 | 63,72 | 64,78 | 65,01 | 65,16 | 65,22 |
| Fusion V2 + LoRA 2 | Recall | 51,76 | 82,52 | 89,98 | 92,97 | 95,89 | 98,09 |
| Fusion V2 + LoRA 2 | mAP | 51,76 | 63,68 | 64,73 | 64,96 | 65,11 | 65,17 |

TODO đo tổng tham số khi tích hợp, độ trễ trung bình và P95, RAM/VRAM đỉnh. Thời gian dựng index offline không đo lại vì dùng index có sẵn.

## Nhận xét và bước tiếp theo

Từ Fusion V2 sang LoRA epoch 2, câu 13906 từ ngoài top 50 lên hạng 24, câu 14643 từ hạng 42 rơi khỏi top 50. Tăng ròng 7 câu, trong đó 6 thuộc phần tune và 1 thuộc phần kiểm tra. Top 1 giảm 8 câu. Chưa có đối chứng tách riêng tác dụng của hard negative. Cần so sánh sau verifier và kiểm tra giới hạn 4B trước khi ghép vào cấu hình nhóm.
