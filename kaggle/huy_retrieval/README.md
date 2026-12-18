# Ba bản retrieval của Huy trên CIRR val

Chọn theo mục tiêu của bước lấy ứng viên. Các số dưới đây là phần trăm trên 4.181 truy vấn, 2.297 ảnh, trước verifier của Phúc. Mỗi câu có một ảnh đích. Điểm chỉ phản ánh CIRR val. Cả ba bản đều ở chế độ phát triển, `valid_for_submission: false`.

| Bản và hướng dẫn | Khi nên thử | R@1 | R@15 | R@50 | Câu hụt top 50 |
|---|---|---:|---:|---:|---:|
| [Qwen Skills V2](skills_v2/README.md) | Dùng một encoder, không train | 47,74 | 90,86 | 97,18 | 118 |
| [Fusion V2](fusion_v2/README.md) | Ưu tiên top 1 | **51,95** | 92,92 | 97,92 | 87 |
| [Fusion V2 + LoRA epoch 2](fusion_lora/README.md) | Lấy 50 ứng viên cho verifier | 51,76 | **92,97** | **98,09** | **80** |

## Có sẵn kết quả từ Huy

Nếu có gói riêng `huy-cirr-replay.zip`, giải nén vào `artifacts/huy` ở gốc repo. Để xem shortlist ngay, mở `epoch_0/top50.jsonl` hoặc `epoch_2/top50.jsonl` trong thư mục vừa giải nén. Mỗi dòng có `query_id` dạng chuỗi và `image_ids` theo thứ tự tốt nhất trước, dùng ID gốc CIRR. Khi ghép với index của nhóm, thêm tiền tố `cirr:img:` đúng một lần nếu bên nhận yêu cầu. Ghép bằng ID truy vấn, không dựa vào thứ tự dòng. Chỉ nạp trọng số từ nguồn tin cậy.

## Tự tạo đầu vào

1. Từ một bản clone đầy đủ, chạy lệnh bên dưới để đóng gói đúng index Qwen đã đo. Commit cũ chứa index val trong thư mục tên `public_test`. Kiểm tra có 2.297 ảnh, không dùng lại cho gallery khác.
2. Trên Kaggle, import từng notebook trong thư mục tương ứng. Bật GPU và Internet, thêm [CIRR](https://www.kaggle.com/datasets/anhngzv/cirr-cir). Nếu tìm kiếm Add Input không thấy, notebook có đường tải bằng KaggleHub. Bản train cần cả ảnh train. Dùng session mới cho mỗi notebook.
3. Với các notebook Qwen, thêm cả hai file bên trong ZIP dưới đây làm một input riêng. Để đúng một `index.faiss` trong input. Notebook kiểm tra SHA-256 của index cùng thứ tự ID. Chạy theo README của bản đã chọn. Lưu các file kết quả cần thiết vào `artifacts/huy`.

```powershell
git archive --format=zip --output=qwen-val.zip b4cc6de11055e5f49083615bb454b02fdf9d893d:kaggle/public_test
Expand-Archive qwen-val.zip -DestinationPath artifacts/huy
```

## Chạy lại fusion trên CPU

Từ gốc repo với NumPy và `faiss-cpu` đã cài, chạy lệnh dưới đây. `qwen_lora.npz` chứa cả epoch 0 và 2. Nếu chỉ thử bản không có LoRA, dùng `base.npz` thay cho `qwen_lora.npz` và chỉ chạy epoch 0.

```powershell
$d = "artifacts/huy"
foreach ($e in 0,2) {
    python kaggle/huy_retrieval/replay.py --index-dir $d --skills "$d/v2.npz" --bge "$d/image_text.jsonl" --adapter "$d/adapter.npz" --query "$d/qwen_lora.npz" --epoch $e --out "outputs/huy/epoch_$e"
}
```

Kiểm tra số câu đúng ở top 50 lần lượt bằng 4.094 và 4.101 với đầu vào gốc. `top50.jsonl` chứa ứng viên cho bước sau. `ranks.csv` ghi hạng ảnh đích của từng nhánh, 51 nghĩa là ngoài top 50. Khi huấn luyện lại trên GPU khác, dữ liệu số có thể sai khác.

Phần chấm điểm cần nhãn CIRR val. Hàm `fuse` trong [replay.py](replay.py) chỉ dùng ID ứng viên, điểm BGE, ảnh tham chiếu và độ tương đồng gallery. [Nhật ký thí nghiệm](../../docs/experiments/2026-12-14-huy-retrieval.md) ghi các giới hạn, kết quả và nguồn số liệu. Chưa kiểm toán tổng tham số khi ghép verifier. Giữ nguyên [Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml) của nhóm cho đến khi đo xong pipeline tích hợp.

## Cập nhật 18/12

[A9, A9 + R5 và Full Fusion · checkpoint, bảng kết quả và lệnh chạy](dec18/README.md)
