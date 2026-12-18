# A9 Retrieval

Qwen3-VL-Embedding-2B, LoRA QKVO 28 layer, rank 8, alpha 16. Train CIRR 28.225 query. Nạp a9_e4.pt và a9_e2.pt luân phiên trên cùng backbone. Lấy top 100 mỗi epoch, bỏ ảnh tham chiếu, tính 2/(10 + rank E4) + 1/(10 + rank E2), giữ top 50. Hạng bắt đầu từ 1, ảnh ngoài danh sách nhận 0 từ epoch đó.

## CIRR val (%)

| Bản | Query | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A9](README.md) | 873 | 57,05 | 84,77 | 90,95 | 96,45 | 98,51 | 68,85 | 72,49 |
| A9 full | 4.181 | 55,25 | 84,31 | 90,89 | 96,22 | 98,09 | 67,50 | 71,26 |

## Tái lập kết quả và chạy ảnh mới

Xem [cài đặt, checkpoint và định dạng dữ liệu](../README.md). Chạy tại gốc repo. Hai lệnh đầu tải và replay. Lệnh infer cần GPU.

~~~powershell
python kaggle/huy_retrieval/dec18/run.py fetch
python kaggle/huy_retrieval/dec18/run.py a9 --labels cap.rc2.val.json
python kaggle/huy_retrieval/dec18/run.py a9 --full --labels cap.rc2.val.json
python kaggle/huy_retrieval/dec18/infer.py a9 manifest.json --output a9.jsonl
~~~
