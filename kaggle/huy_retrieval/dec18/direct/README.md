# A9 + R5 trực tiếp

Dùng a9_e4.pt và a9_e2.pt như [A9](../a9/README.md). R5 dùng r5.pt trên Qwen3-VL-Reranker-2B, QKVO 16 layer cuối, rank 8, alpha 16, train 4.096 query với hai hard negative. Chấm cả 50 ảnh. Chuẩn hóa min-max riêng từng nguồn theo query rồi ghép 70% A9 và 30% R5. Không dùng BGE, prompt skill hay điểm Holistic gốc. Tỷ lệ chọn trên pilot. Lần đo đã dùng lại 4.365 điểm R5 khớp ID.

## CIRR val (%)

| Bản | Query | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A9 + R5](README.md) | 873 | 60,71 | 86,25 | 92,21 | 96,79 | 98,51 | 71,59 | 75,00 |

## Tái lập kết quả và chạy ảnh mới

Xem [cài đặt, checkpoint và định dạng dữ liệu](../README.md). Chạy tại gốc repo. Hai lệnh đầu tải và replay. Lệnh infer cần GPU.

~~~powershell
python kaggle/huy_retrieval/dec18/run.py fetch
python kaggle/huy_retrieval/dec18/run.py direct --labels cap.rc2.val.json
python kaggle/huy_retrieval/dec18/infer.py direct manifest.json --output direct.jsonl
~~~
