# Full Fusion + R5 + S1 V1

Dùng a9_e2.pt, a9_e4.pt, r5.pt và hai backbone Qwen như [bản trực tiếp](../direct/README.md). Ghép 40% A9 và 60% Holistic mũ 1,5. Hiệu chỉnh E4 so với E0 và phạt ảnh quá giống tham chiếu (>0,965). BGE có trọng số 0,2 khi top 1 khác nhưng thuộc pool, chênh điểm hai ảnh đầu pipeline ≤0,3 và BGE ≥0,01. R5 điều chỉnh top 5 A9 E4 theo chênh lệch với reranker gốc. S1 V1 dùng reranker gốc trên top 10, trọng số 0,075. Full chỉ mức độ kết hợp module. Chưa đo full validation.

Suy luận mới cần image_text.jsonl từ [notebook BGE](../../fusion_v2/bge_top100.ipynb) với BAAI/BGE-VL-large, revision 40fb48217f521df22a2a5bf15edd52ed1146ef05. Mỗi dòng cần query_id, image_ids và cosine_scores top 100 giảm dần, cùng ID trong manifest. Dùng BGE gốc, không cần hard_3.pt. Khi đổi bộ ảnh phải tạo lại điểm BGE.

## CIRR val (%)

| Bản | Query | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Full Fusion + R5 + S1 V1](README.md) | 873 | 61,51 | 86,48 | 92,67 | 97,14 | 98,51 | 72,21 | 75,57 |

## Tái lập kết quả và chạy ảnh mới

Xem [cài đặt, checkpoint và định dạng dữ liệu](../README.md). Chạy tại gốc repo. Hai lệnh đầu tải và replay. Lệnh infer cần GPU.

~~~powershell
python kaggle/huy_retrieval/dec18/run.py fetch
python kaggle/huy_retrieval/dec18/run.py fusion --labels cap.rc2.val.json
python kaggle/huy_retrieval/dec18/infer.py fusion manifest.json --output fusion.jsonl --bge image_text.jsonl
~~~
