# 2026-12-10 — Smoke bộ so sánh retrieval local

- **Người chạy:** Codex theo yêu cầu người dùng.
- **Câu hỏi:** bộ benchmark mới có chạy model thật trên RTX5060 và tách index/query/rerank đúng không?
- **Commit:** `9e03a43`, cây Git bẩn, không commit/push. Hash source thực và Git status trong provenance của run; workspace có công việc student song song.
- **Config:** `pipeline_lab/suite.yaml`, chỉ pipeline `bge`, `--smoke` chọn2query. Config snapshot trong output.
- **Dữ liệu:** CIRR val, toàn2297ảnh gallery; query29192 và14064 chọn hash seed419. Không dùng train, PinPoint hoặc teacher audit.
- **Phần cứng:** RTX5060 Laptop7,93GiB, Windows11, Python3.13.17; torch2.11.0+cu128, Transformers5.26.0, NumPy2.5.4, Pillow13.0.0, HFHub2.6.0.
- **Model:** BGE-VL-large revision40fb48217f521df22a2a5bf15edd52ed1146ef05 + Qwen Reranker2B revision4bd860ac4f15ad1897a214615cccc700f8f71818, BF16. Rerank batch1/full50, ảnh4096..262144pixel. Không head/gate/clonepenalty; fusion0,32minmax+0,68Pyes.
- **Chế độ:** `fallback_mode:false`, `valid_for_submission:false` vì thí nghiệm val, không có submission export. Smoke không có winner.

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING='utf-8'
.\artifacts\cuda_env\Scripts\python.exe -B -u pipeline_lab/run.py --smoke --pipelines bge --output-dir outputs/pipeline_lab/bge_smoke_20261210
```

## Kết quả đo

Artifact: `outputs/pipeline_lab/bge_smoke_20261210/` gồm provenance, selection, suite, status, retrieval, result, comparison và log.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP cuối | 1 | 1 | 1 | 1 | 1 |
| Recall cuối | 1 | 1 | 1 | 1 | 1 |
| mAP stage1 | 0,5 | 0,5 | 0,5625 | 0,5625 | 0,5625 |
| Recall stage1 | 0,5 | 0,5 | 1 | 1 | 1 |

Hai query quá ít để kết luận chất lượng. Không so với teacher hoặc suy chất lượng PinPoint.

| Hiệu năng | Giá trị |
| --- | ---: |
| Tổng tham số exact | 2.555.148.545 |
| Gallery encoding offline, không gồm load/download | 39,607s |
| Stage1 mean/P95 | 123,260 /132,791ms/query |
| Rerank mean/P95 | 12.765,077 /14.135,973ms/query |
| Stage1 RAM/VRAM peak | 1898,71 /842,04MiB |
| Rerank RAM/VRAM peak | 1977,39 /4197,12MiB |

CUDA synchronize và warmup tách khỏi query. RAM lấy mẫu giữa query, không peak liên tục; VRAM PyTorch allocated, không tổng bộ nhớ hệ thống. Process riêng, chưa đo latency end-to-end ensemble. Không cộng wall-time suite thành query latency.

## Kiểm triển khai và giới hạn

Sau smoke sửa integrity: worker kiểm hash source/config đầu/cuối, kiểm đủ query order; hòa mAP không chọn winner đơn. Artifact smoke giữ nguyên source hash cũ, không sửa để giả chạy bản mới. Final104unit test PASS tại `outputs/pipeline_lab_tests_final.log`.

Đã cài thêm opencv-python-headless5.1.0.95 vào môi trường CUDA cho processor Clipstral; không đổi torch. Clipstral/SigLIP2 chưa tải/chạy model trong lượt smoke này. Suite4pipeline chưa chạy: chưa biết pipeline nào tốt nhất. Hướng dẫn pilot128query và fullval nằm trong `pipeline_lab/README.md`. PE-Core/Qwen embedding-only chưa triển khai; không đưa vào bảng như kết quả đã chạy.

Rà compliance PASS về luật; hai góp ý source integrity/tie đã được sửa. Không thay pipeline production hoặc các module student đang làm song song.

Demo production `python -B scripts/run_demo_check.py` trong `.venv` gặp lỗi encoding khi redirect lần đầu. Lần sau có UTF-8 nhưng chạy model trên CPU quá chậm nên đã dừng trước hoàn tất; không báo demo PASS. Ba file index demo sinh lại đã được khôi phục về trạng thái ban đầu. Không commit/push. Smoke BGE+reranker CUDA của lab bên trên đã hoàn tất riêng.
