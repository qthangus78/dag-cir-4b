# 2026-12-10 — Chuẩn bị notebook full val và smoke offline local

- **Người chạy:** Codex theo yêu cầu người dùng.
- **Câu hỏi:** có thể dùng lại cirr-runtime offline với runner fullval, batch32/8 và không cần teacher32B không?
- **Commit:** `4b7855c0fa20922fc84b44355ee838d0dceabac7`, cây Git bẩn; không commit/push. Source snapshot/hash và Git status thực trong provenance.
- **Config Kaggle đã chuẩn bị:** `configs/bge_qwen_full_val_lab.yaml`,4181query/2297ảnh, Top50, BGE native + Qwen Reranker2B. Không QueryNormalizer/head/gate/clone penalty; fusion0,32minmax(stage1)+0,68Pyes, BF16, imagebatch32/rerankerbatch8, min/maxpixel4096/262144.
- **Config smoke:** bản sao `outputs/full_val_offline_smoke.yaml`, chỉ đổi `require_full_val:false`, `query_limit:2`; command có `--smoke`. Không sửa config chính để giả fullval đã chạy.
- **Dữ liệu:** CIRR val, toàn2297ảnh, query29192 và14064 theo hashseed419. Không train, PinPoint hoặc teacher audit.
- **Phần cứng:** RTX5060 Laptop7,93GiB, Windows11, Python3.13.17, torch2.11.0+cu128, Transformers5.26.0, NumPy2.5.4/Pillow13.0.0/HFHub2.6.0.
- **Mode:** `fallback_mode:false`, `valid_for_submission:false` vì experiment. Không submission export.

## Lệnh đã chạy

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
.\artifacts\cuda_env\Scripts\python.exe -B -u pipeline_lab/run.py --config outputs/full_val_offline_smoke.yaml --runtime-dir outputs/kaggle_components/cirr_runtime --smoke --pipelines bge --output-dir outputs/full_val_offline_smoke_v1
```

## Kết quả đo

Artifact: `outputs/full_val_offline_smoke_v1/`. Hai worker retrieve/rerank hoàn tất. Model files kiểm SHA/revision đúng từ runtime, không Hub download. Tổng exact2.555.148.545, gồm BGE đã unload khi nạp Qwen. Journal có2row, source snapshot đầy đủ.

| Độ đo | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP cuối | 1 | 1 | 1 | 1 | 1 |
| Recall cuối | 1 | 1 | 1 | 1 | 1 |

Mẫu2query chỉ kiểm khả năng chạy, không phải bằng chứng chất lượng fullval hoặc ưu thế batch8.

| Hiệu năng | Giá trị |
| --- | ---: |
| Gallery encoding offline | 20,044s |
| Stage1 mean/P95 | 139,640 /142,634ms/query |
| Rerank mean/P95 | 10.906,118 /12.355,356ms/query |
| Stage1 RAM/VRAM peak | 3755,66 /842,04MiB |
| Rerank RAM/VRAM peak | 2209,50 /4881,03MiB |

Không gồm download/checksum/load trong encoding/query. Synchronize và warmup có thực hiện. RAM chỉ lấy mẫu giữa query; VRAM PyTorch allocated. Process riêng, không suy end-to-end serving hoặc cộng P95. Chưa đo GPU96GB hoặc thời gian4181query.

## Kiểm triển khai

108unit test PASS (`outputs/full_val_tests.log`). Test mới kiểm notebook cells parse được, command chỉ fullval/BGE, config chặn subset/smoke trước tạo output, đủ query/gallery, ngân sách dưới4B, runtime revision/hash mismatch bị từ chối. Compliance audit độc lập PASS.

Notebook `kaggle/cirr_bge_qwen_full_val_rtx6000.ipynb`; codeZIP `outputs/kaggle_full_val_v1/cirr_code.zip`,1.308.847byte/107file trong component manifest. Kiểm CRC toàn ZIP và SHA256 từng file/khớp workspace PASS; không có weights,wheels,ảnh hoặc credentials. Không chạy GPU Kaggle; bàn giao người dùng chạy theo `docs/kaggle-full-val.md`.

Tái dùng4Dataset: cirr-code mới, cirr-dataset, teacher-deps, cirr-runtime cũ. Nếu chưa có runtimeDataset thì upload ZIP cũ khoảng5,43GB; không cần teacher32B hoặc student-backbone. Chưa hỗ trợ resume giữa session; khi lỗi giữ journal/logs và không coi partial là fullval.
