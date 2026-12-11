# 2026-12-10 — Review lỗi fullval và sửa bootstrap/batching96GB

- **Người chạy:** Bảo trên Kaggle; Codex review và smoke bản sửa local theo `log-experiment`.
- **Câu hỏi:** fullval v1 lỗi ở đâu; dùng lại dependency Input và tăng thông lượng96GB thế nào?
- **Artifact gốc:** `kaggle_results/bge_qwen_full_val_20261210_113429_results.zip`, SHA256 `63b8903ff6e2764ab911cbc1cd825859bc3d1f5dd545413d9b45b4258cb1cd1c`. Giữ nguyên ZIP, không thực thi source đi kèm.
- **Commit Kaggle:** không có Git; source snapshot khớp hash provenance. Local sửa/smoke dựa `4b7855c`, cây Git bẩn, không commit/push.
- **Config v1 thực:** BF16, gallerybatch32, rerankerbatch8, Top50, fusion0,68, pixel4096..262144; BGE/Qwen revisions như ADR0014. Không head/gate/clone penalty/normalizer.
- **Dữ liệu:** full CIRR val4181query/2297ảnh; kiểm hash dataset và50ID duy nhất/query, không reference, thứ tự khớp selection PASS. Không train/PinPoint.
- **Phần cứng v1:** RTX PRO6000 Blackwell96GB (94,9705GiB), Linux, Python3.13.16, torch2.11.0+cu130, torchvision0.26.0+cu130, Transformers5.26.0, NumPy2.2.6/Pillow11.3.0. Internet OFF.

## Lỗi và kết quả thực có

BGE hoàn tất toàn bộ query. Qwen weights nạp thành công nhưng warmup gọi `_score_with_vlm` import `qwen_vl_utils` thất bại. Teacher overlay không cần utility đó nên lock teacher không chứa package; máy local có sẵn nên smoke trước không phát hiện thiếu dependency môi trường Kaggle.

**Rerank0query hoàn tất**, `comparison.complete:false`, không có metric retrieval cuối. Đây không phải OOM hoặc model fallback. Không xem BGE-only là kết quả toàn pipeline.

Tính lại từ `bge.retrieval.json` bằng evaluator hiện tại:

| Stage1 | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,42693 | 0,54354 | 0,55595 | 0,56164 | 0,56274 |
| Recall | 0,42693 | 0,73356 | 0,82492 | 0,91342 | 0,95073 |

Overall stage1=0,60139. Gallery encoding8,741s; stage1mean/P95=17,026/32,979ms/query; RAM/VRAM peak2945,29/842,04MiB. Đây là PyTorch allocated sau resetquery, không peakgallery hay toànVRAM hệ thống. PeakRAM lấy mẫu giữa query. BGE auditor427.616.513 exact; chưa có resultaudit cuối cho Qwen. Rawreview: `outputs/full_val_kaggle_failure_review.json`.

## Sửa code và policy

1. Thêm `kaggle/retrieval-extra-requirements.txt`: qwen-vl-utils0.0.14, av16.0.1, requests2.34.2 và dependency closure. Cài extras từ wheelhouse runtime hiện có, không thay teacherlock/torch hoặc yêu cầu upload wheelhouse mới. Import thực trong subprocess cùng overlay trước BGE.
2. Thêm `score_pairs` cho Qwen, giữ prompt/imageorder/score calculation; path single-query gọi cùng hàm. Gom pair nhiềuquery để vượt giới hạn50candidate/query của batching cũ.
3. Gallerybatch256, calibration rerank16/32/64/128/256/512. Chọn throughput cao nhất trong peakallocated≤86GiB/free≥6GiB; không đọc nhãn hoặc dùng quality để chọn. OOM chỉ chia đôi và tính failure/cleanup trong throughput. Các query được ghép lại đúng thứ tự trước metric.
4. Profiling rõ mixed-query completion span, throughput wall-time và batch/OOM; calibration tách riêng. Không so span này với latencyonline serial hoặc cộng các row dùng chung batch. Provenance thêm versionqwen/av/requests và CPUthread environment.
5. Thêm rule `.agents/rules/rtx6000-performance.md`, AGENTS.md liên kết bắt buộc cho code nhắm RTX6000. Mục tiêu tối ưu thông lượng thực, không cấp phát giả hoặc đổi model/pixel để lấp96GB. ADR0015 ghi thay đổi protocol.

## Kiểm dependency và smoke bản sửa

Metadata dependency closure Linux PASS cho cp311/cp312/cp313,44package mỗi tag, từ teacher-deps + extras runtime. Bằng chứng: `outputs/full_val_retrieval_deps_validation.json`. Đây là kiểm wheel/metadata, không giả đã chạy import Linux trên máy Windows.

Smoke CUDA local bằng bản sao config:2query, toàn2297ảnh, imagebatch8, candidates2/4/8, target5,8GiB/free0,5GiB. Không dùng configfullval để cắt query. Lệnh:

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='8'
$env:MKL_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='8'
.\artifacts\cuda_env\Scripts\python.exe -B -u pipeline_lab/run.py --config outputs/full_val_mixed_local_smoke.yaml --runtime-dir outputs/kaggle_components/cirr_runtime --smoke --pipelines bge --output-dir outputs/full_val_mixed_local_smoke_v2
```

RTX5060 Laptop8GB, torch2.11.0+cu128/Transformers5.26.0. Chọn batch4 vì probe4,740cặp/s cao hơn batch8=4,143cặp/s; không chọn lớn nhất chỉ để dùngVRAM. Inference100cặp đạt4,611cặp/s, peakallocated4464,41MiB,0OOM. Hai query đều targetrank1; mẫu quá ít để kết luận chất lượng. Mode `fallback_mode:false`, `valid_for_submission:false` vì experiment. Tổngmodel exact2.555.148.545. Mapping qua ranh giới query đã chạy thật; journal2query đầy đủ. Artifact giữ sourcehash lúc smoke; sau smoke chỉ thêm thông tin provenance, không thay phép tính score.

Full113test PASS; targeted14test PASS sau cập nhật cuối. Bao phủ chọn throughput thay batchlớn nhất, mapping/journal qua query, singlequerydelegation, fullvalguard, runtimehash và bootstrap cài/import dependency trước job. TestOOMsplit có sẵn kiểm thứ tự và cleanup, vẫn PASS. Compliance audit độc lập PASS; đã đồng bộ docs/code notebook và giữ ADR0014 như lịch sửv1.

## Bàn giao và giới hạn

Code mới: `outputs/kaggle_full_val_v2/cirr_code.zip`; notebook `kaggle/cirr_bge_qwen_full_val_rtx6000.ipynb`. Giữ4Dataset cũ, chỉ update code/importnotebook rồi chạy sessionmới. Không upload lại CIRR/runtime/teacher-deps; không teacher32B. Chưa đo mixedbatch16..512 trên96GB, chưa có kết quảrerankfullval, không hứa đã tối ưu toànGPU hoặc tốc độ cụ thể. Không tự mở rộng nhãn/train hay nộpCodabench trong lượt sửa này.
