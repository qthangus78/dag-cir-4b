# 2026-12-10 — Log trực tiếp notebook, smoke v3 và rà khả năng vLLM

- **Người chạy:** Codex theo góp ý người dùng.
- **Câu hỏi:** gallery/calibration/rerank log có đi qua mọi tầng subprocess ra console ngay lúc chạy không?
- **Commit:** `4b7855c`, cây Git bẩn; không commit/push. Source snapshot/hash và trạng thái Git thực trong `outputs/full_val_live_progress_smoke_v3/provenance.json`.
- **Config smoke:** `outputs/full_val_mixed_local_smoke.yaml`, cùng debug configv2:2query, toàn2297ảnh, imagebatch8, calibration2/4/8,target5,8GiB/free0,5GiB. Không sửa fullvalconfig thành subset.
- **Phương pháp:** BGE native + Qwen2B, model revisions/prompt/pixel/Top50/fusion giữ nguyên v2, không head/gate/clone penalty. Không train hoặc PinPoint.
- **Phần cứng:** RTX5060 Laptop8GB, Windows/Python3.13.17, torch2.11.0+cu128/Transformers5.26.0. Offline runtime đã kiểm SHA. Không chạy lại fullval hoặc GPU96GB.
- **Mode:** `fallback_mode:false`, `valid_for_submission:false` vì experiment, tổng exact2.555.148.545.

## Nguyên nhân và sửa

V2 worker có print tiến độ, nhưng runnerparent dùng subprocess.run redirect vào file. Outer notebookmonitor chỉ đọc stdout của parent nên không thấy calibration hoặc ảnh/query đã xử lý.

V3 dùng run_streamed để tee từng dòng worker ra parentstdout và file với flush; outermonitor truyền tiếp vào cell, heartbeat giữ nguyên. Worker kế thừa processgroup để cancellation của monitor vẫn bao trùm con. Thêm phase/load/warmup, gallerycount, calibrationSTART/probe/SELECTED/OOM, query/pair/imageoccurrences, elapsed/ETA/throughput và VRAMallocated/reserved/free. Counter ảnh gallery theo galleryID; imageoccurrences có lặp do cùngảnh đi qua nhiềuquery.

Callback tiến độ nằm trong loop prefetch BGE hiện có, không chia gallery thành nhiều call riêng làm mất overlapdecode/GPU. Callback không thay embedding/fusion. Memorysnapshot theo batch lưu trong result; metrics/ranking unchanged method. Có overhead logging nhỏ, chưa benchmark độ chậm riêng trên96GB.

## Lệnh smoke

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
$env:OMP_NUM_THREADS='8'
$env:MKL_NUM_THREADS='8'
$env:OPENBLAS_NUM_THREADS='8'
.\artifacts\cuda_env\Scripts\python.exe -B -u pipeline_lab/run.py --config outputs/full_val_mixed_local_smoke.yaml --runtime-dir outputs/kaggle_components/cirr_runtime --smoke --pipelines bge --output-dir outputs/full_val_live_progress_smoke_v3 > outputs/full_val_live_progress_smoke_console.log 2>&1
```

Redirect PowerShell local tạo consolefile UTF16; workerlogs doPython ghi UTF8. NotebookLinux stream UTF8, không thay stdoutencoding của model.

## Bằng chứng chạy

Parentconsole có mốc2297/2297 gallery,2/2 retrieval,calibrationSTART2/4/8 vàSELECTED4,100/100pair,2/2query,200/200imageoccurrences, allocated/reserved/free. Điều này kiểm cả đường model→workerstdout→parent, không chỉ có print trong filecon.

Lượt2query/100pair hoàn tất, chọnbatch4,0OOM,25memorysnapshots,4,775cặp/s, peakallocated4464,41MiB, peakRSS2078,83MiB. Hai query đều targetrank1 ở mọi cutoff cuối; đây chỉ là smoke chức năng, không kết luận chất lượng hoặc tốc độ96GB. Metric/predictions/rawjournal giữ trong output, không thay artifactfullvalv2 đã có.

118unit test PASS. Testtee xác nhận dòng đầu đã xuất ra console và flushfile trước khi đọc dòng tiếp, testchildprocess thật console=file, calibrationSTART/SELECTED, ETA/memory/occurrences, callback array_equal before/after và mốc2/5,4/5,5/5. Compliance auditor yêu cầu giữ prefetch, đã sửa và review lại PASS. Không chạy demo production hoặc push.

## vLLM và ghi chú lâu dài

Thêm yêu cầu log trực tiếp vào AGENTS.md và ruleRTX6000. BackendvLLM mới chỉ rà khả năng: [researchnote](../research/vllm-compatibility-2026-12-10.md) ghi nguồn tài liệu/model support, version/dependencies và các phép đo cần làm. vLLM0.23.0 yêu cầu SDKopenai/anthropic trực tiếp theo metadataPyPI, trong khi ruleproject cấm tự càiSDK kể cả gián tiếp. Không cài vLLM hoặc SDK, không nới auditor, không hứa speedup. Đây là giới hạn ruleproject/dependency, không nói enginevLLM là proprietary.

Bàn giao `outputs/kaggle_full_val_v3/cirr_code.zip`,1.323.392byte,114filemanifest; CRC vàSHA256 từngfile/khớp workspace PASS. Notebookfullval đã cập nhật mô tả log. Dùng lại4Dataset, InternetOFF; không cần weights/deps mới hoặc chạy lại fullval chỉ để kiểm lại chất lượng.
