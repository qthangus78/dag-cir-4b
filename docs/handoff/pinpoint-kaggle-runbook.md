# Runbook: chạy Shared Qwen trên PinPoint bằng Kaggle

Tài liệu này hướng dẫn chạy `configs/shared_qwen_huy_phuc.yaml` trên toàn bộ PinPoint: 7.635 query, 109.600 ảnh. Gallery và index được lưu trên Kaggle. Pipeline gồm ba notebook riêng tư do `kaggle/build_pinpoint_shared_qwen.py` sinh ra.

| Notebook | Máy | Internet | Làm gì | Output giữ trên Kaggle |
| --- | --- | --- | --- | --- |
| `cs419-shared-qwen-inputs` | CPU | Bật | Tải checkpoint Qwen3-VL-Embedding-2B và Reranker-2B theo revision đã pin, kèm wheel | `shared_qwen_inputs/` (khoảng 9 GB) |
| `cs419-pinpoint-gallery` | CPU | Bật | Tải bản phát hành PinPoint tại commit `059d6e4` (không kèm `evaluate.py`), rồi tải toàn bộ ảnh từ CDN Pinterest vào 16 file ZIP. Có file đánh dấu `.cs419_eval_only` | `pinpoint_gallery/` (khoảng 8–10 GB) |
| `cs419-pinpoint-shared-qwen` | RTX PRO 6000 | Tắt | Index gallery, Stage 1, verifier, trộn điểm. **Không chấm nhãn** | `pinpoint_shared_qwen/` gồm index gallery (khoảng 1,8 GB) và ranking |

## Luật cần giữ

- **DR-02.** PinPoint chỉ dùng để đánh giá. Notebook GPU không tính metric.
- **Chỉ chấm một phương pháp trước hạn nộp.** `scripts/score_pinpoint.py` chấm trên máy local qua cùng khóa với `run_retrieval.py --final-pinpoint-eval`, tức file `docs/submissions/final_pinpoint_eval_lock.json`. Trước 23/12/2026:
  - mỗi nhóm chỉ chấm được **một** phương pháp;
  - chỉ chấm ranking sau trộn;
  - Stage 1 và verifier-only chỉ được chấm sau hạn.

  Lần chấm đầu tiên sẽ khóa phương pháp cho cả nhóm. Vì vậy chỉ chấm sau khi đã chốt cấu hình (16/12) và commit.
- **Không dùng điểm PinPoint để chọn** model, prompt, ngưỡng hay trọng số.
- **License.** Dữ liệu PinPoint theo CC BY 4.0, ảnh theo CC BY 2.0. Giữ notebook ở chế độ riêng tư và giữ `image_attribution.json` cạnh ảnh.
- **Rủi ro tài khoản khi dùng RTX PRO 6000.** GPU này đến từ cuộc thi `generalist-gaming-agent`. Dùng cho việc khác có thể vi phạm điều khoản Kaggle. Người dùng đã chấp nhận rủi ro này.

## Các bước (PowerShell)

```powershell
# 1. Sinh notebook. Bản smoke chạy 20 query nhưng index toàn bộ gallery.
py -3.14 kaggle/build_pinpoint_shared_qwen.py --query-limit 20 --slug cs419-pinpoint-shared-qwen-smoke

# 2. Hai notebook CPU, chạy song song được.
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\inputs" --timeout 5400
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\gallery" --timeout 21600
kaggle kernels status tnina2612/cs419-shared-qwen-inputs
kaggle kernels status tnina2612/cs419-pinpoint-gallery

# 3. Sau khi cả hai COMPLETE: chạy smoke trên RTX (khoảng 45–60 phút, phần lớn là index gallery).
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen-smoke" --accelerator NvidiaRtxPro6000 --timeout 32400

# 4. Smoke đạt: commit trước (scorer từ chối notebook sinh từ cây bẩn), rồi sinh bản chạy đủ.
#    Bản này mount output smoke để dùng lại index gallery khi code và config không đổi.
py -3.14 kaggle/build_pinpoint_shared_qwen.py --resume-from tnina2612/cs419-pinpoint-shared-qwen-smoke
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen" --accelerator NvidiaRtxPro6000 --timeout 32400

# 5. Tải kết quả về.
kaggle kernels output tnina2612/cs419-pinpoint-shared-qwen -p outputs/kaggle_runs/pinpoint
```

Smoke đạt khi log có đủ các dòng sau:

- `Shared Qwen` với bảng audit 3.536.942.080 tham số;
- `Encoding the PinPoint gallery (109,600 images)` hoặc số ảnh trừ đi số ảnh không tải được;
- `Stage 2 20/20`;
- `Run complete=False`. Giá trị này là đúng, vì bản smoke không bao giờ được coi là hoàn chỉnh.

## Ước lượng thời gian trên RTX PRO 6000

Ước lượng dựa trên [benchmark CIRR của Thắng](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md):

| Bước | Ước lượng |
| --- | --- |
| Nạp model | 2–3 phút |
| Index 109.600 ảnh | khoảng 35–45 phút (55 ảnh/s trên CIRR train) |
| Mã hóa 7.635 query và tìm kiếm | khoảng 2–3 phút |
| Verifier và trộn điểm | khoảng 2,5–3,5 giờ (1,18 s/query trên CIRR; truy vấn nhiều ảnh tốn hơn) |

Notebook dừng Stage 2 sau 7 giờ để Kaggle kịp lưu output. Nếu `run.json` có `"stopped_early": true`, sinh lại notebook với `--slug cs419-pinpoint-shared-qwen-r2 --resume-from tnina2612/cs419-pinpoint-shared-qwen`. Lượt sau dùng lại:

- index gallery;
- `stage1.jsonl`;
- các dòng `stage2.jsonl` đã chấm.

Có thể cần đợi khoảng 15–30 phút trước khi RTX được cấp.

## Output

Toàn bộ output nằm trong `pinpoint_shared_qwen/`:

| File | Nội dung |
| --- | --- |
| `run.json` | Provenance gồm SHA nguồn, commit, hash từng file code xếp hạng, config, audit, GPU, thời gian, VRAM. Có `complete`, `labels_scored: false`, `valid_for_submission: false` |
| `gallery/` | `embeddings.npy`, `gallery.faiss`, `index_metadata.json`. Đây là index gallery PinPoint lưu trên Kaggle |
| `query_embeddings.npy`, `stage1.jsonl` | Vector query và top 50 của Stage 1 |
| `stage2.jsonl` | Mỗi query một dòng: ranking sau trộn, ranking Stage 1, ranking verifier-only, P(yes), route |
| `predictions.jsonl` | Ranking sau trộn |
| `pinpoint_results_fused.json` | Ranking sau trộn theo định dạng `evaluate.py` chính thức của PinPoint. Key có 5 chữ số, giá trị `retrieved_items`. File cho Stage 1 và verifier-only chỉ do `score_pinpoint.py` sinh ra sau hạn |

Định dạng nộp cho Private Test trên Codabench vẫn chưa được công bố (requirements §11, Q1). Khi có quy cách, sẽ chuyển `predictions.jsonl` sang định dạng đó.

## Chấm điểm (chỉ khi nhóm quyết định)

1. Tải `pinpoint_licensed.parquet` và `index_signatures.txt` tại cùng commit vào `data/pinpoint`. Thư mục này đã được git-ignore.
2. Chạy `python -m src.data.pinpoint_dataset data/pinpoint` một lần để đăng ký guard.
3. Commit để cây sạch, rồi chạy:

```powershell
$env:PYTHONIOENCODING = "utf-8"
py -3.14 scripts/score_pinpoint.py --run-dir outputs/kaggle_runs/pinpoint/pinpoint_shared_qwen --data-dir data/pinpoint
```

Script từ chối chấm trong các trường hợp sau:

- cây git bẩn, hoặc notebook được sinh từ cây bẩn;
- code nhúng trong notebook khác code local;
- code xếp hạng hoặc config khác với lúc chạy trên Kaggle;
- run chưa hoàn chỉnh hoặc dùng model fallback;
- khóa đã được nhận cho một phương pháp khác.

Lần chấm đầu tiên ghi `docs/submissions/final_pinpoint_eval_lock.json`. Phải commit file khóa này.

## Verifier per-condition (ADR 0012)

[ADR 0012](../decisions/0012-clause-condition-splitter.md) thêm bộ tách điều kiện theo mệnh đề. Các bước:

1. **So sánh trên CIRR val trước.** Notebook này dùng lại `cs419-shared-qwen-inputs` và dataset CIRR công khai:

   ```powershell
   py -3.14 kaggle/build_cirr_condition_compare.py
   kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-cirr-condition-compare" --accelerator NvidiaRtxPro6000 --timeout 32400
   ```

   Kết quả nằm ở `cirr_condition_compare/summary.md` và `metrics.json`. Chọn phương pháp theo luật đã chốt trong ADR 0012.

2. **Chạy PinPoint với config per-condition.** Không dùng lại được index của lượt holistic, vì config và code xếp hạng đã đổi. Lượt này sẽ index lại gallery, mất khoảng 18 phút:

   ```powershell
   py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_per_condition.yaml --slug cs419-pinpoint-per-condition
   kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-per-condition" --accelerator NvidiaRtxPro6000 --timeout 32400
   ```

3. **Chấm.** Chỉ chấm YAML của phương pháp đã chọn theo luật trong ADR 0012, sau khi ADR được chuyển sang "Đã quyết định". Ngày 2026-12-15, ADR 0012 đã chọn **holistic**:
   - Nếu chọn per-condition: dùng `--config configs/shared_qwen_per_condition.yaml` với lượt chạy ở bước 2.
   - Nếu chọn holistic: chạy lại PinPoint ở HEAD với `--config configs/shared_qwen_huy_phuc.yaml`, rồi chấm lượt đó.

     ```powershell
     py -3.14 kaggle/build_pinpoint_shared_qwen.py --config configs/shared_qwen_huy_phuc.yaml --slug cs419-pinpoint-holistic-head
     kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-holistic-head" --accelerator NvidiaRtxPro6000 --timeout 32400
     ```

   - Trước hạn, không chấm lượt v1 ở **bất kỳ commit nào cũ hơn commit thêm `_locks_in_git_history`** (gồm `33bf254`, `0b35c38`, `0c3fc4e`), vì code khóa ở các commit đó chưa đọc lịch sử git.
   - Ngay trước khi chấm, chạy `git fetch --all --prune` để thấy khóa mà thành viên khác vừa push. Nếu không đọc được lịch sử git, script sẽ dừng.
   - Trước hạn, khóa chỉ cho chấm **một** phương pháp. Từ bản này, khóa còn đọc mọi bản `final_pinpoint_eval_lock.json` từng được commit trên mọi ref. Vì vậy sau khi chấm phải **commit và push file khóa ngay**.
   - Sau hạn, script replay thêm mọi cách gộp điểm từ `verifier_detail`. Lúc đó lượt v1 có thể chấm làm ablation, bằng cách checkout `33bf254`.

## Ghi chú cho báo cáo (RR-05)

Khi chạy theo chuỗi resume, `performance_new_queries` trong mỗi `run.json` chỉ tính các query mới chấm ở lượt đó. Khi báo cáo độ trễ và VRAM đỉnh, gộp số liệu từ mọi lượt trong chuỗi. Báo cáo phần index gallery riêng.
