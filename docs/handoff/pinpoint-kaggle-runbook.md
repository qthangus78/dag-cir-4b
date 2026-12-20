# Runbook: chạy Shared Qwen trên PinPoint bằng Kaggle

Tài liệu này hướng dẫn chạy `configs/shared_qwen_huy_phuc.yaml` trên toàn bộ PinPoint: 7.635 query, 109.600 ảnh. Gallery và index được lưu trên Kaggle. Pipeline gồm ba notebook riêng tư do `kaggle/build_pinpoint_shared_qwen.py` sinh ra.

| Notebook | Máy | Internet | Làm gì | Output giữ trên Kaggle |
| --- | --- | --- | --- | --- |
| `cs419-shared-qwen-inputs` | CPU | Bật | Tải checkpoint Qwen3-VL-Embedding-2B và Reranker-2B theo revision đã pin, kèm wheel | `shared_qwen_inputs/` (khoảng 9 GB) |
| `cs419-pinpoint-gallery` | CPU | Bật | Tải bản phát hành PinPoint tại commit `059d6e4` (không kèm `evaluate.py`), rồi tải toàn bộ ảnh từ CDN Pinterest vào 16 file ZIP. Có file đánh dấu `.cs419_eval_only` | `pinpoint_gallery/` (khoảng 8–10 GB) |
| `cs419-pinpoint-shared-qwen` | RTX PRO 6000 | Tắt | Index gallery, Stage 1, verifier, trộn điểm. Mặc định chỉ suy luận | `pinpoint_shared_qwen/` gồm index gallery (khoảng 1,8 GB) và ranking |

## Lượt tham chiếu ngày 15/12/2026

Nhóm giữ bộ tách theo vai trò ảnh tường minh sau khi so sánh với bộ tách theo mệnh đề trên CIRR val. [ADR 0012](../decisions/0012-clause-condition-splitter.md)

Lượt ngày 15/12 dùng commit sạch `f996af0`, đi đường holistic cho cả 7.635 truy vấn và đã chấm bản trộn điểm trên máy local. Hai ảnh CDN trả HTTP 403 nên index thực tế có 109.598 ảnh. Notebook của lượt đó ghi `labels_scored: false` và `valid_for_submission: false`. [Nhật ký lượt chạy](../experiments/2026-12-15-pinpoint-holistic-head.md)

## Quy định hiện hành

Theo [ADR 0016](../decisions/0016-pinpoint-evaluation.md), nhóm bỏ khóa một phương pháp. Có thể chấm các phương pháp đã xác định trên CIRR. Chấm cục bộ tách khỏi việc kiểm tra trước khi nộp.

- **DR-02.** PinPoint dùng để suy luận và đánh giá. Chọn mô hình và checkpoint dựa trên CIRR.
- **LoRA V5.** Dùng `python kaggle/build_pinpoint_shared_qwen.py --owner bonguynvnl --lora-v5`. Thêm `--v5-metrics` để tính điểm sau khi xuất ranking. Log V6 và V7 ghi các luồng chạy nghiên cứu riêng. [V6](../experiments/2026-12-19-pinpoint-lora-v6.md) · [V7](../experiments/2026-12-19-pinpoint-lora-v7.md)
- **Chấm cục bộ.** Chỉ tính điểm các phương án đã xác định độc lập với nhãn PinPoint. Kiểm tra điều kiện xuất và nộp ZIP theo quy trình riêng.
- **License.** Dữ liệu PinPoint theo CC BY 4.0, ảnh theo CC BY 2.0. Giữ notebook ở chế độ riêng tư và giữ `image_attribution.json` cạnh ảnh.
- **Tài nguyên Kaggle.** Dùng GPU mà tài khoản được phép sử dụng cho đồ án. Các lệnh dưới đây minh họa cấu hình RTX PRO 6000 của lượt đã ghi nhận.

## Các bước chạy suy luận (PowerShell)

Chạy từ thư mục gốc với môi trường Python đã kích hoạt. Ví dụ dùng tài khoản mặc định `tnina2612`. Nếu chạy bằng tài khoản khác, thêm `--owner` vào cả hai lệnh dựng notebook và thay tên chủ sở hữu trong các lệnh Kaggle và `--resume-from`. Sinh lại notebook với YAML đã chọn theo [ADR 0018](../decisions/0018-yaml-submission-trace.md). Trạng thái Git không chặn xuất ZIP.

```powershell
# 1. Sinh notebook. Bản smoke chạy 20 query nhưng index toàn bộ gallery.
python kaggle/build_pinpoint_shared_qwen.py --query-limit 20 --slug cs419-pinpoint-shared-qwen-smoke

# 2. Hai notebook CPU, chạy song song được.
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\inputs" --timeout 5400
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\gallery" --timeout 21600
kaggle kernels status tnina2612/cs419-shared-qwen-inputs
kaggle kernels status tnina2612/cs419-pinpoint-gallery

# 3. Sau khi cả hai COMPLETE: chạy smoke trên RTX (khoảng 45–60 phút, phần lớn là index gallery).
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen-smoke" --accelerator NvidiaRtxPro6000 --timeout 32400

# 4. Sau khi kiểm tra smoke, sinh bản chạy đủ từ YAML đã chọn.
#    Bản này mount output smoke để dùng lại index gallery khi code và config không đổi.
python kaggle/build_pinpoint_shared_qwen.py --resume-from tnina2612/cs419-pinpoint-shared-qwen-smoke
kaggle kernels push -p "$PWD\outputs\kaggle_pinpoint\cs419-pinpoint-shared-qwen" --accelerator NvidiaRtxPro6000 --timeout 32400

# 5. Tải kết quả về.
kaggle kernels output tnina2612/cs419-pinpoint-shared-qwen -p outputs/kaggle_runs/pinpoint
```

Smoke đạt khi log có đủ các dòng sau:

- `Shared Qwen` với bảng audit 3.536.942.080 tham số;
- `Encoding the PinPoint gallery (109,600 images)` hoặc số ảnh trừ đi số ảnh không tải được;
- `Stage 2 20/20`;
- `Run complete=False`. Giá trị này là đúng, vì bản smoke không bao giờ được coi là hoàn chỉnh.

## Thời gian trên RTX PRO 6000

[Lượt holistic ngày 15/12](../experiments/2026-12-15-pinpoint-holistic-head.md) mất 212,1 phút cho toàn notebook. Bảng dưới đây là số đo của lượt đó.

| Bước | Thời gian đo được |
| --- | --- |
| Nạp model và audit | 673 giây |
| Index offline 109.598 ảnh | 1.090 giây |
| Mã hóa 7.635 truy vấn và tìm kiếm | 93 giây mã hóa và 203 giây tìm kiếm |
| Verifier và trộn điểm | Trung bình 1.396 ms, P95 1.981 ms mỗi truy vấn |

Notebook dừng Stage 2 sau 7 giờ để Kaggle kịp lưu output. Nếu `run.json` có `"stopped_early": true`, sinh lại notebook với `--slug cs419-pinpoint-shared-qwen-r2 --resume-from tnina2612/cs419-pinpoint-shared-qwen`. Lượt sau dùng lại:

- index gallery;
- `stage1.jsonl`;
- các dòng `stage2.jsonl` đã chấm.

Có thể cần đợi khoảng 15–30 phút trước khi RTX được cấp.

## Output

Toàn bộ output nằm trong `pinpoint_shared_qwen/`:

| File | Nội dung |
| --- | --- |
| `run.json` | Provenance gồm SHA nguồn, commit, hash từng file code xếp hạng, config, audit, GPU, thời gian, VRAM. Ghi riêng `complete`, `labels_scored` và `valid_for_submission` |
| `gallery/` | `embeddings.npy`, `gallery.faiss`, `index_metadata.json`. Đây là index gallery PinPoint lưu trên Kaggle |
| `query_embeddings.npy`, `stage1.jsonl` | Vector query và top 50 của Stage 1 |
| `stage2.jsonl` | Mỗi query một dòng: ranking sau trộn, ranking Stage 1, ranking verifier-only, P(yes), route |
| `predictions.jsonl` | Ranking sau trộn |
| `pinpoint_results_fused.json` | Ranking sau trộn theo định dạng `evaluate.py` chính thức của PinPoint. Key có 5 chữ số, giá trị `retrieved_items`. File cho Stage 1 và verifier-only do `score_pinpoint.py --ablations` sinh ra |
| `export/codabench_submission.zip` | ZIP chứa `submission.csv` dùng ID `pinpoint:q:<số 5 chữ số>` và `pinpoint:img:<signature>` theo Q6. Chỉ xuất cho lượt đầy đủ, truy được YAML, không fallback, đạt kiểm kê và kiểm tra ranking. |
| `export/pipeline_diagnostics.json` | Kiểm kê model và `run_config` gồm đường dẫn, SHA-256 và nội dung YAML đã nạp. `phase_ids_verified: false` ghi trạng thái trước preflight với gói phase. |

Trước khi nộp, đối chiếu gallery index với `images.csv` của Private Test. Chạy `scripts/check_retrieval_export.py` với `--zip`, `--queries-csv` của phase và `--index-dir` đã đối chiếu. Kiểm tra quy cách đóng gói theo Q1 và đối chiếu YAML, model, checkpoint với báo cáo. Chọn bản xuất có `valid_for_submission: true`. [Preflight](../../README.md#local-export-preflight) · [Q1 và Q6](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta)

## Chấm cục bộ

1. Đặt `pinpoint_licensed.parquet` và `index_signatures.txt` từ bản phát hành `059d6e4` trong `data/pinpoint/`. Đăng ký ngay bằng `python -m src.data.pinpoint_dataset data/pinpoint`.
2. Dùng bộ chấm này cho Shared Qwen gốc hoặc V5. Dùng phiên bản mã và YAML khớp với notebook, thêm `--lora-v5` cho adapter V5. Các biến thể V6/V7 dùng lệnh chấm nêu trong log tương ứng.
3. Chọn thư mục chứa `run.json` và `stage2.jsonl`. Bộ chấm kiểm tra hash mã nhúng, mã xếp hạng, dữ liệu, cấu hình và kết quả Stage 2. Lượt thiếu truy vấn hoặc có fallback sẽ bị từ chối.

```powershell
$env:PYTHONIOENCODING = "utf-8"
python scripts/score_pinpoint.py --run-dir outputs/kaggle_runs/pinpoint/pinpoint_shared_qwen `
  --data-dir data/pinpoint --config configs/shared_qwen_huy_phuc.yaml
```

Mặc định chỉ chấm bản trộn. Kết quả nằm trong `pinpoint_metrics.json` hoặc `pinpoint_metrics_local.json` nếu notebook đã tính điểm. Thêm `--ablations` để tính Stage 1, verifier-only và các biến thể có đủ dữ liệu. Điểm chỉ dùng để báo cáo.

## Verifier per-condition (ADR 0012)

[So sánh trên CIRR val](../experiments/2026-12-15-cirr-condition-compare.md) đã hoàn tất. Giữ [lượt per-condition](../experiments/2026-12-15-pinpoint-per-condition-full.md) với `configs/shared_qwen_per_condition.yaml` cho phân tích riêng. Khi chấm, dùng đúng YAML và mã nguồn của lượt đó. Không dùng điểm PinPoint để thay đổi phương pháp.

## Ghi chú cho báo cáo (RR-05)

Khi chạy theo chuỗi resume, `performance_new_queries` trong mỗi `run.json` chỉ tính các query mới chấm ở lượt đó. Khi báo cáo độ trễ và VRAM đỉnh, gộp số liệu từ mọi lượt trong chuỗi. Báo cáo phần index gallery riêng.
