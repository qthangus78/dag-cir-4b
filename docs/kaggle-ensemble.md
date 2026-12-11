# Hai notebook ensemble có đối chứng

> Notebook hiện hành đã chuyển sang BGE50/100 fullval theo ADR0021. Xem
> [hai run tiếp theo](kaggle-next-runs.md). Nội dung bên dưới là protocol lịch sử;
> generator ensemble cũ xuất `outputs/legacy_notebooks/`, không ghi đè notebook đang dùng.

**Kết quả GPU thật ngày11/12:** [candidate-pools RTX6000](experiments/2026-12-11-candidate-pools-rtx6000-review.md)
đã hoàn tất128query/toàn2297ảnh,16replay và15.408cặp shared; không fallback/OOM.
BGE100 tăng Overall nhẹ, ensemble tăng độ phủ nhưng giảm điểm xếp hạng. Chưa có
ensemble fullval4181query. [T4x2 residual](experiments/2026-12-11-native-residual-t4x2-review.md)
cũng đã chạy thật, là thí nghiệm stage1 riêng.

Nhánh mới theo [reviewNewIdeas](research/2026-12-11-new-ideas-review.md): cùng notebook
RTX6000 chọn `EXPERIMENT='candidate-pools'`, pilot128query mặc định; cần
`outputs/rtx6000_offline/ensemble_v3/cirr_code.zip`. Giữ Dataset data/deps/runtime/extra.
`POOL_QUERY_LIMIT=0` chỉ cho run fullval mới sau review. Có4candidatearms và4alpha
replay, score HF chia sẻ; không thêm model hay đổi nhánh T4 residual.

> Cập nhật11/12: T4x2 đã chuyển sang [residual DAG](kaggle-native-residual.md) theo yêu cầu
> tránh trùng GPU. Nội dung T4 ensemble bên dưới là protocol lịch sử; notebook đã chuyển
> vào ZIP lịch sử khi dọn workspace; xem [danh mục khôi phục](workspace-layout.md).
> RTX6000 và ZIP ensemble_v2 giữ nguyên.

## Phương pháp đã khóa

Đối chứng: BGE native Top50 → Qwen HF → fusion0,32minmax(cosine)+0,68Pyes.
Thử nghiệm: BGE Top50 + Clipstral Top50 → RRF(k60), cắt50 → cùng Qwen HF
→ fusion0,32minmax(RRF)+0,68Pyes. Clipstral ghép vector ảnh/text normalize với weight0,5.
Cùng selectionseed419, gallery và số50cặp/query; không train/head/gate/clone penalty.
Đây là so toàn pipeline: RRF và cosine khác thang phân phối, chưa tách tác động calibration.

Model/revision/license theo ADR0013; ngân sách chính xác đã đo lịch sử là
2.555.148.545 đối chứng và3.796.768.770 ensemble. Mỗi worker đếm thực lại,
tính cả backbone indexing đã unload. Hai process đối chứng không phải một ensemble neural mới.
Không PinPoint; toàn bộ output `valid_for_submission:false`, không tạo CSV/ZIP Codabench.

## Hai môi trường

| Mục | RTX6000 offline | T4x2 online |
| --- | --- | --- |
| Notebook | `kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb` | Bản ensemble cũ trong ZIP lịch sử; không còn là notebook T4 hiện hành |
| Config | `configs/kaggle/ensemble_rtx6000.yaml` | `configs/kaggle/ensemble_t4x2.yaml` |
| Code | Dataset code mới | Snapshot source nhúng, không cần clone/push |
| Data | Dataset CIRR hiện có | Tự tải mirror công khai `anhngzv/cirr-cir` bằng kagglehub |
| Weights | Runtime BGE/Qwen cũ + extra Clipstral mới | HF snapshot đã pin; sau download bật HF offline cho inference |
| Mặc định | Full4181query, BF16 | Pilot128query, FP16; QUERY_LIMIT=0 cho fullval |
| Rerank | Hai nhánh tuần tự trên GPU0 | Hai process đồng thời, một process/GPU |
| Batch probe | 16/32/64/128/256/512,≤86GiB/free≥6GiB | 4/8/16/32/64,≤12GiB/free≥2GiB mỗi GPU |

Nguồn online: [Kaggle mirror](https://www.kaggle.com/datasets/anhngzv/cirr-cir),
[kagglehub](https://github.com/Kaggle/kagglehub). Mirror không đổi license gốc CIRR/NLVR2;
không thêm dataset train ngoài. Notebook kiểm đủ4181annotation/2297ảnh và ảnh đọc được,
ghi đường dẫn version mirror và hash dữ liệu. Config khóa dataset SHA256 từ baseline fullval
`cc8bc9c9ba8a12a1d4765964408b37d48ee8370d3d93ae37912af4529aa316f6`;
khác byte ảnh hoặc annotation có liên quan phải dừng trước neural workers.

## Chuẩn bị RTX6000

Giữ nguyên `cirr-dataset`, `teacher-deps`, `cirr-runtime` cũ. Extra mới chỉ cần upload một lần.
Clipstral lấy từ snapshot **đã có trên máy**; script không tải weights. Lệnh có
`--download-wheels` chỉ tải wheel CPU OpenCV Linux, không torch/CUDA hoặc model.
Wheel OpenCV4.12.0.88 phụ thuộc NumPy2.2.6 trong teacher overlay; script kiểm marker Linux
và version trước đóng gói. Vẫn phải kiểm import/forward thực trên Kaggle.

```powershell
.\.venv\Scripts\python.exe kaggle/shared/build_ensemble_notebooks.py
.\.venv\Scripts\python.exe scripts/package_kaggle_components.py --component code --output-dir outputs/rtx6000_offline/ensemble_v3
.\.venv\Scripts\python.exe scripts/package_ensemble_assets.py --model-dir C:/Users/ADMIN/.cache/huggingface/hub/models--mistralai--Mistral-Multimodal-Embed-1B/snapshots/bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff --download-wheels --output-dir outputs/rtx6000_offline/ensemble_extra_v1
```

Nếu output đã tồn tại, chọn suffix mới; không xóa/ghi đè bundle cũ.
Upload `cirr_code.zip` để cập nhật code Dataset; upload `cirr_ensemble_extra.zip` vào Dataset mới.
Gắn tổng5Dataset như README RTX6000. Không cần sửa kernel Kaggle hoặc bật Internet.

## Chạy và đọc kết quả

Import đúng notebook, chọn GPU/mạng, Run All. T4x2 không cần upload Dataset riêng;
vẫn phải import file notebook và có quyền truy cập nguồn công khai. Code nhúng chứa thay đổi
chưa commit, có checksum; thay code thì regenerate, không tải branch GitHub cũ.
T4x2 mặc định pilot vì FP16/thiết bị này chưa được kiểm thực cho workflow mới.

Log sống xuyên subprocess: install/checksum, preflight, gallery images, queries/pairs,
image occurrences, calibration tried/selected, OOM/chia batch, throughput/ETA/VRAM.
Journal giữ hàng hoàn tất; không có resume. Nếu gallery OOM, dừng và giảm batch config cho run mới.
Chỉ chấp nhận comparison complete và đủ số query. Partial/error không được coi là kết quả fullval.

ZIP cuối chứa results, config, source snapshot/hashes, selection, audit, rawscore/prediction,
metrics@1/5/10/25/50, NegRecall, profiling và logs; không weights/data. Ling.Sens. chưa đo
vì không có paired paraphrase. Indexing/calibration/warmup riêng inference;
completion span mixed batch không là online serial latency. T4 concurrent wall không là
độ trễ phục vụ độc lập; không suy speedup với RTX6000 từ khác workload/dtype.

Lượt chuẩn bị ban đầu chỉ kiểm cấu trúc/orchestration bằng test CPU. Candidate-pools RTX6000
đã có kết quả model/GPU thật trong review ngày11/12; không suy nhánh top50 fullval đã chạy.
Giữ nguyên ZIP thật sau review; kết quả và giới hạn đo được ghi trong nhật ký thí nghiệm.
