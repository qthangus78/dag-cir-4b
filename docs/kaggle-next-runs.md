# Chạy tiếp hai phiên Kaggle sau review ngày11/12

> Yêu cầu mới ưu tiên T4 pretrained-only/full public, không train: dùng
> [workflow public hiện hành](kaggle-public-pretrained.md). T4 residual trong tài liệu
> này là lịch sử. RTX offline không bị đổi thành Internet ON.

Hai notebook giữ đường dẫn cũ nhưng đã đổi nội dung theo ADR0021:

**Đã có kết quả RTX fullval:** [review BGE50/100 ngày11/12](experiments/2026-12-11-bge-depth-fullval-kaggle-review.md).
BGE100 Overall0,69509 so BGE50 0,68859; CI delta chứa0, không tự promote. Các bước
chạy bên dưới giữ để tái lập, không có nghĩa cần chạy lại cùng job.

| Phiên | Notebook | Công việc | Internet |
| --- | --- | --- | --- |
| RTX PRO6000 | `kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb` | BGE50 vs BGE100 + Qwen HF, full4181query | **OFF** |
| T4x2 | `kaggle/t4x2_online/cirr_native_residual_dag.ipynb` | Native vs regularized DAG3seed + Qwen HF, pilot128 | **ON** |

Không chạy lại ensemble Clipstral. T4 đo tác động head, RTX đo candidate depth;
đối chứng native vẫn cần trong T4 vì dtype/caption normalization khác RTX. Không dùng
score RTX thay score T4. RTX đã có kết quả fullval; T4 residual+Qwen trong protocol
này chưa có kết quả được review và đã chuyển thành lịch sử theo workflow public mới.

## Bước1: người dùng chạy test và đóng gói trên Windows

Theo rule mới, agent chỉ sửa file/kiểm nhanh. Bạn chạy từ repo:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\kaggle\prepare_next_runs.ps1
```

Script tự xác định repo, tạo thư mục output mới có timestamp, sinh hai notebook,
chạy toàn bộ unittest, chỉ khi test PASS mới đóng gói `cirr_code.zip`. Không tải
model/package, không chạy pipeline pretrained hoặc thí nghiệm, không upload/commit/nộp bài.
Đường dẫn bundle và log được in cuối. Nếu lỗi, gửi `prepare_console.log` hoặc báo agent
kiểm thư mục `outputs/next_kaggle_prepare_<timestamp>/`; không tiếp tục dùng bundle cũ.
Sinh notebook là thao tác nhỏ chỉ ghi source; chưa thay thế bước test/GPU.

## Bước2: RTX6000 OFF Internet

1. Import notebook RTX từ đường dẫn trong bảng. Chọn RTX PRO6000, **Internet OFF**.
2. Cập nhật Dataset `cirr-code` bằng ZIP code **mới** từ bước1. Giữ3Input cũ:
   `cirr-dataset`, `teacher-deps`, `cirr-runtime`. Tổng4Input. Không cần Clipstral extra.
3. Giữ `QUERY_LIMIT=0`, Run All. Config `bge_depth_rtx6000.yaml` khóa fullval;
   không có sweep alpha hoặc model mới.
4. Xem log gallery2297, query4181, calibration16..512 và số cặp tiến tới418.100.
   BGE50 có209.050cặp, BGE100418.100; shared cache tránh chấm lại209.050cặp.
5. Tải ZIP `bge_depth_rtx6000_<run>_results.zip`. Cần comparison complete,
   query_count4181/full_val true và4replay (hai pool × α0/0,68), paired group CI của delta.

Notebook dùng bộ dependencies HF đã chạy RTX trước; không cài vLLM hoặc bật Internet.
Minmax prior tính riêng theo từng pool như phương pháp đã khóa; chênh lệch gồm tác động
candidate depth và khoảng chuẩn hóa prior, chưa cô lập calibration như một yếu tố riêng.
Không hứa thời gian toàn phiên từ throughput pilot. Dừng với log nếu thiếu Input/import;
reranker OOM chỉ chia batch, giữ model/prompt/dtype/pixel.

## Bước3: T4x2 ON Internet

1. Import notebook T4 mới, chọn **T4 x2 / Internet ON**. Trong Input, thêm **cirr-dataset
   bạn đã upload** (cùng Dataset đang gắn RTX; không cần upload lại). Code nhúng nên không
   cần code Dataset/checkpoint. Chỉ dependencies và pinned BGE/Qwen tải từ Internet.
   CIRR dùng trực tiếp từ Input; thiếu/sai Dataset thì dừng, không tự tải mirror khác.
2. Lần đầu giữ `QUERY_LIMIT=128`. Cache train/val vẫn đầy đủ vì head cần giữ protocol
   đã khóa. Sau review pilot mới đổi `QUERY_LIMIT=0` cho một phiên fullval mới.
3. Run All: tải pinned BGE/Qwen → GPU0cache train/GPU1cache val → unload BGE →
   GPU0 train ba head λ1 → cached Top50 native/3head → unload → hai GPU Qwen shard query.
   Không train λ0 và không chọn best seed. T4 không cộng VRAM thành một GPU32GB.
4. Mỗi GPU thử batch4/8/16/32, allocated≤12GiB/free≥2GiB; hiển thị số query/pair,
   tốc độ/ETA/VRAM. Cặp trùng giữa các seed chỉ chấm một lần/query, trừ probe/warmup.
5. Tải ZIP `residual_qwen_t4x2_<run>_results.zip`. Cần complete/query_count128,
   đủ8replay (native +3seed × α0/0,68), ba checkpoint epoch8 và hai shard không thiếu query.

Kết quả cũ không bị ghi đè; notebook mới chưa hỗ trợ import/resume cache/checkpoint.
Train head vài giây trên cache không là train toàn backbone. Hai GPU concurrent wall
gồm load/warmup/calibration khác inference-only throughput; completion span không là
latency online serial. Mọi output validation-only, không dùng ZIP này nộp Codabench.

## Sau khi chạy

Giữ nguyên hai ZIP và đặt vào `kaggle_results/`, báo agent kiểm tra. Nếu một phiên lỗi,
vẫn tải ZIP partial/log bằng cell cuối. Không promote checkpoint hoặc chạy thêm sweep
chỉ vì một seed điểm cao. Lưu log thí nghiệm sau khi review kết quả thật.

## Cập nhật T4 dùng Input CIRR đã upload

Code/notebook T4 đã sửa sau lần169test PASS ngày11/12. Bản sửa kiểm manifest/metadata
checksum Input, giữ guard/partition/hash ảnh như trước; `logs/data_source.json` ghi nguồn
và `mirror_downloaded:false`. Người dùng đã chạy test bổ sung; kiểm terminal xác nhận
**14test PASS trong3,893s**, gồm tái dùng CIRR Input, chặn metadata bị đổi và dừng trước
download khi thiếu Input. Chưa chạy pipeline GPU mới. Lệnh tái lập tại repo:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_next_notebooks.py -v
```

Không cần đóng gói lại ZIP RTX đã kiểm. Chỉ import bản notebook T4 mới và gắn Dataset
đã có bằng Add Input. Phương pháp/pool/precision/seed/budget không đổi.
