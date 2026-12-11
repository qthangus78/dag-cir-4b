# T4x2: BGE native và residual DAG bảo toàn native

> Notebook hiện hành đã chuyển sang native/regularized DAG + Qwen HF theo ADR0021;
> [hướng dẫn chạy tiếp](kaggle-next-runs.md). Nội dung dưới là protocol stage1 gốc
> đã chạy; generator cũ xuất `outputs/legacy_notebooks/`.

## Mục tiêu

Thay notebook T4 ensemble bằng một thí nghiệm khác với RTX6000. Student lịch sử đã
thấp hơn native; lượt mới kiểm identity initialization và tác động regularization,
không chạy lại teacher ablation cũ hoặc tăng nhãn teacher.

**Kết quả GPU thật ngày11/12:** [review T4x2](experiments/2026-12-11-native-residual-t4x2-review.md)
đã kiểm đủ6run/3seed/full4181query và6checkpoint. Overall native0,60043,
residual λ0 mean0,60330, λ1 mean0,60673; CI của các delta đều chứa0.
Chưa promote checkpoint hoặc tích hợp Qwen; NegRecall tăng so native.

Notebook: `kaggle/t4x2_online/cirr_native_residual_dag.ipynb`.
Config: `configs/kaggle/native_residual_t4x2.yaml`. ADR0019 mô tả thay đổi kiến trúc.
Internet ON; không upload Dataset riêng. Source hiện tại và reservation được nhúng
trong notebook, kiểm SHA256; tải CIRR mirror `anhngzv/cirr-cir` và BGE đúng revision.
Không cần commit/push; không tải weights Clipstral, Qwen reranker hoặc teacher.

## Ba đối chứng

1. Frozen BGE native: `normalize(raw_reference + raw_text)`.
2. Cùng BGE + residual DAG, loss retrieval trên CIRR train, λ=0.
3. Cùng kiến trúc residual, thêm λ=1 nhân nửa bình phương khoảng cách với native.

Residual dùng DAG cũ để sinh hướng chỉnh sửa, qua Linear(D,D,bias=False) khởi tạo zero.
Với `u=raw_reference+raw_text`, đầu ra là
`normalize(u + residual_scale * norm(u) * projection(DAG(...)))`.
Projection zero làm đầu ra ban đầu đúng native; không giả head đã train. Projection
có gradient bước đầu; gradient tới DAG gốc bắt đầu truyền khi projection khác zero.
Scale0,25, hidden1024, dropout0,0 được khóa trước run. Cả hai nhánh dùng cùng input,
init, shuffle,8epoch và seeds42/43/44; khác duy nhất trọng số regularization.

Head **11.019.776** tham số (DAG10.429.952 + projection589.824). BGE427.616.513,
tổng **438.636.289** mỗi pipeline stage1, đếm thực lại trong worker. Không có reranker.
Nếu tích hợp sau này phải có ADR/đối chứng riêng, không tự nạp checkpoint này vào default.

## Dữ liệu và guard

Train/val giữ nguyên byte metadata từ mirror. Reservation
`cirr_train_group_audit_v1.json` có SHA256 đã khóa như thí nghiệm student cũ.
Loader train gọi cả guard trainable và overlap; chia partition giữ toàn bộ nhóm audit
ngoài train và loại component train có ảnh trùng byte val. Với bản dữ liệu hiện tại,
protocol lịch sử còn3416ảnh/5432query train; runner tính lại, không suy từ tên thư mục.
Val full2297ảnh/4181query có dataset SHA256 baseline đã khóa. Chỉ dùng val để loại
train-overlap, kiểm identity không nhãn và đánh giá checkpoint epoch cuối; không vào loss.

Text qua QueryNormalizer như student cũ, nên baseline có thể khác run ensemble dùng
caption trực tiếp. Backbone FP16 thay BF16; không so chênh lệch với thí nghiệm cũ
như chỉ thay một yếu tố. So nhân quả chính là giữa hai nhánh mới cùng cache/precision.

Loss dùng original targets, mask reference, soft-ambiguous và alias trùng byte;
không thêm positive/negative từ teacher. Đây vẫn là contrastive loss theo nhãn CIRR,
không có xác nhận semantic cho mọi ảnh ngoài target. Không dùng PinPoint ở bất kỳ phase nào.

## Lịch hai GPU và log

- Bootstrap CPU/download → CUDA/import preflight.
- CPU khóa partition, source và snapshot BGE trước neural workers.
- GPU0 encode train, GPU1 encode val, kiểm forward nhỏ trước gallery/text dài.
- Unload backbone bằng kết thúc hai process; khóa hash toàn featurecache.
- GPU0 train residual và GPU1 train regularized đồng thời, mỗi nhánh ba seed tuần tự.
- Mỗi seed kiểm head ban đầu trên train/val, train8epoch rồi đo fullval và lưu checkpoint.
- So từng nhánh với native và regularized với residual bằng paired group bootstrap.

T4x2 không là một GPU32GB. Train head dùng FP32 trên feature FP32 được cache từ BGE FP16.
Giữ nguyên batch256 trong paired test để cùng optimizer steps; không tăng batch hoặc
ép cấp phát VRAM chỉ để lấp GPU. OOM/nonfinite phải dừng và lưu partial, không đổi loss,
batch hoặc chọn checkpoint tốt nhất để tiếp tục. Chưa hỗ trợ resume.

Log trực tiếp qua mọi tầng subprocess và file: phase, ảnh duy nhất/text query/tổng,
epoch/seed, optimizer steps/tổng, loss, native drift, gradient norm, tốc độ/ETA, VRAM.
Heartbeat15s trong download/load/hash/forward lâu. Featurecache hashes, source snapshot,
config và run environment đi cùng ZIP. Checkpoint format riêng, không promote tự động.

## Đọc kết quả

`comparison.json` chỉ complete sau đủ6run, cùng init hash/cache/optimizer steps.
Metrics mAP và Recall@1/5/10/25/50, Overall, NegRecall; Ling.Sens. chưa đo vì không có
paired paraphrase. Báo delta/CI theo cụm ảnh, từng seed, train loss và native drift.
CIRR val đã được xem; CI không chứng minh generalization trên private test.

Feature encoding/indexing, train và evaluation được ghi riêng. RAM/VRAM evaluation
chỉ là cached-feature stage1; timing/query là amortized batch, không end-to-end online
serial latency. Không lấy số này so trực tiếp reranker throughput RTX6000.

ZIP cuối có featurecache,6headcheckpoint, predictions/per-query/metrics/history,
source/config/protocol và log; không chứa BGE pretrained weights/ảnh. Mọi output
`valid_for_submission:false`. Giữ ZIP gốc cả khi lỗi, review rồi dùng log-experiment
khi có kết quả chạy thật. Lượt chuẩn bị ban đầu chỉ test CPU/mô phỏng; lượt Kaggle đã chạy
model/train thật được ghi riêng ở review ngày11/12 phía trên.
