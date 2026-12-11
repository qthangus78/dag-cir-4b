# T4 x2 online — BGE native + residual DAG

**BGE100+Qwen public hiện hành:** [hướng dẫn riêng](../../docs/kaggle-public-bge100.md),
file `outputs/kaggle_public_notebooks/cirr_public_bge100_qwen_t4x2.ipynb`.
T4x2 InternetON, Add Input CIRR đã có. Chạy experiment không cần commit;
chỉ submission mode mới cần source sạch. Phần residual phía dưới là lịch sử.

**Workflow ưu tiên hiện tại đã đổi theo yêu cầu chỉ model gốc, không train:**
[ba notebook public pretrained](../../docs/kaggle-public-pretrained.md), sinh tại
`outputs/kaggle_public_notebooks/`. Chạy `kaggle/prepare_public_notebooks.ps1` để test;
source commit sạch rồi regenerate để có bản READY. Gắn cirr_dataset đã upload.
Notebook residual bên dưới chỉ là lịch sử, không chạy cho mục tiêu mới.

**Notebook hiện hành đã thêm Qwen HF:** native + Qwen so với regularized DAG + Qwen,
giữ3seed42/43/44, không train λ0. Hai GPU chia query rerank, dùng shared candidate scores.
File vẫn là `cirr_native_residual_dag.ipynb`; mặc định **pilot128query**, `QUERY_LIMIT=0`
cho run fullval mới sau review. Internet **ON**; gắn **cirr-dataset bạn đã upload** bằng
Add Input, không upload lại. Code nhúng, không cần code Dataset/checkpoint. CIRR đọc từ
Input; chỉ dependencies/BGE/Qwen tải qua mạng. Không tự tải mirror CIRR.
Xem [hướng dẫn chạy tiếp](../../docs/kaggle-next-runs.md). Tích hợp mới chưa chạy GPU;
sinh notebook bằng `python kaggle/shared/build_next_notebooks.py`.

## Protocol stage1 trước, giữ để đối chiếu

Mô tả λ0/λ1 không reranker dưới đây thuộc lượt đã chạy, không phải job notebook hiện hành.

Notebook cần dùng: **`cirr_native_residual_dag.ipynb`**. Chọn T4 x2, Internet ON, Run All.
Không upload Dataset riêng: code nhúng có SHA256; CIRR mirror tải bằng kagglehub,
BGE tải đúng revision từ HF. Không tải weights Clipstral/Qwen/teacher.

Pipeline: CIRR train đã guard/reserve → BGE frozen FP16 cache → DAG residual head
train FP32 → đánh giá stage1 full4181query. Đối chứng BGE native; hai nhánh train:

- GPU0: native-preserving residual DAG, λ=0.
- GPU1: cùng head/init/order/steps, λ=1 regularization về native.

Cache ban đầu chia train/val trên hai GPU, sau đó unload backbone trước training.
Ba seed42/43/44,8epoch cuối cố định; không chọn epoch/seed tốt nhất. Val chỉ dùng
kiểm identity và đánh giá cuối, không đi vào loss. Không teacher/reranker/PinPoint.

ZIP cuối giữ featurecache,6headcheckpoint, metric/per-query/prediction, drift/loss,
source/config/protocol/checksum và log. Không tự promote checkpoint hoặc nộp bài.
**Đã chạy T4x2 thật:** [review ngày11/12](../../docs/experiments/2026-12-11-native-residual-t4x2-review.md)
xác nhận đủ6run/3seed, đánh giá full4181query và kiểm6checkpoint. λ1 tăng điểm cả3seed,
nhưng CI chứa0; không promote checkpoint. Chưa có residual+Qwen. Hướng dẫn chi tiết:
[protocol DAG T4](../../docs/kaggle-native-residual.md).

Regenerate sau khi sửa code:

```powershell
.\.venv\Scripts\python.exe kaggle/shared/build_next_notebooks.py
```

Notebook ensemble T4 cũ nằm trong ZIP lịch sử; xem [danh mục khôi phục](../../docs/workspace-layout.md).
RTX6000 vẫn chạy ensemble như trước; không cần upload lại bundle RTX6000 chỉ vì thay nhiệm vụ T4.
