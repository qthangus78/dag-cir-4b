# RTX PRO6000 96GB — Internet OFF

**Public test để nộp BGE100+Qwen:** [runbook public RTX](../../docs/kaggle-public-rtx6000.md).
Notebook/code mới theo ADR0024, không dùng notebook validation dưới đây để tạo bài nộp.
Chạy Stage Test, review/commit source, Stage Package rồi import notebook đi cùng `cirr_code.zip`.
Giữ CIRR/deps/runtime Inputs cũ, InternetOFF; không Clipstral/vLLM.

**Notebook hiện hành đã đổi sang BGE50/BGE100 + Qwen HF fullval**, không dùng Clipstral.
File vẫn là `cirr_bge_clipstral_qwen_hf.ipynb`; tiêu đề cell đầu ghi rõ phép so mới.
Gắn **4Input**: code mới `bge_depth_v4`, CIRR, teacher-deps, cirr-runtime cũ.
Không cần ensemble-extra. Giữ `QUERY_LIMIT=0`, Internet **OFF**.
Xem [hướng dẫn chạy tiếp](../../docs/kaggle-next-runs.md); bạn chạy test/đóng gói trước upload.
Hai config mới chưa có kết quả GPU. Sinh notebook bằng `kaggle/shared/build_next_notebooks.py`.

## Protocol ensemble/candidate-pools trước, giữ để đối chiếu

Các hướng dẫn5Dataset dưới đây dành cho notebook lịch sử, không áp dụng BGE50/100 hiện hành.

**Đã có kết quả GPU thật:** [review candidate-pools ngày11/12](../../docs/experiments/2026-12-11-candidate-pools-rtx6000-review.md)
xác nhận hoàn tất pilot128query/toàn2297ảnh, đủ16replay, không fallback/OOM.
BGE100 chỉ tăng nhẹ so BGE50; ensemble tăng độ phủ nhưng giảm điểm xếp hạng.
Chưa chạy ensemble fullval; không coi pilot này là kết quả4181query.

Thêm pilot từ reviewNewIdeas: chọn `EXPERIMENT = 'candidate-pools'`, giữ
`POOL_QUERY_LIMIT = 128` ở cell thiết lập. So BGE50/RRF50/BGE100/union100, chấm mỗi
cặp một lần và replay4alpha trên CPU, output50. Cần **codeZIPv3** mới, giữ4Input khác
và Internet OFF. Nhánh `top50` vẫn fullval như trước. Không tự chạy fullpoolpilot khi
chỉ muốn tiếp tục nhánh cũ. [Protocol/review](../../docs/research/2026-12-11-new-ideas-review.md).

Import `cirr_bge_clipstral_qwen_hf.ipynb` trong thư mục này; chọn GPU RTX PRO6000,
giữ Internet OFF. Notebook chạy **full4181query** bằng BF16, đối chứng BGE+Qwen
và ensemble BGE+Clipstral RRF+Qwen tuần tự; mỗi nhánh rerank50candidate/query.

Gắn **5 Dataset**: code mới `cirr-code`, `cirr-dataset`, `teacher-deps`,
`cirr-runtime` BGE/Qwen cũ, và `cirr-ensemble-extra` mới. Extra chứa Clipstral
đúng revision cùng wheel OpenCV Linux cho Python3.11/3.12/3.13.
Không cần teacher32B/student-backbone, không upload lại CIRR/BGE/Qwen cũ.

Tạo bundle và xem thiết lập trong [hướng dẫn](../../docs/kaggle-ensemble.md).
Code ZIP nằm ở output mới dành riêng RTX6000; không dùng ZIP vLLM lịch sử.
Nhánh candidate-pools đã qua GPU Kaggle thật; nhánh ensemble `top50` fullval chưa có kết quả mới. Nếu môi trường/CUDA/import lỗi,
tải ZIP log cuối, không bật Internet hoặc đổi model để tiếp tục.
