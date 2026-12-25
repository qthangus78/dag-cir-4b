# 2026-12-21 — Tiếp tục chấm teacher V8 trên Kaggle

- **Người chạy** Codex trên tài khoản Kaggle của Bảo.
- **Mục tiêu** Chấm 9.601 query còn lại trong roster 11.641 query của lượt teacher V8. Lượt trước có 2.040 query riêng biệt với đủ 20 điểm. Manifest cũ ghi 2.020 vì lần cập nhật gần nhất diễn ra trước khi lưu output. Đã đối chiếu từng dòng ranking với top 20 Stage 1 và ID trong hai file xuất.
- **Commit** `79ea9b608e762dd87083f1038e1722b482febccb`, cây Git có thay đổi. Dùng mã từ notebook đã chạy. SHA-256 module nhúng của bản tiếp tục là `24de99abd2103b191f36c3ecaac0c24f8f2319f09cd0ff3361583e3f07ceb4dd`. [Notebook nguồn](https://www.kaggle.com/code/bonguynvnl/cir-v8-teacher-5h)
- **Dữ liệu** Roster teacher của gói train V8 với CIRR train, FashionIQ, CIRCO, LaSCo, M-FashionIQ, MERIT và OACIRR Fashion. Hai phần có 4.801 và 4.800 query, được cân theo nguồn, số ảnh tham chiếu và trạng thái cache. Hai phần dùng lại 30.290 vector gallery S1. Mỗi phần dùng lại 980 top 20 đã lưu. 7.641 query còn thiếu top 20 chạy thêm Stage 1 trên các vector đã có.
- **Cấu hình** Notebook riêng tư, Internet tắt, RTX PRO 6000, BF16. BGE-VL-MLLM-S1 tại `455ac20c111813fbb263dd0f22d47d173a971582`. Qwen3-VL-Reranker-8B tại `b212dc8c91a8164aef1ea2de9c1a867611e75c04`. Mỗi query chấm 20 ứng viên. CLI nhận thời hạn 32.400 giây mỗi phiên. Notebook chừa 480 giây trước thời hạn để lưu kết quả.
- **Trạng thái xuất** Cấu hình giữ `train_eligible: false` và `valid_for_submission: false`. Đây là lượt chấm teacher ngoại tuyến theo ADR 0015 với model vượt ngân sách 4B của pipeline dự thi. Notebook yêu cầu model thật và xuất `fallback_mode: false` khi chạy. [ADR 0015](../decisions/0015-offline-labeling-approval.md)

## Lệnh đã chạy

~~~powershell
kaggle -W kernels push -p artifacts/kaggle/bao-teacher-resume-staging/cir-v8-teacher-resume-1 --accelerator NvidiaRtxPro6000 --timeout 32400
kaggle -W kernels push -p artifacts/kaggle/bao-teacher-resume-staging/cir-v8-teacher-resume-2 --accelerator NvidiaRtxPro6000 --timeout 32400
~~~

Đã xác thực tài khoản `bonguynvnl` trước hai lệnh. Kaggle nhận phiên bản 1 cho cả hai notebook. Mã SHA-256 notebook lần lượt là `8d48c3d8240e95c576c471e999303e8f454114b6cd566d8efb96d5f6dca52741` và `26d954464a77fa2fde3d45214dccf32e9b6e142c34a98f4de606599f9f95c48c`. Các đường dẫn lệnh là thư mục staging tạm của lần push. [Phần 1](https://www.kaggle.com/code/bonguynvnl/cir-v8-teacher-resume-1/versions/1) · [Phần 2](https://www.kaggle.com/code/bonguynvnl/cir-v8-teacher-resume-2/versions/1)

## Kết quả

Đã biên dịch các cell và module, kiểm tra hai phần không giao nhau, đối chiếu gallery cục bộ và chạy kiểm tra nhánh dùng lại hoặc tính mới top 20 với checkpoint đã tải. TODO cập nhật số query thực chạy, số tham số đo trên phiên mới, thời gian dựng FAISS từ vector có sẵn, thời gian rerank và VRAM từ manifest khi có kết quả. Phạm vi công việc dừng ở biên nhận push theo yêu cầu.


## Đẩy lại với ảnh Docker RTX ngày 22/12

Hai notebook phiên 1 có trong danh sách riêng tư của Bảo. Cả hai dừng ở bước kiểm GPU với `CUDA hardware: []`, trước khi chấm query. Metadata phiên 1 đã mang ảnh Docker mặc định từ bản notebook được tải lại. Hai lệnh push phiên 2 dùng ảnh Docker `gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf` từ gói teacher gốc. Mã notebook, dữ liệu và phân phần giữ nguyên. Kaggle xác nhận tiếp nhận phiên 2. [Phần 1](https://www.kaggle.com/code/bonguynvnl/cir-v8-teacher-resume-1/versions/2) · [Phần 2](https://www.kaggle.com/code/bonguynvnl/cir-v8-teacher-resume-2/versions/2)
