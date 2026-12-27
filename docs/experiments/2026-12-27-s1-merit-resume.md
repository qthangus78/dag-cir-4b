# 2026-12-27 — Chấm tiếp MERIT bằng Qwen3-VL-Reranker-8B

Gửi notebook theo yêu cầu của Thắng tại commit `10e99aa01809c3d15db0eee566b77fe0860da299`, cây Git có thay đổi. [MERIT Resume v1](https://www.kaggle.com/code/thngtrnnhquc/cs419-s1-top50-merit-resume/versions/1/log) dùng kết quả [MERIT v2](2026-12-26-s1-top50-train.md) để chấm nốt 1.321 câu trên tập train. Notebook riêng tư trên tài khoản Thắng, tắt Internet. Lượt đẩy bằng CLI chuyển từ `QUEUED` sang `CANCEL_ACKNOWLEDGED`, chưa có output. Thắng đã chuyển sang phiên interactive. Chưa xác minh tiến độ của phiên đó.

## Dữ liệu và cách kiểm tra

[Mã dựng](../../kaggle/build_s1_top50.py) và [mã chạy](../../kaggle/s1_top50.py) kiểm tra SHA-256 của `run.json` v2 (`57def9a749b46682dc9ee92c0cda713d425132c042a00ec547d32f495e715c69`), bảng top 50, điểm cũ và gói truy vấn. Không dựng lại index hay mã hóa lại bằng S1. Vẫn giữ hai nguồn model để nạp thư viện offline. Chỉ nạp trọng số reranker, cùng revision `b212dc8c`, BF16 và [cấu hình batch](../../configs/s1_mining.yaml) như v2. Yêu cầu RTX PRO 6000, giới hạn mềm 31.500 giây. Cấm fallback. Đây là điểm teacher ngoại tuyến, `train_eligible=false` và `valid_for_submission=false` vì mô hình vượt ngân sách 4B. Không dùng PinPoint.

Đã mô phỏng trên CPU với điểm giả cho đúng 61.800 cặp thiếu. Đầu ra giữ nguyên thứ tự và 105.250 giá trị của 2.105 câu đầu. 1.321 câu cuối có thêm 4.250 điểm dùng lại từ gói truy vấn gốc. `new_ids` chỉ ghi ảnh chấm mới trong phiên resume. Để truy nguồn điểm chấm mới của v2, giữ bản v2 riêng. Nếu tốc độ như v2 (74.996 cặp trong 27.951,72 giây), phần chấm 8B ước tính khoảng 6 giờ 24 phút, chưa gồm chờ GPU, chuẩn bị dữ liệu hay nạp model.

## Lệnh đã chạy

```powershell
kaggle datasets download thngtrnnhquc/cs419-s1-top50-roster -p outputs/s1_top50/verify_resume_v2 --unzip -q
python -B -c "import sys; sys.path.insert(0,'kaggle'); from pathlib import Path; from build_s1_top50 import build_notebooks; build_notebooks(Path('outputs/s1_top50/verify_resume_v2/s1_top50.bin'), '0305427bf15d28e196e9e16bb450a68ee785a930859c4c09e93fbb581cb7eaaa', resume_merit=Path('artifacts/kaggle/cs419-s1-top50-merit-v2/cs419-s1-top50-merit'))"
kaggle kernels push -p outputs/s1_top50/cs419-s1-top50-merit-resume --accelerator NvidiaRtxPro6000 -t 32400
kaggle kernels status thngtrnnhquc/cs419-s1-top50-merit-resume
kaggle kernels pull thngtrnnhquc/cs419-s1-top50-merit-resume -m -p outputs/s1_top50/verify_resume_v2/remote
```

Đã đối chiếu bốn cell mã, năm dataset, ba notebook nguồn và metadata của bản tải lại rồi dọn các tệp kiểm tra tạm. SHA-256 mã nhúng và cell chạy là `9e404b78b968bae53c93cec8867f85aa36cbf65be4260d68c68f29ecb632cc41`. SHA-256 notebook cục bộ là `588782a73b2ee70f64430e4464739e792b19933cdc8f4196f4b3ff8b3116fb79`.

Đã dọn notebook và metadata đóng gói cục bộ sau khi xác minh bản đẩy. Cả 324 unit test đều qua, gồm kiểm thử từ chối sai thứ tự ứng viên hoặc sai checksum.

## Resume v2 với cache theo truy vấn

Ngày 27/12/2026, Thắng yêu cầu đẩy lại sau khi xóa bản cũ. [MERIT Resume v2](https://www.kaggle.com/code/thngtrnnhquc/cs419-s1-top50-merit-resume/versions/2/log) đã chuyển sang `RUNNING`. Lượt này dùng [cache theo truy vấn](2026-12-27-merit-vision-cache.md) và tiếp tục từ 2.105 câu của MERIT v2 gốc. Không có điểm từ phiên interactive trong đầu vào. Đã xác minh còn 61.800 cặp thuộc 1.321 câu. Chưa đo tốc độ thực tế của cache trên 8B.

Giữ nguyên commit, cây Git có thay đổi, dùng lại các lệnh dựng và đẩy ở trên. SHA-256 mã nhúng và cell chạy là `55a2b6e2c8cfc00518ab75768a3215ecc30345cfc1ce0e4b3ef7f96396e4a630`. SHA-256 notebook cục bộ là `be05bbad24f51ce6509ba22b68e705c594244082b060ce35dff8a223b81ac996`. Trước khi đẩy, 328 unit test và smoke test demo đều qua. Demo chạy riêng trong thư mục tạm với UTF-8 để in được ký tự ≤.

```powershell
python -B -m unittest discover -s tests
$env:PYTHONIOENCODING='utf-8'
$env:HF_HUB_OFFLINE='1'
python -B -c "from scripts import run_demo_check as demo; demo.ROOT=demo.ROOT / 'outputs/s1_top50/verify_resume_v2/demo'; demo.main()"
```

Lần tải ngược đầu bị treo. Đã xác minh bốn cell mã và toàn bộ metadata đã yêu cầu bằng bản tải lại qua `kaggle kernels pull thngtrnnhquc/cs419-s1-top50-merit-resume -m -p outputs/s1_top50/verify_resume_v2/retry`, rồi dừng tiến trình tải bị treo trên máy.

## Kết quả Resume v2 và bản gộp hoàn chỉnh

```powershell
kaggle kernels status thngtrnnhquc/cs419-s1-top50-merit-resume
kaggle kernels output thngtrnnhquc/cs419-s1-top50-merit-resume -p artifacts/kaggle/cs419-s1-top50-merit-resume-v2 --file-pattern '.*(json|jsonl|log)$' -q
kaggle datasets download thngtrnnhquc/cs419-s1-top50-roster -p outputs/verify_merit_final_1227 --unzip -q
```

Kaggle báo `COMPLETE`. Trong `artifacts/kaggle/cs419-s1-top50-merit-resume-v2/cs419-s1-top50-merit-resume/`, SHA-256 của `run.json` là `1a3cf9401f6511f3d24cef2d113be167d0bb6429fd74691183a9c3c3f47b2f56`. Cả hai JSONL khớp checksum. Manifest ghi `complete=true`, `fallback_mode=false` và `encoded_images=0`. Lượt này dùng lại top 50 của MERIT v2, không dựng index hay mã hóa lại kho ảnh.

| Đo trên NVIDIA RTX PRO 6000 Blackwell Server Edition | Kết quả |
| --- | ---: |
| Qwen3-VL-Reranker-8B, BF16, revision `b212dc8c` | 8.767.123.696 tham số |
| Giới hạn mỗi batch | 64 cặp, 65.536 token, batch ảnh 16 |
| Nạp model và VRAM đỉnh | 296,95 giây và 30,55 GiB |
| Chấm thêm 61.800 cặp | 23.444,67 giây, 2,64 cặp mới/giây |
| Tổng thời gian notebook | 23.761,02 giây, khoảng 6 giờ 36 phút |

Trong 1.321 câu còn lại, 1.298 câu qua kiểm tra cache ban đầu, 23 câu trượt. Điểm cuối gồm 41.568 cặp dùng cache và 20.232 cặp chấm trực tiếp, trong đó có 17.850 cặp chấm lại. Không có phép đo đối chứng 8B trên cùng đầu vào để kết luận mức tăng tốc. Đây là lượt tạo điểm teacher ngoại tuyến, không đo mAP hay Recall.

**MERIT đủ 3.426 câu và 171.300 điểm.** Trong 109.500 điểm Resume ghi là dùng lại, 105.250 điểm thuộc 2.105 câu đã có và 4.250 điểm đến từ gói truy vấn của 1.321 câu cuối. Đã so từng ID, vị trí và giá trị của 105.250 điểm đầu với MERIT v2. Dùng Python cục bộ qua `python -B -` để giữ nguyên 7.208 dòng cũ của [bản gộp Mixed](2026-12-27-s1-top50-mixed.md), kể cả `new_ids`, rồi nối đúng 1.321 dòng cuối từ Resume.

**Bản gộp tại `artifacts/s1_top50/` đủ 8.529 câu và 426.450 điểm**, gồm 287.151 điểm chấm mới qua ba lượt và 139.299 điểm từ gói truy vấn. Đã kiểm tra 50 ứng viên riêng biệt mỗi câu, thứ tự S1, loại ảnh tham chiếu, điểm trong [0, 1], đối chiếu điểm cũ với gói gốc và so ma trận vector với hai nguồn. Guard không phát hiện ảnh trùng PinPoint. Không có ID truy vấn trùng 1.303 câu validation.

Đã đọc lại kết quả và xác minh checksum. `pending_query_ids.json` là `[]`. SHA-256 của `teacher_scores.jsonl` là `3e38c77056a71fbd210f9fbe95f065abf2480022ff3071cc78b4aed900f3673b`. Manifest gộp chỉ tính phần đóng góp của từng lượt, giữ `teacher_only=true`, `train_eligible=false`, `valid_for_submission=false`. Đã dọn bản tải tạm của gói truy vấn.
