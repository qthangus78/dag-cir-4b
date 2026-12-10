# Teacher lớn để chuẩn bị dữ liệu CIRR

Ngày 09/12/2026. **Đã triển khai CLI benchmark Qwen3-VL 8B/32B theo [ADR 0008](decisions/0008-pinned-generative-teacher-benchmark.md); chưa chốt teacher chạy full.** Phạm vi miễn trừ: [ADR 0007](decisions/0007-unrestricted-offline-teachers.md). Hướng dẫn và giới hạn bằng chứng: [teacher-benchmark.md](teacher-benchmark.md).

Bảo xác nhận giảng viên không giới hạn tham số model khi xử lý dữ liệu. Pipeline nộp bài vẫn tối đa 4B. Chỉ CIRR train dùng sinh nhãn/augmentation; không dùng PinPoint để train, chọn teacher, đặt ngưỡng hoặc test workflow này.

## Model đề xuất

| Model | Vai trò | Weights BF16 ước lượng |
| --- | --- | --- |
| [Qwen3-VL-32B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct) | Teacher chính: so reference + câu sửa + candidate, nhận xét từng điều kiện; sinh paraphrase và nhiều reference | Khoảng 67 GB (metadata: tổng 33,36B) |
| [InternVL3.5-38B](https://huggingface.co/OpenGVLab/InternVL3_5-38B) | Reviewer khác họ model cho nhãn khó/bất đồng, chạy job riêng | Khoảng 77 GB (metadata: tổng 38,39B) |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | Ứng viên so sánh với teacher chính trên cùng pilot | Khoảng 56 GB (metadata: tổng 27,78B) |

Cả ba model card công bố Apache-2.0 và weights công khai. Đây là lựa chọn để thử nghiệm, chưa chứng minh model nào chính xác hơn trên CIRR. Qwen3-VL phù hợp bước đầu vì hỗ trợ ảnh + text và cùng họ kiến trúc đã có trong stack. Qwen3.5 cần kiểm tương thích riêng.

Các số trên tính từ metadata safetensors của [API Qwen3-VL](https://huggingface.co/api/models/Qwen/Qwen3-VL-32B-Instruct), [API Qwen3.5](https://huggingface.co/api/models/Qwen/Qwen3.5-27B) và [API InternVL](https://huggingface.co/api/models/OpenGVLab/InternVL3_5-38B) lúc kiểm tra. Revision lần lượt là `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, `81a287ca484a5e71148f5beb7f367bb5286d70f9`, `de99855be3642cd44fe97c9b72d70e5ce2c07f69`. Chưa tải snapshot.

Đây là tham số nhân 2 byte, GB thập phân, chưa gồm KV cache, activations, vision tokens và workspace (Qwen3.5 còn ít tensor F32, ảnh hưởng không đáng kể tới ước lượng). GPU 96 GB có triển vọng chạy từng model BF16 nhưng phải đo batch 1, giới hạn độ phân giải/token và context trước. Không nạp đồng thời hai teacher. InternVL có dư địa ít hơn; chưa đảm bảo vừa mọi đầu vào hoặc tốc độ. Chỉ chọn NF4 cho thử bản 8B trên local 8 GB; chưa chọn 4-bit làm mặc định cho teacher chính trên 96 GB.

## Quy trình

1. **Khóa split/provenance:** chỉ CIRR train, gọi cả hai guard; chia calibration/audit theo nhóm ảnh trước mining. Với augmentation/unified mới, phải gom cả mọi target vào nhóm liên thông, không chỉ reference và `group_members` như helper hiện tại. Lưu dataset hash, teacher revision, prompt/schema version, decoding và ảnh đầu vào.
2. **Lấy candidate:** dùng BGE sẵn có để mining rẻ; thêm target gốc và negative CIRR đã xác nhận trong nhóm. BGE không quyết định nhãn cuối. Ảnh chưa được gán nhãn không mặc nhiên là negative.
3. **Teacher xuất JSON:** input reference + câu sửa + candidate. Từng điều kiện có `satisfied / violated / uncertain`, kết luận `positive / negative / unknown`, bằng chứng ngắn. Kiểm schema/ID/điều kiện tự động. Lỗi hoặc chưa chắc giữ unknown; confidence model tự khai không phải xác suất đã hiệu chuẩn.
4. **Reviewer chọn lọc:** InternVL chấm nhãn khó/bất đồng ở job riêng. Chỉ nhận pseudo-label đáp ứng quy tắc khóa bằng calibration. Đồng thuận vẫn có thể cùng sai. Không ghi đè nhãn gốc; lưu nguồn/trọng số riêng.
5. **Augmentation nhiều reference:** paraphrase giữ nghĩa, thêm reference bổ trợ từ CIRR train. Kiểm không lộ target ID, không mâu thuẫn ảnh; bỏ/đổi từng reference để phát hiện mẫu vô nghĩa. Dữ liệu tổng hợp nhằm giảm chênh lệch CIRR một reference và bài toán nhiều reference, chưa đảm bảo cải thiện PinPoint.
6. **Train student nhỏ:** teacher chỉ tạo dữ liệu offline. Model dùng khi nộp vẫn tổng ≤4B, auditor giữ nguyên. Ablation riêng dữ liệu gốc, thêm nhãn, paraphrase và nhiều reference trên CIRR val gốc.

## Pilot trước full run

Bắt đầu khoảng 512 query CIRR train lấy theo seed, đủ nhóm calibration/audit độc lập và ví dụ mỗi loại để báo precision/recall, coverage, disagreement và tỷ lệ JSON lỗi. Thiếu nhãn kiểm chứng thì báo thiếu bằng chứng, không hạ ngưỡng để có nhãn.

So Qwen3-VL-32B với Qwen3.5-27B trên cùng mẫu có nhãn đã biết; đo thời gian/query, VRAM đỉnh và lỗi nạp. Chọn ngưỡng trên calibration, audit giữ độc lập. Chỉ bật reviewer nếu cải thiện đủ bù chi phí. Nhãn CIRR chỉ kiểm chứng phần đã được đánh giá; precision ngoài nhóm chưa được chứng minh nếu thiếu kiểm tra độc lập. Có thể audit một mẫu nhỏ, không gán tay hàng nghìn ảnh. Không dùng nhãn của chính teacher làm ground truth kết luận teacher tốt.

Chỉ chạy full khi pilot đạt tiêu chí chất lượng định trước và đã chọn cấu hình tốc độ/bộ nhớ. Đánh giá tác động thực qua student trên CIRR val; không hứa tăng điểm PinPoint khi chưa có bằng chứng.

## Offline và dọn code

Giữ Dataset CIRR đã upload; code, weights teacher và wheel tương thích tách riêng theo [hướng dẫn](kaggle-components.md). Kiểm quota Dataset/input, đọc trực tiếp mount read-only, tránh copy weights vào output. RTX 5060 8 GB đã chạy [teacher 8B NF4 thật](experiments/2026-12-09-generative-teacher-8b-nf4-local.md); kết quả này không chứng minh chất lượng/tốc độ bản 32B BF16 trên Kaggle.

Đã bỏ 16 config/script/notebook/test chuyên cho pilot gán nhãn 2B và hai hướng dẫn cũ. Giữ `src/data/pseudo_labels.py`, loader CIRR đã sửa lookup, `kaggle/offline_assets.py`, `kaggle/process_monitor.py`, công cụ data/code vì còn dùng lại. BGE/Qwen 2B của inference, dữ liệu, weights, ZIP và log lịch sử giữ nguyên. Snapshot diff/danh sách 16 file ban đầu: `outputs/git_diff_before_teacher_cleanup.patch`, `outputs/teacher_cleanup_review.json`.

Có CLI và hai notebook benchmark theo GPU, chưa có notebook auto-label full. Bản8B NF4 đã chạy local; v1 32B BF16 đã chạy trên Kaggle, khớp48/64 protocol so với53/64 local. Đây không phải semantic label accuracy và chưa đủ chốt teacher tốt hơn. Xem [review](experiments/2026-12-10-qwen32b-kaggle-result-review.md) và [ADR0009](decisions/0009-teacher-protocol-agreement-and-versioned-prompts.md). Snapshot32B/wheelhouse giữ nguyên; chỉ code/notebook có promptv2 thử nghiệm. Chưa sinh augmentation hoặc train student.
