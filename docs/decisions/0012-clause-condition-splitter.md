# 0012. Bộ tách điều kiện theo mệnh đề cho verifier per-condition

- **Trạng thái:** Ngày 15/12/2026, nhóm giữ `explicit-image-roles-v1` làm mặc định. Verifier chấm theo điều kiện khi câu nêu rõ vai trò từng ảnh và chấm holistic ở các trường hợp còn lại. Bộ tách `clauses` được giữ để đối chứng vì kết quả thấp hơn trên [CIRR val](../experiments/2026-12-15-cirr-condition-compare.md).
- **Ngày:** 2026-12-15
- **Yêu cầu liên quan:** DR-02, CR-03, CR-04, CR-05, CR-06
- **Phạm vi hiện hành:** [ADR 0016](0016-pinpoint-evaluation.md) thay quy ước chờ đến sau 23/12 để chấm ablation PinPoint. Luật chọn phương pháp trên CIRR vẫn áp dụng.

## Bối cảnh

Ở [ADR 0008](0008-shared-qwen-retrieval-verifier.md), verifier per-condition chỉ chạy khi bộ tách `explicit-image-roles-v1` tách được câu mô tả. Bộ tách này cần ít nhất hai ảnh tham chiếu và câu phải nêu rõ từng ảnh, ví dụ "image 1" hay "the second image". Hệ quả là:

- CIRR chỉ có một ảnh tham chiếu, nên trên CIRR val mọi query đều đi đường holistic. Con số 64,79% của [benchmark CIRR](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) là của verifier holistic.
- Trên PinPoint cũng vậy: [lượt chạy đủ](../experiments/2026-12-14-pinpoint-shared-qwen-full.md) có cả 7.635 query đi đường holistic. Chẩn đoán này chỉ dựa vào câu mô tả, không dùng nhãn.

Vì vậy các lượt kể trên chưa đo được nhánh per-condition.

## Quyết định

1. **Thêm bộ tách `clause-split-v1`** (`split_clauses` trong `src/pipeline/condition_splitter.py`).
   - Bộ tách viết bằng luật, tất định và không có tham số.
   - Luật chỉ được viết dựa trên caption CIRR train.
   - Câu được tách thành 2–4 mệnh đề:
     - **Mệnh đề loại bỏ** ("remove the leash", "no people"): kiểm tra sự có mặt, không dùng ảnh tham chiếu, rồi lấy phủ định.
     - **Mệnh đề tương đối** ("make it red", "add another dog"): chấm cùng ảnh tham chiếu.
     - **Mệnh đề mô tả** ("two dogs in the snow"): chấm chỉ trên ảnh ứng viên.
   - Những câu sau giữ đường holistic: câu chỉ có một mệnh đề; câu có `or`, `either`, `unless`; câu có phủ định bên trong mệnh đề; câu có quá 4 mệnh đề; query nhiều ảnh có mệnh đề tương đối mà không chỉ rõ ảnh nào.
   - Query nhiều ảnh nêu rõ từng ảnh vẫn dùng `explicit-image-roles-v1`.
2. **Thêm config `configs/shared_qwen_per_condition.yaml`.** Config này chỉ khác `shared_qwen_huy_phuc.yaml` ở dòng `condition_scoring.splitter: clauses`. Cách gộp điểm là geomean có holistic, giữ nguyên như ADR 0008.
3. **Luật chọn phương pháp, chốt trước khi chạy:**
   - So sánh trên toàn bộ 4.181 query CIRR val, cùng danh sách ứng viên Stage 1. Mọi biến thể đều được replay từ điểm thô của một lần chạy (`kaggle/cirr_condition_compare.py`, xem bằng `git show 79ea9b6:kaggle/cirr_condition_compare.py`).
   - **Chọn per-condition** khi biến thể `geomean+h+s0.5/fused` có mAP@10 cao hơn `holistic/fused` **và** cận dưới của khoảng tin cậy 95% (bootstrap cặp theo query) lớn hơn 0.
   - Các biến thể gộp điểm khác (mean, min, có hoặc không có holistic) chỉ để tham khảo. Nếu nhóm muốn đổi sang một biến thể khác, phải ghi rõ rằng biến thể đó được chọn trên chính CIRR val, nên con số sẽ lạc quan.
   - Không dùng nhãn hay câu mô tả PinPoint cho quyết định này (DR-02).
   - Thống kê route (`stage2.routes`) của lượt chạy PinPoint cho biết số câu được tách. Không được dùng con số này để sửa luật. Nếu có `clause-split-v2`, chỉ được chỉnh dựa trên caption CIRR train hoặc val.
4. **PinPoint chạy theo config được chọn.**
   - Mỗi dòng `stage2.jsonl` lưu điểm thô trong `verifier_detail`.
    - Quy ước tại thời điểm chạy chỉ chấm bản trộn của phương pháp đã chọn trước hạn 23/12 và để phần replay đến sau hạn. Quy trình chấm hiện hành theo [ADR 0016](0016-pinpoint-evaluation.md).

## Kết quả

Lượt chạy `tnina2612/cs419-cirr-condition-compare` (commit `4fec7e9`) so sánh trên 4.181 query CIRR val. Bộ tách đã tách 719 query.

| Tập | `holistic/fused` mAP@10 | `geomean+h+s0.5/fused` mAP@10 | ΔAP@10 [CI 95%] |
| :--- | ---: | ---: | :--- |
| Toàn bộ (4.181) | 64,77 | 64,49 | −0,27 [−0,47; −0,08] |
| Query được tách (719) | 65,60 | 64,02 | −1,59 [−2,73; −0,44] |

- Theo luật ở mục 3, per-condition không đạt: mAP@10 thấp hơn, và cả khoảng tin cậy nằm dưới 0. Mọi biến thể gộp điểm khác cũng thua holistic.
- Cấu hình mặc định vẫn là `configs/shared_qwen_huy_phuc.yaml`. Config `shared_qwen_per_condition.yaml` và lượt PinPoint `tnina2612/cs419-pinpoint-per-condition` được giữ lại làm ablation. Từ ngày 24/12, YAML này chỉ còn trong Git (commit `4fec7e9`). Muốn chạy lại, thêm `splitter: clauses` vào `condition_scoring` trong một bản sao của cấu hình mặc định.

## Hệ quả

- **Không đổi model.** Ngân sách giữ nguyên 3.536.942.080 tham số. Hai mẫu instruction cố định từ ADR 0008 vẫn giữ nguyên (CR-05).
- **Chi phí.** Mỗi mệnh đề cần thêm một lượt chấm 50 ứng viên. Trên caption CIRR val, 17,2% query được tách, tức trung bình khoảng 1,37 lượt chấm mỗi query.
- **Có dữ liệu cho báo cáo.** Mỗi lần chạy lưu điểm thô, nên báo cáo có thể so sánh mọi cách gộp điểm mà không cần chạy lại GPU.
- **Rủi ro.**
  - Luật tách viết theo văn phong CIRR, nên có thể tách ít trên dữ liệu có văn phong khác.
  - Câu dạng "remove one of the dogs" được coi là mệnh đề tương đối, không phải phủ định.
  - Bộ tách cố ý thận trọng: câu nào luật không đọc chắc chắn thì giữ đường holistic.
