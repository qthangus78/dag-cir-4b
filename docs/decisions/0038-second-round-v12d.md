# 0038. Chấm ít ảnh hơn và thử tìm lần hai cho V2-D + V12-D

- **Trạng thái:** Đã chạy. Pipeline phát triển trên Kaggle dùng một lượt truy hồi với 80 ảnh theo kết quả validation. CLI và demo mặc định dùng [Shared Qwen](0008-shared-qwen-retrieval-verifier.md).
- **Ngày:** 2026-12-29
- **Yêu cầu liên quan:** CR-03, CR-04, CR-05, DR-02

## Bối cảnh

[ADR 0037](0037-wemm-v2d-v12d.md) đã chọn V2-D + V12-D, mỗi câu chấm 100 ảnh. Khâu chấm chiếm phần lớn thời gian: đủ 7.635 câu PinPoint cần 763.500 cặp, khoảng 6,2 giờ ở tốc độ 34 cặp/giây.

Mô phỏng trên 1.403 câu val bằng điểm đã lưu của WeMM gốc + V12-D, tìm một lần:

| Số ảnh chấm | Overall | So với 100 ảnh | Khoảng 95% |
| ---: | ---: | ---: | :--- |
| 50 | 0,556578 | −0,001869 | −0,004955 đến +0,001600 |
| 70 | 0,558307 | −0,000140 | −0,002268 đến +0,002142 |
| 80 | 0,559001 | +0,000554 | −0,001038 đến +0,002312 |
| 100 | 0,558447 | — | — |

[Vòng tìm thứ hai](../experiments/2026-12-28-wemm-query-lora.md) trước đây chỉ đo với V10 và chưa hơn một vòng trên val. Cách đó tối ưu vector 50 bước, vừa kéo về ảnh điểm cao vừa đẩy khỏi ảnh điểm thấp, và lực kéo trải ra khoảng 40 ảnh mỗi câu.

## Quyết định

Không train. So bốn cách trên cùng 1.403 câu val: một lần tìm với 70, 80, 100 ảnh, và hai lần tìm với 50 + 20 ảnh.

**Hai lần tìm:**

1. V2-D tìm trên toàn kho, V12-D chấm 50 ảnh đầu.
2. Lấy 10 ảnh có điểm trộn cao nhất, chỉ giữ ảnh V12-D chấm từ 0,5.
3. Vector mới = vector cũ + β × trung bình vector các ảnh đó, trọng số theo điểm V12-D, rồi chuẩn hóa. Chỉ kéo, không đẩy. Câu không có ảnh nào đạt 0,5 thì giữ vector cũ.
4. Vector mới tìm lại trên toàn kho, V12-D chấm 20 ảnh cao nhất chưa có trong 50 ảnh đầu.
5. Trộn điểm và xếp hạng chung 70 ảnh. Cosine của cả 70 ảnh tính theo cùng một vector.

β thử 0,25, 0,5 và 0,75, chọn mức có nhiều ảnh đúng nhất trong 70 ảnh trên val. Bước này chưa phải chấm thêm. Nếu không mức nào hơn cách một lần 70 ảnh thì bỏ tìm lần hai. V12-D chỉ chấm mức tốt nhất. Cosine theo vector cũ và theo vector mới đều được đo, lấy cách có Overall cao hơn.

**Quy tắc chọn, chốt trước khi chạy, xét theo cận dưới 95%:**

1. Dùng 50 + 20 khi mức tăng Overall so với một lần 70 ảnh lớn hơn 0 và mức chênh so với 100 ảnh không thấp hơn −0,002.
2. Nếu không, dùng một lần 80 ảnh khi mức chênh so với 100 ảnh không thấp hơn −0,002.
3. Nếu không, giữ một lần 100 ảnh.

Chỉ khi một cách ít ảnh hơn được chọn mới xếp hạng 1.000 câu PinPoint, để báo cáo.

Hai bản trước của ADR này (150 ảnh mỗi câu, rồi 100 ảnh với ba cách chia) chưa chạy và đã bỏ vì tốn GPU.

Notebook dừng khi tệp, vector truy vấn hoặc điểm V12-D không khớp các lượt trước, hoặc khi Overall của 100 ảnh lệch 0,566479 quá 0,0005.

## Kết quả

Đã chạy ngày 2026-12-29 ([log](../experiments/2026-12-29-wemm-v2d-v12d-rounds.md)). Quy tắc trên chọn **một lần tìm với 80 ảnh**.

| Cách | Overall trên val | Mức chênh | Khoảng 95% |
| :--- | ---: | :--- | :--- |
| Một lần, 80 ảnh | 0,567082 | +0,000603 so với 100 ảnh | −0,001105 đến +0,002487 |
| Hai lần, 50 + 20 ảnh | 0,564733 | −0,002195 so với một lần 70 ảnh | −0,004378 đến −0,000235 |

Trên 1.000 câu PinPoint, 80 ảnh thấp hơn 100 ảnh 0,001514 [−0,002619 đến −0,000497]. Số này chỉ để báo cáo. Không đổi lại 100 ảnh vì số này, do DR-02 cấm chọn tham số bằng PinPoint.

Theo yêu cầu của người dùng, tìm lần hai cũng được đo trên 1.000 câu đó sau khi khóa: Overall 0,269612, hơn một lần 80 ảnh 0,001167 [−0,000322 đến +0,002584] và kém một lần 100 ảnh 0,000347 [−0,001634 đến +0,000644]. Quyết định không đổi vì cùng lý do.

## Hệ quả

- [Ngân sách suy luận](0027-wemm-v10.md#ngân-sách-suy-luận) vẫn là 3.987.925.824 tham số.
- Vector ảnh val được lưu vào kết quả, để lượt sau không phải đọc lại 62.434 ảnh (khoảng 12 phút).
- **Luật thi:** [requirements](../requirements.md) không có điều nào nhắc tới việc chỉnh vector truy vấn lúc tìm. DR-02 cấm train và fine-tune model trên PinPoint, CR-05 cấm người can thiệp. Bước này tự động, không đọc nhãn, không đổi trọng số và không giữ gì cho câu sau. Đây là cách nhóm tự hiểu luật, TA chưa xác nhận. Cần mô tả rõ trong báo cáo (CR-06).
- Ngưỡng 0,5, top 10 và số ảnh 50 + 20 lấy từ val. β và cách tính cosine cũng chọn trên val, nên số đo hơi lạc quan.

```powershell
python -B kaggle/build_wemm_rounds.py
python -B kaggle/build_wemm_rounds.py --pinpoint   # chỉ báo cáo tìm lần hai trên 1.000 câu PinPoint
```
