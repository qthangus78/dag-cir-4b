# 2026-12-30 — Phân luồng WeMM V2-D và V3 theo số ảnh tham chiếu

**Giữ V2-D + V12-D, một lượt 80 ảnh theo [ADR 0038](../decisions/0038-second-round-v12d.md).** Cả hai bản V3 và bốn cách phân luồng đều chưa có mức tăng với cận dưới 95% lớn hơn 0.

## Thiết lập

- [Notebook V3 của nhóm](https://www.kaggle.com/code/bonguynvnl/cs419-wemm-query-lora-v3) trên tài khoản Bảo, RTX PRO 6000 Blackwell, PyTorch 2.11.0+cu130. Codex tính lại trên CPU AMD64 bằng các bảng xếp hạng đã lưu. Cả hai dùng commit `2c6b361` với thay đổi cục bộ. SHA-256 nguồn notebook trong `status.json` khớp `outputs/wemm_lora_v3/build_bao.json`, `98729e257a530c23303bc772ace51a21acfba0898418df5e83a3bbacaaa56d52`.
- V3 (cấu hình nằm trong notebook đã lưu ở `outputs/wemm_lora_v3/bao_notebook/`) kế thừa [V2-D](../../configs/wemm_lora_v2d.yaml) và [WeMM LoRA](../../configs/wemm_lora.yaml). Mỗi adapter học một epoch với 10.493 câu có nhãn và 4.000 câu giữ vector gần bản gốc. Loss bổ sung dùng tối đa bốn ảnh âm khó mỗi câu, margin 0,05, trọng số 2 hoặc 5. Có 7.507 câu với 29.716 cặp đủ điều kiện. Notebook báo train 46,8 phút, VRAM đỉnh khi train 46,9 GB, không OOM.
- `data/cir/val` có 1.293 câu một ảnh và 110 câu hai ảnh, cùng gallery 62.434 ảnh. Cả hai adapter truy vấn ở độ mạnh 0,5. Mỗi nhánh tự tìm 80 ảnh rồi V12-D chấm và trộn điểm. Chỉ dùng số ảnh của chính truy vấn để lấy nguyên danh sách top 50 của một nhánh. Tất cả câu hai ảnh đều từ MERIT nên chưa tách được ảnh hưởng của nguồn dữ liệu.
- `fallback_mode: false`, `valid_for_submission: false`. Chỉ đánh giá validation, không sinh ZIP. Không dùng PinPoint cho thí nghiệm phân luồng. Nguồn câu và nhãn train vẫn [chờ TA](../decisions/0031-one-train-set.md).

## Tái lập

Lệnh tải dưới đây lấy đủ tệp đánh giá từ notebook đã chạy. Thư mục `run-v1` là tên lưu cục bộ. Lần tải bổ sung chỉ lấy log với mã hóa UTF-8. Cần cả `ranking_top80.json` của [lượt 80 ảnh](2026-12-29-wemm-v2d-v12d-rounds.md).

```powershell
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
kaggle kernels output bonguynvnl/cs419-wemm-query-lora-v3 --page-size 100 --file-pattern '.*(lock|summary|status|ranking_[^/]+|val_[^/]+)\.json$|.*(points/[^/]+|val_queries_[^/]+)\.npy$|.*p_yes_new\.jsonl$' -p artifacts/kaggle/cs419-wemm-query-lora-v3/run-v1 -q
.\.venv\Scripts\python.exe -B kaggle/replay_wemm_v3_routes.py
```

[Mã tính lại](../../kaggle/replay_wemm_v3_routes.py) đối chiếu ID, top 50, điểm từng câu và Overall với dữ liệu Kaggle. Tệp `outputs/wemm_v3_routes/validation.json` ghi các metric, khoảng tin cậy và SHA-256 đầu vào. Mốc V2-D trong cùng lần chạy đạt 0,567081. Lượt 80 ảnh cũ đạt 0,567082, có 59 danh sách khác thứ tự hoặc thành phần. Các chênh lệch dưới đây đều so với mốc trong cùng lần chạy.

## Kết quả trên validation

| Một ảnh | Hai ảnh | Overall | mAP@10 | Recall@10 | Recall@50 | Δ Overall và khoảng 95% |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| V2-D | V2-D | 0,567081 | 0,524910 | 0,717822 | 0,875680 | Mốc |
| hard_2 | hard_2 | 0,566992 | 0,524973 | 0,718357 | 0,875656 | −0,000089 [−0,000768 đến +0,000399] |
| hard_5 | hard_5 | 0,566999 | 0,525006 | 0,718357 | 0,875192 | −0,000082 [−0,001255 đến +0,001119] |
| V2-D | hard_2 | 0,567097 | 0,524948 | 0,717822 | 0,875680 | +0,000016 [0 đến +0,000044] |
| hard_2 | V2-D | 0,566976 | 0,524934 | 0,718357 | 0,875656 | −0,000105 [−0,000784 đến +0,000389] |
| V2-D | hard_5 | 0,566721 | 0,524711 | 0,717822 | 0,875680 | −0,000360 [−0,001074 đến +0,000124] |
| **hard_5** | **V2-D** | **0,567359** | **0,525206** | **0,718357** | **0,875192** | **+0,000278 [−0,000705 đến +0,001357]** |

Bootstrap ghép cặp theo 1.143 nhóm ảnh đầu hoặc đối tượng i-CIR, 4.000 lần, seed 42. Các khoảng chưa hiệu chỉnh cho việc thử nhiều cách trên cùng tập chọn mô hình. Tính Overall từ trung bình AP và Recall có trọng số của toàn tập.

## Hai nhánh khác nhau đến đâu?

Cosine trung bình giữa vector truy vấn V2-D với hard_2 và hard_5 lần lượt là 0,9998 và 0,9996. Recall trong 80 ảnh lần lượt đạt 0,887433 cho V2-D, 0,887469 cho hard_2 và 0,888351 cho hard_5. So với V2-D, hard_5 đổi ảnh đứng đầu ở 18 câu và đổi điểm AP hoặc Recall có trọng số ở 174 câu. Ví dụ AP có trọng số tăng từ 0,35 lên 1 ở `lasco:train:514846002` và giảm từ 0,6714 xuống 0,1981 ở `circo:val:212`. Cả hai ID thuộc tập val của dự án.

Lấy riêng AP và Recall có trọng số lớn nhất của hai nhánh trên từng câu rồi tính Overall cho cận trên 0,567458 với hard_2 và 0,568281 với hard_5. Hai giá trị tối đa có thể đến từ hai nhánh khác nhau. Cận này dùng nhãn val để phân tích, chỉ áp dụng khi chọn nguyên danh sách một nhánh, không áp dụng cho trộn vector hay gộp ứng viên.

## Thử thêm trên 50 + 20

Với V2-D + V12-D, 42 cách phân luồng theo độ bất đồng giữa ảnh, chữ và truy vấn đầy đủ chỉ tăng tối đa 0,000036 Overall trên 1.403 câu val. Thay 5 hoặc 10 ứng viên lượt hai bằng kết quả chỉ chữ làm giảm 0,001761 hoặc 0,003185. Phương án trộn theo điểm V12-D cao nhất trong 50 ảnh đầu tăng 0,004353 [+0,000412 đến +0,008712] khi kiểm định chéo trên val.

Trên 7.635 câu PinPoint, trọng số V12-D đã khóa ở 0,80 nếu điểm cao nhất từ 0,8023 trở lên và 0,65 nếu thấp hơn. Overall giảm từ 0,263241 xuống 0,261089 khi chưa gộp và từ 0,270444 xuống 0,268369 khi gộp, chênh −0,002075 [−0,003623 đến −0,000611]. Chỉ báo cáo theo DR-02. Đã gỡ nhánh thử này.

<details>
<summary>Lệnh lịch sử của Adaptive Rounds, mã và đầu ra riêng đã gỡ</summary>

Mã nguồn đóng gói có SHA-256 `4c76fa2a0e42e60181abdf21209a11846c8d8cb49cac98a4161aacb801824bcb`. Notebook chạy 6 phút trên RTX PRO 6000.

```powershell
.venv/Scripts/python.exe -X utf8 -B kaggle/build_text_only.py
kaggle kernels push -p outputs/adaptive_rounds/bao_notebook --accelerator NvidiaRtxPro6000 -t 3600
kaggle kernels output bonguynvnl/cs419-text-only-queries -p artifacts/kaggle/cs419-text-only-queries/run-v1
.venv/Scripts/python.exe -X utf8 -B kaggle/adaptive_fusion.py
```

</details>

## Ngân sách và phạm vi

Kaggle báo 3.987.925.824 tham số cho mỗi nhánh chạy riêng. Hai adapter cùng V12-D chưa gộp sẽ cần 4.019.186.496 tham số theo [ADR 0037](../decisions/0037-wemm-v2d-v12d.md), vượt 4B. Lần tính lại chỉ đọc xếp hạng, không nạp hai adapter vào pipeline, không merge V12-D và không thay đổi mô hình triển khai. Không đo độ trễ inference, VRAM inference hay indexing vì không chạy lại các bước đó. Nếu triển khai sau này cần ADR và kiểm kê `exact_pytorch` trên bản thực tế sau gộp. Với mức tăng quan sát được, chưa nên triển khai router này.
