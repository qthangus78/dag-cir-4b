# 28/12/2026 — Cải thiện truy vấn bằng LoRA và truy hồi hai vòng

**Nhóm giữ WeMM gốc và V10 ở lượt V1.** Cập nhật vector truy vấn giúp tìm thêm ảnh đúng trong thử nghiệm sơ bộ. Khi kiểm chứng trên validation với WeMM và V10, cả bốn cấu hình đều chấm 100 ảnh. LoRA có Overall cao nhất, nhưng khoảng tin cậy 95% của mức tăng vẫn chứa 0.

## Thử nghiệm sơ bộ trên BGE và Qwen 8B

Nhóm dùng vector BGE-VL-MLLM-S1 và điểm Qwen3-VL-Reranker-8B đã lưu trên [LaSCo](2026-12-26-s1-top50-train.md#lọc-lasco) và [MERIT, FashionIQ](2026-12-26-s1-top50-train.md). Dữ liệu gồm 1.703 câu LaSCo train với 30.000 ảnh và 3.018 câu MERIT, FashionIQ train với 12.438 ảnh. Nhóm chia đôi theo ảnh tham chiếu, chọn tham số trên một nửa và đo Recall của danh sách ứng viên trên nửa còn lại.

Mốc gốc lấy 2k ảnh một lần. Cách [cập nhật truy vấn](../../kaggle/query_update.py) dùng điểm của k ảnh đầu để chỉnh vector rồi tìm thêm k ảnh khác. LaSCo dùng k = 50. Với MERIT và FashionIQ, trung vị của k là 33.

| Tập đo | Số câu | Recall gốc | Sau cập nhật | Chênh lệch và khoảng tin cậy 95% |
| :--- | ---: | ---: | ---: | :--- |
| LaSCo | 852 | 0,8063 | 0,8709 | +0,0646 [+0,0446 đến +0,0833] |
| MERIT và FashionIQ | 1.509 | 0,7190 | 0,7820 | +0,0630 [+0,0474 đến +0,0793] |

Nhóm cũng huấn luyện một head hạng 64 để điều chỉnh vector truy vấn. Khi chỉ học trên một nhóm dữ liệu, mức tăng Recall@100 ở nhóm còn lại gần 0. Để xem kết quả nhạy thế nào với sai số của reranker, nhóm thêm nhiễu Gauss có độ lệch chuẩn 0,5 vào logit 8B và so sánh bốn phương án ở cùng số cặp chấm.

| Recall khi thêm nhiễu | Gốc | Head học bằng KL | Cập nhật khi tìm | Kết hợp |
| :--- | ---: | ---: | ---: | ---: |
| LaSCo | 0,7980 | 0,8059 | **0,8510** | 0,8471 |
| MERIT và FashionIQ | 0,7227 | 0,7481 | 0,7602 | **0,7779** |

Các câu train đã qua lọc theo điểm 8B nên mức tăng có thể cao hơn thực tế. Nhiễu độc lập chưa mô phỏng được lỗi có hệ thống của V10. Lượt này chỉ đo khả năng lấy ứng viên, chưa đo Overall sau trộn.

Claude Code chạy thử trên RTX 4050 Laptop, FP32, tại `2c6b361` có thay đổi cục bộ. Ba script dùng một lần đã được dọn. Các lệnh dưới đây ghi lại lượt đo ban đầu.

```powershell
.venv/Scripts/python.exe -B outputs/embed_query_pilot/pilot.py
.venv/Scripts/python.exe -B outputs/embed_query_pilot/pilot3.py outputs/embed_query_pilot
.venv/Scripts/python.exe -B outputs/embed_query_pilot/pilot4.py outputs/embed_query_pilot
```

## Kiểm chứng trên WeMM và V10

Theo [thiết kế](../research/2026-12-28-wemm-embed-lora.md) và [cấu hình V1](../../configs/wemm_lora.yaml), nhóm giữ nguyên vector ảnh và đóng băng V10. Tập validation gồm 1.403 truy vấn và 62.434 ảnh. Mỗi cấu hình chấm 100 ứng viên rồi trộn điểm với cosine gốc.

- **LoRA truy vấn** dùng hạng 32 trên 150 module decoder của WeMM. Nhóm dùng 9.749 câu thuộc [gói V11 ban đầu](2026-12-28-reranker-lora-v12d.md#v11), khôi phục câu phát hành và bỏ điểm 8B của 2.565 câu thuộc lô 24/12. Trong 160 câu giữ riêng, 70 câu có điểm 8B để đo KL. Nhóm chọn độ mạnh 0,5 theo Recall@100 trên validation.
- **Truy hồi hai vòng** dùng điểm V10 trên 50 ảnh đầu để chỉnh vector truy vấn, sau đó lấy thêm 50 ảnh mới. Nhiệt độ teacher là 1,0 và trọng số neo là 0,3.

| Cấu hình | Recall của 100 ảnh | Overall | mAP@10 | Recall@10 | Recall@50 | Δ Overall và khoảng 95% |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Gốc | 0,894287 | 0,547658 | 0,505754 | 0,701236 | 0,867496 | — |
| Vòng hai | 0,901655 | 0,547117 | 0,504078 | 0,701882 | 0,873885 | −0,000541 [−0,003718 đến +0,002481] |
| LoRA | 0,910028 | 0,550566 | 0,506994 | 0,709640 | 0,876828 | +0,002908 [−0,001934 đến +0,007564] |
| LoRA + vòng hai | 0,910418 | 0,549988 | 0,505194 | 0,706618 | 0,879694 | +0,002331 [−0,002838 đến +0,007380] |

LoRA tăng Recall@100 từ 0,894287 lên 0,910028. Sau khi xếp hạng, Overall tăng 0,002908 với cận dưới 95% là −0,001934, chưa đạt tiêu chí chọn đã chốt. Trên 110 câu MERIT hai ảnh, Overall tăng từ 0,468220 lên 0,533814. Trên 700 câu CIRR, điểm giảm từ 0,520439 xuống 0,517482. Vòng hai riêng lẻ tăng Recall@100 nhưng làm Overall giảm 0,000541.

Các khoảng tin cậy dùng bootstrap ghép cặp 4.000 lần trên 1.143 nhóm ảnh tham chiếu hoặc đối tượng i-CIR, seed 42. Validation cũng được dùng để chọn tham số. Sau khi khóa cấu hình, nhóm chỉ dùng PinPoint để báo cáo.

### Huấn luyện và đối chiếu

Thắng chạy [notebook WeMM V1](https://www.kaggle.com/code/thngtrnnhquc/cs419-wemm-query-lora) do Claude Code dựng và đẩy tại `2c6b361` có thay đổi cục bộ. Trên RTX PRO 6000, BF16, LoRA hoàn tất 610 bước trong 58,8 phút, VRAM đỉnh 46,0 GB. KL giảm từ 0,360638 xuống 0,275734 sau hai epoch. Bản gốc có 3.956.665.152 tham số, bản có LoRA có 3.987.925.824.

Registry đánh giá trên máy chạy trống lúc train. Khi đối chiếu lại trên máy cá nhân, nhóm xác minh SHA-256 của gói train rồi kiểm tra 69.939 ID ảnh, cả trước và sau khi bỏ tiền tố nguồn. Không có ID trùng với 109.623 ID trong registry PinPoint. Phép kiểm tra này chỉ đối chiếu ID.

[Điểm validation](../../artifacts/kaggle/cs419-wemm-query-lora/run-v1/metrics_local.json) và [quyết định đã khóa](../../artifacts/kaggle/cs419-wemm-query-lora/run-v1/wemm_lora/lock.json) cùng chọn `base`. Lượt thử dùng `fallback_mode=false` và `valid_for_submission=false`. SHA-256 mã nguồn là `ae5599a7d41d75b36167c9b5ca80d95e9f1421419e06e7e720e6b84cf26e8b2a`.

```powershell
python -B kaggle/build_wemm_lora.py
kaggle datasets create -p outputs/wemm_lora/lists --keep-tabular
kaggle datasets create -p outputs/wemm_lora/texts --keep-tabular
kaggle kernels push -p outputs/wemm_lora/cs419-wemm-query-lora --accelerator NvidiaRtxPro6000 -t 32400
kaggle kernels output thngtrnnhquc/cs419-wemm-query-lora -p artifacts/kaggle/cs419-wemm-query-lora/run-v1 -q
```
