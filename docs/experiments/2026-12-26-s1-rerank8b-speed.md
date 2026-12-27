# 2026-12-26 — Tốc độ S1 và Reranker 8B trên CIRR val

Chạy theo yêu cầu của Thắng. Mục tiêu là đo tác động của việc gom query theo độ dài, dùng lại đặc trưng ảnh, chuẩn bị trước batch và chọn giới hạn batch theo VRAM trống. Commit `6c6b052f82cb186440cc681b64c2938c1d8079c6`, cây Git có thay đổi. SHA-256 mã nhúng và cell chạy là `6c50c406f3c8bac939a86159829b3537d8bcfe45477f8cdc0ca1bd376a6dccb6`. SHA-256 notebook là `84ffe94eeaf2d5c9f62b30734e14098e6551102608fda5c24e896715fcc947e0`.

## Thiết kế

- [Lượt gốc ngày 12/12](2026-12-12-cirr-val-s1-rerank8b-450.md) lấy 450 query từ 450 nhóm, seed 419, gallery 2.297 ảnh. Trên RTX PRO 6000, dựng index mất 527,14 giây, mã hóa query mất 129,82 giây, tìm kiếm mất 0,42 giây và chấm 9.000 cặp mất 1.908,16 giây. Đây là số đo của lượt gốc.
- Dùng lại index FAISS FlatIP, kiểm tra SHA-256 của index, ma trận embedding và metadata. BGE-VL-MLLM-S1 mã hóa lại 450 query. Đối chiếu thứ tự Top 20 mới với Top 20 cũ. Thời gian indexing trong metadata của index đã lưu thuộc phiên gốc.
- Qwen3-VL-Reranker-8B chấm lại toàn bộ Top 20 **cũ**, không lấy điểm cũ làm đầu vào. Sau khi chấm mới đọc ZIP gốc để so sánh. Giữ BF16, giới hạn 1.843.200 pixel, prompt, revision hai model và quy tắc chọn 6+2. Cả hai model đều vượt giới hạn 4B nên chỉ dùng ngoại tuyến. Yêu cầu model thật, `allow_fallback=False`, `train_eligible=false`, `valid_for_submission=false`.
- [Cấu hình](../../configs/s1_mining.yaml) dùng 8 query mỗi nhóm. Với ít nhất 64 GiB trống sau khi nạp model tương ứng, S1 dùng batch 32, 8B tối đa 64 cặp và 65.536 token sau padding. Nếu hết VRAM thì giảm batch và thử lại. Cache RAM giới hạn 36 GiB và tự giảm theo RAM khả dụng. So sánh logit và đầu vào của cặp đầu tiên theo từng số ảnh tham chiếu, chấm trực tiếp nếu lệch. CIRR val chỉ đo query một ảnh.

## Lệnh và kết quả

[Kaggle đã nhận phiên bản 1](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-s1-rerank-8b-speed/versions/1/log) trên tài khoản `thngtrnnhquc`. Notebook riêng tư, tắt Internet, yêu cầu RTX PRO 6000.

```powershell
python -B kaggle/build_cir_val_mining.py --benchmark
kaggle kernels push -p outputs/cirr-val-s1-rerank-8b-speed/notebook --accelerator NvidiaRtxPro6000 -t 10800
```

Đã kiểm tra 450 query, checksum các tệp Kaggle và kiểm tra hàm so sánh bằng chính dữ liệu cũ. Thử Qwen3-VL nhỏ khởi tạo ngẫu nhiên trên CPU với Transformers 4.57.6, gồm một và hai ảnh tham chiếu, để kiểm tra cách ghép đặc trưng và thứ tự điểm. Cả 307 unit test và demo đều qua trước khi đẩy notebook.

## Chạy lại ngày 26/12

Kaggle báo v1 đã hủy theo yêu cầu và không có output.

Đã chạy lại hai lệnh trên để tạo [phiên bản 2](https://www.kaggle.com/code/thngtrnnhquc/cirr-val-s1-rerank-8b-speed/versions/2/log). SHA-256 notebook trùng v1. Đã kiểm tra bốn cell mã trên Kaggle khớp với bản cục bộ, chế độ riêng tư, Internet tắt, yêu cầu RTX PRO 6000. Kaggle xác nhận v2 đang xếp hàng khi kiểm tra sau khi push.

Kiểm tra sau đó cho thấy v2 đã hủy (`CANCEL_ACKNOWLEDGED`). Phiên chạy lại theo yêu cầu là [WeMM và LoRA V10](2026-12-26-wemm-v10-vision-cache.md).

## Kết quả một phần từ log Thắng gửi

Thắng chưa lưu được phiên bằng Quick Save. Số liệu dưới đây lấy từ đoạn log đã sao chép, chưa xác định thuộc phiên Kaggle nào. Dòng 325 thiếu thời gian nên mốc cuối dùng để tính là 300. Mốc cũ lấy từ [log 450 query ngày 12/12](../../artifacts/kaggle/cirr-val-s1-rerank8b-450/output-v1/cirr-val-s1-rerank-8b-450.log).

| Công đoạn hoặc mốc log | Cũ (giây) | Mới (giây) | Tỷ số thời gian cũ/mới |
| --- | ---: | ---: | ---: |
| S1 mã hóa 450 query | 129,82 | 94,1 | 1,38× |
| Nạp 8B | 313,8 | 217,6 | 1,44× |
| Rerank 200/450 | 844,0 | 437,5 | 1,93× |
| Rerank 300/450 | 1.292,7 | 650,4 | 1,99× |

RTX PRO 6000 Blackwell Server Edition 94,97 GiB. S1 batch 32, không phải thử lại. Reranker 8.767.123.696 tham số. Sau khi nạp còn 78,0 GiB trống, chọn trần 64 cặp, 65.536 token và batch ảnh 16. Đây là giới hạn ban đầu. Log không có số đo VRAM đỉnh hoặc tỷ lệ đọc trúng cache.

Các mốc rerank theo số query đã trả và số giây tích lũy được chép lại bên dưới.

```text
query    1     25     50     75    100    125    150    175    200    225    250    275    300
giây  18.0   72.2  125.0  175.8  235.9  294.8  342.7  391.2  437.5  502.3  556.4  601.5  650.4
```

[Hàm chấm điểm](../../kaggle/s1_throughput.py) tính xong nhóm 8 query rồi mới trả điểm từng query. Mốc 200 khớp ranh giới nhóm, cùng 4.000 cặp đạt 9,14 so với 4,74 cặp/giây. Khi in mốc 300, mô hình đã chấm đến query 304. Tính theo 6.000 cặp đã trả đạt 9,23 cặp/giây, theo 6.080 cặp đã tính đạt 9,35 cặp/giây. Nếu giữ tốc độ này, riêng rerank 9.000 cặp ước tính mất khoảng 16 phút so với 31,8 phút cũ. Thời gian nạp model và indexing được tách riêng.

`Vision parity 1` đạt ở cặp kiểm tra đầu tiên. Logit trực tiếp −2,662271 và logit dùng cache −2,701194 tương ứng xác suất khoảng 6,52% và 6,29%. Chưa có `comparison.json` để kết luận độ lệch trên toàn bộ cặp, mức trùng Top 1 và shortlist 6+2. Không tách được đóng góp của từng tối ưu từ lượt đo gộp này.
