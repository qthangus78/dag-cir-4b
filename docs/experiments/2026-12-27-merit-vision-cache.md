# 2026-12-27 — Cache ảnh theo truy vấn MERIT

Đo cục bộ theo yêu cầu của Thắng trên commit `10e99aa01809c3d15db0eee566b77fe0860da299`, cây Git có thay đổi. Mục tiêu là giảm chi phí xử lý lại các ảnh tham chiếu trong cùng truy vấn. Chỉ đo bước chấm điểm trên shortlist có sẵn từ [MERIT v2](2026-12-26-s1-top50-train.md). Không train, không dựng index, không xuất bài nộp.

## Thay đổi

- Log v2 ghi kiểm tra hai ảnh tham chiếu lệch từ −3,07116 sang −3,13455 và ba ảnh từ −3,39315 sang −3,28350. Trước đây, mỗi trường hợp này tắt cache cho mọi câu cùng số ảnh tham chiếu trong cả lượt.
- [MiningScorer](../../kaggle/s1_throughput.py) gom ứng viên đầu của từng câu nhiều ảnh để so token, mask, lưới và logit. Giữ điểm trực tiếp của ứng viên đầu. Chỉ dùng đặc trưng đã kiểm tra cho các ứng viên còn lại khi đạt [ngưỡng cũ](../../configs/s1_mining.yaml) `atol=0.03` và `rtol=0.01`. Câu chỉ có một ứng viên cần chấm đi thẳng qua nhánh trực tiếp.
- Khi khoảng dung sai của hai logit đứng đầu trong **nhóm cặp đang chấm** giao nhau, tính lại trực tiếp phần đã dùng cache của câu đó. Phép kiểm tra này không bao gồm các ứng viên đã có điểm ở lượt trước và không đảm bảo thứ hạng mọi câu bất biến. Nếu trượt kiểm tra đầu vào, cả batch kiểm tra dùng đường trực tiếp.
- [Đóng gói đặc trưng](../../kaggle/lora_vision.py) cho phép nhánh mining chỉ chuyển mỗi tensor một lần trong batch rồi khôi phục đúng thứ tự trên GPU. Nhánh trực tiếp nhiều ảnh chỉ chuẩn hóa mỗi ảnh đã giải mã một lần trong batch. Đường LoRA vẫn đóng gói như trước.
- Xem `batch_stats.multi_ref_cache` trong `run.json`. `accepted` và `rejected` đếm câu qua hoặc trượt kiểm tra ban đầu. `cached_pairs` và `direct_pairs` đếm nguồn điểm cuối. `rechecked_pairs` là phần chấm lại đã tính trong `direct_pairs`. `hits` chỉ đếm lần đọc trúng cache RAM giữa các lần lấy đặc trưng.

## Phép đo cục bộ

Máy RTX 4050 Laptop 6 GiB, PyTorch 2.14.1+cu126, BF16, Qwen3-VL-Reranker-2B revision `4bd860ac4f15ad1897a214615cccc700f8f71818`, `allow_fallback=False`, model thật. Giới hạn ảnh nhỏ để vừa VRAM. Các thử nghiệm dùng lệnh PowerShell truyền mã Python qua stdin cho `python -B -`, không lưu điểm vào dữ liệu train. Thư viện cài tạm trong `outputs/verify_s1_cache_457` để khớp Kaggle.

```powershell
python -B -m pip install --disable-pip-version-check --no-compile --no-deps --target outputs/verify_s1_cache_457 transformers==4.57.6 huggingface-hub==0.36.2 tokenizers==0.22.2
python -B -m unittest discover -s tests -p test_cir_s1_mining.py -v
python -B -m unittest discover -s tests
```

Đọc `s1_top50.jsonl` v2 và tra đường dẫn ảnh trong `data/cir/train_embed`. Dùng 4 luồng CPU, batch vision 4, cache RAM tối đa 1 GiB, mỗi phép đo dùng cache trống. Làm nóng GPU trước khi đo. Gọi `MiningScorer.score` rồi đo đối chứng bằng `_score_group(pairs, None, budget, limit)` với `Scorer.prepare_images` gốc. Đo bằng `perf_counter` và đồng bộ CUDA ở hai đầu, không tính nạp model. So sánh xác suất sigmoid theo đúng ID truy vấn và vị trí S1. Mỗi mẫu đo một lần.

| Mẫu | Cấu hình | Trực tiếp | Cache mới | Điểm lấy từ cache | Sai lệch tuyệt đối TB / lớn nhất | Trùng top 1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A, 128 cặp | 32 ảnh/câu, tối đa 65.536 pixel, 1.024 token, 4 cặp/batch | 19,828 s | 21,778 s | 31/128 | 0,00248 / 0,02578 | 4/4 |
| B, 200 cặp | 50 ảnh/câu, tối đa 131.072 pixel, 2.048 token, 8 cặp/batch | 37,822 s | 25,966 s | 196/200 | 0,00027 / 0,02172 | 4/4 |

Mẫu A gồm ID `merit:train:` có hậu tố 162642, 9071, 205160, 146890. Hai câu trượt kiểm tra, một câu phải chấm lại 31 cặp. VRAM đỉnh 4.395.211.776 byte khi dùng cache và 4.384.710.656 byte khi chấm trực tiếp. Mẫu B gồm 228808, 88576, 15275, 93762. Cả bốn câu qua kiểm tra, không phải chấm lại. VRAM tương ứng 4.589.751.296 và 4.565.931.008 byte.

Bản thử trên 32 cặp đầu tiên mất 5,309 s so với 4,690 s trực tiếp. Trên mẫu A, sau khi gom batch nhưng chưa xử lý điểm sát nhau, thời gian còn 15,792 s so với 19,626 s, chỉ trùng top 1 ở 3/4 câu. Thử hai cặp kiểm tra đầu hoặc chỉ chấm lại các ứng viên sát nhau vẫn trùng 3/4. Đây là lý do dùng đường trực tiếp cho toàn bộ câu khi hai ảnh dẫn đầu sát điểm.

Mẫu B giảm khoảng 31% thời gian. Mẫu A tăng khoảng 10%. Các số này chỉ đo trên 2B và ảnh thu nhỏ. Chưa có số đo 8B trên RTX PRO 6000. Khi có lượt 8B mới, cần đối chiếu số cặp mỗi giây, tỉ lệ chấm lại và độ lệch điểm trên cùng đầu vào.
