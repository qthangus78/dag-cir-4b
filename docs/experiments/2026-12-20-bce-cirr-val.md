# 20/12/2026 — Đánh giá BCE với bốn tỷ lệ CIRR trên CIRR val

Phúc yêu cầu, Codex thực hiện. Đánh giá [bốn checkpoint epoch 3](2026-12-19-bce-cirr-mix.md) từ tối 19/12 đến sáng 20/12. [Phần 0](https://www.kaggle.com/code/tnina2612/cs419-cirr-bce-mix-0/versions/1/log) gồm 2.091 câu và [phần 1](https://www.kaggle.com/code/tnina2612/cs419-cirr-bce-mix-1/versions/1/log) gồm 2.090 câu. Hai lượt từ commit sạch `7548ba4`, mã nhúng SHA-256 `c7f315ed603bdd7090105644edfacd8e294ad37f4ddeeed29fb0d3f029279679`.

## Thiết lập

- Cùng [cache Top 50](2026-12-19-cirr-merit-compare.md), toàn bộ 4.181 câu CIRR val, 2.297 ảnh. Dùng `configs/shared_qwen_huy_phuc.yaml`, verifier holistic, hệ số trộn 0,8, batch 25, prefetch bật. Cùng cách kiểm nhãn, thứ tự ứng viên và replay fusion như lượt trước. Đã kiểm SHA-256 trọng số E3 và đối chiếu metric gộp với từng phần.
- Hai NVIDIA RTX PRO 6000 Blackwell Server Edition chạy song song, torch 2.11.0+cu130, BF16. Các notebook train và đánh giá đều riêng tư, gắn Generalist Gaming Agent, tắt Internet. Không fallback. Tổng ngân sách 3.538.547.712 tham số mỗi cấu hình. `valid_for_submission: false` vì đây là thí nghiệm dev. Không nộp kết quả.

```powershell
py -3.14 kaggle/build_cirr_merit_compare.py --bce-mix
foreach ($i in 0,1) {
    kaggle kernels push -p "outputs/bce_mix/cs419-cirr-bce-mix-$i" --accelerator NvidiaRtxPro6000 --timeout 32400
}
# Khi hoàn tất, dùng nhãn và cache trong outputs/cirr_lora của lần đối chứng trước
foreach ($i in 0,1) {
    kaggle kernels output "tnina2612/cs419-cirr-bce-mix-$i" -p "outputs/bce_mix/results/$i" -q
}
py -3.14 kaggle/collect_cirr_merit.py --bce-mix
```

## Kết quả sau trộn

| CIRR | Độ đo (%) | @1 | @5 | @10 | @25 | @50 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0% | mAP | 57,88 | 68,67 | 69,46 | 69,77 | 69,80 |
| 0% | Recall | 57,88 | 85,55 | 91,37 | 95,96 | 96,99 |
| 5% | mAP | 57,62 | 68,43 | 69,28 | 69,59 | 69,62 |
| 5% | Recall | 57,62 | 85,10 | 91,39 | 95,98 | 96,99 |
| 10% | mAP | 57,74 | 68,46 | 69,30 | 69,60 | 69,63 |
| 10% | Recall | 57,74 | 85,22 | 91,46 | 95,98 | 96,99 |
| 20% | mAP | 57,88 | 68,50 | 69,34 | 69,65 | 69,68 |
| 20% | Recall | 57,88 | 85,22 | 91,44 | 95,98 | 96,99 |

| CIRR | Overall | NegRecall@10 (%) | ΔmAP@10 so với 0% (điểm %, CI 95%) | Thắng / hòa / thua | Trung bình / P95 (ms) |
| --- | ---: | ---: | --- | --- | --- |
| 0% | 0,729659 | 28,27 | — | — | 1.324 / 1.575 |
| 5% | 0,727688 | 27,49 | −0,18 [−0,45; +0,08] | 166 / 3.790 / 225 | 1.313 / 1.556 |
| 10% | 0,728276 | 27,12 | −0,16 [−0,45; +0,12] | 222 / 3.704 / 255 | 1.320 / 1.564 |
| 20% | 0,728886 | 26,59 | −0,12 [−0,45; +0,21] | 283 / 3.571 / 327 | 1.317 / 1.558 |

Bootstrap ghép cặp 10.000 lần theo truy vấn, seed 0. Thắng thua theo AP@10. Không có nhóm paraphrase để tính Ling. Sens. Độ trễ chỉ gồm verifier và trộn điểm. VRAM đỉnh PyTorch 6,39 GiB, không đo RAM đỉnh. Dùng lại cache, không lập index mới. Lượt gốc ghi 29,18 giây indexing offline và 41,88 giây Stage 1. Kết quả chi tiết trong `outputs/bce_mix/comparison.json`.

## Diễn giải

0% có mAP@10 và Overall cao nhất. Cả ba khoảng tin cậy đều chứa 0. Chưa đủ bằng chứng từ một seed để kết luận thêm CIRR làm giảm mAP. NegRecall@10 giảm dần theo tỷ lệ CIRR. Mức 10% có thêm 4 câu tìm được đích trong Top 10 so với 0%. Với câu 14451 về góc chụp, đích tụt từ hạng 1 xuống 9 khi tăng từ 0% lên 20%. Với câu 14395 về chó chân trắng, đích tăng từ hạng 4 lên 1.

Giữ 0% làm mốc nghiên cứu nếu ưu tiên Overall. Kiểm tra thêm seed trước khi kết luận có lợi thế ổn định. Không dùng số liệu này để suy ra điểm PinPoint.
