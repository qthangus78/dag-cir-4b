# 21/12/2026 — Shared Qwen LoRA V8 trên Kaggle

- **Người chạy** Codex, tài khoản riêng tư của Bảo. Commit `2f762c4`, cây Git có thay đổi.
- **Giả thuyết** Lọc nhãn, tăng rank và luân phiên CIRR qua ba epoch giúp truy hồi nhiều đích. [Lịch train, phân tích V7 và giới hạn so sánh](../research/2026-12-20-reranker-lora-v8.md).
- **Cấu hình** V8 (`reranker_lora_v8.yaml`, đã gỡ, còn trong notebook `run-v8`) ghi đè [LoRA nền](../../configs/reranker_lora.yaml). Một RTX PRO 6000 được yêu cầu, BF16, loss FP32, batch 16 query, seed 42. Cấm fallback. `valid_for_submission: false` theo [ADR 0019](../decisions/0019-reranker-lora-v8.md).
- **Dữ liệu** 31.205 query train, trong đó có 220 OACIRR Fashion. Chọn bằng CIRR val 561, giữ 3.620 query để báo cáo riêng. Visual500 và i-CIR chỉ dùng sau khi khóa checkpoint. Đã kiểm tra gói i-CIR và OACIRR trên Kaggle, cả hai khớp SHA-256 lưu trước đó. Tái dùng bốn dataset riêng tư và một nguồn model offline.
- **Truy vết** SHA-256 mã nguồn nhúng `129a057a99ef31504d09fcbf4db691bd919a7f03f7e8cdef7ca68fe56d4ce67a`. SHA-256 notebook `cd6b445cb0804bf3957e1be04f1e2058c961ca81abc6a03da76c6831b6645eb2`. SHA-256 nhãn `e430b86fdc734674a8a025405e62f4abe2dd39bf657bf71f00464eea07f79907`.

## Lệnh

```powershell
.venv/Scripts/python.exe kaggle/pack_reranker_lora_v8.py
.venv/Scripts/python.exe kaggle/build_reranker_lora_v8.py
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe scripts/run_demo_check.py
kaggle -W kernels push -p artifacts/kaggle/cir-reranker-lora/run-v8 --accelerator NvidiaRtxPro6000 --timeout 32400
```

## Kết quả

Kaggle đã nhận [phiên 1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v8/versions/1/log). Lần kiểm tra ban đầu ghi nhận QUEUED, riêng tư, Internet tắt, đúng bốn dataset đã có và một nguồn offline. Dùng cấu hình GPU như V7. Thời hạn train 7 giờ và toàn phiên 9 giờ. Kiểm tra cục bộ từ gói đã khôi phục xác nhận 613 query nhiều đích trên 1.212 và 491 trên 1.060. Dừng theo dõi sau khi gửi theo yêu cầu.

Preflight CPU bắt đầu ngày 20/12. [Bảng kiểm](../../artifacts/kaggle/cir-reranker-lora/v8/preflight.json) ghi 13.399 query phân biệt, 129.962 lượt cặp, 161.111 so sánh và tối đa 12.320 token sau padding mỗi nhóm. Cả 197 unit test đạt. Smoke test CPU dùng fallback và xuất ZIP demo. Chỉ dùng kết quả này để kiểm tra đường chạy.

### CIRR val dùng để chọn checkpoint

Đoạn log phiên 1 do nhóm cung cấp xác nhận train đủ ba epoch (`all_epochs: true`) và chấm đủ 561 truy vấn cho mỗi checkpoint. Notebook khóa epoch 3 ở giây 11.778 theo `Overall_Score` sau fusion. SHA-256 adapter epoch 3 ghi trong log là `78346395469deaa711487137c30c1876acf6230722b8e1972f6abe58e99ad75d`. [Log Kaggle phiên 1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v8/versions/1/log)

| K | mAP epoch 1 | Recall epoch 1 | mAP epoch 2 | Recall epoch 2 | mAP epoch 3 | Recall epoch 3 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0,582888 | 0,582888 | 0,600713 | 0,600713 | 0,602496 | 0,602496 |
| 5 | 0,692246 | 0,864528 | 0,705704 | 0,864528 | 0,707695 | 0,873440 |
| 10 | 0,699218 | 0,916221 | 0,712014 | 0,910873 | 0,712479 | 0,909091 |
| 25 | 0,701531 | 0,950089 | 0,714748 | 0,953654 | 0,715390 | 0,953654 |
| 50 | 0,701701 | 0,955437 | 0,714808 | 0,955437 | 0,715446 | 0,955437 |

| Chỉ số | Epoch 1 | Epoch 2 | Epoch 3 |
| :--- | ---: | ---: | ---: |
| Overall | 0,732318 | 0,743063 | 0,744596 |
| mAP@10 no-hn | 0,72161 | 0,73437 | 0,73458 |
| Delta mAP (%) | 3,203 | 3,140 | 3,102 |
| NegRecall@10 ↓ | 0,19905 | 0,17781 | 0,17602 |

Epoch 3 hơn epoch 2 **0,001533 Overall**. Recall@5 tăng khoảng 0,89 điểm phần trăm, còn Recall@10 giảm khoảng 0,18 điểm phần trăm. Recall@50 bằng nhau trên cùng shortlist.

### Kết quả của epoch 3 trên các tập đánh giá

Kaggle báo `COMPLETE`. Đã tải [output phiên 1](https://www.kaggle.com/code/bonguynvnl/cir-reranker-lora-v8/versions/1/output) về thư mục `artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8`. Notebook chấm đủ CIRR held, MERIT proxy, Visual 1.212 và Visual 1.060 sau khi chốt epoch 3 trên CIRR val 561. Vì phiên này chỉ dùng epoch 3 trên Visual, kết quả Visual chưa cho biết epoch nào tốt nhất trong ba epoch.

| Tập | Truy vấn | Overall Stage 1 | Overall rerank | Overall fusion | mAP@10 fusion | Recall@10 fusion |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CIRR held | 3.620 | 0,657751 | 0,717420 | 0,747779 | 0,714444 | 0,920994 |
| CIRR val đầy đủ | 4.181 | 0,653288 | 0,718646 | 0,747352 | 0,714181 | 0,919397 |
| MERIT proxy | 110 | 0,658593 | 0,744614 | 0,753652 | 0,722961 | 0,894502 |
| Visual 1.212 | 1.212 | 0,460512 | 0,522725 | 0,545551 | 0,512074 | 0,702263 |
| Visual 1.060 | 1.060 | 0,448868 | 0,511269 | 0,522786 | 0,484338 | 0,678623 |

Kết quả CIRR val đầy đủ gộp 561 truy vấn dùng để chọn epoch với 3.620 truy vấn held. Tập MERIT proxy chấm trên gallery riêng 2.744 ảnh. Nhóm 110 truy vấn MERIT trong Visual 1.212 dùng gallery chung 32.334 ảnh và đạt Overall 0,426085.

Trên Visual 1.212, fusion tăng **10,24 điểm phần trăm mAP@10** và **11,98 điểm phần trăm Recall@10** so với Stage 1. Shortlist top 50 chứa 86,04% tổng số đích có nhãn. Fusion đưa 389 đích mới vào top 10 so với Stage 1, tính theo cặp truy vấn và ảnh. Trên 152 truy vấn i-CIR, fusion tăng **21,75 điểm phần trăm mAP@10**. NegRecall@10 của i-CIR là 0,42329, cho thấy nhiều ảnh âm đã gán nhãn vẫn vào top 10.

| K | mAP Visual 1.212 | Recall Visual 1.212 | mAP CIRR held | Recall CIRR held |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0,485149 | 0,306427 | 0,606630 | 0,606630 |
| 5 | 0,488964 | 0,587726 | 0,705944 | 0,858840 |
| 10 | 0,512074 | 0,702263 | 0,714444 | 0,920994 |
| 25 | 0,527286 | 0,795285 | 0,717319 | 0,964641 |
| 50 | 0,529916 | 0,832590 | 0,717582 | 0,973204 |

| Nhóm trong Visual 1.212 | Truy vấn | Overall fusion | mAP@10 fusion | Recall@10 fusion |
| :--- | ---: | ---: | ---: | ---: |
| CIRR | 700 | 0,513406 | 0,468938 | 0,686071 |
| i-CIR | 152 | 0,705907 | 0,710274 | 0,887860 |
| FashionIQ | 120 | 0,529977 | 0,489236 | 0,637596 |
| MERIT | 110 | 0,426085 | 0,386303 | 0,566970 |
| CIRCO | 60 | 0,812635 | 0,896072 | 0,945435 |
| LaSCo | 40 | 0,384113 | 0,357703 | 0,520833 |
| M-FashionIQ | 30 | 0,541583 | 0,504722 | 0,650000 |
| Một ảnh đích | 599 | 0,570043 | 0,536481 | 0,739566 |
| Nhiều ảnh đích | 613 | 0,519286 | 0,488226 | 0,665811 |

### Checkpoint đã tải và kiểm tra

Train hoàn tất 3 epoch, 1.389 bước, 22.197 lượt truy vấn và 129.962 lượt cặp, với 0 OOM. Train mất 2 giờ 27 phút 54 giây trên một NVIDIA RTX PRO 6000 Blackwell Server Edition. Tổng thời gian từ lúc notebook khởi động đến khi ghi kết quả là 6 giờ 21 phút 27 giây.

Manifest kiểm kê **3.571.807.232 tham số** cho pipeline, gồm **34.865.152 tham số LoRA**. Run ghi `fallback_mode: false` và `valid_for_submission: false` theo trạng thái nghiên cứu của ADR 0019. [Manifest chạy](../../artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/run_manifest.json)

Đã đối chiếu SHA-256 của ba tệp adapter và bảy tệp xếp hạng với [tổng kết phiên](../../artifacts/kaggle/cir-reranker-lora/download-v8/output/cir_reranker_v8/summary.json). Mỗi tệp adapter có 139.518.856 byte. Với từng truy vấn, Stage 1, rerank và fusion dùng cùng 50 ID ứng viên.

| Epoch | Bước kết thúc | SHA-256 adapter |
| ---: | ---: | :--- |
| 1 | 463 | `adac9980d79a86772ef8b08f17af524270ea1fcf0d5997a0de22ef9bdd0353ea` |
| 2 | 926 | `a746809c46906c5232146e433cdfe28fa05e5088fdc16c321cb8d2a58392090b` |
| 3 | 1.389 | `78346395469deaa711487137c30c1876acf6230722b8e1972f6abe58e99ad75d` |

### Profiling

Độ trễ tính theo truy vấn, lấy thời gian của mỗi batch tối đa 4 truy vấn chia cho số truy vấn trong batch. RAM là RSS đỉnh của tiến trình, VRAM là bộ nhớ GPU đỉnh do PyTorch cấp phát. Bảng chỉ tính rerank và fusion.

| Tập | Trung bình (ms) | P95 (ms) | RAM đỉnh (MiB) | VRAM đỉnh (MiB) |
| :--- | ---: | ---: | ---: | ---: |
| CIRR held | 1.618,689 | 1.910,649 | 4.718,87 | 9.639,77 |
| MERIT proxy | 2.863,908 | 3.039,326 | 4.722,96 | 9.799,34 |
| Visual 1.212 | 1.572,389 | 2.826,616 | 5.248,42 | 9.799,77 |
| Visual 1.060 | 1.682,070 | 2.867,178 | 5.266,98 | 9.799,77 |

Chi phí indexing offline là 582,16 giây cho 32.334 ảnh của Visual 1.212, 576,35 giây cho 31.334 ảnh của Visual 1.060 và 54,09 giây cho 2.744 ảnh của MERIT proxy. Pha truy hồi Stage 1 sau khi dựng index mất 46,53 giây trên Visual 1.212 và 40,63 giây trên Visual 1.060.
