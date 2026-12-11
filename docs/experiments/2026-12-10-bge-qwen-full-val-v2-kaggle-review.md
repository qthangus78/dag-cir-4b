# 2026-12-10 — BGE + Qwen full CIRR val, mixed-query batch512

- **Người chạy:** Bảo trên Kaggle; Codex kiểm artifact và tính lại metric theo `log-experiment`.
- **Câu hỏi:** fullval v2 có hoàn tất, reranker có cải thiện chất lượng và policy96GB dùng bộ nhớ/thông lượng ra sao?
- **Run:** `bge_qwen_full_val_20261210_115209`, UTC10/12 11:52:09.
- **Artifact gốc:** `kaggle_results/bge_qwen_full_val_20261210_115209_results.zip`,9.438.080byte, SHA256 `20e76d66567b3459229166fc2e6da00042c4d32becbb9f9f851af4d10a260b74`. Giữ nguyên, không thực thi source từ ZIP.
- **Commit:** Kaggle không có Git; source snapshot khớp provenance và current source toàn bộ. Không suy commit từ local HEAD. Có config/source/component hashes trong artifact.
- **Config:** snapshot `suite.yaml`, seed419/fullval0limit, gallerybatch256, BF16; reranker policy16/32/64/128/256/512, allocatedtarget86GiB/free6GiB, chọn throughput đo cao nhất. Top50, fusionalpha0,68, min/maxpixel4096/262144. Không head/gate/clone penalty/QueryNormalizer, không train/tune/PinPoint.
- **Model:** BGE-VL-large @40fb48217f521df22a2a5bf15edd52ed1146ef05, MIT,427.616.513; Qwen3-VL-Reranker-2B @4bd860ac4f15ad1897a214615cccc700f8f71818, Apache2.0,2.127.532.032. Tổng **2.555.148.545 exact_pytorch**, gồm BGE đã unload; compliant≤4B.
- **Dữ liệu:** toàn4181query/2297ảnh CIRR val, cùng hash dataset và selectionseed419 đã khóa. Không giới hạn gallery/query.
- **Phần cứng:** NVIDIA RTX PRO6000 Blackwell Server Edition94,9705GiB, Linux6.18.55+,48logicalCPU, Python3.13.16. Torch2.11.0+cu130, Transformers5.26.0, NumPy2.2.6/Pillow11.3.0/HFHub2.6.0. Extrasqwen-vl-utils0.0.14, av16.0.1, requests2.34.2. OMP/MKL/OpenBLAS8threads. InternetOFF.
- **Mode:** `fallback_mode:false`, `valid_for_submission:false` vì validation experiment, không export submission. Không phải fallback hoặc kết quả Codabench.

## Kiểm tính toàn vẹn

CRC ZIP PASS, source snapshot SHA/current source PASS, config SHA PASS, hash dữ liệu local PASS. Tái tạo đúng4181query theo selectionseed. Cả hai worker statusok, comparisoncomplete. Mỗi query50ID duy nhất, không reference, cùng tập candidate trước/sau rerank.

Tính lại toàn bộ metric stage1/cuối từ prediction khớp report. Kiểm thứ tự4181rawscore/journal/prediction,209.050probability finite trong[0,1]; tái tính fusion/minmax/stableargsort cho từng query khớp output. Tổng409batch=408×512+154=209.050cặp. Sum batch time7561,770s, inference wall7562,633s; throughput tính lại khớp. Không traceback/OOM/fallback. Review máy đọc: `outputs/full_val_v2_result_review.json`.

## Chất lượng retrieval

Thang0..1. So sánh trên cùng run/pool/query, không so trực tiếp với128query hoặc student thí nghiệm khác.

| Metric | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP stage1 | 0,42837 | 0,54418 | 0,55658 | 0,56239 | 0,56347 |
| mAP sau rerank+fusion | **0,52786** | **0,63879** | **0,64888** | **0,65232** | **0,65276** |
| Recall stage1 | 0,42837 | 0,73332 | 0,82444 | 0,91461 | 0,95216 |
| Recall sau rerank+fusion | **0,52786** | **0,81296** | **0,88615** | **0,93805** | 0,95216 |

- Overall tăng0,60224→0,68631, **+8,407điểm phần trăm**.
- mAP@10 tăng **+9,230điểm phần trăm**; Recall@10 tăng **+6,171điểm phần trăm**.
- Targetrank cải thiện1546query, giảm509query, giữ nguyên2126query. Chưa kiểm định CI theo nhóm cho delta; không suy hiệu quả testẩn.
- Recall@50 không đổi vì chỉ xếp lại cùng50candidate; không cứu được target nằm ngoài pool. Khoảng200query còn thiếu target trong50.
- NegRecall@10 tăng0,26417→0,30346 (thấp hơn tốt hơn), một mặt chưa cải thiện. Đây là distractor theo protocol CIRR, không xác nhận mọi candidate đó sai ngữ nghĩa. mAP@10 khi lọc distractor tăng0,59239→0,68944. Không có bộ paraphrase tương ứng để suy độ bền ngôn ngữ.

## Calibration và VRAM

| Batch | Thời gian probe(s) | Cặp/s | Peak allocated(GiB) | Reserved(GiB) | Free sau probe(GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 | 1,310 | 12,218 | 5,194 | 5,424 | 88,892 |
| 32 | 2,816 | 11,363 | 6,517 | 6,979 | 87,338 |
| 64 | 4,748 | 13,480 | 9,258 | 9,748 | 84,568 |
| 128 | 7,295 | 17,546 | 14,701 | 16,533 | 77,783 |
| 256 | 11,214 | 22,829 | 24,803 | 26,725 | 67,591 |
| **512** | **22,227** | **23,035** | **47,348** | **54,031** | **40,285** |

Chọn512 đúng policy: throughput cao nhất đo được, trong giới hạn. Calibration51,647s, không dùng nhãn/quality. Mỗi size chỉ một probe, cỡ/mix input khác nhau; mức hơn256 chỉ **0,906%** và chưa đủ chứng minh512 ổn định nhanh hơn trên cùng workload lặp nhiều lần. Memoryallocated tăng khoảng90,9% giữa hai probe. Không kết luận đã đạt tối ưu phần cứng.

## Inference và indexing thực đo

| Mục | Giá trị |
| --- | ---: |
| Rerank pair | 209.050 |
| Batch | 409, gồm408batch512 và1batch154 |
| Inference wall rerank | **7562,633s =2giờ6phút2,6giây** |
| Throughput rerank | **27,642cặp/s**, khoảng0,553query/s theo50cặp/query |
| OOM | **0** |
| Peak allocated inference | **50.799,23MiB =49,609GiB**, khoảng52,2%94,97GiB |
| Peak RSS lấy mẫu rerank | 10.278,23MiB |
| Gallery encode offline | **7,635s** |
| Stage1mean/P95 | 11,111 /20,223ms/query |
| Stage1queryVRAM/RSS peak | 842,78 /2962,12MiB |
| Completion span mean/P95 rerank | 20,243 /36,175s/query |

Completion span là khoảng query được xử lý trong các batch gộp, không phải latencyserialonline hoặc queue latency. Không chia tùy tiện thành latency từngpair và không cộng span để tính throughput. Throughput dùngwall-time, không cộng các row lặp theo batch. Download/install/checksum/load/warmup/calibration/indexing tách khỏi7562,633s. Không suy toànthời gian notebook chỉ từ pha rerank.

**49,609GiB là peak tensorallocated trong inference, không tổngVRAM hệ thống.** Reserved54,031GiB và free40,285GiB là số đo **probe512**, không phải peakreserved/free tối thiểu toànrun; profiler chưa lưu hai số này cho toàninference. Không có GPUutilization/CUDAkernel/CPUdecode timeline để kết luận GPUcompute đã bão hòa hay xác định bottleneck. Inference nhanh hơn probe có thể do mixinputs/warmcache, chưa có phân rã đo để quy nguyên nhân.

## Kết luận và hướng tiếp theo

Đã có baselineBGE+Qwen thực trên fullCIRRval, cải thiện mAP/Recall đầu bảng so stage1 trong cùngrun. Đây là bằng chứng mạnh hơn pilot128query, nhưng chỉ một config trên validation, không phải điểmPinPoint/Codabench. Không cần sửa runtime chỉ để chạy lại cùngrun.

Về96GB: batching đã tăng đáng kể, còn dưVRAM nhưng tăng256→512 gần bão hòa throughput trong probe. Không nên ép dùng đủ96GB hoặc tăng pixel/model vì mục tiêu bộ nhớ. Nếu tối ưu tiếp, làm benchmark hiệu năng riêng trên cùng tập input, lặp nhiều probe256/512 và có thể768/1024 với policy86GiB/free6GiB; đo CPUdecode/preprocess/H2D/model, reserved/free toànrun và GPUutilization trước khi chọn. Đây là đề xuất chưa chạy, không tự đổi config hoặc kết quả hiện tại.

Lượt review chỉ đọc ZIP và tính lại số liệu, không chạyGPU/train hoặc test suite mới vì không sửa code thực thi. Giữ nguyên ZIP/config/weights; cập nhật nhật ký và hướng dẫn trạng thái.
