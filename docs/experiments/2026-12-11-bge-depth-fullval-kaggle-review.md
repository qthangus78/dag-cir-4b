# 2026-12-11 — BGE50/BGE100 + Qwen HF trên toàn CIRR val

- **Người chạy:** Bảo trên Kaggle; Codex đọc artifact và kiểm tra nhanh theo `log-experiment`.
- **Câu hỏi:** tăng pool50→100 có cải thiện chất lượng sau Qwen HF đủ để đánh đổi chi phí rerank?
- **Run:** `bge_depth_rtx6000_20261211_015626_844910`, bắt đầu01:56:26UTC =08:56:26 giờ Việt Nam, ngày11/12.
- **Artifact gốc:** `kaggle_results/bge_depth_rtx6000_20261211_015626_844910_results.zip`, **20.086.807byte**, SHA256 `c26ec57246843bbc4cce74a9a6b64306e309f737192ec04fcb3daae59890ec3d`. Giữ nguyên ZIP.
- **Commit:** Kaggle không có Git metadata (`git_commit:null`); không gán local HEAD/dirty state cho run. Cả46source snapshot khớp checksum và bundle v4 đã chuẩn bị. SHA256 component manifest `275cd0c760187f38f5ccab05019a6e6b72c77028129846722cde806b1034f2ee`.
- **Khác biệt workspace:** `pipeline_lab/run.py` hiện có thêm guard `require_exact_public_models`; các45source còn lại khớp snapshot. Config run không bật option này. Không sửa/revert source mới hơn và không coi current source hoàn toàn trùng run.
- **Config:** `configs/kaggle/bge_depth_rtx6000.yaml`, runtime snapshot `results/suite.yaml`; config SHA256 `d4d6ba4d26ce9f4e65a4d54d39e656afa39cfef511554916897b5e6690767600`. Seed419, query_limit0/require_full_val, BF16, gallerybatch128, Top100 dùng chung scores cho BGE50. Output50, alpha chính0,68; alpha0 đối chứng stage1, không sweep. Không Clipstral/head/gate/train/clone penalty; caption trực tiếp.
- **Dữ liệu:** **4181query/toàn2297ảnh CIRR val**; dataset hash trong selection/config `cc8bc9c9ba8a12a1d4765964408b37d48ee8370d3d93ae37912af4529aa316f6`. Không PinPoint. Review này không hash lại toàn bộ dữ liệu local.
- **Phần cứng:** RTX PRO6000 Blackwell Server Edition94,97GiB,48logicalCPU, Linux6.18.55+, Python3.13.16; Torch2.11.0+cu130, Transformers5.26.0, NumPy2.2.6/Pillow11.3.0/HFHub2.6.0, qwen-vl-utils0.0.14/av16.0.1/requests2.34.2. OMP/MKL/OpenBLAS8threads. InternetOFF theo notebook/tài khoản.
- **Mode:** complete/full_val true, fallback false, `valid_for_submission:false` vì validation experiment; automatic_promotion false. Không export/nộp Codabench.

## Cách chạy và ngân sách

Notebook `kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb`, chọn bge-depth,
QUERY_LIMIT0, RTX6000 OFF Internet. Runtime gọi `scripts/benchmark_candidate_pools.py`
với config đóng băng/data/output riêng. Không có shell transcript chứa argv nguyên văn;
không trình bày lệnh tái dựng như bằng chứng đã chạy đúng từng ký tự.

BGE `BAAI/BGE-VL-large` @`40fb48217f521df22a2a5bf15edd52ed1146ef05`, MIT,
427.616.513param; Qwen `Qwen/Qwen3-VL-Reranker-2B`
@`4bd860ac4f15ad1897a214615cccc700f8f71818`, Apache-2.0,2.127.532.032param.
Tổng **2.555.148.545 exact_pytorch**, gồm BGE indexing đã unload, compliant dưới4B.
Alpha0 chỉ cần BGE427.616.513param; shared job thực tế đã chấm Qwen để replay alpha0,68.

## Kiểm tra nhanh artifact

CRC ZIP, config/source hashes và score_cache_receipt đều PASS. Cả46file source khớp
bundle `outputs/next_kaggle_prepare_20261211_083749_984/bge_depth_v4/cirr_code.zip`.
Query selection đủ4181ID duy nhất, corpus_count2297. Shared cache đủ4181row ×100ID
duy nhất, probabilities finite trong[0,1]; tổng pairs/batch/throughput nhất quán.
Cả4replay có đúng query order, mỗi output50ID duy nhất; metric report khớp replay,
trung bình từng mAP/Recall array trong per-query NPZ khớp metric đã làm tròn.
Predictions alpha0 của BGE50/BGE100 giống nhau. Không thấy traceback/ERROR trong log;
report không có OOM/fallback.

Bằng chứng máy đọc: `outputs/bge_depth_20261211_review/quick_review.json`.
**Phạm vi giới hạn:** chỉ kiểm nhanh dữ liệu trong artifact; chưa tái tính toàn bộ metric
từ qrels local, tái dựng ranking từ rawscore, hash lại full dataset hoặc chạy lại
2000bootstrap. Metric/CI dưới đây lấy từ run, không gán là đã tái chấm độc lập.
Không neural forward/training, không chạy lại test hay script kiểm chứng dài.

## Kết quả fullval

Thang0..1; hai dòng alpha0 giống nhau nên gộp làm đối chứng stage1.

| Phương pháp | mAP@10 | R@10 | R@50 | Overall | NegR@10 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE native, alpha0 | 0,55658 | 0,82444 | 0,95216 | 0,60224 | **0,26417** |
| BGE50 + Qwen, alpha0,68 | 0,65125 | 0,88615 | 0,95216 | 0,68859 | 0,30471 |
| BGE100 + Qwen, alpha0,68 | **0,65721** | **0,89357** | **0,96723** | **0,69509** | 0,31302 |

| Metric/phương pháp | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP native | 0,42837 | 0,54418 | 0,55658 | 0,56239 | 0,56347 |
| mAP BGE50+Qwen | 0,53145 | 0,64137 | 0,65125 | 0,65471 | 0,65512 |
| mAP BGE100+Qwen | **0,53671** | **0,64697** | **0,65721** | **0,66064** | **0,66125** |
| Recall native | 0,42837 | 0,73332 | 0,82444 | 0,91461 | 0,95216 |
| Recall BGE50+Qwen | 0,53145 | 0,81416 | 0,88615 | 0,93853 | 0,95216 |
| Recall BGE100+Qwen | **0,53671** | **0,81942** | **0,89357** | **0,94642** | **0,96723** |

BGE100−BGE50 trong cùng run: mAP@10 **+0,00596 =+0,596điểm phần trăm**,
R@10 +0,00742, R@50 +0,01507; Overall unrounded **+0,006502586 ≈+0,650điểm phần trăm**.
AP@10 tốt hơn280query, kém153, bằng3748 theo per-query arrays. Ví dụ query14731
AP@10 tăng0→0,125; query13836 giảm0,1→0. Đây là ví dụ từ output đã lưu, không sửa query.

Pool50 chứa target ở3981/4181query, pool100 ở4080/4181: thêm99query có cơ hội tìm đúng.
Sau rerank/output50, BGE100 có target ở4044query, hơn BGE50 **63query**; vẫn36query có
target trong pool100 nhưng chưa lên output50. Pool recall0,975843 khác final Recall@50
0,96723. NegRecall tăng0,30471→0,31302, tức nhiều distractor protocol lọt top10 hơn.
Không có dữ liệu paired paraphrase để đo Ling.Sens.

## Độ bất định và giới hạn diễn giải

Report dùng2000paired bootstrap theo67connected image groups, seed419:

| So sánh | ΔOverall | CI95% theo nhóm |
| --- | ---: | ---: |
| BGE100−BGE50, alpha0 | 0 | [0; 0] |
| BGE100−BGE50, alpha0,68 | +0,006503 | **[−0,002398; +0,007775]** |

CI alpha0,68 chứa0; run kết luận `no_consistent_improvement_demonstrated`.
Điểm trung bình cao hơn là tín hiệu có triển vọng, chưa chứng minh cải thiện ổn định
theo nhóm hoặc generalization trên PinPoint. Không diễn giải CI chứa0 thành bằng chứng
hai phương pháp tương đương. Val đã được xem và chỉ có một run; bootstrap không xóa
thiên lệch chọn mô hình hoặc đo biến thiên giữa các lần inference.

Minmax prior tính riêng trong từng pool; đây là thay candidate depth kèm thay khoảng
chuẩn hóa prior, chưa cô lập ảnh hưởng calibration. BGE50 của run này đạt0,65125mAP@10,
khác baseline fullval cũ0,64888 dù stage1 metric giống nhau; chưa khoanh nguyên nhân
chênh lệch rerank giữa các run. Batch mixing/order khi chấm pool100 khác run50 riêng;
không quy toàn bộ chênh lệch so baseline cũ cho tăng pool. So chính là hai arm trong run này.

## Hiệu năng đo được

| Mục | Giá trị |
| --- | ---: |
| Cặp shared thực chấm, không tính warmup/probe | **418.100** |
| Cặp nếu chạy hai arm riêng | 627.150 |
| Cặp lặp tránh được | **209.050 =33,33%** |
| Batch/OOM | **817 =816×512+308 /0OOM** |
| Rerank inference wall | **15.051,204s =4giờ10phút51,2giây** |
| Throughput rerank | **27,779cặp/s** |
| Peak tensor allocated inference | **51.379,02MiB =50,175GiB** |
| Peak CPU RSS lấy mẫu | 10.608,24MiB |
| Reserved cao nhất /free thấp nhất lấy mẫu | 83,367GiB /10,949GiB |
| Calibration riêng | 57,457s,6probe16..512, chọn512; không OOM |
| Gallery encode/indexing offline | **4,228s** |
| Stage1 query mean/P95 | 11,145 /19,936ms |
| Rerank query completion span mean/P95 | 21,876 /38,469s |

Full BGE100 cần gấp đôi số cặp so BGE50; shared job chỉ tiết kiệm so chạy cả hai arm
riêng. Không coi4giờ11phút là thời gian đo riêng BGE50 hoặc toàn notebook. Load,
install/checksum/warmup/calibration/indexing tách inference. Completion span mixed-batch
không phải latency serial online; reserved/free lấy mẫu không là continuous peak/min.
Allocated50,175GiB khác VRAM reserved83,367GiB; chưa có GPUutilization/kernel/preprocess
timeline để kết luận bottleneck, memory leak hoặc tối ưu hết GPU96GB.

## Kết luận và bước tiếp theo

Đã có đối chứng BGE50/100 fullval GPU thật. BGE100 tăng điểm trung bình và final recall,
đổi lại rerank budget gấp đôi, NegRecall xấu hơn và CI của delta vẫn chứa0. BGE50 là
phương án tiết kiệm hơn; BGE100 là ứng viên chất lượng để cân nhắc khi đủ ngân sách.
Chưa tự đổi default/pipeline nộp hoặc promote output. Kết quả không phải ensemble Clipstral,
không phải điểm Codabench/PinPoint. Tiếp tục đối chiếu với workflow hiện hành sau khi có
kết quả thực, không tự khởi chạy sweep hay ép quay lại T4 residual đã chuyển thành lịch sử.
