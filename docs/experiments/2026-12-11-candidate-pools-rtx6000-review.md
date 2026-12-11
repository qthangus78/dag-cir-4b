# 2026-12-11 — Pilot candidate pools trên RTX PRO6000, Qwen HF dùng chung cache

- **Người chạy:** Bảo trên Kaggle; Codex kiểm artifact và tính lại kết quả theo `log-experiment`.
- **Câu hỏi:** Clipstral bổ sung candidate có cải thiện xếp hạng sau Qwen? BGE100 có đáng tăng chi phí so với BGE50?
- **Run:** `ensemble_offline_20261210_182953_456473`, bắt đầu 10/12 18:29:53 UTC, tức 11/12 01:29:53 giờ Việt Nam.
- **Artifact gốc:** `kaggle_results/ensemble_offline_20261210_182953_456473_results.zip`, 1.243.208 byte; SHA256 `f4bc8508374dbf7fac35429142d4eccdc259c5d48d30167b400b55096c48080b`. Giữ nguyên ZIP, không chạy source bên trong.
- **Commit:** Git metadata không có trên Kaggle (`git_commit:null`). Không gán local HEAD cho run. Cả 46 file source snapshot khớp hash và source workspace tại lúc kiểm chứng; config SHA256 `01fd5a479cb104f4385a3d9801d401b15ae0e67e9bf42e444dd86f8e29871369`.
- **Config:** `configs/kaggle/candidate_pools_rtx6000.yaml`, bản runtime đã resolve đường dẫn trong `results/suite.yaml`; BF16, seed419, query limit128, output50, RRF k60, Clipstral text weight0,5. Fusion α chính0,68; replay thêm0/0,5/1. Không head/train/gate/clone penalty; caption trực tiếp.
- **Dữ liệu:** **128 query / toàn2297 ảnh CIRR val**, không phải full4181query. Hash fullval `cc8bc9c9ba8a12a1d4765964408b37d48ee8370d3d93ae37912af4529aa316f6`; selection được tái tạo đúng theo seed. Không PinPoint.
- **Phần cứng:** NVIDIA RTX PRO6000 Blackwell Server Edition94,9705GiB, Linux6.18.55+, 48logicalCPU, Python3.13.16. Torch2.11.0+cu130, torchvision0.26.0+cu130, Transformers5.26.0, NumPy2.2.6, Pillow11.3.0, HFHub2.6.0, qwen-vl-utils0.0.14, av16.0.1. OMP/MKL/OpenBLAS8threads. InternetOFF.
- **Mode:** `complete:true`, `fallback_mode:false`, `valid_for_submission:false` vì validation experiment; `automatic_promotion:false`. Không tạo output Codabench.

## Cách chạy và model

Notebook `kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb`, chọn `EXPERIMENT='candidate-pools'`, `POOL_QUERY_LIMIT=128`, Run All. Runner gọi `scripts/benchmark_candidate_pools.py` với config đóng băng, CIRR Input và thư mục results riêng. ZIP không lưu nguyên dòng argv shell; không coi lệnh tái dựng là terminal transcript.

| Model | Revision | License | Tham số exact_pytorch |
| --- | --- | --- | ---: |
| BAAI/BGE-VL-large | `40fb48217f521df22a2a5bf15edd52ed1146ef05` | MIT | 427.616.513 |
| mistralai/Mistral-Multimodal-Embed-1B | `bfdaf7bd6fd65a1c3c5cbb3cecf884ce153751ff` | Apache-2.0 | 1.241.620.225 |
| Qwen/Qwen3-VL-Reranker-2B | `4bd860ac4f15ad1897a214615cccc700f8f71818` | Apache-2.0 | 2.127.532.032 |

Shared job/ensemble **3.796.768.770**, BGE+Qwen **2.555.148.545**, đều dưới4B, tính cả model indexing đã unload. Replay α0 không cần Qwen trong phương pháp tương ứng, nhưng shared job thực tế đã dùng Qwen để chấm cache.

## Kiểm tính toàn vẹn

CRC hai lớp ZIP/receipt PASS; source/config/dataset/selection hashes PASS. Tái dựng bốn pool từ retrieval, kiểm15.408 cặp `(query,candidate)` duy nhất, probability và journal nhất quán, tái tính **toàn16 replay** từ rawscore, prediction và qrels local: khớp metrics/output. Mỗi output50ID duy nhất, trong gallery, không chứa reference. Không traceback, OOM hoặc fallback trong pha chạy model.

Bằng chứng kiểm máy: `outputs/two_session_review_20261211/verification.json`, script `verify.py` và `verification.log` cùng thư mục. Lượt review không neural forward/training; không thực thi Python lưu trong ZIP.

## Kết quả chính, α=0,68 đã khóa trước run

Thang0..1. Pool recall là tỷ lệ target có trong **toàn pool trước rerank**, khác Recall@50 của output cuối.

| Pool + Qwen HF | Candidate/query | Target trong pool | mAP@10 | R@10 | R@50 | Overall | NegR@10 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE50 | 50 | 114/128 =0,890625 | 0,61671 | 0,84375 | 0,89062 | 0,64862 | 0,30078 |
| BGE100 | 100 | 122/128 =0,953125 | **0,61785** | **0,84375** | 0,93750 | **0,65235** | 0,30664 |
| RRF50 | 50 | 119/128 =0,929688 | 0,58566 | 0,82031 | 0,92969 | 0,62653 | 0,33333 |
| Union100 | 56–99, mean78,484 | 124/128 =0,968750 | 0,58539 | 0,82031 | **0,96094** | 0,62580 | 0,33333 |

BGE100 tăng Overall khoảng **0,373 điểm phần trăm**, mAP@10 khoảng0,114điểm phần trăm so BGE50, với số cặp riêng tăng gấp đôi. AP@10 tốt hơn5query, kém9, bằng114. Chưa đủ bằng chứng tăng pool đáng chi phí.

Clipstral giúp tìm thêm target, nhưng fusion hiện tại làm xếp hạng đầu bảng thấp hơn: RRF50/Union100 Overall lần lượt giảm khoảng **2,209/2,281 điểm phần trăm** so BGE50. Với Union100, AP@10 tốt hơn15query, kém29, bằng84. Cosine và RRF có thang phân phối khác nhau; kết quả này đánh giá toàn pipeline, chưa cô lập nguyên nhân là encoder hay calibration/fusion.

## Replay alpha và độ bất định

| Pool | mAP@10 α0 | α0,5 | α0,68 | α1 |
| --- | ---: | ---: | ---: | ---: |
| BGE50 | 0,55831 | 0,59624 | **0,61671** | 0,55650 |
| BGE100 | 0,55831 | 0,61082 | **0,61785** | 0,56177 |
| RRF50 | 0,43939 | 0,55657 | **0,58566** | 0,56817 |
| Union100 | 0,43939 | 0,56151 | **0,58539** | 0,56850 |

α0,68 tốt nhất trong bốn giá trị đã xem của từng arm; α1 chỉ dùng Pyes không cứu được ensemble. Replay không cần GPU nhưng vẫn là xem/tune validation; không phải kiểm chứng trên tập độc lập.

Review tính thêm paired group bootstrap trên128query thuộc28connected image groups,2000mẫu, seed419, giữ α0,68. Đây là chẩn đoán bổ sung sau run, không có sẵn trong comparison gốc:

| So với BGE50 | ΔOverall | CI95% theo nhóm |
| --- | ---: | ---: |
| BGE100 | +0,003734 | [−0,037988; +0,010170] |
| RRF50 | −0,022084 | [−0,047927; +0,053962] |
| Union100 | −0,022814 | [−0,055416; +0,043291] |

Tất cả CI chứa0. Không khẳng định ưu thế ổn định hoặc suy hiệu quả private test. Val đã được xem trước; bootstrap không loại bỏ thiên lệch chọn mô hình.

Ví dụ tự động đối chiếu targetrank, chỉ để minh họa, không sửa query/ranking: query13836 “Dog stands in front of a person.” BGE50 rank10 → Union100 rank8; query14868 “Show the right side of the person with the striped shirt on.” rank1 →10. Không có đánh giá paraphrase/Ling.Sens. riêng.

## Hiệu năng đo được

| Mục | Giá trị |
| --- | ---: |
| Cặp nếu chạy bốn arm riêng | 35.646 |
| Cặp shared thực chấm, không tính warmup/probe | **15.408** |
| Cặp lặp tránh được | **20.238 ≈56,77%** |
| Batch / OOM | 31 =30×512+48 / **0** |
| Rerank inference wall | **532,393s ≈8phút52s** |
| Throughput rerank | **28,941cặp/s** |
| Peak tensor allocated inference | **50.359,98MiB =49,180GiB** |
| Peak CPU RSS lấy mẫu | 9.815,19MiB |
| Calibration tách riêng | 62,879s; chọn512 sau6probe16..512, không OOM |
| Gallery indexing BGE / Clipstral | **4,172s /31,594s**, offline riêng |
| Stage1 query mean/P95 BGE | 10,469 /17,371ms |
| Stage1 query mean/P95 Clipstral | 18,740 /44,101ms |
| Rerank completion span mean/P95 | 21,650 /37,429s |

Completion span của query nằm trong mixed batch không là latency online serial. Thông lượng/cost shared không phải chi phí phục vụ riêng từng arm. Peak allocated khác tổng VRAM; snapshot reserved cao nhất quan sát66,342GiB/free thấp nhất quan sát27,974GiB không là đo liên tục. Chưa có timeline GPUutilization/preprocess để kết luận bottleneck hoặc tối ưu hết GPU.

## Nhận xét và bước tiếp theo

Đã có chạy GPU thật cho candidate-pools pilot. Chưa có ensemble fullval mới. Không so trực tiếp điểm128query này với baseline BGE+Qwen full4181query mAP@10=0,64888/Overall0,68631; cũng không gán chênh lệch với pilot local cho riêng thuật toán khi batch/hardware khác.

Ưu tiên đối chứng **BGE50 với BGE100 trên fullval** nếu muốn xác nhận lợi ích tăng pool, giữ config/prompt/alpha và dùng shared cache. Chưa có lý do chạy ngay toàn bộ ensemble fullval; trước tiên cần một giả thuyết fusion rõ ràng, giới hạn sweep và kiểm theo nhóm. Không tự chạy thí nghiệm mới, đổi config, promote checkpoint hay tạo submission trong lượt review.
