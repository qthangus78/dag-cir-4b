# 2026-12-11 — BGE native và residual DAG, ba seed trên T4x2

- **Người chạy:** Bảo trên Kaggle; Codex kiểm artifact và tính lại kết quả theo `log-experiment`.
- **Câu hỏi:** khởi tạo head đúng native có tránh suy giảm của student cũ? Regularization về native có giúp so cùng residual head không regularization?
- **Run:** `native_residual_t4x2_20261210_181555_492501`, bắt đầu 10/12 18:15:55 UTC, tức 11/12 01:15:55 giờ Việt Nam.
- **Artifact gốc:** `kaggle_results/native_residual_t4x2_20261210_181555_492501_results.zip`, 278.614.737byte; SHA256 `55b95fe9a2abf6cc7e2828df19fc4a228bf14fb2f0fafdf4af1061daf001b123`. Giữ nguyên ZIP và cả6checkpoint.
- **Commit:** không có bằng chứng Git commit/dirty state lúc chạy; TODO chỉ bổ sung nếu có metadata gốc. Không suy từ local HEAD. Cả42file source snapshot khớp SHA256 và source workspace lúc kiểm chứng. Config/protocol/cache có trong ZIP.
- **Config:** `configs/kaggle/native_residual_t4x2.yaml`; frozen BGE FP16 → featurecache FP32 → head FP32; seeds42/43/44, batch256,8epoch cuối cố định,176optimizersteps/run; AdamW lr0,0002/weightdecay0,01, temperature0,05, residualscale0,25, hidden1024/dropout0; λ0 so λ1. QueryNormalizer như student lịch sử. Không chọn epoch/seed tốt nhất.
- **Dữ liệu:** CIRR train sau reservation/loại overlap còn **3416ảnh/5432query**; fullval **2297ảnh/4181query**. Reservation5115ảnh/7833query; loại14component train có byte ảnh trùng val. Hash fullval `cc8bc9c9ba8a12a1d4765964408b37d48ee8370d3d93ae37912af4529aa316f6`. Không PinPoint/teacher/nhãn mới.
- **Phần cứng:** **2×TeslaT4**, mỗiGPU14,562GiB, CPU4logicalcores, Linux6.18.55+, Python3.13.16; Torch2.11.0+cu130/torchvision0.26.0+cu130, Transformers5.26.0, accelerate1.16.0, NumPy2.2.6, Pillow11.3.0, HFHub2.6.0. InternetON cho bootstrap/download; model chạy local.
- **Mode:** `complete:true`, `fallback_mode:false`, `valid_for_submission:false` vì experimental stage1, không reranker/submission; `checkpoint_promoted:false`.

## Cách chạy và ngân sách

Notebook `kaggle/t4x2_online/cirr_native_residual_dag.ipynb`, T4x2/InternetON, Run All. Runtime gọi `scripts/run_native_residual_ablation.py` với config đóng băng, đường dẫn CIRR, BGE snapshot và output riêng; argv nguyên văn không được lưu thành shell transcript.

GPU0 cache train/GPU1 cache val song song; hai worker kết thúc để unload BGE. Sau đó GPU0 train residual λ0, GPU1 train residual λ1, mỗi GPU ba seed tuần tự. Cùng init/shuffle/steps/cache; khác trọng số regularization. Val dùng kiểm identity không nhãn và đánh giá cuối, không vào loss.

BGE `BAAI/BGE-VL-large` @`40fb48217f521df22a2a5bf15edd52ed1146ef05`, MIT, **427.616.513** tham số. Head `Native-Residual-DAG-v1`, MIT, **11.019.776** (DAG10.429.952 + zero-projection589.824). Tổng stage1 **438.636.289 exact_pytorch**, compliant dưới4B. Không tính reranker vì chưa có reranker trong phép thử này.

## Kiểm tính toàn vẹn và training

CRC ZIP/source/checksum PASS. Tái dựng partition từ metadata và hash byte ảnh local, khớp protocol/reservation/exclusion. Featurecache train/val có shape đúng, finite, metadata/qrels/hashes khớp. Native prediction của hai GPU giống nhau.

Tính lại metric từ prediction native và cả6run trên4181query, đối chiếu per-query NPZ và3paired group bootstrap: khớp hoàn toàn. Mỗi output50ID duy nhất, trong gallery và loại reference. Sáu identity check train/val đều có **maximum_absolute_error=0,0**; paired init hash khớp. Mỗi run176steps/8epoch đúng protocol.

Kiểm6file `.pt` bằng `torch.load(weights_only=True,map_location='cpu')`, chỉ đọc tensor/metadata: đúng format/arm/seed/epoch/config/protocol hash, mỗi head11.019.776tham số finite, final state hash khớp report và khác init, projection norm khác0. Không khởi tạo model pretrained hay chạy neural forward trong review. Không promote một seed.

Không lỗi model/OOM/fallback; CUDA preflight hai GPU đều PASS. `logs/download_install/console.log` có cảnh báo resolver/conflict của các package nền Kaggle (bigframes/Colab/gradio/moviepy...), downloader vẫn cài thành công; môi trường model overlay qua preflight. Không mô tả toàn bộ log là không có cảnh báo.

Bằng chứng kiểm máy: `outputs/two_session_review_20261211/verification.json`, `verify.py` và `verification.log`. Không sửa artifact gốc; không chạy lại training/inference hoặc test suite vì không sửa code thực thi.

## Kết quả fullval stage1

Thang0..1; dòng head là **trung bình metric ba seed**, không phải ensemble prediction của ba head.

| Phương pháp | mAP@10 | R@10 | R@50 | Overall | NegR@10 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen BGE native | 0,55498 | 0,82707 | 0,95073 | 0,60043 | **0,26341** |
| Residual DAG λ0, mean3seed | 0,55758 | 0,83050 | 0,95719 | 0,60330 | 0,29625 |
| Residual DAG λ1, mean3seed | **0,56101** | **0,83369** | **0,95838** | **0,60673** | 0,29714 |

| Nhánh / seed | mAP@10 | R@10 | R@50 | Overall |
| --- | ---: | ---: | ---: | ---: |
| λ0 /42 | 0,55691 | 0,83114 | 0,95767 | 0,60278 |
| λ0 /43 | 0,55833 | 0,82994 | 0,95743 | 0,60398 |
| λ0 /44 | 0,55750 | 0,83042 | 0,95647 | 0,60314 |
| λ1 /42 | 0,55977 | 0,83425 | 0,95838 | 0,60541 |
| λ1 /43 | 0,56135 | 0,83425 | 0,95814 | 0,60696 |
| λ1 /44 | 0,56191 | 0,83258 | 0,95862 | 0,60781 |

Các K còn lại:

| Phương pháp / metric | @1 | @5 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: |
| Native mAP | 0,42502 | 0,54232 | 0,56055 | 0,56163 |
| λ0 mean mAP | 0,42805 | 0,54473 | 0,56296 | 0,56422 |
| λ1 mean mAP | 0,43131 | 0,54859 | 0,56628 | 0,56755 |
| Native Recall | 0,42502 | 0,73332 | 0,91390 | 0,95073 |
| λ0 mean Recall | 0,42805 | 0,73603 | 0,91350 | 0,95719 |
| λ1 mean Recall | 0,43131 | 0,74177 | 0,91485 | 0,95838 |

Regularized tăng Overall khoảng **0,630điểm phần trăm so native**, khoảng0,343điểm phần trăm so λ0; cùng chiều ở cả3seed. Tuy nhiên NegRecall@10 tăng, nghĩa là nhiều distractor của protocol lọt top10 hơn; chưa giải quyết hard negatives. Không có bộ paired paraphrase để đo Ling.Sens.

## Độ bất định, loss và ví dụ

Paired bootstrap2000mẫu theo67connected image groups, seed419, giữ pairing giữa hai nhánh:

| So sánh | ΔOverall theo metric gộp seed | CI95% theo nhóm |
| --- | ---: | ---: |
| λ0 − native | +0,002868 | [−0,004262; +0,019177] |
| λ1 − native | +0,006296 | [−0,002231; +0,020224] |
| λ1 − λ0 | +0,003429 | [−0,001316; +0,004554] |

**Cả ba CI chứa0**, report kết luận `no_consistent_improvement_demonstrated`. Đây là tín hiệu có triển vọng, chưa là bằng chứng cải thiện thống kê hay generalization trên private test. CI resample nhóm dữ liệu, không bao trùm đầy đủ biến thiên seed. Delta của comparison tính từ per-query metrics gộp seed; có sai khác rất nhỏ với trừ các Overall đã làm tròn/trung bình do công thức phi tuyến.

Retrieval loss λ0 giảm khoảng3,52→2,78 qua8epoch. Objective λ1 giảm khoảng3,53→2,82; native drift train epoch8 giảm từ khoảng0,0534 ở λ0 xuống0,0406 ở λ1. Regularization thực sự hạn chế drift nhưng không tự chứng minh tăng chất lượng test.

Ví dụ seed42, targetrank native→λ1: query12081 “Two animals that are of a different species from the first one, and no human appearing” rank8→3; query12100 “show the animal standing on dirt” rank6→13. Chỉ đối chiếu tự động prediction đã lưu, không sửa tay.

## Hiệu năng và phạm vi đo

| Mục | Giá trị |
| --- | ---: |
| Encode train gallery / text | 47,862s /3,489s |
| Encode val gallery / text | 34,100s /4,327s |
| Train head8epoch, mỗi seed | **2,620–2,843s** |
| Peak allocated train head | **0,448–0,451GiB** |
| Evaluation cached head | khoảng0,28ms/query amortized batch |
| Online end-to-end mean/P95 | **Chưa đo** |

Cache train và val chạy song song; không cộng bốn số encoding thành walltime notebook. Train head/evaluation chỉ gồm head và feature/tensor/mask cache đã resident; backbone đã unload. **2,6–2,8s và0,45GiB không phải train toàn BGE, không phải VRAM/latency production pipeline.** Backbone encoding/install/download/hash/load đo riêng; chưa có profiler đủ để kết luận GPUutilization/bottleneck toàn phiên. Ngân sách tham số vẫn tính BGE dù đã unload.

## Nhận xét và bước tiếp theo

Hai residual arm đều tránh mức suy giảm dưới native của student lịch sử trong chính run này; λ1 tốt hơn λ0 cả3seed. Không so nhân quả với số baseline cũ khác precision/caption normalization. Không so trực tiếp stage1 này với BGE+Qwen fullval mAP@10=0,64888/Overall0,68631: đó là pipeline hai tầng khác.

Ưu tiên tiếp theo là **đối chứng native+Qwen với regularized residual+Qwen**, giữ candidate budget, precision, query normalization, prompt/fusion và paired seeds; kiểm liệu target bổ sung có được reranker đưa lên đầu và tác động NegRecall. Cần tích hợp/rà luật riêng trước run; kết quả đó **chưa có**. Giữ cả3seed/epoch cuối, không lấy seed44 làm default chỉ vì điểm cao nhất. Không train lại, promote, đổi default hoặc nộp trong lượt review.
