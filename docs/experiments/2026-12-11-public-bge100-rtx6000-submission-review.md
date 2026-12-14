# 2026-12-11 — Public BGE100 + Qwen HF RTX6000, ZIP nộp đã qua preflight cục bộ

- **Người chạy:** Bảo trên Kaggle; Codex kiểm hai artifact gốc theo `log-experiment`/`prepare-submission`.
- **Câu hỏi:** public inference từ commit sạch có hoàn tất và xuất đúng ZIP? Probe lớn hơn có đáng dùng trên RTX96GB?
- **Run:** `public_bge100_rtx6000_20261211_084607_549702`, bắt đầu08:46:07UTC =15:46:07 giờ Việt Nam ngày11/12.
- **Results gốc:** `kaggle_results/public_bge100_rtx6000_20261211_084607_549702_results.zip`,25.953.230byte; SHA256 `da9066c4efa4afa34a9a351749f08e95e478de6cf2fd42ad80eed876d4530c81`.
- **Submission gốc:** `kaggle_results/public_bge100_rtx6000_20261211_084607_549702_bge100_qwen_submission.zip`,516.125byte; SHA256 **`d04d331a9d45c8dc7df7dd78aa39c598d41c0d4b8e31a93b452f48ff19f72b76`**. Hai file giữ nguyên byte.
- **Commit lúc chạy:** **`629404bdba0062e52af60609e6ac15ca381b7800`**, embedded origin `git_dirty:false`, mode submission. Kaggle không có Git checkout (`provenance.git_commit:null`); commit truy từ origin code Dataset đã đóng băng, không suy từ local HEAD. Source/hash phương pháp khớp artifact và workspace;48file provenance snapshot/58file embedded origin. AGENTS/handoff đang sửa ở workspace ngoài phương pháp không làm run gốc thành dirty; không revert chúng.
- **Config:** public profile bge100 + `configs/kaggle/public_bge100_rtx6000.yaml`; snapshot `suite.yaml` SHA256 `60436e06eb8f1c1852ac74d852fffb3dd62e69416b2785ac564b4f24565926c7`. Code component manifest SHA256 `34960bcc2a666ed2f03cdc2cab84052f9791bc85451644ebe0d59fc51f53b08e`.
- **Phương pháp:** BGE native Top100 → Qwen HF → 0,32minmax(cosine)+0,68Pyes → output50. BF16, seed419, raw instruction, pixel4096..262144, gallerybatch128. Không head/gate/train/teacher/clone penalty/Clipstral/PinPoint; đúng một method `bge100_bge100_qwen`.
- **Dữ liệu:** full **4181query/2297ảnh** từ official public-inputs.zip, ID public nguyên văn. Outer public package SHA256 `02c82c2a1987563af45570bd9077e92f2fbdb24cfe86dc8c267d6bac81558795`; decoded public ZIP SHA256 `d5f20202fc92ac4f84c6a1930373d410a25490eefa4b98c6c8211a1363d4e5b1`. Base64 bảo toàn ZIP qua Input Dataset, ảnh lấy CIRR Input có manifest. Chỉ nhãn CIRR val local sau inference để chẩn đoán.
- **Phần cứng:** NVIDIA RTX PRO6000 Blackwell Server Edition94,9705GiB,48logicalCPU, Linux6.18.55+, Python3.13.16; torch2.11.0+cu130/torchvision0.26.0+cu130, Transformers5.26.0, accelerate1.16.0, NumPy2.2.6/Pillow11.3.0/HFHub2.6.0, qwen-vl-utils0.0.14/av16.0.1/requests2.34.2; CPUthreads8. InternetOFF; CUDA/import preflight issues=[]/kernelPASS.
- **Mode:** complete/submission, **`valid_for_submission:true`, `fallback_mode:false`**; Codabench score **null**, chưa xác nhận đã upload.

## Cách chạy và ngân sách

Notebook/code READY_SUBMISSION từ `outputs/public_rtx_prepare_20261211_151617_337/upload/`,
RTX6000 OFF Internet,4Input code/CIRR/teacher-deps/cirr-runtime. Runtime gọi
`scripts/run_public_pretrained.py` với config/data/phase receipt/origin/output riêng.
Không có shell transcript argv nguyên văn; không coi lệnh tái dựng là terminal transcript.

BGE-VL-large @`40fb48217f521df22a2a5bf15edd52ed1146ef05`, MIT,427.616.513param;
Qwen3-VL-Reranker-2B @`4bd860ac4f15ad1897a214615cccc700f8f71818`, Apache-2.0,
2.127.532.032param. Tổng **2.555.148.545 exact_pytorch**, gồm backbone indexing đã unload,
dưới4B. Một Qwen worker trên GPU0 chấm toàn bộ pool; không có neural model khác.

## Preflight và tính toàn vẹn

- Results CRC/input receipt/source/config hashes PASS; source phương pháp nhất quán với commit/origin.
- ZIP submission ngoài khớp byte ZIP bên trong results và diagnostics/export SHA256.
- Chỉ **submission.csv** ở ZIP root, đúng header `input_id,image_ids`.
- Gọi lại **`scripts.check_retrieval_export.check_export`** với query/gallery lấy độc lập
  từ public CSV gốc: **PASS4181query,2.555.148.545audited parameters**.
- Đúng thứ tự CSV public, mỗi query **50ID unique**, tất cả thuộc gallery và không reference.
- Shared scores đủ4181×100cặp, probability finite trong[0,1], mapping khớp retrieval.
  Tái tính fusion/minmax/stable ranking từ rawscore khớp hoàn toàn output CSV.
- Tái chấm tất cả metric từ predictions với qrels CIRR local: khớp report. Trước chấm,
  kiểm metadata byte hashes và caption/reference từng query khớp public input. Không hash
  lại toàn bộ ảnh local trong review; ảnh Input đã được runtime kiểm trước inference.
- Không traceback/ERROR trong log. **Có1OOM ở calibration1024; inference0OOM**, không đổi phương pháp.

Rà artifact độc lập bởi compliance-auditor: PASS cục bộ, không thấy blocker trong phần đã kiểm.
Tái dùng bằng chứng **193testsPASS/10,300s** của source này từ
`outputs/public_rtx_prepare_20261211_151448_526/prepare.log`; không chạy lại fullsuite,
model hoặc bootstrap dài. Bằng chứng review: `outputs/public_bge100_rtx6000_20261211_review/review.json`.

Đã thử mở trang Codabench competition18798 nhưng công cụ web không truy cập được;
**chưa xác minh phase hiện đang mở hoặc điểm máy chủ**. Nhóm trưởng xác nhận đúng
Training–Public Test tương ứng CSV gốc trước upload. Chưa ghi một lần nộp vào submissions/log.md.

## Chất lượng local, không phải điểm Codabench

| Metric | @1 | @5 | @10 | @25 | @50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| mAP | 0,53743 | 0,64733 | **0,65708** | 0,66055 | 0,66112 |
| Recall | 0,53743 | 0,82205 | **0,89357** | 0,94762 | **0,96747** |

**Overall local0,69560**, NegRecall@10=0,31316 (thấp hơn tốt hơn),
mAP@10 khi lọc distractor0,69871. Ling.Sens. chưa đo vì không có paired paraphrase.
Labels đọc sau khi ranking/export cố định; không chọn alpha/query hoặc sửa prediction từ nhãn.

So lượt val BGE100 trước: mAP@10 0,65721→0,65708, Overall0,69509→0,69560.
Batch512→256 và thứ tự query theo ID public khác; chưa cô lập nguyên nhân khác biệt
floating-point. Không coi chênh lệch nhỏ này là cải thiện thống kê hoặc đổi phương pháp,
và không gọi local Overall0,69560 là điểm Codabench/PinPoint.

## Calibration96GB

Các size dùng cặp trải đều toàn public, không nhãn; một probe/size. OOM bị loại khỏi chọn batch.

| Batch | Probe(s) | Cặp/s hợp lệ | Peak allocated(GiB) | Reserved(GiB) | Free(GiB) | Kết quả |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 4,862 | 26,326 | 14,393 | 16,182 | 78,134 | Hợp lệ |
| **256** | **9,339** | **27,411** | **23,817** | **25,676** | **68,640** | **Chọn** |
| 512 | 19,804 | 25,853 | 44,348 | 51,012 | 43,304 | Hợp lệ |
| 768 | 28,635 | 26,821 | 64,996 | 76,643 | 17,673 | Hợp lệ |
| 1024 | 21,959 | **—** | 81,728 | 92,145 | 5,576 | **OOM, loại** |

Batch256 có throughput đo cao nhất trong policy86GiB/free6GiB. Field cặp/s của probe1024
trong JSON lấy size/time dù OOM, **không là throughput inference hợp lệ** và không dùng để chọn.
Calibration86,658s tách khỏi inference. Không ép dùng512/768 chỉ để tăng VRAM.
Mỗi probe dùng tập con/padding khác và chỉ đo một lần; chưa chứng minh batch256 tối ưu
tuyệt đối hoặc GPU đã bão hòa. Không cần chạy lại cả public chỉ để ép memory utilization.

## Hiệu năng inference/indexing

| Mục | Giá trị |
| --- | ---: |
| Unique rerank pairs | **418.100** |
| Batch | **1634 =1633×256+52** |
| OOM inference | **0** |
| Rerank inference wall | **14.886,911s =4giờ8phút6,9giây** |
| Throughput | **28,085cặp/s** |
| Peak tensor allocated inference | **28.222,82MiB =27,561GiB** |
| Peak CPU RSS lấy mẫu | 15.204,35MiB |
| Max reserved/min free lấy mẫu trong inference | 84,262GiB /10,054GiB |
| Rerank phase gồm load/warmup/calibration | 14.985,955s |
| Retrieval-through-export wall | **15.064,569s =4giờ11phút4,6giây** |
| Gallery indexing offline | **4,258s** |
| Stage1 mean/P95 | 11,167 /20,313ms/query |
| Rerank completion span mean/P95 | 12,525 /21,362s/query |

Không gọi retrieval-through-export là toàn thời gian notebook (bootstrap/install/hash/Input
trước đó tách riêng). Completion span mixed-query không là online serial latency.
Reserved/free lấy mẫu không là continuous extrema; allocated27,561GiB khác reserved84,262GiB.
1024OOM thuộc calibration, không gộp vào peakallocated inference hoặc giả là inferenceOOM.

Thông lượng28,085 so lượt val cũ27,779cặp/s chỉ hơn khoảng1,1%; khác workload/order/calibration,
không có repeated benchmark để khẳng định speedup. Lượt này chứng minh đã thử tăng batch
đúng policy và hoàn tất với size có throughput probe tốt nhất, không chứng minh tối ưu tuyệt đối.

## Kết luận và bước tiếp theo

**ZIP submission đã qua preflight cục bộ**, có thể bàn giao nhóm trưởng sau khi xác nhận
đúng phase đang mở. Nộp đúng file `_bge100_qwen_submission.zip` ở trên, không nộp ZIP tổng.
Giữ cả hai artifact, diagnostics và checksum. Không cần chạy lại job hoặc chỉnh ranking.
Sau khi người dùng xác nhận upload/nhận điểm, ghi lần nộp và điểm thật vào submissions/log.md;
không tự upload, không tự chọn thêm phương pháp hoặc coi local score là server score.
