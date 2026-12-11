# Review NewIdeas.md và pipeline bổ sung

Ngày11/12/2026. Nguồn đề xuất: `NewIdeas.md` ở gốc repo, giữ nguyên bản người dùng.
Đây là review/chọn thí nghiệm và triển khai code, **chưa có lượt chạy GPU mới**.

## Đánh giá ba kiến trúc

| Ý tưởng | Đánh giá theo workspace hiện tại | Quyết định |
| --- | --- | --- |
| Bi-encoder + VLM reranker | Đã có BGE native + Qwen3-VL-Reranker-2B fullval: mAP@10=0,64888, Overall0,68631; tổng2.555.148.545param | Giữ baseline và chuyên biệt hóa đối chứng/pool/fusion; chưa thay bằng generative VLM |
| MLLM embedder + BGE, không rerank | Là đối chứng tốc độ/chất lượng có ích, nhưng không có bằng chứng thắng trong repo; không mặc định hỗ trợ nhiều ảnh | Đưa GME retrieval-only vào hàng chờ nghiên cứu, chưa có adapter/notebook chạy |
| Query rewriter + dual path | Có thể hữu ích cho câu hỏi/điều kiện, nhưng có thêm lỗi sinh caption và chi phí; spike0,8B trước đã thất bại trên demo | Hoãn sau các phép so dùng model/cache đang có; không dùng Qwen2.5-VL-3B + BGE vì vượt cap |

Bảng3 của đề được chép tại `docs/requirements.md` có các số0,178→0,236 và0,290
được dẫn trong đề xuất. Đây là bằng chứng kiến trúc tham khảo; không là điểm đội mình,
không chứng minh bất kỳ reranker/LoRA mới nào sẽ thắng. Baseline hiện tại đã là model
chuyên rerank, nên thay bằng model sinh văn bản nhỏ hơn tên gọi chưa đủ lý do.

Hạn Codabench **23/12/2026** trong đề xuất khớp requirements§10; **31/12** là hạn báo cáo/source.
Trọng số70% thuộc tổng ba cutoff@1/@5/@10 (0,30+0,20+0,20), không riêng mAP@10.
Giữ Overall theo metric repo để đánh giá, không tự sửa công thức thi.

## Kiểm số tham số và khả năng model

Đã đọc model card và API metadata HF, **không tải weights/nạp model**.
Các số của model mới là safetensors metadata, chưa phải audit runtime `exact_pytorch`.

| Model/nhánh trong đề xuất | Kết quả kiểm | Hệ quả |
| --- | --- | --- |
| Qwen2.5-VL-3B-Instruct | Metadata3.754.622.976param, revision66285546d2b821cf421d4f5eb2576359d3770cd3 | Cộng BGE427.616.513 thành **4.182.239.489**, vượt4B; loại pipeline1/3 dùng tổ hợp này |
| InternVL2_5-2B | Metadata2.205.754.368param, revision573169ee54df216786bb9a189e9a32a060a008cf | Cộng BGE≈2,633B có thể vừa; vẫn cần adapter/prompt/license audit và đối chứng GPU; chưa triển khai |
| GME-Qwen2-VL-2B | Metadata2.208.985.600param, revision9cfa6413f704a7c1cf5064d240748e10c876b286 | GME+BGE **2.636.602.113** có thể vừa; GME+Qwen reranker **4.336.517.632** vượt cap |
| MagicLens/VLM2Vec theo tên trong đề xuất | Chưa khóa repo/revision/API/license | Không đưa vào config chạy bằng ước lượng tên model |

Nguồn: [Qwen card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct),
[Qwen metadata](https://huggingface.co/api/models/Qwen/Qwen2.5-VL-3B-Instruct),
[InternVL card](https://huggingface.co/OpenGVLab/InternVL2_5-2B),
[GME card](https://huggingface.co/Alibaba-NLP/gme-Qwen2-VL-2B-Instruct).
Snapshot metadata nhỏ lưu ở `outputs/new_ideas_20261211/model_metadata.json`.

GME card có giới hạn **single-image** trong training/evaluation hiện được mô tả, phần
multi-image được nêu là hướng mở rộng. Không lấy khả năng Qwen nền để tuyên bố GME
đã được chứng minh cho multi-reference. Card cũng có mục redistribution/use cần rà
cùng LICENSE trước tích hợp; API metadata không thay bước xác minh license.
Không gọi cloud embedding API thay model local.

LoRA merge giữ kiến trúc base, không giảm base3,755B thành3B. Quantization cũng
không giảm số tham số. Tính cả neural encoder dùng indexing của pipeline cuối.

## Pipeline đã bổ sung, chạy được qua nhánh pilot mới

Config: `configs/kaggle/candidate_pools_rtx6000.yaml`.
Runner: `scripts/benchmark_candidate_pools.py`.
Trong notebook RTX6000 hiện có, chọn `EXPERIMENT = 'candidate-pools'`.

| Arm | Candidate pool | Neural params khi α>0 | Câu hỏi |
| --- | --- | ---: | --- |
| BGE50 | BGE Top50 | 2.555.148.545 | Đối chứng baseline pool nhỏ |
| RRF50 | RRF(BGE50,Clipstral50), cắt50 | 3.796.768.770 | Đối chứng ensemble cùng budget50 |
| BGE100 | BGE Top100 | 2.555.148.545 | Tăng pool của riêng BGE có cứu target không? |
| Union100 | Toàn union BGE50 và Clipstral50, loại trùng;50..100ảnh | 3.796.768.770 | Thêm retriever có ích ở budget tối đa100 không? |

Union dùng thứ tự/prior RRF nhưng **không cắt lại50** trước rerank. Đếm candidate
thực tế; union có thể ít hơn100 vì trùng. RRF và cosine khác phân phối: chưa xem
chênh lệch fusion như chỉ khác recall. So50với50 trước, rồi100với tối đa100;
không quy lợi ích tăng compute cho encoder.

HF chấm mỗi cặp `(query_id,candidate_id)` một lần trong pha inference đo, dùng chung
cho mọi arm; không dedup ảnh qua các query khác nhau. Warmup/calibration là chi phí
riêng, vẫn có forward thử lặp. Tối đa150cặp/query cho toàn nhóm arm thay vì tối đa300
nếu chạy riêng cả bốn. Không coi tổng này là budget inference của một pipeline nộp.

Từ cache đó replay α **0/0,5/0,68/1** trên CPU, tạo16bản kết quả. α0 là stage1-only,
α1 là Qwen-only; giữ α0,68 làm đối chứng đã khóa. Không dùng nhãn để chọn batch,
candidate hoặc score; nhãn chỉ tính metric. Không tự chọn winner/promote. Đây là
tuning trên CIRR val đã xem, không dùng PinPoint và không gọi là test mới độc lập.
Audit từng bản α0 chỉ tính backbone tạo pool và ghi0rerank-pairs nếu chạy riêng;
audit toàn job vẫn tính cả Qwen đã chạy để tạo cache cho các bản α>0.

Metrics output cắt tối đa50ID; `recall_at_entire_pool` tách riêng để thấy target ngoài
Top50 được cứu. Pair count, indexing, warmup/calibration và shared wall time được
ghi riêng; không sao chép wall shared cache làm latency độc lập của từng arm.

Mặc định pilot128query/full2297gallery. `POOL_QUERY_LIMIT=0` cho fullval ở run mới sau
review pilot. Code Dataset cần **v3**; giữ4Dataset data/deps/runtime/Clipstral cũ.
Không tăng số notebook; T4x2 vẫn làm residual DAG, không lặp công việc RTX6000.

## Data engineering: phần đáng giữ và phần phải hoãn

- Teacher lớn xử lý CIRR train offline được miễn cap theo ADR0007, nhưng thí nghiệm
  teacher→student đã hoàn tất: deltaOverall+0,001718 và CI chứa0; cả hai student dưới
  native. Không tự mở full labeling hoặc coi1111pseudo-positive là nhãn sạch.
- Hard-negative mining có ích nếu có xác minh điều kiện; ảnh ngoài target không
  mặc nhiên là semantic negative. Giữ unknown/ambiguous và không nới parser theo nhãn.
- Paraphrase phải giữ target/điều kiện. Thêm câu hỏi có thể giữ nghĩa; thêm phủ định
  hoặc thay "có sọc" bằng "không sọc" thường đổi nghĩa, không dùng cùng qrels tự động.
- Multi-reference augmentation cần target thỏa đồng thời vai trò từng ảnh; ghép hai
  ảnh cùng danh mục hoặc random distractor chưa đủ làm ground truth hợp lệ.
- FashionIQ/ABO/LAION chưa được thêm vào data/training. Cần license/phạm vi ảnh và
  khai báo DR-04, kiểm overlap, protocol cùng dữ liệu đối chứng trước khi download/use.

## Thứ tự chạy đề xuất

1. RTX6000: pilot candidate-pools128query, review cache/accounting/quality, rồi mới
   fullval nếu pool hoặc fusion có tín hiệu. Không cần train model mới cho nhánh này.
2. T4x2: giữ residual DAG3seed đã chuẩn bị; không thay nhiệm vụ giữa một run đang chạy.
3. Sau hai kết quả trên mới chọn giữa reranker fine-tune trên train và GME retrieval-only.
   Chưa có notebook/adapter/weights offline cho hai hướng đó; chưa hứa tăng chất lượng.

Hai notebook mới và bundlev3 chỉ có test CPU/mô phỏng; chưa có kết quả GPU mới.
Giữ ZIP/config/rawscores gốc để review, không export Codabench từ các thí nghiệm này.
