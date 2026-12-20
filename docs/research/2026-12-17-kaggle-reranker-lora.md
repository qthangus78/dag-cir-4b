# Kế hoạch train Qwen3-VL-Reranker-2B trên Kaggle với một RTX PRO 6000

> **Bản lưu trước khi chạy v5.** Xem [kết quả v5](../experiments/2026-12-17-reranker-lora-7h.md) và [kế hoạch v6](2026-12-18-reranker-lora-v6.md) để lấy lịch mới, ngân sách GPU và cách chọn checkpoint.

**Mục tiêu** là hoàn thành một lần fine-tune trong dưới 9 giờ, kể cả chuẩn bị trên GPU, chấm validation và lưu kết quả. Chạy thẳng 3 epoch BCE, 45.000 lượt query, 220.636 cặp. Bước cập nhật đầu tiên được giữ lại. Chỉ train LoRA trên decoder của reranker. Giữ cố định retriever, top 50, instruction, cách trộn điểm và độ phân giải để so sánh với [baseline Shared Qwen](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md).

Tài liệu giữ kế hoạch trước khi triển khai. Các thời gian dưới đây là dự toán. Lịch lấy mẫu thực tế, cách tiếp tục phiên và số đo checkpoint V5 nằm trong nhật ký đã dẫn ở đầu trang.

## 1. Phân bổ thời gian

Tính từ lúc bắt đầu phiên GPU. Nếu tiếp tục trong cùng phiên thì giữ nguyên mốc bắt đầu. Chuẩn bị gói dữ liệu và wheel ngoại tuyến trước khi cấp GPU. Không dành thời gian cho pilot, tìm learning rate hay chạy nhánh loss thứ hai.

| Thời điểm đích | Việc cần xong | Đầu ra |
|---|---|---|
| 00:00–00:30 | Nạp checkpoint, kiểm tra manifest, chuẩn bị shortlist validation, bắt đầu cache ảnh | Phiên bản môi trường, top 50 cố định, dữ liệu sẵn sàng cho batch đầu |
| 00:30–02:20 | Epoch 1 | 73.561 cặp, step 938 |
| 02:20–02:37 | Chấm nhanh 821 query trên hai gallery | Điểm CIRR và các nhóm ngoài |
| 02:37–04:27 | Epoch 2 | 73.556 cặp, step 1.876 |
| 04:27–04:44 | Chấm nhanh 821 query | So sánh với epoch 1 |
| 04:44–06:34 | Epoch 3 | 73.519 cặp, step 2.814 |
| 06:34–06:51 | Chấm nhanh và chọn adapter | Một checkpoint ứng viên |
| 06:51–08:21 | Chấm CIRR val đầy đủ một lần | Điểm reranker và fusion, 4.181 query |
| 08:21–08:40 | Lưu, đọc lại adapter và đối chiếu kết quả | Gói có thể tiếp tục train, log và checksum |
| 08:40–09:00 | Dự phòng cho I/O hoặc tốc độ thấp hơn dự kiến | Đóng phiên an toàn trước giới hạn |

- Mục tiêu train **≥ 11,15 cặp/giây** tính cả nạp dữ liệu, forward, backward và optimizer. Với 12 cặp/s, ba epoch mất khoảng 5 giờ 06 phút. Với 10 cặp/s cần khoảng 6 giờ 08 phút. Tốc độ inference không dự báo trực tiếp tốc độ train.
- [Lần đo trước](../experiments/2026-12-12-cirr-shared-qwen-full-benchmark.md) mất trung bình 1,182 giây/query cho rerank và fusion trên CIRR val. 821 query tương đương khoảng 16,2 phút, 4.181 query khoảng 82,4 phút ở cùng tốc độ. MERIT có thêm ảnh nên có thể lâu hơn. Chi phí tạo index và cache tính riêng.
- Mỗi 25 optimizer step, ghi tốc độ trượt trên 100 step train gần nhất hoặc số step đã có. Ước lượng giờ xong bằng thời gian đã dùng + số cặp còn lại / tốc độ + thời gian dự phòng cho các lượt đánh giá và lưu. Không reset model, optimizer hay scheduler để đo tốc độ.
- Nếu ETA vượt 08:40, rút gọn các lần chấm nhanh còn **561 CIRR + 110 MERIT**, rồi chỉ 561 CIRR nếu cần. So sánh các checkpoint trên cùng tập ID bằng cách lọc lại kết quả đã lưu. Bỏ lượt chấm giữa kỳ chưa cần thiết trước khi giảm train. Dành tối thiểu 90 phút cho CIRR đầy đủ và 15 phút cho đóng gói. Nếu đến 06:55 mà không kịp hoàn thành, lưu bước hoàn chỉnh gần nhất, chọn trong các checkpoint đã chấm cùng tập và chuyển sang đánh giá cuối. Nếu chưa chấm được checkpoint nào, đánh giá checkpoint hoàn chỉnh gần nhất và ghi rõ giới hạn. Không báo đủ 3 epoch nếu bị cắt. Lưu trạng thái có thể tiếp tục trước 08:40, dừng công việc GPU trước 08:55.

## 2. Chuẩn bị trước phiên GPU

### Tổ chức hai notebook Kaggle riêng tư

Dựa trên [cách đóng gói từng chạy thành công](../../kaggle/build_shared_qwen_benchmark.py). Hai notebook dưới đây là thiết kế cho trainer mới. Không chạy notebook benchmark cũ với kỳ vọng nó sẽ train LoRA.

| Notebook | Thiết lập | Trình tự cell |
|---|---|---|
| A, chuẩn bị một lần | CPU, Internet On khi cần tải checkpoint và wheel | 1. Khóa revision và phiên bản Python. 2. Tận dụng bundle `shared_qwen_inputs` sẵn có khi đúng hash. 3. Bổ sung wheel PEFT nếu thiếu, kiểm import ngoại tuyến, tránh cài đè torch/CUDA của Kaggle. 4. Đóng gói source, manifest, hash và thông tin dependency. 5. Lưu version riêng tư |
| B, train chính | Một `NvidiaRtxPro6000`, Internet Off, chạy trọn notebook bằng Save Version / Run All | 1. Bật đồng hồ, kiểm tra GPU, BF16 và dung lượng. 2. Mount dữ liệu và output A. 3. Cài offline. 4. Guard, kiểm tra manifest và tạo shortlist. 5. Nạp LoRA và cache. 6. Train thật, đánh giá, lưu checkpoint. 7. Nạp lại bản tốt nhất, chấm cuối và xuất kết quả |

- Gắn dữ liệu được phép dùng vào notebook riêng tư. Dùng `/kaggle/input` cho checkpoint, wheel, dữ liệu, manifest và shortlist chỉ đọc. Tìm theo manifest có hash, không phụ thuộc tên thư mục mount. Không sao chép cả bộ model vào working. Không đóng gói credential hoặc private test.
- Với GPU, bật `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `TOKENIZERS_PARALLELISM=false`, đặt `HF_HUB_CACHE` trỏ vào bundle chỉ đọc và dùng pip với `--no-index --find-links`. Ghi tên GPU, VRAM thật, BF16 native, số CPU khả dụng và dung lượng trống. Nếu không đúng GPU yêu cầu, kết thúc sớm để tránh tiêu tốn quota. Dùng [Kaggle CLI](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) với accelerator trên và `--timeout 32400` nếu khởi chạy qua CLI và tài khoản cho phép. Giới hạn thực của phiên được ưu tiên.
- Tách cache có thể tạo lại ở `/kaggle/temp/cir_reranker/` và output ở `/kaggle/working/cir_reranker/`. Đo chỗ trống ngay trong notebook, không giả định temp còn đủ chỗ. Đặt mục tiêu output dưới 3 GiB để chừa dư địa so với [giới hạn output của Kaggle](https://www.kaggle.com/docs/notebooks). Không ghi gallery, vision cache hoặc bản sao full model vào output.
- Nếu chỉ có một phiên 9 giờ cho cả chuẩn bị lẫn train, thời gian CPU chưa thực hiện phải trừ khỏi ngân sách bằng cùng đồng hồ. Bảng thời gian ở mục 1 giả định input và wheel đã sẵn sàng trước lúc cấp GPU.

### Kiểm tra dữ liệu đầu vào

1. Đóng gói `data/cirr_distill/{corpus_train,queries_train,summary}.json`, ba file `epoch_*.jsonl` và `summary.json` trong `artifacts/distill_merge_v1/sampling/`. Lấy ảnh theo cả `image_path` và `reference_paths`. Giữ cấu trúc đường dẫn tương đối, hoặc dùng một bảng ánh xạ ID sang đường dẫn. Copy riêng CIRR val và `data/cir_proxy_val`. Các thư mục này không nằm trong Git. Không chạy lại exporter gốc vì có thể mất nhãn M-FashionIQ và dữ liệu bổ sung.
2. Đóng gói [config Shared Qwen](../../configs/shared_qwen_huy_phuc.yaml), hai revision trong config, PyTorch có CUDA phù hợp GPU, Transformers và các wheel tương thích. Kiểm tra bản môi trường từ manifest của benchmark. [Notebook benchmark](../../kaggle/build_shared_qwen_benchmark.py) ghim `transformers==5.24.1` và `qwen-vl-utils==0.0.14`. Cần bổ sung PEFT tương thích vào môi trường train nếu dùng thư viện này. Ghi phiên bản thực vào log. Không tải model hay cài từ Internet giữa phiên.
3. Chuẩn bị sẵn shortlist CIRR từ `rankings/stage1.jsonl` trong `artifacts/kaggle/cirr-shared-qwen-full-benchmark/output-v1/cirr_shared_qwen_benchmark.zip`. Đối chiếu revision, config xử lý query, gallery, thứ tự ID, điểm cosine và metadata cần cho `fuse_record`. Nếu thiếu, tái tạo từ embedding và index tương ứng. Chỉ chạy lại Stage 1 khi thực sự không khớp. Không dùng điểm Stage 2 cũ cho adapter mới.
4. Trước khi đọc dữ liệu train, gọi `DatasetSplitGuard.assert_trainable` trên từng nguồn và đường dẫn lấy mẫu. Dùng `CIRRDataset(..., split="train", for_training=True)` và kiểm tra `assert_no_eval_overlap` trên gallery, reference và đường dẫn ảnh. Giữ riêng registry và marker đánh giá. Chỉ nạp validation với `for_training=False`. Bật chế độ nghiêm ngặt, cấm fallback, dùng `build_backbone(..., allow_fallback=False)` khi dựng backbone.
5. Kiểm SHA-256 của `queries_train.json` bằng `query_manifest_sha256` trong sampling summary. Với bản đã kiểm, giá trị là `da6c26333869b5f851e9ceb67a44a205eeb4aa7f685c168465605d14ba2a7730`. Dừng nếu ID thiếu, nhãn giao nhau, ảnh không đọc được, reference lọt vào candidate hay lệch thứ tự [REF1], [REF2]. Không âm thầm bỏ mẫu. Giữ cảnh báo an toàn khi giải mã ảnh lớn.

## 3. Dữ liệu và loss

Đọc mỗi dòng JSONL như **một lượt riêng biệt**. Nối với manifest gốc theo `query_id` để lấy ảnh tham chiếu và text. Lấy positive và negative từ chính dòng JSONL. Khi một query lặp lại, không gộp candidate giữa các lượt.

| Nguồn | Lượt/epoch | Quy tắc |
|---|---:|---|
| CIRR | 11.155 | 9.700 single-positive luân phiên và toàn bộ 1.455 multi-positive. Dùng âm trong group đã loại positive |
| FashionIQ | 500 | Target gốc và tối đa một ảnh dương bổ sung. Chỉ có vế positive |
| M-FashionIQ | 1.000 | Giữ nguyên top 4 đã mine. 408 câu một target dùng 1+4, 92 câu nhiều target dùng 2+4, mỗi câu xuất hiện hai lần |
| MERIT | 2.010 | 1.847 câu hai ảnh và 163 lượt bổ sung có negative. Giữ đúng thứ tự ảnh, không lấy nhóm ba ảnh |
| CIRCO | 138 | 69 query, mỗi query hai lần |
| LaSCo | 197 | 104 query và 93 lượt lặp có negative. Loại cặp unjudged khỏi loss |

Mỗi epoch có 15.000 lượt, 14.380 lượt có âm. 620 lượt chỉ có dương gồm 500 FashionIQ, 109 MERIT, 11 LaSCo. Ba epoch phủ đủ 31.245 query duy nhất. Nhãn âm M-FashionIQ suy ra từ thứ hạng, nhãn bổ sung CIRCO và LaSCo có phần chưa kiểm chứng độc lập.

Đặt $a = z_{yes} - z_{no}$. Với một nhóm cập nhật có $B$ lượt query, trọng số cặp được tính **trước khi** chia microbatch.

$$
w_{qp}=\frac{1}{2B|P_q|},\qquad
w_{qn}=\frac{15000}{14380}\frac{1}{2B|N_q|}\quad(|N_q|>0).
$$

Mỗi microbatch tính `sum(weight * BCEWithLogits(logit, label, reduction="none"))` ở FP32 và gọi backward ngay. Cộng gradient của các microbatch cho đến hết nhóm. Không chia thêm cho số microbatch, số ảnh hay số cặp. Với lượt thiếu negative, bỏ hẳn vế âm. Hệ số 15.000/14.380 cân bằng hai lớp trên phân phối lượt của epoch. Trọng số từng minibatch có thể khác 50/50. Không dùng thêm `pos_weight`, focal hay pairwise trong phiên này.

Một optimizer step dùng 16 lượt. Giữ nhóm cuối 8 lượt mỗi epoch và tính trọng số theo $B=8$. Tổng 938 step/epoch, gồm 937 nhóm đủ và một nhóm cuối. Warmup LR là một phần của training chính.

## 4. Mô hình và cấu hình train

| Tham số | Giá trị ban đầu |
|---|---|
| Reranker | `Qwen/Qwen3-VL-Reranker-2B` tại `4bd860ac4f15ad1897a214615cccc700f8f71818` |
| Retriever cố định | `Qwen/Qwen3-VL-Embedding-2B` tại `9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda` |
| LoRA | Rank 16, alpha 32, dropout 0,05, bias none |
| Vị trí | 28 decoder block, mỗi block gồm `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Đóng băng | Vision encoder, các merger, token embedding, LM head, trọng số gốc, toàn bộ retriever |
| Optimizer | AdamW fused nếu runtime hỗ trợ, LR đỉnh 5e-5, betas (0,9 và 0,999), epsilon 1e-8, decay 0,01, clip norm 1,0 |
| Scheduler | Warmup tuyến tính 85 step rồi cosine về 0 ở step 2.814. Cập nhật sau optimizer step |
| Precision | BF16 autocast, loss và logit cuối FP32, LoRA master weights và optimizer states FP32 |
| Attention | Causal, SDPA, `use_cache=False`, gradient checkpointing tắt lúc đầu |
| Ảnh | 4.096–262.144 pixel, patch 16, spatial merge 2, dùng cùng processor và giới hạn như inference |
| Seed | 42, lưu cả trạng thái RNG và thứ tự lượt ở mỗi checkpoint |

Giới hạn [PEFT](https://huggingface.co/docs/peft/en/package_reference/lora) bằng danh sách đường dẫn đầy đủ đến các projection trong `model.language_model.layers`. Kiểm tra đúng 196 linear module, dự kiến 17.432.576 tham số LoRA theo [config Qwen](https://huggingface.co/Qwen/Qwen3-VL-Reranker-2B/blob/main/config.json). Không chọn toàn bộ linear của cả VLM. Kiểm tra tên và gradient để chắc chắn vision, embedding, LM head và retriever đều đóng băng. Sau khi bật train, đặt lại riêng vision ở eval.

Dùng [build_messages](../../src/models/reranker.py) và instruction trong config hiện tại. Query gồm ảnh tham chiếu theo thứ tự, rồi câu sửa đổi. Document là một candidate. Giữ nguyên chat template, `add_generation_prompt=True` và left padding. Giữ raw text hoặc chuẩn hóa đúng như đường suy luận đã chọn, không xử lý hai lần.

### Tính điểm nhanh

Dùng cách chiếu của [reranker trong repo](../../src/models/reranker.py) và [báo cáo Qwen, mục 5.2](https://arxiv.org/pdf/2601.04720#page=10). Tránh tạo tensor logits cho toàn bộ vocabulary và mọi vị trí. Không gọi `generate` hay `score_candidates` của đường inference trong train vì hàm sau tắt gradient và trả về xác suất trên CPU.

```python
# Pseudocode. Resolve the backbone after injecting the decoder adapters.
score_weight = (lm_head.weight[yes_id].float() - lm_head.weight[no_id].float()).detach()
optimizer.zero_grad(set_to_none=True)
for batch in microbatches:
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = forward_with_adapters(batch, use_cache=False).last_hidden_state[:, -1, :]
    logits = h.float() @ score_weight
    per_pair = F.binary_cross_entropy_with_logits(logits, batch.labels.float(), reduction="none")
    (per_pair * batch.weights.float()).sum().backward()
torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
optimizer.step()
scheduler.step()
```

Lấy hai token ID từ tokenizer đúng revision, kiểm tra mỗi nhãn là một token. Tính `score_weight` một lần trên GPU. Không áp sigmoid trước BCE. Chỉ dùng sigmoid khi cần điểm xác suất để fusion. Ở bước thật đầu tiên, kiểm tra loss hữu hạn và ít nhất một gradient LoRA khác 0 trước khi cập nhật. Với khởi tạo LoRA thông thường, một trong hai ma trận có thể có gradient bằng 0 ở bước đầu.

## 5. Các tối ưu ưu tiên trên Kaggle

### 5.1. Bỏ tính lặp vision encoder

Đếm từ các JSONL cho cả ba epoch có **468.285 lượt ảnh và 31.891 đường dẫn khác nhau**. Mã hóa mỗi ảnh một lần có thể giảm khoảng 93,2% lượt chạy qua vision encoder. Decoder vẫn phải đọc đủ 220.636 cặp, nên không suy ra tốc độ train tăng 14,7 lần.

- Đọc ảnh và resize bằng quy tắc của repo, `fetch_image(..., image_patch_size=16)` rồi processor với `do_resize=False`. Không tăng kích thước ảnh lần hai. Không dùng augmentation ngẫu nhiên khi tái sử dụng đặc trưng.
- Chạy phần vision đã đóng băng dưới `torch.no_grad()` theo batch ảnh có kích thước gần nhau. Lưu **đặc trưng sau merger, cả ba đầu ra DeepStack và image_grid_thw**. Vector FAISS 2.048 chiều không chứa đủ thông tin này. Dùng [forward đúng phiên bản Transformers](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py) để khôi phục vị trí ảnh, mask, vị trí 3D và DeepStack theo thứ tự của từng cặp. Không dùng lại hidden state hoặc KV của decoder sau optimizer step.
- Cache key gồm hash ảnh, revision vision, processor, thư viện, giới hạn pixel, dtype và chế độ resize. Mỗi shard có offset, shape và checksum. Tách cache train và validation. Mỗi lần ghép batch phải khớp số placeholder với số token ảnh.
- Tính theo header ảnh và quy tắc resize cục bộ, khoảng 6.798.817 token ảnh duy nhất. Bốn tensor BF16 2.048 chiều cần khoảng **103,74 GiB** riêng cho train, chưa có metadata, validation và vùng đệm. Đây là ước tính. Không nhét toàn bộ cache vào VRAM 95 GiB hay ghi vào output notebook.
- Nếu dung lượng thực tế ở `/kaggle/temp` sau khi trừ dữ liệu tạm còn ít nhất 140 GiB, dùng shard 256–512 MiB, đọc theo offset, ưu tiên ảnh sắp dùng. Bắt đầu với RAM cache tối đa 8 GiB và giảm khi bộ nhớ khả dụng thấp. Dùng hai buffer pinned memory để chồng chuyển dữ liệu CPU → GPU với tính toán. Tránh tạo hàng chục nghìn file nhỏ hoặc sao chép toàn bộ cache vào từng worker.
- Nếu không đủ chỗ, dùng cache giới hạn dung lượng theo ảnh xuất hiện nhiều nhất trong ba JSONL. Luôn khử trùng ảnh trong cùng nhóm 16 query, mã hóa mỗi reference một lần cho mọi candidate cùng lượt. Thiếu cache thì tính trực tiếp vision đã đóng băng. Nếu thiếu cả RAM, ưu tiên khử trùng trong batch. Giữ nguyên model, độ phân giải, nhãn và loss ở mọi chế độ.
- Kiểm tra tích hợp trên dữ liệu thật của batch đầu gồm một câu một ảnh và một câu hai ảnh khi gặp từng loại. Tắt dropout tạm thời, so sánh logit từ đường chuẩn và đường cache với cùng input và batch, rồi trả lại train mode. Nếu sai khác vượt dung sai BF16 đã chọn (khởi đầu `atol=0.03, rtol=0.01`), vô hiệu cache và dùng forward chuẩn. Đây là kiểm tra tính đúng trong phiên, không thêm lượt cập nhật thử.

### 5.2. Giữ GPU có việc liên tục

1. Tokenize prompt một lần theo text và cấu trúc ảnh. Gắn đúng số token theo grid của từng ảnh. Giữ nguyên 16 lượt ngẫu nhiên trong một optimizer step để tránh lệch nguồn và tỷ lệ lớp.
2. Tạo nhãn và trọng số theo lượt rồi sắp xếp cặp theo độ dài trong step. Chia theo ngân sách **16.384 token đã padding/microbatch**, tối đa 32 cặp ban đầu. Yêu cầu `số cặp × chiều dài lớn nhất sau padding ≤ ngân sách`. Pad tới bội số 8, không cắt bớt ảnh. BCE cho phép tách candidate cùng query qua nhiều microbatch.
3. Dùng 2–4 worker theo CPU Kaggle thực cấp, `pin_memory=True`, `persistent_workers=True`, `prefetch_factor=2`, copy `non_blocking=True`. Worker chỉ chuẩn bị dữ liệu CPU. Nếu cache đã nằm trong RAM thì tránh worker sao chép lại. Gom số liệu trên GPU, chỉ chuyển scalar khi ghi log.
4. Nếu sau 50 step thật đỉnh VRAM reserved dưới 70% và không có áp lực RAM, thử nâng giới hạn lên 24.576 token và 48 cặp ở các step tiếp theo. Giữ nguyên nhóm 16 query. Chỉ giữ mức mới khi tốc độ token hữu ích/s tăng và reserved dưới 85%. Ưu tiên SDPA có sẵn, không biên dịch kernel hoặc cài FlashAttention giữa phiên.
5. Khi CUDA OOM, hủy gradient của toàn bộ nhóm chưa cập nhật, bỏ tensor tạm, khôi phục RNG đầu nhóm và phát lại cùng 16 lượt với giới hạn token giảm một nửa. Không tăng step hoặc scheduler cho lần lỗi. Chỉ bật gradient checkpointing nếu vẫn thiếu VRAM ở batch nhỏ. Nếu lỗi xảy ra trong optimizer step, nạp lại checkpoint hợp lệ trước đó.

## 6. Chọn checkpoint và đánh giá

- Trong các mốc 938, 1.876, 2.814, chuyển sang eval, tắt dropout, dùng inference mode và top 50 cố định. Để tiết kiệm thời gian, chấm **561 query CIRR tune trên gallery CIRR val chuẩn** và **260 query ngoài trên gallery proxy**. Đây là hai báo cáo riêng, không gộp thành điểm trên một gallery 821 query. Cố định danh sách ID từ `data/cir_proxy_val/queries_val.json`. Với 260 query ngoài, tạo shortlist trên 2.744 ảnh đúng một lần. Không ép target lọt top 50 và không đưa nhãn vào retriever.
- Gom nhiều query vào batch theo token, khôi phục thứ tự bằng cặp (query ID, candidate ID), fusion bằng [config hiện tại](../../configs/shared_qwen_huy_phuc.yaml). Cố định hệ số rerank 0,8 và các penalty. Lưu thứ hạng và điểm Stage 1, reranker riêng và sau fusion. So khớp ID và thứ tự với đường inference chuẩn.
- Chọn theo **Overall Score CS419 sau fusion trên 561 query CIRR tune**. Nếu bằng nhau ở độ chính xác báo cáo 6 chữ số, ưu tiên mAP@10 rồi checkpoint sớm hơn. Theo dõi MERIT 110 câu hai ảnh, 46 câu nhiều positive và 31 câu có cả nhiều positive lẫn hard negative. Báo thêm NegRecall@10 trên 67 câu MERIT có âm. FashionIQ và M-FashionIQ có 120 và 30 câu, một số chung cặp ảnh. Không diễn giải chúng như 150 cặp độc lập.
- Đánh giá ứng viên cuối trên toàn bộ 4.181 query CIRR val theo [metric của repo](../../src/evaluation/metrics.py). Có thể tái sử dụng 561 ranking nếu trùng chính xác checkpoint, gallery, config, top 50 và đường xử lý. Khi đó chỉ cần tính thêm 3.620 query. Tập tune thuộc CIRR val nên kết quả đầy đủ có giao với tập chọn checkpoint. Báo cả mAP và Recall tại K = 1, 5, 10, 25, 50. Mốc so sánh của Shared Qwen gốc là Overall 68,75%, mAP@10 64,79%, Recall@1 52,16%. Đừng kết luận tăng điểm khi chưa so cùng cách chấm.
- Cố định shortlist thì Recall@50 không thay đổi khi chỉ sắp thứ tự lại 50 ảnh. Nếu thay đổi, kiểm tra mất ID, duplicate hoặc khác Stage 1. Tỷ lệ 13,4% hai reference lấy từ [thống kê công khai PinPoint](https://arxiv.org/abs/2603.04598). Proxy thiếu bộ paraphrase và nhiều nhãn, không bảo đảm thứ tự checkpoint giống private test. Không đưa ảnh, câu, nhãn hoặc kết quả PinPoint vào train hay chọn tham số.

## 7. Checkpoint, tiếp tục phiên và nghiệm thu

| File đề xuất trong `/kaggle/working/cir_reranker/` | Nội dung |
|---|---|
| `run_manifest.json` | Commit, hash nguồn, revision, phiên bản thư viện, GPU, RAM, dung lượng trống, seed, cấu hình, hash dữ liệu và ba JSONL |
| `last/`, `previous/` | Adapter, optimizer, scheduler, RNG Python/NumPy/Torch/CUDA, epoch, step, dòng tiếp theo và ngân sách token hiện tại |
| `epoch_1/`, `epoch_2/`, `epoch_3/`, `best/` | Chỉ trọng số LoRA, cấu hình PEFT, ID bước, checksum và chỉ số chọn |
| `train.jsonl` | Loss hai vế, LR, norm gradient, pairs/s, token/s, tỷ lệ padding, cache hit, VRAM, RAM, ETA, số lần OOM |
| `eval/` | Top 50, điểm theo nhóm và checkpoint, metric đầy đủ của ứng viên cuối, manifest của từng gallery |

Ghi checkpoint sau mỗi 200 optimizer step và cuối epoch. Ghi vào đường dẫn tạm, xác minh checksum rồi thay con trỏ tới checkpoint hoàn chỉnh. Giữ hai bản tiếp tục gần nhất, chỉ giữ adapter ở các mốc đánh giá. Khi khôi phục, kiểm tra checksum của ba file lấy mẫu và revision, nạp trạng thái trước khi dựng lại iterator. Vị trí resume là dòng đã cập nhật thành công, không dùng vị trí worker đã prefetch. Nếu phải mở notebook mới, cần gắn output của phiên đã lưu thành input rồi ghi tiếp sang working mới. File tạm có thể mất nếu phiên bị ngắt đột ngột.

Kiểm tra nạp lại `best` với model gốc, xác minh adapter tác động đúng nhánh và fusion tái tạo ranking đã lưu. Nếu merge, chỉ merge vào decoder reranker và đối chiếu lại logit. Kiểm kê bằng `PipelineComplianceAuditor` trên pipeline dùng chung [theo ADR 0008](../decisions/0008-shared-qwen-retrieval-verifier.md). Dự kiến 3.554.374.656 tham số khi gắn thêm một adapter rank 16 chưa merge trên baseline 3.536.942.080. Cần đo thật, giữ tổng ≤ 4B và không tính trùng module dùng chung.

Lưu `valid_for_submission: false` cho nghiên cứu. Đối chiếu [Q5/Q7](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) và nguồn nhãn trong [báo cáo](../report/README.md). Với lượt mới, dùng [ADR 0016](../decisions/0016-pinpoint-evaluation.md) để chấm cục bộ và [ADR 0018](../decisions/0018-yaml-submission-trace.md) để kiểm tra bản xuất. Sau lần chạy thật, ghi log thí nghiệm, tách thời gian indexing, tạo cache, huấn luyện và đánh giá. Khi tích hợp phương án mới vào pipeline, cập nhật ADR, audit tham số và chạy kiểm thử theo quy định dự án.
