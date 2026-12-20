# 0003. Tích hợp model đúng API chính thức và train head nhất quán với inference

- **Trạng thái:** Đã chấp nhận
- **Ngày:** 2026-11-25
- **Yêu cầu liên quan:** CR-03, CR-05, CR-06, DR-01, DR-02, EV-04, RR-05
- **Phạm vi hiện hành:** Hồ sơ tích hợp và đo GPU của nhánh BGE. [ADR 0016](0016-pinpoint-evaluation.md) thay giới hạn thời điểm chấm PinPoint ở phần chạy hai pha. [ADR 0018](0018-yaml-submission-trace.md) quy định cách truy vết bản xuất mới.

## Bối cảnh

Rà soát toàn bộ code, có đối chiếu với model card và source chính thức của hai model trong ADR 0001, phát hiện các lỗi khiến kết quả trên GPU thật sai hoặc không tái lập được. Bộ model và ngân sách tham số **không đổi**.

**Reranker `Qwen/Qwen3-VL-Reranker-2B`** (source: `QwenLM/Qwen3-VL-Embedding`, `src/models/qwen3_vl_reranker.py`):
- Prompt tự chế không khớp định dạng model được train: system prompt `Judge whether the Document meets the requirements…`, rồi `<Instruct>: … <Query>: … \n<Document>: …`. Vì vậy điểm P(yes) không được hiệu chỉnh.
- Code nạp model bằng `AutoModelForVision2Seq`. Model là `Qwen3VLForConditionalGeneration` và cần `transformers>=4.57`, trong khi `requirements.txt` ghi `>=4.46`.
- Code chấm từng ứng viên một và encode lại ảnh tham chiếu ở mỗi lần. Ảnh để nguyên độ phân giải gốc.

**Backbone `BAAI/BGE-VL-large`** (source: `modeling_MMRet_CLIP.py`):
- Repo id đúng là `BAAI/BGE-VL-large`.
- `model.encode` tokenize không truncate, nên câu dài hơn 77 token của CLIP sẽ lỗi.
- Truy vấn composed gốc của model là `normalize(raw_text + raw_image)`. Pipeline cũ chỉ dùng vector này khi có đúng 1 ảnh tham chiếu.

**DAG-CIR head và script train:**
- CIRR chỉ có 1 ảnh tham chiếu, nên softmax attention luôn bằng 1 và `w_q`, `w_k` không bao giờ có gradient: đóng góp #1 chưa từng được train.
- Head được train riêng, nhưng lúc inference lại bị trộn 0.55/0.45 với vector gốc.
- Train dùng câu thô, inference dùng câu đã chuẩn hóa.
- Không xáo dữ liệu giữa các epoch.
- Positive lấy ngẫu nhiên từ một `set` (có thể ra ảnh `target_soft`).
- Không có validation: file "best" thực chất là epoch cuối.

**Khác:**
- Loader CIRR gộp ảnh `target_soft=0.5` vào positive, lệch giao thức CIRR chính thức (chỉ tính `target_hard`).
- Bộ chuẩn hóa truy vấn chỉ thử regex tiền tố đầu tiên, và cắt mất động từ sửa đổi ("Can you make it red?" thành "It red").
- `tracemalloc` luôn bật, làm phồng độ trễ đo được.
- Tra cứu vector theo ID là O(N), gọi khoảng 50 lần mỗi truy vấn.

## Quyết định

- Reranker dựng message đúng layout chính thức, dùng `qwen_vl_utils.process_vision_info(image_patch_size=16)` và padding bên trái. Điểm tính là `sigmoid(h_last · (W_yes − W_no))`, đúng như code chính thức, và chấm theo batch (`reranker.batch_size`). Instruction là một câu cố định trong config, giống nhau cho mọi truy vấn (CR-05). Giới hạn `min_pixels`/`max_pixels` để trong config, mặc định bằng giá trị chính thức.
- Backbone gọi thẳng processor (`truncation=True, max_length=77`) và các projection head. Vector composed gốc được tính lại đúng công thức của MMRet-CLIP, cho **mọi** ảnh tham chiếu. Head gom các vector này bằng trọng số attention.
- Truy vấn cuối là `normalize(w·native_agg + (1−w)·head)`, với `w = dag_head.native_blend_weight`. Script train tối ưu đúng biểu thức này, dùng cùng câu đã chuẩn hóa và cùng `beta` theo truy vấn. Script có augmentation thêm 1 ảnh nhiễu làm tham chiếu thứ hai (`--multi-ref-aug-prob`), có mask cho ảnh đệm, xáo dữ liệu mỗi epoch, dùng `target_hard`, đưa hard negative của `img_set` vào mẫu số InfoNCE, và che các ảnh đích trùng trong batch. Model được chọn trên CIRR `val` theo `(R@5 + R_subset@1)/2`. Epoch 0 báo cáo baseline chỉ dùng backbone.
- `dag_head.enabled: false` cho truy vấn composed gốc của backbone (baseline cho ablation). Checkpoint lưu `backbone_model`; nạp vào pipeline chạy backbone khác thì bị từ chối và tính là fallback.
- CIRR: positive chỉ gồm `target_hard`. Ảnh `target_soft=0.5` không là positive mà cũng không là hard negative.
- Mẫu số mAP@K được cấu hình qua tham số `ap_denominator`. Mặc định giữ hành vi cũ, `min(K, |positives|)`.

### Bổ sung sau khi đối chiếu bản PinPoint chính thức (pinterest/pinpoint-dataset)

- `NegRecall@10` đổi sang chia cho `min(|neg|, 10)` và lấy trung bình trên mọi truy vấn. ΔmAP% đổi sang `(mAP@10_no_hn − mAP@10) / mAP@10`. Cả hai theo `utils/metrics.py` chính thức. Công thức cũ không so được với bảng baseline của đề: NegRecall thấp hơn thực tế khoảng 3 lần, ΔmAP% thì dùng sai mẫu số.
- `PinPointEvalDataset` đọc được bản phát hành chính thức (`pinpoint_licensed.parquet` + `index_signatures.txt`). Các paraphrase được gom theo cặp ảnh tham chiếu, giống `evaluate.py`.
- Diagnostics ghi số lần mỗi luật của gate được kích hoạt (`rerank_gate_reasons`), để kiểm chứng bằng số đo mọi tuyên bố về giảm độ trễ.

### Kiểm chứng trên GPU (25/11/2026, RTX 4050 Laptop 6 GB, torch 2.14.1+cu126, transformers 5.24.1)

- Số tham số `exact_pytorch`:
  - `BAAI/BGE-VL-large`: 427.616.513;
  - `Qwen/Qwen3-VL-Reranker-2B`: 2.127.532.032;
  - DAG head: 10.429.952 (số khai báo; head chưa train).
  - **Tổng 2.565.578.497 (64,1% của 4B).**
- Trên transformers 5, remote code của BGE-VL hỏng vì buffer `position_ids` (persistent=False) không được khởi tạo, gây CUDA device-side assert. Đã sửa bằng `_rebuild_position_ids`.
- **Lỗi nghiêm trọng thứ hai trên transformers 5:** `_init_weights` cũ trong remote code chạy SAU khi nạp weights và khởi tạo ngẫu nhiên lại `text_model.embeddings.token_embedding` cùng `position_embedding`. Lỗi được phát hiện khi so `state_dict` với `model.safetensors`. Hệ quả: nhánh text là ngẫu nhiên và khác nhau ở mỗi tiến trình; điểm tầng 1 lệch tới 0,05–0,34 cosine giữa hai lần chạy cùng config. Đã sửa bằng `_restore_checkpoint_weights`, chép lại mọi tensor từ file. Sau khi sửa, tầng 1 và reranker cho kết quả **giống hệt từng bit** giữa các tiến trình.
- Wrapper BGE-VL so với `model.encode` chính thức: cosine 1,000 với vector composed, ≥ 0,997 với vector ảnh. Phép so này không phát hiện được lỗi trên vì cả hai dùng chung trọng số trong một tiến trình. `model.encode` chính thức crash với câu dài 110 token, wrapper thì không.
- Giải mã ảnh song song (`retriever.image_loader_workers`): encode ảnh 736×1104 tăng từ 25 lên 62 ảnh/s, vector giống hệt (cosine 1,000000).
- Reranker: chấm theo batch so với từng cặp lệch tối đa 0,009 (nhiễu bf16), nên padding trái đúng. VRAM khi nạp: 3,96 GB.
- Độ trễ reranker trên ảnh 736×1104 (kích thước CDN của PinPoint):

  | Token tối đa/ảnh | Batch | ms/ứng viên | VRAM đỉnh |
  | ---: | ---: | ---: | ---: |
  | 1800 (mặc định chính thức) | 1 | 819 | 4,29 GB |
  | 1800 | 4 | 5772 (tràn VRAM) | 5,23 GB |
  | 512 | 1 | 513 | 4,17 GB |
  | 256 | 1 / 4 | 282 / 278 | 4,07 / 4,37 GB |
  | 128 | 4 | 161 | 4,16 GB |

  Chạy theo batch không nhanh hơn khi GPU đã bão hòa tính toán. Khi VRAM vượt khoảng 4,5 GB, Windows tràn sang bộ nhớ chia sẻ và chậm đi 5–7 lần. Mặc định đổi thành `max_pixels: 262144` (256 token) và `batch_size: 4`.
- Demo 22 ảnh tổng hợp, 4 truy vấn, chế độ nghiêm ngặt, đo **sau** khi sửa lỗi khởi tạo lại (chỉ để kiểm tra tích hợp, **không** đủ để kết luận chất lượng). mAP@10:
  - BGE-VL gốc: 0,917;
  - head giải tích chưa train: 0,917;
  - BGE-VL gốc + reranker: 1,000;
  - head giải tích + reranker: 1,000.

  Bộ demo đã bão hòa. Các số đo trước khi sửa (0,275 / 0,014 / 0,667 / 0,792) là sai và đã bị thay thế. Gate chọn đủ pool cho cả 4/4 truy vấn: 2 truy vấn vì `low_top1_top5_margin`, 1 vì phủ định, 1 vì nhiều ảnh.

### Chạy hai pha (`scripts/run_retrieval.py --phase stage1|rerank|fuse`)

- Gate và trộn điểm nằm ở `src/pipeline/stages.py`, dùng chung cho chạy một lệnh và pha `fuse`. Trong cùng một tiến trình, chạy hai pha khớp hoàn toàn với `retrieve_one` trên model thật; với model dự phòng, unit test so `results.json` của hai cách chạy, kể cả khi chia shard và khi chạy tiếp sau gián đoạn.
- VRAM đỉnh: pha stage1 0,85 GB, pha rerank 4,16 GB. Chạy một lệnh cần khoảng 5 GB, vượt ngưỡng tràn bộ nhớ của GPU 6 GB.
- Fingerprint của config được lưu kèm file trung gian. `fuse` từ chối kết quả tầng 1 hoặc điểm reranker tạo bằng cấu hình khác; chỉ gate, trộn điểm và `top_k` được tinh chỉnh offline.
- Toàn vẹn của cache (qua 4 vòng review của `compliance-auditor`):
  - Điểm reranker gắn với sha256 của `stage1.jsonl` và mang cờ `fallback` trên từng dòng.
  - `fuse` chỉ đọc file điểm có meta khớp hash, và từ chối file "mồ côi" hoặc bị sửa.
  - Chế độ nghiêm ngặt không xuất được điểm do model dự phòng sinh ra.
- PinPoint:
  - `--score-full-pool` bị từ chối.
  - `--final-pinpoint-eval` bật chấm điểm trên nhãn PinPoint và diagnostics ghi `pinpoint_labels_scored`. Quy ước lúc đó dành lượt chấm cho giai đoạn sau cuộc thi. Thời điểm chấm hiện áp dụng theo [ADR 0016](0016-pinpoint-evaluation.md). Chọn cấu hình trên CIRR theo DR-02.

## Hệ quả

- Ngân sách tham số không đổi: vẫn `BAAI/BGE-VL-large`, head 10.429.952 tham số và `Qwen/Qwen3-VL-Reranker-2B`.
- Đổi casing tên backbone làm đổi chữ ký index. Index cũ build bằng `BAAI/bge-vl-large` phải build lại.
- Checkpoint DAG-CIR train trước thay đổi này không còn khớp cách inference, phải train lại.
- Đã kiểm chứng trên GPU (xem mục trên). Còn lại: so điểm reranker với `Qwen3VLReranker.process` chính thức. Việc này chưa làm được vì lệnh chạy file tải từ GitHub bị chặn; layout prompt đã được đối chiếu bằng cách đọc source.
- Máy khác dùng transformers 4.x vẫn chạy đúng: cả hai bản sửa đều là no-op khi trọng số đã đúng.
- Các ngưỡng gate, `alpha`, `tail_prior_scale`, `native_blend_weight` và `max_pixels` vẫn là giá trị đặt tay. Phải tinh chỉnh trên CIRR `val` và ghi lại trong `docs/experiments/`.
