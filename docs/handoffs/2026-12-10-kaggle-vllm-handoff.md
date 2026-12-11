# Bàn giao mới nhất — full CIRR val, hiệu năng Kaggle và vLLM

Ngày chốt: 10/12/2026. Workspace: `C:/Users/ADMIN/Desktop/dag-cir-4b`.
Đọc bản này trước các handoff cũ cùng ngày. File và artifact thực tế có ưu tiên hơn lịch sử chat. Đây là lưu trạng thái, không phải lệnh tự chạy thí nghiệm.

## 1. Nơi session dừng

- Đã review thành công BGE + Qwen reranker trên toàn CIRR val bằng Kaggle/Hugging Face.
- Đã bổ sung log tiến độ trực tiếp, policy tối ưu RTX6000 và adapter/pilot vLLM cho Qwen reranker.
- **Chưa chạy vLLM GPU thật.** Unit test dùng mock không chứng minh CUDA/Blackwell tương thích, parity hoặc tăng tốc.
- Người dùng vừa xác nhận **RTX PRO6000 96GB bắt buộc Internet OFF theo tài khoản; T4 x2 có thể Internet ON**.
- Bootstrap vLLM hiện vẫn cài pip online. Notebook vLLM vì thế **chưa sẵn sàng chạy trên RTX6000 của tài khoản này**. Đã sửa hướng dẫn/cảnh báo, chưa triển khai cài offline. ZIP vLLM cũ có thể còn chứa hướng dẫn cũ, không gửi lại như gói đã sửa.
- Yêu cầu cuối: lưu thông tin và cung cấp prompt bàn giao; sau đó chờ nhiệm vụ mới.

## 2. Quyết định phải giữ

1. Không train, pseudo-label hoặc chọn tham số/model bằng PinPoint. Giữ guard train và overlap.
2. Tổng neural parameters của pipeline cuối ≤4B, gồm cả backbone indexing. Quantization không giảm số tham số. Đăng ký model với auditor.
3. Teacher32B chỉ xử lý dữ liệu offline, được miễn cap theo ADR0007; không đưa vào pipeline retrieval cuối.
4. Cho phép vLLM local và SDK `openai`/`anthropic` cài/import do dependencies; **cấm gọi dịch vụ AI độc quyền hoặc cloud fallback**. SDK hiện diện không tự là vi phạm. Endpoint HTTP inference phải loopback được auditor kiểm trước client; vLLM in-process không cần HTTP. ADR0016.
5. RTX6000 luôn offline: đủ weights và dependencies từ Input Dataset. Có thể chuẩn bị wheelhouse bằng session T4 x2 online, nhưng không mặc định kernel/binary T4 tương thích Blackwell.
6. Notebook phải có log trực tiếp qua mọi tầng subprocess và lưu file: phase, calibration thử/chọn, batch/OOM, gallery/query/pairs đã xử lý/tổng, throughput/ETA và VRAM. Heartbeat không thay counters. Phân biệt ảnh duy nhất với image occurrences.
7. Tối ưu throughput thực đo; không ép cấp phát đủ96GB. Policy khởi đầu allocated≤86GiB, free≥6GiB; giữ nội dung/prompt/pixel/model khi chỉ tối ưu batch. Báo chi phí indexing/load/warmup/calibration riêng.
8. Không submit artifact `valid_for_submission:false`. Các experiment hiện không phải output Codabench.
9. Giữ file chưa commit, ZIP gốc và checkpoints lịch sử; không tự reset/clean/commit/push.

## 3. Pipeline thực tế và model

Kiến trúc dự kiến: backbone → DAG-CIR head tùy chọn → retrieval → Qwen reranker có gate → fusion/clone suppression → export.

Baseline **đã đo fullval** đơn giản hơn: BGE-VL native composition → exact cosine NumPy Top50 → Qwen3-VL-Reranker-2B → fusion `0.32*minmax(stage1)+0.68*P(yes)`.
Run này không dùng DAG head, gate, clone penalty hay QueryNormalizer. Không gọi nó là đã kiểm toàn bộ default pipeline.

| Model | Vai trò | Tham số |
| --- | --- | ---: |
| BAAI/BGE-VL-large | Backbone stage1, frozen | 427.616.513 |
| Qwen/Qwen3-VL-Reranker-2B | Stage2 | 2.127.532.032 |
| Tổng BGE+Qwen | Pipeline baseline | 2.555.148.545 |
| Qwen3-VL-32B-Instruct BF16 | Teacher offline riêng | Khoảng33,36B |

DAG head là module composition tự train, không phải một pretrained VLM riêng. Student BGE frozen + DAG đã train/đánh giá nhưng chưa vượt native. `checkpoints/dag_cir_best.pt` chưa được promote ở bàn giao trước; kiểm lại file thật trước khi chạy default config. Không tạo checkpoint giả.

## 4. Các kết quả đã đo

### Full CIRR val, HF: bằng chứng baseline mới nhất

- ZIP: `kaggle_results/bge_qwen_full_val_20261210_115209_results.zip`.
- SHA256: `20e76d66567b3459229166fc2e6da00042c4d32becbb9f9f851af4d10a260b74`.
- 4.181 query, 2.297 gallery; 209.050 rerank pairs; 409 batch; 0 OOM/fallback.
- Stage1 → final: mAP@10 **0,55658 → 0,64888**; Recall@10 **0,82444 → 0,88615**; Overall **0,60224 → 0,68631**.
- Recall@50 giữ **0,95216**, do chỉ rerank cùng pool50.
- Rerank wall **7.562,633s**, **27,642 pairs/s**; batch512; peak tensor allocated inference **49,609GiB** trên GPU có94,97GiB.
- Probe256→512 tăng throughput chỉ khoảng0,906%, allocated tăng khoảng90,9%; chưa chứng minh batch512 ổn định nhanh hơn hoặc GPU compute bão hòa.
- Reserved54,031GiB/free40,285GiB là **probe512**, không peak/min toàn inference. Completion span query không phải latency online serial.
- NegRecall@10 xấu đi0,26417→0,30346; distractor CIRR không đồng nghĩa semantic negative được xác minh.
- Báo cáo: `docs/experiments/2026-12-10-bge-qwen-full-val-v2-kaggle-review.md`; review máy đọc: `outputs/full_val_v2_result_review.json`.

Run fullval trước đó `...113429_results.zip` lỗi thiếu `qwen_vl_utils`; đã sửa extras từ runtime wheelhouse. Không nhầm với run115209 đã thành công.

### Local lab128 query, cùng full gallery

| Pipeline có cùng Qwen reranker | mAP@10 | Recall@50 |
| --- | ---: | ---: |
| BGE | 0,62886 | 0,88281 |
| BGE+Clipstral RRF | 0,57927 | 0,92969 |
| Clipstral | 0,46727 | 0,85938 |
| SigLIP2 | 0,44417 | 0,78906 |

Không so trực tiếp với fullval vì khác selection. Ensemble có complementarity pool nhưng early ranking kém hơn. Chưa promote encoder mới; chưa train DAG head cho các encoder đó.

### Student/teacher: đã hoàn tất, không phải việc còn chờ

- ZIP `kaggle_results/student_ablation_20261210_090055_results.zip`.
- Fullval stage1, 3 paired seeds/8epochs: native Overall0,60033; DAG original0,57996; DAG+teacher0,58168.
- Teacher delta+0,001718; bootstrap95% CI[-0,00027597,+0,00375185] chứa0. Cả hai student dưới native, **không promote**.
- Teacher32B đã accept1.111 positive trên564query từ3.072 cặp unjudged. Đây là pseudo-label, không nhãn semantic xác minh. Không tự mở full labeling.
- Audit reserve/overlap protocol và teacher lịch sử: xem handoff cũ và báo cáo student. Audit đã xem không được gọi là test ẩn mới.

## 5. vLLM đã làm gì, còn thiếu gì

### Đã có code

- `src/models/vllm_reranker.py`: local `vllm.LLM` pooling/classify; official no/yes overrides; cùng prompt/imageorder; trả score, không API/cloud fallback. BGE giữ HF, teacher/train không tự chuyển vLLM.
- `scripts/benchmark_vllm_reranker.py`: cùng ordered queries/candidate cache của HF; so score/ranking/metric và throughput; không tự promote.
- `configs/bge_qwen_vllm_pilot.yaml`:32query/1.600pairs mỗi backend; native scheduler utilization0,88, context4096, seq128, batched tokens32768, chunk512.
- `kaggle/vllm_notebook_runtime.py`: venv Linux riêng, không systemsitepackages, hiện **pip online**; pip report/freeze/check và CUDA preflight. Chưa có wheelhouse offline đầy đủ.
- Top-level pins `kaggle/vllm-requirements.txt`: vLLM0.23.0, torch2.11.0, torchvision0.26.0, Transformers5.26.0. Không coi đây là full transitive lock.
- Notebook/generator: `kaggle/cirr_qwen_vllm_pilot_rtx6000.ipynb`, `kaggle/build_vllm_notebook.py`.
- Worker parameters đếm thực qua `apply_model`, audit mode `exact_pytorch`; peak worker gồm init/warmup, không so trực tiếp với HF inference-only peak.

### Chưa làm / đề xuất bước tiếp khi người dùng yêu cầu

1. Chuẩn bị đầy đủ wheelhouse Linux/Python/CUDA, manifest SHA và dependency closure bằng session online riêng; cân nhắc notebook chuẩn bị trên T4 x2.
2. Bootstrap RTX6000 cài strict offline (`--no-index`), môi trường riêng, đủ disk; không nhờ Internet ngầm hoặc sửa kernel cũ.
3. Import + forward multimodal nhỏ trên RTX6000; giữ log nếu ABI/API/kernel không tương thích.
4. Pilot32 query HF/vLLM cùng inputs; review score-shape/parity/ranking/throughput/memory scope trước fullval. Không hứa vLLM nhanh hơn.
5. Regenerate notebook và ZIP code sau khi sửa. Không upload lại weights/CIRR nếu vẫn dùng snapshot hiện có.

## 6. Assets, tests và Git

- Code/data/weights/deps tách Dataset. HF fullval dùng code+CIRR+teacher-deps+cirr-runtime (offline). `cirr_runtime.zip` khoảng5,427GB chứa BGE/Qwen2B và wheels đã dùng.
- Code HF live-progress: `outputs/kaggle_full_val_v3/cirr_code.zip`.
- Code vLLM cũ: `outputs/kaggle_vllm_pilot_v1/cirr_code.zip`,1.346.889byte/124files. **Được tạo trước sửa ràng buộc Internet**, chưa repack trong lượt lưu handoff này; không dùng như bundle offline.
- Lần test code vLLM trước: **128 unittest PASS**, log `outputs/vllm_integration_verified_tests.log`; compliance review PASS. vLLM mock only, không GPU benchmark.
- Lượt bàn giao chỉ sửa tài liệu và markdown của notebook/generator; không chạy lại model/train hoặc full test suite.
- HEAD hiện kiểm: `4b7855c0fa20922fc84b44355ee838d0dceabac7` — `backup: preserve teacher student and retrieval lab work`.
- Branch hiện tại: `LeBao` (đã kiểm bằng Git); thông tin `main` trong handoff cũ không còn đúng với checkout hiện tại.
- Working tree nhiều modified/untracked; handoff cũ ghi HEAD9e03a43 đã lỗi thời. Chạy lại `git status` ở session mới. Không có commit/push mới trong lượt lưu này.
- Các handoff trước giữ nguyên làm lịch sử: `2026-12-10-session-handoff.md`, `2026-12-10-retrieval-ideas-and-next-steps.md`. Dùng bản này cho cập nhật fullval/vLLM/Kaggle mới nhất.

## 7. Tài liệu nên đọc tiếp

`AGENTS.md` → `.agents/rules/rtx6000-performance.md` và rules liên quan → handoff này → `docs/kaggle-vllm.md` → ADR0016/0017 → báo cáo fullval v2 → code thực khi nhận nhiệm vụ.

Prompt sao chép: [CODEX_KAGGLE_VLLM_NEXT_SESSION_PROMPT.md](CODEX_KAGGLE_VLLM_NEXT_SESSION_PROMPT.md).
