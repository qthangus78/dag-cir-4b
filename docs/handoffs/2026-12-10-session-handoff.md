# Bàn giao session — DAG-CIR-4B, 2026-12-10

Đọc file này trước khi tiếp tục. Đây là bản chốt kiến thức và quyết định từ session dài; **workspace hiện tại và artifact thật có ưu tiên cao hơn lịch sử chat**. Những việc được mô tả là đã hoàn tất không phải yêu cầu chạy lại.

Bổ sung từ session retrieval: [kết quả lab và ý tưởng tiếp theo](2026-12-10-retrieval-ideas-and-next-steps.md), [prompt kết hợp cho Codex](CODEX_RETRIEVAL_NEXT_SESSION_PROMPT.md). Đọc để nắm cả128-query reranker benchmark và tránh lặp đề xuất train student đã hoàn tất.

## 1. Người dùng và mục tiêu

- Người dùng là **Bảo**, làm đồ án CS419 về Composed Image Retrieval (CIR).
- Input: một hoặc nhiều ảnh reference và câu mô tả thay đổi; output: tối đa50 ID ảnh gallery theo độ liên quan.
- Train/public benchmark CIRR; private competition benchmark PinPoint. Mong muốn ban đầu là tự động xử lý dữ liệu để giảm công gán nhãn và giúp student tổng quát tốt hơn.
- Local: RTX5060 Laptop8GB, Windows/PowerShell, Python3.13. Kaggle ưu tiên **RTX PRO6000 96GB, Internet OFF**; T4x2 có thể Internet ON nhưng nhánh đó chưa có kết quả user trả về trong workflow này.
- Tách ảnh, weights/dependencies và code thành các Dataset riêng. Không upload lại nhiều GB dữ liệu/model mỗi lần đổi code. Bảo chạy notebook, tải ZIP vào `kaggle_results`; agent kiểm artifact, sửa khi có bug và ghi experiment.

## 2. Luật và cách làm đã chốt

Đọc `AGENTS.md`, rule tương ứng trong `.agents/rules/` và `docs/requirements.md` trước khi sửa code.

- **Không dùng PinPoint để train, pseudo-label, mining, dò hyperparameter hoặc chọn model.** Workflow teacher/student hiện tại chỉ CIRR train/val, không chạy PinPoint. Giữ nguyên cả ba lớp guard; entry point train phải gọi guard trước đọc dữ liệu và loader phải kiểm overlap.
- **Pipeline neural cuối≤4B tổng tham số**, kể cả backbone/indexing. Giữ `PipelineComplianceAuditor`, license và strict fallback checks.
- **Teacher chỉ xử lý dữ liệu offline được miễn giới hạn tham số** theo xác nhận giảng viên do Bảo truyền đạt: ADR0007. Miễn trừ không áp dụng cho indexing/inference của pipeline cuối. Teacher thực dùng là open-weight Qwen, không gọi API AI độc quyền.
- Inference tự động, không chỉnh tay từng query/nhãn để tăng điểm; không sửa parser theo ground truth.
- Không nộp artifact có `valid_for_submission:false`. Experiment teacher/student đang có flag false **do phạm vi experiment**, `fallback_mode:false`; không phải model giả.
- Dataset/license/model thay đổi phải được ghi tài liệu theo AGENTS. Dùng `log-experiment` khi chạy/review experiment, `unittest` cho test, compliance-auditor trước bàn giao thay đổi src/config/scripts theo quy định repo.
- Giữ ảnh/weights/ZIP gốc và các artifact lịch sử. Không commit/push hoặc reset/clean/revert công việc có sẵn khi chưa có nhiệm vụ tương ứng.

## 3. Git và trạng thái workspace

- Cwd: `C:/Users/ADMIN/Desktop/dag-cir-4b`.
- Branch `main`, HEAD `9e03a4388b2559f9496e32b72f7e1819ac0632d3`.
- Working tree **rất nhiều thay đổi chưa commit và file untracked**, gồm teacher, student, docs và `pipeline_lab/`. Các file đó là công việc thật, không được coi là rác. Xem snapshot `2026-12-10-git-status.txt` cùng thư mục và chạy lại `git status` trong session mới.
- Không có commit/push mới được tạo trong các lượt chuẩn bị/review teacher/student này.
- `configs/default_4b_pipeline.yaml` hiện vẫn bật DAG head và trỏ `checkpoints/dag_cir_best.pt`; **file đó không tồn tại tại thời điểm bàn giao**. Default biểu diễn kiến trúc dự kiến, không chứng minh đã có checkpoint tốt. Không tạo checkpoint giả hoặc tắt strict checks để chạy qua lỗi.
- `data/` hiện có `CIRR`, `cirr_public_codabench`, `demo_benchmark`, clone `pinpoint-dataset` và ZIP public. Bàn giao này không xác nhận lại mức tải/đăng ký toàn bộ PinPoint; đừng suy clone repo là đã đủ ảnh.

## 4. Kiến trúc và trạng thái chất lượng

Pipeline chính: BGE-VL gallery/query encoding → DAG composition head tùy chọn → candidate retrieval → Qwen3-VL-Reranker-2B với gate → fusion/clone suppression → export/metric. Có đường CPU fallback cho demo/test; build index/retrieval submission phải strict.

Teacher32B là **workflow sinh dữ liệu riêng**, không được đưa vào pipeline cuối. Student experiment mới chỉ đo **stage1, một reference**, BGE frozen + train DAG head. Không có reranker trong phép so sánh đó, không chứng minh chất lượng nhiều reference hoặc PinPoint.

Giới hạn dữ liệu quan trọng: CIRR có một target_hard; các ảnh khác, kể cả group distractor, **không được người gán nhãn xác nhận tất cả là semantic nonmatch**. Nhãn protocol negative không được tự biến thành semantic negative sạch. Audit protocol agreement/precision không phải precision trên gallery unjudged.

## 5. Model, môi trường và assets

| Vai trò | Model / revision |
| --- | --- |
| Backbone/student frozen | `BAAI/BGE-VL-large` @ `40fb48217f521df22a2a5bf15edd52ed1146ef05`, MIT,427616513 tham số exact |
| Teacher Kaggle | `Qwen/Qwen3-VL-32B-Instruct` @ `0cfaf48183f594c314753d30a4c4974bc75f3ccb`, BF16, không quantize,33357390064 tham số |
| Teacher smoke local | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`, NF4,8767123696 tham số kiến trúc; chỉ preprocessing |
| Student stage1 | BGE + DAG10429952 tham số =438046465, auditor compliant |

- Local CUDA Python: `artifacts/cuda_env/Scripts/python.exe`; unittest/packaging dùng `.venv/Scripts/python.exe`. Local đã đo torch2.11.0+cu128, Transformers5.26.0, Python3.13.17.
- Kaggle run đã đo Python3.13.16, torch2.11.0+cu130, Transformers5.26.0, Accelerate1.16.0, NumPy2.2.6, Pillow11.3.0. Dùng dependency overlay của subprocess, **không thay torch/torchvision Kaggle**.
- Teacher wheelhouse: `outputs/kaggle_teacher_assets/teacher_deps.zip`, hỗ trợ Python3.11/3.12/3.13. Weights32B đã đóng gói trong `outputs/kaggle_teacher_assets/cirr-teacher-qwen3vl32b.zip`; gói khoảng66,7GB, **không tạo/upload lại nếu không cần**. Kaggle model mount cần weights đã giải nén, không chỉ ZIP khổng lồ.
- BGE riêng: `outputs/kaggle_student_assets/student_backbone.zip`,859098643byte, SHA256 `5b3b0d81757521e72df119bd0c22d74f751ae50c95aa2ddb3a0557e9b7ecb918`.
- Code student gói cũ đã dùng: `outputs/kaggle_student_ablation_v1/cirr_code.zip`,1285076byte,96 file, SHA256 `827efc91fcd7607426691c8810e3a4eebaa5771d405acbeef24c59f1e98a1fef`. Đây là snapshot lúc chuẩn bị, có thể không chứa tài liệu review mới; không coi ZIP cũ luôn khớp toàn workspace hiện tại.
- Dataset URL Bảo từng cung cấp: `https://www.kaggle.com/datasets/bonguynvnl/cirr-code`, `https://www.kaggle.com/datasets/bonguynvnl/cirr-dataset`, `https://www.kaggle.com/datasets/bonguynvnl/cirr-runtime`. Runtime cũ không cần cho notebook teacher/student mới; weights32B, teacher-deps và BGE được tách riêng.

### Lệch phiên bản đóng gói cần nhớ

Trong lịch sử đã có notebook dùng `cirr-training-code`, gây lỗi `found roots=[], archives=[]` khi thiếu component đúng. Gói `outputs/kaggle_training_code_v1/cirr_training_code.zip` vẫn tồn tại như artifact lịch sử.

**Kiểm workspace lúc bàn giao:** `kaggle/build_student_notebook.py` và notebook hiện tại lại tìm **`cirr-code`**; `scripts/package_kaggle_components.py` chỉ có `--component all|data|code`, **không có `training-code`**; `docs/training-code.md` không còn hiện diện. Run Kaggle vừa review cũng thực sự chạy từ mount `cirr-code`,14 source hash khớp workspace.

Không lặp máy móc hướng dẫn cũ về `--component training-code`. Trước khi sửa lỗi Input phải đối chiếu builder/notebook/ZIP manifest hiện có. Loại component do `component_manifest.json` quyết định, đổi tên Dataset hoặc ZIP không đổi `kind`. Tại snapshot hiện tại,5 Input là code, CIRR, teacher-deps, weights32B và student-backbone. Đây là mô tả trạng thái thực, không phải ủy quyền tự đổi lại bố trí code trong session mới.

## 6. Chuỗi teacher pilot và audit đã hoàn tất

- Runner2B auto-label cũ đã được thay bằng generative teacher; các output2B chỉ là lịch sử, không mặc định khôi phục/chạy full lại.
- Development32 query/64 cặp:32B v1 khớp48/64; v2 khớp49/64; retry1 vẫn49/64,1 lần sinh thêm và0 lỗi khôi phục. Đây là cùng tập đã xem, không phải ba kiểm chứng độc lập. Không tăng retry/nới parser để làm đẹp điểm.
- Local8B NF4 trên64 cặp từng khớp53/64, nhưng không đủ để kết luận model8B tốt hơn32B nói chung.
- Vì development đã xem, chuẩn bị audit theo **component ảnh**: toàn train nối reference/group/hard/soft targets, gộp byte-identical. Freeze512 nhóm, mỗi nhóm1 query ×1 target +1 distractor protocol =1024 cặp.
- Manifest: `configs/audits/cirr_train_group_audit_v1.json`, SHA256 `88239cf079846e34fd8a30ddfceb3eab45c8255e39a701e90df2003def9f85c4`.
- Reserve nguyên component: **5115 ảnh /7833 query**, không chỉ512 query được chấm. Audit đã xem rồi, không dùng lại để chỉnh prompt và gọi là kiểm chứng mới.
- Run `kaggle_results/group_audit_rtx6000_32b_bf16_20261209_221031_results.zip`:801/1024 khớp protocol (78,22%); positive precision379/449 (84,41%);43 lỗi giữ unknown. Batch16,0 OOM,1,133 cặp/s, allocated67,073GiB. Source/manifest/dữ liệu/metric đã được kiểm.
- Chi tiết: `docs/experiments/2026-12-10-qwen32b-group-audit-review.md`, `docs/teacher-group-audit.md`, ADR0007–0011. Không dùng precision protocol84,41% như bằng chứng1111 nhãn train mới là sạch.

## 7. Kết quả cuối cùng: teacher → student Kaggle

**Nhiệm vụ cuối trước khi bàn giao đã hoàn tất:** kiểm notebook user chạy xong và cập nhật tài liệu. Không phát hiện bug runtime cần sửa; không có experiment tiếp theo đã chốt.

- ZIP gốc: `kaggle_results/student_ablation_20261210_090055_results.zip`,231715188byte.
- SHA256: `055951313eefb3e50c6c9b582dbc09a92cbb2786375105b9223ba7d929c2ec4b`.
- Báo cáo chính: **`docs/experiments/2026-12-10-student-teacher-kaggle-review.md`**. Hãy đọc trước khi đề xuất bước tiếp.
- Machine review: `outputs/kaggle_student_ablation_review.json`, `outputs/kaggle_student_checkpoint_review.json`.

### Protocol

Giữ ngoài train/gallery/mining toàn audit reserve và14 component train có ảnh trùng byte với val. Còn **3416 ảnh /5432 query train**. Val đầy đủ **2297 ảnh /4181 query**,67 component cho bootstrap. Đây là pilot trên phần train còn lại, không phải toàn28225 query.

Mine1024 query ×3 candidate mới ngoài reference/group/target_hard/mọi target_soft và alias byte. Teacher v2/no retry/pixel16384..200704/max512 token. **Chỉ thêm positive có JSON và label/status nhất quán**, không dùng negative/unknown làm nhãn mới. Target gốc weight1, auxiliary positive weight0.25, normalize theo query. Full-gallery contrastive denominator vẫn có giả định false-negative; pilot không giải quyết mọi vấn đề thiếu nhãn.

Student original và student+teacher: cùng dữ liệu gốc, init, shuffle/dropout seed, batch256, optimizer/schedule,8 epoch cuối cố định,3 paired seeds42/43/44. Mỗi arm176 bước (22 batch ×8 epoch). Không chọn best epoch hoặc seed thuận lợi.

### Kết quả

| Nhánh | Overall | mAP@10 | Recall@10 |
| --- | ---: | ---: | ---: |
| BGE native, không train head | **0,60033** | **0,55472** | **0,82707** |
| Student original, mean3 seeds | 0,57996 | 0,53291 | 0,81815 |
| Student + teacher, mean3 seeds | 0,58168 | 0,53474 | 0,81823 |

Delta teacher−original từng seed: **+0,00210081 /+0,00262949 /+0,00042113**. Primary delta sau trung bình metric theo query qua seed: **+0,00171814**, tương đương+0,1718 điểm phần trăm. CI95% bootstrap2000 lần theo67 component: **[-0,00027597; +0,00375185]**, **còn chứa0**. CI này không bao phủ toàn bộ biến thiên do seed.

**Quyết định:** chưa chứng minh cải thiện nhất quán; cả hai student đều thấp hơn BGE native. **Không promote checkpoint DAG của run này, không tự ghi đè `dag_cir_best.pt`, không mở rộng gán nhãn full dựa trên kết quả này.** Không kết luận mọi teacher hoặc DAG head đều vô ích từ một pilot. Không đổi epoch/seed/threshold sau khi xem để biến run này thành thắng. CIRR val hiện đã được xem nhiều lần, không gọi nó là test ẩn.

Teacher nhận **1111 positive trên564 query**,1849 negative và112 unknown.111 lỗi gồm93 JSON +18 label/status;2 output chạm512 token đều unknown, không được nhận. Semantic precision của1111 positive chưa được xác minh riêng.

Teacher batch48,64 batch, **không OOM**;1601,831s inference (~26 phút42s),1,918 cặp/s. Allocated77,004GiB/reserved91,385GiB. Đây là **chi phí sinh nhãn offline**, không phải latency retrieval; reserved không phải tensor đang dùng. Trần policy allocated86GiB/free-after6GiB kiểm tại calibration, không phải cam kết peak toàn hệ thống.

### Mức kiểm chứng thực tế

CRC,14 source snapshot/current source, config, metadata/ảnh train-val, partition/candidate selection digest, raw teacher acceptance, token/error/batch accounting, mảng metric6 run và cluster bootstrap đều PASS. Six head checkpoint nạp `weights_only=True`, finite/shape/metadata đúng,438046465 tổng student params exact và compliant.

**ZIP cố ý không có train/val feature arrays**, chỉ có hash của chúng. Cache local không byte-identical với Kaggle (môi trường/GPU khác), nên không dùng thay thế để tuyên bố đã tái tạo rankings hoặc cache gốc. Review đã tính lại metric từ per-query arrays, không rerun inference độc lập trên cache Kaggle.

Sau review chỉ cập nhật tài liệu; giữ nguyên runtime, notebook, config và ZIP/checkpoint gốc. **Không cần upload code hoặc chạy lại cùng notebook để xử lý kết quả này.**

## 8. Code cần hiểu nếu có nhiệm vụ mới

- `scripts/benchmark_cirr_teacher.py`: teacher load/offline snapshot, batched generation, strict JSON/status parser, bounded retry opt-in, nhánh `--candidate-manifest` cho train-only unjudged. Nhánh này không báo accuracy/precision vì không có ground truth.
- `scripts/teacher_batching.py`: calibration/OOM split, giữ model/prompt/pixel, accounting chi phí thất bại.
- `src/data/group_holdout.py`, `scripts/prepare_teacher_group_audit.py`: manifest/graph/hash audit cố định; không ghi đè manifest sau khi đã xem kết quả.
- `src/data/student_ablation.py`: partition, loại reserve/val duplicate component, candidate guards.
- `src/training/student_ablation.py`: acceptance từ raw, positive distribution/loss, metric và paired group bootstrap.
- `scripts/run_student_ablation.py`: prepare cache/mining → train paired arms → fixed-final-epoch full val, provenance/source snapshot.
- `kaggle/build_student_notebook.py`, `kaggle/cirr_student_teacher_ablation_rtx6000.ipynb`: notebook offline.
- `kaggle/offline_assets.py`, `teacher_notebook_runtime.py`, `process_monitor.py`: mount/manifest, dependency overlay, heartbeat/cancel subprocess. Lỗi thiếu component xảy ra trước GPU/model; các lần checksum/extract dài cần xem heartbeat/log.
- `src/models/backbones.py`: hỗ trợ optional local `model_path` với strict factory; phục hồi CLIP tensors bị Transformers5 remote code tái khởi tạo và rebuild position_ids. Không bỏ các repair này tùy tiện.
- `scripts/package_kaggle_components.py`, `scripts/prepare_student_backbone.py`: source/BGE ZIP tách ảnh/teacher/wheels, dùng output version mới thay vì ghi đè.

Full unittest của lượt chuẩn bị student: **99 PASS** trong `outputs/student_ablation_unit_tests.log`; smoke GPU8B→student cũng PASS, xem experiment preparation và `outputs/student_ablation_smoke_validation.json`. Đây là bằng chứng của lượt đó, không bảo đảm full suite hiện tại vẫn đúng99 test vì còn có công việc khác trong workspace. Không chạy lại test/GPU chỉ để kể lại review; khi sửa code thì kiểm phù hợp và làm compliance review theo AGENTS.

## 9. Công việc khác đang tồn tại, không ghi đè

`pipeline_lab/`, ADR0013 và experiment `2026-12-10-local-pipeline-lab-128-review.md` là nhánh so BGE/Clipstral/SigLIP2/ensemble training-free trên **128 query val**, có reranker/fusion. Log đã ghi BGE+Qwen mAP@10=0,62886 tốt nhất trong lượt128 query đó. **Không so trực tiếp với full4181-query stage1 teacher/student** và không mặc định đã chọn pipeline thắng cho toàn dataset. Nhánh này không được sửa/review lại trong nhiệm vụ bàn giao; đọc nguồn riêng nếu user giao tiếp.

## 10. Bước tiếp theo chưa được chốt

User hiện chỉ yêu cầu lưu trữ context và tạo prompt cho session mới. Hãy đọc bản bàn giao, kiểm Git/files/artifact liên quan, báo ngắn trạng thái hiểu được rồi chờ nhiệm vụ mới. Không tự chạy lại notebook cũ, train full, tải thêm model lớn, đổi split/model/prompt, submit Codabench hoặc commit chỉ vì thấy chúng được nhắc trong tài liệu.

Nếu cần đưa ra hướng nghiên cứu sau này, phải tính đến hai phát hiện: student gốc còn kém native baseline; auxiliary teacher chỉ tăng nhẹ với CI qua0. Chưa có bằng chứng student/teacher cải thiện PinPoint hoặc nhiều reference. Đây là giới hạn bằng chứng, không phải một kế hoạch thí nghiệm mới đã được duyệt.
