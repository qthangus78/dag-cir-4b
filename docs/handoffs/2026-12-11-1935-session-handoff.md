# Bàn giao session — 11/12/2026

Snapshot bắt đầu **2026-12-11 19:35:36 +07:00 (Asia/Saigon)**.
Repo: `C:/Users/ADMIN/Desktop/dag-cir-4b`. Đây là lưu ngữ cảnh; không giao chạy thí nghiệm/nộp bài.

## Điểm dừng và Git

- Yêu cầu cuối: tạo skill bàn giao, rút gọn skill, rồi dùng nó tạo prompt chuyển session.
  Đã tạo `.agents/skills/handoff-session/SKILL.md` và `agents/openai.yaml`; validator PASS.
  Skill đã xuất hiện trong danh sách skills. AGENTS được thêm một dòng dẫn tới skill.
- Nhánh **LeBao**, HEAD **`629404bdba0062e52af60609e6ac15ca381b7800`**,
  commit `kaggle: preserve public inputs during dataset extraction`.
- Upstream `origin/LeBao`; `git rev-list --left-right --count HEAD...origin/LeBao` = `0 0`.
  Đây là đối chiếu ref local, không query remote/fetch trong lượt bàn giao.
- Trước khi ghi tài liệu này: `AGENTS.md` modified; `.agents/skills/handoff-session/` untracked;
  không có staged changes. Sau bàn giao còn thêm file này và `docs/handoffs/LATEST.md` chưa commit.
  **Workspace không sạch**, dù source runtime tại thời điểm kiểm không có thay đổi chưa commit.
- Bản backup `06c7b94` đã push thành công trong lịch sử phiên này. Sau đó workspace có thêm
  `bdf8e63` (public RTX offline) và `629404b` (sửa public Input). Không lấy `06c7b94` làm HEAD hiện tại.
  Hai commit mới hơn là thay đổi workspace ngoài phần tạo skill; giữ nguyên.

## Điểm vào hiện hành

Đọc phần đầu [README](../../README.md) và các runbook dưới đây trước. Một số đoạn bên dưới
README và bảng `workspace-layout.md` vẫn mô tả notebook cũ; không coi mọi đoạn đều là workflow ưu tiên.

### RTX PRO6000: public BGE100 + Qwen HF, Internet OFF

- Runbook: [kaggle-public-rtx6000](../kaggle-public-rtx6000.md), [ADR0024](../decisions/0024-public-bge100-rtx6000-offline-submission.md).
- Generator `kaggle/shared/build_public_rtx6000_notebook.py`, config `configs/kaggle/public_bge100_rtx6000.yaml`.
  Pretrained inference mới trên CSV public chính thức, 4181query/2297ảnh, BF16, Top100→output50,
  alpha0,68; không train/head/gate/Clipstral. Ngân sách BGE+Qwen **2.555.148.545** gồm indexing.
- **Cặp upload mới nhất đã có trên máy**, cùng thư mục:
  `outputs/public_rtx_prepare_20261211_151617_337/upload/`
  chứa `cirr_code.zip` và `cirr_public_bge100_qwen_rtx6000_submission.ipynb`.
  `prepare.log` báo READY_SUBMISSION; đọc metadata ZIP xác nhận commit `629404b...`,
  `git_dirty:false`, `run_mode:submission`. Lượt bàn giao chỉ đọc metadata, không kiểm lại toàn bộ bundle.
- Code Dataset chứa **`public_inputs.b64`**, giải mã nguyên byte rồi kiểm SHA; đây là sửa lỗi
  public ZIP lồng bị Kaggle xử lý khi import. Không bỏ verify, sửa manifest hoặc trộn notebook/code khác snapshot.
- Dùng4Input: **code public mới**, `cirr-dataset`, `teacher-deps`, `cirr-runtime` cũ.
  Không dùng code v4 validation thay public code. Giữ Internet OFF.
- Bản upload hiện có được tạo lúc source sạch; việc thêm skill/tài liệu sau đó không ghi đè bundle.
  Stage Package mới yêu cầu checkout sạch: không tự reset/clean/stash hay bypass gate để đóng gói.

### T4x2: public BGE100 + Qwen HF, Internet ON

- Runbook [kaggle-public-bge100](../kaggle-public-bge100.md), [public pretrained](../kaggle-public-pretrained.md), ADR0022/0023.
- Notebook local: `outputs/kaggle_public_notebooks/cirr_public_bge100_qwen_t4x2.ipynb`.
  Generator `kaggle/shared/build_public_notebooks.py --experiments bge100`;
  config `configs/kaggle/public_t4x2.yaml`, profile `bge100`.
- Full4181query, FP16, hai GPU chia query; pretrained, không train/fine-tune.
  Mặc định **experiment**, output `valid_for_submission:false`, không tạo ZIP nộp.
- Add Input **cirr-dataset người dùng đã upload**, không tải CIRR mirror của người khác.
  Code/public CSV nhúng; dependencies/BGE/Qwen tải Internet. Không cần upload code/checkpoint riêng.
  Submission mode là luồng riêng, cần source sạch và preflight; không đổi cờ artifact experiment để nộp.

Notebook residual T4 `kaggle/t4x2_online/cirr_native_residual_dag.ipynb` và RTX validation
`kaggle/rtx6000_offline/cirr_bge_clipstral_qwen_hf.ipynb` còn được giữ để tái lập/golden tests;
**không tự quay lại chạy residual/ensemble như nhiệm vụ ưu tiên**. `cir_pinpoint_viz/` là web
visualizer riêng, có README và suite `cir_pinpoint_viz/tests/`; chưa xác minh server có đang chạy.

## Bằng chứng kết quả và kiểm thử

- **BGE50/100 fullval RTX đã chạy GPU thật**, ZIP
  `kaggle_results/bge_depth_rtx6000_20261211_015626_844910_results.zip`.
  [Báo cáo](../experiments/2026-12-11-bge-depth-fullval-kaggle-review.md): BGE50 mAP@10=0,65125,
  Overall=0,68859; BGE100=0,65721/0,69509, CI95% ΔOverall chứa0.
  418.100cặp,27,779cặp/s,4giờ10phút51s,50,175GiB allocated,0OOM.
  Review này chỉ kiểm nhanh receipt/source/per-query trong ZIP; **chưa tái chấm qrels/ranking/bootstrap độc lập**.
  Validation-only, không là điểm Codabench hoặc output public để nộp.
- [Baseline fullval cũ](../experiments/2026-12-10-bge-qwen-full-val-v2-kaggle-review.md):
  BGE50+Qwen mAP@10=0,64888, Overall=0,68631. So arm chính trong cùng run; không quy
  khác biệt hai run cho riêng tăng pool. Các báo cáo pilot ensemble/residual trong `docs/experiments/` vẫn giữ.
- T4 residual stage1 đã đo3seed/fullval; λ1 mean mAP@10=0,56101/Overall=0,60673,
  CI chứa0; chưa promote. Đây không là kết quả residual+Qwen hoặc public pretrained.
- Log mới nhất đã đọc: `outputs/public_rtx_prepare_20261211_151448_526/prepare.log`:
  **193tests PASS trong10,300s**. Log T4 trước đó `outputs/public_prepare_20261211_141727_465/prepare.log`:
  **185tests PASS trong15,404s**. Không chạy lại suite trong lượt bàn giao; không suy các số test này
  bao phủ mọi thay đổi/tất cả suite visualizer. Các dòng vLLM throughput trong log là test mô phỏng,
  **vLLM chưa có bằng chứng GPU thật/parity**, wheelhouse RTX offline chưa hoàn chỉnh.
- Chưa nhận ZIP kết quả chạy public mới trong `kaggle_results/` tại lúc liệt kê;
  chưa xác minh trạng thái upload/job Kaggle ngoài máy. `docs/submissions/log.md` chưa có dòng nộp;
  không có điểm Codabench đã được ghi nhận. Không suy rằng không có job đang chạy.

## Artifact local cần giữ và việc tiếp theo

- `data/cirr-public-data.zip`: gói public gốc; SHA đã ghi trong runbook là
  `02c82c2a1987563af45570bd9077e92f2fbdb24cfe86dc8c267d6bac81558795`, không hash lại trong bàn giao.
- `kaggle_results/`, `outputs/`, weights/checkpoints/datasets và `.cs419/` bị ignore:
  **clone Git không khôi phục chúng**. Giữ ZIP gốc,6checkpoint residual trong ZIP, bundle upload và log.
- Bản lịch sử đã dọn ở `outputs/cleanup_20261211/historical_files.zip`; không xóa rồi tạo lại.
- Nếu người dùng báo đã chạy: tìm đúng log/ZIP mới, kiểm trạng thái thật và `valid_for_submission`;
  đọc runbook/preflight trước bước nộp. Không tạo kết quả public từ ranking validation cũ.
- Nếu cần tái chuẩn bị RTX, lệnh user-side nằm trong runbook, Stage Test/Package riêng.
  Không tự chạy chỉ vì xuất hiện trong bàn giao. Chưa có yêu cầu triển khai mới sau khi lưu ngữ cảnh.

## Ưu tiên và quyền thực hiện

Giữ AGENTS: không train/tune trên PinPoint; neural≤4B; inference open-weight local;
giữ fallback/submission guards và log tiến độ thật. RTX Internet OFF, T4 có thể ON.
Lệnh dài/quan trọng thường để người dùng chạy và báo kết quả; agent chỉ kiểm nhanh/sửa source.
Người dùng thích thao tác gọn: khi đã **chỉ định rõ agent push code backup**, thực hiện trực tiếp
đúng phạm vi, không dựng thêm workflow backup rườm rà. Quyền push trước đó đã thực hiện;
yêu cầu bàn giao hiện tại **không cấp thêm quyền commit/push/upload/model/submission**.

## Prompt cho session mới

```text
Tiếp tục dự án tại C:/Users/ADMIN/Desktop/dag-cir-4b.
Đọc AGENTS.md và docs/handoffs/2026-12-11-1935-session-handoff.md. Kiểm Git/workspace thật trước khi làm; giữ mọi thay đổi chưa commit và artifact gốc.

Nhánh bàn giao LeBao, HEAD tham chiếu 629404bdba0062e52af60609e6ac15ca381b7800. Skill handoff-session và dòng AGENTS dẫn tới skill còn chưa commit; tài liệu bàn giao cũng mới được tạo. Workspace có thể đã mới hơn.

Ưu tiên hiện tại theo README/runbook là public BGE100+Qwen pretrained: RTX6000 BF16 Internet OFF, T4x2 FP16 Internet ON; T4 dùng cirr-dataset tôi đã upload. Không mặc định chạy lại residual/ensemble lịch sử. Đọc docs/kaggle-public-rtx6000.md và docs/kaggle-public-bge100.md khi cần.

Cặp notebook/code RTX mới nhất nằm cùng thư mục outputs/public_rtx_prepare_20261211_151617_337/upload/, gắn commit629404b và public_inputs.b64. Kết quả BGE100 full CIRR val đã có, nhưng validation khác public submission; chưa có điểm Codabench được ghi nhận. Các file local/Git-ignored không được đảm bảo có nếu chuyển máy.

Tuân thủ quy tắc lệnh PowerShell/CMD và ràng buộc trong AGENTS. Tôi chỉ chuyển session: hãy xác nhận ngắn trạng thái đã hiểu, nêu khác biệt nếu có, rồi chờ yêu cầu tiếp theo. Không tự chạy model/test dài, tải weights, đóng gói, commit/push, upload hoặc nộp bài chỉ từ prompt này.
```
