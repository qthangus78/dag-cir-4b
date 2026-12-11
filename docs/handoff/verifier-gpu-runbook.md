# Runbook GPU cho phần verifier (Phúc)

Phần cần GPU duy nhất là **chấm điểm** (`scripts/score_verifier_cache.py`). Mọi bước còn lại chạy trên CPU: chuyển shortlist, đánh giá, quét cách gộp. Máy không có GPU thì chạy trên **Kaggle (2×T4, fp16)** theo các bước dưới đây. Schema của file đầu vào và đầu ra: [handoff-schemas.md](handoff-schemas.md).

## 0. Chuẩn bị một lần

1. Tài khoản Kaggle đã **xác minh số điện thoại**, nếu chưa thì không bật được GPU và internet cho kernel.
2. Tạo API token: Kaggle → *Settings* → *API* → *Create New Token*. Đặt file `kaggle.json` vào `%USERPROFILE%\.kaggle\`.
3. Cài CLI:

```powershell
py -3.14 -m pip install kaggle
kaggle --version
```

4. Config dùng cho mọi job là `configs/verifier_per_condition_fp16.yaml`. T4 không có bf16, nên **số liệu fp16 là một phương pháp riêng**, không trộn với số bf16 đo trên RTX 4050.

Quota Kaggle là khoảng 30 giờ GPU mỗi tuần và tối đa 12 giờ mỗi phiên. Hãy ước lượng trước khi chạy job lớn (§4).

Mọi lệnh bên dưới chạy từ thư mục gốc repo. Thay `<user>` bằng username Kaggle của bạn.

Trên Windows, đưa **đường dẫn tuyệt đối dùng dấu `\`** cho `kaggle datasets create/version -p`, ví dụ `"$PWD\outputs\kaggle_bundle\code"`. Với đường dẫn tương đối, CLI 2.2.5 báo `No such file or directory ... .kaggle-uploads`.

### Biến thể: GPU RTX Pro 6000 của một cuộc thi (bf16, tắt internet)

> **Rủi ro tài khoản:** Kaggle chỉ cấp RTX Pro 6000 cho notebook gắn với cuộc thi sở hữu nó, ở đây là `generalist-gaming-agent`. Dùng máy này cho việc khác có thể vi phạm điều khoản và bị xử lý. Nhóm đã được cảnh báo, và người chạy tự chịu trách nhiệm.

Máy này **bắt buộc tắt internet** (đẩy kernel có internet bị trả lỗi 400). Vì vậy cần chuẩn bị theo hai bước:

1. **Một lần:** chạy kernel CPU có internet để tải wheel đã pin và weights từ Hugging Face. Mất khoảng 10 phút. Output của kernel là `deps/cs419_offline_deps.json`, `deps/wheels/` và `deps/hf_hub/`.

```powershell
py -3.14 scripts/kaggle_package.py --username <user> --name deps --config configs/verifier_per_condition.yaml `
    --job deps --kernel-slug cs419-offline-deps --out outputs/kaggle_bundle_deps
kaggle kernels push -p "$PWD\outputs\kaggle_bundle_deps\kernel"
kaggle kernels status <user>/cs419-offline-deps                       # chờ "complete"
```

2. **Mỗi job:** thêm các cờ của RTX vào lệnh đóng gói. Dùng config **bf16** `configs/verifier_per_condition.yaml`, vì RTX Pro 6000 có bf16. Kernel sẽ cài wheel và nạp model từ output của bước 1, không gọi Hugging Face.

```powershell
py -3.14 scripts/kaggle_package.py --username <user> --name vprobe_cirr_rtx `
    --config configs/verifier_per_condition.yaml --job verifier --scoring holistic --limit 4 `
    --machine-shape NvidiaRtxPro6000 --competition generalist-gaming-agent `
    --offline-deps <user>/cs419-offline-deps --kernel-slug cs419-verifier-rtx
kaggle kernels push -p "$PWD\outputs\kaggle_bundle\kernel" --accelerator NvidiaRtxPro6000
```

Lưu ý khi dùng RTX Pro 6000:

- Máy RTX thường phải **xếp hàng** khá lâu (trạng thái `QUEUED`).
- Kaggle có thể cấp **nhầm** GPU khác. Xem dòng `[kernel] torch ..., GPUs: [...]` ở đầu log để biết máy thực tế.
- Số đo bf16 trên RTX Pro 6000 là **một cấu hình riêng**: không trộn với cache fp16 của T4.
- Độ trễ đo trên RTX Pro 6000 (96 GB) không đại diện cho phần cứng báo cáo. Nếu dùng trong báo cáo, phải ghi rõ phần cứng (RR-05).

## Job 1 · Đo tốc độ (≈ 20–30 phút)

Job này đo tốc độ chấm trên T4 để lập lịch GPU (kế hoạch §4, “chỉ xếp lịch GPU sau một lượt đo ngắn”). Kernel sẽ tự làm các bước sau:

1. Rút 100 query tune từ CIRR val (`make_cirr_holdout.py`, seed 42).
2. Dựng index và chạy A0 (BGE-VL).
3. Tạo shortlist.
4. Chấm 4 query trên mỗi GPU.

```powershell
py -3.14 scripts/kaggle_package.py --username <user> --name vprobe_cirr `
    --config configs/verifier_per_condition_fp16.yaml --job verifier --scoring holistic --limit 4
kaggle datasets create -p outputs/kaggle_bundle/code --dir-mode zip   # lần sau: kaggle datasets version -p outputs/kaggle_bundle/code --dir-mode zip -m "verifier"
kaggle kernels push -p outputs/kaggle_bundle/kernel
kaggle kernels status <user>/cs419-cir-run                            # chờ tới khi "complete"
kaggle kernels output <user>/cs419-cir-run -p outputs/kaggle_runs/vprobe_cirr
```

**Gửi lại cho Claude:**

- `outputs/kaggle_runs/vprobe_cirr/out/vprobe_cirr/verifier/*.meta.json`
- `outputs/kaggle_runs/vprobe_cirr/out/vprobe_cirr/logs/verifier_gpu*.log` (dòng `calls/s`)
- Thời gian chạy tổng của kernel (xem trên trang kernel)

## Job 2 · A0 trên CIRR tune, chấm đủ pool (≈ 1 giờ)

Job này sinh cache A0 đầu tiên cho Khoa replay độ sâu và đo tỷ lệ thắng giữa ảnh đích và ảnh cùng `img_set`, dùng như một proxy ảnh gần đúng. Số liệu này cũng là mốc fp16 để đối chiếu với các lần chạy bf16 trước đây. CIRR chỉ có một ảnh tham chiếu và chưa có file điều kiện, nên chỉ chấm `holistic`.

```powershell
py -3.14 scripts/kaggle_package.py --username <user> --name a0_cirrtune100 `
    --config configs/verifier_per_condition_fp16.yaml --job verifier --scoring holistic --cirr-tune-count 100
kaggle datasets version -p outputs/kaggle_bundle/code --dir-mode zip -m "a0_cirrtune100"
kaggle kernels push -p outputs/kaggle_bundle/kernel
kaggle kernels output <user>/cs419-cir-run -p outputs/kaggle_runs/a0_cirrtune100
```

**Gửi lại:** toàn bộ thư mục `outputs/kaggle_runs/a0_cirrtune100/out/a0_cirrtune100/`, gồm `shortlist__*.jsonl` và meta, `verifier/`, `report/verifier_report.md|json`, `logs/` và `cirr_split/tune.json`. Gửi cache `verifier/` kèm shortlist cho Khoa.

## Job 3 · So holistic với per-condition trên dev đa ảnh

Chạy job này khi đã đủ ba đầu vào:

- **Bảo:** ảnh dev ở định dạng thống nhất (`corpus.json`, `queries.json`, thư mục ảnh) và `labels_tune.jsonl`. **Không** đưa nhãn holdout lên.
- **Huy:** `shortlist__a0_dev_tune.jsonl` kèm `.meta.json`.
- **Thắng:** `conditions__<id>.jsonl` kèm `.meta.json`.

Các bước:

1. Tải bộ dev lên Kaggle thành **dataset riêng tư**, ví dụ `<user>/cs419-dev-multi`. Ghi nguồn ảnh và license vào `docs/report/README.md` (DR-04).

```powershell
kaggle datasets create -p <thư-mục-dev> --dir-mode zip
```

2. Đóng gói và chạy:

```powershell
py -3.14 scripts/kaggle_package.py --username <user> --name pc_a0_devtune `
    --config configs/verifier_per_condition_fp16.yaml --job verifier --scoring both `
    --shortlist <đường-dẫn>/shortlist__a0_dev_tune.jsonl `
    --conditions <đường-dẫn>/conditions__rules_v1.jsonl `
    --dev-dataset <user>/cs419-dev-multi
kaggle datasets version -p outputs/kaggle_bundle/code --dir-mode zip -m "pc_a0_devtune"
kaggle kernels push -p outputs/kaggle_bundle/kernel
kaggle kernels output <user>/cs419-cir-run -p outputs/kaggle_runs/pc_a0_devtune
```

Kernel chấm cả `holistic` lẫn `per_condition` trên cùng pool. Điểm holistic chỉ chấm một lần rồi dùng chung cho cả hai cách. Sau đó kernel chạy `eval_verifier.py --sweep` với nhãn tune.

**Gửi lại:** thư mục `out/pc_a0_devtune/`. Từ đây Claude chạy lại phần đánh giá trên CPU, chọn cách gộp và viết log thí nghiệm.

**Khi nhóm chọn A1/A2 làm ứng viên:** chạy lại Job 3 với shortlist của pool đó, giữ nguyên file điều kiện, và chỉ chấm theo **một cách đã chọn** (`--scoring holistic` hoặc `--scoring per_condition`).

## Holdout (17–18/12)

Chỉ chạy sau khi cấu hình đã khóa ngày 16/12. Pool, file điều kiện và config phải giữ nguyên, chỉ shortlist đổi sang lô holdout. Kernel không đọc nhãn holdout. Bảo chấm trên CPU bằng `eval_verifier.py --subset holdout` (không có `--sweep`).

## 4. Ước lượng chi phí

Số lượt gọi model = số query × số ứng viên × (1 + số điều kiện trung bình, khi chấm per_condition).

| Ví dụ | Lượt gọi | Ở 4 lượt/s (RTX 4050, bf16) |
| --- | ---: | ---: |
| 100 query CIRR, holistic | 5.000 | ~21 phút |
| 120 query dev, 2,5 điều kiện/query, `both` | 120 × 50 × 3,5 = 21.000 | ~1,5 giờ |

Tốc độ T4 fp16 chưa biết. Job 1 đo con số này. Hai T4 chạy song song nên thời gian thực tế xấp xỉ một nửa con số trên. Nếu một job vượt khoảng 9 giờ, chia thành nhiều lần chạy: mỗi lần dùng một shortlist con theo nhóm, cùng `--batch`, khác `--name`.

## Lỗi thường gặp

| Thông báo | Cách xử lý |
| --- | --- |
| `FallbackModelError` | Kernel không tải được Qwen. Kiểm tra internet của kernel đã bật chưa |
| `uses bfloat16 but ... capability < 8.0` | Bạn đang dùng config bf16. Đổi sang `verifier_per_condition_fp16.yaml` |
| `was scored with another config or shortlist; use a new --batch` | Bạn đã đổi config hoặc shortlist. Đặt `--name` hoặc `--batch` mới |
| `content differs from ... .meta.json` | File bàn giao bị sửa sau khi tạo. Yêu cầu người tạo xuất lại |
| `STRICT RULE VIOLATION ... PinPoint` | Đúng như thiết kế: không chấm hay tune trên PinPoint (DR-02) |
