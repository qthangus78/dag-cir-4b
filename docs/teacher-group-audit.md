# Tập kiểm chứng theo nhóm ảnh và batch cho RTX6000

> Workflow l?ch s?: t?o notebook theo l?nh generator trong t?i li?u n?y khi c?n; file sinh ra ? `outputs/legacy_notebooks/`. Hai notebook hi?n h?nh xem [b? c?c workspace](workspace-layout.md).

Tập mới chỉ CIRR **train**, không dùng PinPoint. Mục tiêu đo khả năng khớp protocol trên các thành phần ảnh không giao với development có log; không chứng minh nhãn semantic đúng tuyệt đối. Không thay model, prompt v2, độ phân giải hoặc trần512 token sau khi xem kết quả.

## Kết quả đã kiểm ngày10/12

Bảo đã chạy xong đủ512 nhóm/1024 cặp; [review và bằng chứng](experiments/2026-12-10-qwen32b-group-audit-review.md). Khớp protocol801/1024 (78,22%), positive precision379/449 (84,41%), recall379/512 (74,02%).47 unknown gồm38 lỗi JSON,5 lỗi label/status và4 unknown hợp lệ. Parser giữ lỗi thành unknown đúng thiết kế; không sửa output theo nhãn tham chiếu.

Batch16,64 batch,0 OOM; inference904,039s,1,133 cặp/s; peak allocated/reserved67,073/68,213GiB. Bộ hiệu chỉnh đã thử đủ2/4/8/16 trên development và chọn16. Trần86GiB không phải mục tiêu cấp phát: cấu hình chưa thử batch lớn hơn16 nên còn VRAM dư. Muốn đo32/48/64 thì dùng benchmark development riêng, không sửa policy trong manifest này.

CRC, source/config/prompt/manifest/selection hash, dữ liệu local và metric tính lại đều khớp. **Không cần upload code hoặc chạy lại audit.** Tập512 nhóm hiện đã được xem; giữ nguyên manifest để truy vết, không dùng lại làm kiểm chứng mới sau khi tối ưu phương pháp. Đây chưa phải bằng chứng nhãn semantic sạch hoặc student tốt hơn. Các bước chạy bên dưới dành cho tái lập.

## Tập đã chuẩn bị

- Manifest `configs/audits/cirr_train_group_audit_v1.json`, SHA256 `88239cf079846e34fd8a30ddfceb3eab45c8255e39a701e90df2003def9f85c4`.
- 512 thành phần liên thông khác nhau, mỗi thành phần1 query, mỗi query1 target và1 distractor protocol: **1024 cặp**. Chọn bằng seed20261210, không xem output teacher của tập mới.
- Quét16 nguồn development đang lưu: các ZIP Kaggle v1/v2/retry, JSONL local teacher và candidate/pseudo-label của pilot cũ. Loại302 ID ảnh đã ghi nhận và toàn bộ28 thành phần liên thông chứa chúng.
- Thành phần nối reference, mọi `img_set.members`, target_hard và các ID trong target_soft, trên toàn bộ train. Hash toàn16.939 ảnh để gộp các ID có cùng byte; có207 ID dư do trùng byte. Sau gộp có765 thành phần.
- Reserve5115 ảnh và7833 query thuộc các thành phần audit, không chỉ512 query được chấm. Danh sách đầy đủ có trong manifest, dùng khi tách tập cho bước train/audit sau này. Không đăng ký toàn CIRR train thành eval-only hoặc thay guard PinPoint.
- Chỉ chứng nhận độc lập với đầu vào **có log hiện tại** và theo ID/ảnh trùng byte. Không chứng nhận lượt cũ thiếu log, nội dung pretrained của model hoặc ảnh near-duplicate ngữ nghĩa khác byte. Đây là group-uniform sample, không phải random query-uniform toàn CIRR.

Khi chạy Kaggle, bộ chạy kiểm hash manifest, method đã khóa, metadata CIRR, đồ thị nhóm và hash mọi ảnh trong context audit/development (14398 ảnh). Vì thế bước chuẩn bị có thể mất thời gian; có heartbeat. Không đổi/ghi đè manifest sau khi xem kết quả. Tập này trở thành đã-xem sau lần audit đầu, không dùng để lặp tối ưu prompt rồi gọi là audit mới.

## Tận dụng VRAM

Weights32B BF16 chiếm khoảng62GiB cố định. Không cần cấp phát bộ nhớ giả hoặc ép dùng đủ96GB. Notebook hiệu chỉnh **batch2/4/8/16 trên16 cặp development đã thấy**, không dùng ảnh/kết luận audit để chọn batch. Chọn batch lớn nhất thử được với peak allocated≤86GiB và free-after-batch≥6GiB. Đây là chính sách chừa khoảng trống, không đảm bảo peak thực trên mọi batch.

Giữ nguyên ảnh/prompt/dạng số/token budget. Decoder dùng left padding, tách EOS/padding để đếm token từng câu trả lời và kiểm mapping image grids về đúng cặp. Batch có thể làm thay đổi phép toán floating-point và vài output greedy; không hứa byte-identical với batch1.

Nếu một batch audit OOM, chỉ chia đôi batch và thử lại, giữ thứ tự và đúng model/đầu vào. Không giảm độ phân giải, đổi nhãn, đổi prompt hoặc quantize. Batch1 vẫn OOM thì dừng. Mọi OOM và thời gian thất bại được báo, không che phần chi phí này. Không dùng schema retry trong audit.

Report ghi batch thực được chọn, bảng calibration/VRAM, từng batch thành công, OOM và throughput cặp/giây. Latency từng row là **thời gian hoàn tất chung của batch**, không phải thời gian batch chia số cặp. Tính throughput bằng tổng wall-time batch (có thất bại), không cộng các latency row trùng nhau. Calibration, checksum, load và warmup tách khỏi inference. Peak PyTorch allocated/reserved không phải toàn bộ VRAM hệ thống.

## Chạy trên Kaggle

1. Cập nhật `cirr-code` bằng `outputs/kaggle_teacher_group_audit_v5/cirr_code.zip`.
2. Import `outputs/legacy_notebooks/cirr_teacher_group_audit_rtx6000.ipynb`, chọn RTX PRO6000 96GB, Internet OFF.
3. Giữ4 Dataset cũ: CIRR, code, teacher-deps và weights32B. **Không upload lại ảnh, weights hoặc wheelhouse**; manifest nhỏ đã có trong ZIP code.
4. Giữ `CONFIG_NAME='configs/teacher_group_audit.yaml'`, `LIMIT_QUERIES=None`, `MODEL_PATH=None` (auto-detect). Không dùng `--limit-queries` để cắt manifest.
5. Run All. Kiểm manifest → preflight → checksum model → batch calibration/warmup bằng development → audit512 nhóm. Tải ZIP kết quả cuối, gồm cả bản manifest để truy vết.

Prompt v2/no-retry là phương pháp đã chọn **trước** audit; không so v1/v2/retry trên cùng tập mới rồi chọn bản tốt nhất mà vẫn gọi đó là kiểm chứng độc lập. Benchmark32B/batch16 trên96GB đã hoàn tất như phần kết quả ở đầu; benchmark local RTX5060 chỉ kiểm hoạt động, không dùng để suy thông lượng hoặc peak VRAM của RTX6000.

## Chuẩn bị lại trên máy local

```powershell
python scripts/prepare_teacher_group_audit.py --data-dir data/CIRR --groups 512
python kaggle/build_teacher_notebooks.py
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_teacher_group_audit_v5
```

Manifest đã tồn tại thì preparer từ chối ghi đè; lệnh đầu là lệnh đã dùng, không cần chạy lại. Kiểm chứng preparation ở `outputs/teacher_group_audit_preparation.json`, kiểm manifest ở `outputs/teacher_group_manifest_validate.log`; kiểm ZIP kết quả ở `outputs/kaggle_group_audit_review.json`. Đọc review512 nhóm trước khi quyết định nhãn bổ sung/student; đây chưa phải bộ auto-label full hoặc semantic ground truth độc lập.
