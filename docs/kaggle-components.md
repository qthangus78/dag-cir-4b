# Tách dữ liệu, code và teacher trên Kaggle

Dataset CIRR đã upload ở `bonguynvnl/cirr-dataset` tiếp tục dùng được. Giữ ba split chính thức; tạo nhãn/augmentation chỉ đọc **train**. Val dùng đánh giá student, test1 không có nhãn công khai. Không đưa PinPoint vào workflow này.

Code nằm riêng ở `bonguynvnl/cirr-code`. Tạo ZIP nhỏ rồi tạo version mới của Dataset code:

```powershell
python scripts/package_kaggle_components.py --component code --output-dir outputs/kaggle_code_teacher_plan
```

Nếu cần đóng lại dữ liệu trên máy khác:

```powershell
python scripts/package_kaggle_components.py --component data --data-dir data/CIRR --output-dir outputs/kaggle_data_new
```

Mỗi component có `component_manifest.json`, SHA-256 và định dạng 2. Script từ chối ghi đè thư mục/ZIP đã tồn tại. `--component all` đóng cả data và code. Source allowlist không chứa dataset, checkpoint, môi trường local hoặc credentials.

**Trạng thái:** bộ chạy gán nhãn BGE/Qwen 2B và các notebook thử nghiệm đã bỏ theo ADR 0007. ZIP code mới ghi `teacher_status: benchmark_only`, `teacher_entrypoint: scripts/benchmark_cirr_teacher.py` theo ADR 0008. Có [CLI benchmark teacher](teacher-benchmark.md) và [hai notebook benchmark](kaggle-teacher-runbook.md), chưa có notebook auto-label full. CLI đóng gói không còn `--runtime-from` hay `--component runtime`. Không dùng lệnh pilot cũ với code mới.

`bonguynvnl/cirr-runtime` chứa weights và wheel cho pilot cũ, không chứa teacher trong [kế hoạch mới](offline-teacher-plan.md). Giữ lại để tái lập lịch sử nếu cần; chưa cần upload lại CIRR. Các ZIP/kết quả lịch sử trong `outputs/` cũng giữ nguyên.

Teacher cần snapshot đầy đủ tải trên máy có Internet, khóa revision/license/hash rồi upload thành Dataset model riêng. RTX PRO 6000 không Internet phải đọc weights từ mount; thư viện có sẵn không đồng nghĩa đã có weights. Wheel bổ sung cần khớp Python/Linux/CUDA thực tế, tách khỏi dữ liệu và source. Tránh chép hàng chục GB weights vào working/output; kiểm quota input và đĩa trước khi upload. Chạy từng teacher ở job riêng, lưu nhãn/provenance nhỏ để nối tiếp job sau.
