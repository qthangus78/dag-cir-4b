# ADR 0006 — Tách Dataset CIRR, runtime và code trên Kaggle

- **Ngày:** 09/12/2026
- **Trạng thái:** Giữ cách tách component; bộ runtime/notebook pilot được thay bởi [0007](0007-unrestricted-offline-teachers.md)
- **Phạm vi thay thế:** Cách đóng bundle gộp train-only trong ADR 0005; không thay phương pháp gán nhãn hoặc ngân sách model.

## Bối cảnh

Bảo đề nghị upload dữ liệu cố định riêng, source thay đổi riêng, đồng thời lưu cả CIRR train/val/test1 để tái sử dụng. Bundle gộp cũ khoảng 7,26 GB khiến sửa code phải upload nhiều dữ liệu không đổi. Kaggle RTX PRO 6000 không bật Internet.

## Quyết định

Tạo ba component độc lập, manifest định dạng 2: `cirr-dataset`, `cirr-runtime`, `cirr-code`. Mỗi component có ZIP và hash từng file, upload thành Dataset private riêng. Model và wheel Linux là runtime ổn định; code/config cập nhật bằng archive nhỏ. Notebook nhận mount hoặc ZIP, không phụ thuộc slug. Bộ CIRR chỉ chứa ảnh do mapping ba split chính thức liệt kê, annotation, caption mở rộng và tài liệu nguồn; không đưa archive nguồn lặp lại hoặc PinPoint.

Lưu nhiều split không đồng nghĩa dùng chúng để train. Auto-label giữ `split='train'`, guard, calibration/audit, nhãn unknown và kiểm tham số. Val/test1 dành cho workflow khác; test1 không có target công khai. Không thêm model neural, không đổi rule 4B.

## Hệ quả

Sau lần upload assets đầu, sửa source/config chỉ cần upload code ZIP. Đổi dependencies/model mới cập nhật runtime. Notebook/bootstrap đổi thì cập nhật notebook đang mở. Cache source thay đổi vẫn bị từ chối; tách gói giữ kiểm tra tái lập. Torch/CUDA tương thích vẫn là điều kiện có sẵn của Kaggle. Giữ bundle cũ làm lịch sử, không ghi đè ZIP Bảo đã đổi tên.
