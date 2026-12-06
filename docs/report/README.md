# Báo cáo kỹ thuật: checklist làm việc

Hạn nộp **31/12/2026**, cùng với source code. Chiếm 40% điểm (tài liệu) và tối đa +20% (bonus). Mã yêu cầu tham chiếu `../requirements.md`.

## Bắt buộc phải có

- [ ] **Tính nguyên gốc** (RR-01): đóng góp của nhóm so với baseline và các phương pháp có sẵn
- [ ] **Phân tích** (RR-02): thực nghiệm và ví dụ thành công/thất bại cụ thể (dữ liệu, bài toán, điểm mạnh, điểm yếu)
- [ ] **So sánh baseline** (RR-03): ít nhất bằng các baseline ở Slide 4
- [ ] **Chất lượng truy hồi** (EV-04, EV-05): mAP và Recall tại K = 1, 5, 10, 25, 50 cùng `Overall_Score` theo Slide 7
- [ ] **Pipeline diagnostics** (RR-04): từng model, license, số tham số **chính xác** (`exact_pytorch`), tổng ≤ 4B
- [ ] **Hiệu năng** (RR-05): bộ nhớ đỉnh, độ trễ trung bình mỗi truy vấn, phần cứng và thiết lập
- [ ] **Chi phí indexing** báo cáo tách riêng khỏi độ trễ truy vấn (RR-06)
- [ ] **Khai báo dataset ngoài** (RR-07), xem bảng bên dưới
- [ ] **Khai báo công cụ AI** (RR-08), xem bảng bên dưới
- [ ] **Trích dẫn** mọi nguồn bên ngoài (RR-09)
- [ ] **README** tái lập được mọi con số đã báo cáo (RR-10); thử trên máy sạch
- [ ] Phân tích kết quả private test (PinPoint) khi được công bố (EV-03)
- [ ] Bonus: phần viết + demo (video / web app) (§9)

## Dataset ngoài dùng để train hoặc fine-tune (DR-04)

| Dataset | URL | License | Dùng cho | Người kiểm tra / ngày |
| :--- | :--- | :--- | :--- | :--- |
| CIRR | https://www.zheyuanliu.me/CIRR/ | Chú thích: MIT (repo CIRR). Ảnh: NLVR2, điều khoản nghiên cứu của NLVR2 (TODO: xác nhận) | Train, đánh giá val và public test theo gói dữ liệu Codabench. Bản dùng trên máy tải ngày 25/11/2026 từ mirror Kaggle `anhngzv/cirr-cir`; nhãn "apache-2.0" của mirror không phải license của ảnh. Số lượng khớp bản chính thức: val 4.181 truy vấn / 2.297 ảnh, test1 4.148 / 2.315, train 28.225 truy vấn / 16.939 ảnh, không thiếu ảnh nào | TODO |

## Công cụ AI đã dùng (RR-08)

| Công cụ | Dùng để làm gì | Ai dùng |
| :--- | :--- | :--- |
| Claude Code | Dựng cấu trúc tài liệu/agent, viết guard chống rò rỉ PinPoint và chế độ nghiêm ngặt cho fallback (24/11/2026) | |
| Claude Code | Rà soát tài liệu SOTA, spike Qwen3.5-0.8B làm bộ viết lại, tải CIRR và chạy baseline P0 (25/11/2026) | |
| Codex | Hỗ trợ phân công, thiết kế holdout theo cụm ảnh, triển khai prototype RRF và kiểm ZIP, chạy đối chứng gate và pilot CIRR (03/12/2026) | |
| Codex | Đối chiếu slide mới, cập nhật metric, bộ xuất và kiểm tra ZIP public test (06/12/2026) | |
