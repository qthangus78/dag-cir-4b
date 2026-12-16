# 2026-12-16 — Fusion V2 và Holistic Verifier

Huy kiểm tra liệu trộn điểm verifier của Phúc với Fusion V2 có vượt mốc Codabench 0,6956. Dùng đúng 4.181 query và 2.297 ID ảnh của CIRR public-inputs. Chấm local bằng target_hard trên CIRR val. Tập này đã dùng để chọn cấu hình.

## Phương pháp và nguồn

Nhánh Huy sạch tại 4b52bf5 trước khi ghi log. Script thí nghiệm riêng dùng lại thứ hạng Fusion V2 không LoRA. Tái tạo điểm trước argsort và khớp top 50 từng câu với bản gốc. Nạp src và configs/shared_qwen_huy_phuc.yaml bằng git archive từ 9842e61 của Phúc. Gọi score_record cho toàn bộ 50 ảnh và fuse_record với alpha 0,8, giữ phạt ảnh gần trùng. Dùng FP16 batch 10 trên hai T4 mỗi lượt. Chia sau khi xáo thứ tự với seed 419. Không thay đổi cấu hình dựa trên điểm pilot.

| Lượt riêng tư | Câu | Overall sau trộn | Giây |
|---|---:|---:|---:|
| [Pilot](https://www.kaggle.com/code/huytrnngl/cirr-v2-holistic-pilot) | 12 | 0,725279 | 226 |
| [A](https://www.kaggle.com/code/huytrnngl/cirr-v2-holistic-a) | 2.085 | 0,705280 | 13.714 |
| [B](https://www.kaggle.com/code/messitrn/cirr-v2-holistic-b) | 2.084 | 0,709073 | 12.963 |

Từ workspace cha, chạy `python notebook/23_score_holistic16.py output/pilot16 output/holistic16a output/holistic16b`. Tính lại trên tất cả query sau khi kiểm tra ID, tập ứng viên và audit. File kết quả ngoài Git là `output/holistic16_results.json`.

## Kết quả

| Thứ hạng | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fusion V2 | 51,95% | 82,40% | 90,03% | 95,89% | 97,92% | 64,78% | 0,687947 |
| Holistic trên cùng ứng viên | 49,63% | 80,70% | 88,42% | 95,58% | 97,92% | 62,63% | 0,668672 |
| Trộn | 54,22% | 84,48% | 91,01% | 96,46% | 97,92% | 66,94% | 0,707238 |

Sau khi trộn, 444 câu lên top 1 và 349 câu mất top 1. Câu 14207 từ hạng 5 lên 1, câu 37054 từ hạng 1 xuống 2. R@50 giữ nguyên vì chỉ sắp xếp lại.

## Ngân sách và giới hạn

Shared Qwen 3.536.942.080 và adapter BGE 24.576 được đếm trực tiếp. BGE dùng kết quả lưu sẵn nên khai báo 427.616.513 theo số đo trước trong configs/p0_stage1_only.yaml. Tổng 3.964.583.169, dư 35.416.831. Stage 2 trung bình 12,62 giây/câu, P95 14,82 giây trên mỗi worker. Tái sử dụng index. TODO đo RAM/VRAM đỉnh và thời gian toàn pipeline trong một lượt tích hợp.

fallback_mode=false, valid_for_submission=false. Đây là đánh giá từ cache với ID nội bộ. Trước khi nộp cần kiểm tra pipeline tích hợp, xuất ID theo phase và xác thực ZIP. Chưa nộp lên server.

## Lượt xuất Public Test từ điểm thô

[Kiểm tra BGE trên Kaggle](https://www.kaggle.com/code/huytrnngl/cirr-bge-exact-audit) nạp BAAI/BGE-VL-large tại revision 40fb48217f521df22a2a5bf15edd52ed1146ef05. PyTorch 2.11.0 CPU đo 427.616.513 tham số. Cộng Shared Qwen và adapter được 3.964.583.169 tham số. Dùng cùng một encoder Qwen cho hướng dẫn gốc và Skills V2. Hai decoder Qwen dùng chung khối thị giác và bảng embedding token.

Chạy `python kaggle/huy_retrieval/export_public.py` ở gốc repo trong workspace chứa cache. Lượt xuất dùng điểm Stage 1 và xác suất của 50 ứng viên để tính lại thứ tự qua fuse_record. Kiểm tra từng câu với public-inputs.zip, xác minh thứ hạng với benchmark và lưu mã băm nguồn trong pipeline_diagnostics.json. Chỉ file codabench_submission.zip được gửi lên Training – Public Test sau khi kiểm tra.
