# Lịch sử thử gán nhãn CIRR và ABO, 06–11/12/2026

Các lượt này là nghiên cứu offline. Lượt gán nhãn hiện hành có [runbook riêng](../research/cir-labeling-kaggle.md). Hai log tạo shortlist S1/Qwen8B giữ nguyên để truy vết 9.600 cặp. [Mining S1](2026-12-10-cirr-s1-1200-mining.md) · [Rerank Qwen8B](2026-12-10-cirr-s1-qwen8b-rerank.md)

## ABO pilot và bulk

Pilot chuẩn bị 300 ảnh catalog và 30 query nháp. RTX PRO 6000 chạy pilot 8B với 39/40 phản hồi hợp lệ và pilot 32B với 10/10. Lượt bulk có 673/680 phản hồi mới hợp lệ ở 8B và 140/140 ở 32B. Sau ghép checkpoint, các số tương ứng là 712/720 và 150/150. [Khai báo ABO](../report/README.md#dataset-ngoài-dùng-cho-pilot-nghiên-cứu-cir) · [Kaggle 8B](https://www.kaggle.com/code/thngtrnnhquc/cir-rtx6000-pilot-8b) · [Kaggle 32B](https://www.kaggle.com/code/thngtrnnhquc/cir-rtx6000-bulk-32b)

## DSG 8B v1–v5

Lượt preflight dùng CIRR và ABO. Khôi phục 53/56 phản hồi ở v4 và tái dùng 136/136 phản hồi hợp lệ từ v5 cho lượt 8B full. [Kaggle DSG 8B](https://www.kaggle.com/code/thngtrnnhquc/cir-dsg-labels-8b)

## DSG 8B full v1

Qwen3-VL 8B trên CIRR train, CIRR val và ABO pilot. Có 1.158/1.220 graph hợp lệ và 9.486/9.606 phản hồi chấm cặp hợp lệ. Snapshot CIRR train từ lượt này khóa 1.200 query dùng cho mining S1. [Output Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cir-dsg-labels-8b-full/versions/1/output) · [Log S1](2026-12-10-cirr-s1-1200-mining.md)

## DSG 32B full v1

Qwen3-VL 32B dùng lại điều kiện của 8B full. Có 1.420/1.422 phản hồi hợp lệ trong 1.250 cặp CIRR, 150 cặp ABO và 22 anchor probe. Chỉ có số đo độ hợp lệ của phản hồi trong log này. [Output Kaggle](https://www.kaggle.com/code/thngtrnnhquc/cir-dsg-labels-32b-full/versions/1/output)

## Graph v4 8B, 9B và 14B

| Lượt | Mẫu CIRR train | Graph cuối hợp schema | Chưa phát hiện lỗi quan trọng khi rà |
| --- | --- | ---: | ---: |
| Qwen3-VL 8B v4 nhánh B | 200 cụm | 198/200 | 144/200 |
| Qwen3.5 9B v4 nhánh C | Cùng 200 cụm với 8B | 198/200 | 140/200 |
| Qwen3 14B v4 nhánh B | 200 cụm mới | 200/200 | 121/200 |

Các notebook chạy text-only. 14B sinh graph đầu hợp schema ở 198/200 ca và xử lý phần còn lại qua kiểm tra. Kết quả được dùng để thiết kế graph v4 trong pilot 32B. [Output 8B](https://www.kaggle.com/code/ducphuc16/cir-graph-v4-8b/output) · [Output 9B](https://www.kaggle.com/code/thngtrnnhquc/cir-graph-v4-9b/output)

## 32B pilot chấm cặp

Qwen3-VL 32B chấm từng cặp CIRR train, dùng graph 14B và Grounding DINO để kiểm lại chi tiết. Cohort có 80 cụm và 662 cặp, gồm 640 cặp shortlist và 22 anchor probe. Kaggle cấp RTX PRO 6000 cho v1, nạp Qwen trong 736 giây. Lượt v1 dừng trước khi có manifest cuối. [Log Kaggle v1](https://www.kaggle.com/code/ducphuc16/cirr-candidate-judge-32b/versions/1/log)

## 32B shared graph v4

Thử backend vLLM và quay lại Transformers. Phiên v4 dùng cùng model 32B để chấm và sinh graph khi cần. Trong 662 cặp, 56 phản hồi lượt đầu và 96 phản hồi sau retry qua bộ kiểm. Sáu graph được duyệt, phục vụ 11 cặp đối chứng. ZIP `cirr-candidate-judge-pilot.zip` có SHA-256 `ad95dee4f9925c127f9718eeee0064e5ec56e1c24d8452e61b778f496199f6b9`. Builder Source-ID dùng ZIP này để khôi phục trích đoạn đã duyệt của năm query. [Output v4](https://www.kaggle.com/code/ducphuc16/cirr-candidate-judge-32b-shared-graph/versions/4/output)

Sau lượt chấm chính, engine 32B dùng câu sửa đổi nguyên văn để sinh một graph cho mỗi query được chọn kiểm lại. Pilot dùng prompt nhánh B 14B, bộ kiểm v4 và cơ chế phục hồi JSON. Graph đã qua kiểm được dùng để chọn câu hỏi cho lượt đối chứng. Notebook lưu checkpoint từng pha và ghi thời gian sinh graph riêng. Artifact pilot có `train_eligible: false` và `valid_for_submission: false`. Phương án [Source-ID Top 8](../decisions/0007-cirr-source-id-top8-direct.md) sau đó thay luồng sinh graph khi chấm bằng một lượt chấm trực tiếp.

## Pilot Source-ID 331 cặp

Seed 419 chọn 40/80 query từ nhóm lỗi của v4. Pilot giữ 320 cặp shortlist và 11 anchor probe. Qwen3-VL 32B Instruct BF16 dùng Transformers, giới hạn ảnh 672 px, batch 8/4 và giới hạn 900/350 token. Builder khóa 54 nguồn, gồm 12 trích đoạn graph đã qua kiểm và 42 cụm tách từ câu. Lượt Source-ID qua kiểm 139/331 cặp và 150/331 sau retry, so với 38/331 và 65/331 của v4 trên cùng tập con. [Log Kaggle v2](https://www.kaggle.com/code/ducphuc16/cirr-candidate-judge-32b-shared-graph-sources/versions/2/log)

## Source-ID Top 8 có retry và kiểm lại ảnh

Kế hoạch dùng 1.200 query, 9.600 cặp shortlist và 213 anchor probe, chia mười lô. Lượt chính và retry có giới hạn 900 token, lượt kiểm lại có giới hạn 350 token và dùng Grounding DINO. Kaggle xác nhận đã hủy cả hai lô của Thắng ở phiên 1. Mã notebook cục bộ của [lô 01](../../artifacts/kaggle/cirr-candidate-judge/sources-top8-full/thang/thang-01/cirr-candidate-judge-32b-sources-top-8-thang-01.ipynb) và [lô 02](../../artifacts/kaggle/cirr-candidate-judge/sources-top8-full/thang/thang-02/cirr-candidate-judge-32b-sources-top-8-thang-02.ipynb) ghi lại cấu hình đã dùng.

## Hybrid Top 8 32B

Qwen3-VL 32B tạo và xác minh checklist cấp query rồi dùng checklist chấm tám ứng viên. Nếu checklist bị loại, query chuyển sang chấm trực tiếp. v2 dùng lại nhãn cho 40 query đủ tám cặp và giữ 1.160 query / 9.280 cặp cho hai lô. [Kaggle Thắng v2](https://www.kaggle.com/code/thngtrnnhquc/cirr-judge-hybrid-top8-32b-thang/versions/2/log) · [Kaggle Phúc v2](https://www.kaggle.com/code/ducphuc16/cirr-judge-hybrid-top8-32b-phuc/versions/2/log)

## Probe Direct trên truy vấn 5477

Ngày 11/12, nhóm chuẩn bị so sánh Qwen3-VL 8B và 32B trên tám ứng viên CIRR train của truy vấn 5477. Phiên Kaggle bị hủy trước khi có số đo. Nhóm rà trực tiếp cả tám ảnh.
