# CIRR val ngày 18/12 · ba pipeline của Huy

Các bản này phục vụ nghiên cứu. Điểm pilot được dùng để chọn cấu hình, không phải điểm test ẩn. Chưa kiểm toán toàn bộ tham số của từng bản để nộp. Không dùng JSONL trực tiếp làm submission.

| Bản | Query | R@1 | R@5 | R@10 | R@25 | R@50 | mAP@10 | Overall |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [A9](a9/README.md) | 873 | 57,05 | 84,77 | 90,95 | 96,45 | 98,51 | 68,85 | 72,49 |
| [A9 + R5](direct/README.md) | 873 | 60,71 | 86,25 | 92,21 | 96,79 | 98,51 | 71,59 | 75,00 |
| [Full Fusion + R5 + S1 V1](fusion/README.md) | 873 | 61,51 | 86,48 | 92,67 | 97,14 | 98,51 | 72,21 | 75,57 |
| A9 full | 4.181 | 55,25 | 84,31 | 90,89 | 96,22 | 98,09 | 67,50 | 71,26 |

Đơn vị %. Pilot là 873 truy vấn có SHA-256 của ID ảnh tham chiếu chia 5 dư 0. Các bản có R5 chưa đo đủ 4.181 câu theo các cấu hình trên. Overall là trung bình điều hòa giữa hai tổng có trọng số của Recall và mAP tại K = 1, 5, 10, 25, 50, trọng số lần lượt 30%, 20%, 20%, 15%, 15%. Mỗi truy vấn CIRR có một ảnh đích.

## Chạy lại bằng CPU

Chạy từ gốc repo với Python 3.11 trở lên. [GitHub Release](https://github.com/qthangus78/dag-cir-4b/releases/tag/huy-cirr-20261218) chứa ba adapter và scores.npz. Lệnh fetch kiểm SHA-256 theo [manifest](sha256.json). Có thể tải tay vào artifacts/huy18 nếu cần. Không cần token Kaggle.

~~~powershell
python -m pip install "numpy>=1.26"
python kaggle/huy_retrieval/dec18/run.py fetch
python kaggle/huy_retrieval/dec18/run.py a9
python kaggle/huy_retrieval/dec18/run.py direct
python kaggle/huy_retrieval/dec18/run.py fusion
~~~

Mỗi lệnh tạo artifacts/huy18/<mode>_873.jsonl, mỗi dòng có query_id và image_ids theo thứ tự giảm dần. Để chấm, thêm --labels đường/dẫn/cap.rc2.val.json với nhãn CIRR chính thức. Replay dùng điểm đã lưu và tính lại xếp hạng. File điểm chỉ chứa ID, chỉ số và tín hiệu số, không chứa nhãn, caption hay ảnh. Có thể tải riêng scores.npz cho replay. Không tái sử dụng các điểm này cho gallery khác.

## Suy luận trên ảnh mới bằng GPU

Cài requirements.txt từ gốc repo, chạy fetch và chuẩn bị CUDA. Dùng hai model Qwen theo revision trong [config](../../../configs/shared_qwen_huy_phuc.yaml). Hugging Face sẽ tải model gốc nếu cache chưa có. Adapter chỉ áp dụng cho query A9 và bộ chấm R5. Gallery dùng embedding gốc. infer.py dùng FP16, batch 8, một ảnh tham chiếu cho mỗi query, tính lại gallery khi chạy. Đây là mã tích hợp nghiên cứu, chưa chạy end-to-end trên GPU từ checkout này. Sai khác batch, dtype và xử lý ảnh có thể đổi thứ hạng sát nhau. Dùng replay để kiểm tra bảng đã công bố.

Tạo manifest.json với ít nhất 51 ảnh khác nhau, gồm cả ảnh tham chiếu. Ví dụ rút gọn dưới đây chỉ minh họa cấu trúc. Đường dẫn ảnh tính từ vị trí manifest. Với CIRR có thể dùng nội dung split.rc2.val.json làm gallery và cap.rc2.val.json làm queries, sửa gốc đường dẫn ảnh nếu cần. Chỉ đọc pairid, reference, caption.

~~~json
{"gallery":{"img0":"images/0.png","img1":"images/1.png"},"queries":[{"pairid":"1","reference":"img0","caption":"Dog sits on gray couch."}]}
~~~

Xem lệnh suy luận ở README từng bản. Chọn tên output mới mỗi lần. infer.py không ghi đè file đã có. Full Fusion còn cần điểm ảnh + chữ của BGE từ đúng gallery và query. Các backbone không nằm trong release.
