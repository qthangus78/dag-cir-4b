# Sinh dữ liệu CIRR offline trên Kaggle

Luồng CIRR train ban đầu dùng 1.200 query đã khóa. S1 tạo pool 20 ảnh, Qwen8B chọn shortlist 6+2, Qwen3-VL 32B Source-ID Direct đề xuất nhãn cho 9.600 cặp. Mẫu 450 query val phục vụ rà nhãn bổ sung cho đánh giá có roster và output riêng. [Quyết định mining](../decisions/0005-cirr-s1-offline-review.md) · [Quyết định chấm](../decisions/0007-cirr-source-id-top8-direct.md)

## Đầu vào đã khóa

**Sau khi dọn ngày 15/12**, builder mặc định đọc hai tệp trong ZIP cục bộ `outputs/artifact_archive/artifacts-2026-12-09.zip`. Nó chuẩn hóa xuống dòng CRLF thành LF trên bản tạm, kiểm tra SHA-256 theo lượt S1 v4 và giữ thứ tự 1.200 truy vấn CIRR train. Các dòng ABO trong bản sao không thuộc đầu vào S1. Máy khác có thể truyền `--cohort` trỏ đến thư mục snapshot gốc có `queries.jsonl` và `manifest.json`. Để kiểm tra kết quả đã lưu, dùng trực tiếp đoạn mã cuối mục 1.

| Đầu vào | Vị trí |
| --- | --- |
| Ảnh và metadata CIRR train | `data/CIRR` |
| Cohort đầu vào S1 | `queries.jsonl` và `manifest.json` dưới `artifacts/kaggle/cir-dsg-labels-full/cpu-resume-check/mining/` bên trong ZIP |
| Pool S1 v4 đã tải | `queries.jsonl`, `s1_top20.jsonl` và `manifest.json` dưới `artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/` |
| Index S1 train để mining query mới | `gallery_index/gallery.faiss` và `gallery_index/index_metadata.json` dưới pool S1 v4. Builder mining query khó đóng gói lại index này. |
| ZIP shortlist Qwen8B đã xác minh | `artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip` |
| Metadata cohort pilot | `artifacts/kaggle/cirr-candidate-judge/judge-cohort.json` |
| ZIP v4 có trích đoạn đã qua kiểm | `artifacts/kaggle/cirr-candidate-judge/shared-graph-v4-output/cirr_candidate_judge/dbd21d0dbbadde4e/cirr-candidate-judge-pilot.zip` |

Hai file cohort giữ thứ tự query của snapshot DSG cũ. Builder đối chiếu ID, ảnh tham chiếu, câu sửa và `target_hard` với CIRR train. Luồng mining và chấm dùng guard của repo để kiểm tra split và ảnh chỉ dùng đánh giá.

## 1. Mining S1 và rerank Qwen8B

Chạy từ thư mục gốc. Builder tạo hai bundle CPU `inputs-s1`, `inputs-rerank` để chuẩn bị weights và wheel, cùng hai bundle GPU `s1`, `rerank` chạy private và Internet Off. S1 dùng FAISS FlatIP, loại ảnh tham chiếu và xuất `cirr_s1/s1_top20.jsonl`. Qwen8B chấm đủ 20 ảnh mỗi query, giữ sáu ảnh đầu theo điểm Qwen rồi lấy hai ảnh còn lại có thứ hạng S1 tốt nhất trong top 10 gốc.

```powershell
$bundle = 'artifacts/kaggle/cirr-s1-mining-qwen8b'
python kaggle/build_cir_s1_mining_notebooks.py --bundle-dir $bundle --s1-batch-size 12 --rerank-batch-size 8
kaggle -W kernels push -p "$bundle/inputs-s1" --timeout 3600
kaggle -W kernels push -p "$bundle/inputs-rerank" --timeout 3600
```

Sau khi hai notebook chuẩn bị hoàn tất, chạy notebook S1 rồi rerank theo thứ tự và lưu kết quả theo phiên. Khi dựng lại rerank với pool có sẵn, truyền `--s1-manifest` trỏ tới manifest của pool để kiểm tra SHA-256. Đoạn mã dưới đây đối chiếu ZIP đã lưu với manifest S1 v4 trên máy.

```powershell
$check = @'
import sys
from pathlib import Path

sys.path.insert(0, "kaggle")
from cir_labels_core import file_hash, read_json
from check_cir_s1_mining import verify_zip

s1 = Path("artifacts/kaggle/cirr-s1-mining-status-v4/cirr_s1/manifest.json")
archive = Path("artifacts/kaggle/cirr-s1-mining-qwen8b/download/cirr-s1-mining-review.zip")
print(verify_zip(archive, read_json(s1)))
print(file_hash(archive))
'@
$check | python -
```

ZIP đã kiểm có đúng model Qwen8B, 1.200 query, 24.000 cặp rerank và 9.600 ứng viên. Bộ kiểm đối chiếu CSV với JSONL và tính lại cách chọn 6+2. Giữ manifest S1 của chính lượt đã tạo ZIP. [Log S1](../experiments/2026-12-10-cirr-s1-1200-mining.md) · [Log Qwen8B](../experiments/2026-12-10-cirr-s1-qwen8b-rerank.md)

## 2. Build và chạy Source-ID 32B

```powershell
python kaggle/build_cir_candidate_judge.py --sourced-full
```

Builder khóa SHA-256 `a7d9a5dbf28fa39a8a08e019092a9c81d983bd78999477970e48fbe2e0fe0f31` cho ZIP shortlist hiện hành. Kết quả rerank mới cần được kiểm và khóa lại cùng cohort cho lượt chấm mới. Builder cũng kiểm snapshot CIRR train và checksum trong ZIP pilot. Trích đoạn graph được dùng cho năm query. Các query còn lại dùng cụm nguyên văn tách từ câu modification. [Nguồn graph](../experiments/2026-12-06-cir-labeling-pilots.md#32b-shared-graph-v4)

Mười bundle dưới `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct-rebuild/` có 120 query và 960 cặp mỗi lô. Dùng `shards.json` để chọn thư mục và tài khoản. Khi khởi chạy trên Kaggle, dùng `--accelerator NvidiaRtxPro6000 --timeout 21600`. Notebook private, Internet Off, dùng Qwen3-VL 32B Instruct BF16 qua Transformers. Lượt ID nguồn và lượt trực tiếp đều có trần 900 token. Cặp có phản hồi lỗi hoặc chưa quyết định mới chạy lượt trực tiếp. Nếu lượt trực tiếp trả U hoặc sai định dạng, runtime dùng xác suất token A/B từ cùng lần sinh. Cặp có xác suất không đạt kiểm tra được lưu để thử lại khi tiếp tục.

Từ lô Phúc 03, prompt direct chỉ cho chọn B nếu trích được yêu cầu trong modification và chỉ ra dấu hiệu ảnh ứng viên vi phạm yêu cầu đó. Prompt chấp nhận khác biệt ngoài yêu cầu và dùng U khi chi tiết quyết định bị che hoặc nằm ngoài khung hình. Bộ kiểm vẫn đọc nhãn A/B/U ở dòng đầu và phần giải thích một dòng sau nhãn. [Nhật ký Phúc 03](../experiments/2026-12-11-cirr-direct-evidence-prompt.md)

## Tiếp tục lô đã chạy

Giữ bản `.ipynb` đã dùng để chạy, cùng `kernel-metadata.json`. Cấu hình và mã đóng gói tạo dấu vân tay cho `run_id`. Khi tiếp tục, gắn một dataset private chứa cây `cirr_candidate_judge/<16-ký-tự-đầu-của-run-id>/run/`, gồm `run_config.json` và các thư mục `first_pass/`, `direct/`, `direct_errors/` hiện có.

```powershell
$original = 'artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/thang/thang-01'
python kaggle/build_cir_candidate_judge.py --resume-bundle $original --resume-checkpoints-dataset OWNER/SLUG
```

Lệnh chép nguyên notebook và thêm dataset vào metadata trong `sources-top8-direct-resume/`. Runtime kiểm tra `run_id`, dùng lại checkpoint hợp lệ theo `pair_id` và chạy tiếp cặp còn thiếu. Giữ các bundle lịch sử `sources-top8-direct/` để phục hồi những lượt đã khởi chạy từ đó.

Ba lô v1 trong thư mục lịch sử dùng trần 96 token ở lượt trực tiếp. Quy trình tiếp tục bằng bundle gốc dùng lại cấu hình v1 theo `run_id`. Số đo lỗi và độ phủ của v1 thuộc cấu hình đó. [Kết quả v1](../experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md)

## Sinh dữ liệu đề xuất

### Nhãn gốc trong ZIP Kaggle

Đơn vị chấm là một ảnh ứng viên của một query CIRR train, gắn với ảnh tham chiếu và câu modification nguyên văn. Mỗi dòng trong `proposals.jsonl` của ZIP Kaggle có `pair_id`, `query_id`, `reference_id`, `candidate_id` và thông tin nguồn chọn ứng viên.

| Bước | Dữ liệu tạo ra |
| --- | --- |
| S1 | `queries.jsonl` giữ thứ tự cohort. `s1_top20.jsonl` lưu 20 ảnh mỗi query. Index gallery và manifest lưu thông tin truy vết. |
| Qwen8B | `reranked_top20.jsonl` ghi điểm trên toàn pool. `candidates.jsonl` và `candidates.csv` ghi tám ảnh mỗi query, thứ hạng S1, điểm Qwen và nhánh chọn. |
| Source-ID 32B | `proposals.jsonl` ghi nhãn ảnh và kết quả kiểm từng cặp. `ranking_proposals.jsonl` ghép đề xuất dương với đề xuất âm của cùng query. |

Trong `proposals.jsonl`, `visual_label` lưu nhãn model. `proposed_label` giữ `positive` cho ảnh đích chính thức khi ảnh đó nằm trong shortlist. Nếu model chấm ảnh đích âm, cặp được đánh dấu `anchor_conflict` và `manual_review`. Khi sinh cặp ranking, runtime bỏ qua trường hợp cần rà hoặc có xung đột anchor. Thành viên âm phải có nhãn `negative` hoặc `hard_negative` và không bật `exclude_from_negative`.

Notebook xuất `cirr-candidate-judge-top8.zip` với `proposals.jsonl`, `ranking_proposals.jsonl`, `run_config.json` và manifest có checksum. Với lô hoàn tất, kiểm `status: complete` và đối chiếu số `pair_id` duy nhất với `pair_count`, `complete_pair_count` và danh sách cặp của cấu hình lô. Mỗi query có tám cặp gốc, tương ứng 928, 960 và 1.920 cặp ở các lô 116, 120 và 240 query. Khi gộp các lô của bản rebuild, dùng `shards.json` để đối chiếu danh sách lô, kiểm checksum và xác minh đủ 9.600 cặp duy nhất. Lô chưa đủ giữ `incomplete_pair_ids`. `first_pass_valid_rate` đo tỷ lệ qua bộ kiểm, `complete_pair_count` đo độ phủ nhãn. Độ chính xác cần bộ nhãn đối chiếu.

Artifact giữ `train_eligible: false` và `valid_for_submission: false`. Theo [ADR 0010](../decisions/0010-offline-label-distillation.md), `scripts/export_cir_review.py` lấy các phán quyết dương cuối trên train để tạo bản nghiên cứu riêng `data/cirr_distill/`. Không lấy âm khó từ teacher. [ADR 0015](../decisions/0015-offline-labeling-approval.md) ghi nhận TA cho phép dùng mô hình lớn để gán nhãn train ngoại tuyến. [Câu hỏi mở](../requirements.md#11-câu-hỏi-mở-cần-hỏi-ta) · [Khai báo trong báo cáo](../report/README.md#sinh-dữ-liệu-đề-xuất-offline)

### Bản rà đã gộp ảnh trùng

Trang `/cirr-review` đọc shortlist gốc và các kết quả chấm đã tải. Trang gộp ứng viên có pixel RGB giống hệt trong cùng query, vì vậy mỗi query hiển thị tối đa tám ứng viên. Khi gộp, ưu tiên ID ảnh đích chính thức rồi đến ID có hạng reranker cao nhất. Thứ tự ưu tiên nhãn là `positive > uncertain > hard_negative > negative`.

Với cohort 1.200 query, trang áp dụng lần lượt lượt chấm Top 8, Checklist retry từ `cirr-hard-anchor-v1/historical-output/` và Direct-first từ `cirr-anchor-rejudge-kim-pending/`. Mỗi lượt chấm lại lấy cả phán quyết 32B và nhãn đề xuất của ZIP khớp shortlist. Phán quyết và nhãn của lượt mới nhất được dùng cho bộ lọc và gộp ảnh. Mở chi tiết phán quyết 32B để xem các lượt trước.

Chạy `python -m app.cirr_review` để ghi `artifacts/cirr_review_dedup/proposals.jsonl`. Mỗi dòng là một ứng viên đại diện với danh sách `reference_ids` và các ID đã gộp trong `duplicates`. Trường `visual_label` ghi phán quyết 32B mới nhất của ảnh đại diện. Trường `source_proposed_label` ghi nhãn đề xuất của lượt đó trước khi gộp ảnh và `proposed_label` ghi nhãn sau gộp. Trường `judgment_history` giữ các lượt theo thứ tự thời gian cho cả ảnh đại diện và ID đã gộp. Bản xuất dùng để rà ảnh và giữ hai cờ `train_eligible: false` và `valid_for_submission: false`. Để tiếp tục một lô Kaggle, dùng các tệp checkpoint của lô theo [hướng dẫn tiếp tục](#tiếp-tục-lô-đã-chạy).

## Rà nhãn bổ sung trên CIRR val

Builder `python kaggle/build_cir_val_mining.py` khóa 450 query từ 450 `img_set` khác nhau. Notebook tìm trên gallery val đủ 2.297 ảnh, chấm 9.000 cặp bằng Qwen8B và xuất 3.600 dòng shortlist 6+2. Gói đã kiểm, roster và `review-candidates.jsonl` nằm dưới `artifacts/kaggle/cirr-val-s1-rerank8b-450/`. [Kết quả, checksum và script kiểm](../experiments/2026-12-12-cirr-val-s1-rerank8b-450.md)

Builder `python kaggle/build_cir_val_candidate_review.py` đọc các artifact đã kiểm và đóng gói sáu shard trong `artifacts/kaggle/cirr-val-checklist-retry-32b-450/`. Tổng đầu vào là 3.194 ứng viên và 450 `target_hard` đối chứng. Judge có tối đa hai retry checklist sau lượt checklist đầu và xuất `supplemental_positive_proposals.jsonl` để rà. Dùng `target_hard` gốc cho metric CIRR chuẩn. Chỉ đưa nhãn bổ sung đã xác nhận vào phép đo mở rộng. [Cấu hình và tiến độ sáu shard](../experiments/2026-12-12-cirr-val-checklist-retry-450.md)

## Vị trí output và checkpoint

| Loại | Vị trí và cách dùng |
| --- | --- |
| Bundle | `sources-top8-direct-rebuild/` chứa notebook để khởi chạy. `sources-top8-direct/` giữ bundle gốc cho lô đã chạy. |
| Checkpoint đã tải | `artifacts/kaggle/cirr-candidate-judge/sources-top8-direct/verified-output/<lô>/v1/` chứa `kaggle.log`, `download_inventory.json` và cây `cirr_candidate_judge/<run-id-prefix>/run/`. |
| ZIP đề xuất cuối | Tìm `cirr-candidate-judge-top8.zip` trong output Kaggle của lô có manifest `complete`. Ba lô v1 đã kiểm hiện có checkpoint và chưa có ZIP cuối. |
| Kết quả baseline/demo | Các lượt P0/P1 và holdout nằm trong `outputs/`. Chạy `python scripts/run_demo_check.py` để tạo lại `outputs/demo_verification/`. |

[Kết quả ba lô v1](../experiments/2026-12-11-cirr-candidate-judge-sources-top8-direct.md#chi-tiết-lỗi-của-ba-lô-v1)
