# Schema bàn giao giữa các thành viên (v1)

**Trạng thái:** v1 do Phúc soạn ngày 11/12/2026. Bốn câu hỏi mở của bản nháp v0 đã được chốt ở [§5](#5-quyết-định-đã-chốt). Code đọc, ghi và kiểm tra nằm ở `src/data/handoff.py`, test ở `tests/test_verifier_per_condition.py`. Nguồn yêu cầu: [kế hoạch ba tuần §4](../three-week-execution-plan.md#4-phân-công-và-bàn-giao-song-song).

| File | Người tạo → người dùng | Một dòng là | Lớp trong code |
| --- | --- | --- | --- |
| `shortlist__<pool_id>.jsonl` | Huy (A0), Thắng (A1/A2) → Phúc, Khoa | một query | `ShortlistEntry` |
| `conditions__<splitter_config_id>.jsonl` | Thắng → Phúc | một query | `ConditionSet` |
| `verifier__<batch>_<scoring>.jsonl` | Phúc → Khoa | một cặp (query, ứng viên) | `VerifierScore` |
| `labels__<manifest>.jsonl` | Bảo → cả nhóm | một query | `DevLabel` |

## Quy ước chung

- Định dạng **JSONL, UTF-8**, mỗi dòng một bản ghi, `schema_version = "v1"`. ID ảnh và `query_id` luôn là **chuỗi**.
- Mỗi file có một file đi kèm `<file>.meta.json`, tạo bằng `write_meta()`. File meta ghi `sha256` của nội dung, `n_records`, thời điểm tạo và nguồn gốc (config, commit, manifest). Bên nhận gọi `check_meta()`, và file nào bị sửa sau khi ghi meta sẽ bị từ chối.
- `config_id` là fingerprint 16 ký tự hex do code sinh ra (`stage1_fingerprint` hoặc `verifier_fingerprint`). Không tự đặt tay.
- Một file shortlist chỉ chứa **một** `pool_id`. Cache verifier có thể chia thành nhiều shard (`_shardI-of-N`), và script đánh giá gộp lại.
- Trường không có dữ liệu ghi `null` chứ không bỏ trường. Bên đọc kiểm tra kiểu và ràng buộc của từng bản ghi rồi báo lỗi ngay ở ranh giới bàn giao.

## 1. Shortlist (Huy, Thắng → Phúc, Khoa)

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `pool_id` | str | Ví dụ `a0_dev_tune_b01`. Phúc và Khoa trỏ tới pool bằng khóa này |
| `query_id` | str | |
| `reference_ids` | list[str] | **Đúng thứ tự** ảnh A, B, … như trong query |
| `modification_text` | str | Câu gốc, chưa chuẩn hóa. Verifier tự chuẩn hóa giống pipeline |
| `gallery_id` | str | Mã kho ảnh hoặc index. Phải khớp giữa các pool được so với nhau |
| `method` | `"A0"` \| `"A1"` \| `"A2"` | |
| `route` | `"composed"` \| `"branches"` | `composed` khi chỉ nhánh ghép chung chạy (A0, query một ảnh, A2 rơi về ghép chung). `branches` khi có thêm nhánh theo từng ảnh |
| `config_id` | str | |
| `candidates[]` | list | Tối đa 50, `rank` = 1..n theo đúng thứ tự trong list |
| `candidates[].id` | str | Không trùng, không phải ảnh tham chiếu của query |
| `candidates[].rank` | int | Thứ tự shortlist (A1/A2: thứ tự sau RRF) |
| `candidates[].cosine` | float | Cosine với **truy vấn ghép chung**. Phương án nào cũng dùng giá trị này để trộn điểm |
| `candidates[].rrf` | float \| null | `null` với A0 |
| `candidates[].max_ref_sim` | float \| null | Cosine lớn nhất với một ảnh tham chiếu, dùng cho phạt ảnh nhân bản (`clone_penalty`). Giá trị `null` sẽ tắt phạt cho ứng viên đó |
| `retrieval_ms` | float \| null | Thời gian mã hóa query và tìm kiếm |
| `branch_ranks` | obj \| null | Chỉ A1/A2. `{"composed": [...], "ref:<reference_id>": [...]}`: hạng của từng ứng viên trong mỗi nhánh, cùng thứ tự với `candidates`, `null` nếu nhánh không trả về ứng viên đó |

Huy có thể chuyển cache `run_retrieval.py --phase stage1` sang định dạng này bằng `scripts/stage1_to_shortlist.py`.

## 2. Tách điều kiện (Thắng → Phúc)

Mỗi dòng ứng với một query. File này **không phụ thuộc pool**, nên cùng một file dùng được cho A0, A1 và A2.

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `query_id` | str | |
| `status` | `"ok"` \| `"ambiguous"` | `ambiguous` thì truy hồi đi đường ghép chung và verifier chấm tổng thể |
| `ambiguous_reason` | str \| null | Bắt buộc khi `ambiguous`. Dùng mã cố định, ví dụ `single_reference`, `no_reference_cue`, `parse_error` |
| `source` | `"auto"` \| `"gold"` | `gold` = điều kiện do Bảo viết, **chỉ để chẩn đoán trên dev, không bao giờ đi vào bản nộp**. Script chấm chỉ nhận file gold khi có `--gold-diagnostic`, và `eval_verifier.py` không cho chạy `--sweep` trên điểm gold |
| `splitter_config_id` | str | Phiên bản quy tắc tách. `conditions_ref` = `<splitter_config_id>/<source>` |
| `conditions[]` | list | Rỗng khi `ambiguous`. Khi `ok` phải có ít nhất một điều kiện bắt buộc |
| `conditions[].cond_id` | str | `c1`, `c2`, … duy nhất trong query |
| `conditions[].reference_id` | str \| null | Ảnh mà điều kiện lấy thông tin. Phải thuộc `reference_ids` của query. `null` = điều kiện chung |
| `conditions[].text` | str | Câu ngắn tiếng Anh, **viết ở dạng khẳng định** (xem §5, Q2) |
| `conditions[].required` | bool | `false` = sở thích mềm |
| `conditions[].negated` | bool | `true` = thuộc tính trong `text` phải **vắng mặt** |

```json
{"schema_version":"v1","query_id":"dev-0012","status":"ok","ambiguous_reason":null,"source":"auto","splitter_config_id":"rules_v1","conditions":[{"cond_id":"c1","reference_id":"img_a","text":"the chair has the same shape as in this image","required":true,"negated":false},{"cond_id":"c2","reference_id":"img_b","text":"the chair has the same color as in this image","required":true,"negated":false},{"cond_id":"c3","reference_id":null,"text":"there is a cushion","required":true,"negated":true}]}
```

## 3. Cache điểm verifier (Phúc → Khoa)

Mỗi dòng ứng với một cặp (query, ứng viên) và một cách chấm. **Toàn bộ shortlist đã khóa đều được chấm** (≤ 50 ứng viên/query), để Khoa replay được mọi độ sâu. Script tạo cache là `scripts/score_verifier_cache.py`.

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `batch_id`, `pool_id`, `query_id`, `candidate_id` | str | |
| `stage1_rank` | int | Chép từ shortlist, để replay không cần join |
| `scoring` | `"holistic"` \| `"per_condition"` | |
| `score` | float [0, 1] | Điểm dùng để trộn. Với `per_condition` là điểm đã gộp theo `aggregation` |
| `holistic_score` | float \| null | P(yes) của lượt chấm tổng thể. Có trong mọi dòng, để gộp lại offline |
| `condition_scores` | obj \| null | `{cond_id: mức thỏa}`, điểm thô **đã đảo với điều kiện phủ định** (1 − P(yes)) |
| `uncertain_conds` | list[str] | Điều kiện có \|P − 0,5\| < `uncertainty_band` |
| `aggregation` | str \| null | Ví dụ `geomean+h+s0.5` (cách gộp + có holistic + trọng số điều kiện mềm) |
| `fallback` | bool | `true` khi query `ambiguous` hoặc không có trong file điều kiện, và `score` = holistic |
| `conditions_ref` | str \| null | `<splitter_config_id>/<source>` của file điều kiện đã dùng |
| `model`, `config_id` | str | `config_id` = `verifier_fingerprint`: model, dtype, instruction, số pixel, cách chấm, template điều kiện. **Không gồm** cách gộp |
| `n_calls` | int | Số lượt gọi model tính cho cặp này. Holistic = 1, per_condition = số điều kiện + 1 nếu gộp có holistic |
| `score_ms` | float | Thời gian chấm **cặp này** (chia đều theo batch), chưa gồm nạp model và warm-up |
| `model_fallback` | bool | `true` khi model dự phòng trên CPU chạy thay. Script đánh giá từ chối các dòng này nếu không có `--allow-fallback` |

File meta ghi thêm phần cứng, dtype, batch size, `max_pixels`, thời gian nạp model, độ trễ trung bình và P95, RAM/VRAM đỉnh, sha256 của shortlist và file điều kiện, và cờ `complete`.

**Khóa dùng lại điểm:** (`query_id`, `candidate_id`, `scoring`, `conditions_ref`, `config_id`).

## 4. Nhãn dev (Bảo → cả nhóm)

Mỗi dòng ứng với một query. Bảo giữ riêng file holdout cho tới khi cấu hình được khóa ngày 16/12.

| Trường | Kiểu | Ý nghĩa |
| --- | --- | --- |
| `query_id` | str | |
| `split` | `"tune"` \| `"holdout"` | Một `group_id` chỉ được nằm ở một phần. Bên đọc từ chối nếu vi phạm |
| `group_id` | str | Nhóm tình huống độc lập: mọi biến thể (đổi ảnh, đảo thứ tự, paraphrase) và ảnh tham chiếu dùng chung |
| `positive_ids` | list[str] | Ảnh thỏa đủ mọi yêu cầu |
| `near_misses[]` | list | Ảnh sai **đúng một** yêu cầu: `{id, violation, violated_cond_ids}` |
| `near_misses[].violation` | str | `only_A`, `only_B`, `negation`, `other` |
| `hard_negative_ids` | list[str] | Ảnh sai khác, có nhãn âm |
| `gold_conditions` | `ConditionSet` \| null | Điều kiện viết tay (`source: "gold"`), chỉ dùng chẩn đoán |

Bộ dev dùng định dạng thống nhất mà `CIRRDataset` đọc được, gồm `corpus.json` (`image_id`, `image_path`) và `queries.json` (`query_id`, `reference_ids`, `modification_text`), giống `data/demo_benchmark`.

## 5. Quyết định đã chốt

**Q1. A1/A2 có xuất hạng theo từng nhánh không?** Có, qua trường tùy chọn `branch_ranks`. Trường `rrf` chỉ cho biết tổng điểm, không cho biết ảnh đúng được tìm thêm nhờ nhánh nào. Đó lại chính là câu H1 cần trả lời (A2 so với A1, phép hoán đổi điều kiện). Thắng đã có sẵn danh sách hạng của từng nhánh trong `_multi_reference_pool` nên chi phí ghi gần như bằng 0. A0 để `null`.

**Q2. Câu điều kiện sinh tự động như thế nào?** Bộ tách tự động sinh câu điều kiện từ câu query theo quy tắc hoặc template cố định, viết tiếng Anh, không sửa tay từng query (CR-04, CR-05). Câu luôn viết **dạng khẳng định** về thuộc tính ("there is a cushion"), còn phủ định mang bằng cờ `negated`. Lý do là reranker yes/no hiểu kém các câu phủ định, nên verifier hỏi về sự hiện diện rồi lấy 1 − P. Khuyến nghị bản đầu dùng quy tắc (0 tham số). Nếu sau này dùng một LLM nhỏ để tách thì model đó phải open-weight, được tính vào ngân sách 4B và cần một ADR.

**Q3. Thời gian chấm ghi theo cặp hay theo query?** Ghi **theo cặp** (`score_ms`). Khoa cần chi phí của d ứng viên đầu bảng để replay độ sâu 15, 25, 50 và gate, mà số đo theo query không tách được. Thời gian của một query là tổng các cặp. Thời gian nạp model và warm-up ghi riêng trong file meta, không cộng vào cặp nào.

**Q4. Gộp điểm các điều kiện như thế nào?** Cache lưu **điểm thô** của từng điều kiện và điểm holistic, nên mọi cách gộp đều chạy lại offline trên CPU (`eval_verifier.py --sweep`) mà không cần GPU. Mặc định là **trung bình nhân có trọng số, có tính holistic** (`geomean+h+s0.5`):

- Một điều kiện bị vi phạm (P thấp) kéo điểm xuống mạnh như `min`. Khác với `min`, cách này vẫn phân biệt các ảnh cùng thỏa mọi điều kiện, vì `min` dồn chúng về điểm của điều kiện yếu nhất.
- Kết quả giữ cùng thang [0, 1] với P(yes) holistic, nên trọng số trộn α = 0,8 đã tune vẫn có nghĩa.
- Điểm holistic là một số hạng bắt buộc. Nó bù cho trường hợp bộ tách bỏ sót một yêu cầu.
- Điều kiện mềm có trọng số 0,5. Điều kiện bất định chỉ được ghi lại, không được nâng điểm (`uncertain_floor: null`).

Cách gộp cuối cùng được chọn trên **tune** theo mAP@10 sau trộn, trong 12 biến thể: `min`, `geomean` hoặc `mean`, có hoặc không có holistic, có hoặc không có sàn 0,5. Cách gộp được khóa vào ngày 16/12. Holdout chỉ dùng để xác nhận (script từ chối `--sweep` trên holdout).
