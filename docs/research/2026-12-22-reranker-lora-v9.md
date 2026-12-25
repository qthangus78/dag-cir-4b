# V9 — Distill thứ tự giữa các ứng viên chưa có nhãn cho PinPoint

Ngày 22/12/2026 · Tài liệu nghiên cứu và thiết kế thí nghiệm. Đã kiểm tra dữ liệu train. Chưa huấn luyện V9.

**Ưu tiên thử** giữ loss và LoRA của reranker V8, dùng S1 để tìm ứng viên, Qwen3-VL-Reranker-8B chấm từng ảnh, rồi dạy student phân biệt tối đa hai cặp chưa có nhãn trên mỗi query. Tín hiệu này chỉ cần sửa thứ tự khi student chưa tách được hai ảnh. Giữ nhãn đã duyệt và trọng số của nhãn yếu. MERIT vẫn học nhãn như cũ, tạm tắt KD cho nguồn này.

## 1. Mục tiêu cần cải thiện

[Quy chế §5](../requirements.md) lấy trung bình điều hòa giữa mAP và Recall đã gộp theo K = 1, 5, 10, 25, 50 với trọng số 30%, 20%, 20%, 15%, 15%. Vì vậy nên đo cả cạnh tranh vị trí đầu và số đích lọt top 5, top 10. Với cùng 50 ID, chỉ đổi thứ tự không tăng Recall@50. NegRecall@10 là chẩn đoán quan trọng về ảnh âm lọt top 10.

[V8 epoch 3](../experiments/2026-12-21-reranker-lora-v8.md) đạt Overall 0,545551, mAP@10 0,512074 và Recall@10 0,702263 trên Visual 1.212 sau fusion. [Đối chiếu fusion](../experiments/2026-12-21-v8-score-fusion-replay.md) cho thấy fusion tăng mAP@10 từ 0,484281 lên 0,512074, đồng thời NegRecall@10 tăng từ 0,09285 lên 0,11177. Với MERIT hai ảnh, mAP@10 giảm từ 0,394178 xuống 0,386303. Cần chấm riêng reranker và fusion để biết thay đổi đến từ đâu.

[Head so sánh ảnh](../experiments/README.md#hướng-đã-dừng-log-đã-gỡ-ngày-24122026) từng làm Overall giảm 0,000710. Trong 80 lần thay đổi ở biên top 10 có 64 lần cả hai ảnh đều chưa có nhãn. Đổi thứ tự giữa hai ảnh U có thể đúng về ngữ nghĩa mà điểm đánh giá vẫn đứng yên. Do đó cần xem cả những trường hợp đích đã biết bị đẩy ra ngoài và đánh giá mù một mẫu U–U trên train.

## 2. Bằng chứng từ các paper

Các số dưới đây chỉ so sánh trong cùng bảng của từng paper. Chưa có kết quả nào đo chính xác cấu hình S1 → 8B → LoRA 2B trên PinPoint của nhóm.

| Nghiên cứu | Benchmark và kết quả | Quyết định cho V9 |
|---|---|---|
| [PinPoint, bảng 3–4](https://arxiv.org/pdf/2603.04598) | Với MMRet-MLLM-S1, thêm Qwen2.5-VL-7B pointwise làm mAP@10 tăng 0,224 → 0,290 và NegRecall@10 giảm 0,091 → 0,056. mAP@10 hai ảnh vẫn 0,067. | Bằng chứng trực tiếp cho mô hình hai tầng và chấm độc lập từng ảnh. Teacher của paper khác 8B hiện tại. Nhiều đích đúng khiến việc ép toàn bộ thứ tự trở nên khó biện minh. |
| [RADI, CVPR 2024, bảng 2](https://openaccess.thecvf.com/content/CVPR2024/papers/Liang_Ranking_Distillation_for_Open-Ended_Video_Question_Answering_with_Insufficient_Labels_CVPR_2024_paper.pdf#page=6) | iVQA chỉ lộ một đáp án khi train. nDCG@5 lần lượt 49,6 baseline, 50,3 pseudo top 3, 51,2 vanilla KD, 52,7 RADI-P và RADI-L. | Gần nhất về tình trạng thiếu nhãn. Học có chọn lọc. RADI ước lượng bất định bằng nhiều lần dropout và dùng optimal transport. Khoảng logit một lượt của ta chỉ là chỉ dấu thực nghiệm. |
| [PairDistill, EMNLP 2024, bảng 1 và 3](https://aclanthology.org/2024.emnlp-main.1013.pdf) | BEIR-13 nDCG@10 trung bình 50,0 → 51,2 so với ColBERTv2. MS MARCO Dev RR@10 đạt 40,7, bỏ pair loss còn 39,7. | Đáng thử distill theo cặp. Paper dùng teacher so sánh cặp trong truy hồi văn bản. Ở đây suy ra cặp từ hai điểm độc lập để tránh lỗi thiên lệch vị trí. |
| [RD-Suite, NeurIPS 2023, bảng 4](https://proceedings.nips.cc/paper_files/paper/2023/file/701eba0f98c6f28ffee0de5969d8d034-Paper-Datasets_and_Benchmarks.pdf) | NQ transfer có nhãn, MRR@10 đạt 52,67 với nhãn, 56,23 với PairLog, 56,72 với Softmax. | Đối chứng mạnh là listwise KL chỉ trên U. Lợi thế của pairwise ở đây là khả năng bỏ từng quan hệ thiếu căn cứ. |
| [Rank-DistiLLM, bảng 1](https://arxiv.org/pdf/2405.07920) | Giữ retriever test ColBERTv2 và student monoELECTRA-base, đổi pool distill BM25 sang ColBERTv2 làm nDCG@10 TREC DL20 tăng 0,683 → 0,770. | Đo giao giữa S1 top 20 và shortlist thực tế của student trên train trước khi đầu tư chấm thêm. |
| [PILE, EMNLP Industry 2022](https://aclanthology.org/2022.emnlp-industry.60.pdf) | PNR đạt 3,11 ở base, 3,16 khi trung bình teacher, 3,18 với PILE. | Khi thật sự cần ensemble, dùng nhãn để học độ tin cậy theo nguồn. S1 đã chọn pool nên đồng thuận giữa S1 và 8B chịu thiên lệch chọn mẫu. |
| [Qwen3-VL Embedding và Reranker, bảng 5](https://arxiv.org/pdf/2601.04720) | MMEB-v2, cột Retrieval Image đạt 78,2 ở reranker 8B và 74,0 ở 2B. | Có cơ sở thử truyền tín hiệu xuống 2B. Khoảng cách benchmark này không dự báo mức tăng trên CIR. |

## 3. Kiểm tra dữ liệu đã gộp

[Dữ liệu Kaggle v2](https://www.kaggle.com/datasets/thngtrnnhquc/cir-v8-teacher-s1-rerank8b-9601/versions/2) gồm 4.801 + 4.800 + 2.040 query. Tệp teacher-v8-s1-rerank8b-11641.bin là ZIP, SHA-256 `3ef7a4694aba90f04bf45be11fc23bf262a6ee4c370a1bf674e554892082d95f`. Dùng reranked_top20.jsonl. Đối chiếu với queries_train.json của cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train, nhãn ignore V8 và lịch ba epoch.

- Cả 11.641 query thuộc lịch train mở rộng. ID, thứ tự ảnh tham chiếu và câu sửa đổi khớp. Có 603 query có danh sách dương hoặc âm trong file teacher khác bản train, kể cả ảnh ngoài top 20. Ghép bằng (query_id, image_id), lấy nhãn từ bản train. Không chép ngược nhãn từ file teacher.
- Trừ các ID bị ignore theo quy tắc bảo toàn đích gốc của [V8](../../kaggle/lora_v10_plan.py) (hàm `weighted_row`, nay nằm trong mã V10), 232.820 lượt ứng viên chia thành 10.387 P, 9.293 N, 213.027 U và 113 lượt bị bỏ qua. U chiếm 91,50%. 5.947 query có U đứng đầu theo 8B. 3.162 query không có P đã biết trong top 20.
- Đếm trên mọi tổ hợp P × N trong pool của 4.414 query. Đây là mức bất đồng với tập nhãn train gồm cả nhãn yếu, tính theo cặp. Một query có nhiều cặp đóng góp nhiều lần. Không suy ra độ chính xác trên U từ các tỷ lệ này.

| Điều kiện | Cặp xếp ngược / tổng | Bất đồng |
|---|---:|---:|
| S1 | 2.458 / 9.219 | 26,66% |
| 8B | 1.798 / 9.219 | 19,50% |
| S1 và 8B cùng thứ tự | 956 / 6.875 | 13,91% |
| 8B, chênh logit tuyệt đối ≤ 0,5 | 963 / 2.273 | 42,37% |
| 8B, chênh > 1 | 403 / 5.388 | 7,48% |
| 8B, chênh > 2 | 106 / 3.300 | 3,21% |
| 8B, chênh > 3 | 24 / 1.944 | 1,23% |

Khi hai model bất đồng, 8B khớp nhãn 1.502/2.344 lần (64,08%). Với chênh > 2, nếu S1 đồng ý, tỷ lệ đảo là 82/3.029, nếu S1 bất đồng là 24/271. Có thể thử giảm trọng số khi bất đồng. Ép đồng thuận tuyệt đối sẽ mất cả 247 cặp trong số 271 mà 8B khớp nhãn.

## 4. Bộ lọc đề xuất và độ phủ

Gọi p là rerank_score, z = log(p / (1 − p)) sau khi chặn p vào [10⁻⁶, 1 − 10⁻⁶]. Dùng hạng 8B trên đủ 20 ứng viên trước khi bỏ các ảnh đã gán nhãn. Chọn i, j đều U và pᵢ ≥ 0,30, zᵢ − zⱼ > 2. Ngưỡng điểm đầu giúp tránh việc cả hai điểm đều rất thấp. Các ngưỡng là điểm xuất phát thăm dò trên train.

| Cách chọn theo hạng 8B | Query có cặp U–U | Số cặp U–U | Đảo trên cặp P/N khi che nhãn để chọn |
|---|---:|---:|---:|
| Hạng 1–5 so với 6–15, mọi nguồn | 4.798 | 53.793 | 51 / 1.626 |
| Cùng điều kiện, trừ MERIT | 4.435 | 50.596 | 46 / 1.600 |
| Hạng 1 so với 2–5, trừ MERIT | 459 | 868 | 11 / 617 |

Cả 459 query hàng cuối đã thuộc 4.435 query hàng trước. Tổng cộng **51.464 cặp tiềm năng trên 4.435 query** trước giới hạn số cặp. Ưu tiên một cặp tranh hạng 1 nếu có. Các query còn lại tập trung vào thay đổi ở đầu danh sách. Trong 4.435 query có 860 query thiếu P trong pool và 4.094 thuộc CIRR. Giới hạn số cặp theo query và báo cáo từng nguồn vì độ phủ lệch mạnh về CIRR.

**Điểm dễ hiểu nhầm** khi che nhãn để chọn cặp hạng 1–5 so với 6–15 trên mọi nguồn, có 1.575 P>N, 51 N>P, 246 P>P và 305 N>N. Như vậy 551/2.177 cặp cùng nhãn. Nếu hai ảnh đều đúng, metric không thưởng việc xếp chúng theo sở thích của teacher. Nếu cả hai đều sai, tăng điểm một ảnh có thể làm hại top 10. Con số 3,14% chỉ tính trên 1.626 cặp khác nhãn. Còn 39/1.170 query có cặp khác nhãn được chọn gặp ít nhất một lần đảo.

Cùng bộ lọc này, đích gốc bị đảo 39/1.509, đích bổ sung 12/117. Cả 12 trường hợp sau đều thuộc FashionIQ. Khác biệt giữa các nguồn và cách gán nhãn có thể giải thích một phần chênh lệch. Giữ trọng số hiện có, không tự sửa nhãn. Riêng MERIT đảo 274/867 trước lọc và 5/26 sau lọc. Mẫu sau lọc quá nhỏ để kết luận về mọi query hai ảnh.

Đánh đổi độ phủ khi chỉ đổi ngưỡng pᵢ, mọi nguồn, hạng 1–5 so với 6–15, chênh > 2.

| Ngưỡng | Query có U–U | Đảo P/N |
|---|---:|---:|
| Không áp ngưỡng | 7.310 | 78 / 1.901 |
| 0,10 | 6.789 | 74 / 1.878 |
| 0,30 | 4.798 | 51 / 1.626 |
| 0,50 | 2.652 | 25 / 1.232 |

## 5. Giải quyết mâu thuẫn và thiết kế loss

| Quan hệ | Xử lý trong lần thử chính |
|---|---|
| P và N | Giữ BCE và pairwise có trọng số của V8. Nếu 8B đảo thứ tự, ghi log để rà soát. Không tạo thêm gradient KD cho cặp này. |
| Hai P hoặc hai N | Không ép thứ tự. Mỗi ảnh vẫn mang nhãn riêng. |
| Nhãn yếu, nhãn bổ sung hoặc ảnh bị loại | Giữ quy tắc giám sát cũ. Ảnh bị loại không được tái nhập dưới dạng U. |
| U và U | Chỉ dùng cặp qua bộ lọc. Không chuyển hai đầu thành nhãn BCE. |
| P và U, U và N | Tạm bỏ toàn bộ khỏi KD ở lần thử chính. |

Có 684 query có ít nhất một bộ ba 8B xếp N > U > P. Thêm cả hai cạnh vào P > N sẽ tạo vòng. Với thiết kế trên, cạnh nhãn chỉ nối P với N. Mọi cạnh KD nằm trong U và đi theo chiều giảm nghiêm ngặt của cùng một điểm z. Vì vậy không cần thuật toán phá vòng. Điều này bảo đảm tính nhất quán của quan hệ đích. Student vẫn có thể làm giảm chất lượng trên P/N do chia sẻ tham số.

Gọi s là logit yes trừ logit no của student trước sigmoid. Với B query trong một bước, E_q là tối đa hai cặp được lấy cho query q, d = zᵢ − zⱼ. Đề xuất khởi đầu bằng hinge một phía có trọng số.

```text
w_ij = min(1, d / 4)
L_UU(q) = sum_{(i,j) in E_q} w_ij * max(0, m - (s_i - s_j)) / max(1, |E_q|)
L = L_V8 + mu * sum_q L_UU(q) / B
m = 0.5, mu = 0.1
```

Giữ nguyên cách tính loss có nhãn (`terms` trong `lora_v7_train.py`, đã gỡ) và hệ số ranking của V8. Chỉ tính gradient KD khi student chưa đạt biên nhỏ. Chẳng hạn teacher cách nhau 5 logit, student cách nhau 0,8 theo đúng chiều thì loss KD bằng 0. Trọng số w giới hạn ảnh hưởng của chênh lệch rất lớn. Đây là phương án tự thiết kế, các giá trị khởi đầu cần được kiểm tra trên validation.

- Mỗi lượt lấy tối đa một cặp hạng 1 so với 2–5 nếu có, sau đó lấy cặp hạng 1–5 so với 6–15 cho đủ ngân sách. Lấy không hoàn lại trong lượt, đổi cặp theo epoch với seed cố định. Tái dùng logit của ảnh xuất hiện nhiều lần. Ghi số query và số cặp còn gradient theo nguồn.
- Hạn chế chính là nếu cộng cùng hằng số vào mọi s của U, loss không đổi. Ví dụ hai U đều nằm trên một P và đúng thứ tự với nhau thì loss không tự kéo chúng xuống. Do đó cần đo P bị U đẩy khỏi top 1, 5, 10. Nếu đây là lỗi còn lại, thử riêng U > N với N đã xác minh và P gốc > U có bằng chứng mạnh. Hai chiều này kết hợp với U > U và P > N vẫn không tạo vòng. Chỉ thêm từng cạnh có căn cứ, tránh áp đặt vị trí cho toàn bộ U.
- Nếu sau này cho phép cả N > U và U > P, giữ cạnh nhãn trước, xét quan hệ teacher theo độ tin cậy đã kiểm tra. Bỏ cạnh nếu có đường ngược, từ chối nhóm đồng mức đang tranh chấp. Đồ thị hết vòng vẫn có thể chứa nhiều cạnh sai cùng chiều.

## 6. Thứ tự thử và tiêu chí quyết định

1. **Kiểm tra phân phối trước khi train.** Trên query train, đo tỷ lệ cặp mà cả hai ảnh đều có trong top 50 của retriever thực tế, tỷ lệ student xếp ngược và tỷ lệ chưa đạt margin. Tách theo nguồn và số ảnh tham chiếu. Nếu rất ít cặp tác động đến thứ tự thực tế, ưu tiên cho 8B chấm thêm các ảnh lọt top đầu của pipeline hiện tại. Chưa có số đo giao này trong báo cáo.
2. **Đánh giá mù 240 cặp train.** Lấy phân tầng theo nguồn, có hoặc thiếu P trong pool, S1 đồng ý hoặc bất đồng và hai loại cặp. Đảo ngẫu nhiên vị trí, ẩn điểm. Ghi riêng trái tốt hơn, phải tốt hơn, cả hai đúng, cả hai sai và thiếu thông tin. Báo tỷ lệ so được và tỷ lệ đúng chiều trong nhóm so được. Nếu nhiều trường hợp cùng đúng hoặc cùng sai, thu hẹp tập KD trước khi tăng trọng số.
3. **A — đối chứng có nhãn.** Chạy loss V8 trên cùng snapshot 31.586 query và cùng lịch lấy mẫu với các nhánh sau. V8 lịch sử dùng 31.205 query và chọn epoch theo CIRR val 561 nên chỉ là mốc tham chiếu. Dùng cùng khởi tạo, seed, số bước, lịch learning rate và quy trình chọn checkpoint. Báo thêm thời gian và số ảnh được chấm.
4. **B — thử chính.** A + loss U–U ở trên. Nếu chỉ đủ hai lượt train, chạy A và B. Đo thay đổi trên P/N, top 1 và nhiều đích trước khi mở thêm quan hệ.
5. **C — đối chứng listwise.** Dùng cùng tập ảnh U được lấy ở B, thử KL từ softmax(z/T) sang softmax(s/T), bắt đầu T = 2. Cố định ngân sách ảnh và báo riêng các nhóm có ít nhất ba ảnh. Với hai ảnh, softmax hai phần tử tương đương xác suất logistic theo hiệu điểm. Listwise sẽ dạy thêm cả các quan hệ chưa qua lọc giữa các ảnh được chọn.
6. **D — kiểm tra giả thuyết còn lại.** Nếu B tốt hơn A nhưng đặt U sai so với nhãn, thử từng hướng neo U > N hoặc P gốc > U riêng. Nếu vấn đề chính nằm ở cặp S1 bất đồng, thử hạ một nửa trọng số các cặp đó. Mỗi lần thay một yếu tố.

Chọn checkpoint theo Overall sau fusion trên toàn bộ Visual 1.212, gallery 32.334 ảnh, cùng shortlist 50 và hệ số fusion 0,8. Ghi cả kết quả trước fusion. Theo dõi mAP và Recall ở mọi K, NegRecall@10, nhóm 613 query nhiều đích, 110 MERIT hai ảnh và 152 i-CIR. Gom các biến thể cùng truy vấn khi bootstrap ghép cặp và tính lại Overall trong từng mẫu. Nếu chênh lệch nhỏ hoặc chưa ổn định, lặp seed trước khi thay baseline. Báo đây là kết quả validation có chọn checkpoint. Không dùng phần CIRR val đã nhập train làm đánh giá độc lập.

Theo [ADR 0015](../decisions/0015-offline-labeling-approval.md), teacher lớn chỉ tạo tín hiệu nhãn ngoại tuyến. Giữ nguyên cờ dữ liệu thô, tạo bảng quan hệ train riêng qua guard và lưu nguồn từng cặp trước khi dùng. Không dùng PinPoint để sinh nhãn, chọn checkpoint hay dò ngưỡng. Pipeline cuối giữ giới hạn 4B, không đưa S1 7B hoặc reranker 8B vào inference.

## Phụ lục — kiểm tra lại các số chính

Chạy Python từ thư mục gốc dự án với các tệp cục bộ đã nêu. Mã chỉ đọc dữ liệu. Các dòng rest gộp mọi nguồn trừ MERIT. Chạy kiểm tra này không tạo dữ liệu train.

```python
import json, math
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile
base = Path("data/cirr_distill_visual500_oacirr_fashioniq500_cirr_val261_train")
archive = Path("outputs/cir-v8-teacher-s1-rerank8b-bao/kaggle-dataset-v2/teacher-v8-s1-rerank8b-11641.bin")
def read_json(path):
    return json.loads(path.read_bytes())
train = {row["query_id"]: row for row in read_json(base / "queries_train.json")}
with ZipFile(archive) as z:
    teacher = {row["query_id"]:row for row in map(json.loads,z.open("reranked_top20.jsonl"))}
def logit(p):
    return math.log(max(p,1e-6)/max(1-p,1e-6))
counts=defaultdict(Counter)

ignore=read_json(Path("artifacts/kaggle/cir-reranker-lora/v8/labels.json"))["ignore"]
for q,t in teacher.items():
    r=train[q]
    src=r["source"]
    assert r["reference_ids"]==t["reference_ids"] and r["modification_text"]==t["modification_text"]
    c={v["image_id"]:v for v in t["candidates"]}
    p=set(r['positive_ids'])
    n=set(r['hard_negative_ids'])
    anchor=set(r['original_positive_ids'] if src=='OACIRR Fashion' else r["target_hard"])
    assert not p & n and anchor <= p
    bad=set(ignore.get(q,[]))-anchor
    u=c.keys()-p-n-bad
    p=(p & c.keys())-bad
    n=(n & c.keys())-bad
    assert all(0<=v["rerank_score"]<=1 for v in c.values())
    def z(i):
        return logit(c[i]['rerank_score'])
    def rank(i):
        return c[i]['rerank_rank']
    def qualifies(i,j):
        return rank(i)<=5 and 6<=rank(j)<=15 and z(i)-z(j)>2
    def keep(i,j):
        return qualifies(i,j) and c[i]['rerank_score']>=.3
    def head(i,j):
        return rank(i)==1 and 2<=rank(j)<=5 and z(i)-z(j)>2 and c[i]["rerank_score"]>=.3
    b=counts["total"]
    b.update(P=len(p),N=len(n),U=len(u),ignored=len(bad & c.keys()))
    b.update(cycle=int(any(z(j)>z(x)>z(i) for i in p for j in n for x in u)))
    for i in p:
        for j in n:
            diff=z(i)-z(j)
            s=c[i]["s1_score"]-c[j]["s1_score"]
            b.update(pairs=1,rev=int(diff<0),s1rev=int(s<0),agree=int(s*diff>0),
                     both=int(s<0 and diff<0),gap=int(abs(diff)>2),bad=int(diff< -2))
    for name,pick in (("cross",keep),("head",head)):
        edges=[(i,j) for i in u if rank(i)<=5 for j in u if pick(i,j)]
        known=[(i,j) for i in p|n if rank(i)<=5 for j in p|n if pick(i,j)]
        for group in ("all", "MERIT" if src=="MERIT" else "rest"):
            k=counts[name+" "+group]
            k.update(queries=int(bool(edges)),edges=len(edges))
            for i,j in known:
                k[("P" if i in p else "N")+("P" if j in p else "N")]+=1
for key,value in counts.items():
    print(key,dict(value))
```
