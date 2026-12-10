# Bổ sung bàn giao — Retrieval lab, ý tưởng mới và thứ tự ưu tiên

Ngày10/12/2026. Đọc cùng [bàn giao teacher/student](2026-12-10-session-handoff.md). Đây là tài liệu tổng hợp, không ủy quyền chạy thêm thí nghiệm. Workspace và artifact hiện tại có ưu tiên cao hơn lịch sử chat.

## 1. Cập nhật quan trọng: tránh lặp việc đã xong

Trong cuộc trò chuyện retrieval, agent từng đề xuất tiếp theo chạy notebook train DAG/student. **Workspace hiện đã có kết quả notebook đó và review hoàn tất**: `docs/experiments/2026-12-10-student-teacher-kaggle-review.md`. Lời khuyên chạy notebook này như một công việc còn chờ đã lỗi thời. Không chạy lại cùng protocol hoặc upload lại assets chỉ để tiếp tục lịch sử chat.

Giữ các file bàn giao cũ vì có ngữ cảnh teacher, luật, cấu trúc Dataset và kiểm artifact chi tiết. Bản này bổ sung phân tích retrieval lab và các hướng nghiên cứu chưa được duyệt thực thi.

## 2. Hai phép so sánh đã có — tuyệt đối không trộn phạm vi

### A. Pipeline lab local:128query val, có reranker/fusion

Artifact: `outputs/pipeline_lab/20261210_135230_944/`. Báo cáo: [review128query](../experiments/2026-12-10-local-pipeline-lab-128-review.md). RTX5060 Laptop8GB, toàn2297ảnh gallery, cùng128query bằng hash seed419. Không train head mới, không gate/clone penalty. Rerank đủ50candidate, fixed fusion0,32minmax(stage1)+0,68Pyes, Qwen Reranker2B. BGE native composition; Clipstral/SigLIP2 dùng normalized weighted sum ảnh–text, weight0,5. Đây là protocol lab riêng, không đồng nhất config production.

| Pipeline | mAP@10 cuối | Recall@50 | Tổng tham số exact |
| --- | ---: | ---: | ---: |
| **BGE+Qwen** | **0,62886** | 0,88281 | 2.555.148.545 |
| Clipstral+Qwen | 0,46727 | 0,85938 | 3.369.152.257 |
| SigLIP2+Qwen | 0,44417 | 0,78906 | 3.264.087.730 |
| BGE+Clipstral+Qwen | 0,57927 | **0,92969** | 3.796.768.770 |

Đã kiểm source/config/data hash, query selection, đủ50ID duy nhất không có reference, metric tính lại khớp, component exact count, không fallback. Toàn bộ pipeline hoàn tất. Code ở `pipeline_lab/`; ADR0013. Không phát hiện bug cần sửa runtime. Không chọn backbone chỉ theo kích thước hay benchmark retrieval tổng quát.

Ensemble có target119/128 so BGE113/128. Hai retriever cùng có target101query, chỉ BGE12, chỉ Clipstral9, cùng thiếu6; union chưa cắt50 có target122/128. RRF cắt50 còn119, làm mất1target vốn BGE có. Có tín hiệu bổ sung candidate nhưng early ranking/fusion chưa tốt: ensemble kém BGE4,959điểm phần trăm mAP@10.

Chẩn đoán hậu nghiệm chỉ theo Pyes, bỏ fusion: BGE0,55245, Clipstral0,53965, SigLIP2 0,50304, ensemble0,56543 mAP@10. Đây là phân tích sau khi xem điểm, không thay kết quả chính hoặc chứng minh cấu hình mới thắng. Nó gợi ý phải tách ảnh hưởng candidate recall khỏi score fusion.

Index gallery: BGE35,29s, Clipstral113,28s, SigLIP2 156,70s. Stage1 mean40,7/63,2/77,2ms/query. Rerank mean khoảng9,11/9,54/10,29/10,27s theo thứ tự bảng. VRAM rerank khoảng4,1GiB. Stage1/index/rerank đo tách process; chưa đo ensemble end-to-end; không cộng P95 các tầng. RAM chỉ lấy mẫu giữa query. Đây là số đo trên máy local, không nội suy Kaggle.

### B. Student ablation Kaggle:full4181query val, chỉ stage1

Nguồn: [review student](../experiments/2026-12-10-student-teacher-kaggle-review.md), `outputs/kaggle_student_ablation_review.json`, `outputs/kaggle_student_checkpoint_review.json`, ZIP gốc `kaggle_results/student_ablation_20261210_090055_results.zip`. Kết luận dưới đây kế thừa review đã có; lượt bàn giao này không train hoặc chạy lại metric/checkpoint từ đầu.

| Nhánh | Overall | mAP@10 |
| --- | ---: | ---: |
| **BGE native** | **0,60033** | **0,55472** |
| BGE+DAG, original, mean3seed | 0,57996 | 0,53291 |
| BGE+DAG, teacher, mean3seed | 0,58168 | 0,53474 |

Paired seeds42/43/44,8epoch cuối cố định. Teacher−original Overall+0,00171814, CI95% nhóm[-0,00027597;+0,00375185] chứa0. Cả hai head kém native, không promote checkpoint. Đây không phải phép so với mAP0,62886 của128query có reranker.

Train còn3416ảnh/5432query sau loại audit reserve và component trùng byte val. Teacher nhận1111positive mới trên564query; chất lượng semantic chưa được xác minh độc lập. Chỉ positive hợp schema được nhận, weight0,25; negative/unknown không thành nhãn negative mới. Teacher batch48, không OOM. Hai nhánh cùng init/order/steps; review không thấy bug. ZIP cố ý không chứa feature arrays, nên review metric arrays không phải rerun inference từ cache gốc.

## 3. Quyết định đang có hiệu lực

1. Giữ BGE native + Qwen reranker làm baseline hiện có; chưa promote Clipstral/SigLIP2/ensemble hoặc student checkpoint. Không tuyên bố thắng trên PinPoint.
2. Không tiếp tục gán nhãn full chỉ vì teacher lớn hoặc GPU còn dư. Lợi ích phải được chứng minh ở student/pipeline cuối; pilot hiện chưa đạt.
3. Không chạy lại notebook cũ, thay epoch/seed/threshold hoặc nới parser sau khi xem điểm để biến kết quả thành thắng. Nếu có nghiên cứu mới, version protocol và đối chứng riêng.
4. Model cuối≤4B tính cả indexing/offline gallery encoders. Qwen Embedding2B+Qwen Reranker2B thực4.255.064.064 nên loại tổ hợp này. Quantization không giảm số tham số kiến trúc.
5. Teacher32B BF16 chỉ CIRR train offline, được miễn cap theo ADR0007; không ở inference cuối. PinPoint không dùng train/mining/pseudo-label/tune/chọn model.
6. Giữ reserve audit5115ảnh/7833query, manifest đã khóa. Audit512nhóm và CIRR val đã được xem, không gọi là kiểm chứng mới độc lập.
7. Không sửa file gốc kết quả hoặc ghi đè default checkpoint. `default_4b_pipeline.yaml` vẫn yêu cầu `checkpoints/dag_cir_best.pt`, hiện chưa có checkpoint được promote.

## 4. Ý tưởng mới — đề xuất, chưa triển khai/chưa duyệt chạy

### Ưu tiên1: chẩn đoán vì sao head kém native

Trước khi thêm teacher/model, kiểm identity/native-preserving initialization, độ mạnh residual blend, loss có cùng mục tiêu retrieval không, train/val gap và mức ảnh hưởng của phần train bị thu nhỏ. Giữ baseline native và tập train giống nhau khi so. Thử head đơn giản hơn hoặc residual được regularize về native nếu có giả thuyết rõ. Đây là hướng chẩn đoán; chưa xác định nguyên nhân hoặc chốt hyperparameter mới. Không lấy checkpoint tốt nhất sau khi xem để thay kết quả fixed-final-epoch cũ.

### Ưu tiên2: tận dụng complementarity của ensemble

Tách ba câu hỏi: union có tăng recall không; lựa chọn pool50 có mất target không; fusion có làm giảm thứ hạng không. Có thể thử lựa chọn pool hoặc fusion có trọng số/calibration riêng, giữ cùng budget rerank khi so công bằng. Nếu tăng pool lên100, báo đó là ablation compute riêng, không quy lợi ích cho backbone đơn thuần. Tối đa50ID là output nộp, không mặc nhiên là giới hạn kích thước pool nội bộ. Tất cả chọn cấu hình bằng CIRR val đã xem, không PinPoint. Chưa chốt config hay thay fusion mặc định.

### Ưu tiên3: đổi cách dùng teacher

- Chấm chọn lọc candidate khó/unjudged, có abstention; tránh coi mọi ảnh ngoài target là semantic negative.
- Distill tín hiệu xếp hạng/so cặp hoặc soft supervision thay vì chỉ thêm positive nhị phân. Kiểm thiên lệch thứ tự A/B trên development; không dùng confidence tự khai như xác suất đã hiệu chuẩn.
- Paraphrase giữ nghĩa và augmentation nhiều reference có vai trò rõ ràng; kiểm bỏ/đổi reference. Trainer cũ thêm random distractor không tương đương tập multi-reference semantic đã kiểm chứng.
- Teacher thứ hai khác họ chỉ cho ca khó nếu pilot có lợi ích rõ; đồng thuận vẫn có thể cùng sai. Không tự tải/chạy reviewer lớn.

### Các model còn để sau

- `facebook/PE-Core-L14-336`: đối chứng Apache2.0 có triển vọng, chưa có adapter/run trong lab.
- `Qwen/Qwen3-VL-Embedding-2B`: mixed image–text retrieval độc lập hoặc student được distill. Chưa có runner local cho nhánh này; không ghép với reranker2B vượt cap.
- Clipstral/SigLIP2 + composition head được train: chưa thử. Kết quả weighted-sum kém không chứng minh trần chất lượng sau fine-tune.

Nguồn research tham khảo, cần kiểm lại khi triển khai model/license mới:

- [Clipstral model card](https://huggingface.co/mistralai/Mistral-Multimodal-Embed-1B).
- [SigLIP2 model card](https://huggingface.co/google/siglip2-so400m-patch16-512).
- [Qwen embedding model card](https://huggingface.co/Qwen/Qwen3-VL-Embedding-2B).
- [QuRe — false negatives/hard-negative mining](https://proceedings.mlr.press/v267/kwak25a.html).
- [DistillCIR](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhong_Zero-Shot_Composed_Image_Retrieval_via_Dual-Stream_Instruction-Aware_Distillation_ICCV_2025_paper.pdf).

## 5. Code, môi trường và cách tiếp tục

- Local CUDA: `artifacts/cuda_env/Scripts/python.exe`; torch2.11+cu128, Transformers5.26. OpenCV5.1 đã cài cho Clipstral. Test thường dùng `.venv/Scripts/python.exe`.
- `pipeline_lab/run_local.ps1` chạy suite128query; `-Queries 0` chạy toàn val nhưng **chưa có phép fullval bốn pipeline trong artifact đã nêu**. Không tự khởi chạy vì đọc hướng dẫn này.
- `pipeline_lab/run.py`: worker process riêng để vừa8GB, selection/source/config/data hash, exact budget, status, metric và tie handling. Mọi output not-for-submission, không fallback. Code lab cuối104unit test PASS, compliance PASS; run128query đã thành công sau sửa integrity.
- `pipeline_lab/adapters.py`, `pipeline_lab/suite.yaml`: model revisions, weighted sum/native composition và knobs. Head hiện10.429.952param chỉ đúng kiến trúc768chiều; thay embedding dimension phải tính lại.
- `src/models/dag_cir_head.py`, `src/training/student_ablation.py`, `scripts/run_student_ablation.py`: điểm đọc để chẩn đoán student. Xem rules training/models/evaluation trước sửa.
- Git `main`, HEAD `9e03a4388b2559f9496e32b72f7e1819ac0632d3`; nhiều thay đổi chưa commit, cần bảo toàn. Không reset/clean/revert hoặc commit/push tự động.

User hiện yêu cầu **lưu trữ context và prompt bàn giao**, không yêu cầu triển khai tiếp nghiên cứu. Session sau đọc tài liệu, kiểm hiện trạng rồi xác nhận ngắn và chờ chỉ dẫn. Khi user giao thử nghiệm mới thì làm cụ thể, ghi experiment và compliance theo AGENTS. Không coi mô tả ý tưởng là lệnh chạy GPU/upload/submission.
