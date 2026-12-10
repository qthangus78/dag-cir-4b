# 2026-12-10 — So sánh bốn pipeline local trên 128 query

- **Người chạy:** người dùng; Codex kiểm artifact, tính lại metric và phân tích.
- **Câu hỏi:** thay backbone BGE bằng Clipstral/SigLIP2 hoặc ensemble có cải thiện CIRR val trong phép so training-free không?
- **Commit:** `9e03a43`, cây Git bẩn theo provenance; không commit/push.
- **Artifact gốc:** `outputs/pipeline_lab/20261210_135230_944/`, giữ nguyên.
- **Config:** snapshot `suite.yaml` trong thư mục run, revision các model cố định. Seed419, query_limit128, pool50, imagebatch2, BF16, textweight0,5, RRFconstant60, fusionalpha0,68. Reranker Qwen2B batch1, pixel4096..262144; cả bốn pipeline fullpool50.
- **Dữ liệu:** CIRR val, cùng128query và toàn2297ảnh gallery. Hash dataset `cc8bc9c9ba8a12a1d4765964408b37d48ee8370d3d93ae37912af4529aa316f6`. Không PinPoint, không train, không dùng teacher audit.
- **Phần cứng:** RTX5060 Laptop7,93GiB, Windows11, Python3.13.17, torch2.11.0+cu128, Transformers5.26.0, NumPy2.5.4, Pillow13.0.0, HFHub2.6.0.
- **Chế độ:** mọi run `fallback_mode:false`, `valid_for_submission:false` vì thí nghiệm val, không export submission. Không DAG head được train, không adaptive gate/clone penalty.

## Lệnh và kiểm tính toàn vẹn

Theo hướng dẫn người dùng chạy wrapper `pipeline_lab/run_local.ps1`; artifact xác nhận suite128query, bốn pipeline. TODO: dòng lệnh terminal nguyên văn không được runner lưu, nên không xác nhận spelling lệnh người dùng đã gõ.

Ngày review, nạp CIRR val và tính lại hash toàn ảnh/annotation; kiểm source/config với provenance, tái tạo query selection bằng seed419: PASS. Mọi status retrieve/rerank đều ok. Cả bốn result cùng128query theo đúng thứ tự,50ID duy nhất/query, không chứa reference. Tính lại metric từ prediction bằng `evaluate_predictions` khớp toàn bộ metric lưu. Các component đều `exact_pytorch`, ngân sách nhỏ hơn4B.

## Kết quả cuối sau rerank và fusion

Các giá trị sau là tỷ lệ0..1, theo metric repo hiện có. CIRR có một target nên mAP ở đây phản ánh vị trí target theo protocol, không xác minh mọi distractor là sai ngữ nghĩa.

| Pipeline | mAP@1 | mAP@5 | mAP@10 | mAP@25 | mAP@50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BGE | 0,52344 | 0,62187 | **0,62886** | 0,63072 | 0,63117 |
| Clipstral | 0,34375 | 0,45807 | 0,46727 | 0,47514 | 0,47568 |
| SigLIP2 | 0,32812 | 0,43112 | 0,44417 | 0,44876 | 0,44991 |
| BGE+Clipstral | 0,45312 | 0,57083 | 0,57927 | 0,58521 | 0,58629 |

| Pipeline | Recall@1 | Recall@5 | Recall@10 | Recall@25 | Recall@50 | Overall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BGE | 0,52344 | 0,78125 | 0,83594 | 0,86719 | 0,88281 | **0,66170** |
| Clipstral | 0,34375 | 0,65625 | 0,72656 | 0,84375 | 0,85938 | 0,51340 |
| SigLIP2 | 0,32812 | 0,60156 | 0,69531 | 0,75781 | 0,78906 | 0,48256 |
| BGE+Clipstral | 0,45312 | 0,75000 | 0,81250 | 0,89844 | **0,92969** | 0,61922 |

## Trước rerank và tính bổ sung ứng viên

| Retriever | mAP@10 stage1 | Recall@50 | Query có target trong pool |
| --- | ---: | ---: | ---: |
| BGE | 0,54376 | 0,88281 | 113/128 |
| Clipstral | 0,26416 | 0,85938 | 110/128 |
| SigLIP2 | 0,26425 | 0,78906 | 101/128 |
| BGE+Clipstral RRF | 0,43727 | 0,92969 | 119/128 |

BGE/Clipstral đều có target ở101query, chỉ BGE có12, chỉ Clipstral có9, cả hai thiếu6. Union chưa cắt50 có target122/128; đây là chẩn đoán pool, không phải một pipeline đã rerank. RRF Top50 giữ119, làm mất target của1query vốn BGE đã lấy được. So với BGE, ensemble cứu thêm7query BGE thiếu và mất1query BGE có, tăng ròng6.

AP@10 từng query so BGE: ensemble tốt hơn15, kém29, bằng84; Clipstral tốt13/kém55/bằng60; SigLIP2 tốt15/kém57/bằng56. Chưa kiểm định ý nghĩa thống kê theo nhóm; không coi query là các quan sát chắc chắn độc lập.

## Hiệu năng đo

Indexing là encoding gallery riêng, không gồm download/load. Query stage1 và rerank đo tách process, có synchronize/warmup. Không gọi tổng thời gian suite là latency online.

| Backbone | Gallery encoding(s) | Stage1 mean/P95(ms) | Stage1 RAM/VRAM peak(MiB) |
| --- | ---: | ---: | ---: |
| BGE | 35,291 | 40,705 /61,961 | 1906,82 /842,04 |
| Clipstral | 113,279 | 63,203 /96,749 | 2509,80 /2410,05 |
| SigLIP2 | 156,696 | 77,233 /92,888 | 1806,55 /2227,58 |

| Pipeline | Tổng tham số exact | Rerank mean/P95(s/query) | Rerank RAM/VRAM peak(MiB) |
| --- | ---: | ---: | ---: |
| BGE | 2.555.148.545 | 9,113 /10,672 | 2030,88 /4198,66 |
| Clipstral | 3.369.152.257 | 9,537 /11,902 | 1986,02 /4197,71 |
| SigLIP2 | 3.264.087.730 | 10,291 /12,788 | 2017,66 /4198,00 |
| BGE+Clipstral | 3.796.768.770 | 10,273 /12,393 | 2013,77 /4196,98 |

RAM lấy mẫu giữa query, có thể bỏ lỡ peak ngắn. VRAM PyTorch allocated, không tổng VRAM hệ thống. Chưa đo end-to-end ensemble khi cùng phục vụ; không cộng P95 các tầng để suy P95 tổng. Các lượt chạy tuần tự có thể khác tải/nhiệt; không kết luận chênh tốc độ reranker chỉ do backbone.

## Rà log và phân tích sau khi xem kết quả

Không thấy crash/OOM/fallback hoặc báo weights bị thiếu/uninitialized. Log có warning HF cache symlink/unauthenticated, BGE API deprecated; SigLIP2 cảnh báo BOS/EOS lúc dựng config mặc định. Kiểm processor/config từ snapshot local cho thấy vocab thực256000, BOS49406/EOS49407 trong vocab thực; tokenizer EOS1/pad0, input test64token có maxID4430. Chưa có bằng chứng warning này gây giảm điểm, nên không thay config chỉ để xóa warning.

Chẩn đoán hậu nghiệm dùng chính score cache, chỉ xếp theo Pyes, không fusion: mAP@10 BGE0,55245, Clipstral0,53965, SigLIP2 0,50304, ensemble0,56543. Đây là phương pháp khác được thử **sau** khi xem điểm; không thay bảng chính hoặc khẳng định một config mới tốt nhất. Nó gợi ý điểm stage1/fusion có ảnh hưởng đáng kể: BGE hưởng lợi lớn hơn từ fusion hiện tại. Chưa đủ để quy toàn bộ chênh lệch cho fusion.

## Kết luận và bước tiếp theo

Giữ BGE+Qwen làm baseline mạnh nhất **trên128query với phương pháp lab đã khóa**. Backbone lớn hơn chưa cải thiện trong cách ghép vector training-free này; không kết luận Clipstral/SigLIP2 kém sau khi được train composition head. Ensemble có tín hiệu bổ sung candidate nhưng chất lượng đầu bảng giảm khoảng4,959điểm phần trăm mAP@10, không thay production lúc này.

Không sửa runtime vì chưa phát hiện lỗi triển khai. Không chạy lại GPU, không tune fusion hoặc tải model mới trong lượt review. Nếu tiếp tục: xác nhận baseline trên toàn CIRR val; train head bằng CIRR train với split phù hợp; hoặc làm thí nghiệm riêng về pool ensemble/fusion, giữ rõ đây là tuning trên val. Không dùng128query đã xem làm audit mới độc lập.
