# Tăng recall Stage 1 trên WeMM-Embedding-2B

Ngày 28/12/2026 · **Đã chạy xong trong 207,4 phút, giữ WeMM + V10 gốc** ([kết quả](../experiments/2026-12-28-wemm-query-lora.md)). Phần dưới ghi kế hoạch trước khi chạy. Xem [wemm_lora.yaml](../../configs/wemm_lora.yaml).

## Câu hỏi nghiên cứu

Với ngân sách [100 ảnh cho V10](../decisions/0026-rerank-100-candidates.md), nhóm so sánh cập nhật vector tại thời điểm truy hồi và huấn luyện LoRA phía truy vấn. Kế hoạch này thuộc lượt V1. [V2-D](../experiments/2026-12-28-wemm-query-v2.md#v2-d) dùng thiết lập riêng.

## Căn cứ

| Nguồn | Kết quả liên quan |
| :--- | :--- |
| [ReFIT](https://arxiv.org/html/2305.11744v2) | Chấm 100 ảnh rồi cập nhật truy vấn đạt Recall@100 69,0 trên BEIR, chấm thẳng 125 ảnh đạt 67,6. Trên tìm video mức tăng nhỏ: 92,3 → 92,9 |
| [TTT-Embed, 08/2026](https://arxiv.org/html/2608.12569) | Cập nhật truy vấn hơn rerank thường ở cùng ngân sách. Reranker kém thì kết quả thấp hơn không làm gì |
| [Tamber và cộng sự](https://arxiv.org/html/2505.19274) | Train tiếp embedder mạnh chỉ bằng contrastive làm giảm nDCG@10 ở 17/18 phép đo. Thêm KL theo reranker và để contrastive trọng số 0,1 thì tăng ở phần lớn phép đo |
| [Qwen3-VL-Embedding](https://arxiv.org/pdf/2601.04720), Bảng 6 | Học điểm reranker đưa retrieval ảnh từ 72,4 lên 78,8 |
| [WeMM-Embedding](https://arxiv.org/html/2608.24053), Bảng 6 | Học điểm reranker chỉ tăng 0,1 điểm trung bình. Phần lớn mức tăng đến từ dữ liệu và embedder 9B |
| [SPN4CIR](https://arxiv.org/html/2404.11317v2) | Với CIR, đóng băng phía ảnh và dùng cả kho làm ảnh sai: R@1 CIRR 43,96 → 46,35 |
| [Query-Only Adaptation](https://arxiv.org/pdf/2601.04646v2) | Với Qwen3-4B, Recall@10 chỉ train truy vấn 0,327, train cả hai phía 0,325 |

[Thử nghiệm sơ bộ trên BGE và Qwen 8B](../experiments/2026-12-28-wemm-query-lora.md#thử-nghiệm-sơ-bộ-trên-bge-và-qwen-8b) cung cấp đối chứng theo miền.

| Recall của ảnh được chấm | Gốc | Head đã train | Cập nhật lúc tìm | Cả hai |
| :--- | ---: | ---: | ---: | ---: |
| LaSCo | 0,7980 | 0,8059 | **0,8510** | 0,8471 |
| MERIT + FashionIQ | 0,7227 | 0,7481 | 0,7602 | **0,7779** |

## Cập nhật vector truy vấn

```text
z     = normalize(q + v),  v bắt đầu từ 0
loss  = KL( softmax(logit reranker / 1,0) ‖ softmax(cos(z, ảnh) / 0,05) ) + λ·‖v‖²
50 bước Adam, lr 0,01, chỉ trên 50 ảnh đã chấm
```

V10 chấm 50 ảnh đầu. Sau khi tối ưu vector riêng cho từng truy vấn, hệ thống tìm thêm 50 ảnh chưa chấm, xếp lại 100 ảnh và bỏ vector tạm.

- **Tham số để chọn:** λ trong {0,3; 1,0} và nhiệt độ teacher trong {0,5; 1,0; 2,0}, tổng sáu bộ. Chọn bằng Recall của 100 ảnh trên 1.403 câu val. Việc này không tốn thêm lượt chấm, vì chỉ cần điểm của 50 ảnh đầu.
- **Điểm Stage 1 khi trộn:** so hai cách, cosine với truy vấn gốc và với truy vấn đã cập nhật. Ảnh vòng hai có cosine gốc thấp nên cách đầu có thể kéo chúng xuống.

## Thiết kế LoRA cho WeMM

**Khớp với kiến trúc WeMM.** Decoder có 18 lớp `linear_attention` (Gated DeltaNet) và 6 lớp `full_attention`. [embed_lora.py](../../kaggle/embed_lora.py) viết cho Qwen3-VL nên phải sửa:

| Phần | Hiện tại | Cần cho WeMM |
| :--- | :--- | :--- |
| Module LoRA | Chỉ khớp 96 module, bỏ sót attention của 18/24 lớp | Thêm `in_proj_qkv`, `in_proj_z`, `out_proj`: 150 module |
| Prompt | Có system prompt, `add_generation_prompt=True` | Một lượt user: ảnh, rồi chỉ dẫn `mmeb` và câu. `add_generation_prompt=False` |
| Vector | Token cuối | Giữ nguyên. Tokenizer tự thêm `<embedding>` ở cuối |
| Từ vựng | Nguyên bản | Cắt bằng `vocab_prune.py` trước khi train |

Rank 32 có 31.260.672 tham số, tổng pipeline **3.987.925.824** theo cách đếm sau khi cắt từ vựng. Đã kiểm tra trên CPU với bản thu nhỏ trọng số ngẫu nhiên: mọi tensor LoRA có gradient, đệm bên phải không đổi vector.

**Loss:** `1,0 · KL(8B ‖ student) + 0,1 · InfoNCE`. Giảm InfoNCE từ 0,5 xuống 0,1 theo Tamber và cộng sự. InfoNCE che ảnh tham chiếu, ảnh gần trùng đích, ảnh 8B cho từ 0,5 và top 100 của WeMM chưa có điểm. Che như vậy là cần: 46% câu CIRR và 48% câu FashionIQ có ảnh chưa gán nhãn mà 8B chấm từ 0,5.

**Dữ liệu:** danh sách train của [V11](../decisions/0028-reranker-lora-v11.md), 9.749 câu.

- 2.565 câu do model đóng viết lại: đổi về câu gốc trong `source_text` của `rewrites.json` và tắt KL 8B cho nhóm này, vì 8B đã chấm trên câu viết lại.
- 1.694 câu LaSCo do GPT-3 sinh trong bản phát hành. Quyết định chung với V11.

**Thiết lập:** alpha 64, lr 5e-5, warmup 10%, clip 1,0, batch 32, 8 câu mỗi lượt forward, 2 epoch, đo ở độ mạnh 0,5 và 1,0. Đo KL trên các câu giữ riêng có điểm 8B. Nếu KL giảm chưa tới 5% thì không đo LoRA. Một nửa số lần đọc câu MERIT giữ ký hiệu `[REF1]`.

## Tiêu chí chọn trước khi chạy

- Tập chọn là **cả 1.403 câu** của `data/cir/val`, cùng V10, cùng 100 ảnh được chấm, theo Overall sau trộn.
- Bốn cấu hình: gốc, cập nhật, LoRA, LoRA + cập nhật. Chọn cấu hình cao nhất.
- LoRA chỉ được nhận khi mức tăng so với cấu hình tốt nhất không có LoRA có cận dưới 95% lớn hơn 0, vì nó thêm tham số và rủi ro dữ liệu.
- Điểm từng nguồn chỉ để đọc. Bỏ điều kiện riêng trên i-CIR và CIRCO: 303 câu quá ít, sai số ngẫu nhiên có thể loại nhầm một cấu hình tốt.
- Không dùng điểm PinPoint để chọn. Mẫu 1.000 câu chạy sau khi đã khóa.

## Hướng đã loại

| Hướng | Lý do |
| :--- | :--- |
| Học từ WeMM-9B | Thắng bỏ ngày 28/12 vì quota |
| Rocchio | Gần như không tăng trong phép thử |
| Head tuyến tính trên vector truy vấn | Không tăng trên miền chưa học. LoRA mạnh hơn trong paper Query-Only |
| Train cả phía ảnh | Kho ảnh sai cũ sau mỗi bước, mỗi checkpoint phải mã hóa lại 62.434 ảnh |
| MegaPairs | Nhóm đã [thử và loại](../experiments/README.md#megapairs) |
