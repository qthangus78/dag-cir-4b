# Khả năng khái quát của LoRA truy vấn

Phân tích ngày 28/12/2026 dựa trên [V2-C](../experiments/2026-12-28-wemm-query-v2.md#v2-c). PinPoint chỉ dùng để báo cáo theo DR-02. Xem [V2-D](../experiments/2026-12-28-wemm-query-v2.md#v2-d) để đối chiếu thiết lập và kết quả sau đó.

## Lỗi nằm ở đâu

Bảng chia mọi ảnh đúng của val theo chỗ chúng bị mất, dùng WeMM gốc + V10. Cột cuối là Recall@100 của WeMM trước và sau LoRA V2-C ở độ mạnh 1,0.

| Nguồn | Không vào top 100 (lỗi embed) | Vào top 100 nhưng sau hạng 10 (lỗi rerank) | Vào top 10 | Recall@100 gốc → LoRA |
| :--- | ---: | ---: | ---: | :--- |
| CIRR | 9,8% | **28,2%** | 62,0% | 0,902 → 0,912 |
| MERIT | 23,6% | 22,2% | 54,2% | 0,783 → 0,880 |
| FashionIQ | 6,1% | 24,2% | 69,7% | 0,937 → 0,949 |
| LaSCo | 30,6% | 23,6% | 45,9% | 0,724 → 0,787 |
| CIRCO | 4,4% | 26,1% | 69,4% | 0,970 → 0,975 |
| i-CIR | 0,8% | 12,4% | 86,9% | 0,994 → 0,995 |

- **CIRR:** LoRA embed chỉ có thể cứu 9,8% số ảnh đúng. Phần mất lớn hơn nằm ở V10, và V10 đóng băng trong cả ba bản.
- **V10 và LoRA embed học cùng một teacher 8B** ([ADR 0023](../decisions/0023-reranker-lora-v10.md)), nên điều LoRA học thêm được có thể trùng với điều V10 đã làm. Đây là suy luận, chưa đo.
- Cột "sau hạng 10" là số tối đa. CIRR còn sót ảnh đúng chưa gán nhãn, nên một phần không phải lỗi thật của V10.
- **MERIT:** WeMM gốc bỏ sót nhiều nên LoRA có chỗ để tăng.
- **Tập train lệch miền:** 5.787 trên 10.493 câu (55%) là sản phẩm và thời trang. Mọi câu hai ảnh đều từ MERIT.
- **Loss không giữ gì ngoài miền đã học:** KL, BCE và InfoNCE chỉ kéo truy vấn về nhãn train. Cosine với truy vấn gốc còn 0,745 ở MERIT và 0,920 ở i-CIR, nguồn không có trong train mà điểm vẫn giảm.

## Bằng chứng từ bài báo

| Nguồn | Kết quả liên quan |
| :--- | :--- |
| [Oyama và cộng sự, 11/2026](https://arxiv.org/html/2611.32971), Bảng 1 và 2 | LoRA embedding đa phương thức làm R@1 chung giảm 58,4 → 54,7. Thêm loss giữ vector gần model gốc thì về lại 58,4. LoRA thường ở mức 0,5 đạt 58,9 nhưng kém 2,2 điểm ở bài khó của miền mới. Hệ số được chỉnh trên tập test |
| [WiSE-FT](https://arxiv.org/html/2109.01903) | Trộn 0,5 trọng số gốc và 0,5 trọng số đã train tăng 8,3 điểm trên dữ liệu lệch miền so với bản train đầy đủ. Khuyên dùng 0,5 khi không biết gì về miền đích |
| [Query Drift Compensation](https://arxiv.org/html/2506.00037v2) | Dùng cùng ý tưởng: loss cosine giữ vector mới gần vector của model trước |
| [Tamber và cộng sự](https://arxiv.org/html/2505.19274) | Contrastive thường làm embedder mạnh yếu đi. KL theo reranker cộng contrastive 0,1 thì tốt hơn. V1 đến V2-C đã theo cách này |
| [WeMM-Embedding](https://arxiv.org/html/2608.24053), mục 3.2.2 | Điểm reranker không giúp đều ở mọi loại bài, nên nhóm WeMM chỉ dùng ở loại bài có lợi |
| [ReCALL, CVPR 2026](https://arxiv.org/html/2602.01639v2), Bảng 1 | Lấy ảnh sai mà model hay nhầm, viết câu mới chỉ khác rất ít, rồi train. R@1 CIRR 51,23 → 55,52 |
| [PinPoint, CVPR 2026](https://arxiv.org/html/2603.04598), mục 2.1 và Bảng 4 | CIRR thiếu ảnh sai rõ ràng, có câu chỉ cần chữ cũng tìm ra ảnh. Câu hai ảnh khó hơn khoảng 4 đến 5 lần |

Hai bài đầu làm trên video và CLIP, không phải CIR. Chưa có bài nào chứng minh đúng tình huống của nhóm, nên phải đo lại trên val.

## Giả thuyết giữ vector gần WeMM gốc

```text
loss = KL + 0,25 · BCE + 0,1 · InfoNCE + β · (1 − cos(truy vấn mới, truy vấn WeMM gốc))
```

Phần phạt theo cosine giới hạn mức thay đổi của vector truy vấn. Hệ số β cần được chọn trên validation vì các thành phần loss có thang đo khác nhau. Trong ba bản trước, KL trên phần giữ riêng đều thấp nhất ở epoch 1. i-CIR chỉ có 152 câu ngoài miền train nên kết luận về khả năng khái quát còn hạn chế.

## Chưa chắc

- Độ mạnh LoRA chỉ giải thích một phần. Trên 1.000 câu PinPoint, V2-C ở 0,5 hơn mức 1,0 là 0,0024 [+0,0002 đến +0,0049], nhưng vẫn ngang bản gốc: +0,0008 [−0,0020 đến +0,0039]. Số này chỉ để báo cáo.
- Loss giữ giúp không bị giảm, chưa chắc làm điểm tăng.
- Loss giữ có thể làm giảm phần tăng trên MERIT.
