# ADR 0021 — Fullval BGE50/100 và regularized residual + Qwen HF

- **Ngày:** 2026-12-11
- **Trạng thái:** Đã chuẩn bị code/notebook; chờ người dùng chạy test và GPU.

## Bối cảnh

[Pilot RTX](../experiments/2026-12-11-candidate-pools-rtx6000-review.md) cho thấy BGE100
tăng Overall nhẹ so BGE50, còn ensemble tăng độ phủ nhưng giảm xếp hạng. Chưa có
ensemble fullval. [T4 stage1](../experiments/2026-12-11-native-residual-t4x2-review.md)
cho tín hiệu regularization tốt hơn cùng head λ0 cả3seed, nhưng CI chứa0 và NegRecall tăng.
Cần xác nhận tác động ở hai tầng trước khi dành GPU cho thêm encoder hoặc chọn checkpoint.

## Quyết định

1. RTX6000 giữ Internet OFF/BF16, full4181query: BGE50/BGE100, output50, cùng Qwen HF
   và α0,68 cố định; thêm α0 đối chứng stage1, paired group CI2000mẫu, không sweep. Chấm Top100 một lần/query,
   BGE50 dùng đúng subset score. Bỏ Clipstral và Input extra; code Dataset mới v4,
   giữ CIRR/deps/runtime cũ. Cùng caption trực tiếp như baseline RTX trước.
   Minmax prior vẫn tính trong từng pool; không diễn giải delta như chỉ thêm candidate
   trong khi giữ tuyệt đối thang prior Top50.
2. T4x2 Internet ON: tái tạo frozen BGE FP16 cache theo reservation/overlap protocol cũ,
   chỉ train regularized λ1 seeds42/43/44,8epoch cuối. Không train λ0 lần nữa và không
   chọn seed. So native/3head Top50 bằng cùng Qwen HF FP16, QueryNormalizer cho cả
   backbone và reranker, α0/0,68. Đây là4arm độc lập, không ensemble3head.
3. T4 chia query thành hai shard rời, score union candidate của4arm mỗi cặp một lần,
   trừ probe/warmup. Mặc định pilot128 vì integration mới; fullval khi đổi limit0 ở run mới.
   Không upload checkpoint cũ: train/cache lặp có chủ đích để notebook tự chạy từ nguồn
   công khai; chưa triển khai resume/import cache cũ.
4. Tái dùng HF đã đo; vLLM RTX vẫn thiếu wheelhouse offline và chưa có parity GPU.
   Không thay backend trong phép so head/pool này.
5. Giữ hai đường dẫn notebook hiện hành để không thêm entry point gây nhiễu; tiêu đề/nội dung
   đổi theo run mới, tên file còn dấu workflow cũ. Generator mới backup bytes notebook
   cũ dưới `outputs/notebook_versions/`; generator lịch sử xuất `outputs/legacy_notebooks/`.

## Ngân sách và tuân thủ

| Pipeline | Tổng tham số |
| --- | ---: |
| Native BGE + Qwen | 2.555.148.545 |
| Một native-residual head + BGE + Qwen | **2.566.168.321** |
| Shared experiment, tính cả3head khác seed một lần | **2.588.207.873** |

Head11.019.776 gồm projection589.824; khác head DAG cũ10.429.952. Không đổi
default pipeline hoặc gộp ba head để phục vụ. Auditor runtime đếm PyTorch từng model,
tính cả BGE indexing đã unload; tất cả dưới4B. Hai GPU dùng bản sao cùng Qwen weights,
không phải hai model độc lập cộng thành ensemble. Chỉ nguồn/license đã khai báo,
inference local HF, không API AI. Train guard ở cả entry/loader, train cache gọi overlap guard.
Val không vào loss, PinPoint không được dùng. Mọi output validation `valid_for_submission:false`.

## Hệ quả

Giữ config/source/partition/cache/checkpoint hashes, identity checks, per-seed/per-query
metrics và grouped bootstrap; không promote. BGE100 fullval có418.100cặp, gấp đôi
BGE50; không gọi shared timing là latency riêng từng arm. T4 ghi riêng encoding,
train, cached search, từng GPU inference và concurrent phase wall gồm load/calibration.
Không lấy cached timing hoặc CI trên val đã xem làm bằng chứng private-test/online latency.
Chưa có kết quả GPU cho hai config mới; người dùng chạy test/đóng gói theo rule PowerShell.
