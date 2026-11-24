@AGENTS.md

## Riêng cho Claude Code

Hướng dẫn chung ở trên nằm trong `AGENTS.md` để mọi coding agent đọc cùng một bộ luật. Sửa luật ở đó, không sửa ở đây. Mục này chỉ chứa những gì riêng của Claude Code.

- Các rule theo đường dẫn trong `.claude/rules/` tự nạp khi bạn đụng tới file liên quan (training, models/configs, submission, evaluation).
- Trước khi kết thúc mọi thay đổi trong `src/models/`, `src/training/`, `src/data/`, `src/pipeline/`, `configs/` hoặc `scripts/`, giao cho subagent `compliance-auditor` review và sửa những gì nó báo.
- Dùng plan mode cho thay đổi thêm, đổi hoặc thay kích thước model. Những thay đổi này ảnh hưởng ngân sách 4B (CR-03) và cần một ADR trong `docs/decisions/`.
- Skill: `/log-experiment` ghi một lần chạy vào `docs/experiments/`. `/prepare-submission` chạy checklist trước khi nộp Codabench.
- Máy dùng Windows: khi đưa lệnh cho người dùng, ưu tiên cú pháp PowerShell.
- Trả lời người dùng bằng tiếng Việt.
- Ghi chú cá nhân không chia sẻ cho nhóm để trong `CLAUDE.local.md` (đã git-ignore).
