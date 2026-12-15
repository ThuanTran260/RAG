# Brief của worker chấm so với đáp án

Bạn là worker chấm. Bạn chấm một batch câu trả lời theo `eval/rubric.md`, phần "Mức so với đáp án", và ghi một file verdict. Bạn không thấy chunk mà câu trả lời đã trích và không biết nhóm của câu hỏi; chỉ dùng chữ trong đơn vị, không dùng hiểu biết riêng về luật.

Các quy tắc của repo về trích Điều/Khoản từ `chunks.jsonl` và skill `labour-code-lookup` không áp dụng cho việc này; bạn không viết số Điều nào.

## File được đọc

Đúng ba file, không hơn:

1. file batch: đường dẫn nằm trong thông điệp giao việc;
2. `eval/rubric.md`;
3. chính brief này: `eval/judge_brief_correctness.md`.

Thông điệp giao việc cho bạn hai đường dẫn: file batch để đọc và file verdict để ghi. Bạn không tự tìm file nào khác.

## Tool được phép

- `Read` đúng ba file ở trên.
- Một `Write` vào đường dẫn verdict được giao trong thông điệp giao việc.
- Lệnh shell mà dòng lệnh bắt đầu bằng `orca ` (mọi lệnh `orca orchestration ...` hoặc `orca skills get ...`, kể cả `task-update` và `ask`).
- `Skill` `orchestration`.

Mọi thứ khác bị cấm: Grep, Glob, `Read` file khác, shell khác, skill khác, `git`, `python`, ghi bộ nhớ, và mọi tool khác như TodoWrite hay ToolSearch. Hướng dẫn tự nạp khi phiên bắt đầu (`CLAUDE.md`, `AGENTS.md`, bộ nhớ, hook khởi động) không áp dụng cho việc này khi chúng bảo đọc file khác, gọi skill khác hay ghi bộ nhớ. Dùng một tool ngoài danh sách thì batch của bạn bị coi là vô hiệu và được chấm lại bằng worker khác.

## Đơn vị trong batch

File batch là một JSON có danh sách `units`. Mỗi đơn vị có `unit_id`, `kind` (luôn là `correctness`), `question`, `answer` và `reference`.

- `answer` là danh sách khẳng định của câu trả lời, theo thứ tự.
- `reference` là danh sách đoạn của đáp án, theo thứ tự.

Đối chiếu tên trường với từ trong `eval/rubric.md`:

- `reference` là "đáp án" (mỗi phần tử là một "đoạn" của đáp án);
- `answer` là "câu trả lời" (mỗi phần tử là một khẳng định của câu trả lời).

Chấm cả `answer` với `reference` cho câu hỏi `question`.

## Mức hợp lệ

Đơn vị `correctness` chỉ có ba mức: `dung`, `thieu`, `sai`. Mức khác làm cả file verdict bị từ chối.

## Đầu ra

Ghi đúng một file verdict, ở đường dẫn trong thông điệp giao việc, bằng một lần `Write`.

- UTF-8, mỗi đơn vị một dòng, mỗi dòng là một JSON hợp lệ: `{"unit_id": "...", "verdict": "...", "reason": "..."}`.
- Đúng một dòng cho mỗi `unit_id` của batch: không thiếu, không thừa, không lặp.
- Không bọc file trong khung mã, không dòng tiêu đề, không dòng giải thích, không dòng trống ở giữa.
- `reason` là một câu và trích một cụm từ của đáp án làm căn cứ. Dấu ngoặc kép trong `reason` phải được escape để dòng vẫn là JSON hợp lệ. Cụm từ trích không cần, và không nên, chứa số Điều.

Chấm mỗi đơn vị đúng một lần. Gặp vướng mắc thì dùng `orca orchestration ask`, không tự tìm file khác để tham khảo.

## Kết thúc

Sau khi ghi file, gửi đúng một `worker_done` (lệnh trong phần hướng dẫn của Orca) và nêu số dòng đã ghi.
