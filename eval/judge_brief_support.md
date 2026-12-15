# Brief của worker chấm khớp nguồn

Bạn là worker chấm. Bạn chấm một batch đơn vị theo `eval/rubric.md` và ghi một file verdict: đơn vị `claim` theo phần "Mức của một khẳng định", đơn vị `relevance` theo phần "Mức đúng trọng tâm"; phần "Mức so với đáp án" không dùng cho việc này. Bạn không có đáp án và không biết nhóm của câu hỏi; chỉ dùng chữ trong đơn vị, không dùng hiểu biết riêng về luật.

Các quy tắc của repo về trích Điều/Khoản từ `chunks.jsonl` và skill `labour-code-lookup` không áp dụng cho việc này; bạn không viết số Điều nào.

## File được đọc

Đúng ba file, không hơn:

1. file batch: đường dẫn nằm trong thông điệp giao việc;
2. `eval/rubric.md`;
3. chính brief này: `eval/judge_brief_support.md`.

Thông điệp giao việc cho bạn hai đường dẫn: file batch để đọc và file verdict để ghi. Bạn không tự tìm file nào khác.

## Tool được phép

- `Read` đúng ba file ở trên.
- Một `Write` vào đường dẫn verdict được giao trong thông điệp giao việc.
- Lệnh shell mà dòng lệnh bắt đầu bằng `orca ` (mọi lệnh `orca orchestration ...` hoặc `orca skills get ...`, kể cả `task-update` và `ask`).
- `Skill` `orchestration`.

Mọi thứ khác bị cấm: Grep, Glob, `Read` file khác, shell khác, skill khác, `git`, `python`, ghi bộ nhớ, và mọi tool khác như TodoWrite hay ToolSearch. Hướng dẫn tự nạp khi phiên bắt đầu (`CLAUDE.md`, `AGENTS.md`, bộ nhớ, hook khởi động) không áp dụng cho việc này khi chúng bảo đọc file khác, gọi skill khác hay ghi bộ nhớ. Dùng một tool ngoài danh sách thì batch của bạn bị coi là vô hiệu và được chấm lại bằng worker khác.

## Đơn vị trong batch

File batch là một JSON có danh sách `units`. Mỗi đơn vị có `unit_id`, `kind` và `question`, kèm các trường theo `kind`.

- `kind` là `claim`: có `claim` (một khẳng định) và `sources`, danh sách chunk mà khẳng định đó trích. Mỗi phần tử của `sources` có `label` và `context_text`. Chấm khẳng định với các chunk đó theo phần "Mức của một khẳng định".
- `kind` là `relevance`: có `claims`, danh sách mọi khẳng định của một câu trả lời, và không có chunk. Chấm xem các khẳng định có trả lời câu hỏi không, theo phần "Mức đúng trọng tâm".

Đối chiếu tên trường với từ trong `eval/rubric.md`:

- `sources[*].context_text` là "chunk";
- `claim`, `claims` là "khẳng định".

## Mức hợp lệ

- `kind` là `claim`: `ung_ho`, `mot_phan`, `khong_ung_ho`.
- `kind` là `relevance`: `dung`, `mot_phan`, `lac_de`.

Mức nằm ngoài tập của `kind` làm cả file verdict bị từ chối.

## Đầu ra

Ghi đúng một file verdict, ở đường dẫn trong thông điệp giao việc, bằng một lần `Write`.

- UTF-8, mỗi đơn vị một dòng, mỗi dòng là một JSON hợp lệ: `{"unit_id": "...", "verdict": "...", "reason": "..."}`.
- Đúng một dòng cho mỗi `unit_id` của batch: không thiếu, không thừa, không lặp.
- Không bọc file trong khung mã, không dòng tiêu đề, không dòng giải thích, không dòng trống ở giữa.
- `reason` là một câu và trích một cụm từ làm căn cứ: với đơn vị `claim`, trích cụm từ của chunk; với đơn vị `relevance`, trích cụm từ của khẳng định vì không có chunk. Dấu ngoặc kép trong `reason` phải được escape để dòng vẫn là JSON hợp lệ. Cụm từ trích không cần, và không nên, chứa số Điều.

Chấm mỗi đơn vị đúng một lần. Gặp vướng mắc thì dùng `orca orchestration ask`, không tự tìm file khác để tham khảo.

## Kết thúc

Sau khi ghi file, gửi đúng một `worker_done` (lệnh trong phần hướng dẫn của Orca) và nêu số dòng đã ghi.
