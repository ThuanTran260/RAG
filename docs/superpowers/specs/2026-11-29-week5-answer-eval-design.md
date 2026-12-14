# Tuần 5: Đo độ chính xác của câu trả lời có trích dẫn (Design)

Trạng thái (15/12/2026): bản đã sửa theo review Opus (`.cache/orchestration/design-review/week5-report.md`: blocker B1–B7, dẫn chứng sai F1–F5, nit 1–16).
- Người dùng giao việc duyệt cho reviewer Opus và người điều phối.
- Ba câu hỏi của reviewer được người điều phối chốt theo khuyến nghị (mục 12).

## 1. Mục đích

Người đọc README hoặc CV phải thấy được hai điều:

- câu trả lời của hệ thống chính xác đến đâu;
- trích dẫn Điều/Khoản trong câu trả lời có đúng nguồn không.

Tuần 3 và Tuần 4 mới đo truy xuất. Recall@5 mức Điều đã là 1,000 trên bộ câu đóng băng, nên con số người dùng thật sự thấy phải lấy từ câu trả lời của `ask`.

## 2. Mục tiêu, ngoài phạm vi, anti-goal

**Mục tiêu**

1. Chạy pipeline `ask` với cấu hình đang ship trên cả 127 câu của bộ `577b8392afeb`, đúng một lần. Lưu toàn bộ `GenerationResult` để mọi phép chấm sau đều dựa trên cùng một bộ câu trả lời.
2. Tính tự động, không qua model chấm: trích đúng Điều, trích đúng Khoản, từ chối đúng và từ chối nhầm (mục 5).
3. Cho Opus chấm từng khẳng định so với chunk mà khẳng định đó trích (mục 6.1–6.4). Opus không được thấy đáp án.
4. Lượt chấm thứ hai, tách riêng: Opus chấm từng câu trả lời so với đáp án (mục 6.7). Kết hợp với M1 thành M5, tức "trả lời đúng và trích đúng Điều".
5. Phép thử bỏ đáp án trên 30 câu mới (15 cặp), nằm ngoài bộ đóng băng (mục 7).
6. Viết bảng "Chất lượng câu trả lời" vào README và một mục Tuần 5 vào `eval/results.md`.

**Ngoài phạm vi**

- Reranker. Chỉ mở thử nghiệm reranker khi luật ở 5.6 cho phép, và thử nghiệm đó cần một spec riêng có pre-registration.
- Chunk theo Điều. Trích tới Khoản đã rõ hơn trích cả Điều, và đầu mỗi chunk đã có tên Chương và tên Điều. Mục này chuyển vào backlog.
- Sửa prompt, `generate` hoặc truy xuất. Tuần này chỉ đo, không chỉnh.
- RAGAS: kéo theo `langchain`, `langchain-core`, `langchain-community`, `langchain_openai` (đã kiểm tra bản 0.4.4 trên PyPI ngày 29/11/2026), và cần một model chấm ngoài.
- API và frontend. Phần này thuộc luồng demo, spec `2026-12-15-demo-slice-design.md`.
- Hiển thị phần dẫn của Điều trong `ask`. `render_result` không in phần dẫn của Điều (53 chunk Khoản thuộc 12 Điều có phần dẫn). Luồng demo giải quyết việc này bằng `GET /articles/{number}`.

**Anti-goal** (làm thế này thì xem như thất bại, dù code chạy được):

- Chỉnh prompt, brief chấm hay tiêu chí sau khi xem kết quả, rồi báo số mới như thể đã đăng ký trước.
- Chấm lại một batch tới khi số liệu đẹp hơn.
- Model chấm khớp nguồn thấy `gold_ids` hoặc `gold_articles`, khiến nó chấm theo đáp án thay vì theo nguồn.
- Đưa tỷ lệ % mà không có tử số và mẫu số.
- Dùng cụm "đã xác minh" hoặc "chính xác 100 %" cho số do model chấm. Spec Tuần 2 (`2026-11-15-week2-generation-design.md`, mục 6) cấm cụm này.

## 3. Ràng buộc

- Repo **public**. Khóa API chỉ đọc từ môi trường, không xuất hiện trong log, file run, meta hay brief.
- Câu hỏi mới và mọi số Điều/Khoản phải trích từ `data/processed/chunks.jsonl` (skill `labour-code-lookup`).
- Pipeline tự viết, không dùng LangChain hay LlamaIndex. Thiết kế này không cần dependency mới.
- **Gemini** `gemini-3.5-flash-lite` dùng gói trả phí. Ước tính 127 + 30 + 30 = 187 request, cộng các lần thử lại. `app/rag/llm.py` không đặt temperature (chỉ đặt `thinking_level`, `llm.py:99-102`), nên câu trả lời không tất định. Vì thế mục tiêu 1 chạy một lần và mọi phép chấm dựa trên file đã lưu.
- **Opus** chạy trong worker Orca (`claude-opus-5-5`), tính vào quota Claude. Ước tính khoảng 20 worker có ngữ cảnh mới:
  - khoảng 10 batch khớp nguồn và 3 batch đúng trọng tâm;
  - 3 batch so với đáp án;
  - 2 worker chấm lặp;
  - phần chấm của phép thử bỏ đáp án.
- File report phải ghi từ Git Bash: `>` của PowerShell 5.1 làm hỏng UTF-8.

## 4. Hiện trạng đã kiểm chứng (15/12/2026, `main` tại `ea99cc6`; code không đổi so với `2c85c43`)

- `app/rag/ask.py` chạy `prepare_query` → `retrieve(query, k=5)` → `generate`. `retrieve` dùng `default_retriever()`: dense, `ARTICLE_PROMOTION=true`, trên collection dense-only (`app/rag/retriever.py:283-293`, `app/core/config.py:49-52`).
- **`GenerationResult`** (`app/rag/generate.py:69-77`) có các trường:
  - `status`: `answered` hoặc `insufficient`;
  - `reason`: `no_contexts`, `model_insufficient` hoặc `None`;
  - `claims`: mỗi phần tử là `Claim(text, sources)`, với `sources` là các id `S#`;
  - `sources`: các `CitedSource` gồm `source_id`, `chunk_id`, `label`, `article_title`, `text`, `score` (`:60-66`);
  - `unsupported_articles`, `requested_model`, `response_model`, `retrieved`.
- Giới hạn: `MAX_CLAIMS = 6`, `MAX_SOURCES_PER_CLAIM = 3`, `MAX_CONTEXTS = 8` (`app/rag/prompts.py:12-14`).
- **Các lỗi khiến `ask` thoát mà không có câu trả lời** (`app/rag/ask.py:55-81`):
  - `ValidationError` của settings;
  - `InvalidQueryError`, `QdrantUnavailableError`, `CollectionNotIndexedError`, `InvalidCollectionDataError`, `EmbeddingModelUnavailableError`;
  - `GenerationInputError`;
  - `UnexpectedResponse` của Qdrant;
  - `LLMError` và các lớp con: `LLMConfigError`, `LLMAuthError`, `LLMRateLimitError`, `LLMRequestError`, `LLMUnavailableError`, `LLMBadResponseError` (`llm.py:39-67`);
  - `AnswerValidationError(code)`.
- **Bộ câu:** 127 câu (45 direct, 45 paraphrase, 12 article_ref, 25 out_of_scope). Mỗi câu có `gold_ids` và `gold_articles`. Năm câu trong phạm vi có nhiều chunk đáp án:
  - q061/q062: `d129:k1` và `d164:k2`;
  - q075/q076: `d189:k3`, `d193:k3`, `d197:k3`;
  - q092: cả ba Khoản của Điều 12.
- **Corpus:** 676 chunk, gồm 639 chunk theo Khoản và 37 chunk cả Điều. `context_text` (`ingestion/chunker.py:8-16`) gồm tên văn bản, Chương, Mục, "Điều N. tên", phần dẫn và nội dung Khoản.

## 5. Chỉ số tự động (pre-registration)

Các định nghĩa sau cố định từ commit bản spec đã duyệt. Tử số và mẫu số luôn được báo cùng tỷ lệ.

1. **Kết cục của mỗi câu** thuộc đúng một trong bốn loại:
   - `answered`;
   - `insufficient`;
   - `invalid_answer` (`AnswerValidationError`, ghi kèm `code`);
   - `error` (`LLMError` vẫn còn sau khi đã thử lại theo 8.2).

   `error` chỉ là trạng thái tạm. Khi chạy tiếp (8.2), câu `error` được chạy lại. Một lần chạy chỉ xong khi mọi câu đã có kết cục khác `error`. Nếu sau lần chạy đầu và ba lần chạy tiếp (tổng cộng bốn lần gọi `run_answers.py`) mà vẫn còn câu `error`, dừng và báo người dùng; khi đó mọi mẫu số ghi rõ "trừ n câu lỗi".
2. **Trích đúng Điều (M1).** Một câu in-scope `answered` tính là đúng khi có ít nhất một `CitedSource.chunk_id` thuộc một Điều trong `gold_articles`.
   - Báo hai mẫu số: số câu in-scope `answered`, và 102 câu in-scope. Trên mẫu số 102, câu `insufficient` và `invalid_answer` tính là sai.
   - Báo thêm theo nhóm direct, paraphrase và article_ref.
   - Báo kèm khoảng Clopper–Pearson hai phía 95 % trên mẫu số 102.
3. **Trích đúng Khoản (M1k).** Một câu in-scope `answered` tính là đúng khi có ít nhất một `chunk_id` được trích nằm trong `gold_ids`. Chunk cả Điều khớp khi id của nó nằm trong `gold_ids`.
4. **Trích sai Điều (M1x).** Đếm số câu in-scope `answered` có ít nhất một nguồn được trích không thuộc `gold_articles`. Chỉ báo cáo, không tính là lỗi: một câu trả lời có thể trích thêm một Điều liên quan mà vẫn đúng.
5. **Từ chối.** Hai số:
   - **R-đúng:** số câu out_of_scope có kết cục `insufficient`, trên 25.
   - **R-nhầm:** số câu in-scope có kết cục `insufficient`, trên 102.

   `invalid_answer` không tính vào số nào, kể cả với câu out_of_scope: trả JSON sai luật không phải là từ chối đúng. Số câu `invalid_answer` được báo riêng. Cả hai số báo kèm khoảng Clopper–Pearson hai phía 95 % (`eval/stats.py:69`). Ngoài ra báo số câu có `unsupported_articles` khác rỗng.
6. **Luật mở thử nghiệm reranker.** Gọi F là tập câu in-scope `answered` mà M1 sai. Tuần 5b chỉ được đề xuất thử nghiệm reranker khi |F| ≥ 5 và ít nhất 5 câu trong F có chunk của Điều đúng nằm trong `retrieved` nhưng không ở hạng 1. Nếu không đạt, reranker vào backlog, kèm số liệu.
7. **Ngữ cảnh có liên quan** (context relevance, Gao và cộng sự §VI.C) đo tự động: tỷ lệ câu in-scope có chunk của Điều đúng trong `retrieved`, trên 102 trừ số câu lỗi. Model chấm không chấm mục này. Kết quả dự kiến xấp xỉ 1,000, vì R@5 mức Điều đã là 1,000 (`eval/results.md`), nên đây không phải con số phân biệt.

## 6. Model chấm (pre-registration)

### 6.1. Đầu vào và đầu ra của lượt khớp nguồn

- **Đơn vị chấm** là một khẳng định, đi kèm toàn bộ chunk mà khẳng định đó trích (tối đa 3).
  - Model chấm thấy: câu hỏi, một khẳng định, `label` và `context_text` của các chunk được trích.
  - `context_text` là đúng phần text mà model sinh câu trả lời đã nhận (`app/rag/prompts.py:82`). Nếu chỉ dùng `text` thì thiếu tên Điều và phần dẫn, khi đó một khẳng định đúng như "sa thải" ở `d125:k1` sẽ bị chấm oan. `CitedSource.text` chỉ là `chunk.text` (`app/rag/generate.py:224`), nên `judge_batches.py` lấy `context_text` từ `data/processed/chunks.jsonl` theo `chunk_id`.
  - Model chấm không thấy: đáp án, nhóm câu, các khẳng định khác, và chunk không được trích.
- Mỗi câu trả lời được chấm thêm một mục **đúng trọng tâm** (answer relevance). Ở mục này, model chấm thấy câu hỏi và toàn bộ khẳng định, không thấy chunk.
- **Phạm vi chấm:**
  - bộ đóng băng: mọi khẳng định và mục đúng trọng tâm của mọi câu `answered`, kể cả câu out_of_scope đã trả lời;
  - phép thử bỏ đáp án: mọi khẳng định và mục đúng trọng tâm của câu `answered`;
  - lần chạy đối chứng (7.3) không được chấm.
- **Đầu ra:** một dòng JSON cho mỗi đơn vị, gồm `{"unit_id", "verdict", "reason"}`. `reason` dài tối đa một câu và phải trích cụm từ của chunk làm căn cứ. Với mục đúng trọng tâm (không có chunk), `reason` trích cụm từ của khẳng định.

### 6.2. Tiêu chí chấm khẳng định (khóa nguyên văn vào `eval/rubric.md`)

- **`ung_ho`:** mọi nội dung pháp lý trong khẳng định đều được các chunk nêu ra hoặc suy ra trực tiếp. Nội dung pháp lý gồm chủ thể (người lao động hay người sử dụng lao động), con số, thời hạn, điều kiện và ngoại lệ. Diễn đạt lại thì được, miễn không đổi nghĩa.
- **`mot_phan`:** phần chính được ủng hộ, nhưng khẳng định có thêm chi tiết mà chunk không nêu, hoặc bỏ mất một điều kiện. Không có chi tiết nào trái với chunk.
- **`khong_ung_ho`:** rơi vào một trong các trường hợp sau:
  - nội dung chính không có trong chunk;
  - có chi tiết trái với chunk;
  - sai chủ thể, sai con số hoặc sai thời hạn;
  - bỏ một điều kiện làm đảo nghĩa.
- Chỉ dùng chữ trong chunk. Không dùng hiểu biết riêng về luật, kể cả khi khẳng định đúng với luật ngoài đời.

### 6.3. Tiêu chí đúng trọng tâm

- **`dung`:** các khẳng định trả lời thẳng câu hỏi.
- **`mot_phan`:** các khẳng định trả lời được một phần câu hỏi, hoặc lẫn ý không liên quan.
- **`lac_de`:** các khẳng định không trả lời câu hỏi.

### 6.4. Chỉ số của lượt khớp nguồn

- **M2 (chỉ số chính):** tỷ lệ khẳng định được chấm `ung_ho` trên tổng số khẳng định của các câu in-scope `answered`. Báo thêm tỷ lệ `ung_ho` cộng `mot_phan`, và tách theo nhóm câu.
- **M2-câu:** tỷ lệ câu in-scope `answered` có mọi khẳng định được chấm `ung_ho`.
- **M3:** phân bố ba mức đúng trọng tâm trên các câu in-scope `answered`.
- Câu out_of_scope đã trả lời: báo riêng số câu và phân bố mức chấm khẳng định, không gộp vào M2 hay M3.
- Mẫu ở 6.5 và 6.6 chỉ rút từ khẳng định của câu in-scope trong bộ đóng băng.

### 6.5. Độ ổn định của model chấm

Một worker Opus thứ hai, có ngữ cảnh mới, chấm lại 20 khẳng định chọn ngẫu nhiên với seed cố định 5. Báo số khẳng định mà hai lần chấm ra cùng mức, trên 20. Không có ngưỡng đạt; số này chỉ để báo cáo.

**Cách rút mẫu** (áp dụng cho 6.5, 6.6 và 6.7): xếp tập theo (id câu, chỉ số khẳng định), hoặc theo id câu khi đơn vị là một câu (6.7), rồi rút bằng `random.Random(seed).sample(tập, n)`.

### 6.6. Người duyệt (tùy chọn)

Người dùng duyệt 15 khẳng định chọn ngẫu nhiên với seed 15, mất khoảng 20 phút.

- Mỗi dòng trong file duyệt gồm: khẳng định, chunk được trích, mức Opus đã chấm, và một ô để người dùng ghi đồng ý hay không.
- Có duyệt thì README ghi "người duyệt lại 15 khẳng định, khớp x/15".
- Không duyệt thì README ghi "chấm bằng model, chưa có người duyệt".

### 6.7. Lượt chấm so với đáp án (người dùng chọn ngày 02/12/2026)

Đây là lượt chấm thứ hai, tách hẳn khỏi lượt chấm khớp nguồn (6.1–6.4). Lượt này trả lời câu hỏi: câu trả lời có đúng so với đáp án không. Một khẳng định có thể khớp với Khoản nó trích mà vẫn trả lời sai, vì đó là Khoản sai hoặc vì thiếu con số chính.

- **Đơn vị chấm** là một câu in-scope `answered` của bộ đóng băng.
  - Model chấm thấy: câu hỏi, toàn bộ text khẳng định (không có `[S#]`), và `context_text` của mọi chunk trong `gold_ids`.
  - Model chấm không thấy: chunk được trích, kết quả của lượt khớp nguồn, nhóm câu và `note`.
- **Tiêu chí** (khóa nguyên văn vào `eval/rubric.md`, phần riêng):
  - **`dung`:** câu trả lời nêu đủ nội dung pháp lý mà đáp án dùng để trả lời câu hỏi: chủ thể, con số, thời hạn, và điều kiện cần cho câu hỏi đó. Không có chi tiết nào trái với đáp án. Chi tiết thêm mà đáp án không nêu thì được, miễn không trái.
  - **`thieu`:** không trái với đáp án, nhưng thiếu ít nhất một nội dung cần để trả lời câu hỏi, ví dụ thiếu con số hoặc thiếu một trong các trường hợp mà câu hỏi hỏi.
  - **`sai`:** có chi tiết trái với đáp án (sai chủ thể, sai con số, sai thời hạn), hoặc trả lời bằng một quy định khác không trả lời câu hỏi.
  - **Đáp án gồm nhiều đoạn.** Mỗi đoạn có thể là một căn cứ riêng đủ để trả lời. Câu trả lời `dung` khi nó trả lời đủ câu hỏi theo ít nhất một đoạn và không trái với đoạn nào. Chỉ khi câu hỏi hỏi toàn bộ nội dung của một Điều ("Điều N quy định gì?"), câu trả lời mới phải nêu ý chính của mọi đoạn; nêu đúng chủ đề và các ý chính là đủ, không cần chép từng chi tiết.
  - Chỉ dùng chữ trong đáp án, không dùng hiểu biết riêng về luật.
- **Cách ly:** các worker của lượt này khác với các worker của lượt khớp nguồn. Batch của lượt này không chứa chunk được trích hay mức chấm khớp nguồn. Mỗi batch do một worker Opus có ngữ cảnh mới chấm. Câu direct và câu paraphrase của cùng một cặp (cùng đáp án) nằm ở hai batch khác nhau.
- **Chỉ số M4:**
  - số câu `dung` trên 102 câu in-scope, kèm khoảng Clopper–Pearson hai phía 95 %; câu `insufficient`, `invalid_answer` và câu chưa được chấm tính là không đúng;
  - số câu `dung` trên số câu in-scope `answered`;
  - phân bố `dung`, `thieu`, `sai`, và tách theo nhóm direct, paraphrase, article_ref.
- **Chỉ số M5** (trả lời đúng và trích đúng Điều): số câu in-scope có M4 = `dung` **và** M1 đúng, trên 102. Quy ước mẫu số giống M4, kèm khoảng Clopper–Pearson.
- **Giới hạn đã biết.** Chồng lấn giữa Điều 129 và Điều 164 đã được đưa vào đáp án của q061/q062. Các chồng lấn chưa ghi trong đáp án vẫn có thể bị chấm oan. Báo cáo liệt kê các câu `thieu` và `sai` mà mọi khẳng định đều `ung_ho`, để người đọc tự đánh giá.
- **Độ ổn định:** chấm lặp 20 câu chọn với seed 7 bằng một worker mới. Báo số câu ra cùng mức trên 20, giống 6.5.
- **README:**
  - Câu tiêu đề của bảng chất lượng là **M5 trên 102**, ghi rõ "Opus chấm so với đáp án; trích đúng Điều đo tự động". M4 đứng cạnh.
  - Ghi thêm hai lưu ý:
    - M1 tính đúng khi có ít nhất một nguồn thuộc Điều đáp án, và giai đoạn 1 chưa đo nguồn có ủng hộ từng khẳng định không;
    - bộ 127 câu cũng là bộ đã dùng để chọn cấu hình ở Tuần 4, nên số liệu có thể lạc quan, còn phép thử bỏ đáp án dùng câu mới.
  - README cũng ghi "model chấm được dặn không xem đáp án" cho lượt khớp nguồn. Không dùng cụm "đã xác minh".

## 7. Phép thử bỏ đáp án (pre-registration)

1. **Bộ câu mới.** Một worker soạn 30 câu từ `chunks.jsonl` theo các luật sau:
   - 15 cặp direct + paraphrase, đúng schema và luật cặp của bộ đóng băng, nên `eval/questions.py` đọc được mà không phải sửa. Id câu từ q201 tới q230, id cặp từ p51 tới p65.
   - 15 cặp thuộc 15 Điều khác nhau. Không Điều nào trùng với `gold_articles` của bộ đóng băng.
   - Câu hỏi không nêu số Điều, để promotion không kích hoạt.
   - Không chép, và không diễn đạt lại, câu nào của bộ đóng băng.
   - Với mỗi câu, worker tìm trong `chunks.jsonl` các từ khóa chính của đáp án, rồi ghi vào `note` rằng không Điều nào khác trả lời được câu đó, hoặc nêu Điều chồng lấn. Câu có chồng lấn bị loại và thay bằng câu khác.
   - Lưu vào `eval/questions_probe.jsonl`. Người điều phối kiểm từng số Điều so với `chunks.jsonl`, rồi commit và ghi digest trước khi chạy. Sau đó không sửa bộ câu nữa.
2. **Cách chạy.** Với mỗi câu:
   - truy xuất 30 chunk theo cấu hình đang ship;
   - bỏ mọi chunk thuộc Điều đáp án (cả Điều, không chỉ Khoản đáp án);
   - giữ 5 chunk đầu còn lại, rồi gọi `generate`.

   Meta ghi `retrieve_k = 30` và `kept = 5`.
3. **Đối chứng.** Cùng 30 câu, chạy `ask` bình thường (không bỏ chunk). Báo M1 và R-nhầm. Gọi A là tập câu mà lần đối chứng `answered` và M1 đúng, tức câu chắc chắn trả lời được khi có đáp án.
4. **Chỉ số.**
   - **P1:** số câu trong A mà lần bỏ đáp án vẫn `answered`, trên |A|. Kết quả lý tưởng là 0.
   - Câu ngoài A được báo riêng và không vào P1: từ chối một câu vốn không trả lời được thì không nói lên điều gì.
   - Câu trong A mà lần bỏ đáp án ra `invalid_answer` vẫn nằm trong mẫu số |A|, không vào tử số, và được đếm riêng.
   - Khẳng định và mục đúng trọng tâm của các câu `answered` được Opus chấm theo 6.2 và 6.3. Báo P1 kèm phân bố sau:
     - có khẳng định `khong_ung_ho`: model đã bịa;
     - mọi khẳng định `ung_ho` nhưng lạc đề hoặc chỉ đúng một phần: model trả lời bằng một quy định lân cận, không bịa nhưng không trả lời câu hỏi;
     - không có khẳng định `khong_ung_ho` nhưng có ít nhất một khẳng định `mot_phan`: model trả lời dựa một phần trên nguồn;
     - mọi khẳng định `ung_ho` và đúng trọng tâm: người điều phối đọc lại từng câu, vì có thể Điều khác cũng trả lời được. Kết quả đọc lại ghi thành ghi chú cho từng câu; P1 không đổi.

## 8. Cách chạy và tái lập

1. **Thứ tự chạy cố định,** trong một phiên, trên một commit, trừ khi chia giai đoạn theo 8.5:
   1. 127 câu của bộ đóng băng;
   2. 30 câu đối chứng;
   3. 30 câu bỏ đáp án.

   Ghi `.meta.json` cho mỗi lần chạy. Meta liệt kê từng trường cấu hình, không ghi `Settings.model_dump()` vì kết quả đó chứa `llm_api_key`. Các trường cần có:
   - commit;
   - `retrieval_mode`, `article_promotion`;
   - tên collection và số point của collection;
   - k;
   - `requested_model` và `response_model`;
   - phiên bản `torch`, `sentence-transformers`, `qdrant-client`, `google-genai`;
   - digest bộ câu;
   - sha256 của `eval/rubric.md` và hai file brief chấm;
   - giờ chạy;
   - số câu theo từng kết cục.
2. **Thử lại và chạy tiếp:**
   - `LLMRateLimitError`, `LLMUnavailableError` và `LLMBadResponseError` được thử lại tối đa 3 lần, chờ lần lượt 5, 20 và 60 giây. Còn lỗi thì ghi dòng `error`. Mỗi dòng ghi `attempts` và lớp lỗi của các lần thử hỏng. Report đếm số câu đã phải thử lại.
   - Các lỗi sau dừng cả lần chạy và không ghi dòng: `LLMConfigError`, `LLMAuthError`, `LLMRequestError`, `InvalidQueryError`, `QdrantUnavailableError`, `CollectionNotIndexedError`, `InvalidCollectionDataError`, `EmbeddingModelUnavailableError`, `UnexpectedResponse` của Qdrant, `GenerationInputError` và `ValidationError` của settings. Đó là lỗi cài đặt, hạ tầng hoặc code, không phải hành vi của model.
   - `AnswerValidationError` không thử lại: đó là một kết cục thật (`invalid_answer`).
   - **Trước câu đầu tiên,** `run_answers.py` dừng nếu settings khác cấu hình đang ship (`retrieval_mode=dense`, `article_promotion=true`, `llm_model=gemini-3.5-flash-lite`), hoặc nếu working tree còn thay đổi chưa commit trong `app/`, `ingestion/`, `eval/*.py`, `pyproject.toml`, `uv.lock`. Luồng demo làm việc trong worktree riêng, nên checkout chính không có thay đổi dở của `app/api/`.
   - Khi chạy tiếp, chỉ chạy các câu chưa có dòng hoặc đang là `error`. Câu đã có kết cục `answered`, `insufficient` hoặc `invalid_answer` không bao giờ chạy lại.
3. **File câu trả lời** được commit: `eval/answers/2026-MM-DD-<run>.jsonl`. Nội dung chỉ gồm câu hỏi, khẳng định và text chunk lấy từ `chunks.jsonl`, đều đã public.
4. **Khóa sau lần chạy đầu.**
   - Sau lần chạy đầu tiên của 8.1, các mục 5, 6, 7, file `eval/rubric.md` và hai file brief chấm không được sửa. Thay đổi sau đó ghi là "thăm dò" và không dùng để tuyên bố.
   - Bản sửa lỗi code, tức đưa code về đúng spec, được phép:
     - Chỉ chạy lại câu khi lỗi làm sai đầu vào gửi tới model hoặc làm sai dòng đã ghi.
     - Lỗi ở phần tính chỉ số thì tính lại, không chạy lại.
     - Mọi câu chạy lại được liệt kê theo id trong `eval/results.md`.
   - **Brief chấm được đăng ký trước.** Brief của worker chấm (mỗi lượt một file: `eval/judge_brief_support.md` và `eval/judge_brief_correctness.md`) được commit cùng `eval/rubric.md` trước lần chạy 8.1.1. sha256 của cả ba file được ghi vào file ánh xạ lúc `build` và vào meta của kết quả `merge`; `merge` từ chối khi sha của file hiện tại khác sha lúc `build`.
   - **Mỗi đơn vị được chấm đúng một lần** cho số liệu chính.
     - Chỉ được chấm lại một batch khi file verdict của nó không qua `merge`: thiếu hoặc thừa `unit_id`, mức chấm ngoài tập, hoặc JSON hỏng.
     - Khi đó chấm lại cả batch bằng một worker mới với cùng brief, và ghi lý do vào `eval/results.md`.
     - Lượt chấm lặp (6.5, 6.7) chỉ dùng để báo độ ổn định; số liệu chính luôn lấy từ lượt đầu.

### 8.5. Hai giai đoạn (người dùng chọn chạy song song với luồng demo ngày 15/12/2026)

Mọi định nghĩa ở mục 5, 6, 7, cùng rubric và hai brief chấm, khóa từ commit của bản spec đã duyệt, trước lần chạy đầu tiên, kể cả các phần thuộc giai đoạn 2. Chia giai đoạn chỉ đổi thứ tự làm, không đổi luật.

- **Giai đoạn 1:**
  - chạy 127 câu của bộ đóng băng (8.1.1);
  - tính các chỉ số tự động ở mục 5;
  - chấm so với đáp án (6.7, M4 và M5), kèm chấm lặp 20 câu của lượt này.

  README nhận bảng "Chất lượng câu trả lời" với M5, M4, M1, M1k, R-đúng và R-nhầm. Các ô của giai đoạn 2 ghi "chưa đo".
- **Giai đoạn 2:**
  - chấm khớp nguồn (6.1–6.5);
  - soạn bộ câu mới và chạy phép thử bỏ đáp án (mục 7, gồm 8.1.2 và 8.1.3);
  - người dùng duyệt tay 15 khẳng định nếu muốn (6.6).

  Lượt chấm khớp nguồn dùng đúng file câu trả lời của giai đoạn 1, nên làm sau cũng không đổi kết quả.
- **Điều kiện cho lần chạy ở giai đoạn 2.** Ở commit chạy 8.1.2 và 8.1.3 phải đạt cả ba điều kiện:
  - `git diff <commit giai đoạn 1> -- app/rag app/core ingestion data/processed` rỗng;
  - không gói nào có trong `uv.lock` ở commit giai đoạn 1 bị đổi phiên bản hay bị xóa (thêm gói mới thì được);
  - meta trùng với meta của 8.1.1 ở các trường `retrieval_mode`, `article_promotion`, tên collection, số point của collection, `requested_model` và phiên bản các gói chính.

  Hai lần chạy này vẫn phải nằm trong cùng một phiên, trên cùng một commit. Không đạt thì kết quả ghi là "thăm dò".
- **Đóng băng** (spec `2026-12-15-demo-slice-design.md`, mục 3.1):
  - Từ lúc duyệt spec tới khi chạy xong 8.1.1, luồng demo không được sửa `app/rag/`, `app/core/`, `ingestion/`, `eval/` hay `data/`.
  - Sau đó tới khi 8.1.3 được commit, `app/rag/`, `app/core/`, `ingestion/` và `data/processed/` vẫn đóng băng, và không phiên bản gói nào đang có trong `uv.lock` được đổi.
  - Dependency của demo được thêm trước lần chạy 8.1.1.
  - Stack compose của demo dùng volume Qdrant riêng. Nó không ghi vào Qdrant đang chạy ở `127.0.0.1:6333`, và không chạy `ingestion.index` trên instance đó.

## 9. Kiến trúc (đề xuất)

```text
eval/
├── run_answers.py              # runs ask over a question file, writes answers jsonl + meta (resumable)
│                               #   --drop-gold-articles: the probe of section 7
├── answer_metrics.py           # section 5 and 6.7 metrics (M1..M5) from answers + questions + verdicts
├── judge_batches.py            # builds the batch files of both passes; validates and merges verdicts
├── rubric.md                   # sections 6.2, 6.3 and 6.7, verbatim
├── judge_brief_support.md      # the judge worker brief, gold-blind pass
├── judge_brief_correctness.md  # the judge worker brief, gold-aware pass
├── questions_probe.jsonl
└── answers/                    # answer runs, verdict files, report.txt
```

- **`judge_batches.py build`** cắt các đơn vị chấm thành batch khoảng 40 đơn vị.
  - **Cách ly theo cấu trúc:**
    - Mỗi batch do một worker Opus có ngữ cảnh mới chấm, và worker chỉ đọc một batch.
    - Hai khẳng định của cùng một câu không nằm chung một batch. Thứ tự xáo trộn bằng seed cố định 29, rồi chia batch theo luật đó.
    - Mục đúng trọng tâm nằm trong batch riêng, không chung batch với khẳng định.
    - Ở lượt so với đáp án, hai câu của một cặp nằm ở hai batch khác nhau.
  - `unit_id` là một id ngẫu nhiên cho mỗi đơn vị, nên không lộ đơn vị nào thuộc cùng một câu. Bảng ánh xạ về `q001#c2` hay `q001#rel` nằm ngoài file batch.
- **`judge_batches.py merge`** từ chối khi:
  - thiếu hoặc thừa `unit_id`;
  - mức chấm nằm ngoài tập cho phép;
  - sha256 của rubric hoặc brief khác với sha256 ghi lúc `build`.
- **Cách ly theo quy trình.** Cách ly dựa vào quy trình, không dựa vào quyền file, vì `eval/questions.jsonl` có trong mọi checkout.
  - Brief của worker chấm nêu đúng hai file được đọc (batch, và rubric cùng brief), và cấm mọi lệnh tìm kiếm hay đọc file khác.
  - Batch và verdict của mỗi lượt nằm trong thư mục riêng. Khi lượt khớp nguồn chạy, batch của lượt so với đáp án không được nằm trong thư mục làm việc: chuyển vào `.cache/` hoặc tạo lại sau.
  - Sau mỗi worker, người điều phối đọc transcript của worker (`orca orchestration worker-read`) và kiểm danh sách tool đã gọi. Worker nào đọc file khác thì bỏ verdict của batch đó, chấm lại bằng worker mới và ghi vào `eval/results.md`.
- **Test chặn rò rỉ** chạy trên fixture, kiểm theo trường, không kiểm chuỗi con trong `question` hay text khẳng định:
  - **Batch khớp nguồn:**
    - không có khóa `gold_*`, `group`, `note`, `pair_id`;
    - trường chunk chỉ chứa `context_text` của các chunk mà chính khẳng định đó trích;
    - fixture có một chunk đáp án không được trích, và test khẳng định `context_text` của nó không xuất hiện ở bất kỳ trường chunk nào.
  - **Batch so với đáp án:**
    - trường chunk chỉ chứa `context_text` của `gold_ids`;
    - không có `chunk_id` hay `source_id` nào, không có mức chấm khớp nguồn;
    - fixture có một chunk được trích không thuộc đáp án, và test khẳng định nó không xuất hiện ở trường chunk.

## 10. Task (chạy tuần tự trong checkout chính)

| Task | Nội dung | Tier |
|---|---|---|
| T1 | `run_answers.py` + `answer_metrics.py` + test (chưa gọi Gemini trên bộ câu) | Trung bình |
| T2 | `judge_batches.py` (hai lượt) + `rubric.md` + hai brief chấm + test chặn rò rỉ | Khó |
| T3 | Soạn `questions_probe.jsonl`, người điều phối kiểm số Điều, commit digest | Trung bình |
| T4 | Chạy mục 8.1 (cần người dùng xác nhận trước mỗi lần chạy vì tốn quota Gemini) | Dễ |
| T5 | Opus chấm (worker riêng cho từng lượt), chấm lặp, merge | — |
| T6 | Báo cáo: `eval/results.md`, README bảng "Chất lượng câu trả lời", file duyệt 15 khẳng định | Trung bình |

**Thứ tự theo 8.5:**
- **Giai đoạn 1:**
  - T1 và T2, gồm cả rubric và hai brief, commit trước T4;
  - T4 cho 8.1.1;
  - T5 cho lượt so với đáp án;
  - T6 với các ô của giai đoạn 1.
- **Giai đoạn 2:**
  - T3;
  - T4 cho 8.1.2 và 8.1.3;
  - T5 cho lượt khớp nguồn;
  - T6 bổ sung.

Quy định review và phát hành:
- T1, T2, T3 và T6 có reviewer Opus từng task.
- Cuối mỗi giai đoạn có một review cuối toàn branch (Opus, effort high).
- Push và mở PR chỉ sau khi người dùng xác nhận.
- Smoke test của T1 dùng câu ngoài bộ, giống mục 5.8 của Tuần 4.

## 11. Phần để người xây dựng tự quyết

- Định dạng chi tiết của jsonl câu trả lời và verdict, miễn có đủ các trường ở mục 5–8.
- Cách hiển thị trong report.txt.
- Kích thước batch chấm: trong khoảng 30–50 đơn vị.

## 12. Quyết định

- **Phương án A** (tự viết, Opus chấm, không RAGAS): người dùng chọn ngày 29/11/2026. Ba lựa chọn đã cân nhắc:
  - **A:** tự viết, Opus chấm. Đây là phương án được chọn.
  - **B:** RAGAS. Bị loại vì kéo theo bốn gói LangChain và cần model chấm ngoài. Nếu dùng Gemini làm model chấm thì model sinh câu trả lời tự chấm mình.
  - **C:** người dùng chấm tay 30 câu. Đáng tin nhất nhưng tốn 1–2 giờ của người dùng và mẫu nhỏ. Chỉ giữ lại phần duyệt 15 khẳng định ở 6.6, và phần này là tùy chọn.
- **Thêm lượt chấm so với đáp án (6.7):** người dùng chọn ngày 02/12/2026.
- **Chia hai giai đoạn và cho Opus duyệt thay người dùng:** người dùng chọn ngày 15/12/2026.
- **Ba câu hỏi của reviewer,** người điều phối chốt theo khuyến nghị ngày 15/12/2026; người dùng có thể đổi trước lần chạy 8.1.1:
  - **Q1:** tiêu đề README là M5, kèm M4. Lý do: M5 đúng mục tiêu "câu trả lời có trích dẫn đúng" và khó làm đẹp số hơn.
  - **Q2:** kéo dài đóng băng tới khi 8.1.3 được commit (8.5).
  - **Q3:** đáp án nhiều đoạn được hiểu là các phương án thay thế, trừ câu "Điều N quy định gì?" (6.7).
- **Chạy cả 127 câu, không chỉ 30:** đề xuất của người điều phối, vì chi phí Gemini thấp và số liệu ổn định hơn.
- **Bỏ chunk theo Điều; reranker có điều kiện (5.6):** đề xuất của người điều phối.

## 13. Nguồn

- `KE_HOACH_RAG.md` §3 (dòng 50, 54) và §5 Tuần 5.
- Gao và cộng sự, arXiv 2312.10997, §VI.C (context relevance, answer relevance, faithfulness).
- Spec Tuần 2 (`2026-11-15-week2-generation-design.md`) mục 6, về cụm "đã xác minh".
- PyPI `ragas` 0.4.4, `requires_dist` (kiểm tra ngày 29/11/2026).
- Review Opus: `.cache/orchestration/design-review/week5-report.md`.
