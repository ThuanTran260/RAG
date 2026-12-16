# Tuần 5: Đo chất lượng câu trả lời — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Người điều phối đã chọn subagent-driven qua worker Orca: implementer Sonnet, reviewer Opus từng task (`CLAUDE.md`).

**Goal:** Chạy `ask` đúng cấu hình đang ship trên 127 câu của bộ `577b8392afeb`, đo trích đúng Điều/Khoản, từ chối, độ đúng so với đáp án (M4, M5), độ khớp nguồn (M2, M3) và phép thử bỏ đáp án (P1), rồi ghi bảng "Chất lượng câu trả lời" vào README.

**Architecture:** Bốn module mới trong `eval/`: `answer_rows.py` (schema file câu trả lời và file verdict), `run_answers.py` (chạy pipeline qua các hàm của `app/rag/`, tiếp tục được), `answer_metrics.py` (hàm thuần tính M1–M5, P1 và báo cáo), `judge_batches.py` (chia batch, merge verdict, mẫu chấm lặp). Mọi hàm nhận retriever, LLM client và dữ liệu qua tham số, nên test không cần Qdrant, model embedding hay Gemini. Hai lượt chấm của Opus chạy bằng worker Orca với brief khóa sha256.

**Tech Stack:** Python 3.12, pydantic 2, pytest, thư viện chuẩn (`tomllib`, `random`, `hashlib`, `importlib.metadata`, `subprocess`). Không thêm dependency.

**Spec:** `docs/superpowers/specs/2026-11-29-week5-answer-eval-design.md` (đã duyệt; mọi luật nằm ở đó). Đóng băng: `docs/superpowers/specs/2026-12-15-demo-slice-design.md` mục 3.1. Trong plan, "spec 8.2" nghĩa là mục 8.2 của spec Tuần 5.

## Global Constraints

- Repo **public**. `LLM_API_KEY` chỉ đọc từ môi trường. Giá trị khóa không xuất hiện trong file câu trả lời, `.meta.json`, verdict, brief, log hay commit. Meta liệt kê từng trường cấu hình, không bao giờ gọi `Settings.model_dump()`.
- Đóng băng (spec 8.5, demo spec 3.1): không sửa `app/rag/`, `app/core/`, `ingestion/`, `data/processed/`; không đổi hay xóa phiên bản gói nào có trong `uv.lock`; không thêm dependency vào `pyproject.toml`. Plan này chỉ tạo và sửa file trong `eval/`, `tests/`, `README.md`. Ngoại lệ duy nhất: người điều phối đánh dấu ba mục Tuần 5 trong `KE_HOACH_RAG.md` ở cuối Task 6b.
- Mọi số Điều/Khoản, tên Điều và nguyên văn trong fixture hay ví dụ trích từ `data/processed/chunks.jsonl` bằng skill `labour-code-lookup`. Fixture của plan này: `45-2019-QH14:d35:k1`, `:d35:k2`, `:d36:k2`, `:d12:k1`–`:d12:k3`, `:d3:k1` (có phần dẫn trong `context_text`), `:d1` (Điều không có Khoản, nhãn "Điều 1").
- Pytest mặc định không cần Qdrant, model hay LLM. Không task nào của plan thêm test `integration`, `model`, `server` hay `llm`. Không ai (kể cả implementer) chạy `search`, `ask`, `retrieve`, `eval.run_eval` hay `run_answers` trên câu của `eval/questions.jsonl`.
- Text NFC. Đọc file bằng `encoding="utf-8-sig"` (BOM do công cụ Windows), ghi bằng `encoding="utf-8"` với `newline="\n"`, JSON ghi với `ensure_ascii=False`. CLI gọi `sys.stdout.reconfigure(encoding="utf-8")` và `sys.stderr.reconfigure(encoding="utf-8")` đầu `main`, như `app/rag/ask.py:35-36`.
- Giá trị khóa của spec: `k = 5` cho lần chạy thường; probe `retrieve_k = 30`, `kept = 5`; thử lại tối đa 3 lần, chờ 5, 20, 60 giây; seed xáo batch 29, chấm lặp khẳng định seed 5 (20 mẫu), chấm lặp so với đáp án seed 7 (20 mẫu), duyệt tay seed 15 (15 mẫu); batch khoảng 40 đơn vị (30–50); Clopper–Pearson hai phía 95 %; số in dùng dấu phẩy thập phân (`eval.metrics.format_score`).
- Không dùng cụm "đã xác minh" hay "chính xác 100 %" cho số do model chấm (anti-goal, spec mục 2). Mọi tỷ lệ in kèm tử số và mẫu số.
- Sau lần chạy 8.1.1: không sửa mục 5, 6, 7 của spec, `eval/rubric.md` và hai file brief (spec 8.4). Sửa code đưa về đúng spec thì được; câu chạy lại phải liệt kê theo id trong `eval/results.md`.
- Commit message tiếng Anh. Trước mỗi commit chạy `git status --short` và `git diff --stat`; chỉ `git add` file trong danh sách của task. Không bao giờ `git add` `data/raw/`, `.env`, `.claude/`. Mỗi task xong phải sạch: `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.
- Các task chạy tuần tự trong checkout chính (cần `uv run`, cần file chưa track).

## Điều kiện đầu và nhánh

- Hiện các chỉnh sửa spec Tuần 5, spec demo và file plan này còn nằm trong working tree của `week5-and-demo-specs` (HEAD `dd92cbd`). Người điều phối commit chúng trên `week5-and-demo-specs` **trước**, rồi mới tạo nhánh. Commit đó là "commit của bản spec đã duyệt" mà spec 5 và 8.5 dùng làm điểm khóa; ghi hash của nó vào `eval/results.md` ở Task 6a.
- Giai đoạn 1 làm trên nhánh `week5-eval`, tạo từ `week5-and-demo-specs` sau commit nói trên.
- Dependency của demo (`fastapi`, `uvicorn`, `httpx`) do người điều phối thêm trên `week5-and-demo-specs` trước lần chạy 8.1.1, không thuộc plan này. Trước Task 4a, người điều phối gộp `week5-and-demo-specs` vào `week5-eval` nếu nhánh đó đã tiến lên, để commit chạy chứa đúng `uv.lock` của bản ship.
- Push và mở PR chỉ sau khi người dùng xác nhận trong phiên.

## File structure

- Create: `eval/answer_rows.py` (T1a), `eval/run_answers.py` (T1a), `eval/answer_metrics.py` (T1b), `eval/judge_batches.py` (T2), `eval/rubric.md`, `eval/judge_brief_support.md`, `eval/judge_brief_correctness.md` (T2), `eval/questions_probe.jsonl` (T3), `eval/answers/*` (T4–T5, dữ liệu).
- Modify: `eval/judge_batches.py` (T6b thêm `review-sheet`), `eval/results.md`, `README.md` (T6a, T6b).
- Test: `tests/test_answer_rows.py`, `tests/test_run_answers.py`, `tests/test_answer_metrics.py`, `tests/test_judge_batches.py`, `tests/test_probe_questions.py`, `tests/test_week5_docs.py`.

Spec 10 gọi T1 là một task; plan tách T1a (chạy) và T1b (số liệu) để reviewer có thể chặn từng phần. T4, T5, T6 tách a/b theo giai đoạn.

## Review Focus

1. **File câu trả lời bị cắt dở dòng cuối** khi tiến trình chết giữa lúc ghi. `load_answers` phải báo `đường-dẫn:số-dòng` và lệnh chạy tiếp từ chối, không nuốt dòng hỏng hay chạy lại câu đã chốt. Test T1a: `test_load_answers_reports_a_truncated_last_line`. Cách khôi phục (người điều phối): chỉ xóa đúng dòng cuối bị cắt (nó thuộc một câu chưa chốt), rồi chạy tiếp; ghi việc đó vào `eval/results.md`.
2. **Console Windows không dùng UTF-8** (`python -I` cũng bỏ `PYTHONIOENCODING`). Cả ba CLI in tiếng Việt mà không ném `UnicodeEncodeError`. Test T1a: `test_main_prints_vietnamese_on_a_cp1252_console`; T1b và T2 có test tương ứng.
3. **File verdict có BOM, CRLF hoặc bọc trong khung ``` ** (worker hay làm vậy). `merge` chấp nhận BOM và CRLF, từ chối khung ``` bằng thông báo nêu file và dòng, không tự sửa. Test T2: `test_merge_accepts_bom_and_crlf_but_rejects_code_fences`.
4. **Chunk được trích không còn trong `chunks.jsonl`** (dữ liệu đổi sau lần chạy). `build` dừng, không để lại thư mục batch dở dang. Test T2: `test_build_failure_leaves_no_batch_files`.
5. **Mẫu số bằng 0** (không câu nào `answered`, toàn câu `error`). Báo cáo in "0/0 (không có mẫu)", không ném `ZeroDivisionError`, và khoảng tin cậy không bị bịa. Test T1b: `test_format_ratio_handles_an_empty_denominator`.

---

# Giai đoạn 1: chạy bộ đóng băng, chấm so với đáp án

### Task 1a: Schema, `run_answers.py` và các cổng chạy (tier Trung bình, giai đoạn 1)

**Files:**
- Create: `eval/answer_rows.py`, `eval/run_answers.py`
- Test: `tests/test_answer_rows.py`, `tests/test_run_answers.py`

**Interfaces:**
- Consumes (đã có):
  - `app.rag.retriever.prepare_query(query, k) -> str`, `retrieve(query, k) -> list[RetrievedChunk]`;
  - `app.rag.generate.generate(query, contexts, client) -> GenerationResult`, `AnswerValidationError(.code)`;
  - `app.rag.llm.LLMClient`, `build_llm_client(settings)`;
  - `app.rag.article_refs.article_refs(text) -> set[int]`;
  - `eval.questions.Question`, `load_questions`; `eval.run_eval.meta_path`, `questions_digest`;
  - `app.rag.ask.settings_error_line`; `app.rag.store.rejection_message`.
- Produces trong `eval/answer_rows.py`:
  - `Outcome = Literal["answered", "insufficient", "invalid_answer", "error"]`, `Kind = Literal["claim", "relevance", "correctness"]`, `Pass = Literal["support", "correctness"]`.
  - `LEVELS_BY_KIND: dict[Kind, tuple[str, ...]]` = `claim: (ung_ho, mot_phan, khong_ung_ho)`, `relevance: (dung, mot_phan, lac_de)`, `correctness: (dung, thieu, sai)`.
  - `class AnswerRow(BaseModel)` (`extra="forbid"`): `id: str`, `question: str`, `outcome: Outcome`, `attempts: int` (≥ 1; số lần gọi `generate`), `retry_errors: list[str]` (tên lớp lỗi của từng lần hỏng), `code: str | None` (mã `AnswerValidationError`), `error: str | None` (tên lớp `LLMError` còn lại sau thử lại), `retrieved_ids: list[str]` (chunk id đưa vào `generate`, theo thứ tự), `dropped_ids: list[str] = []` (chunk bị bỏ ở probe), `result: GenerationResult | None`.
    - Validator: `answered`/`insufficient` ⇒ `result` khác `None` và `result.status` bằng `outcome`; `invalid_answer` ⇒ `code` khác `None`, `result` là `None`; `error` ⇒ `error` khác `None`, `result` là `None`.
  - `class VerdictRow(BaseModel)`: `question_id: str`, `kind: Kind`, `index: int | None`, `verdict: str`, `reason: str`.
  - `class AnswerFileError(ValueError)`, thông báo `"{path}:{line}: {reason}"`.
  - `load_answers(path) -> dict[str, AnswerRow]`, `answer_line(row) -> str`, `load_verdicts(path) -> list[VerdictRow]`, `sha256_file(path) -> str` (hex đầy đủ).
  - `LOCKED_FILES: dict[str, Path]` = `{"rubric": eval/rubric.md, "brief_support": eval/judge_brief_support.md, "brief_correctness": eval/judge_brief_correctness.md}` (đường dẫn tuyệt đối từ `ingestion.documents.REPO_ROOT`). Mọi hàm đọc ba file này nhận tham số `locked_files: Mapping[str, Path] = LOCKED_FILES`, để test trỏ sang file tạm.
- Produces trong `eval/run_answers.py`:
  - hằng: `ASK_K = 5`, `PROBE_RETRIEVE_K = 30`, `PROBE_KEPT = 5`, `RETRY_WAITS = (5, 20, 60)`, `MAX_RESUMES = 3`, `RETRYABLE = (LLMRateLimitError, LLMUnavailableError, LLMBadResponseError)`;
  - `class RunStopped(RuntimeError)`: thông báo một dòng, không có dòng nào được ghi cho câu đang chạy;
  - `answer_question(question, retrieve, client, *, drop_gold_articles=False, sleep=time.sleep) -> AnswerRow`;
  - `check_shipped_settings(settings) -> list[str]`; `check_clean_tree(run_git) -> list[str]`;
  - `lock_regressions(old_lock: str, new_lock: str) -> list[str]`; `check_phase2_conditions(phase1_meta, current_meta, run_git) -> list[str]`;
  - `build_meta(settings, *, commit, questions_path, mode, points, packages, locked_files=LOCKED_FILES) -> dict` (`mode` là `"normal"` hoặc `"drop-gold-articles"`; `points` là số point đã đếm; `packages` là dict tên → phiên bản), `pending_questions(questions, existing) -> list[Question]`;
  - `@dataclass(frozen=True) RunReport(ran: int, outcomes: dict[str, int], error_ids: list[str])`; `run_questions(questions, out, ctx) -> RunReport`; `main(argv) -> int`.
  - CLI: `uv run python -m eval.run_answers --out eval/answers/<ngày>-<run>.jsonl [--questions PATH] [--drop-gold-articles] [--phase1-meta PATH] [--control-meta PATH]`. Mã thoát: 0 mọi câu đã chốt; 1 dừng vì lỗi cài đặt/hạ tầng hoặc cổng từ chối (mỗi vi phạm một dòng); 2 xong lượt nhưng còn dòng `error`.

**Quyết định thiết kế (bằng chứng với code, để implementer không phải suy đoán):**
- **Lần chạy thường bằng đúng `ask`.** `ask.main` làm ba bước: `prepare_query(args.query, args.k)` (`app/rag/ask.py:51`), `retrieve(query, args.k)` (`:61`), `generate(query, contexts, client)` (`:62`), với `k` mặc định 5 (`:41-46`). `retrieve` của module gọi `default_retriever().retrieve(query, k)` (`app/rag/retriever.py:296-299`), và `default_retriever` dựng từ settings (`:283-293`). `answer_question` gọi đúng ba hàm đó với `k = ASK_K`, nên kết quả bằng của `ask`; test `test_normal_run_renders_like_ask` ghim điều này.
- **Probe không sửa `app/rag/`.** `answer_question(..., drop_gold_articles=True)` gọi `retrieve(query, 30)`, bỏ chunk có `chunk.article` thuộc `question.gold_articles`, giữ 5 chunk đầu, rồi `generate`. Với `k = 30`, `Retriever.retrieve` hỏi Qdrant đúng 30 hit (`retriever.py:168`, `:195-197`), `slots = min(3, k - 2)` (`:138`) và chỉ promote khi `article_refs(query)` khác rỗng (`:145-147`). Câu probe không nêu số Điều (spec 7.1), nên danh sách trả về là top 30 dense nguyên vẹn. Vì vậy ở chế độ probe, `run_questions` kiểm **mọi** câu còn phải chạy bằng `article_refs(prepare_query(câu, 30))` trước lời gọi retrieve đầu tiên, và dừng với `RunStopped` nếu có câu khác rỗng. `generate` nhận tối đa 8 chunk (`app/rag/prompts.py:12`, `:39-40`), 5 là đủ. Điều dài nhất của luật là Điều 34 với 13 chunk (đếm trên `chunks.jsonl`), nên 30 chunk luôn còn ít nhất 17 chunk sau khi bỏ.
- **Thử lại bao quanh `generate`, không bao quanh truy xuất:** truy xuất một lần mỗi câu; `generate` gọi LLM tối đa một lần (`app/rag/generate.py:241-259`), nên mỗi lần thử hỏng không đổi ngữ cảnh. `attempts` đếm số lần gọi `generate` (1–4).
- **Ánh xạ lỗi (spec 8.2) sang module raise:**
  - *Thử lại, hết lần thì ghi dòng `error`:* `LLMRateLimitError` (`app/rag/llm.py:55`), `LLMUnavailableError` (`llm.py:63`), `LLMBadResponseError` (`llm.py:67`); cả ba do `map_sdk_error`/`extract_text` ném (`llm.py:108-150`).
  - *Kết cục thật, không thử lại:* `AnswerValidationError` (`app/rag/generate.py:38`) thành dòng `invalid_answer` kèm `code`.
  - *Dừng cả lần chạy, không ghi dòng:* `LLMError` còn lại gồm `LLMConfigError` (`llm.py:47`, `build_llm_client` ném ở `:195-201`), `LLMAuthError` (`:51`), `LLMRequestError` (`:59`); `InvalidQueryError` (`app/rag/retriever.py:48`); `CollectionNotIndexedError` (`:52`); `InvalidCollectionDataError` (`:56`); `QdrantUnavailableError` (`app/rag/store.py:14`); `UnexpectedResponse` của `qdrant_client.http.exceptions` (`store.py:7`; thông báo qua `rejection_message(error, searching=True)`, `store.py:87`); `EmbeddingModelUnavailableError` (`app/rag/embedder.py:19`); `GenerationInputError` (`app/rag/prompts.py:26`); `ValidationError` của settings (`app/core/config.py:112-114`, thông báo qua `settings_error_line`, `ask.py:24`).
- **Ghi và chạy tiếp:** file câu trả lời chỉ ghi thêm (append), mỗi câu một dòng, `flush` ngay. Dòng sau của cùng `id` thay dòng trước, nhưng `load_answers` từ chối khi dòng trước đã chốt (`answered`, `insufficient`, `invalid_answer`). `error` không chốt. Chạy tiếp chỉ chạy câu chưa có dòng hoặc đang `error` (spec 8.2). `.meta.json` ghi cạnh file (`eval.run_eval.meta_path`) bằng `.tmp` rồi `os.replace`.
- **Vòng đời meta và `invocations`.** Sau khi mọi cổng đạt và trước câu đầu tiên, `main` ghi hoặc cập nhật meta và thêm `{started, finished: null, ran: 0}` vào `invocations`; việc đó tính là một lần gọi. Khi kết thúc bình thường hoặc khi `RunStopped`, `main` điền `finished`, `ran` và `outcomes`. Cổng từ chối thì không ghi gì và không tính lần gọi. File câu trả lời có sẵn mà không có meta thì `RunStopped`.
- **Meta** (liệt kê từng trường): `commit`, `mode` (`normal` hoặc `drop-gold-articles`), `retrieval_mode`, `article_promotion`, `collection`, `collection_points` (`client.count(settings.retrieval_collection_name, exact=True).count`, bọc trong `app.rag.store.qdrant_errors()` để Qdrant chết ra `QdrantUnavailableError` một dòng, không traceback), `k`, `retrieve_k`/`kept` (chỉ probe, còn lại `null`), `requested_model`, `response_models` (các giá trị khác nhau đã thấy), `packages` (`torch`, `sentence-transformers`, `qdrant-client`, `google-genai` qua `importlib.metadata.version`), `questions_digest`, `rubric_sha256`, `brief_support_sha256`, `brief_correctness_sha256`, `invocations` (mỗi lượt: `started`, `finished`, `ran`), `outcomes` (đếm cuối), `phase2_violations` (`[]` khi cổng giai đoạn 2 đạt, `null` khi không dùng cờ).
- **Cổng trước câu đầu tiên** (spec 8.2): `check_shipped_settings` báo từng vi phạm khi `retrieval_mode != "dense"`, `article_promotion` không phải `True`, `llm_model != "gemini-3.5-flash-lite"`; `check_clean_tree` chạy `git status --porcelain -- app ingestion eval/*.py pyproject.toml uv.lock eval/rubric.md eval/judge_brief_support.md eval/judge_brief_correctness.md` và báo mọi dòng (file chưa commit hoặc chưa track); ba file rubric/brief phải tồn tại (spec 8.4 yêu cầu commit trước lần chạy). Theo spec 8.2 sau chỉnh sửa, luồng demo làm việc trong worktree riêng nên checkout chính không có thay đổi dở của `app/api/`.
- **Chạy tiếp an toàn:** nếu file câu trả lời đã có, meta phải khớp `commit`, `questions_digest` và `mode`, nếu không thì `RunStopped`. Còn dòng `error` sau khi `invocations` đã có `1 + MAX_RESUMES` = 4 lần gọi thì lần thứ năm bị từ chối và `main` trả mã 2 kèm thông báo "báo người dùng" (spec 5.1: sau lần chạy đầu và ba lần chạy tiếp mà còn `error` thì dừng).
- **Cổng giai đoạn 2** (`--phase1-meta PATH`, spec 8.5): `check_phase2_conditions` báo vi phạm khi (1) `git diff --name-only <commit giai đoạn 1> -- app/rag app/core ingestion data/processed` khác rỗng; (2) `lock_regressions` khác rỗng, tức cặp (tên, phiên bản) của `uv.lock` ở commit đó (`git show <commit>:uv.lock`) vắng trong `uv.lock` hiện tại (gói thêm mới thì được; so sánh qua `tomllib`); (3) một trong các trường `retrieval_mode`, `article_promotion`, `collection`, `collection_points`, `requested_model`, `packages`, `rubric_sha256`, `brief_support_sha256`, `brief_correctness_sha256` của meta hiện tại khác meta giai đoạn 1. Mỗi vi phạm in một dòng và `main` trả mã 1; khi đạt, meta ghi `phase2_violations: []`. Hai lần chạy 8.1.2 và 8.1.3 phải cùng một commit (spec 8.5): lần probe nhận thêm `--control-meta PATH` (meta của lần đối chứng) và từ chối khi `commit` ở đó khác commit hiện tại.

- [ ] **Step 1: Viết test thất bại cho `eval/answer_rows.py`** trong `tests/test_answer_rows.py`.
  - `test_answer_row_requires_fields_that_match_the_outcome` (parametrize bốn outcome; mỗi ca thiếu hoặc thừa một trường thì `ValidationError`).
  - `test_answer_row_round_trips_a_generation_result_with_vietnamese`: dựng `GenerationResult` bằng `contexts_for(["45-2019-QH14:d35:k1"])`, ghi bằng `answer_line`, đọc lại bằng `AnswerRow.model_validate_json`, bằng bản gốc; dòng chứa `"Người"` nguyên văn, không có `\u`.
  - `test_load_answers_last_row_wins_for_an_error_row`: `error` rồi `answered` của cùng id thì trả về dòng `answered`.
  - `test_load_answers_rejects_a_row_after_a_settled_row`: `answered` rồi bất kỳ dòng nào cùng id thì `AnswerFileError`, thông báo chứa `:2:`.
  - `test_load_answers_reports_a_truncated_last_line`: dòng cuối bị cắt giữa chừng, thông báo chứa `:{số dòng}:`.
  - `test_load_answers_accepts_bom_crlf_and_blank_lines`.
  - `test_load_verdicts_rejects_a_level_outside_its_kind`: `kind="claim"` với `verdict="dung"` thì `AnswerFileError`.
  - `test_sha256_file_is_the_hex_digest_of_the_bytes`.

- [ ] **Step 2: Viết test thất bại cho `eval/run_answers.py`** trong `tests/test_run_answers.py`. Dùng `make_fake_llm_client`, `contexts_for`, `all_chunks` của `tests/conftest.py`; `Settings(_env_file=None, llm_api_key="fake-key-do-not-leak")` như `tests/test_ask.py:50`; hằng `ANSWERED = {"status":"answered","claims":[{"text":"Khẳng định giả lập.","sources":["S1"]}]}`. Fake retrieve nhận `(query, k)`, ghi lại lời gọi, trả `contexts_for([...])`. `FakeLLMClient` của conftest chỉ nhận một reply, nên các test thử lại dùng lớp cục bộ `SequencedLLMClient(replies)` định nghĩa trong chính `tests/test_run_answers.py` (mỗi lời gọi lấy phần tử kế tiếp; phần tử là `Exception` thì ném). Danh sách:
  - `test_answer_question_runs_the_three_calls_of_ask`: retrieve được gọi một lần với `(prepare_query(câu, 5), 5)`; `row.result == generate(cùng query, cùng contexts, client mới cùng reply)`; `row.retrieved_ids == ["45-2019-QH14:d35:k1", "45-2019-QH14:d35:k2"]` (hai chunk dùng làm contexts); `row.attempts == 1`.
  - `test_normal_run_renders_like_ask`: monkeypatch `ask.get_settings`, `ask.build_llm_client`, `ask.retrieve` như fixture `wired` của `tests/test_ask.py:54-71`; `render_result(row.result)` bằng stdout của `ask.main([câu])` trừ dòng cuối xuống dòng.
  - `test_insufficient_reply_gives_an_insufficient_row`.
  - `test_invalid_answer_is_a_row_not_a_retry`: reply `"không phải JSON"` thì `outcome="invalid_answer"`, `code="not_json"`, `client.calls == 1`, `result is None`, `retrieved_ids` vẫn đầy đủ (để tính context relevance, spec 5.7).
  - `test_retryable_errors_retry_with_waits_5_20_60`: ba lỗi `LLMRateLimitError` rồi trả lời tốt thì `attempts == 4`, `retry_errors == ["LLMRateLimitError"] * 3`, danh sách `sleep` ghi nhận `[5, 20, 60]`, `outcome="answered"`.
  - `test_error_row_after_three_retries`: bốn lỗi `LLMUnavailableError` thì `outcome="error"`, `error="LLMUnavailableError"`, `attempts == 4`, `sleep` nhận `[5, 20, 60]` (không chờ sau lần cuối).
  - `test_each_retryable_class_is_retried` (parametrize ba lớp, mỗi lớp một lỗi rồi thành công).
  - `test_stopping_errors_stop_the_run_without_a_row` (parametrize): `LLMConfigError`, `LLMAuthError`, `LLMRequestError` từ client; `InvalidQueryError`, `QdrantUnavailableError`, `CollectionNotIndexedError`, `InvalidCollectionDataError`, `EmbeddingModelUnavailableError`, `UnexpectedResponse` từ retrieve (dựng như `tests/test_ask.py`); `GenerationInputError` khi retrieve trả hai chunk trùng id. Mỗi ca: `run_questions` ném `RunStopped` một dòng, không `Traceback`, file chỉ giữ các dòng đã xong trước đó.
  - `test_run_questions_flushes_one_line_per_question`: câu thứ ba gặp `LLMAuthError` thì file có đúng hai dòng.
  - `test_resume_runs_only_missing_and_error_rows`: file có `answered`, `insufficient`, `invalid_answer`, `error` và thiếu một câu; retrieve chỉ được gọi cho hai câu (`error` và thiếu).
  - `test_resume_refuses_another_commit_digest_or_mode` (parametrize ba trường meta).
  - `test_fifth_invocation_is_refused_while_errors_remain`: meta có bốn `invocations` và còn dòng `error` thì `RunStopped`; `main` trả mã 2 khi một lượt xong mà còn `error`.
  - `test_existing_answers_without_meta_is_refused`: file `.jsonl` có sẵn, không có `.meta.json` thì `RunStopped`.
  - `test_gate_refusal_writes_no_meta_and_does_not_count_an_invocation`: cổng settings từ chối thì không có meta mới; một lượt chạy xong thì `invocations[-1]` có `finished` khác `null`, và khi `RunStopped` giữa chừng thì `finished` vẫn được điền với `ran` đúng.
  - `test_probe_drops_every_chunk_of_the_gold_articles_and_keeps_five`: 30 chunk thật đầu của `all_chunks` làm kết quả retrieve (thứ tự thật: `d1`, `d2:k1`–`d2:k4`, `d3:k1`–`d3:k7`, ...); `gold_articles=[2]` (Điều của chunk thứ ba, `d2:k2`); retrieve gọi với `k = 30`; `dropped_ids == [d2:k1, d2:k2, d2:k3, d2:k4]` (đầy đủ id có tiền tố `45-2019-QH14:`); `retrieved_ids == [d1, d3:k1, d3:k2, d3:k3, d3:k4]`, tức `d1` đứng trước Điều đáp án vẫn được giữ; `json.loads(client.requests[0].user)["sources"]` có đúng 5 phần tử và không phần tử nào có `text` bằng `context_text` của chunk bị bỏ.
  - `test_probe_keeps_five_even_for_the_largest_article`: dựng 30 chunk gồm 13 chunk của Điều 34 (trích từ `all_chunks`) cộng 17 chunk Điều khác, `gold_articles=[34]`; còn đúng 5 chunk được giữ.
  - `test_probe_with_nothing_left_is_insufficient_without_an_llm_call`: mọi chunk đều thuộc Điều đáp án thì `result.reason == "no_contexts"`, `client.calls == 0` (theo `app/rag/generate.py:244-254`).
  - `test_probe_refuses_a_question_that_names_an_article`: hai câu, câu thứ hai là `"Điều 35 quy định gì?"`; ở chế độ probe `RunStopped` xảy ra trước lời gọi retrieve đầu tiên (kiểm tra cả bộ câu chờ chạy trước khi chạy câu nào).
  - `test_probe_refuses_when_the_control_meta_has_another_commit`.
  - `test_check_shipped_settings` (parametrize): mặc định thì `[]`; `RETRIEVAL_MODE=hybrid`, `ARTICLE_PROMOTION=false`, `LLM_MODEL=khac` thì mỗi ca một vi phạm có tên biến.
  - `test_check_clean_tree_lists_each_dirty_path`: `run_git` giả trả `" M app/rag/ask.py\n?? eval/new.py\n M uv.lock\n M pyproject.toml"` thì bốn vi phạm; trả rỗng thì `[]`; đối số git truyền đúng các pathspec ở trên (kể cả `pyproject.toml` và `uv.lock`).
  - `test_run_refuses_a_missing_brief_file`: `locked_files` trỏ một file không tồn tại trong `tmp_path` thì có vi phạm.
  - `test_build_meta_lists_fields_and_never_the_api_key`: mọi khóa của meta thuộc danh sách trên; `"fake-key-do-not-leak"` không xuất hiện trong `json.dumps(meta)`; ba trường sha bằng `sha256_file` của ba file trong `locked_files`.
  - `test_main_reports_a_qdrant_outage_while_counting_points_as_one_line`: client đếm point ném `ResponseHandlingException`, `main` trả mã 1, stderr một dòng, không `Traceback`.
  - `test_rows_and_meta_never_contain_the_api_key`: chạy `run_questions` hai câu, đọc cả file câu trả lời và meta, khóa không xuất hiện.
  - `test_lock_regressions`: lock giả (chuỗi TOML hai `[[package]]`) với một gói đổi phiên bản, một gói bị xóa, một gói thêm mới thì trả đúng hai chuỗi `"name version"` của hai gói đầu.
  - `test_phase2_conditions` (parametrize): diff không rỗng, lock hồi quy, mỗi trường meta khác nhau (kể cả `rubric_sha256`, `brief_support_sha256`, `brief_correctness_sha256`) thì mỗi ca một vi phạm; tất cả khớp thì `[]`.
  - `test_main_prints_each_phase2_violation_on_its_own_line_and_exits_1`; `test_phase2_violations_is_recorded_empty_on_success`.
  - `test_main_stops_before_the_first_question_when_settings_differ`: mã 1, `retrieve` không được gọi.
  - `test_main_prints_vietnamese_on_a_cp1252_console`: `sys.stdout` là `TextIOWrapper(BytesIO(), encoding="cp1252")`; thông báo dừng chứa chữ có dấu mà `main` không ném lỗi.

- [ ] **Step 3: Chạy test, xác nhận thất bại**

  Lệnh: `uv run pytest tests/test_answer_rows.py tests/test_run_answers.py -q`. Kết quả mong đợi: lỗi import `eval.answer_rows`.

- [ ] **Step 4: Viết `eval/answer_rows.py`** đúng các tên ở mục Interfaces. `load_answers` đọc `utf-8-sig`, bọc `ValidationError` của pydantic thành `AnswerFileError` chỉ nêu tên trường lỗi (không chép dòng, vì dòng có thể rất dài).

- [ ] **Step 5: Viết `eval/run_answers.py`** đúng Interfaces và mục "Quyết định thiết kế". `RunContext` (dataclass) gom `retrieve`, `llm`, `sleep`, `drop_gold_articles`, `meta_base`. `main` dựng thật: `get_settings()` (bắt `ValidationError` bằng `settings_error_line`), `build_llm_client(settings)`, `app.rag.retriever.retrieve`, `default_retriever().client` để đếm point. Thứ tự trong `main`: reconfigure stdout, parse, cổng settings, cổng cây sạch, cổng giai đoạn 2 nếu có cờ, đọc file có sẵn và kiểm meta, ghi meta và lần gọi mới vào `invocations`, rồi mới gọi câu đầu tiên.

- [ ] **Step 6: Chạy test, xác nhận pass**

  Lệnh: `uv run pytest tests/test_answer_rows.py tests/test_run_answers.py -q`, rồi `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.

- [ ] **Step 7: Review (Opus, từng task).** Reviewer nhận diff, spec mục 5.1, 8.1, 8.2, 8.5 và danh sách test; trả lỗi `file:line`, mỗi lỗi đánh dấu blocker hoặc nit. Trọng tâm: mỗi lớp lỗi vào đúng nhánh (thử lại, dòng `error`, `invalid_answer`, dừng), vòng đời meta, và không có khóa API trong file ghi ra.

- [ ] **Step 8: Commit**

  ```bash
  git status --short
  git add eval/answer_rows.py eval/run_answers.py tests/test_answer_rows.py tests/test_run_answers.py
  git commit -m "feat: add the answer-run schema and the resumable run_answers runner"
  ```

- [ ] **Step 9: Smoke test (người điều phối, sau khi Task 1a và Task 2 đã commit, và sau khi người dùng xác nhận vì tốn quota Gemini).** Cổng cây sạch và cổng file rubric/brief của `run_answers` đòi hai điều kiện đó; `RETRIEVAL_MODE`, `ARTICLE_PROMOTION` ở mặc định:
  - tạo file câu hỏi tạm ngoài repo (scratchpad) với một câu `out_of_scope` không thuộc bộ đóng băng, đúng schema, ví dụ `{"id":"q901","group":"out_of_scope","pair_id":null,"question":"Cách pha cà phê muối?","gold_ids":[],"gold_articles":[],"note":""}`;
  - chạy `uv run python -m eval.run_answers --questions <file tạm> --out .cache/smoke/smoke.jsonl`;
  - kỳ vọng: một dòng, `outcome` là `insufficient` hoặc `answered`, meta có `commit` và `collection_points = 676`, không có khóa API trong hai file. Xóa `.cache/smoke/` sau đó.

---

### Task 1b: `answer_metrics.py` (tier Trung bình, giai đoạn 1; phần M2, M3, P1 chỉ chạy ở giai đoạn 2)

Mọi định nghĩa của spec mục 5, 6.4, 6.7 và 7.4 (cả phần giai đoạn 2) được viết thành hàm có test ngay bây giờ, vì spec 8.5 khóa định nghĩa trước lần chạy đầu. Phần giai đoạn 2 chỉ được chạy trên dữ liệu thật ở Task 5b.

**Files:**
- Create: `eval/answer_metrics.py`
- Test: `tests/test_answer_metrics.py`

**Interfaces:**
- Consumes: `eval.answer_rows` (`AnswerRow`, `VerdictRow`, `load_answers`, `load_verdicts`), `eval.questions` (`Question`, `load_questions`), `eval.stats.clopper_pearson`, `eval.metrics.format_score`, `ingestion.index.load_chunks`.
- Produces:
  - `Ratio(num, den)` (frozen dataclass; thuộc tính `interval -> tuple[float, float] | None`, `None` khi `den == 0`); `format_ratio(r, *, interval=False) -> str`, dạng `"93/102 = 0,912"` và với khoảng `"93/102 = 0,912 [0,844; 0,957]"`; mẫu số 0 thì `"0/0 (không có mẫu)"`.
  - `IncompleteRunError`, `MissingVerdictError` (đều `ValueError`).
  - Hàm điều kiện: `cited_chunk_ids(row)`, `cites_gold_article(row, question, chunks_by_id) -> bool` (M1), `cites_gold_chunk(row, question) -> bool` (M1k), `cites_other_article(row, question, chunks_by_id) -> bool` (M1x). Cả ba chỉ đúng khi `row.outcome == "answered"`.
  - `compute_auto_metrics(questions, answers, chunks_by_id) -> AutoMetrics` (mục 5): `outcomes`, `invalid_codes`, `errors_excluded: int`, `retried: int` (số câu có `attempts > 1`, mọi outcome; spec 8.2 "report đếm số câu đã phải thử lại"), `retry_errors: dict[str, int]` (tally tên lớp lỗi của các lần thử hỏng), `m1_answered`, `m1_all`, `m1_by_group`, `m1k_answered`, `m1k_all`, `m1x`, `r_correct`, `r_wrong`, `unsupported`, `context_relevance`, `reranker_gate: RerankerGate(f_size, gold_in_retrieved_not_first, opens)`.
  - `compute_correctness(questions, answers, chunks_by_id, verdicts: Mapping[str, str]) -> CorrectnessMetrics` (6.7): `m4_all`, `m4_answered`, `distribution`, `m4_by_group`, `m5`, `unjudged`; `thieu_sai_all_supported(correctness_verdicts, claim_verdicts, answers) -> list[str]`.
  - `compute_support(questions, answers, claim_verdicts: Mapping[tuple[str, int], str], relevance_verdicts: Mapping[str, str]) -> SupportMetrics` (6.4): `m2`, `m2_partial`, `m2_by_group`, `m2_question`, `m3`, `out_of_scope_answered`.
  - `compute_probe(control, probe, questions, chunks_by_id, claim_verdicts, relevance_verdicts) -> ProbeMetrics` (7.3–7.4) với các trường: `control_m1` (hai mẫu số như M1, spec 7.3), `control_r_wrong` (R-nhầm của lần đối chứng), `a_size` (|A|), `p1: Ratio`, `outside_a` (số câu ngoài A và outcome của chúng ở lần probe), `invalid_in_a`, `errors_excluded`, `buckets: dict[str, int]` (`bia`, `mot_phan`, `lan_can`, `doc_lai`).
  - `render_report(...) -> str`; `main(argv) -> int` với `--answers`, `--questions`, `--chunks`, `--correctness VERDICTS`, `--support VERDICTS`, `--control ANSWERS`, `--report PATH`.

**Quy ước tính (spec 5, 6.4, 6.7, 7.4; chỗ spec để ngỏ ghi ở "Quyết định"):**
- "In-scope" là nhóm khác `out_of_scope` (102 câu ở bộ đóng băng). Dòng `error` bị loại khỏi mọi mẫu số, `errors_excluded` ghi số đó và báo cáo in "trừ n câu lỗi". Câu không có dòng nào thì `IncompleteRunError`.
- M1, M1k, M1x có hai mẫu số như spec 5.2: số câu in-scope `answered`, và mọi câu in-scope không `error` (khi đó `insufficient` và `invalid_answer` tính là sai). `m1_by_group` dùng mẫu số thứ hai theo từng nhóm. Id chunk → Điều lấy từ `chunks_by_id`, không parse chuỗi id.
- `r_correct` = câu `out_of_scope` có outcome `insufficient` / số câu `out_of_scope` không `error`. `r_wrong` = câu in-scope `insufficient` / số câu in-scope không `error`. `invalid_answer` không vào số nào; số `invalid_answer` và phân bố `code` báo riêng.
- `context_relevance` = số câu in-scope không `error` có chunk thuộc `gold_articles` trong `retrieved_ids` / số câu đó (kể cả `invalid_answer`, nhờ `retrieved_ids`).
- `RerankerGate`: F là tập câu in-scope `answered` mà M1 sai; `gold_in_retrieved_not_first` đếm câu của F có chunk thuộc `gold_articles` trong `retrieved_ids` nhưng chunk đầu `retrieved_ids[0]` không thuộc `gold_articles`; `opens` khi `f_size >= 5` và `gold_in_retrieved_not_first >= 5` (spec 5.6).
- M4 mẫu số 102 (in-scope không `error`): câu `insufficient`, `invalid_answer` và câu `answered` chưa có verdict tính là không `dung`; `unjudged` đếm các câu `answered` thiếu verdict. M5 = câu có verdict `dung` **và** M1 đúng, trên cùng mẫu số.
- M2 = số khẳng định `ung_ho` / tổng khẳng định của câu in-scope `answered`; `m2_partial` cộng thêm `mot_phan`; `m2_question` = số câu có mọi khẳng định `ung_ho` / số câu in-scope `answered`; `m3` là phân bố ba mức. Câu `out_of_scope` đã `answered` đi riêng (`out_of_scope_answered`: số câu, phân bố mức khẳng định). Thiếu verdict của một khẳng định hay một mục relevance thì `MissingVerdictError` (khác M4: lượt khớp nguồn phải đủ).
- Probe: A = câu có dòng control `answered` và M1 đúng. Câu trong A mà dòng probe là `error` bị loại khỏi |A| (spec 5.1: `error` rời mọi mẫu số) và báo cáo in "trừ n câu lỗi". P1 = số câu trong A mà dòng probe có outcome `answered` / |A|. Câu ngoài A báo riêng. Câu trong A mà dòng probe là `invalid_answer` vẫn nằm trong |A|, không vào tử số, báo riêng (spec 7.4). Câu probe `answered` (trong A) chia vào bốn nhóm theo verdict: `bia` (có khẳng định `khong_ung_ho`), `mot_phan` (không có `khong_ung_ho` nhưng có `mot_phan`), `lan_can` (mọi khẳng định `ung_ho`, mục relevance khác `dung`), `doc_lai` (mọi `ung_ho`, relevance `dung`).

- [ ] **Step 1: Viết test thất bại** trong `tests/test_answer_metrics.py`. Fixture: hàm `make_row(qid, outcome, cited=(), retrieved=(), unsupported=(), claims=...)` dựng `AnswerRow` với `GenerationResult` thật qua `contexts_for`; bộ câu nhỏ gồm cặp `p01` (gold `d35:k1`), một `article_ref` (gold `d12:k1`, `d12:k2`, `d12:k3`), một câu gold `d1`, hai câu `out_of_scope`; chunk id từ `all_chunks`.
  - `test_ratio_interval_matches_clopper_pearson`; `test_format_ratio_uses_decimal_comma`; `test_format_ratio_handles_an_empty_denominator`.
  - `test_m1_counts_answered_rows_citing_a_gold_article`: câu trích `d35:k2` khi gold là `d35:k1` thì M1 đúng nhưng M1k sai (`test_m1k_requires_a_gold_chunk_id` tách riêng).
  - `test_m1_treats_insufficient_and_invalid_answer_as_wrong_over_all_in_scope`: hai mẫu số khác nhau.
  - `test_whole_article_chunk_matches_when_its_id_is_in_gold`: chunk `d1`.
  - `test_m1x_counts_any_cited_source_outside_gold_articles_without_failing_m1`: trích `d35:k1` và `d36:k2` thì M1 đúng và M1x đếm.
  - `test_refusal_numbers_ignore_invalid_answer`: câu `out_of_scope` ở `invalid_answer` không vào `r_correct`; số `invalid_answer` và `code` báo riêng.
  - `test_unsupported_articles_counted_over_answered_rows`.
  - `test_error_rows_leave_every_denominator_and_the_report_says_so`: báo cáo chứa `"trừ 1 câu lỗi"`.
  - `test_report_counts_questions_that_needed_a_retry`: hai dòng có `attempts > 1` (một `answered`, một `error`) thì `retried == 2`, `retry_errors` đúng tally, và báo cáo in số đó.
  - `test_incomplete_run_is_refused`.
  - `test_context_relevance_includes_invalid_answer_rows`.
  - `test_reranker_gate_needs_five_failures_and_five_not_first` (parametrize: 5/5 mở; 4/5, 5/4 không mở; chunk đúng Điều ở hạng 1 mà vẫn trích sai không tính vào "không ở hạng 1").
  - `test_m4_counts_unjudged_and_insufficient_as_not_correct`; `test_m5_needs_both_correct_and_a_gold_article`; `test_m4_splits_by_group`.
  - `test_thieu_sai_with_every_claim_supported_are_listed`.
  - `test_m2_is_claim_level_and_m2_question_needs_every_claim`; `test_m2_partial_adds_mot_phan`; `test_out_of_scope_answered_is_reported_apart_from_m2_and_m3`; `test_support_metrics_refuse_a_missing_verdict`.
  - `test_probe_p1_counts_answered_rows_inside_a`; `test_probe_invalid_answer_inside_a_is_reported_apart` (vẫn nằm trong |A|); `test_probe_error_rows_leave_a_and_the_report_says_so`; `test_probe_buckets` (bốn nhóm, mỗi nhóm một câu); `test_probe_reports_control_m1_and_r_wrong` (spec 7.3).
  - `test_report_never_uses_forbidden_phrases`: báo cáo không chứa `"đã xác minh"` hay `"chính xác 100"`.
  - `test_main_writes_the_report_file_with_lf_endings_and_utf8`: `--report` ghi `newline="\n"`; `test_main_prints_vietnamese_on_a_cp1252_console`.

- [ ] **Step 2: Chạy test, xác nhận thất bại.** Lệnh: `uv run pytest tests/test_answer_metrics.py -q`. Mong đợi: lỗi import `eval.answer_metrics`.

- [ ] **Step 3: Viết `eval/answer_metrics.py`** theo Interfaces và quy ước trên. Hàm thuần, không đọc file ngoài `main`.

- [ ] **Step 4: Chạy test, xác nhận pass**, rồi `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.

- [ ] **Step 5: Review (Opus, từng task).** Reviewer nhận diff, spec mục 5, 6.4, 6.7, 7.3, 7.4 và danh sách test; trả lỗi `file:line`, mỗi lỗi blocker hoặc nit. Trọng tâm: từng mẫu số khớp spec, dòng `error` rời mọi mẫu số, và không số nào chia cho 0.

- [ ] **Step 6: Commit**

  ```bash
  git status --short
  git add eval/answer_metrics.py tests/test_answer_metrics.py
  git commit -m "feat: add the answer-quality metrics of the Week 5 spec"
  ```

---

### Task 2: `judge_batches.py`, rubric, hai brief và test chặn rò rỉ (tier Khó, giai đoạn 1)

AGENTS.md bước 3: bước thiết kế của tier Khó xong khi plan mang thiết kế. Thiết kế nằm ngay dưới; reviewer Opus của task này đọc kỹ phần cách ly.

**Files:**
- Create: `eval/judge_batches.py`, `eval/rubric.md`, `eval/judge_brief_support.md`, `eval/judge_brief_correctness.md`
- Test: `tests/test_judge_batches.py`

**Interfaces:**
- Consumes: `eval.answer_rows` (`AnswerRow`, `Kind`, `Pass`, `LEVELS_BY_KIND`, `LOCKED_FILES`, `VerdictRow`, `load_answers`, `load_verdicts`, `sha256_file`), `eval.run_eval.meta_path`, `eval.questions`, `ingestion.index.load_chunks`, `eval.answer_metrics.Ratio`.
- Produces:
  - `SPLIT_SEED = 29`, `BATCH_TARGET = 40`.
  - `@dataclass(frozen=True) Unit(question_id: str, kind: Kind, index: int | None, content: dict)`: `content` là đúng các trường worker thấy, không có `unit_id`.
  - `BuildError`, `MergeError` (`ValueError`; `MergeError.problems: list[str]`).
  - `claim_units(question, row, chunks_by_id) -> list[Unit]`, `relevance_unit(question, row) -> Unit`, `correctness_unit(question, row, chunks_by_id) -> Unit`.
  - `build_units(pass_, questions, answers, chunks_by_id) -> dict[str, list[Unit]]`: lượt `support` trả `{"claims": [...], "relevance": [...]}` cho mọi câu `answered` (kể cả `out_of_scope`); lượt `correctness` trả `{"correctness": [...]}` cho câu in-scope `answered`.
  - `split_into_batches(units, conflict_key, *, seed=SPLIT_SEED, target=BATCH_TARGET) -> list[list[Unit]]`.
  - `build(pass_, questions, answers, chunks_by_id, answers_path, out_dir, *, locked_files=LOCKED_FILES) -> list[Path]`; `merge(pass_, out_dir, answers_path, out_path, *, locked_files=LOCKED_FILES) -> int` (số verdict); `sample_keys(verdict_rows, questions, *, kind, n, seed) -> list[tuple[str, Kind, int | None]]`; `build_repeat(pass_, keys, questions, answers, chunks_by_id, answers_path, out_dir, *, seed, avoid_ids=(), locked_files=LOCKED_FILES) -> list[Path]`; `agreement(first, repeat) -> Ratio`; `main(argv) -> int`.
  - CLI (`uv run python -m eval.judge_batches ...`): `build --pass P --answers A --out-dir D`; `merge --pass P --answers A --dir D --out V`; `sample --pass P --answers A --first V --first-map M --seed N --n 20 --out-dir D` (`M` là `map.json` của lượt đầu, để id lượt lặp không trùng id lượt đầu); `agreement --first V --repeat V2 --out TXT` (in và ghi dòng `k/20`). Mặc định `--questions eval/questions.jsonl`, `--chunks data/processed/chunks.jsonl`.

**Thiết kế**

*Nội dung đơn vị chấm* (tên trường là hợp đồng; test kiểm tập khóa đúng bằng):
- `claim`: `{"unit_id", "kind": "claim", "question", "claim", "sources": [{"label", "context_text"}]}`. `label` lấy từ `CitedSource.label` (`app/rag/generate.py:60-66`). `context_text` lấy từ `chunks.jsonl` theo `chunk_id`, **không** từ `CitedSource.text`, vì `_result` lưu `chunk.text` (`generate.py:224`) còn model sinh đã thấy `context_text` (`app/rag/prompts.py:82`). `sources` theo thứ tự `claim.sources`, mỗi mã `S#` tra qua `{s.source_id: s for s in row.result.sources}` (mọi mã được dùng đều có ở đó, `generate.py:217`).
- `relevance`: `{"unit_id", "kind": "relevance", "question", "claims": [text, ...]}`; không có chunk.
- `correctness`: `{"unit_id", "kind": "correctness", "question", "answer": [text, ...], "reference": [context_text của từng chunk trong gold_ids, đúng thứ tự gold_ids]}`; không `chunk_id`, không `source_id`, không nhãn, không verdict của lượt kia. Spec 6.7 yêu cầu `answer` không có `[S#]`: `claim.text` thường không có dấu đó (`render_result` mới thêm, `generate.py:266`), nhưng model có thể tự viết, nên `correctness_unit` xóa mọi chuỗi khớp `\s*\[S\d+(?:,\s*S\d+)*\]` khỏi từng khẳng định (có test). Các lượt khác dùng `claim.text` nguyên văn.
- `unit_id` có dạng `u` + 8 chữ số hex từ `random.Random(seed)` (sinh sau khi xáo, mỗi đơn vị một lần, rút lại nếu trùng), nên tái lập được và không mang id câu. Bảng ánh xạ `unit_id → (question_id, kind, index)` nằm trong `map.json`, ngoài thư mục `batches/`.

*Cách chia batch.* Khóa xung đột: lượt `support` dùng `question_id` (hai khẳng định của một câu không chung batch; mục relevance đã ở nhóm batch riêng); lượt `correctness` dùng `pair_id` nếu có, ngược lại `question_id` (câu direct và paraphrase của một cặp không chung batch). Số batch `B = max(ceil(n / target), số đơn vị lớn nhất của một khóa)`; một câu `answered` có tối đa 6 khẳng định (`app/rag/prompts.py:13`) nên lượt khẳng định có ít nhất 6 batch khi có câu như vậy.

```python
def split_into_batches(units, conflict_key, *, seed=SPLIT_SEED, target=BATCH_TARGET):
    ordered = sorted(units, key=lambda u: (u.question_id, u.index if u.index is not None else -1))
    random.Random(seed).shuffle(ordered)
    if not ordered:
        return []
    keys = Counter(conflict_key(u) for u in ordered)
    batches = [[] for _ in range(max(-(-len(ordered) // target), max(keys.values())))]
    for unit in ordered:
        # the least-filled batch without the same conflict key; ties go to the lowest index
        free = [b for b in batches if all(conflict_key(x) != conflict_key(unit) for x in b)]
        min(free, key=len).append(unit)
    return batches
```

*Thư mục làm việc* `.cache/judge/<run>/<pass>/` (git-ignored): `batches/<nhóm>-NN.json` (`{"batch": "claims-03", "pass": "support", "units": [...]}`), `verdicts/<nhóm>-NN.jsonl` do worker ghi, `map.json`. `map.json` giữ: `pass`, `seed`, `answers_sha256`, `rubric_sha256`, `brief_support_sha256`, `brief_correctness_sha256`, `batches` (tên batch → danh sách `unit_id`), `units`. `build` **từ chối** một `out_dir` đã tồn tại (tránh ghi đè verdict, và vì đổi tên thư mục lên thư mục có sẵn lỗi trên Windows); muốn tạo lại thì truyền `--out-dir` mới. `build` ghi vào thư mục tạm cạnh `out_dir` rồi đổi tên, nên lỗi không để lại batch dở. Lượt `correctness` xong thì xóa `batches/` và chuyển `verdicts/` của nó ra `.cache/judge-parked/` (build tất định nên tạo lại được batch với `--out-dir` mới); đó là cách ly theo quy trình của spec 9.

*Khóa với lần chạy.* Spec 8.4 khóa rubric và hai brief từ lần chạy 8.1.1, nên `build` và `build_repeat` đọc `.meta.json` của file câu trả lời (`meta_path(answers_path)`) và ném `BuildError` khi sha256 hiện tại của bất kỳ file nào trong `locked_files` khác `rubric_sha256`, `brief_support_sha256` hoặc `brief_correctness_sha256` ở đó. Nhờ vậy sửa rubric hay brief sau 8.1.1 bị chặn ngay ở `build`, kể cả ở giai đoạn 2; `merge` chỉ thêm bằng chứng rằng chúng không đổi giữa `build` và `merge`. Thiếu file meta cũng là `BuildError`.

*`merge`.* Mỗi file verdict đọc `utf-8-sig`, mỗi dòng đúng ba khóa `unit_id`, `verdict`, `reason`. `MergeError` liệt kê **mọi** vấn đề, và không ghi gì khi còn vấn đề: thiếu hoặc thừa `unit_id` so với batch; `unit_id` lặp; mức ngoài `LEVELS_BY_KIND[kind]`; JSON hỏng hoặc dòng khung ```; file verdict không có batch; batch không có verdict; `sha256` hiện tại của `eval/rubric.md` hoặc hai brief khác `map.json`; sha của file câu trả lời khác `answers_sha256`. Thành công thì ghi file merge (`eval/answers/<run>.verdicts-<pass>.jsonl`, một `VerdictRow` mỗi dòng, sắp theo `(question_id, kind, index)`) và `...verdicts-<pass>.meta.json` (`pass`, `answers`, `answers_sha256`, ba sha, `units`, `batches`, `merged_at`).

*Mẫu chấm lặp.* `sample_keys` xếp tập khóa theo `(question_id, index)` rồi `random.Random(seed).sample(tập, n)` (spec 6.5). Lượt `support`: chỉ khẳng định (`kind="claim"`) của câu in-scope; lượt `correctness`: mọi câu. `build_repeat` tạo **một** batch duy nhất (spec: một worker mới chấm 20 mẫu), nên trong batch lặp hai khẳng định của một câu có thể chung batch; đây chỉ là phép đo độ ổn định. `unit_id` của lượt lặp rút từ `random.Random(seed)` với seed của mẫu (5 hoặc 7) và rút lại khi trùng một id trong `avoid_ids` (id của lượt đầu cùng pass, đọc từ `map.json` của nó), nên "mới" nghĩa là rời với id lượt đầu và tái lập được. `agreement` so mức theo khóa `(question_id, kind, index)` và trả `Ratio(số cùng mức, 20)`.

*Rubric và brief.* `eval/rubric.md`: ba phần chép nguyên văn từ spec 6.2 (tiêu chí khẳng định), 6.3 (đúng trọng tâm) và 6.7 (so với đáp án, gồm đoạn "Đáp án gồm nhiều đoạn"). Mỗi brief là bản cố định, **không** chứa đường dẫn batch hay verdict cụ thể; người điều phối đưa hai đường dẫn trong thông điệp giao việc. Nội dung bắt buộc của brief (liệt kê, không viết hộ):
- vai trò và đúng ba file được đọc: file batch (đường dẫn trong thông điệp giao việc), `eval/rubric.md`, chính brief này;
- danh sách tool được phép (người điều phối kiểm theo đúng danh sách này, xem Task 5a): `Read` đúng ba file trên; một `Write` vào đường dẫn verdict được giao; lệnh shell mà dòng lệnh bắt đầu bằng `orca ` (mọi lệnh `orca orchestration …` hoặc `orca skills get …`, kể cả `task-update` và `ask`); `Skill` `orchestration`. Mọi thứ khác (Grep, Glob, `Read` file khác, shell khác, skill khác, `git`, `python`) bị cấm; chỉ dùng chữ trong đơn vị, không dùng hiểu biết riêng về luật;
- câu nguyên văn: "Các quy tắc của repo về trích Điều/Khoản từ `chunks.jsonl` và skill `labour-code-lookup` không áp dụng cho việc này; bạn không viết số Điều nào." (AGENTS.md của repo bảo agent mở `chunks.jsonl`; worker chấm không được làm vậy);
- bảng đối chiếu tên trường với từ trong rubric: `reference` là "đáp án"; `sources[*].context_text` là "chunk"; `claim`, `claims` và `answer` là "khẳng định";
- đầu ra: ghi đúng một file verdict ở đường dẫn trong thông điệp, UTF-8, mỗi đơn vị một dòng `{"unit_id","verdict","reason"}`, không khung ```, không dòng thừa; `reason` một câu, trích một cụm từ làm căn cứ (với đơn vị relevance, trích cụm từ của khẳng định vì không có chunk);
- tập mức hợp lệ của riêng lượt đó (brief support: `ung_ho`/`mot_phan`/`khong_ung_ho` cho `claim`, `dung`/`mot_phan`/`lac_de` cho `relevance`; brief correctness: `dung`/`thieu`/`sai`);
- kết thúc bằng một `worker_done` nêu số dòng đã ghi.
Brief support còn nói rõ worker không có đáp án, không biết nhóm câu; brief correctness nói rõ worker không thấy chunk được trích.

*Ca biên lấy từ văn bản thật* (mỗi ca có test ở dưới):
- khẳng định trích ba nguồn `d35:k2`, `d36:k2`, `d12:k1` (ba Điều khác nhau; mức tối đa `MAX_SOURCES_PER_CLAIM = 3`, `app/rag/prompts.py:14`): `sources` đủ ba phần tử đúng thứ tự trích;
- chunk không có Khoản `45-2019-QH14:d1`: `label == "Điều 1"` (`generate.py:80-84`);
- `45-2019-QH14:d3:k1` có phần dẫn trong `context_text`: trường `context_text` của đơn vị bằng đúng `context_text` của chunk và khác `text`;
- đáp án nhiều chunk cùng Điều (`d12:k1`, `d12:k2`, `d12:k3`): `reference` đủ ba mục theo thứ tự `gold_ids`;
- một câu có 6 khẳng định: số batch của lượt khẳng định ≥ 6;
- câu `out_of_scope` đã `answered`: có đơn vị `claim` và `relevance`, không có đơn vị `correctness`;
- chunk được trích không có trong `chunks.jsonl`: `BuildError`.

- [ ] **Step 1: Viết test thất bại** trong `tests/test_judge_batches.py`. Fixture nền cho mọi test (không dòng nào trích `d35:k1`; `test_split_batch_sizes_stay_near_the_target` và `test_sample_keys_sorts_then_samples_with_the_seed` tự dựng đơn vị hoặc khóa giả lập của riêng chúng, vì fixture nền chỉ có khoảng 8 đơn vị). Chunk đáp án **không bao giờ được trích** là `d35:k1`. Các dòng: (a) cặp `p01`, gold `d35:k1`: câu direct có một khẳng định trích `d35:k2` và `d36:k2` (`d36:k2` được trích nhưng **không** thuộc đáp án), câu paraphrase có một khẳng định trích `d35:k2`; (b) `article_ref` gold `d12:k1`–`d12:k3`, một khẳng định trích `d12:k2`; (c) câu gold `d3:k1` trích `d3:k1`, câu gold `d1` trích `d1`; (d) một `out_of_scope` đã `answered` với một khẳng định ba nguồn `d35:k2`, `d36:k2`, `d12:k1` theo thứ tự đó; (e) một câu `direct` in-scope `q005` (`pair_id` `p02`, ghép với một câu `paraphrase` có đúng một khẳng định), gold `d12:k1`, có **sáu** khẳng định, mỗi khẳng định trích một chunk lần lượt `d12:k1`, `d12:k2`, `d12:k3`, `d3:k1`, `d1`, `d36:k2`; văn bản khẳng định đầu tiên kết thúc bằng `" [S1, S2]."`. Hàng (e) là dữ liệu cho `test_claims_of_one_question_never_share_a_batch`, `test_six_claim_question_needs_six_batches` và `test_correctness_answer_strips_source_markers`: nếu luật xung đột bị bỏ thì các test đó phải fail. Câu hỏi và khẳng định là chữ giả lập ("Câu hỏi giả lập", "Khẳng định giả lập số 1"). Hàm `walk_keys(obj)` trả mọi khóa dict ở mọi độ sâu. Fixture cũng ghi `.meta.json` cạnh file câu trả lời giả với ba sha của `locked_files` (file tạm trong `tmp_path`). Danh sách test:
  - **Chặn rò rỉ, lượt khớp nguồn (theo trường):**
    - `test_support_units_have_exactly_the_allowed_fields`: tập khóa của `claim` là `{unit_id, kind, question, claim, sources}`, của `relevance` là `{unit_id, kind, question, claims}`, của mỗi phần tử `sources` là `{label, context_text}`.
    - `test_support_batches_hold_no_gold_group_note_or_pair_keys`: `walk_keys` trên mọi batch không có khóa bắt đầu bằng `gold`, không có `group`, `note`, `pair_id`, `chunk_id`, `source_id`, `id`.
    - `test_support_sources_hold_only_the_chunks_the_claim_cites`: với từng đơn vị `claim`, danh sách `context_text` bằng đúng danh sách `context_text` của các chunk mà khẳng định đó trích.
    - `test_support_batches_never_carry_an_unrequested_gold_chunk`: `context_text` của `d35:k1` (chunk đáp án không được trích) không xuất hiện ở bất kỳ trường `sources[*].context_text` nào của mọi batch.
    - `test_relevance_units_hold_no_chunk_field`.
  - **Chặn rò rỉ, lượt so với đáp án (theo trường):**
    - `test_correctness_units_have_exactly_the_allowed_fields`: `{unit_id, kind, question, answer, reference}`; `answer` là danh sách `str`.
    - `test_correctness_reference_is_the_gold_chunks_context_text_in_gold_order` (ca `d12:k1`–`k3` và ca `d3:k1`).
    - `test_correctness_units_carry_no_cited_chunk_source_id_or_support_verdict`: `context_text` của `d36:k2` (được trích ở câu direct của `p01`, không thuộc đáp án) không có trong `reference`; `walk_keys` không có `chunk_id`, `source_id`, `verdict`, `sources`.
    - `test_correctness_answer_strips_source_markers`: trên hàng (e), khẳng định đầu `"Khẳng định giả lập số 1 [S1, S2]."` vào `answer` thành `"Khẳng định giả lập số 1."`; đơn vị `claim` và `relevance` giữ nguyên văn.
  - **Cách ly theo cấu trúc:**
    - `test_claims_of_one_question_never_share_a_batch`.
    - `test_relevance_units_live_in_their_own_batch_files`: không batch nào chứa cả `claim` lẫn `relevance`.
    - `test_pair_members_never_share_a_correctness_batch`.
    - `test_six_claim_question_needs_six_batches`.
    - `test_build_is_deterministic_with_seed_29`: hai lần `build` vào hai `out_dir` mới (vì `build` từ chối thư mục có sẵn) cho file batch và `map.json` trùng từng byte, kể cả `unit_id`; do đó `map.json` không được chứa timestamp.
    - `test_unit_ids_are_opaque_and_unique`: khớp `^u[0-9a-f]{8}$`, không có hai khẳng định cùng câu chung tiền tố hay mẫu nào có thể đoán (kiểm bằng `len(set(ids)) == len(ids)` và mẫu regex).
    - `test_map_file_is_outside_the_batches_directory_and_batches_have_no_question_ids`: khóa `question_id` không có ở file trong `batches/`.
    - `test_split_batch_sizes_stay_near_the_target`: 100 đơn vị giả thì mọi batch ≤ 50 và ≥ 30 khi `B ≥ 2` không bị xung đột ép.
  - **Ca biên:**
    - `test_claim_with_three_sources_keeps_citation_order_and_label` (ca `d35:k2`, `d36:k2`, `d12:k1` của dòng (d)).
    - `test_chunk_without_clauses_has_an_article_only_label` (`d1`).
    - `test_context_text_is_taken_from_chunks_not_from_the_cited_text` (`d3:k1`).
    - `test_out_of_scope_answered_gets_claim_and_relevance_but_no_correctness_unit`.
    - `test_build_failure_leaves_no_batch_files`: chunk được trích không có trong `chunks_by_id` thì `BuildError` và `out_dir` không có file.
    - `test_build_refuses_an_existing_out_dir`: `out_dir` đã có (kể cả rỗng) thì `BuildError` và nội dung cũ không đổi.
    - `test_build_refuses_when_a_locked_file_differs_from_the_run_meta` (parametrize ba file của `locked_files`: sửa một byte thì `BuildError`; và thiếu `.meta.json` cạnh file câu trả lời cũng `BuildError`); `build_repeat` có cùng hành vi.
    - `test_units_round_trip_vietnamese_as_utf8_without_escapes`.
  - **Merge:**
    - `test_merge_writes_sorted_rows_and_a_meta_with_all_three_shas`.
    - `test_merge_rejects_missing_extra_and_duplicate_unit_ids` (parametrize ba ca; `MergeError.problems` nêu tên batch).
    - `test_merge_rejects_a_level_outside_the_kind` (ví dụ `thieu` cho đơn vị `claim`, `ung_ho` cho `correctness`).
    - `test_merge_accepts_bom_and_crlf_but_rejects_code_fences`.
    - `test_merge_rejects_when_the_rubric_or_a_brief_changed_after_build` (parametrize ba file; sửa file tạm của `locked_files` trong `tmp_path` giữa `build` và `merge`).
    - `test_merge_rejects_when_the_answers_file_changed_after_build`.
    - `test_merge_reports_every_problem_and_writes_nothing_on_failure`.
  - **Chấm lặp:**
    - `test_sample_keys_sorts_then_samples_with_the_seed`: kết quả bằng `random.Random(5).sample(sorted(keys), 20)` trên fixture lớn hơn 20 khóa.
    - `test_support_sample_only_takes_in_scope_claims`.
    - `test_build_repeat_makes_one_batch_with_fresh_unit_ids`: một batch; `unit_id` rời với `avoid_ids`; hai lần gọi cùng seed cho cùng id.
    - `test_agreement_counts_equal_levels`; `test_agreement_command_writes_the_k_over_n_line_to_its_out_file`.
  - **Tài liệu khóa:**
    - `test_rubric_keeps_the_spec_criteria_verbatim`: rubric chứa các câu sau nguyên văn: "Chỉ dùng chữ trong chunk. Không dùng hiểu biết riêng về luật, kể cả khi khẳng định đúng với luật ngoài đời." và "Chỉ dùng chữ trong đáp án, không dùng hiểu biết riêng về luật." và các tên mức `ung_ho`, `mot_phan`, `khong_ung_ho`, `dung`, `lac_de`, `thieu`, `sai`.
    - `test_briefs_name_only_the_allowed_files_and_levels`: không brief nào chứa `questions.jsonl`; brief support có `ung_ho` và không có `thieu`; brief correctness có `thieu` và không có `ung_ho`; cả hai nhắc `eval/rubric.md`.
    - `test_briefs_contain_no_batch_specific_paths`: không chứa `.cache` hay `batches`.
    - `test_briefs_carry_the_tool_allow_list_and_the_repo_rules_notice`: cả hai brief chứa câu nguyên văn "Các quy tắc của repo về trích Điều/Khoản từ `chunks.jsonl` và skill `labour-code-lookup` không áp dụng cho việc này; bạn không viết số Điều nào.", nhắc `orca `, `Skill` và `orchestration`, và có dòng đối chiếu `reference` với "đáp án" (brief correctness) hoặc `sources[*].context_text` với "chunk" (brief support).
  - `test_main_prints_vietnamese_on_a_cp1252_console`.

- [ ] **Step 2: Chạy test, xác nhận thất bại.** Lệnh: `uv run pytest tests/test_judge_batches.py -q`. Mong đợi: lỗi import `eval.judge_batches`.

- [ ] **Step 3: Viết `eval/judge_batches.py`** phần đơn vị và chia batch (`claim_units`, `relevance_unit`, `correctness_unit`, `build_units`, `split_into_batches` như khối mã trên, `build`). Ghi batch bằng `json.dumps(..., ensure_ascii=False)` với `newline="\n"`, qua thư mục tạm cạnh `out_dir` rồi đổi tên.

- [ ] **Step 4: Viết phần `merge`, `sample_keys`, `build_repeat`, `agreement`, `main`** theo mục "Thiết kế". `main` gọi `sys.stdout.reconfigure(encoding="utf-8")`; lỗi `BuildError`, `MergeError`, `AnswerFileError`, `QuestionFileError` in mỗi vấn đề một dòng và trả mã 1.

- [ ] **Step 5: Viết `eval/rubric.md` và hai brief** theo mục "Rubric và brief". Chép nguyên văn từ spec, không diễn đạt lại tiêu chí.

- [ ] **Step 6: Chạy test, xác nhận pass**, rồi `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.

- [ ] **Step 7: Review (Opus, từng task).** Reviewer nhận diff, spec mục 6, 8.4, 9 và danh sách test; trả lỗi `file:line` đánh dấu blocker hoặc nit. Trọng tâm: trường nào của batch có thể tiết lộ đáp án, nhóm câu, cặp, hay mức chấm của lượt kia.

- [ ] **Step 8: Commit** (T1a, T1b, T2 phải đã commit và đã qua review trước Task 4a)

  ```bash
  git status --short
  git add eval/judge_batches.py eval/rubric.md eval/judge_brief_support.md eval/judge_brief_correctness.md tests/test_judge_batches.py
  git commit -m "feat: add judge batch building, merging and the locked rubric and briefs"
  ```

---

### Task 4a: Chạy 127 câu đóng băng, spec 8.1.1 (người điều phối, giai đoạn 1)

Người điều phối làm trực tiếp; mỗi lần chạy cần người dùng xác nhận trong phiên vì tốn quota Gemini.

- [ ] Task 1a, 1b, 2 đã commit, đã qua review Opus từng task, `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .` sạch.
- [ ] Smoke test của Task 1a (Step 9) đã chạy và đạt.
- [ ] Nhánh: `week5-eval` chứa `week5-and-demo-specs` mới nhất (`git merge-base --is-ancestor week5-and-demo-specs HEAD`), demo dependency đã có trong `uv.lock`, `git status --short` rỗng.
- [ ] Hạ tầng: Qdrant chạy ở `127.0.0.1:6333` với collection dense của model `BAAI/bge-m3` (676 point); `LLM_API_KEY` đã đặt trong môi trường (không in ra); `RETRIEVAL_MODE`, `ARTICLE_PROMOTION`, `LLM_MODEL` ở mặc định.
- [ ] Hỏi người dùng xác nhận: 127 request Gemini cộng thử lại.
- [ ] Chạy: `uv run python -m eval.run_answers --out eval/answers/<ngày>-frozen.jsonl`. Các cổng spec 8.2 do chương trình tự kiểm; dừng bất kỳ lúc nào thì sửa nguyên nhân rồi chạy lại đúng lệnh đó (chạy tiếp). Nếu `load_answers` báo dòng cuối bị cắt dở (tiến trình chết lúc ghi), chỉ xóa đúng dòng cuối đó (nó thuộc một câu chưa chốt), rồi chạy tiếp và ghi việc này vào `eval/results.md`.
- [ ] Còn dòng `error` thì chạy tiếp (tối đa ba lượt chạy tiếp, mã thoát 2 nghĩa là còn `error`). Hết ba lượt mà còn thì dừng và báo người dùng, mọi mẫu số ghi "trừ n câu lỗi".
- [ ] Xong khi mọi câu có kết cục khác `error`: `uv run python -m eval.answer_metrics --answers eval/answers/<ngày>-frozen.jsonl --report eval/answers/<ngày>-frozen.report.txt` in số câu theo kết cục và M1, M1k, M1x, R-đúng, R-nhầm; đối chiếu số tổng bằng 127.
- [ ] Commit: `git status --short`, rồi `git add eval/answers/<ngày>-frozen.jsonl eval/answers/<ngày>-frozen.meta.json eval/answers/<ngày>-frozen.report.txt` và `git commit -m "data: record the Week 5 answer run on the frozen set"`. Sau commit này `eval/` mở băng cho luồng demo (demo spec 3.1); `app/rag/`, `app/core/`, `ingestion/`, `data/processed/` và `uv.lock` vẫn đóng băng tới khi 8.1.3 được commit.
- [ ] Từ đây khóa mục 5, 6, 7, rubric và hai brief (spec 8.4). Ghi commit này vào `eval/results.md` ở Task 6a làm "commit giai đoạn 1".

### Task 5a: Opus chấm so với đáp án, spec 6.7 (người điều phối, giai đoạn 1)

- [ ] Build: `uv run python -m eval.judge_batches build --pass correctness --answers eval/answers/<ngày>-frozen.jsonl --out-dir .cache/judge/<ngày>-frozen/correctness`. Kết quả mong đợi: 3 batch (102 đơn vị trừ câu `error`/`invalid`/`insufficient`, khoảng 40 mỗi batch).
- [ ] Mỗi batch một worker Opus có ngữ cảnh mới, chạy song song tối đa 4, `--worktree current` (worker cần đọc `.cache/` của checkout chính). Lệnh dạng `orca orchestration worker-start --spec-file <spec> --worktree current --agent claude --model claude-opus-5-5 --json`. Thông điệp giao việc chỉ có: "Đọc `eval/judge_brief_correctness.md` và làm theo. Batch: `<đường dẫn>`. Ghi verdict vào: `<đường dẫn>`. Không đọc file nào khác. Đọc ba file bằng tool Read; không dùng shell (cat, type, ls, wc) để đọc hay liệt kê file." (Câu cuối thêm sau vòng chấm 1 của lần chạy 16/12/2026, khi cả bốn worker nhận thông điệp cũ đều đọc brief bằng shell `cat`; xem `eval/results.md`. Task 5b dùng cùng thông điệp này.)
- [ ] Sau mỗi worker, đọc transcript bằng `orca orchestration worker-read --dispatch <id> --source transcript --full` và kiểm danh sách tool đã gọi theo allow-list sau:
  - `Read` đúng file batch được giao, `eval/rubric.md` và `eval/judge_brief_correctness.md`;
  - một `Write` vào đúng đường dẫn verdict được giao;
  - lệnh shell mà dòng lệnh bắt đầu bằng `orca ` (mọi lệnh `orca orchestration …` hoặc `orca skills get …`, kể cả `task-update` và `ask`);
  - `Skill` `orchestration`.

  Mọi thứ khác (Grep, Glob, `Read` file khác, shell khác, skill khác) thì xóa file verdict, chấm lại batch bằng worker mới và ghi vào `eval/results.md` (spec 9). Không lấy được transcript (nguồn `auto` chỉ trả output terminal, không liệt kê tool) thì không kiểm được, và coi như vi phạm: chấm lại bằng worker mới và ghi vào `eval/results.md`. Các file `eval/answers/*.verdicts-*.jsonl` đã commit (có `reason` trích chữ của đáp án) cũng nằm ngoài allow-list.
- [ ] Merge: `uv run python -m eval.judge_batches merge --pass correctness --answers <frozen> --dir <thư mục> --out eval/answers/<ngày>-frozen.verdicts-correctness.jsonl`. Merge lỗi (thiếu/thừa `unit_id`, mức ngoài tập, JSON hỏng, sha khác) thì chỉ chấm lại **các batch lỗi** bằng worker mới với cùng brief, ghi lý do vào `eval/results.md`, rồi merge lại (spec 8.4). Không chấm lại batch đã qua merge; không chọn lọc kết quả. Sha khác thì dừng: rubric hoặc brief đã bị sửa sau khi build, báo người dùng.
- [ ] Chấm lặp: `sample --pass correctness --seed 7 --n 20 --first <verdicts> --first-map .cache/judge/<ngày>-frozen/correctness/map.json --answers <frozen> --out-dir .cache/judge/<ngày>-frozen/correctness-repeat`; một worker Opus mới chấm (cùng allow-list); `merge` thư mục lặp ra `eval/answers/<ngày>-frozen.verdicts-correctness-repeat.jsonl`; `agreement --first ... --repeat ... --out eval/answers/<ngày>-frozen.verdicts-correctness-repeat.agreement.txt` in và ghi số cùng mức trên 20. Chỉ để báo cáo, không đổi số chính; Task 6a lấy k/20 từ file `.agreement.txt` này.
- [ ] Cách ly cho lượt khớp nguồn (spec 9): xóa `.cache/judge/<ngày>-frozen/correctness/batches/` và `correctness-repeat/batches/`, và chuyển `correctness/verdicts/` cùng `correctness-repeat/verdicts/` ra `.cache/judge-parked/<ngày>-frozen/` (các `reason` trong đó trích chữ của đáp án). Giữ `map.json`. Tạo lại batch cần `--out-dir` mới vì `build` từ chối thư mục có sẵn.
- [ ] Tính: `uv run python -m eval.answer_metrics --answers <frozen> --correctness <verdicts> --report eval/answers/<ngày>-frozen.report.txt`; đọc M4, M5 và danh sách câu `thieu`/`sai` (danh sách "mọi khẳng định `ung_ho`" chỉ có sau lượt khớp nguồn, giai đoạn 2).
- [ ] Commit: `git add` hai file verdicts đã merge cùng `.meta.json` của chúng, file `.agreement.txt` và báo cáo; message `data: record the gold-aware Opus verdicts of the frozen run`.

### Task 6a: Báo cáo giai đoạn 1 (tier Trung bình)

**Files:**
- Modify: `README.md`, `eval/results.md`
- Test: `tests/test_week5_docs.py`

**Interfaces:**
- Consumes: `eval/answers/<ngày>-frozen.report.txt` và `eval/answers/<ngày>-frozen.verdicts-correctness-repeat.agreement.txt` (nguồn số liệu duy nhất; không tự tính lại).
- Produces: mục `## Chất lượng câu trả lời` trong `README.md` (đặt trước `## Dữ liệu`) và mục `## Tuần 5: chất lượng câu trả lời` trong `eval/results.md`.

**Nội dung bắt buộc** (spec 6.7, 8.5; implementer viết, reviewer đối chiếu report):
- Bảng giai đoạn 1 với **M5 trên 102 ở dòng đầu**, kèm khoảng Clopper–Pearson; M4, M1, M1k, R-đúng, R-nhầm kèm tử số, mẫu số và khoảng. Các ô của giai đoạn 2 (M2, M3, M2-câu, context relevance của model chấm nếu có, P1) ghi "chưa đo".
- Câu tiêu đề của bảng: "Opus chấm so với đáp án; trích đúng Điều đo tự động".
- Hai lưu ý (spec 6.7): M1 đúng khi có ít nhất một nguồn thuộc Điều đáp án và giai đoạn 1 chưa đo nguồn có ủng hộ từng khẳng định không; bộ 127 câu cũng là bộ chọn cấu hình ở Tuần 4 nên số liệu có thể lạc quan, còn phép thử bỏ đáp án dùng câu mới.
- Số `invalid_answer` và `error`, số câu có `unsupported_articles`, độ ổn định chấm lặp (k/20), và luật mở reranker 5.6 (|F|, số câu có chunk Điều đúng ở hạng khác 1, kết luận mở hoặc vào backlog).
- `eval/results.md`: hash commit của bản spec đã duyệt (điểm khóa, xem "Điều kiện đầu và nhánh"), commit chạy 8.1.1 ("commit giai đoạn 1") và digest bộ câu, ngày, mọi câu chạy lại hay chấm lại kèm lý do (cả lần xóa dòng cuối bị cắt dở nếu có), mọi số ngoài pre-registration ghi là "thăm dò", và dòng ghi rằng cổng eval truy xuất không áp dụng vì Tuần 5 không đổi chunking, truy xuất, reranker hay prompt.

- [ ] **Step 1: Viết test** `tests/test_week5_docs.py`:
  - `test_docs_avoid_the_forbidden_verification_phrases`: `README.md` và `eval/results.md` không chứa `"đã xác minh"` hay `"chính xác 100"` (không phân biệt hoa thường);
  - `test_readme_answer_table_leads_with_m5_and_names_both_caveats`: mục "Chất lượng câu trả lời" có `M5` trước `M4`, chứa "Opus chấm so với đáp án", "chưa đo" và cụm "lạc quan".
- [ ] **Step 2:** Chạy `uv run pytest tests/test_week5_docs.py -q`, thấy thất bại.
- [ ] **Step 3:** Viết hai mục theo "Nội dung bắt buộc", mọi số lấy từ file report.
- [ ] **Step 4:** Chạy test, rồi `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.
- [ ] **Step 5: Review (Opus, từng task).** Reviewer đối chiếu từng số trong README và `eval/results.md` với report và file `.agreement.txt`, và kiểm không có cụm bị cấm.

- [ ] **Step 6: Commit**

  ```bash
  git status --short
  git add README.md eval/results.md tests/test_week5_docs.py
  git commit -m "docs: report the phase 1 answer-quality results"
  ```

- [ ] **Step 7: Review cuối giai đoạn 1 (Opus, effort high, worker mới).** Toàn branch `week5-eval` so với `week5-and-demo-specs`: đối chiếu số trong README với report, đối chiếu từng định nghĩa với spec mục 5, 6.7, và kiểm file đã đổi chỉ nằm trong danh sách. Có blocker thì sửa rồi review lại; hết thì chờ người dùng xác nhận trước khi push hay mở PR.

---

# Giai đoạn 2: khớp nguồn và phép thử bỏ đáp án

### Cổng giai đoạn 2 (người điều phối, chạy trước Task 3)

Điều kiện của spec 8.5 phải đạt ở commit chạy 8.1.2 và 8.1.3, kèm cả việc hai lần chạy đó cùng một phiên và một commit. `run_answers --phase1-meta` kiểm ba điều kiện tự động; người điều phối kiểm tay thêm một lần để thấy lý do nếu không đạt.

- [ ] `git diff --stat <commit giai đoạn 1> -- app/rag app/core ingestion data/processed` rỗng. `<commit giai đoạn 1>` là `commit` trong `eval/answers/<ngày>-frozen.meta.json`.
- [ ] Không gói nào trong `uv.lock` ở commit đó bị đổi phiên bản hay xóa (gói thêm mới thì được); `run_answers` in danh sách hồi quy nếu có.
- [ ] Qdrant vẫn là instance của checkout chính (stack compose của demo dùng volume riêng, demo spec 3.1), cùng collection và 676 point.
- [ ] Không đạt điều kiện nào thì mọi kết quả giai đoạn 2 ghi là "thăm dò" và không dùng để tuyên bố (spec 8.5). Báo người dùng trước khi tiếp tục.

### Task 3: Soạn `eval/questions_probe.jsonl` (tier Trung bình, giai đoạn 2)

**Files:**
- Create: `eval/questions_probe.jsonl`
- Test: `tests/test_probe_questions.py`

**Interfaces:**
- Consumes: `eval.questions.load_questions`, `check_gold_ids`, `eval.questions.Question`; `app.rag.article_refs.article_refs(text) -> set[int]` (hàm thuần, không gọi Qdrant); fixture `all_chunks`.
- Produces: 30 dòng đúng schema của `eval/questions.jsonl`: id `q201`–`q230`, 15 cặp `p51`–`p65` (mỗi cặp một `direct` và một `paraphrase` cùng `gold_ids`), mỗi cặp một Điều khác nhau và không Điều nào thuộc `gold_articles` của bộ đóng băng.

**Luật soạn** (spec 7.1; worker soạn không chạy `search`, `ask`, `retrieve`):
- Với mỗi Điều, tìm bằng `lookup.py --grep` các từ khóa chính của đáp án, đọc đầy đủ các Điều tìm thấy, và chỉ giữ câu mà không Điều nào khác trả lời được. Câu có chồng lấn thì thay câu khác.
- Câu hỏi không nêu số Điều (để promotion không kích hoạt).
- Không chép và không diễn đạt lại câu nào của bộ đóng băng. Câu direct hỏi trực tiếp bằng thuật ngữ của luật; câu paraphrase hỏi đời thường cùng đáp án.
- Mỗi `note` có đúng mẫu `Từ khóa: <k1>, <k2>; không Điều nào khác trả lời được câu này.`

- [ ] **Step 1: Viết test thất bại** trong `tests/test_probe_questions.py`:
  - `test_probe_file_loads_with_the_standard_loader`: `load_questions` không lỗi; đúng 30 câu; id là `q201`–`q230` đúng thứ tự; pair id `p51`–`p65`.
  - `test_probe_gold_ids_exist_and_follow_corpus_order`: `check_gold_ids(questions, all_chunks) == []`.
  - `test_probe_pairs_cover_fifteen_distinct_articles_outside_the_frozen_set`: 15 tập `gold_articles` của 15 cặp đôi một rời nhau, mỗi tập chỉ có một Điều và không giao với hợp `gold_articles` của `eval/questions.jsonl` (test chỉ đọc gold, không chạy truy xuất).
  - `test_probe_questions_name_no_article`: `article_refs(question.question) == set()` cho mọi câu.
  - `test_probe_does_not_repeat_a_frozen_question`: không câu nào bằng một câu của bộ đóng băng sau khi `casefold` và gộp khoảng trắng.
  - `test_probe_notes_record_the_overlap_check`: mọi `note` khớp `^Từ khóa: .+; không Điều nào khác trả lời được câu này\.$`.
- [ ] **Step 2:** Chạy `uv run pytest tests/test_probe_questions.py -q`, thấy thất bại (file chưa có).
- [ ] **Step 3:** Soạn file theo "Luật soạn". Ghi bằng `encoding="utf-8"`, `newline="\n"`, mỗi dòng `eval.questions.question_to_json`.
- [ ] **Step 4:** Chạy test, rồi `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.
- [ ] **Step 5: Người điều phối kiểm tay** (spec 7.1): mở `chunks.jsonl` bằng `lookup.py` kiểm từng số Điều, từng `gold_id` và từng `note`; đọc 30 câu một lượt xem có câu nào diễn đạt lại câu đóng băng không. Sau đó Review Opus từng task.
- [ ] **Step 6: Commit**, ghi digest vào `eval/results.md` ở Task 6b. Sau commit không sửa bộ câu nữa.

  ```bash
  git status --short
  git add eval/questions_probe.jsonl tests/test_probe_questions.py
  git commit -m "data: add the 30 gold-removed probe questions"
  ```

### Task 4b: Chạy đối chứng và probe, spec 8.1.2 và 8.1.3 (người điều phối, giai đoạn 2)

- [ ] Task 3 đã commit và qua review; cổng giai đoạn 2 đạt; `git status --short` rỗng; hai lần chạy dưới đây cùng một phiên và cùng một commit.
- [ ] Hỏi người dùng xác nhận **trước từng lần chạy** (30 request Gemini mỗi lần cộng thử lại).
- [ ] Đối chứng (8.1.2): `uv run python -m eval.run_answers --questions eval/questions_probe.jsonl --phase1-meta eval/answers/<ngày1>-frozen.meta.json --out eval/answers/<ngày>-control.jsonl`.
- [ ] Probe (8.1.3): `uv run python -m eval.run_answers --questions eval/questions_probe.jsonl --drop-gold-articles --phase1-meta eval/answers/<ngày1>-frozen.meta.json --control-meta eval/answers/<ngày>-control.meta.json --out eval/answers/<ngày>-probe.jsonl` (`--control-meta` ép cùng commit với lần đối chứng). Meta phải ghi `retrieve_k = 30` và `kept = 5`.
- [ ] Xử lý `error` và dừng giữa chừng như Task 4a. Câu probe dừng vì nêu số Điều là lỗi bộ câu của Task 3: báo, không tự sửa câu (bộ câu đã khóa).
- [ ] `git add` hai file `.jsonl`, hai file `.meta.json` rồi commit `data: record the Week 5 control and gold-removed probe runs`. Sau commit này `app/rag/`, `app/core/`, `ingestion/`, `data/processed/` mở băng (demo spec 3.1).

### Task 5b: Opus chấm khớp nguồn, spec 6.1–6.5 (người điều phối, giai đoạn 2)

- [ ] Kiểm không còn batch và verdict của lượt đáp án trong thư mục làm việc: `ls .cache/judge/*/correctness/batches .cache/judge/*/correctness/verdicts` không có gì (đã xóa và chuyển ra `.cache/judge-parked/` ở Task 5a). Nếu có, chuyển ra ngoài hoặc xóa.
- [ ] Bộ đóng băng: `build --pass support --answers eval/answers/<ngày1>-frozen.jsonl --out-dir .cache/judge/<ngày1>-frozen/support`. Probe: `build --pass support --answers eval/answers/<ngày>-probe.jsonl --questions eval/questions_probe.jsonl --out-dir .cache/judge/<ngày>-probe/support`. Lần chạy đối chứng không được chấm (spec 6.1).
- [ ] Mỗi batch (cả batch `claims-*` lẫn `relevance-*`) một worker Opus mới, cùng cách giao việc, cùng allow-list tool và cách đọc transcript (`orca orchestration worker-read --dispatch <id> --source transcript --full`, không có transcript thì chấm lại), xử lý merge lỗi như Task 5a, nhưng với brief `eval/judge_brief_support.md` và allow-list `Read` ba file đúng của lượt này; `eval/answers/*.verdicts-correctness*.jsonl` và `eval/questions*.jsonl` nằm ngoài allow-list. Tối đa 4 worker song song. Bộ probe chỉ có vài chục khẳng định nên số batch bị luật xung đột ép (`B = max(ceil(n/40), 6)` nếu có câu 6 khẳng định) và batch nhỏ hơn 30–50 của spec 11: ghi điều đó vào `eval/results.md` để không đọc nhầm thành lệch spec.
- [ ] Merge hai lượt ra `eval/answers/<ngày1>-frozen.verdicts-support.jsonl` và `eval/answers/<ngày>-probe.verdicts-support.jsonl` (mỗi file chứa cả verdict `claim` lẫn `relevance`).
- [ ] Chấm lặp: `sample --pass support --seed 5 --n 20 --first <verdicts> --first-map .cache/judge/<ngày1>-frozen/support/map.json ...` trên bộ đóng băng (khẳng định của câu in-scope), một worker mới, merge, `agreement --out eval/answers/<ngày1>-frozen.verdicts-support-repeat.agreement.txt`. Chỉ để báo cáo; Task 6b lấy k/20 từ file đó.
- [ ] Tính: `answer_metrics --answers <frozen> --correctness <...> --support <...>` (M2, M2-câu, M3, danh sách `thieu`/`sai` có mọi khẳng định `ung_ho`) và `answer_metrics --answers <probe> --questions eval/questions_probe.jsonl --control <control> --support <probe verdicts>` (P1 và bốn nhóm). Với nhóm `doc_lai`, người điều phối đọc lại từng câu (có thể Điều khác cũng trả lời được); kết quả đọc lại là ghi chú cho từng câu, P1 không đổi (spec 7.4).
- [ ] Commit các file verdict đã merge, meta, `.agreement.txt` và report: `data: record the source-support Opus verdicts`.

### Task 6b: Báo cáo giai đoạn 2 và file duyệt tay (tier Trung bình)

**Files:**
- Modify: `eval/judge_batches.py` (thêm lệnh `review-sheet`), `tests/test_judge_batches.py`, `README.md`, `eval/results.md`, `tests/test_week5_docs.py`

**Interfaces:**
- Consumes: `judge_batches.sample_keys`, `eval.answer_rows.load_verdicts`, `load_answers`, `chunks_by_id`.
- Produces: `review_sheet(verdict_rows, answers, questions, chunks_by_id, *, n=15, seed=15) -> str` (Markdown: mỗi mục có khẳng định, `label` và `context_text` của chunk được trích, mức Opus đã chấm, ô trống "Người duyệt: đồng ý / không đồng ý"); CLI `review-sheet --answers A --verdicts V --out PATH`.

- [ ] **Step 1: Viết test thất bại** trong `tests/test_judge_batches.py`:
  - `test_review_sheet_samples_fifteen_in_scope_claims_with_seed_15`: mẫu bằng `random.Random(15).sample(sorted(keys), 15)`;
  - `test_review_sheet_shows_the_claim_its_cited_chunks_and_the_level` và không có `gold_ids` hay nhóm câu;
  - `test_review_sheet_has_an_empty_agreement_box_per_item`.
- [ ] **Step 2:** Chạy, thấy thất bại. **Step 3:** Viết `review_sheet` và lệnh CLI; ghi `utf-8`, `newline="\n"`.
- [ ] **Step 4:** Mở rộng `tests/test_week5_docs.py`: README không còn ô "chưa đo" của giai đoạn 2 nếu đã đo (hoặc còn đúng theo trạng thái thật), và cụm về người duyệt khớp một trong hai câu của spec 6.6 ("người duyệt lại 15 khẳng định, khớp x/15" hoặc "chấm bằng model, chưa có người duyệt").
- [ ] **Step 5:** Cập nhật README và `eval/results.md`: ô M2, M2-câu, M3, context relevance, P1 với bốn nhóm và ghi chú từng câu `doc_lai`; digest `eval/questions_probe.jsonl`; mọi số chấm lặp k/20 của hai lượt (lấy từ hai file `.agreement.txt`); kết luận luật reranker 5.6 (mở thử nghiệm kèm yêu cầu spec riêng, hoặc vào backlog kèm số liệu); mục "chunk theo Điều" chuyển vào backlog; ghi cổng giai đoạn 2 đạt hay không (không đạt thì "thăm dò"). README ghi "model chấm được dặn không xem đáp án" cho lượt khớp nguồn và không dùng "đã xác minh".
- [ ] **Step 6:** Sinh file duyệt: `uv run python -m eval.judge_batches review-sheet --answers eval/answers/<ngày1>-frozen.jsonl --verdicts eval/answers/<ngày1>-frozen.verdicts-support.jsonl --out eval/answers/<ngày1>-frozen.review.md`. Đưa cho người dùng nếu họ muốn duyệt (khoảng 20 phút). Có duyệt thì README ghi "người duyệt lại 15 khẳng định, khớp x/15" và commit file đã điền; không thì ghi "chấm bằng model, chưa có người duyệt" và không commit file này.
- [ ] **Step 7:** Chạy `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`.
- [ ] **Step 8: Review (Opus, từng task).** Reviewer đối chiếu số trong README và `eval/results.md` với report và hai file `.agreement.txt`, kiểm `review_sheet` không lộ `gold_ids` hay nhóm câu, và kiểm không có cụm bị cấm.

- [ ] **Step 9: Commit**

  ```bash
  git status --short
  git add eval/judge_batches.py tests/test_judge_batches.py tests/test_week5_docs.py README.md eval/results.md
  git commit -m "docs: report the phase 2 answer-quality results and add the review sheet"
  ```

- [ ] **Step 10: Review cuối toàn branch (Opus, effort high, worker mới)** trước khi mở PR hoặc merge. Sau review, người điều phối (ngoại lệ duy nhất ngoài `eval/`, `tests/`, `README.md`) đánh dấu ba mục của Tuần 5 trong `KE_HOACH_RAG.md` đã làm (chấm câu trả lời, 25 câu ngoài phạm vi, phép thử bỏ đáp án; reranker và chunk theo Điều giữ nguyên chưa đánh dấu). Push và mở PR chỉ sau khi người dùng xác nhận.

---

## Self-review

**1. Spec coverage.**
- Mục tiêu 1 (chạy `ask` một lần): T1a, T4a. Mục tiêu 2 (chỉ số tự động, mục 5): T1b. Mục tiêu 3 (khớp nguồn, 6.1–6.5): T2, T5b. Mục tiêu 4 (so với đáp án, 6.7, M4/M5): T2, T5a. Mục tiêu 5 (probe, mục 7): T3, T4b, T1b (P1). Mục tiêu 6 (bảng README, mục Tuần 5): T6a, T6b.
- 8.1 meta: T1a (`build_meta`). 8.2 thử lại, lỗi dừng, cổng trước câu đầu, chạy tiếp: T1a. 8.3 file commit: T4a, T4b. 8.4 khóa và brief đăng ký trước: T1a (cổng file), T2 (sha ở `map.json`, `merge`), T5a/T5b (chấm lại chỉ khi merge lỗi). 8.5 hai giai đoạn, điều kiện giai đoạn 2, đóng băng: thứ tự của plan, cổng giai đoạn 2, `--phase1-meta`.
- Mục 9: cách ly theo cấu trúc, `merge`, cách ly theo quy trình (`worker-read`), test chặn rò rỉ theo trường: T2, T5a, T5b. 6.6 duyệt tay: T6b. 5.6 luật reranker: T1b (`RerankerGate`), T6a/T6b.

**2. Step scan.** Mỗi bước nêu tên hàm, file, giá trị của spec hoặc test kèm điều khẳng định. Thân hàm chỉ xuất hiện ở `split_into_batches`, vì luật chia (seed 29, khóa xung đột, batch ít đầy nhất) không suy ra được từ chữ ký và test.

**3. Type consistency.** `AnswerRow`, `VerdictRow`, `Kind`, `Pass`, `LEVELS_BY_KIND`, `load_answers`, `load_verdicts`, `sha256_file` định nghĩa ở T1a và dùng nguyên tên ở T1b, T2, T6b. `Ratio` định nghĩa ở T1b, T2 dùng cho `agreement`. `Unit.content` không có `unit_id`; `unit_id` thêm khi ghi batch. Tên nhóm batch (`claims`, `relevance`, `correctness`) khớp giữa `build_units`, tên file batch và `map.json`.

**4. Review Focus.** Năm dòng đều có test đặt tên ở task sở hữu: dòng 1 ở T1a, dòng 2 ở T1a, T1b, T2, dòng 3 ở T2, dòng 4 ở T2, dòng 5 ở T1b.

**5. Proportion.** Spec dài 372 dòng; plan gồm sáu task code/tài liệu và bốn checklist điều phối. Phần dài nhất là danh sách test của T1a và T2 (theo yêu cầu: T2 mang thiết kế, T1a mang ánh xạ lỗi và bằng chứng).
