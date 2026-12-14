# Luồng demo: API, giao diện Next.js, compose — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Một bản demo chạy trọn từ đầu đến cuối: API FastAPI (`POST /chat` trả SSE, `GET /articles/{number}`, `GET /health`), trang Next.js có thẻ trích dẫn bấm vào xem nguyên văn Điều, và `docker compose -f docker-compose.demo.yml up` dựng được cả ba service `api`, `qdrant`, `web`.

**Architecture:** `app/api/` là lớp mỏng bọc đúng ba lời gọi của lệnh `ask` (`prepare_query`, `retrieve`, `generate`) với cấu hình đã đo. Phần giới hạn (kích thước, IP, trần Gemini mỗi ngày, đồng thời) là các lớp thuần Python, test được không cần mạng. `/chat` chạy toàn bộ pipeline trong **một** luồng worker rồi đẩy sự kiện vào hàng đợi để generator SSE phát ra, nhờ đó slot đồng thời chỉ được trả khi luồng xong. `web/` đọc SSE bằng `fetch`, không dùng `EventSource`.

**Tech Stack:** Python 3.12, FastAPI, uvicorn, pydantic-settings, pytest + `TestClient` (httpx); Next.js 16.5.1, React 19.3.1, TypeScript 6.0.3, vitest; Docker Compose. Không thêm thư viện rate limit hay SSE.

**Spec:** `docs/superpowers/specs/2026-12-15-demo-slice-design.md` (đã duyệt; mọi luật nằm ở đó). Spec Tuần 5 mục 8.5 (`docs/superpowers/specs/2026-11-29-week5-answer-eval-design.md`) quy định phần đóng băng.

## Global Constraints

Mọi task đều chịu các ràng buộc này, giá trị chép nguyên văn từ spec.

- Repo **PUBLIC**. Khóa chỉ đọc từ môi trường (`LLM_API_KEY`); không xuất hiện trong trình duyệt, code `web/`, image, log hay phản hồi lỗi. Biến mới khai trong `.env.example` kèm mặc định.
- **Đóng băng** (spec 3.1): không sửa file nào trong `app/rag/`, `app/core/`, `ingestion/`, `eval/`, `data/`. Việc muốn làm ở đó ghi vào mục "Sau khi mở băng" cuối plan. Cấu hình mới nằm ở `ApiSettings(BaseSettings)` trong `app/api/`, `extra="ignore"`, đọc cùng `.env`.
- **Worker trong worktree không chạy** `uv run`, `uv sync`, `uv add`, `uv lock`, `pip`. Dùng venv của checkout chính ở chế độ chỉ đọc: `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q`, `E:/luyentaphe/portfolio/RAG/.venv/Scripts/ruff.exe check .`, `E:/luyentaphe/portfolio/RAG/.venv/Scripts/ruff.exe format --check .`. Mọi task Python chạy xong phải sạch cả ba lệnh. `npm` thì được chạy trong `web/`.
- Worktree không có `data/raw/` và `.env`. Bước cần khóa Gemini thật hoặc stack đang chạy là bước của **người điều phối**; khóa lấy từ `.env` của checkout chính (hoặc biến môi trường), không in, không `cat .env`, không `docker compose config`. Trong lúc worker demo chạy, không ai chạy `uv sync` hay `uv run` ở checkout chính trên một commit không có `default-groups` (ví dụ sau `git checkout main`): sync exact sẽ gỡ `fastapi`, `uvicorn` khỏi venv dùng chung.
- Test Python không gọi Gemini, Qdrant hay model embedding: dùng retriever/LLM client giả qua `create_app(...)` và `Pipeline(retrieve_fn, client)`. Test chạm dịch vụ thật mang marker có sẵn (`integration`, `llm`).
- Pipeline gọi đúng như `app/rag/ask.py:51-62` với **k = 5** cố định, dense, promotion số Điều (spec 5.1). Body của `/chat` cấm trường thừa.
- Lỗi trả ra ngoài không bao giờ dùng `str(error)`; log chỉ ghi `type(error).__name__` và `code`. Câu hỏi chỉ vào log khi `LOG_QUESTIONS=true` (mặc định `false`).
- Văn bản pháp lý hiển thị lấy từ dữ liệu (`articles.jsonl`, payload chunk), không lấy từ chữ do mô hình viết. `notice`, `disclaimer` import từ `app.rag.generate` (`VERIFICATION_NOTICE`, `DISCLAIMER`), không gõ lại.
- Mọi số Điều/Khoản và nội dung luật trong fixture, test phải mở `data/processed/chunks.jsonl` hoặc `articles.jsonl` để trích (skill `labour-code-lookup`). Fixture dùng trong plan đã đối chiếu: `45-2019-QH14:d35:k1` ("Quyền đơn phương chấm dứt hợp đồng lao động của người lao động"), `45-2019-QH14:d24:k1` ("Thử việc"), `45-2019-QH14:d1` (không có Khoản, "Phạm vi điều chỉnh"). Lấy `text` từ chunk qua fixture `contexts_for`, không gõ tay.
- Text tiếng Việt NFC; đọc/ghi file `encoding="utf-8"`; log ra stdout dùng JSON `ensure_ascii=True` để console cp1252 không lỗi. Code, tên, commit message bằng tiếng Anh. Trước mỗi commit chạy `git status --short`, chỉ `git add` file của task; không bao giờ `git add` `.env` hay `data/raw/`.
- Không đụng Qdrant ở `127.0.0.1:6333` và không để compose của demo publish cổng nào ngoài `127.0.0.1:8000` và `127.0.0.1:3000`. Stack demo nằm riêng trong `docker-compose.demo.yml` (đầu file `name: ragdemo`), mọi lệnh compose dùng `docker compose -f docker-compose.demo.yml ...` (không `-p`, không `COMPOSE_PROJECT_NAME`); `docker-compose.yml` của dev giữ nguyên service `qdrant` và hai cổng `127.0.0.1:6333`, `127.0.0.1:6334`, chỉ đổi dòng ghi chú cũ. Phần nghiệm thu chạy trong worktree riêng.
- Giá trị mặc định (spec 5): `MAX_BODY_BYTES=8192`, `MAX_QUESTION_CHARS=1000`, `MAX_CONCURRENT_CHATS=2`, `LLM_DAILY_CAP=300` (ngày UTC), `RATE_LIMIT_PER_MINUTE=5`, `RATE_LIMIT_PER_DAY=30`, `TRUSTED_PROXY_HOPS=0`, `CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000`, `LOG_QUESTIONS=false`, `API_DOCS=false`, `PORT=8000`.
- SSE: header `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`; khung `event: <tên>\ndata: <json, ensure_ascii=False>\n\n`; sự kiện `stage`, `result`, `error`; mỗi stream kết thúc bằng đúng một `result` hoặc một `error`.

## Review Focus

Các lớp đầu vào mà spec ngụ ý nhưng test hiển nhiên không phủ, theo thứ tự dễ gặp nhất. Mỗi dòng đã có test ở task chủ.

1. **Chạy compose lần đầu mà `.env` thiếu khóa (hoặc setting sai).** Mong đợi: container không crash, `/health` giữ 503, `/chat` trả 503 `not_ready` mà không trừ quota, log chỉ có tên setting. Test: Task 3 `test_initialise_reports_missing_key`; Task 4 `test_chat_is_503_not_ready_without_spending_quota`; Task 7 `test_main_with_invalid_settings_starts_the_api_without_download_or_index`, `test_main_with_invalid_api_settings_exits_1_with_names_only`.
2. **Người dùng đóng tab giữa chừng.** Mong đợi: slot đồng thời không bị rò, bộ đếm trần vẫn tính, log vẫn được ghi. Test: Task 4 `test_run_chat_releases_the_gate_only_after_the_worker_finishes`, `test_run_chat_survives_a_closed_event_loop`, `test_chat_releases_the_gate_when_the_body_is_never_read`.
3. **Body JSON hợp lệ nhưng không phải object, sai kiểu, hoặc lồng cực sâu.** Mong đợi: 422, không phải 500. Test: Task 4 `test_chat_rejects_malformed_bodies_with_422`.
4. **Truy xuất trả 0 chunk, hoặc ít hơn 5 khi đạt trần.** Mong đợi: `insufficient/no_contexts` không trừ trần; `search_only` liệt kê đúng số chunk có. Test: Task 4 `test_chat_without_contexts_does_not_spend_the_cap`, `test_search_only_with_fewer_than_five_contexts`.
5. **Khung SSE bị cắt giữa một ký tự UTF-8 nhiều byte** (chữ có dấu, emoji). Mong đợi: câu trả lời hiển thị nguyên vẹn. Test: Task 5 `test_reader_decodes_a_multibyte_character_split_across_chunks`.

## Cấu trúc file

Python (`app/api/`, mỗi file một trách nhiệm):
- `settings.py`: `ApiSettings`, `get_api_settings`, `API_ENV_NAMES`.
- `limits.py`: `client_key`, `IpRateLimiter`, `DailyCap`, `ConcurrencyGate` (thuần, không FastAPI).
- `request_log.py`: một dòng JSON mỗi request, và sự kiện khởi động.
- `sse.py`, `schemas.py`, `errors.py`, `articles.py`: hợp đồng phản hồi.
- `pipeline.py`, `startup.py`, `runtime.py`, `main.py`: nối pipeline, kiểm khởi động, ứng dụng. `chat.py`: route `/chat` và `run_chat`. `entrypoint.py`: lệnh khởi động container.

Web (`web/src/`): `lib/{types,sse,api}.ts`; `components/{Chat,ResultView,SourceCard,ArticleDialog}.tsx`; `lib/reducer.ts`; `app/{layout,page}.tsx`, `app/globals.css`.

Đóng gói: `docker/api.Dockerfile`, `web/Dockerfile`, `docker-compose.demo.yml` (mới), `docker-compose.yml` (chỉ sửa một dòng ghi chú), `.dockerignore`, `web/.dockerignore`, `docs/demo.md`.

## Quyết định mà spec để mở

**API:**
- `/chat` có thêm kiểm "chưa sẵn sàng" → 503 `not_ready` (`Retry-After: 30`), đặt sau các kiểm 413/422 và **trước** giới hạn IP, nên không trừ quota.
- Mã lỗi trước stream là JSON `{"code", "message"}`; `code` ∈ `body_too_large`, `question_too_long`, `invalid_question`, `invalid_request`, `rate_limited`, `busy`, `not_ready`, `not_found`. Lỗi validate của pydantic/FastAPI bị thay bằng `invalid_request` để không phản chiếu input.
- Giới hạn IP tách `check` (chỉ đọc) và `record` (trừ quota) để yêu cầu bị 503 không mất quota. `Retry-After` của 503 do semaphore là 5 giây. CORS cho phép đọc header `Retry-After` (`expose_headers`).
- `result` mang thêm `checked_at` (ngày dữ liệu, lấy từ `articles.jsonl`) và `message: str | None` (thông báo hết quota, chỉ có khi `status == "search_only"`, `reason == "daily_cap"`); giao diện hiển thị `message` do API gửi.
- `/chat` trả 503 `not_ready` trước giới hạn IP, nên yêu cầu bị từ chối vì chưa sẵn sàng không trừ quota.
- `/health` kiểm thêm số điểm của collection bằng số dòng `chunks.jsonl` (676), nên dù entrypoint không lập chỉ mục lại, `/health` vẫn 503 khi collection lệch (spec 7, nhánh "số điểm khác").
- Danh sách kiểm khởi động có thêm `qdrant_collection == "labor_law_vn"` (mặc định của `Settings`).
- Câu "index dựng lại bằng CPU; cùng code, model và k" nằm ở `docs/demo.md` (spec 7 đã ghi vậy); README không sửa ở luồng này.

**Web:**
- Next.js **16.5.1** (`npm view next version`, 15/12/2026), `output: "standalone"`; React 19.3.1; TypeScript **6.0.3** (không dùng 7.x vì `eslint-config-next@16.5.1` yêu cầu `typescript <6.1.0`); ESLint 9.39.5 (không dùng 10.x: các plugin của `eslint-config-next` chưa hứa hỗ trợ). Test: vitest 5.1.2 + jsdom + Testing Library. Style: một file `globals.css`, không Tailwind.

**uv và Docker:**
- Đồng bộ bằng `[tool.uv] default-groups = ["dev", "api"]` trong `pyproject.toml` (xem Task 0 để biết lý do). Image `api` dùng `uv export --frozen --no-dev --group api --no-hashes`.
- Test chạy thật nhắm vào API đang chạy (`DEMO_API_URL`), không tự load model và không chạm Qdrant của checkout chính.
- Compose của demo cố định cổng container 8000 (`environment: PORT: "8000"` ghi đè `.env`) để khớp `127.0.0.1:8000:8000` của spec; `PORT` trong `.env` chỉ có tác dụng khi chạy API ngoài compose.
- Test cấu trúc compose dùng `yaml.safe_load` (PyYAML 6.0.3 có sẵn trong venv qua `huggingface-hub` và `transformers`, không thêm dependency).
- README không sửa ở luồng này (tránh xung đột với bảng Tuần 5); người điều phối thêm liên kết README tới `docs/demo.md` khi merge.

---

### Task 0: Dependency và nhánh `demo-slice` (người điều phối, checkout chính)

**Files:**
- Modify: `pyproject.toml`, `uv.lock`

Chạy trên `week5-and-demo-specs` trong checkout chính, **trước** lần chạy 8.1.1 của Tuần 5 và trước khi giao việc cho worker demo. Không có test; điều kiện xong là các dòng kiểm bên dưới.

**Quyết định sync.** `uv sync --help` cho thấy `--group <GROUP>`, `--all-groups` và `--inexact`; `uv sync` mặc định **exact**, tức gỡ package không thuộc nhóm được chọn. Nếu chỉ chạy một lần `uv sync --group api`, lần `uv sync` trần kế tiếp (hoặc lệnh của Tuần 5) sẽ gỡ `fastapi` và `uvicorn` khỏi venv mà worker demo đang dùng. `--all-groups` cũng chỉ có hiệu lực một lần. Chọn `default-groups = ["dev", "api"]` vì nó nằm trong repo, mọi `uv sync`/`uv run`/`uv export` đều giữ nhóm `api`, và không đổi `uv.lock`. Image dùng `--no-dev --group api` nên vẫn tách được `pytest`, `ruff` khỏi runtime.

- [ ] **Step 1:** Hai spec và các plan đã được commit; `git status --short` chỉ còn các file ngoài luồng này (ví dụ `docs/research/2026-11-26-rag-source-credibility.md`), không có file `.py`, `.toml` hay `uv.lock` đang sửa dở; `git branch --show-current` in `week5-and-demo-specs`; Tuần 5 chưa chạy 8.1.1.
- [ ] **Step 2:** `uv add --no-sync --group api fastapi uvicorn`, rồi `uv add --no-sync --dev httpx` (`httpx 0.28.1` đã có sẵn trong lock như phụ thuộc gián tiếp, nên bước này gần như chỉ thêm khai báo).
- [ ] **Step 3:** thêm vào `pyproject.toml`, phía trên `[tool.uv.sources]`:
  ```toml
  [tool.uv]
  default-groups = ["dev", "api"]
  ```
- [ ] **Step 4:** `uv lock --check` thoát mã 0.
- [ ] **Step 5:** Kiểm `uv.lock` chỉ thêm gói. Chạy từ gốc repo:
  ```bash
  git show HEAD:uv.lock > old.lock
  python -I - <<'EOF'
  import tomllib
  def pkgs(path):
      with open(path, "rb") as f:
          return {(p["name"], p["version"]) for p in tomllib.load(f)["package"]}
  old, new = pkgs("old.lock"), pkgs("uv.lock")
  assert old <= new, f"removed or changed: {sorted(old - new)}"
  print("added:", sorted(name for name, _ in new - old))
  EOF
  ```
  Mong đợi: không `AssertionError`; danh sách thêm gồm `fastapi`, `starlette`, `uvicorn`, `click` và vài gói nhỏ. Xóa `old.lock` sau đó. Phép kiểm tập con này là điều kiện duy nhất; không cần đọc `git diff uv.lock` bằng mắt.
- [ ] **Step 6:** `uv sync --dry-run` chỉ liệt kê việc **cài thêm**; có dòng gỡ gói nào thì dừng và hỏi người dùng. Rồi `uv sync --locked`.
- [ ] **Step 7:** `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -c "import fastapi, uvicorn, httpx, starlette; print(fastapi.__version__)"` in số phiên bản; `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q` vẫn xanh như trước (ghi số test pass làm mốc).
- [ ] **Step 8:** `git status --short`, rồi `git add pyproject.toml uv.lock` và commit `chore: add the api dependency group and httpx for the demo slice`. Ghi `BASE_SHA=$(git rev-parse HEAD)`; Tuần 5 rẽ nhánh từ `BASE_SHA`.
- [ ] **Step 9:** Tạo worktree riêng và nhánh `demo-slice` từ `BASE_SHA` (worker Orca `--worktree new-child --name demo-slice`); `git -C <worktree> log -1 --format=%H` phải bằng `BASE_SHA`, và `app/api/`, `web/` chỉ có `.gitkeep`.

---

### Task 1: Cấu hình, giới hạn và log (tier Trung bình)

**Files:**
- Create: `app/api/__init__.py` (rỗng), `app/api/settings.py`, `app/api/limits.py`, `app/api/request_log.py`
- Delete: `app/api/.gitkeep`
- Modify: `.env.example`, `tests/conftest.py`
- Test: `tests/test_api_settings.py`, `tests/test_api_limits.py`, `tests/test_api_request_log.py`

**Interfaces:**
- Consumes: `app.core.config.REPO_ROOT`.
- Produces:
  - `class ApiSettings(BaseSettings)` với các field (tên field viết thường = tên biến môi trường): `max_body_bytes: int = 8192` (ge 1), `max_question_chars: int = 1000` (ge 1), `llm_daily_cap: int = 300` (ge 0), `rate_limit_per_minute: int = 5` (ge 1), `rate_limit_per_day: int = 30` (ge 1), `max_concurrent_chats: int = 2` (ge 1), `trusted_proxy_hops: int = 0` (ge 0), `cors_origins: list[str]` (mặc định hai origin localhost; nhận chuỗi phân cách dấu phẩy, bỏ khoảng trắng và phần tử rỗng; từ chối `"*"`), `log_questions: bool = False`, `api_docs: bool = False`, `port: int = 8000` (1–65535). `model_config`: `env_file=REPO_ROOT / ".env"`, `env_file_encoding="utf-8"`, `extra="ignore"`.
  - `get_api_settings() -> ApiSettings` (`lru_cache`); `API_ENV_NAMES: tuple[str, ...]` = tên field viết hoa.
  - `limits.py`:
    - `CHAT_RETRY_AFTER_SECONDS = 5`, `NOT_READY_RETRY_AFTER_SECONDS = 30`
    - `client_key(socket_host: str | None, forwarded_for: str | None, trusted_proxy_hops: int) -> str`
    - `seconds_until_utc_midnight(now: float) -> int` (≥ 1)
    - `IpRateLimiter(per_minute: int, per_day: int, clock: Callable[[], float] = time.time)` có `check(key: str) -> int | None` (giây cho `Retry-After`, `None` nếu được phép; **không** tính), `record(key: str) -> None`, `tracked_keys() -> int`
    - `DailyCap(cap: int, clock=time.time)` có `reserve() -> bool` (atomic dưới `threading.Lock`, không bao giờ hoàn), `used_today() -> int`, `seconds_until_reset() -> int`
    - `ConcurrencyGate(limit: int)` có `try_acquire() -> bool` (không chặn), `release() -> None` (ném `ValueError` nếu chưa giữ), `in_use: int`
  - `request_log.py`:
    - `@dataclass RequestRecord`: `http_status: int`, `code: str | None`, `error_type: str | None`, `status: str | None`, `question_chars: int`, `chunk_ids: list[str]`, `embed_and_search_ms: int | None`, `llm_ms: int | None`, `total_ms: int`, `question: str | None = None`
    - `emit_json(fields: Mapping[str, Any], stream: TextIO | None = None) -> None`: một dòng JSON `ensure_ascii=True`, flush, `stream` mặc định là `sys.stdout` tại thời điểm gọi
    - `emit_request(record: RequestRecord, *, include_question: bool, stream: TextIO | None = None) -> None`: thêm `event: "request"` và `ts` (ISO 8601 UTC kết thúc `Z`); khóa `question` chỉ xuất hiện khi `include_question` và `record.question` không `None`.

- [ ] **Step 1: Kiểm môi trường.** Chạy `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -c "import fastapi, uvicorn, httpx; print('ok')"` in `ok`; `git branch --show-current` in `demo-slice`.
- [ ] **Step 2: Viết test thất bại.**
  - `tests/test_api_settings.py`:
    - `test_defaults_match_the_spec` (cả 11 giá trị ở Global Constraints);
    - `test_environment_overrides_defaults`;
    - `test_cors_origins_split_on_commas_and_strip`: `"https://a.vercel.app, http://localhost:3000 ,,"` → hai origin;
    - `test_cors_origins_reject_wildcard`;
    - `test_extra_variables_are_ignored`: `ApiSettings(_env_file=<tmp>)` với file chứa `LLM_API_KEY=x` và `QDRANT_URL=y` không lỗi;
    - `test_invalid_values_are_rejected` (`MAX_BODY_BYTES=0`, `RATE_LIMIT_PER_MINUTE=0`, `PORT=70000`, `TRUSTED_PROXY_HOPS=-1`);
    - `test_env_example_declares_every_api_variable`: `ApiSettings(_env_file=REPO_ROOT / ".env.example") == ApiSettings(_env_file=None)`, và mỗi tên trong `API_ENV_NAMES` xuất hiện dạng `NAME=` ở dòng không chú thích của `.env.example`.
  - `tests/test_api_limits.py` (đồng hồ giả `t = [calendar.timegm((2026, 12, 15, 12, 0, 0))]`, tức 12:00 UTC, còn 43200 giây tới nửa đêm):
    - `client_key`: `test_client_key_ignores_forwarded_for_without_trusted_hops`; `test_client_key_takes_the_nth_element_from_the_right` (`"1.1.1.1, 2.2.2.2"`: hops 1 → `2.2.2.2`, hops 2 → `1.1.1.1`); `test_client_key_falls_back_to_the_socket_when_the_header_is_short` (hops 3, hai phần tử); `test_client_key_falls_back_on_an_invalid_element`; `test_client_key_groups_ipv6_by_slash_64` (hai địa chỉ cùng /64 cùng khóa, khác /64 khác khóa); `test_client_key_unmaps_ipv4_mapped_ipv6` (`::ffff:203.0.113.9` → `203.0.113.9`); `test_client_key_without_a_socket_host_is_unknown`.
    - `IpRateLimiter`: `test_check_never_blocks_without_record`; `test_blocks_the_sixth_request_in_a_minute_with_retry_after` (1 ≤ giá trị ≤ 60, rồi sau 61 giây lại được phép); `test_blocks_the_thirty_first_request_in_a_day_until_utc_midnight` (ghi 30 yêu cầu cách nhau 61 giây; yêu cầu 31 nhận đúng `43200 - 1830`); `test_day_counter_resets_at_utc_midnight`; `test_day_limit_wins_when_both_are_exceeded`; `test_keys_are_independent`; `test_idle_keys_are_swept_after_a_day` (`tracked_keys()` về 0 sau khi một khóa khác gọi `check` ở 25 giờ sau).
    - `DailyCap`: `test_reserve_stops_at_the_cap_and_never_refunds`; `test_cap_resets_at_utc_midnight`; `test_cap_is_atomic_under_threads` (50 luồng, cap 10, đúng 10 `True`); `test_cap_zero_always_refuses`.
    - `ConcurrencyGate`: `test_gate_limits_and_releases`; `test_release_without_acquire_raises`.
  - `tests/test_api_request_log.py` (dùng `io.StringIO`): `test_emit_request_is_one_json_line`; `test_question_is_absent_by_default` (cả khóa lẫn chuỗi câu hỏi không có trong dòng); `test_question_is_included_when_enabled` (`json.loads(line)["question"]` bằng câu gốc có dấu, dù dòng chỉ ASCII); `test_ts_is_utc_iso`; `test_emit_json_defaults_to_the_current_stdout` (dùng `capsys`).
- [ ] **Step 3: Chạy để thấy FAIL.** `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_settings.py tests/test_api_limits.py tests/test_api_request_log.py -q` → lỗi `ModuleNotFoundError: app.api.settings`.
- [ ] **Step 4: Cài đặt** theo Interfaces. Hướng chọn khi chữ ký chưa quyết: `cors_origins` dùng `Annotated[list[str], NoDecode]` cộng `field_validator(mode="before")` để nhận chuỗi phẩy (pydantic-settings mặc định đòi JSON). `IpRateLimiter` giữ `deque[float]` mỗi khóa; phút = trượt 60 giây, ngày = số mốc từ 00:00 UTC hiện tại; `check` quét khóa hết hạn (cũ hơn 86400 giây) tối đa mỗi 60 giây. `ConcurrencyGate`, `DailyCap` dùng `threading.Lock`. Phần gom khóa IP là thuật toán test chưa quyết định hết, nên viết đúng như sau:
  ```python
  def _address_key(raw: str) -> str | None:
      try:
          address = ipaddress.ip_address(raw.strip())
      except ValueError:
          return None
      if isinstance(address, ipaddress.IPv6Address):
          if address.ipv4_mapped is not None:
              return str(address.ipv4_mapped)
          return str(ipaddress.ip_network(f"{address}/64", strict=False))
      return str(address)
  ```
  `client_key`: khi `trusted_proxy_hops > 0` và header đủ phần tử thì lấy phần tử thứ N từ phải sang (`split(",")`, strip); qua `_address_key`; không hợp lệ hoặc thiếu thì dùng `socket_host` qua `_address_key`; còn không thì `socket_host` nguyên văn (TestClient dùng `"testclient"`), và `"unknown"` khi `socket_host is None`.
  Thêm vào `tests/conftest.py`: trong `isolated_settings_environment`, xóa thêm mọi tên trong `API_ENV_NAMES`, `monkeypatch.setitem(ApiSettings.model_config, "env_file", None)` và `get_api_settings.cache_clear()` (trước và sau `yield`). Thêm khối 11 biến vào `.env.example` (mặc định như Global Constraints, chú thích một dòng). Xóa `app/api/.gitkeep`.
- [ ] **Step 5: Chạy để PASS.** Ba lệnh ở Step 3 pass; `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q` toàn bộ xanh; `E:/luyentaphe/portfolio/RAG/.venv/Scripts/ruff.exe check .` và `E:/luyentaphe/portfolio/RAG/.venv/Scripts/ruff.exe format --check .` sạch.
- [ ] **Step 6: Commit.** `git status --short`; `git add app/api tests/test_api_settings.py tests/test_api_limits.py tests/test_api_request_log.py tests/conftest.py .env.example`; commit `feat: add API settings, request limits and request log`.

---

### Task 2: Hợp đồng phản hồi (tier Trung bình)

**Files:**
- Create: `app/api/sse.py`, `app/api/schemas.py`, `app/api/errors.py`, `app/api/articles.py`
- Test: `tests/test_api_sse.py`, `tests/test_api_schemas.py`, `tests/test_api_errors.py`, `tests/test_api_articles.py`

**Interfaces:**
- Consumes: `app.rag.generate` (`GenerationResult`, `Claim`, `VERIFICATION_NOTICE`, `DISCLAIMER`, `source_label`), `app.rag.retriever.RetrievedChunk`, và các lỗi của pipeline (`InvalidCollectionDataError`, `CollectionNotIndexedError`, `QdrantUnavailableError`, `EmbeddingModelUnavailableError`, `UnexpectedResponse`, `LLMRateLimitError`, `LLMError`, `AnswerValidationError`, `GenerationInputError`).
- Produces:
  - `SSE_MEDIA_TYPE = "text/event-stream; charset=utf-8"`, `SSE_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}`, `format_event(name: str, data: Mapping[str, Any]) -> str`.
  - `ChatRequest(BaseModel)`: `extra="forbid"`, `question: StrictStr`. `SourcePayload`: `source_id, chunk_id, label, article_title, text: str`, `article: int`. `ResultPayload`: `status: Literal["answered","insufficient","search_only"]`, `reason: Literal["no_contexts","model_insufficient","daily_cap"] | None`, `claims: list[Claim]`, `sources: list[SourcePayload]`, `unsupported_articles: list[int]`, `notice: str`, `disclaimer: str`, `checked_at: str`, `message: str | None` (`None` trừ `search_only`). `SEARCH_ONLY_MESSAGE: str` (một câu tiếng Việt cố định: hôm nay đã hết lượt trả lời bằng AI, dưới đây là các đoạn luật liên quan). `build_result(result: GenerationResult, *, checked_at: str) -> ResultPayload` (`article` lấy từ `result.retrieved` theo `chunk_id`; bỏ `score` và `retrieved`). `build_search_only(contexts: Sequence[RetrievedChunk], *, checked_at: str) -> ResultPayload` (`source_id` `S1`… theo thứ tự truy xuất, `label` từ `source_label`, `text` là `chunk.text`, `claims=[]`, `reason="daily_cap"`).
  - `ErrorCode = Literal["search_unavailable","llm_busy","llm_unavailable","invalid_answer","internal"]`; `classify_error(error: BaseException) -> ErrorCode` theo bảng spec 5.1 (`LLMRateLimitError` kiểm trước `LLMError`); `ERROR_MESSAGES: dict[ErrorCode, str]`; `error_payload(code: ErrorCode) -> dict[str, str]` (`{"code", "message"}`). `HttpErrorCode = Literal["body_too_large","question_too_long","invalid_question","invalid_request","rate_limited","busy","not_ready","not_found"]`; `http_error_body(code: HttpErrorCode) -> dict[str, str]`.
  - `ARTICLES_PATH = REPO_ROOT / "data" / "processed" / "articles.jsonl"`; `ArticleRecord(BaseModel)`: `article: int`, `article_title: str`, `chapter: str`, `chapter_title: str`, `section: int | None`, `section_title: str | None`, `text: str`, `checked_at: str`, `doc_no: str`, `source_no: str` (các khóa còn lại bị bỏ); `load_articles(path: Path = ARTICLES_PATH) -> dict[int, ArticleRecord]`; `latest_checked_at(articles: Mapping[int, ArticleRecord]) -> str`.

- [ ] **Step 1: Viết test thất bại.**
  - `test_api_sse.py`: `test_format_event_framing` (`"event: stage\ndata: {...}\n\n"` đúng từng ký tự); `test_format_event_keeps_vietnamese_unescaped`; `test_format_event_data_stays_on_one_line` (giá trị chứa `"\n"`, `"\r"`, `"\u2028"`: phần sau `data: ` không có ký tự xuống dòng, `json.loads` khôi phục đúng chuỗi).
  - `test_api_schemas.py` (dựng `GenerationResult` thật bằng `generate(...)` với `contexts_for(["45-2019-QH14:d35:k1", "45-2019-QH14:d24:k1"])` và `make_fake_llm_client`): `test_build_result_takes_article_from_retrieved` (claim trích `S2` → `sources[0].article == 24`, `label == "Điều 24, khoản 1"`, `article_title == "Thử việc"`, `text == chunk.text`); `test_build_result_drops_scores_and_retrieved` (khóa của `model_dump()` đúng tập 9 khóa); `test_build_result_keeps_unsupported_articles_notice_and_disclaimer` (claim chứa "Điều 200" → `unsupported_articles == [200]`; `notice is VERIFICATION_NOTICE`); `test_build_result_insufficient_has_no_sources`; `test_build_result_no_contexts` (`generate("q", [], client)` → `reason == "no_contexts"`, `client.calls == 0`); `test_build_search_only_lists_every_context_in_order` (3 chunk, `reason == "daily_cap"`, `message == SEARCH_ONLY_MESSAGE`, `claims == []`, nhãn bằng `source_label`); `test_message_is_none_unless_search_only` (answered, insufficient, no_contexts đều `message is None`); `test_chat_request_forbids_extra_and_non_string` (`k`, `question: 5`, `question: None` đều `ValidationError`).
  - `test_api_errors.py`: `test_classify_error_follows_the_spec_table` (parametrize mọi dòng của bảng; `UnexpectedResponse` dựng giống `tests/test_ask.py`; `LLMRateLimitError` → `llm_busy`, `LLMAuthError` → `llm_unavailable`, `GenerationInputError` và `RuntimeError` → `internal`); `test_error_messages_leak_nothing` (mỗi message không rỗng, NFC, không chứa `http`, `LLM_`, `Qdrant`, `Gemini`, `API`); `test_error_payload_ignores_the_exception_text` (exception chứa `FAKE_KEY` và `http://leak.invalid:6333` không ảnh hưởng gì vì `classify_error` chỉ trả mã); `test_http_error_body_covers_every_code`.
  - `test_api_articles.py`: `test_load_articles_reads_all_220` (`sorted(keys) == list(range(1, 221))`); `test_article_text_is_verbatim` (với Điều 35, `text` bằng dòng `text` của `articles.jsonl` đọc độc lập bằng `json`; dòng đầu là `f"Điều {n}. {title}"`); `test_article_keeps_only_the_public_fields` (`set(model_dump())` đúng 10 khóa); `test_latest_checked_at` (`"2026-11-13"`, đọc từ dữ liệu); `test_load_articles_rejects_a_gap` (file tạm thiếu Điều 2).
- [ ] **Step 2: Chạy để thấy FAIL** (`E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_sse.py tests/test_api_schemas.py tests/test_api_errors.py tests/test_api_articles.py -q`) → `ModuleNotFoundError`.
- [ ] **Step 3: Cài đặt** theo Interfaces. Thông báo tiếng Việt chung chung do người xây quyết, miễn qua `test_error_messages_leak_nothing`. `load_articles` đọc `encoding="utf-8"`, kiểm khóa là dãy liền 1..220 và ném `ValueError` có đường dẫn khi hở.
- [ ] **Step 4: Chạy để PASS** cả bốn file; `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q`; `ruff check .` và `ruff format --check .` (đường dẫn đầy đủ như Global Constraints).
- [ ] **Step 5: Commit.** `git add app/api/sse.py app/api/schemas.py app/api/errors.py app/api/articles.py tests/test_api_sse.py tests/test_api_schemas.py tests/test_api_errors.py tests/test_api_articles.py`; commit `feat: add the API response contract`.

---

### Task 3: Khởi động, `/health`, `/articles`, CORS (tier Trung bình)

**Files:**
- Create: `app/api/pipeline.py`, `app/api/startup.py`, `app/api/runtime.py`, `app/api/main.py`, `tests/api_support.py`
- Test: `tests/test_api_startup.py`, `tests/test_api_app.py`

**Interfaces:**
- Consumes: Task 1 (`ApiSettings`, `get_api_settings`, `IpRateLimiter`, `DailyCap`, `ConcurrencyGate`, `emit_json`), Task 2 (`load_articles`, `latest_checked_at`, `ARTICLES_PATH`, `http_error_body`), `app.core.config.Settings/get_settings`, `app.rag.llm.build_llm_client/LLMClient`, `app.rag.retriever.retrieve/default_retriever/RetrievedChunk`, `app.rag.ask.settings_error_line`, `app.rag.generate.generate`.
- Produces:
  - `pipeline.py`: `CHAT_K = 5`; `class Pipeline` với `__init__(self, retrieve_fn: Callable[[str, int], list[RetrievedChunk]], client: LLMClient)`, `retrieve(self, query: str, k: int = CHAT_K) -> list[RetrievedChunk]`, `generate(self, query: str, contexts: Sequence[RetrievedChunk]) -> GenerationResult` (gọi `app.rag.generate.generate(query, contexts, client)`).
  - `startup.py`: `WARMUP_QUESTION = "Thời giờ làm việc bình thường tối đa trong một tuần là bao nhiêu?"`; `EXPECTED_SETTINGS: dict[str, object] = {"retrieval_mode": "dense", "article_promotion": True, "embedding_model": "BAAI/bge-m3", "llm_provider": "gemini", "llm_model": "gemini-3.5-flash-lite", "qdrant_collection": "labor_law_vn"}`; `@dataclass(frozen=True) StartupResult(ready: bool, pipeline: Pipeline | None, problems: tuple[str, ...])`; `expected_points_from_file() -> int` (số dòng không rỗng của `chunks.jsonl`); `default_point_count() -> int` (đếm `exact=True` trên `default_retriever().client`, collection `default_retriever().collection`); `initialise(*, settings_fn=get_settings, build_client=build_llm_client, retrieve_fn=retrieve, count_points_fn=default_point_count, expected_points: int | None = None) -> StartupResult`. Thứ tự: settings → từng setting trong `EXPECTED_SETTINGS` → `build_client` → số điểm → warm-up (`pipeline.retrieve(WARMUP_QUESTION, CHAT_K)`); dừng ở bước đầu có vấn đề. Tên vấn đề: `settings`, tên field sai, `llm_client`, `index_points` (cả khi đếm điểm ném lỗi), `warm_up`. Không bao giờ chứa giá trị hay chuỗi exception.
  - `runtime.py`: `@dataclass Runtime` (`settings: ApiSettings`, `articles: dict[int, ArticleRecord]`, `checked_at: str`, `limiter: IpRateLimiter`, `daily_cap: DailyCap`, `gate: ConcurrencyGate`, `startup: StartupResult | None`, `background: set[asyncio.Task]`); `get_runtime(request: Request) -> Runtime` trả `request.app.state.runtime`. `create_app` dựng `Runtime` ngay khi gọi (với `startup=None` cho tới khi luồng nền xong) và gán vào `app.state.runtime`, nên test lấy `app.state.runtime.gate`, `.limiter`, `.daily_cap` trực tiếp.
  - `main.py`: `create_app(api_settings: ApiSettings | None = None, *, initialise_fn: Callable[[], StartupResult] = initialise, articles_path: Path = ARTICLES_PATH, clock: Callable[[], float] = time.time) -> FastAPI`; lệnh chạy thật là `uvicorn app.api.main:create_app --factory`.
  - `tests/api_support.py` (Task 4 dùng nguyên các tên này; chỉ được mở rộng, không đổi chữ ký): `FAKE_KEY = "fake-key-do-not-leak"`, `FAKE_URL = "http://leak.invalid:6333"`; `contexts(ids: Sequence[str]) -> list[RetrievedChunk]` (đọc `data/processed/chunks.jsonl`, điểm giả giảm dần như fixture `contexts_for`); `answered_reply(*sources: str) -> str` (JSON `{"status": "answered", "claims": [...]}` như `tests/test_ask.py`); `FakeRetrieve(result: list[RetrievedChunk] | Exception = [])` (ghi `calls: list[tuple[str, int]]`, trả `result` hoặc ném nó, có thể chặn bằng một `threading.Event` tùy chọn); `ready_startup(retrieve, client) -> StartupResult` (`ready=True`, `pipeline=Pipeline(retrieve, client)`, `problems=()`); `build_app(*, retrieve: FakeRetrieve | None = None, client: FakeLLMClient | None = None, startup: StartupResult | None = None, clock: Callable[[], float] = time.time, **api_overrides: object)` là một `@contextmanager` yield `(client: TestClient, app: FastAPI)`: `api_overrides` chuyển vào `ApiSettings(_env_file=None, **api_overrides)`; `startup=None` nghĩa là `ready_startup(retrieve, client)`; `TestClient(app, client=("203.0.113.9", 50000))` được vào bằng `with` để `lifespan` chạy, và chờ `/health` 200 trước khi yield, trừ khi `startup` truyền vào không sẵn sàng; `wait_ready(client, timeout=5.0)` (poll `/health`); `parse_sse(text: str) -> list[tuple[str, dict]]`. `FakeLLMClient` import từ `tests.conftest`.

Hành vi cần: `lifespan` khởi chạy `initialise_fn` trong một luồng nền (không chặn lúc mở cổng, để `/health` trả 503 trong lúc nạp model), lưu kết quả vào `runtime.startup`, rồi `emit_json({"event": "startup", "ready": ..., "problems": [...]})`. `initialise_fn` ném lỗi thì thành `StartupResult(False, None, ("startup_error",))`. `/health`: 200 `{"ready": true}` hoặc 503 `{"ready": false}`, không gì khác. `GET /articles/{number}`: `number: int`, ngoài 1–220 trả 404 `not_found`, trả đủ 10 trường của `ArticleRecord`. `CORSMiddleware`: `allow_origins` từ settings, `allow_credentials=False`, `allow_methods=["GET", "POST", "OPTIONS"]`, `allow_headers=["Content-Type"]`, `expose_headers=["Retry-After"]`. `FastAPI(docs_url=None, redoc_url=None, openapi_url=None)` trừ khi `api_docs`. Handler `RequestValidationError` trả 422 `invalid_request` không phản chiếu input.

- [ ] **Step 1: Viết test thất bại.**
  - `test_api_startup.py` (`Settings(_env_file=None, llm_api_key=FAKE_KEY)`, `retrieve_fn=FakeRetrieve(...)`): `test_initialise_is_ready_with_the_measured_configuration` (warm-up gọi đúng một lần với `(WARMUP_QUESTION, 5)`); `test_initialise_flags_each_wrong_setting` (parametrize sáu cặp: `retrieval_mode="hybrid"`, `article_promotion=False`, `embedding_model="other/model"`, `llm_provider="groq"`, `llm_model="gemini-x"`, `qdrant_collection="other"`, với `build_client` giả; `problems == (tên field,)`, không warm-up); `test_initialise_reports_missing_key` (`build_client` thật, không khóa → `("llm_client",)`; không chứa chuỗi `LLM_API_KEY`); `test_initialise_reports_invalid_settings` (`settings_fn` ném `ValidationError` thật → `("settings",)`); `test_initialise_reports_point_count_mismatch` (675 so với 676 → `("index_points",)`, warm-up không chạy); `test_initialise_reports_warm_up_failure` (retrieve ném `QdrantUnavailableError(f"{FAKE_URL} {FAKE_KEY}")` → `("warm_up",)`, kết quả không chứa `FAKE_URL`); `test_warmup_question_is_not_an_eval_question` (đọc `eval/questions.jsonl` bằng `utf-8-sig`, so sánh NFC); `test_expected_points_equals_the_chunk_count` (bằng `len(all_chunks)`).
  - `test_api_app.py`: `test_health_is_503_until_startup_finishes_then_200` (cổng `threading.Event` trong `initialise_fn`); `test_health_stays_503_when_startup_is_not_ready`; `test_health_body_is_only_the_ready_flag`; `test_startup_problem_names_are_logged_without_values` (`capsys`); `test_articles_returns_the_ten_fields_verbatim`; `test_articles_out_of_range_is_404` (0, -1, 221); `test_articles_non_integer_is_422_without_echo`; `test_articles_work_before_startup_finishes`; `test_cors_allows_only_listed_origins` (preflight từ origin được phép có `access-control-allow-origin`, origin lạ không; không có `access-control-allow-credentials`; `access-control-expose-headers` chứa `Retry-After`); `test_docs_are_off_by_default_and_on_with_api_docs` (`/docs`, `/redoc`, `/openapi.json` đều 404, rồi 200 khi `api_docs=True`).
- [ ] **Step 2: Chạy để thấy FAIL** (`E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_startup.py tests/test_api_app.py -q`).
- [ ] **Step 3: Cài đặt** theo Interfaces; `tests/api_support.py` import được bằng `from tests.api_support import ...` (thư mục `tests/` không có `__init__.py`, `pythonpath=["."]` làm namespace package chạy được; nếu pytest báo không import được thì dùng `from api_support import ...` và ghi lý do vào commit).
- [ ] **Step 4: Chạy để PASS** hai file; toàn bộ `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q`; `ruff check .`; `ruff format --check .`.
- [ ] **Step 5: Commit.** `git add app/api tests/api_support.py tests/test_api_startup.py tests/test_api_app.py`; commit `feat: add API startup checks, health and article endpoints`.

---

### Task 4: `POST /chat` (tier Khó; kèm thiết kế dưới đây)

**Files:**
- Create: `app/api/chat.py`, `tests/test_api_live.py`, `tests/test_api_live_question.py`
- Modify: `app/api/main.py` (thêm `app.include_router(chat.router)`), `tests/api_support.py` (chỉ khi cần thêm helper; không đổi chữ ký đã có)
- Test: `tests/test_api_chat.py`

**Interfaces:**
- Consumes: Task 1 (`client_key`, `IpRateLimiter`, `DailyCap`, `ConcurrencyGate`, `CHAT_RETRY_AFTER_SECONDS`, `NOT_READY_RETRY_AFTER_SECONDS`, `RequestRecord`, `emit_request`), Task 2 (`ChatRequest`, `build_result`, `build_search_only`, `classify_error`, `error_payload`, `http_error_body`, `format_event`, `SSE_MEDIA_TYPE`, `SSE_HEADERS`), Task 3 (`Pipeline`, `CHAT_K`, `Runtime`, `get_runtime`, `create_app`, `tests/api_support.py`).
- Produces: `router: APIRouter` với `POST /chat`; `@dataclass ChatOutcome(code: str | None, error_type: str | None, status: str | None, chunk_ids: list[str], embed_and_search_ms: int | None, llm_ms: int | None)`; `run_chat(query: str, *, pipeline: Pipeline, daily_cap: DailyCap, gate: ConcurrencyGate, checked_at: str, emit: Callable[[str, dict], None]) -> ChatOutcome` — **chạy đồng bộ trong luồng worker và sở hữu slot**: luôn `gate.release()` trong `finally`.

**Thiết kế.**

Thứ tự trong handler (spec 5.1, không đổi): đọc body → parse + validate → độ dài thô → `prepare_query` → `not_ready` → `limiter.check` → `gate.try_acquire` → `limiter.record` → mở stream. Mỗi lần từ chối ghi một dòng log (`emit_request` với `http_status`, `code`) rồi trả JSON `http_error_body(code)` kèm header `Retry-After` khi cần. Chi tiết:
- Đọc body: `Content-Length` thiếu, không phải số, hoặc lớn hơn `max_body_bytes` → 413 `body_too_large` trước khi parse. Sau đó đọc `request.stream()` cộng dồn; vượt `max_body_bytes` thì 413 ngay.
- Parse: `json.loads` bắt `ValueError` và `RecursionError`; rồi `ChatRequest.model_validate`; hỏng → 422 `invalid_request`. Thêm `question.encode("utf-8")` (chuỗi có surrogate đơn lẻ như `"\ud800"` qua được `StrictStr` nhưng làm hỏng mã hóa stream và log): ném `UnicodeEncodeError` → 422 `invalid_request`.
- `len(question) > max_question_chars` (đo **trước** NFC) → 422 `question_too_long`. `prepare_query(question, CHAT_K)` ném `InvalidQueryError` (câu rỗng sau strip) → 422 `invalid_question`.
- `runtime.startup` không sẵn sàng → 503 `not_ready`. `limiter.check` trả số giây → 429 `rate_limited`. `gate.try_acquire()` sai → 503 `busy` (không `record`).

`run_chat`, trong một luồng: `emit("stage", {"stage": "retrieving"})`; `contexts = pipeline.retrieve(query)`; nếu `contexts` rỗng thì **không** giữ chỗ trần, gọi `pipeline.generate` (trả `insufficient/no_contexts`, không gọi LLM); ngược lại `daily_cap.reserve()` — sai thì phát `result` bằng `build_search_only(contexts, ...)`, đúng thì `emit("stage", {"stage": "generating"})` rồi `pipeline.generate` và phát `build_result(...)`. Sự kiện `generating` chỉ phát ngay trước lúc gọi LLM: với `no_contexts` và `search_only`, `result` đến thẳng sau `retrieving` (giao diện phải chấp nhận điều đó). Mọi ngoại lệ → `classify_error` rồi phát `error` (đúng một sự kiện kết thúc). `emit` có thể ném `RuntimeError` khi vòng lặp đã đóng sau khi client ngắt: nuốt lỗi đó, pipeline vẫn chạy tới cùng, bộ đếm vẫn tính, log vẫn ghi.

Cầu nối sang generator SSE (đây là chỗ test không tự quyết định được, nên viết đúng như sau). **Handler** (không phải generator) tạo hàng đợi, định nghĩa `emit`/`worker` và khởi chạy tác vụ **trước khi** trả `StreamingResponse`; generator `_drain` chỉ rút hàng đợi. Nhờ đó, dù Starlette không bao giờ lặp thân phản hồi (client ngắt trước khi stream bắt đầu), worker vẫn chạy, `run_chat` vẫn trả slot, ghi log và tính trần.

```python
def _launch(runtime: Runtime, work: Callable[[Callable[[str, dict], None]], None]) -> asyncio.Queue:
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[tuple[str, dict] | None] = asyncio.Queue()

    def emit(name: str, data: dict) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, (name, data))
        except RuntimeError:  # the loop is closed: the client left
            pass

    def worker() -> None:
        try:
            work(emit)
        finally:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, None)  # end of stream
            except RuntimeError:
                pass

    # Kept alive in runtime.background and never awaited by the response: cancelling the
    # response must not cancel a sync call that cannot be cancelled anyway.
    task = asyncio.ensure_future(run_in_threadpool(worker))
    runtime.background.add(task)
    task.add_done_callback(runtime.background.discard)
    return queue


async def _drain(queue: asyncio.Queue) -> AsyncIterator[str]:
    while (item := await queue.get()) is not None:
        yield format_event(*item)
```

`work` bọc `run_chat` rồi ghi log (`emit_request`) trong `finally` của luồng, với `total_ms` đo từ lúc handler bắt đầu. Handler: `queue = _launch(runtime, work)` rồi `return StreamingResponse(_drain(queue), media_type=SSE_MEDIA_TYPE, headers=SSE_HEADERS)`. Handler tự `gate.release()` chỉ khi nó ném lỗi **trước khi** `ensure_future` trả về; từ sau điểm đó slot thuộc về `run_chat`.

- [ ] **Step 1: Viết test thất bại** `tests/test_api_chat.py` (ứng dụng dựng bằng `build_app` với `FakeRetrieve` và `make_fake_llm_client`; `contexts_for(["45-2019-QH14:d35:k1", "45-2019-QH14:d24:k1", "45-2019-QH14:d1"])`; client TestClient dùng `client=("203.0.113.9", 50000)` để có IP thật):
  - Luồng đúng: `test_chat_streams_stage_stage_result_in_order` (đúng ba sự kiện, header SSE chính xác, mỗi khung kết thúc `\n\n`, không có `\\u` trong thân vì không escape tiếng Việt); `test_chat_result_has_labelled_sources_with_article`; `test_chat_calls_the_pipeline_like_ask` (câu có khoảng trắng và dạng NFD → `retrieve` nhận `(câu NFC đã strip, 5)`); `test_chat_ends_with_exactly_one_terminal_event` (parametrize các nhánh: answered, insufficient, search_only, mỗi loại lỗi); `test_chat_skips_the_generating_stage_for_search_only_and_no_contexts` (hai nhánh đó chỉ có `retrieving` rồi `result`).
  - Từ chối trước stream: `test_chat_413_when_content_length_is_missing` (thân là iterator → chunked); `test_chat_413_when_declared_too_large_even_if_not_json` (9000 byte rác → 413, không phải 422); `test_chat_413_when_the_body_outgrows_the_declared_length` (header `content-length: 10`, thân 9000 byte; nếu httpx từ chối cặp này thì gọi thẳng ứng dụng ASGI với `receive` tự viết); `test_chat_rejects_extra_fields_with_422` (`k`); `test_chat_rejects_malformed_bodies_with_422` (parametrize: `[]`, `"x"`, `null`, `{"question": null}`, `{"question": 5}`, JSON hỏng, `b"[" * 5000`, `b'{"question": "\\ud800"}'` tức surrogate đơn lẻ); `test_chat_question_length_boundary` (1000 ký tự `a` → 200, 1001 → 422 `question_too_long`); `test_chat_measures_length_before_nfc` (400 chữ `ế` dạng NFD, tức 1200 ký tự thô → 422); `test_chat_rejects_blank_question` (`"  \n"` → 422 `invalid_question`); `test_rejected_requests_never_touch_retrieval_or_quota` (sau mọi ca 413/422: `FakeRetrieve.calls == []`, `limiter.tracked_keys() == 0`).
  - Giới hạn: `test_chat_429_per_minute_with_retry_after` (`rate_limit_per_minute=2`, yêu cầu thứ ba 429, `Retry-After` là số nguyên 1–60); `test_chat_429_per_day_retry_after_is_seconds_to_utc_midnight` (đồng hồ giả qua `clock`); `test_chat_503_when_busy_and_quota_is_kept` (`max_concurrent_chats=1`, giữ slot bằng `runtime.gate.try_acquire()`; 503 `busy` có `Retry-After: 5`; `limiter.tracked_keys() == 0`; nhả slot rồi yêu cầu kế tiếp thành công); `test_chat_is_503_not_ready_without_spending_quota` (startup không sẵn sàng); `test_cors_preflight_is_not_counted` (hơn `rate_limit_per_minute` lần `OPTIONS /chat`, sau đó một `POST` vẫn được); `test_forwarded_for_is_ignored_without_trusted_hops`; `test_trusted_proxy_hops_use_the_nth_element_from_the_right` (hops 1, `rate_limit_per_minute=1`, đổi phần tử đầu của `X-Forwarded-For` mà giữ phần tử cuối thì yêu cầu thứ hai vẫn bị 429).
  - Trần Gemini: `test_cap_is_reserved_before_the_call_and_never_refunded` (`llm_daily_cap=2`; LLM giả ném `LLMUnavailableError` → `used_today() == 1` sau lần lỗi); `test_search_only_after_the_cap_makes_no_llm_call` (`reason == "daily_cap"`, `message == SEARCH_ONLY_MESSAGE`, 3 nguồn, `client.calls` không tăng); `test_search_only_with_fewer_than_five_contexts` (2 chunk → 2 nguồn); `test_chat_without_contexts_does_not_spend_the_cap` (retrieve trả `[]` → `insufficient/no_contexts`, `used_today() == 0`).
  - Lỗi và rò rỉ: `test_error_events_leak_nothing` (parametrize: retrieve ném `QdrantUnavailableError(f"{FAKE_URL} {FAKE_KEY}")` → `search_unavailable`; `CollectionNotIndexedError` → `search_unavailable`; `LLMRateLimitError` → `llm_busy`; `LLMUnavailableError` → `llm_unavailable`; LLM trả chuỗi không phải JSON → `invalid_answer`; `RuntimeError(f"boom {FAKE_KEY}")` → `internal`; thân phản hồi và stdout bắt bằng `capsys` đều không chứa `FAKE_KEY`, `FAKE_URL`, `LLM_API_KEY`).
  - Log: `test_every_request_writes_one_json_log_line` (dòng của yêu cầu thành công có `http_status`, `code`, `status`, `chunk_ids`, `embed_and_search_ms`, `llm_ms`, `total_ms`, `question_chars`, không có `question`; dòng của yêu cầu 429 có `http_status == 429` và `code == "rate_limited"`); `test_log_records_the_exception_class_only` (`error_type == "QdrantUnavailableError"`, không có message); `test_log_includes_the_question_only_when_enabled`.
  - Worker: `test_chat_releases_the_gate_when_the_body_is_never_read` (gọi thẳng coroutine của endpoint với một `Request` dựng từ scope ASGI và `receive` trả thân hợp lệ, **không** lặp thân `StreamingResponse`; `await asyncio.gather(*runtime.background)` trong `asyncio.run`; rồi `gate.in_use == 0`, `daily_cap.used_today() == 1`, và một dòng log đã được ghi); `test_run_chat_releases_the_gate_only_after_the_worker_finishes` (chạy `run_chat` trong một luồng với `retrieve` bị chặn bởi `threading.Event`: `gate.in_use == 1` suốt lúc chặn, về 0 sau khi nhả và `join`); `test_run_chat_releases_the_gate_on_any_exception`; `test_run_chat_survives_a_closed_event_loop` (`emit` ném `RuntimeError`: trần vẫn được giữ chỗ, slot vẫn được trả, hàm vẫn trả `ChatOutcome`).
  - `tests/test_api_live.py`: `pytestmark = [pytest.mark.integration, pytest.mark.llm, pytest.mark.skipif(os.environ.get("RAG_LIVE_LLM") != "1" or not os.environ.get("DEMO_API_URL"), reason="needs RAG_LIVE_LLM=1 and DEMO_API_URL")]`. Một test `test_live_chat_returns_a_terminal_event_with_verbatim_sources`: `httpx.Client(timeout=90)` POST `f"{DEMO_API_URL}/chat"` với `LIVE_QUESTION = "Lao động nữ mang thai có được chuyển sang làm công việc nhẹ hơn không?"`; đọc toàn bộ thân, `parse_sse`; sự kiện cuối là `result`; `status in {"answered", "insufficient", "search_only"}`; nếu `answered` thì mỗi nguồn có `article` kiểu `int` và `text` không rỗng. Test thứ hai `test_live_question_is_not_an_eval_question`: câu trên không có trong `eval/questions.jsonl` (chạy được không cần marker nên đặt ở file riêng `tests/test_api_live_question.py`). Test này không in khóa, không đọc `.env`.
- [ ] **Step 2: Chạy để thấy FAIL.** `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_chat.py -q` → lỗi 404 hoặc `ModuleNotFoundError: app.api.chat`.
- [ ] **Step 3: Cài đặt** `app/api/chat.py` theo thiết kế; thêm `include_router` vào `create_app`.
- [ ] **Step 4: Chạy để PASS.** `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_chat.py tests/test_api_live_question.py -q`; xác nhận `tests/test_api_live.py` bị bỏ qua mặc định: `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q` toàn bộ xanh; `ruff check .`; `ruff format --check .`.
- [ ] **Step 5: Kiểm đóng băng.** `git diff --stat <BASE_SHA> -- app/rag app/core ingestion eval data` in rỗng. `<BASE_SHA>` là SHA thật từ Task 0 Step 8; người điều phối ghi nguyên SHA vào brief của task này.
- [ ] **Step 6: Commit.** `git add app/api/chat.py app/api/main.py tests/test_api_chat.py tests/test_api_live.py tests/test_api_live_question.py`; commit `feat: add the POST /chat SSE endpoint`.

---

### Task 5: Nền tảng `web/` và bộ đọc SSE (tier Khó)

**Files:**
- Create: `web/package.json`, `web/package-lock.json`, `web/tsconfig.json`, `web/next.config.ts`, `web/eslint.config.mjs`, `web/vitest.config.ts`, `web/vitest.setup.ts`, `web/.env.example`, `web/src/app/layout.tsx`, `web/src/app/page.tsx`, `web/src/app/globals.css`, `web/src/lib/types.ts`, `web/src/lib/sse.ts`, `web/src/lib/api.ts`, `web/public/.gitkeep` (để `COPY public` trong `web/Dockerfile` luôn có thư mục)
- Delete: `web/.gitkeep`
- Test: `web/src/lib/sse.test.ts`, `web/src/lib/api.test.ts`

Task này chỉ cần hợp đồng ở Interfaces, không cần code của Task 1–4, nhưng vẫn chạy tuần tự trong cùng worktree `demo-slice` như các task khác.

**Interfaces:**
- Consumes: hợp đồng JSON/SSE của Task 2 (trường và tên sự kiện như dưới đây).
- Produces (`web/src/lib/types.ts`, `api.ts`, `sse.ts`):
  - `type ChatSource = {source_id: string; chunk_id: string; label: string; article_title: string; text: string; article: number}`; `type ChatClaim = {text: string; sources: string[]}`; `type ChatResult = {status: "answered" | "insufficient" | "search_only"; reason: "no_contexts" | "model_insufficient" | "daily_cap" | null; claims: ChatClaim[]; sources: ChatSource[]; unsupported_articles: number[]; notice: string; disclaimer: string; checked_at: string; message: string | null}`; `type ArticleRecord = {article: number; article_title: string; chapter: string; chapter_title: string; section: number | null; section_title: string | null; text: string; checked_at: string; doc_no: string; source_no: string}`.
  - `type ChatEvent = {type: "stage"; stage: "retrieving" | "generating"} | {type: "result"; result: ChatResult} | {type: "error"; code: string; message: string}`.
  - `class ChatHttpError extends Error {status: number; code: string; retryAfter: number | null}`; `class ChatNetworkError extends Error {}`; `const API_URL: string` (`process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000"`, bỏ dấu `/` cuối); `streamChat(question: string, opts: {onEvent: (e: ChatEvent) => void; signal?: AbortSignal; fetchImpl?: typeof fetch; apiUrl?: string}): Promise<void>`; `fetchArticle(number: number, opts?: {signal?: AbortSignal; fetchImpl?: typeof fetch; apiUrl?: string}): Promise<ArticleRecord>`.
  - `type SseFrame = {event: string; data: string}`; `createSseParser(): {push(chunk: string): SseFrame[]}`; `readSse(body: ReadableStream<Uint8Array>, onFrame: (f: SseFrame) => boolean | void, signal?: AbortSignal): Promise<void>` (dừng đọc và `cancel()` khi `onFrame` trả `true`).
  - Script `package.json`: `dev`, `build` (`next build`), `start`, `lint` (`eslint .`), `typecheck` (`tsc --noEmit`), `test` (`vitest run`).

Phiên bản ghim chính xác (`npm install --save-exact`; đã kiểm bằng `npm view`): dependencies `next@16.5.1`, `react@19.3.1`, `react-dom@19.3.1`; devDependencies `typescript@6.0.3`, `@types/node@24.19.5`, `@types/react@19.3.4`, `@types/react-dom@19.3.0`, `eslint@9.39.5`, `eslint-config-next@16.5.1`, `vitest@5.1.2`, `jsdom@31.3.0`, `@testing-library/react@16.3.3`, `@testing-library/dom` (đúng bản mà `npm view @testing-library/react@16.3.3 peerDependencies` đòi), `@testing-library/jest-dom@8.0.0`. Nếu vitest không biên dịch được TSX thì thêm `@vitejs/plugin-react@6.3.1` (kiểm peer `vite` trước). `engines.node` đặt `"^22.22.2 || ^24.15.0 || >=26.0.0"` (khoảng hẹp hơn của `jsdom@31.3.0`; vitest 5.1.2 cần `^22.12.0 || ^24.0.0 || >=26.0.0`; máy dev chạy Node v24.18.0).

Thuật toán bộ phân tích khung SSE (test không tự quyết định được chuyện `\r\n` bị cắt đôi giữa hai lần đọc):

```ts
export function createSseParser() {
  let buffer = "";
  const parseFrame = (raw: string): SseFrame | null => {
    let event = "message";
    const data: string[] = [];
    for (const line of raw.split("\n")) {
      if (line === "" || line.startsWith(":")) continue;
      const colon = line.indexOf(":");
      const field = colon === -1 ? line : line.slice(0, colon);
      let value = colon === -1 ? "" : line.slice(colon + 1);
      if (value.startsWith(" ")) value = value.slice(1);
      if (field === "event") event = value;
      else if (field === "data") data.push(value);
    }
    return data.length > 0 ? { event, data: data.join("\n") } : null;
  };
  return {
    push(chunk: string): SseFrame[] {
      // A trailing "\r" may be the first half of "\r\n": keep it for the next chunk.
      buffer = (buffer + chunk).replace(/\r\n/g, "\n").replace(/\r(?!$)/g, "\n");
      const parts = buffer.split("\n\n");
      buffer = parts.pop() ?? "";
      return parts.map(parseFrame).filter((f): f is SseFrame => f !== null);
    },
  };
}
```

`readSse` dùng `new TextDecoder("utf-8")` và `decode(value, {stream: true})` để chữ nhiều byte bị cắt giữa hai lần đọc không hỏng; khung dở dang ở cuối luồng bị bỏ.

- [ ] **Step 1: Dựng khung** bằng `npm` trong `web/` theo danh sách phiên bản trên; viết các file cấu hình (`output: "standalone"`, TypeScript `strict`, flat config ESLint dùng `eslint-config-next`, vitest `environment: "jsdom"`, `setupFiles: ["./vitest.setup.ts"]` import `@testing-library/jest-dom/vitest`, bí danh `@/` → `src/` chỉ khai bằng `paths` trong `tsconfig.json` (TypeScript 6.0 đã deprecate `baseUrl`, nên không dùng) và một `resolve.alias` khớp trong `vitest.config.ts`). `page.tsx` tạm render một tiêu đề; `layout.tsx` đặt `<html lang="vi">`.
- [ ] **Step 2: Viết test thất bại.**
  - `sse.test.ts`: `test_parser_emits_a_complete_frame`; `test_parser_keeps_a_frame_split_across_pushes` (cắt tại mọi vị trí của một khung thật, kết quả luôn như nhau); `test_parser_accepts_crlf`; `test_parser_handles_crlf_split_between_chunks` (`"...\r"` rồi `"\n\r\n"`); `test_parser_joins_multiple_data_lines_and_ignores_comments_and_unknown_fields`; `test_parser_drops_frames_without_data`; `test_parser_returns_several_frames_from_one_push`; `test_reader_decodes_a_multibyte_character_split_across_chunks` (byte của `ế` bị tách làm hai `Uint8Array`); `test_reader_stops_after_the_handler_returns_true`; `test_reader_honours_abort`.
  - `api.test.ts` (`fetchImpl` giả trả `Response` với `ReadableStream`): `test_stream_chat_delivers_stage_then_result`; `test_stream_chat_stops_at_the_first_terminal_event` (khung thứ hai sau `result` bị bỏ qua); `test_stream_chat_without_a_terminal_event_is_a_network_error`; `test_stream_chat_bad_json_frame_is_a_network_error`; `test_stream_chat_maps_http_errors` (parametrize 413, 422, 429 kèm `Retry-After: 17`, 503 → `ChatHttpError` có `status`, `code` đọc từ thân JSON, `retryAfter`); `test_stream_chat_maps_fetch_rejection_to_network_error`; `test_stream_chat_sends_json_post_with_only_the_question`; `test_fetch_article_returns_the_record_and_rejects_on_404`; `test_api_url_has_no_trailing_slash`.
- [ ] **Step 3: Chạy để thấy FAIL:** trong `web/`: `npm ci`, rồi `npm test` → thất bại do thiếu module.
- [ ] **Step 4: Cài đặt** `types.ts`, `sse.ts`, `api.ts`. `streamChat` gửi `POST {apiUrl}/chat`, `Content-Type: application/json`, thân `JSON.stringify({question})`, `Accept: text/event-stream`; không gửi `k`.
- [ ] **Step 5: Chạy để PASS:** trong `web/`: `npm test`, `npm run lint`, `npm run typecheck`, `npm run build` (không cần biến môi trường), tất cả xanh. `git status --short` không có `node_modules/` hay `.next/` (đã git-ignore).
- [ ] **Step 6: Commit.** `git add web` (không có `node_modules`, `.next`); commit `feat: scaffold the Next.js app and the SSE reader`.

---

### Task 6: Trang hỏi đáp (tier Trung bình)

**Files:**
- Create: `web/src/lib/reducer.ts`, `web/src/components/Chat.tsx`, `web/src/components/ResultView.tsx`, `web/src/components/SourceCard.tsx`, `web/src/components/ArticleDialog.tsx`, `web/src/lib/env-guard.test.ts`
- Modify: `web/src/app/page.tsx`, `web/src/app/globals.css`
- Test: `web/src/lib/reducer.test.ts`, `web/src/components/ResultView.test.tsx`, `web/src/components/ArticleDialog.test.tsx`, `web/src/components/Chat.test.tsx`

**Interfaces:**
- Consumes: Task 5 (`streamChat`, `fetchArticle`, `ChatResult`, `ChatEvent`, `ChatHttpError`, `ChatNetworkError`, `ArticleRecord`).
- Produces: `MAX_QUESTION_CHARS = 1000` (gương của API, ghi chú "keep in sync with MAX_QUESTION_CHARS"); `type Failure = {kind: "http"; status: number; code: string; retryAfter: number | null} | {kind: "stream"; code: string} | {kind: "network"}`; `type ChatState = {phase: "idle" | "retrieving" | "generating" | "done" | "failed"; question: string; result: ChatResult | null; failure: Failure | null}`; `type ChatAction = {type: "submit"; question: string} | {type: "event"; event: ChatEvent} | {type: "failed"; failure: Failure} | {type: "reset"}`; `chatReducer(state: ChatState, action: ChatAction): ChatState`; `describeFailure(failure: Failure): string` (tiếng Việt, mỗi trạng thái 413/422/429/503/mạng/lỗi stream một câu; 429 nói số giây thử lại từ `retryAfter`); `formatCheckedAt(iso: string): string` (`"2026-11-13"` → `"13/11/2026"`); `<ResultView result sourcesRef? />`, `<SourceCard source />`, `<ArticleDialog article onClose />`, `<Chat />`.

Hành vi theo spec 6: một trang; hiển thị "đang truy xuất" rồi "đang soạn câu trả lời" (`aria-live="polite"`); mỗi khẳng định kèm chip `[S#]` dựng từ `claim.sources` (không parse từ chữ), là `<button>`, bấm thì `scrollIntoView` tới phần tử `id="source-S#"`; chip trỏ nguồn không có trong `sources` thì `disabled`. Thẻ nguồn hiện `label`, `article_title` và nguyên văn `text`; nút "Xem toàn văn Điều" gọi `fetchArticle(source.article)` rồi mở `text` trong khung `white-space: pre-wrap`. Với mỗi số trong `unsupported_articles` hiện đúng câu "Câu trả lời nhắc Điều N không có trong các nguồn đã truy xuất; hãy đối chiếu." Luôn hiện `notice`, `disclaimer` từ API và "Dữ liệu: <ngày>" từ `checked_at`. `insufficient` hiện một câu cố định, và vẫn hiện `notice`, `disclaimer`, ngày dữ liệu như mọi trạng thái; `search_only` hiện các đoạn luật liên quan kèm `result.message` do API gửi (giao diện không tự viết chữ này). Ô hỏi có `maxLength={MAX_QUESTION_CHARS}`, nút "Hỏi" tắt khi đang chạy hoặc câu rỗng. Mọi chữ từ API được render dạng text (React thoát HTML), không `dangerouslySetInnerHTML`.

- [ ] **Step 1: Viết test thất bại.**
  - `reducer.test.ts`: `test_submit_enters_retrieving_and_clears_the_previous_result`; `test_stage_events_move_the_phase`; `test_result_is_accepted_straight_from_retrieving` (API không phát `generating` cho `search_only` và `no_contexts`); `test_result_event_finishes_with_done_and_keeps_the_result`; `test_error_event_becomes_a_stream_failure`; `test_failed_action_sets_the_failure`; `test_reset_returns_to_idle`; `test_describe_failure_for_each_status` (413, 422, 429 chứa số giây `17`, 503, mạng, lỗi stream: khác nhau và không chứa `http`/`LLM`); `test_format_checked_at`.
  - `ResultView.test.tsx` (nguồn dựng từ chunk thật: `45-2019-QH14:d35:k1` và `45-2019-QH14:d24:k1`, văn bản lấy bằng `lookup.py --json` rồi dán vào fixture): `test_answered_renders_claims_with_one_chip_per_source`; `test_clicking_a_chip_scrolls_to_the_source_card` (giả `Element.prototype.scrollIntoView`); `test_chip_for_an_unknown_source_is_disabled`; `test_unsupported_articles_render_the_exact_warning_for_each_number` (hai số → hai cảnh báo, văn bản đúng từng chữ); `test_notice_disclaimer_and_data_date_are_always_shown` (parametrize cả ba `status`: `answered`, `insufficient`, `search_only`); `test_insufficient_shows_the_fixed_text_and_disclaimer`; `test_search_only_lists_sources_and_shows_the_message_from_the_api`; `test_claim_text_is_rendered_as_text` (claim chứa `<img src=x onerror=...>` hiện nguyên chuỗi, không có phần tử `img`).
  - `ArticleDialog.test.tsx`: `test_dialog_shows_the_article_text_with_pre_wrap` (`getComputedStyle(...).whiteSpace === "pre-wrap"`, các dòng xuống dòng còn nguyên); `test_dialog_closes_on_the_close_button`; `test_source_card_opens_the_dialog_after_fetching` (`fetchArticle` được mock, gọi với `source.article`); `test_dialog_shows_an_error_when_the_article_cannot_be_loaded`.
  - `Chat.test.tsx` (`vi.mock("@/lib/api")`): `test_submit_streams_stages_then_the_result`; `test_button_is_disabled_while_running_and_for_an_empty_question`; `test_question_input_enforces_the_max_length`; `test_http_429_shows_the_retry_message`; `test_network_failure_shows_the_network_message`.
  - `env-guard.test.ts`: `test_public_env_vars_are_only_the_api_url` (mọi khóa `NEXT_PUBLIC_*` trong `web/.env.example` và `web/Dockerfile` chỉ là `NEXT_PUBLIC_API_URL`); `test_web_sources_never_mention_the_llm_key` (quét `web/src`, `web/Dockerfile`, `web/.env.example`, bỏ `node_modules` và `.next`: không có chuỗi khóa, không khớp `/AIza[0-9A-Za-z_-]{20,}/`). Chuỗi tìm dựng bằng `"LLM_" + "API_KEY"` để file test không tự khớp chính nó, bỏ qua chính file test, và bỏ qua file chưa tồn tại (`web/Dockerfile` do Task 7 tạo; Task 7 giữ phần bảo vệ riêng cho nó).
- [ ] **Step 2: Chạy để thấy FAIL:** trong `web/`: `npm test`.
- [ ] **Step 3: Cài đặt** theo Interfaces và hành vi trên; `page.tsx` render `<Chat />`; `globals.css` có bố cục một cột, dùng được ở bề ngang điện thoại (lề 16px, không cuộn ngang), theo `prefers-color-scheme`.
- [ ] **Step 4: Chạy để PASS:** trong `web/`: `npm test`, `npm run lint`, `npm run typecheck`, `npm run build`.
- [ ] **Step 5: Commit.** `git add web`; commit `feat: add the chat page, citation cards and the article dialog`.

---

### Task 7: Đóng gói compose và nghiệm thu (worker viết file; người điều phối nghiệm thu)

**Files:**
- Create: `docker/api.Dockerfile`, `web/Dockerfile`, `web/.dockerignore`, `.dockerignore`, `docker-compose.demo.yml`, `docs/demo.md`, `app/api/entrypoint.py`
- Modify: `docker-compose.yml` (chỉ dòng ghi chú đầu file)
- Test: `tests/test_api_entrypoint.py`, `tests/test_demo_packaging.py`

**Interfaces:**
- Consumes: `get_api_settings().port`, `app.core.config.get_settings` (`qdrant_url`, `collection_name`), `app.rag.ask.settings_error_line`, `startup.expected_points_from_file`, `qdrant_client.QdrantClient`.
- Produces: `app/api/entrypoint.py` với `decide_index_action(exists: bool, count: int | None, expected: int) -> Literal["index", "skip", "mismatch"]` (`not exists` → `index`; `count == expected` → `skip`; còn lại → `mismatch`); `wait_for_qdrant(client, *, timeout: float = 120.0, sleep=time.sleep, clock=time.monotonic) -> None`; `main(argv: list[str] | None = None, *, runner=subprocess.run, execvp=os.execvp, client_factory=QdrantClient) -> int`.

**Thiết kế `main`:** (0) nạp `get_settings()` và `get_api_settings()` trước tiên. `ApiSettings` hỏng → in `settings_error_line(error)` (chỉ tên biến) và trả 1. `Settings` hỏng → in `settings_error_line(error)`, **bỏ qua bước 1–3** và đi thẳng bước 4 (khi đó `initialise` báo `settings`, `/health` giữ 503, không vòng khởi động lại; các lệnh con `ingestion.*` sẽ in nguyên `ValidationError` nên không được gọi). (1) `runner([python, "-m", "ingestion.download_model"], check=True)`; (2) `wait_for_qdrant`; (3) `decide_index_action` trên collection `settings.collection_name` (chính collection mà `python -m ingestion.index` ghi; **không** dùng `retrieval_collection_name`, vì với `RETRIEVAL_MODE=hybrid` tên đó chưa có và mỗi lần khởi động sẽ xóa rồi dựng lại collection dense đang có): `index` → `runner([python, "-m", "ingestion.index", "--cache-dir", "/models/embeddings"], check=True)`; `mismatch` → in đúng một dòng cố định `index mismatch: the collection has an unexpected point count; it is left untouched and /health stays 503` và **không** index; (4) `execvp("python", ["python", "-m", "uvicorn", "app.api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", str(port), "--no-proxy-headers"])`. Lỗi bước (1) hoặc (3) thì thoát mã 1 với một dòng cố định, không chứa URL, khóa hay chuỗi exception.

**`docker/api.Dockerfile`** (đóng gói do người xây quyết, miễn đạt nghiệm thu):
- Builder: `uv` ghim bản (`COPY --from=ghcr.io/astral-sh/uv:0.12.23`), `uv export --frozen --no-dev --group api --no-hashes --no-emit-project` kèm `--no-emit-package` cho `torch`, `triton` và **mọi** package `nvidia-*` trong `uv.lock` (lúc viết plan: `nvidia-cublas-cu12`, `nvidia-cuda-cupti-cu12`, `nvidia-cuda-nvrtc-cu12`, `nvidia-cuda-runtime-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, `nvidia-cufile-cu12`, `nvidia-curand-cu12`, `nvidia-cusolver-cu12`, `nvidia-cusparse-cu12`, `nvidia-cusparselt-cu12`, `nvidia-nccl-cu12`, `nvidia-nvjitlink-cu12`, `nvidia-nvshmem-cu12`, `nvidia-nvtx-cu12`).
- Cài `torch==2.14.1` từ `https://download.pytorch.org/whl/cpu` vào `/opt/venv` **trước**, rồi `uv pip install --no-deps -r requirements.txt` cho phần đã export.
- `web/Dockerfile` (cho `output: "standalone"`, theo ví dụ Docker của Next.js): nền `node:24-slim`; `ARG NEXT_PUBLIC_API_URL` rồi `ENV NEXT_PUBLIC_API_URL=$NEXT_PUBLIC_API_URL` trước `npm run build`; ảnh chạy sao chép `.next/standalone`, `.next/static` và `public`, đặt `ENV HOSTNAME=0.0.0.0 PORT=3000`, chạy `node server.js` bằng người dùng không phải root. `ARG` duy nhất trong file là `NEXT_PUBLIC_API_URL`.
- Runtime của `api`: `python:3.12-slim`, người dùng không phải root, chỉ `COPY` `app/`, `ingestion/`, `data/processed/` (nên `/app/data` không có `raw`), `ENV HF_HOME=/models PYTHONUNBUFFERED=1`, `/models` tạo sẵn và `chown` cho người dùng đó (volume mới thừa hưởng quyền), `ENTRYPOINT ["python", "-m", "app.api.entrypoint"]`.

**`docker-compose.demo.yml`** (file mới; giá trị do spec ghim, người xây điền phần còn lại):
```yaml
name: ragdemo
services:
  qdrant:
    image: qdrant/qdrant:v1.20.1
    volumes:
      - qdrant_storage:/qdrant/storage
    restart: unless-stopped
  api:
    build: {context: ., dockerfile: docker/api.Dockerfile}
    env_file: .env
    environment:
      QDRANT_URL: http://qdrant:6333
      PORT: "8000"
    depends_on: [qdrant]
    ports: ["127.0.0.1:8000:8000"]
    volumes: [models:/models]
    healthcheck:
      test: ["CMD", "python", "-c", "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health', timeout=3)"]
      interval: 15s
      timeout: 5s
      retries: 5
      start_period: 30m
    restart: unless-stopped
  web:
    build:
      context: ./web
      args: {NEXT_PUBLIC_API_URL: http://localhost:8000}
    ports: ["127.0.0.1:3000:3000"]
    restart: unless-stopped
volumes: {qdrant_storage: {}, models: {}}
```
`env_file` chỉ ở `api`; `qdrant` không có `ports`; `name: ragdemo` làm project, volume và network của demo tách khỏi stack dev. Đầu file ghi một dòng chú thích trỏ tới `docs/demo.md` và nhắc câu "index dựng lại bằng CPU; cùng code, model và k".

**`docker-compose.yml` (dev):** giữ nguyên service `qdrant`, cả hai cổng `127.0.0.1:6333:6333` và `127.0.0.1:6334:6334`, volume và `restart`. Chỉ thay dòng ghi chú đầu file ("Services: qdrant now; api and web are added in Week 8.") bằng một dòng trỏ tới `docker-compose.demo.yml` (demo đầy đủ api + qdrant + web).

**`.dockerignore`** (gốc repo): ít nhất `.env`, `.env.*` rồi `!.env.example`, `data/raw/`, `.cache/`, `.venv/`, `web/node_modules`, `web/.next`, `qdrant_storage/`; thêm `.git`, `tests/`, `docs/`. `web/.dockerignore`: `node_modules`, `.next`, `.env*`.

**`docs/demo.md`:** cách chạy (ba bước của spec 7), nơi khai biến (trỏ `.env.example`), câu "index dựng lại bằng CPU; cùng code, model và k" (nơi duy nhất ghi câu này), cách gỡ khi entrypoint báo `mismatch` (lần index đầu bị ngắt giữa chừng): chạy `docker compose ls` để xác nhận project là `ragdemo`, rồi `docker compose -f docker-compose.demo.yml down -v` và `up` lại, một dòng nói `docker-compose.yml` vẫn là Qdrant cho CLI dev, và câu "khi `TRUSTED_PROXY_HOPS` > 0, cổng API chỉ được mở cho proxy".

- [ ] **Step 1: Viết test thất bại.**
  - `test_api_entrypoint.py`: `test_decide_index_action` (parametrize: không có collection → `index`; 676/676 → `skip`; 675 và 0 → `mismatch`); `test_wait_for_qdrant_retries_then_succeeds` và `test_wait_for_qdrant_gives_up_after_the_timeout` (đồng hồ giả); `test_main_indexes_once_when_the_collection_is_missing` (thứ tự lệnh: `download_model`, `index` kèm `--cache-dir /models/embeddings`, rồi `execvp`); `test_main_skips_indexing_when_the_count_matches`; `test_main_never_indexes_on_a_mismatch_and_still_starts_the_api` (đúng một dòng cố định được in; `execvp` vẫn được gọi); `test_main_checks_the_collection_that_index_writes` (với `retrieval_mode="hybrid"` trong settings, `collection_exists` và `count` được gọi trên `settings.collection_name`, không phải tên hybrid); `test_main_with_invalid_settings_starts_the_api_without_download_or_index` (`ARTICLE_PROMOTION=maybe`: `runner` không được gọi, `execvp` được gọi, dòng in ra chỉ có tên biến, không có giá trị `maybe`); `test_main_with_invalid_api_settings_exits_1_with_names_only` (`PORT=abc`: trả 1, `runner` và `execvp` không được gọi, dòng in chỉ có tên `PORT`); `test_main_uses_the_configured_port_and_no_proxy_headers`; `test_main_exits_1_with_a_fixed_line_when_download_fails` (dòng in ra không chứa URL, khóa, tên exception).
  - `test_demo_packaging.py`: `test_dockerignore_lists_the_required_entries`; `test_api_dockerfile_skips_every_cuda_package_in_the_lock` (đọc `uv.lock` bằng `tomllib`: mỗi package `nvidia-*`, cùng `triton` và `torch`, xuất hiện sau `--no-emit-package` trong Dockerfile, nên khóa mới có thêm gói CUDA thì test đỏ); `test_api_dockerfile_installs_cpu_torch_before_the_rest` (chỉ mục `whl/cpu` xuất hiện trước `--no-deps`); `test_web_dockerfile_takes_the_api_url_as_a_build_arg` (có `ARG NEXT_PUBLIC_API_URL`, và tên `ARG` hay `NEXT_PUBLIC_*` duy nhất trong `web/Dockerfile` là `NEXT_PUBLIC_API_URL`, nên Dockerfile vẫn được bảo vệ khỏi rò khóa). Bốn test cấu trúc compose dùng `yaml.safe_load`: `test_demo_compose_is_its_own_project` (`name == "ragdemo"`, đúng ba service `api`, `qdrant`, `web`); `test_demo_compose_qdrant_has_no_ports` (service `qdrant` không có khóa `ports`); `test_demo_compose_env_file_is_only_on_api` (`env_file` có ở `api`, không có ở `qdrant`, `web`; `api.environment.QDRANT_URL == "http://qdrant:6333"`); `test_demo_compose_publishes_only_the_two_loopback_ports` (`api.ports == ["127.0.0.1:8000:8000"]`, `web.ports == ["127.0.0.1:3000:3000"]`, `web.build.args.NEXT_PUBLIC_API_URL == "http://localhost:8000"`). Một test cho file dev: `test_dev_compose_still_publishes_the_qdrant_ports` (`docker-compose.yml` có `qdrant.ports` chứa `127.0.0.1:6333:6333` và `127.0.0.1:6334:6334`, và không có service `api` hay `web`).
- [ ] **Step 2: Chạy để thấy FAIL**, cài đặt, rồi PASS: `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest tests/test_api_entrypoint.py tests/test_demo_packaging.py -q`, sau đó toàn bộ `E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -q`, `ruff check .`, `ruff format --check .` (đường dẫn đầy đủ như Global Constraints).
- [ ] **Step 3: Commit.** `git status --short`; `git add docker docker-compose.yml docker-compose.demo.yml .dockerignore web/Dockerfile web/.dockerignore docs/demo.md app/api/entrypoint.py tests/test_api_entrypoint.py tests/test_demo_packaging.py`; commit `feat: package the demo as docker compose services`.

**Nghiệm thu (người điều phối, trong worktree `demo-slice`; mọi lệnh compose dùng `-f docker-compose.demo.yml`, project là `ragdemo` do file tự đặt):**
- [ ] **A0.** (Trước mọi lệnh compose, vì `env_file: .env` bắt buộc phải có file.) Tạo `.env` mà không in gì: `grep -v '^LLM_API_KEY=' .env.example > .env && grep '^LLM_API_KEY=' E:/luyentaphe/portfolio/RAG/.env >> .env`; rồi `grep -c '^LLM_API_KEY=..*' .env` phải in `1` (khóa không rỗng); rồi `git status --short` không được liệt kê `.env`. Tuyệt đối không `cat .env`, `docker compose config`, `docker inspect`.
- [ ] **A1.** `docker compose -f docker-compose.demo.yml build api web` thành công. Nếu thất bại vì thiếu wheel (đặc biệt `torch` CPU hoặc kiến trúc khác x86_64), ghi lại lỗi vào brief sửa; không đổi `pyproject.toml`/`uv.lock`.
- [ ] **A2.** `docker compose -f docker-compose.demo.yml run --rm --no-deps --entrypoint python api -c "import torch; print(torch.__version__, torch.cuda.is_available())"` in đúng `2.14.1+cpu False`.
- [ ] **A3.** `docker compose -f docker-compose.demo.yml run --rm --no-deps --entrypoint ls api -a /app /app/data` không có `.env` và không có `raw`.
- [ ] **A5.** `docker compose -f docker-compose.demo.yml up -d`; `docker ps --format '{{.Names}} {{.Ports}}'` cho thấy chỉ `127.0.0.1:8000` và `127.0.0.1:3000` được publish bởi project `ragdemo`, và Qdrant của checkout chính vẫn nguyên (cùng tên, cùng cổng, không restart). Chờ `docker compose -f docker-compose.demo.yml ps` báo `api` là `healthy` (lần đầu mất vài phút để tải model và index).
- [ ] **A6.** `curl -s http://127.0.0.1:8000/health` in `{"ready":true}`; `curl -s -o /dev/null -w "%{http_code}" http://127.0.0.1:8000/docs` in `404`.
- [ ] **A7.** Hỏi người dùng xác nhận (tốn một lượt Gemini, trần trong bộ nhớ sẽ tăng 1; A7 và A8 dùng cùng khóa Gemini với Tuần 5, nên chỉ chạy khi không có lô Gemini nào của Tuần 5 đang chạy), rồi chạy test thật: `RAG_LIVE_LLM=1 DEMO_API_URL=http://127.0.0.1:8000 E:/luyentaphe/portfolio/RAG/.venv/Scripts/python.exe -m pytest -m "integration and llm" tests/test_api_live.py -q` pass.
- [ ] **A8.** Mở `http://localhost:3000`, hỏi một câu ngoài bộ đánh giá (ví dụ câu trong `LIVE_QUESTION`): thấy tiến trình, câu trả lời có chip `[S#]`, bấm chip cuộn tới thẻ nguồn, "Xem toàn văn Điều" hiện nguyên văn Điều, và các dòng `notice`, `disclaimer`, ngày dữ liệu. Thử một lần nữa sau khi dừng `api` để thấy trạng thái lỗi mạng.
- [ ] **A9.** Gỡ: `docker compose -f docker-compose.demo.yml down` (volume của project `ragdemo` được giữ; chỉ thêm `-v` sau khi `docker compose ls` xác nhận project đang gỡ là `ragdemo`, không phải project dev).
- [ ] **A10.** Cổng đóng băng: `git diff --stat <BASE_SHA> -- app/rag app/core ingestion eval data` in rỗng (`<BASE_SHA>` là SHA thật ghi ở Task 0 Step 8; spec 9 viết `main`; dùng `BASE_SHA` vì `main` chưa chứa hai spec, kết quả như nhau cho các thư mục này).
- [ ] **A11.** Review cuối toàn nhánh bằng một worker Opus mới (effort `high`) trước khi mở PR; người điều phối thêm liên kết README tới `docs/demo.md` khi merge.

---

### Task 8: Deploy công khai (cổng người dùng quyết; không chạy gì cho tới khi có câu trả lời)

**Gate — hỏi người dùng đủ ba việc (spec 8), rồi mới làm tiếp:**
- [ ] **G1. Host cho `api`:** (a) máy của người dùng qua Cloudflare Tunnel (miễn phí, không cần thẻ, chỉ chạy khi máy bật); (b) Oracle Cloud Always Free (cần khai thẻ, tự lo HTTPS); (c) Google Cloud Run `--max-instances=1` (cần khai thẻ, có cold start); (d) Hugging Face ZeroGPU (từ khoảng 14/01/2027, cần adapter Gradio).
- [ ] **G2. Khóa Gemini riêng cho demo** (đề xuất: project Google Cloud riêng, đặt quota mỗi ngày ở console; đó là trần chi tiêu cứng duy nhất vì trần trong bộ nhớ reset khi khởi động lại).
- [ ] **G3. Thời điểm mở công khai:** dùng chung khóa thì chỉ mở sau khi 8.1.1 của Tuần 5 đã commit; khóa riêng thì không phải chờ.
- [ ] **G4.** Điều kiện chung: luồng demo đã merge; `app/rag/`, `ingestion/`, `data/` đã mở băng nếu bước cần sửa ở đó (xem "Sau khi mở băng"). Tạo tài khoản, khai thẻ, nhập Secrets do **người dùng** làm theo một script hướng dẫn từng bước (người điều phối tạo bằng skill `mattpocock-skills:wizard` sau khi có câu trả lời).

**Phần chung mọi lựa chọn (sau G1–G4):**
- [ ] `web` lên Vercel (gói Hobby): Root Directory `web`, `NEXT_PUBLIC_API_URL` là domain **HTTPS** của API (tránh mixed content).
- [ ] API chạy đúng **một** instance; `CORS_ORIGINS` chỉ chứa domain production của Vercel (không thêm URL preview); `API_DOCS=false`; `LLM_API_KEY` là khóa riêng của G2; `TRUSTED_PROXY_HOPS` đặt theo proxy thật của host.
- [ ] Kiểm sau deploy: `/health` 200; preflight từ domain Vercel có `access-control-allow-origin`; một câu hỏi thật chạy từ trang Vercel; chống giả IP: gửi 6 yêu cầu với `X-Forwarded-For` có phần tử đầu khác nhau mỗi lần, yêu cầu thứ sáu phải nhận 429 (nếu không, `TRUSTED_PROXY_HOPS` sai); `/docs` 404.

**(a) Cloudflare Tunnel:** chạy compose trên máy người dùng (cổng API đã gắn `127.0.0.1`, nên chỉ tunnel truy cập được); `cloudflared tunnel --url http://127.0.0.1:8000`; `TRUSTED_PROXY_HOPS=1`. Địa chỉ `trycloudflare.com` đổi mỗi lần chạy, nên muốn địa chỉ cố định phải dùng tunnel có tên (cần một tên miền); ghi giới hạn này cho người dùng.

**(b) Oracle Cloud Always Free:** máy ảo chạy compose; HTTPS qua một reverse proxy (ví dụ Caddy với tên miền miễn phí) làm proxy duy nhất, chỉ mở 80/443 ra ngoài và giữ cổng API trên loopback; `TRUSTED_PROXY_HOPS=1`. Cần ≥ 3 GB RAM (spike: đỉnh 2,08 GB). Kiểm trước khi thuê: máy Always Free mạnh nhất là ARM, nên chạy thử build `linux/arm64` của `docker/api.Dockerfile` (wheel `torch` CPU và các gói trong `uv.lock` phải có bản arm64) trước khi cam kết.

**(c) Cloud Run:** container duy nhất không có Qdrant đi kèm, nên dùng Qdrant local mode (spec 8): viết `app/api/local_mode.py` với `build_memory_retriever(settings: Settings, chunks_path: Path, vectors_path: Path) -> Retriever` (cùng mode, promote và collection như `default_retriever()`, `QdrantClient(":memory:")`, `ingestion.index.index_chunks`, vector lấy từ cache embedding qua `embed_with_cache`); chọn bằng một biến mới `QDRANT_MODE=memory` khai trong `.env.example`; index mỗi lần khởi động. Cần publish file cache embedding đã đo (khoảng 2,8 MB, sinh từ văn bản luật công khai) vào repo (cần người dùng xác nhận và cần mở băng `data/`), hoặc ship trong image. Test của bước này dùng `QdrantClient(":memory:")` (không phải server Qdrant) và `FakeEmbedder`, nên không cần marker. Triển khai `--max-instances=1`, bộ nhớ ≥ 4 GiB; `TRUSTED_PROXY_HOPS` đo bằng bài kiểm giả IP ở trên.

**(d) Hugging Face ZeroGPU:** chưa thể làm trước khoảng 14/01/2027 (tài khoản chưa đủ điều kiện). Khi tới hạn cần một plan riêng cho adapter Gradio; spike cho thấy CORS của Gradio chỉ trả localhost, nên khả năng cao phải gọi qua route handler phía server của Next.js.

---

## Sau khi mở băng

Mục này là nơi ghi thay đổi cần làm ở thư mục đóng băng; không làm trong luồng demo.
- [ ] Gộp phần điều phối của `app/rag/ask.py:51-62` với `app/api/` thành một hàm dùng chung (hiện hai nơi lặp cùng chuỗi `prepare_query` → `retrieve` → `generate`).
- [ ] `ingestion/index.py:182-183` và `ingestion/download_model.py:52-53` in nguyên `ValidationError`; dùng `settings_error_line` như `ask` (N13).
- [ ] `connect()` (`app/rag/store.py`) chỉ nhận `url=`, nên Qdrant local mode (Task 8c) phải dựng client ngoài `connect`; mở rộng nếu chọn (c) (N7).
- [ ] Cân nhắc đưa `ApiSettings` về `app/core/config.py`.

## Self-review

- **Phủ spec.** Mục 5.1 (thứ tự kiểm, SSE, bảng lỗi, trần, đồng thời, IP) → Task 1, 2, 4. 5.2 (articles, health, CORS, docs) → Task 2, 3. 5.3 (log) → Task 1, 4. Mục 6 → Task 5, 6. Mục 7 → Task 7. Mục 8 → Task 8. Mục 9 (danh sách test) → các danh sách test ở Task 1–6, 7; `git diff --stat` đóng băng → Task 4 Step 5 và A10. Mục 3.2 (dependency) → Task 0. Mục 3.1 → Global Constraints và "Sau khi mở băng".
- **Nhất quán kiểu.** `Pipeline`, `CHAT_K`, `Runtime`, `StartupResult`, `RequestRecord.error_type`, `ResultPayload.checked_at` được định nghĩa ở task đầu (Task 1–3) và dùng đúng tên ở Task 4–7.
- **Ngoài phạm vi, có chủ ý.** Không có nút đánh giá, viết lại câu hỏi nối tiếp, stream token, adapter Gradio, README, video.

## Spec cần cập nhật cho khớp plan

Đã ghi vào spec, mục 11 ("Bổ sung từ plan"). Không còn mâu thuẫn nào chưa giải quyết.
