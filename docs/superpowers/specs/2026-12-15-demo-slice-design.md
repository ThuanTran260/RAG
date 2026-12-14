# Luồng demo: API, giao diện Next.js và container chạy được ở mọi host (Design)

**Trạng thái** (15/12/2026): bản đã sửa theo review Opus (`.cache/orchestration/design-review/demo-report.md`: blocker B1–B9, dẫn chứng sai F1–F7, nit N1–N13).
- Người dùng giao việc duyệt cho reviewer Opus và người điều phối.
- Riêng bước deploy (mục 8) vẫn chờ người dùng quyết.

## 1. Mục đích

Luồng này nhắm tới ba tiêu chí ở `KE_HOACH_RAG.md` §1:

- mục 1: trích dẫn bấm vào xem được nguyên văn;
- mục 4: chạy bằng một lệnh `docker compose -f docker-compose.demo.yml up`;
- phần "link demo" của mục 5.

README và video của mục 5 không thuộc luồng này.

Người đọc CV mở link demo trước khi đọc README, nhưng hiện dự án chỉ có lệnh CLI. Vì vậy luồng này làm một bản demo mỏng chạy trọn từ đầu đến cuối, song song với phần đo Tuần 5 (spec `2026-11-29-week5-answer-eval-design.md`).

## 2. Mục tiêu, ngoài phạm vi, anti-goal

**Mục tiêu**

1. **API FastAPI trong `app/api/`,** gồm ba endpoint:
   - `GET /health`;
   - `POST /chat`: trả SSE theo từng bước;
   - `GET /articles/{number}`: trả nguyên văn một Điều.

   API gọi `prepare_query`, `retrieve` và `generate` đúng như lệnh `ask`, với cấu hình đã đo: dense, promotion số Điều, k = 5. Cấu hình này được kiểm lúc khởi động (5.2).
2. **Bảo vệ một API công khai:**
   - giới hạn kích thước body và độ dài câu hỏi;
   - giới hạn số câu theo IP;
   - đặt trần số lần gọi Gemini mỗi ngày;
   - lỗi trả về không lộ cấu hình;
   - CORS chỉ cho các origin đã khai.
3. **Giao diện Next.js trong `web/`:**
   - ô hỏi;
   - hiển thị tiến trình;
   - câu trả lời có các chip `[S#]`;
   - thẻ trích dẫn bấm vào mở nguyên văn Điều;
   - các cảnh báo mà `ask` đang in;
   - các trạng thái từ chối, quá giới hạn và lỗi.
4. **`docker-compose.demo.yml` gồm ba service `api`, `qdrant`, `web`.** Từ một bản clone mới, có `.env` chứa khóa Gemini, chạy `docker compose -f docker-compose.demo.yml up` là dùng được. `docker-compose.yml` của dev giữ nguyên. Lần đầu có thể mất vài phút để tải model và index.
5. **Container `api` không gắn với host nào:**
   - cấu hình đi qua biến môi trường;
   - cổng lấy từ `PORT`;
   - có health check;
   - chỉ báo sẵn sàng sau khi đã nạp model và kiểm cấu hình.

**Ngoài phạm vi**

- Viết lại câu hỏi nối tiếp theo lịch sử hội thoại (Tuần 6). Việc này đổi câu truy vấn nên phải có phép đo riêng.
- Nút đánh giá hữu ích hay không, trang thống kê.
- Stream từng token. `generate` trả về một JSON có cấu trúc qua một lần gọi, nên SSE chỉ gửi theo bước.
- Adapter Gradio cho Hugging Face ZeroGPU. Tài khoản chỉ đủ điều kiện từ khoảng 14/01/2027.
- Mọi sửa đổi trong các thư mục đóng băng (3.1).
- Deploy công khai (mục 8). Đây là một task riêng.

**Anti-goal** (làm thế này thì xem như thất bại, dù chạy được):

- Khóa Gemini đi tới trình duyệt, nằm trong code của `web/`, hoặc xuất hiện trong image, log hay phản hồi lỗi.
- Demo trả lời bằng một cấu hình khác với cấu hình đã đo: đổi prompt, k, mode, model, hay đọc nhầm `.env`.
- Một người dùng hoặc một bot tiêu hết quota Gemini của chủ dự án.
- Câu trả lời hiển thị trích dẫn mà không cho xem nguyên văn đoạn luật được trích, hoặc bỏ mất các cảnh báo mà `ask` đang in.
- Luồng demo làm hỏng một lần chạy của Tuần 5, ví dụ dừng hay ghi đè Qdrant của checkout chính.

## 3. Ràng buộc

### 3.1. Đóng băng các thư mục đo đạc

Phần đo của Tuần 5 phải chạy đúng cấu hình đang ship.

- Từ lúc duyệt spec này cho tới khi kết quả 8.1.1 của Tuần 5 (lần chạy `ask` trên 127 câu) được commit, luồng demo không sửa file nào trong `app/rag/`, `app/core/`, `ingestion/`, `eval/` và `data/`.
- Sau mốc đó, chỉ `eval/` mở băng. `app/rag/`, `app/core/`, `ingestion/` và `data/processed/` vẫn đóng băng cho tới khi các lần chạy 8.1.2 và 8.1.3 của giai đoạn 2 Tuần 5 được commit (spec Tuần 5, mục 8.5). Trong suốt thời gian đó, không phiên bản package nào đang có trong `uv.lock` được đổi hay xóa.
- Thay đổi cần làm ở các thư mục đóng băng được ghi vào mục "Sau khi mở băng" của plan. Mục này đã có các việc sau:
  - gộp phần điều phối của `ask.py` với `app/api/`;
  - `ingestion/index.py:182-183` và `ingestion/download_model.py:52-53` in nguyên `ValidationError` (N13);
  - `connect()` (`app/rag/store.py`) chỉ nhận `url=` (N7).
- Cấu hình mới của API nằm trong `ApiSettings(BaseSettings)` ở `app/api/`, không nằm trong `app/core/config.py`. `ApiSettings` đọc cùng `.env`, đặt `extra="ignore"`. `tests/conftest.py` cô lập biến môi trường của nó giống `SETTINGS_ENV_NAMES`.

### 3.2. Các ràng buộc khác

- Repo **public**. Khóa chỉ đọc từ môi trường (`LLM_API_KEY`). Mọi biến mới khai trong `.env.example` kèm giá trị mặc định.
- Pipeline tự viết, không dùng LangChain hay LlamaIndex (`AGENTS.md`). Rate limit và SSE cũng tự viết, không thêm thư viện.
- **Dependency.** Người điều phối thêm dependency một lần ở checkout chính trước khi giao việc (`CLAUDE.md`, mục "Song song"):
  - `uv add --group api fastapi uvicorn`;
  - `uv add --dev httpx`.

  Việc này làm trước lần chạy 8.1.1 của Tuần 5. Sau đó người điều phối kiểm `git diff uv.lock`: chỉ được thêm package, không được đổi phiên bản nào đang có, vì Tuần 5 đo trong cùng venv (spec Tuần 5, mục 8.5).
- Text tiếng Việt chuẩn hóa NFC. Console Windows không dùng UTF-8 phải chạy được.
- Văn bản pháp lý hiển thị lấy từ dữ liệu (`data/processed/`, payload Qdrant), không lấy từ chữ do mô hình viết.
- **Không đụng Qdrant của checkout chính.** Stack demo nằm trong file riêng `docker-compose.demo.yml`, đầu file đặt `name: ragdemo`, nên project compose, volume và network của nó tách khỏi stack dev. Phần nghiệm thu chạy ở worktree riêng. Service `qdrant` của demo không publish cổng ra máy chủ, chỉ `api` nói chuyện với nó. Lúc Tuần 5 có thể đang chạy, không được dừng, khởi động lại hay chiếm `127.0.0.1:6333` của checkout chính.

## 4. Hiện trạng đã kiểm chứng (15/12/2026, `main` tại `ea99cc6`, đã đối chiếu lại bởi review Opus)

- **`app/api/`** chỉ có `.gitkeep`. `.gitignore` đã có `node_modules/` và `.next/`.
- **Truy xuất:**
  - `default_retriever()` có `lru_cache` và dùng `LazyEmbedder` (`app/rag/retriever.py:283-293`), nên một tiến trình nạp model đúng một lần.
  - `retrieve()` (`:296-299`) gọi `prepare_query` trước. `prepare_query` (`:82-89`) chỉ chuẩn hóa NFC, strip, và từ chối câu rỗng hoặc k < 1; nó không giới hạn độ dài.
- **Cấu hình.** `default_retriever()` và client LLM đọc `RETRIEVAL_MODE`, `ARTICLE_PROMOTION`, `QDRANT_COLLECTION`, `EMBEDDING_MODEL`, `LLM_MODEL` từ môi trường (`app/core/config.py:42-55`).
- **Kết quả sinh câu trả lời:**
  - `GenerationResult` (`app/rag/generate.py:69-77`) có `status` ∈ {`answered`, `insufficient`}, `reason`, `claims`, `sources`, `unsupported_articles`, `retrieved`.
  - `CitedSource` (`:60-66`) có `source_id`, `chunk_id`, `label`, `article_title`, `text`, `score`, và **không có** số Điều. Số Điều lấy từ `retrieved` theo `chunk_id`.
  - `render_result` in cảnh báo cho từng `unsupported_articles`, cùng `VERIFICATION_NOTICE` và `DISCLAIMER` (`:262-284`).
- **Lỗi lộ chi tiết.** `build_llm_client` (`app/rag/llm.py:195`) báo `LLMConfigError` khi thiếu khóa. `LLMRequestError` có text nhắc tên `LLM_API_KEY` (`llm.py:145`). `qdrant_errors` đưa URL vào thông báo lỗi (`app/rag/store.py`).
- **Torch.** `pyproject.toml` chuyển torch sang index `pytorch-cu126` cho Linux và Windows. `uv.lock` khóa `torch 2.14.1+cu126` cùng các wheel `nvidia-*-cu12`. Vì vậy `uv sync` trên Linux cài torch CUDA, nặng vài GB.
- **`.env.example`** đặt `QDRANT_URL=http://127.0.0.1:6333`. Trong container, địa chỉ này trỏ vào chính container.
- **`index_chunks`** xóa collection rồi tạo lại (`ingestion/index.py:88-90`). Collection dense không có dấu hiệu nào cho biết đã index xong.
- **`data/processed/articles.jsonl`** (đã commit) có 220 bản ghi, Điều 1 tới 220 liền nhau. Các khóa: `article, article_title, chapter, chapter_title, checked_at, doc_id, doc_no, doc_title, id, section, section_title, source_no, text`, trong đó `text` gồm dòng tiêu đề, phần dẫn và mọi Khoản. Không có trường `intro` hay `clauses` riêng.
- **Rủi ro từ Tuần 4.** NFC chạy chậm theo bình phương: 2,6–4,6 s ở 100 nghìn ký tự, 19,6 s ở 200 nghìn ký tự, và đường truy xuất chuẩn hóa NFC tới 3 lần (`.cache/orchestration/week4/final-review/report.md`). Ở 10 nghìn ký tự chỉ mất 0,016 s, nên giới hạn 1000 ký tự chặn được. Câu dài nhất trong bộ 127 câu có 209 ký tự.

## 5. Thiết kế API

### 5.1. `POST /chat`

- **Body:** `{"question": "..."}`. Model của body cấm trường thừa, nên client gửi `k` sẽ nhận 422. k cố định bằng 5.
- **Kiểm tra theo thứ tự rẻ trước.** Mỗi bước sai trả JSON lỗi kèm mã HTTP, không mở stream:
  1. `Content-Length` thiếu hoặc lớn hơn `MAX_BODY_BYTES` (mặc định 8192), hoặc body đọc dần vượt mức đó: trả 413, trước khi parse JSON.
  2. Độ dài thô của câu hỏi (trước NFC) lớn hơn `MAX_QUESTION_CHARS` (mặc định 1000): trả 422.
  3. Câu rỗng sau khi strip: trả 422. `InvalidQueryError` cũng trả 422.
  4. Giới hạn theo IP: trả 429 kèm `Retry-After`. Với giới hạn theo ngày, `Retry-After` là số giây tới 00:00 UTC.
  5. Semaphore đồng thời (`MAX_CONCURRENT_CHATS`, mặc định 2): trả 503 kèm `Retry-After`. Yêu cầu bị 503 không trừ quota của IP.
- **Sau đó mở stream** với các header `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache`, `X-Accel-Buffering: no`. Mỗi khung SSE có dạng `event: <tên>\ndata: <json, ensure_ascii=False>\n\n`. Các sự kiện:
  - `stage`: `{"stage": "retrieving"}`, rồi `{"stage": "generating"}`.
  - `result`: một model phản hồi riêng của API, vì `search_only` không phải một `status` của `GenerationResult`. Model gồm:
    - `status` ∈ {`answered`, `insufficient`, `search_only`};
    - `reason`;
    - `claims`;
    - `sources`: mỗi nguồn có `source_id`, `chunk_id`, `label`, `article_title`, `text`, `article`; `article` lấy từ `retrieved` theo `chunk_id`;
    - `unsupported_articles`;
    - `notice`, `disclaimer`: lấy `VERIFICATION_NOTICE` và `DISCLAIMER` bằng import từ `app.rag.generate`, không gõ lại.

    Bỏ điểm số và danh sách `retrieved`.
  - `error`: `{"code": "...", "message": "<câu tiếng Việt chung chung>"}`.
  - Mỗi stream kết thúc bằng đúng một `result` hoặc một `error`.
- **Cách gọi pipeline.** Đúng như `app/rag/ask.py:51-62`:
  1. `query = prepare_query(question, 5)`;
  2. `contexts = retrieve(query, 5)`;
  3. `generate(query, contexts, client)`, với `client` dựng một lần lúc khởi động bằng `build_llm_client(settings)`.

  Phần sync chạy trong threadpool.
- **Bảng ánh xạ lỗi.** Không bao giờ dùng `str(error)` cho phản hồi hay log:

  | Lỗi | Kết quả |
  |---|---|
  | `InvalidQueryError` | 422 (trước stream) |
  | `QdrantUnavailableError`, `CollectionNotIndexedError`, `InvalidCollectionDataError`, `EmbeddingModelUnavailableError`, `UnexpectedResponse` | `error{code: "search_unavailable"}` |
  | `LLMRateLimitError` | `llm_busy` |
  | Các `LLMError` khác | `llm_unavailable` |
  | `AnswerValidationError` | `invalid_answer` |
  | `GenerationInputError` và mọi lỗi khác | `internal` |

  Log chỉ ghi `type(error).__name__` và `code`.
- **Trần mỗi ngày** (`LLM_DAILY_CAP`, mặc định 300, theo ngày UTC):
  - Bộ đếm tính số lần gọi Gemini, không tính số request. Bộ đếm được giữ chỗ dưới khóa trước khi gọi `generate`, và không bao giờ trả lại: lần gọi lỗi, sai luật hay bị bỏ dở vẫn tính.
  - Khi đã đạt trần, API không gọi Gemini mà gửi `result` với `status: "search_only"`, kèm 5 chunk truy xuất được (nhãn từ `source_label`, nguyên văn) và một thông báo.
  - Bộ đếm nằm trong bộ nhớ nên reset khi khởi động lại. Vì vậy deploy phải chạy một instance (mục 8).
- **Đồng thời.** Slot semaphore chỉ được trả khi luồng xử lý chạy xong, không trả khi client ngắt kết nối. Một lời gọi sync không hủy được, nên client ngắt cũng không giải phóng chỗ.
- **Giới hạn theo IP** (mặc định 5 câu mỗi phút và 30 câu mỗi ngày, đổi được bằng biến môi trường; bộ đếm trong bộ nhớ):
  - uvicorn chạy với `--no-proxy-headers`. Chỉ app đọc `X-Forwarded-For`, và chỉ khi `TRUSTED_PROXY_HOPS` > 0. Khi đó lấy phần tử thứ N từ phải sang; header có ít hơn N phần tử thì dùng IP của socket. Tài liệu deploy ghi rõ: khi `TRUSTED_PROXY_HOPS` > 0, cổng API chỉ được mở cho proxy.
  - Địa chỉ IPv6 gom theo dải /64.
  - Mục của IP đã hết hạn (cũ hơn một ngày) bị xóa định kỳ, ví dụ mỗi khi có request.
  - Preflight CORS (`OPTIONS`) không bị tính.
- **Thứ tự cố định:** kích thước body → độ dài → câu rỗng → giới hạn theo IP → semaphore → mở stream → giữ chỗ trần → `generate`.

### 5.2. Các endpoint khác

- **`GET /articles/{number}`:**
  - `number` từ 1 tới 220, ngoài khoảng trả 404.
  - Trả bản ghi của `articles.jsonl` gồm `article, article_title, chapter, chapter_title, section, section_title, text, checked_at, doc_no, source_no`.
  - Không tách lại Khoản. Giao diện hiển thị `text` giữ nguyên xuống dòng.
  - File được nạp một lần lúc khởi động thành dict theo `article`.
- **`GET /health`:**
  - Trả 503 `{"ready": false}` khi chưa sẵn sàng; trả 200 `{"ready": true}` khi sẵn sàng. Không trả tên collection.
  - **Lúc khởi động,** API kiểm các điều kiện sau: `retrieval_mode == "dense"`, `article_promotion is True`, `embedding_model == "BAAI/bge-m3"`, `llm_provider == "gemini"`, `llm_model == "gemini-3.5-flash-lite"`, và `build_llm_client` chạy được.
    - Có điều kiện sai thì `/health` giữ 503, và log ghi tên setting bị sai, không ghi giá trị.
    - Sau đó API làm nóng: gọi `default_retriever()` (chính instance đã cache) với một câu cố định nằm ngoài `eval/questions.jsonl`.
- **CORS:** chỉ các origin trong `CORS_ORIGINS`, không cho credentials. Mặc định là `http://localhost:3000,http://127.0.0.1:3000`. Khi deploy, chỉ thêm domain production của Vercel, không thêm URL preview.
- **Trang tài liệu tự sinh:** `/docs`, `/redoc` và `/openapi.json` tắt, trừ khi `API_DOCS=true`.

### 5.3. Log

Mỗi request ghi một dòng JSON ra stdout, gồm:
- thời điểm;
- mã kết quả và `code`;
- thời gian từng bước (`embed_and_search_ms`, `llm_ms`, `total_ms`);
- id các chunk truy xuất;
- `status`;
- độ dài câu hỏi.

Câu hỏi chỉ được ghi khi `LOG_QUESTIONS=true`, mặc định `false`. Log không bao giờ chứa khóa hay chuỗi exception.

## 6. Thiết kế giao diện (`web/`, Next.js)

- **Một trang.** Gọi API bằng `fetch` và đọc stream SSE từ phản hồi `POST`; không dùng `EventSource`. Bộ đọc SSE phải xử lý được khung bị cắt giữa hai lần đọc và dòng kết thúc bằng CRLF.
- **Cấu hình.** URL của API lấy từ `NEXT_PUBLIC_API_URL`. Biến này được chèn vào lúc build và chạy trong trình duyệt, nên phải là địa chỉ mà trình duyệt thấy được. Code của `web/` không chứa bí mật.
- **Các trạng thái hiển thị:**
  - đang truy xuất, đang sinh câu trả lời;
  - đã trả lời: mỗi khẳng định kèm chip `[S#]`, bấm chip thì cuộn tới thẻ nguồn;
  - `insufficient`;
  - `search_only`: các đoạn luật liên quan, kèm thông báo hết quota hôm nay;
  - 413, 422, 429, 503 và lỗi mạng.
- **Thẻ nguồn:** nhãn, tên Điều và nguyên văn chunk. Nút "Xem toàn văn Điều" gọi `GET /articles/{number}` và mở `text` trong một khung (`white-space: pre-wrap`).
- **Cảnh báo:**
  - Với mỗi số trong `unsupported_articles`, hiện: "Câu trả lời nhắc Điều N không có trong các nguồn đã truy xuất; hãy đối chiếu."
  - Luôn hiện `notice` và `disclaimer` lấy từ API.
  - Cạnh cảnh báo ghi ngày cập nhật dữ liệu (`checked_at`, `KE_HOACH_RAG.md` §7).

```text
┌──────────────────────────────────────────────┐
│ Hỏi đáp Bộ luật Lao động 2019                 │
│ [ <câu hỏi>                          ] [Hỏi] │
│ ✓ Đã truy xuất   ● Đang soạn câu trả lời…    │
│ <khẳng định 1> [S1]                          │
│ ┌ S1 · <nhãn Điều/Khoản> · <tên Điều> ──────┐│
│ │ <nguyên văn chunk>          [Toàn văn Điều]││
│ └───────────────────────────────────────────┘│
│ <notice> · <disclaimer> · Dữ liệu: <ngày>    │
└──────────────────────────────────────────────┘
```

## 7. Docker Compose

**Service `api`:**
- **Cài torch bản CPU, không dùng `uv sync`.** Image chạy `uv export --frozen --no-dev --no-hashes` kèm `--no-emit-package` cho `torch`, mọi package `nvidia-*` và `triton`. Sau đó cài `torch==2.14.1` từ `https://download.pytorch.org/whl/cpu` trước, rồi mới cài phần đã export. `pyproject.toml` và `uv.lock` giữ nguyên. Nghiệm thu: chạy `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"` trong image phải in `2.14.1+cpu False`.
- **Entrypoint.** Chạy `python -m ingestion.download_model`, cache Hugging Face nằm trên named volume (`HF_HOME=/models`). Sau đó kiểm collection:
  - chưa có collection: chạy `python -m ingestion.index` đúng một lần, với cache embedding trên volume;
  - có collection và `count == 676` (bằng số dòng của `data/processed/chunks.jsonl`): bỏ qua bước index;
  - có collection với số điểm khác: **không** index lại, log một thông báo cố định và để `/health` ở 503. API không bao giờ xóa hay dựng lại một collection đã có.

  Xong các bước đó mới khởi động uvicorn.
- **Cấu hình môi trường.** `environment:` đặt `QDRANT_URL=http://qdrant:6333`; giá trị này ghi đè `env_file`. `env_file: .env` chỉ dành cho `api`, không đưa cho `web` hay `qdrant`.
- **Cổng và health check.** Publish `127.0.0.1:8000:8000`. Healthcheck dùng Python (`urllib`) vì image slim không có curl, với `start_period` đủ dài cho bước index bằng CPU.
- **Sai lệch số học.** Index được dựng lại bằng CPU trong container, nên vector có thể lệch nhỏ so với index đã đo, và thứ tự ở các ca gần hòa điểm có thể khác. `docs/demo.md` ghi rõ: "index dựng lại bằng CPU; cùng code, model và k".

**Service `qdrant`:** image `qdrant/qdrant:v1.20.1` (đúng phiên bản trong `docker-compose.yml` hiện tại), có volume riêng của project compose, không publish cổng.

**Service `web`:** build với build arg `NEXT_PUBLIC_API_URL=http://localhost:8000`, tức địa chỉ trình duyệt thấy được, không phải `http://api:...`. Chạy bản build production, publish `127.0.0.1:3000:3000`.

**`.dockerignore`** liệt kê ít nhất: `.env`, `.env.*` trừ `.env.example`, `data/raw/`, `.cache/`, `.venv/`, `web/node_modules`, `web/.next`, `qdrant_storage/`. Nghiệm thu: `docker compose -f docker-compose.demo.yml run --rm api ls -a /app /app/data` không thấy `.env` và không thấy `raw`.

**Việc phụ.** `docker-compose.yml` của dev giữ nguyên service `qdrant` và hai cổng `127.0.0.1:6333`, `127.0.0.1:6334`, vì CLI dev và Tuần 5 dùng chúng. Chỉ sửa ghi chú đã cũ (dòng nói api và web sẽ thêm ở Tuần 8) thành một dòng trỏ tới `docker-compose.demo.yml`. Khai báo mọi biến mới trong `.env.example` kèm mặc định: `MAX_QUESTION_CHARS`, `MAX_BODY_BYTES`, `LLM_DAILY_CAP`, `RATE_LIMIT_PER_MINUTE`, `RATE_LIMIT_PER_DAY`, `MAX_CONCURRENT_CHATS`, `TRUSTED_PROXY_HOPS`, `CORS_ORIGINS`, `LOG_QUESTIONS`, `API_DOCS`, `PORT`.

**Tiêu chí nghiệm thu.** Trong một worktree sạch:
1. chép `.env.example` thành `.env` rồi điền khóa;
2. chạy `docker compose -f docker-compose.demo.yml up`;
3. `http://localhost:3000` phải trả lời được một câu ngoài bộ đánh giá và hiện được nguyên văn Điều.

## 8. Deploy (task riêng, chờ người dùng quyết)

Phần này không nằm trong luồng code. Nó cần người dùng quyết ba việc, và phần tạo tài khoản, khai thẻ, cấu hình Secrets do người dùng làm theo một script hướng dẫn từng bước.

**Ba việc người dùng quyết:**
1. **Host cho `api`:**
   - (a) máy của người dùng qua Cloudflare Tunnel: miễn phí, không cần thẻ, chỉ chạy khi máy bật;
   - (b) Oracle Cloud Always Free: cần khai thẻ, phải tự lo HTTPS;
   - (c) Google Cloud Run với `--max-instances=1`: cần khai thẻ, có cold start;
   - (d) Hugging Face ZeroGPU từ khoảng 14/01/2027: cần thêm adapter Gradio.
2. **Dùng một khóa Gemini riêng cho demo.** Người điều phối và reviewer đề xuất: tạo khóa trong một project Google Cloud riêng, đặt quota mỗi ngày ở console. Đó là trần chi tiêu cứng duy nhất, vì trần trong bộ nhớ reset mỗi lần khởi động lại. Khóa riêng cũng giúp lưu lượng demo không gây lỗi 429 làm treo lần chạy T4 của Tuần 5.
3. **Thời điểm mở demo công khai.** Nếu dùng chung khóa thì chỉ mở sau khi 8.1.1 của Tuần 5 đã commit. Nếu dùng khóa riêng thì không phải chờ.

**Yêu cầu kỹ thuật khi deploy:**
- Vercel phục vụ HTTPS, nên API cũng phải có HTTPS để tránh lỗi mixed content.
- Chạy một instance.
- `TRUSTED_PROXY_HOPS` đặt theo proxy thật của host.
- `web` deploy lên Vercel (gói Hobby), `NEXT_PUBLIC_API_URL` trỏ tới domain HTTPS của API.

**Cỡ máy cần thuê.** Spike phase A (15/12/2026, `.cache/orchestration/spike-hf/phase-a-report.md`) đo được:

| Đại lượng | Giá trị |
|---|---|
| Đỉnh RAM | 2,08 GB |
| Khởi động tới khi sẵn sàng | 59,7 s |
| Embed truy vấn, lần đầu | 3,7 s |
| Embed truy vấn, các lần sau | 76 ms |
| Gemini mỗi câu | 1,8–3,8 s |

Lưu ý khi dùng các số này: spike chạy torch 2.13.0 trên Windows và dùng cache embedding của máy dev, chưa embed 676 chunk bằng CPU. Host cần ít nhất khoảng 3 GB RAM. Với host có cold start, người vào đầu tiên phải chờ khoảng 1 phút.

**Deploy một container (Qdrant local mode).** Spike cho thấy `Retriever` của dự án chạy được trên `QdrantClient(":memory:")`. Nếu deploy một container theo cách này, task deploy cần:
- dựng `Retriever` ngay trong `app/api` với cùng mode, promote và collection như `default_retriever()`;
- ship cache embedding trong image, hoặc publish file cache embedding đã đo (khoảng 2,8 MB, sinh từ văn bản luật công khai) để index đúng các vector đã đo;
- index mỗi lần khởi động.

## 9. Test và nghiệm thu

- **pytest cho `app/api`,** dùng `TestClient` với retriever và client LLM giả, không gọi Gemini hay Qdrant thật. Các ca cần test:
  - 413 kích thước body; trường thừa bị 422; độ dài đo trước NFC;
  - 429 kèm `Retry-After` (theo phút và theo ngày); 503 khi quá mức đồng thời, và yêu cầu bị 503 không trừ quota;
  - thứ tự sự kiện SSE, đúng một sự kiện kết thúc, đúng framing;
  - trần được giữ chỗ trước khi gọi và không trả lại khi lỗi; `search_only` khi đạt trần;
  - bảng ánh xạ lỗi: không lộ URL, tên biến hay chuỗi exception (test đánh dấu bằng một giá trị khóa giả và một URL giả);
  - CORS và preflight không bị tính quota;
  - `TRUSTED_PROXY_HOPS` (0, đủ N, thiếu phần tử); gom IPv6 theo /64; dọn mục đã hết hạn;
  - `/articles` ngoài khoảng; `/health` giữ 503 khi cấu hình sai (từng setting);
  - nguồn có `article` lấy đúng từ `retrieved`; `unsupported_articles` được giữ lại.
- **Test chạy thật:** một `POST /chat` thật với một câu ngoài bộ đánh giá. Test này gắn nhãn cả `integration` lẫn `llm` (cần `RAG_LIVE_LLM=1`, `tests/test_llm_live.py:24`) và cần người dùng xác nhận trước mỗi lần chạy.
- **`web`:**
  - `npm run lint`, `npm run build` và kiểm kiểu TypeScript phải sạch;
  - test cho bộ đọc SSE (khung bị cắt, CRLF) và các trạng thái hiển thị;
  - `NEXT_PUBLIC_*` không chứa bí mật.
- **Compose:** đạt tiêu chí ở mục 7, và các lệnh kiểm `torch.cuda.is_available()` cùng `ls -a` đều đạt.
- **Eval gate.** Luồng này không đụng truy xuất, prompt hay chunking. Reviewer kiểm bằng `git diff --stat main -- app/rag app/core ingestion eval data`, kết quả phải rỗng.

## 10. Phần để người xây dựng tự quyết

- Bố cục module trong `app/api/`, tên hàm private.
- Phiên bản Next.js và React. Chọn bản ổn định hiện tại, ghim chính xác trong lockfile.
- Thư viện test cho `web/` và cách style. Ưu tiên ít dependency.
- Cách đóng gói image `api` (multi-stage, chỗ đặt cache), miễn đạt các nghiệm thu ở mục 7.
- Câu chữ tiếng Việt của thông báo lỗi, miễn rõ nghĩa và không lộ chi tiết nội bộ.

## 11. Quyết định

- **Next.js trên Vercel cho `web`, backend là container FastAPI riêng:** người dùng chọn ngày 15/12/2026. Lý do tách backend: Vercel giới hạn bundle của Python function ở 500 MB, trong khi chỉ model bge-m3 đã khoảng 2,3 GB.
- **Host miễn phí:** người dùng muốn. Hugging Face ZeroGPU bị loại tới khoảng 14/01/2027 vì tài khoản mới tạo. Host và khóa riêng chờ người dùng quyết (mục 8).
- **Hai luồng song song:** người dùng chọn ngày 15/12/2026. Quy tắc đóng băng 3.1, đã nới thêm tới giai đoạn 2 của Tuần 5, là đề xuất của người điều phối và reviewer.
- **Index cho compose:** dựng lại bằng CPU trong container (người điều phối quyết, theo câu Q2 của review). Phương án dùng đúng vector đã đo để lại cho task deploy một container.
- **Các giá trị mặc định ở mục 5:** SSE theo bước, `search_only`, giới hạn theo IP, trần, kích thước body, độ dài câu, `LOG_QUESTIONS=false`, tắt trang `/docs`. Người điều phối quyết, đổi được bằng biến môi trường.
- **Cách duyệt:** người dùng yêu cầu Opus review rồi giao cho Sonnet làm (15/12/2026).
- **Bổ sung từ plan** (người điều phối chấp nhận ngày 15/12/2026; các mục 5.1 và 5.2 hiểu theo những điểm này):
  - `result` có thêm `checked_at` và `message` (thông báo của `search_only`, `null` ở hai trạng thái còn lại);
  - khi startup chưa xong, `/chat` trả 503 `not_ready` trước bước giới hạn theo IP;
  - `/health` kiểm thêm số điểm của collection bằng 676, và danh sách cấu hình kiểm khi khởi động có `qdrant_collection`.
- **File compose riêng cho demo** (`docker-compose.demo.yml`, `name: ragdemo`): người điều phối quyết ngày 15/12/2026, sau khi plan chỉ ra rằng bỏ cổng 6333 khỏi `docker-compose.yml` sẽ làm gãy CLI dev và Tuần 5 sau khi merge. Phương án override bị git-ignore bị loại vì checkout chính sẽ mất cổng nếu thiếu file override.

## 12. Nguồn

- `KE_HOACH_RAG.md` §1, §3, §5 Tuần 6–8, §7.
- [Vercel: Python functions bundle limit 500MB](https://vercel.com/changelog/python-vercel-functions-bundle-size-limit-increased-to-500mb).
- [HF ZeroGPU docs](https://huggingface.co/docs/hub/spaces-zerogpu).
- Review Opus: `.cache/orchestration/design-review/demo-report.md`; spike: `.cache/orchestration/spike-hf/phase-a-report.md`.
- Spec Tuần 5 `docs/superpowers/specs/2026-11-29-week5-answer-eval-design.md` (mục 8.5).
