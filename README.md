# Trợ lý tra cứu pháp luật lao động (RAG)

Hỏi đáp tiếng Việt về Bộ luật Lao động 2019 (45/2019/QH14), trả lời kèm trích dẫn Điều/Khoản gốc.

Hệ thống dùng RAG (retrieval-augmented generation, thuật ngữ của Lewis và cộng sự, NeurIPS 2020, https://arxiv.org/abs/2005.11401) theo nghĩa rộng, không fine-tune mô hình như bài báo gốc: truy xuất các chunk liên quan, yêu cầu mô hình ngôn ngữ chỉ trả lời dựa trên các chunk đó và gắn mã nguồn `[S#]` cho từng khẳng định, rồi hệ thống hiển thị nhãn Điều/Khoản và nguyên văn của các chunk được trích, lấy từ dữ liệu chứ không từ văn bản mô hình viết.

> Thông tin chỉ mang tính tham khảo, không thay thế tư vấn pháp lý. Câu trả lời do mô hình ngôn ngữ (AI) tạo ra, có thể sai; hãy đối chiếu với nguyên văn Điều/Khoản được trích.

**Trạng thái:** xong Tuần 1–4: dữ liệu và chunking, Qdrant và truy xuất dense, lệnh `ask` sinh câu trả lời có trích dẫn, bộ đánh giá 127 câu cùng baseline dense, và thử nghiệm hybrid search cùng promotion số Điều (Tuần 4 giữ dense, bật promotion). Tuần 5 giai đoạn 1 đã đo chất lượng câu trả lời trên bộ 127 câu đóng băng: M5 = 100/102 (Opus chấm so với đáp án; trích đúng Điều đo tự động), xem mục [Chất lượng câu trả lời](#chất-lượng-câu-trả-lời). Giai đoạn 2 (khớp nguồn M2, M3 và phép thử bỏ đáp án P1) chưa đo. Kế hoạch chi tiết xem tại [KE_HOACH_RAG.md](KE_HOACH_RAG.md).

## Cách chạy

```bash
uv sync --locked
uv run python -m ingestion.download_model
docker compose up -d qdrant
uv run python -m ingestion.index
uv run python -m ingestion.index --hybrid
uv run python -m app.rag.search "Thử việc tối đa bao lâu?"
uv run python -m app.rag.ask "Thử việc tối đa bao lâu?"
uv run pytest
uv run pytest -m model
uv run pytest -m server
```

- `uv run python -m ingestion.build --sample 20` ghi `data/processed/articles.jsonl` và `data/processed/chunks.jsonl`, in thống kê và 20 chunk mẫu để kiểm tra bằng mắt.
- `uv run python -m ingestion.download_model` là bước tải model một lần trước khi index: dùng `EMBEDDING_MODEL` (mặc định `BAAI/bge-m3`), cần internet, không cần Qdrant và không nhúng hay ghi vector. Lệnh này khởi tạo model trên CPU để tải các file cần thiết, tắt việc transformers tự tải thêm bản safetensors chạy nền (chỉ trong tiến trình lệnh), rồi kiểm tra tokenizer có từ vựng; nếu mạng đứt giữa chừng và cache thiếu file từ vựng, lệnh báo lỗi và thoát mã 1 thay vì báo thành công. Có thể hiện tiến trình và mất vài giây khởi tạo, cộng thêm thời gian tải tùy đường truyền.
- `index` và `search` chỉ nạp snapshot model đã có trên máy, không liên hệ Hugging Face Hub và không hiện thanh tiến trình nạp trọng số; chúng vẫn cần kết nối Qdrant và vẫn mất thời gian khởi tạo CPU/GPU. Có thể đặt `EMBEDDING_MODEL` thành đường dẫn tới thư mục model cục bộ. Nếu cache thiếu trọng số hoặc tokenizer không có từ vựng (chỉ còn token đặc biệt, thường do lần tải bị ngắt), lệnh báo lỗi và hướng dẫn chạy `uv run python -m ingestion.download_model`, không tự tải ngầm. Kiểm tra từ vựng chỉ xác nhận tokenizer có token ngoài token đặc biệt; nó không phát hiện file từ vựng sai hay hỏng.
- `uv run python -m ingestion.index` nhúng 676 chunk bằng `BAAI/bge-m3` và nạp vào Qdrant; lần chạy thật in `points: 676` và `dimension: 1024`. Chạy lại lệnh này cho cùng kết quả (embedding được cache ở `.cache/embeddings/<model_key>.npz`).
- `uv run python -m ingestion.index --hybrid` dựng collection dense + BM25 mà `--retriever sparse|hybrid` của `eval.run_eval` đọc, và giữ nguyên collection chỉ có dense.
- `uv run python -m app.rag.search "<câu hỏi>"` in 5 chunk gần nhất kèm điểm cosine.
- `search` và `ask` mặc định truy xuất dense kèm promotion số Điều: câu hỏi nêu số Điều của Bộ luật này được đưa chunk của Điều đó lên đầu (tối đa 3 chunk, không đưa khi `-k` ≤ 2), nên khi đó thứ tự không theo điểm. Đổi bằng biến `RETRIEVAL_MODE` (`dense`, `sparse`, `hybrid`) và `ARTICLE_PROMOTION` (`true`, `false`; `sparse` cần `false`); `sparse` và `hybrid` cần chạy `uv run python -m ingestion.index --hybrid` trước.
- Với các lỗi vận hành được xử lý, `index` và `search` in lý do lên stderr, trả mã thoát 1 và không in gì ra stdout; lỗi cấu hình hoặc lần index bị ngắt có thể có thêm dòng chi tiết. Các lỗi gặp thường: Qdrant chưa chạy, collection chưa có hoặc đang rỗng (chạy `uv run python -m ingestion.index`), dữ liệu trong collection lệch schema chunk hiện tại (index lại), Qdrant trả HTTP 4xx (kiểm tra `QDRANT_URL`, quyền truy cập, `QDRANT_COLLECTION` và `EMBEDDING_MODEL`). Lỗi lập trình không bị che và vẫn có traceback.
- `uv run pytest` (mặc định) bỏ qua test `integration`. `uv run pytest -m model` cần model, không cần Docker. `uv run pytest -m server` cần Qdrant đang chạy, không cần model.
- Dữ liệu Qdrant nằm trong named volume `qdrant_storage`: sau `docker compose down` (không `-v`) rồi `docker compose up -d qdrant`, collection vẫn còn 676 điểm. Không dùng `docker compose down -v` nếu muốn giữ dữ liệu.

Muốn chủ động cập nhật model, chạy lại `uv run python -m ingestion.download_model`: lệnh liên hệ Hub và có thể cập nhật snapshot cache sang trọng số mới dưới cùng tên model. Sau khi đổi trọng số hoặc reset cache model rồi tải lại, xóa file vector `.cache/embeddings/<model_key>.npz` tương ứng và chạy lại `uv run python -m ingestion.index` trước khi tìm kiếm. Hệ thống chưa tự phát hiện thay đổi phiên bản trọng số; tên collection và cache vector vẫn dựa trên tên model (xem hạn chế 8).

## Sinh câu trả lời (`ask`)

Cấu hình LLM nằm trong `.env` (sao chép từ `.env.example`, không commit) hoặc biến môi trường:

- `LLM_PROVIDER` (mặc định `gemini`, hiện chỉ hỗ trợ `gemini`).
- `LLM_API_KEY` (không có mặc định; không commit, không ghi vào log hay brief).
- `LLM_MODEL` (mặc định `gemini-3.5-flash-lite`).

`uv run python -m app.rag.ask "<câu hỏi>" [-k N]` chạy theo thứ tự: kiểm tra câu hỏi và `k` (mặc định 5, tối đa 8), đọc cấu hình, dựng client LLM, truy xuất `k` chunk dense như `search`, rồi gọi LLM tối đa một lần (không gọi khi truy xuất không có chunk nào). Thiếu khóa thì dừng trước khi nạp model embedding hay gọi Qdrant. Vì có bước truy xuất, `ask` vẫn cần model embedding trong cache cục bộ (`uv run python -m ingestion.download_model`) và Qdrant đang chạy (`docker compose up -d qdrant`) với collection đã index.

- Client: Gemini `gemini-3.5-flash-lite` qua Interactions API với `store=False`, timeout 30 giây, tối đa 4096 token đầu ra (gồm token suy nghĩ), `thinking_level` `minimal`, một request cho mỗi câu hỏi, không retry, không fallback. Chi tiết SDK chỉ nằm ở `app/rag/llm.py`.
- Mô hình chỉ trả JSON gồm `status` (`answered` hoặc `insufficient`) và `claims` (tối đa 6 khẳng định, mỗi khẳng định tối đa 3 mã nguồn `S1`, `S2`...). Mã nguồn, nhãn Điều/Khoản, tiêu đề Điều và nguyên văn đều do hệ thống lấy từ metadata của chunk, không lấy từ văn bản mô hình viết.
- Đầu ra khi `answered`: danh sách khẳng định kèm `[S#]`, mục `Căn cứ:` (nhãn, tiêu đề Điều, id chunk, điểm cosine, nguyên văn chunk), dòng `Cảnh báo` cho mỗi số Điều mà câu trả lời nhắc nhưng không có trong các nguồn đã truy xuất, rồi lưu ý đối chiếu và tuyên bố tham khảo. Khi `insufficient` hoặc truy xuất không có chunk, in một câu từ chối cố định.
- Lỗi vận hành in lên stderr và trả mã thoát 1: câu hỏi hoặc `k` không hợp lệ; Qdrant hoặc model embedding không dùng được; cấu hình sai (`invalid settings: <TÊN BIẾN>...`, chỉ tên biến, không in giá trị); lỗi LLM (`LLM: ...`, thông báo đã làm sạch); phản hồi vi phạm hợp đồng (`invalid model answer: <mã>`, không in văn bản mô hình).
- Khi chưa có khóa, lệnh `uv run python -m app.rag.ask "..."` in đúng một dòng `LLM: LLM_API_KEY is not configured` lên stderr và thoát mã 1, trước khi truy xuất (điều phối viên chạy thực tế ngày 15/11/2026).

### Chính sách dữ liệu

- `ask` gửi câu hỏi và nội dung các chunk đã truy xuất tới Google Gemini API.
- Theo trang pricing ngày 15/11/2026 mà kế hoạch dựa vào, free tier có thể dùng nội dung để cải thiện sản phẩm của Google. `store=False` là một thiết lập khác và không chứng minh việc loại trừ đó.
- Không nhập thông tin cá nhân vào câu hỏi.

### Smoke test LLM thật

`uv run pytest` mặc định không gọi nhà cung cấp LLM: `addopts` loại marker `llm` khỏi lần chạy không có `-m` tường minh (với `-m` tường minh, hai test vẫn được chọn nhưng bị bỏ qua nếu thiếu `RAG_LIVE_LLM=1`). Chỉ khi đặt `RAG_LIVE_LLM=1` thì `tests/test_llm_live.py` mới được phép gửi request; ngoài ra cần `LLM_API_KEY`. Mỗi lần chạy gửi tối đa 2 request (mỗi test một request, không retry) tới nhà cung cấp trả phí theo mô tả marker `llm`. PowerShell:

```powershell
$env:RAG_LIVE_LLM = "1"; uv run --locked pytest -m llm tests/test_llm_live.py -q -rs; Remove-Item Env:RAG_LIVE_LLM
```

```bash
RAG_LIVE_LLM=1 uv run --locked pytest -m llm tests/test_llm_live.py -q -rs
```

Smoke chỉ kiểm tra hợp đồng kỹ thuật (JSON đúng schema nhỏ; kết quả `generate` trên chunk `45-2019-QH14:d1` thỏa hợp đồng nhãn và nguyên văn), không kiểm tra ý nghĩa pháp lý hay chất lượng. Lần chạy thật đầu tiên là ngày 15/11/2026 với `gemini-3.5-flash-lite` (free tier): smoke 2 test đều qua; kết quả ghi ở `eval/results.md`.

## Kết quả

- 220 Điều, 676 chunk.
- Độ dài `text` của chunk (nhỏ nhất / trung vị / lớn nhất): 11 / 189,5 / 4.512 ký tự.

## Truy xuất thử

Kết quả của `uv run python -m app.rag.search` trên Qdrant thật (collection `labor_law_vn__baai-bge-m3--d790e737453c`, 676 điểm, cosine). Đây là kiểm tra bằng mắt trên 7 câu chọn tay, chưa đo recall.

| Câu hỏi | Kết quả đứng đầu | Điểm | Điều mong đợi trong top 5 |
|---|---|---|---|
| Thử việc tối đa bao lâu? | `45-2019-QH14:d25:k1` | 0,7258 | Điều 25, hạng 1 |
| Người lao động muốn nghỉ việc phải báo trước bao nhiêu ngày? | `45-2019-QH14:d36:k2` | 0,7071 | Điều 35, hạng 3 |
| Nghỉ thai sản được mấy tháng? | `45-2019-QH14:d139:k1` | 0,7405 | Điều 139, hạng 1 |
| Một năm được nghỉ phép bao nhiêu ngày? | `45-2019-QH14:d113:k1` | 0,7166 | Điều 113, hạng 1 |
| Làm thêm giờ được trả lương như thế nào? | `45-2019-QH14:d98:k1` | 0,7740 | Điều 98, hạng 1 |
| Tuổi nghỉ hưu là bao nhiêu? | `45-2019-QH14:d169:k2` | 0,7171 | Điều 169, hạng 1 |
| Cách nấu phở bò ngon (ngoài phạm vi) | `45-2019-QH14:d93:k1` | 0,3439 | không có |

## Đánh giá truy xuất

```powershell
uv run python -m eval.run_eval [--out eval/runs/<ngày>-<nhãn>.jsonl] [--label "<thay đổi>"] [--retriever dense|sparse|hybrid] [--collection default|hybrid] [--promote] [--reference <run>]
```

`--reference <run>` in thêm mục 7 của báo cáo: so sánh lần chạy này với run đó.

Không có cờ truy xuất (`--retriever`, `--collection`, `--promote`), `run_eval` đo đúng cấu hình `search` và `ask` đang dùng (mặc định có promotion, nên cũng gọi thêm `retrieve` dense cho mục 4); có bất kỳ cờ nào trong ba cờ đó thì cờ thiếu nghĩa là dense, collection mà chế độ đó cần và promotion tắt.

Lệnh cần Qdrant đang chạy và model embedding trong cache cục bộ. Mỗi câu gọi `retrieve` một lần với `k = 10`; khi cấu hình được đo là sparse, hybrid hoặc có promotion, mỗi câu gọi thêm `retrieve` dense một lần để lấy điểm cosine top-1 cho mục 4 của báo cáo. Không gọi LLM.

- **Bộ câu** `eval/questions.jsonl` (127 câu): 45 cặp câu trực tiếp / câu đời thường có cùng đáp án, 12 câu nêu số Điều (`article_ref`), 25 câu ngoài phạm vi. Đáp án là danh sách id chunk mức Khoản; `gold_articles` lưu riêng để mức Điều vẫn tính được khi đổi cách chunk.
- **recall@k (viết tắt R@k)** ở đây là hit rate: tỷ lệ câu hỏi có kết quả trúng đầu tiên nằm trong top k (`recall_at` trong `eval/metrics.py`). Đây không phải recall cổ điển tính trên mọi chunk đáp án.
- **Hai mức đo:** mức Khoản trúng khi đúng id chunk; mức Điều trúng khi chunk thuộc Điều đáp án. Từ Tuần 4, chỉ số chính là R@1 mức Điều theo từng nhóm (`direct`, `paraphrase`), chỉ số phụ là MRR@10, vì recall@5 mức Điều của baseline đã đạt 1,000. Câu ngoài phạm vi không tính recall, chỉ ghi điểm top-1.
- **Cách tạo bộ câu:** bản nháp do các model Claude soạn và sửa (chủ yếu Claude Sonnet) từ nguyên văn `chunks.jsonl`, không chạy truy xuất khi soạn hay duyệt. Hai vòng review nội dung và một vòng duyệt nghiệm thu do Claude Opus thực hiện theo các tiêu chí: đáp án đủ (Buckley & Voorhees, SIGIR 2004), câu trả lời được và không mơ hồ, tránh trùng từ khóa với chunk đáp án (Thakur và cộng sự, BEIR, NeurIPS 2021), câu ngoài phạm vi trông liên quan nhưng không Điều nào trả lời (Rajpurkar và cộng sự, ACL 2018), giữ đủ số câu (Voorhees & Buckley, SIGIR 2002). **Bộ câu chưa được người duyệt**; đáp án do một họ model soạn và duyệt, nên có rủi ro thiên lệch (Faggioli và cộng sự, ICTIR 2023; Panickssery và cộng sự, NeurIPS 2024).
- **Đáp án sau duyệt nghiệm thu:** Điều 129 là đáp án của hai cặp (p25 và p31), vì `d129:k1` được thêm vào p31 cho đủ đáp án; p38 có thêm `d193:k3` và `d197:k3`. Quy tắc "mỗi Điều chỉ thuộc một cặp" của spec (§5.2) vì vậy không còn đúng cho bộ đã duyệt, và p31 dễ trúng hơn một chút ở mức Điều (chunk của Điều 129 hoặc 164 đều tính). Các chỉnh sửa đáp án của p31 và p38 chỉ nằm trong `eval/questions.jsonl`; `eval/questions.draft.jsonl` vẫn giữ đáp án gốc, nên chạy lại wizard từ file duyệt rỗng sẽ khôi phục đáp án cũ.
- **Đóng băng:** sau baseline, `eval/questions.jsonl` chỉ đổi kèm một dòng giải thích trong `eval/results.md`. `run_eval` in mã sha256 (12 ký tự đầu) của bộ câu; mỗi dòng kết quả ghi mã này.

### Baseline dense (22/11/2026, bge-m3, bộ câu `577b8392afeb`)

| Nhóm | n | Điều R@5 | Điều R@10 | Điều MRR@10 | Khoản R@5 | Khoản R@10 | Khoản MRR@10 |
|---|---|---|---|---|---|---|---|
| Gộp (direct + paraphrase) | 90 | 1,000 | 1,000 | 0,907 | 0,989 | 1,000 | 0,864 |
| direct | 45 | 1,000 | 1,000 | 0,989 | 1,000 | 1,000 | 0,956 |
| paraphrase | 45 | 1,000 | 1,000 | 0,826 | 0,978 | 1,000 | 0,773 |
| article_ref | 12 | 0,833 | 0,917 | 0,775 | 0,833 | 0,917 | 0,775 |

- **Chạm trần ở top 5.** Cả 90 câu có Điều đúng trong top 5, nên recall@5 không còn chỗ để Tuần 4–5 chứng minh cải thiện. Chênh lệch nằm ở hạng: Điều đúng đứng hạng 1 ở 44/45 câu trực tiếp nhưng chỉ 32/45 câu đời thường (hạng 2: 6, hạng 3: 5, hạng 4: 2; tính từ `eval/runs/2026-11-22-dense-baseline.jsonl`). `run_eval` in sẵn R@1 ở cả hai mức (mục 2 của báo cáo) và phân bố hạng mức Điều cho direct và paraphrase (mục 6), nên không cần tính tay.
- **Bảng cặp (mức Điều, top 5):** cả hai trúng 45, chỉ câu trực tiếp trúng 0, chỉ câu đời thường trúng 0, cả hai trượt 0.
- **Ca Điều 35/36 vẫn còn:** q001 xếp `d36:k2` trên `d35:k1` (hạng 2), q002 ("Người lao động muốn nghỉ việc phải báo trước bao nhiêu ngày?") để Điều 35 ở hạng 3.
- **Câu nêu số Điều:** 2/12 trượt top 5 (q094 "Nội dung của Điều 140 là gì?", q095 "Điều 198 nói về vấn đề gì?"), vì vector không mang số Điều. Tuần 4 xử lý ca này bằng promotion số Điều (R@1 nhóm article_ref 9/12 → 12/12, xem mục Tuần 4 bên dưới).
- **Điểm top-1:** trong phạm vi (102 câu) thấp nhất 0,478, trung vị 0,704, cao nhất 0,811; ngoài phạm vi (25 câu) thấp nhất 0,305, trung vị 0,475, cao nhất 0,623. 12/25 câu ngoài phạm vi có điểm cao hơn câu trong phạm vi thấp nhất, nên một ngưỡng điểm đơn lẻ không tách được hai nhóm.

### Tuần 4: hybrid và promotion số Điều (27/11/2026, bộ câu 577b8392afeb)

R@1 và MRR@10 mức Điều. Luật chốt được ghi trước khi đo.

| Run | direct R@1 | paraphrase R@1 | article_ref R@1 | Điều MRR@10 (90 câu) |
|---|---|---|---|---|
| (1) dense | 44/45 (0,978) | 32/45 (0,711) | 9/12 (0,750) | 0,907 |
| (2) sparse BM25 | 42/45 (0,933) | 13/45 (0,289) | 9/12 (0,750) | 0,668 |
| (3) hybrid RRF | 44/45 (0,978) | 23/45 (0,511) | 11/12 (0,917) | 0,815 |
| (4) dense + promotion | 44/45 (0,978) | 32/45 (0,711) | 12/12 (1,000) | 0,907 |
| (5) hybrid + promotion | 44/45 (0,978) | 23/45 (0,511) | 12/12 (1,000) | 0,815 |

- **Hybrid không cải thiện R@1 câu đời thường mà làm giảm.** Trên 45 câu paraphrase: 32/45 → 23/45 (−9 câu; 0,711 → 0,511); b = 3, c = 12; p chính xác 0,035156, mid-p 0,021271. Kiểm định McNemar hai phía đã đăng ký (α = 0,05) có ý nghĩa theo chiều dense đúng nhiều hơn; C1 không đạt vì C1 cần b > c. Kết quả chỉ nói về cấu hình này (BM25 `vi-syl-bigram-v1`, RRF k = 60) trên bộ câu `577b8392afeb`.
- Giải thích (thăm dò, chưa kiểm chứng): câu đời thường trùng ít từ với chunk đáp án hơn hẳn câu trực tiếp (tỷ lệ âm tiết của câu hỏi có trong chunk đáp án: 0,36 so với 0,87; [spec Tuần 4](docs/superpowers/specs/2026-11-26-week4-hybrid-design.md), mục 4), một điều kiện bất lợi cho BM25. BM25 một mình (run 2) đạt R@1 direct 42/45 nhưng paraphrase 13/45.
- **Promotion số Điều (độ phủ của parser):** run (4) so với run (1), article_ref R@1 9/12 → 12/12 (+3 câu; 0,750 → 1,000); hạng Khoản của q097 và q102 giữ nguyên 1 → 1; điều kiện (d) trên 115 câu còn lại đạt, 0 đổi chỗ. Parser được nghiệm thu trên chính văn bản bộ câu (12 câu article_ref cho đúng Điều đáp án, 115 câu còn lại cho tập rỗng), nên đây là độ phủ trên câu đã thấy, không phải ước lượng cho câu mới; không kiểm định thống kê.
- **Quyết định:** giữ dense, bật promotion số Điều. T7 đã nối cấu hình này vào `search` và `ask` làm mặc định.

Chi tiết, guard cho câu trực tiếp và danh sách câu tụt hạng: mục "Tuần 4: hybrid và promotion số Điều (pre-registration)" trong [eval/results.md](eval/results.md).

## Chất lượng câu trả lời

Giai đoạn 1 của Tuần 5: chạy `ask` đúng cấu hình đang ship (dense + promotion số Điều, `k = 5`, `gemini-3.5-flash-lite`) trên 127 câu của bộ `577b8392afeb`, đúng một lần, ngày 16/12/2026. Mẫu số chính là 102 câu trong phạm vi (in-scope); câu bị từ chối và câu chưa chấm tính là không đúng. Định nghĩa và luật chốt nằm ở [spec Tuần 5](docs/superpowers/specs/2026-11-29-week5-answer-eval-design.md), mục 5 và 6.7.

Opus chấm so với đáp án; trích đúng Điều đo tự động. Khoảng là Clopper–Pearson hai phía 95 %.

| Chỉ số | Kết quả | Khoảng 95 % |
|---|---|---|
| **M5**: đúng so với đáp án và trích đúng Điều, trên 102 câu in-scope | 100/102 = 0,980 | [0,931; 0,998] |
| M4: đúng so với đáp án, trên 102 câu in-scope | 100/102 = 0,980 | [0,931; 0,998] |
| M1: trích đúng Điều, trên 102 câu in-scope | 100/102 = 0,980 | [0,931; 0,998] |
| M1k: trích đúng Khoản, trên 102 câu in-scope | 100/102 = 0,980 | [0,931; 0,998] |
| R-đúng: câu ngoài phạm vi bị từ chối, trên 25 câu | 25/25 = 1,000 | [0,863; 1,000] |
| R-nhầm: câu in-scope bị từ chối, trên 102 câu | 2/102 = 0,020 | [0,002; 0,069] |
| M2: khẳng định được nguồn ủng hộ | chưa đo | chưa đo |
| M2-câu: câu có mọi khẳng định được nguồn ủng hộ | chưa đo | chưa đo |
| M3: câu trả lời đúng trọng tâm | chưa đo | chưa đo |
| Ngữ cảnh có liên quan (đo tự động, Điều đúng trong `retrieved`), trên 102 câu in-scope | 102/102 = 1,000 | không có |
| P1: phép thử bỏ đáp án | chưa đo | chưa đo |

- **Kết cục của 127 câu:** answered 100, insufficient 27, `invalid_answer` 0, `error` 0. Trong 100 câu in-scope đã trả lời, M4, M1 và M1k đều là 100/100 = 1,000; trong mọi câu đã trả lời, số câu có `unsupported_articles` là 0/100 = 0,000. Hai câu in-scope bị từ chối là nguyên nhân của 100/102 ở M1, M1k, M4 và M5, và của 2/102 ở R-nhầm; id từng câu ghi ở `eval/results.md`.
- **Độ ổn định của model chấm:** chấm lặp 20 câu (seed 7) bằng một worker Opus mới ra cùng mức ở 20/20 câu. Mọi verdict của lượt đầu đều là `dung`, nên mẫu lặp không có câu `thieu` hay `sai` để so; số này chỉ để báo cáo, không đổi số chính.
- **Reranker:** tập F (câu in-scope đã trả lời mà M1 sai) có |F| = 0 và có 0 câu mà Điều đúng nằm trong kết quả truy xuất nhưng không ở hạng 1, nên luật 5.6 không mở thử nghiệm reranker. Reranker ở lại backlog.
- **Ngữ cảnh có liên quan:** 102/102 gần trần nên không phân biệt được các cấu hình với nhau (spec 5.7); model chấm không chấm mục này.
- **Cách chấm:** chấm bằng model, chưa có người duyệt. Ở lượt này Opus thấy câu hỏi, text khẳng định và các chunk đáp án (`gold_ids`), không thấy chunk mà câu trả lời trích. M1 và M1k do code tính, không qua model chấm.

Hai lưu ý khi đọc bảng:

1. M1 tính đúng khi có ít nhất một nguồn thuộc Điều đáp án. Giai đoạn 1 chưa đo từng nguồn có ủng hộ từng khẳng định hay không (M2); độ đúng trọng tâm (M3) cũng chưa đo. Vì vậy M5 chưa nói rằng mọi khẳng định đều có căn cứ trong nguồn được trích.
2. Bộ 127 câu cũng là bộ đã dùng để chọn cấu hình ở Tuần 4, nên số liệu có thể lạc quan. Phép thử bỏ đáp án ở giai đoạn 2 dùng câu mới.

Chi tiết (commit, câu bị từ chối, cách ly lượt chấm, số theo nhóm) nằm ở mục "Tuần 5: chất lượng câu trả lời" trong [eval/results.md](eval/results.md); số liệu gốc ở `eval/answers/2026-12-16-frozen.report.txt`.

## Dữ liệu

Bản hợp nhất 18/VBHN-VPQH ngày 12/02/2026 của Bộ luật Lao động 45/2019/QH14, kiểm tra hiệu lực ngày 13/11/2026. Nguồn gốc và checksum xem ở `data/raw/SOURCES.md`.

## Hạn chế đã biết

1. Chưa nạp Nghị định 145/2020/NĐ-CP.
2. Khoản quá ngắn như các khoản của Điều 124 thiếu nghĩa khi đứng riêng; so sánh chunk theo Khoản với theo Điều đã chuyển vào backlog (spec Tuần 5, mục 2).
3. Khoản 1 và 2 Điều 219 chứa nguyên văn sửa đổi của luật khác, có thể gây nhiễu khi truy xuất.
4. Chưa trích dẫn chiếu giữa các Điều và chưa lưu thông tin sửa đổi vào metadata.
5. Truy xuất mới chỉ dùng dense vector. Câu hỏi về báo trước khi nghỉ việc xếp Điều 36 (quyền của người sử dụng lao động, điểm 0,7071) trên Điều 35 (quyền của người lao động, hạng 3, điểm 0,6800).
6. Chưa có ngưỡng từ chối theo điểm: `ask` vẫn đưa `k` chunk vào LLM kể cả khi điểm thấp, và việc từ chối (`insufficient`) hoàn toàn dựa vào mô hình, chưa được hiệu chỉnh. Câu hỏi ngoài phạm vi vẫn trả về 5 kết quả khi truy xuất, với điểm thấp hơn (0,3439 so với 0,7071–0,7740 của 6 câu trong phạm vi). Một câu ngoài phạm vi chưa đủ để đặt ngưỡng.
7. Máy không có GPU NVIDIA vẫn chạy được trên CPU (`EMBEDDING_DEVICE=cpu`) nhưng chậm hơn; `pyproject.toml` đang lấy PyTorch từ index `cu126`.
8. Cache embedding chỉ đi theo tên model: đổi trọng số, revision hay cách mã hóa dưới cùng tên model thì phải xóa `.cache/embeddings/<model_key>.npz` và index lại. Chỉ chạy một tiến trình index tại một thời điểm; lần index bị ngắt giữa chừng có thể để collection thiếu điểm, chạy lại lệnh index là đủ.
9. Cổng Qdrant chỉ mở trên `127.0.0.1`; dữ liệu nằm trong named volume `qdrant_storage`.
10. Trích dẫn hợp lệ (mã `[S#]` có thật, nhãn lấy từ metadata) không chứng minh câu trả lời đúng hay được nguồn ủng hộ; hệ thống không kiểm tra điều đó.
11. Cảnh báo số Điều chỉ là gợi ý đối chiếu, không phải kiểm chứng: nó so số Điều trong câu trả lời với Điều của các chunk đã truy xuất và với mọi số Điều được nhắc trong `context_text` của chúng, nên một số được nhắc trong nguồn sẽ không bị cảnh báo. Biểu thức nhận số có thể gom nhầm một số không phải số Điều vào danh sách, làm yếu cảnh báo.
12. Nguyên văn hiển thị của chunk khoản (`text`) không gồm đoạn dẫn của Điều (đoạn nằm trước khoản đầu tiên); đoạn này chỉ nằm trong `context_text` gửi cho mô hình. Hãy mở Điều đầy đủ để đọc đủ ngữ cảnh.
13. Chất lượng câu trả lời mới đo giai đoạn 1 (mục Chất lượng câu trả lời): chấm bằng model, chưa có người duyệt, trên bộ 127 câu cũng là bộ chọn cấu hình ở Tuần 4. Chưa đo nguồn được trích có ủng hộ từng khẳng định không (M2), độ đúng trọng tâm (M3), phép thử bỏ đáp án (P1) và độ trễ; chưa so sánh nhà cung cấp.
14. Một khẳng định chỉ gồm các ký tự định dạng Unicode vô hình (loại Cf) vẫn được coi là có nội dung, và các ký tự này không bị lọc khỏi khẳng định; chúng không thể thêm dòng hay tiêu đề nguồn, nhưng các ký tự điều khiển hướng văn bản (bidi, ví dụ U+202E) thuộc loại này có thể làm dòng khẳng định hiển thị sai thứ tự.
15. Khi chưa cấu hình `LLM_API_KEY`, lệnh `ask` dừng sớm với một dòng lỗi (xem phần Sinh câu trả lời); `ask` không có chế độ không cần khóa (riêng `search` vẫn chạy được mà không cần khóa).
16. Chống chèn chỉ thị: cách đóng gói JSON và prompt "dữ liệu, không phải chỉ thị" (`app/rag/prompts.py`) chỉ giảm rủi ro, không loại bỏ. Các test chỉ kiểm cấu trúc (nội dung độc không làm vỡ JSON và được giữ nguyên từng ký tự), không khẳng định mô hình không bị lừa. Chưa đo độ bền thật trước chỉ thị nằm trong câu hỏi hoặc trong văn bản truy xuất; việc đó chỉ đo được bằng eval với mô hình thật.
17. Văn bản lặp vô nghĩa: mô hình từng trả các khẳng định chỉ gồm một từ lặp lại (lần chạy thật ngày 15/11/2026). Hệ thống từ chối khẳng định có đơn vị 1–4 từ lặp liên tiếp từ 4 lần trở lên (không phân biệt hoa thường, bỏ dấu câu và ký hiệu ở hai đầu mỗi từ); câu trả lời như vậy kết thúc bằng `invalid model answer: degenerate_claim` và mã thoát 1. Lệnh không tự thử lại, nên hãy chạy lại lệnh. Ngưỡng 4 dựa trên toàn bộ 676 chunk (`text` và `context_text`), nơi đơn vị lặp liên tiếp dài nhất là 2 lần. Ba giới hạn: đơn vị lặp dài hơn 4 từ không bị phát hiện; lặp trải qua nhiều khẳng định khác nhau không bị phát hiện; đây chỉ là kiểm tra cấu trúc, không đánh giá khẳng định có đúng hay có được nguồn ủng hộ hay không.
18. Câu hỏi cần toàn bộ văn bản luật cùng lúc (ví dụ "Liệt kê mọi nghĩa vụ của người sử dụng lao động trong Bộ luật") nằm ngoài khả năng của truy xuất top-k, vì `ask` chỉ đưa tối đa `MAX_CONTEXTS` (hiện là 8, mặc định `-k` là 5) chunk vào mô hình. RAG dựa trên vector hợp với câu hỏi trả lời được từ một số ít đoạn, không hỗ trợ câu hỏi cần hiểu toàn bộ tập dữ liệu (Edge và cộng sự, 2024, §1, https://arxiv.org/abs/2404.16130).
