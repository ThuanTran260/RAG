# Kết quả đánh giá

Ghi lại số liệu sau mỗi thay đổi (recall@1, recall@5, recall@10, MRR), kể cả thử nghiệm không hiệu quả.

Baseline dense đo ngày 22/11/2026 trên bộ câu `577b8392afeb` (127 câu, xem mục "Đánh giá truy xuất" trong `README.md`). Bốn cột số là mức Điều trên 90 câu `direct` + `paraphrase`; mức Khoản ghi ở cột Ghi chú. Cột recall@1 và R@1 theo nhóm của dòng baseline được tính lại ngày 26/11/2026 từ `eval/runs/2026-11-22-dense-baseline.jsonl` qua `results_row`, không chạy lại truy xuất. recall@5 mức Điều đã chạm trần 1,000, nên các thay đổi sau cần so thêm MRR@10 và hạng 1 (xem README). Sau duyệt nghiệm thu, Điều 129 là đáp án của hai cặp (p25 và p31, vì `d129:k1` được thêm vào p31 cho đủ đáp án) nên quy tắc "mỗi Điều một cặp" của spec §5.2 không còn đúng cho bộ đã duyệt; đáp án p38 cũng gồm thêm `d193:k3` và `d197:k3`.

| Ngày | Thay đổi | recall@1 | recall@5 | recall@10 | MRR | Ghi chú |
|---|---|---|---|---|---|---|
| 2026-11-15 | Task 2: interface embedding và bge-m3 | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Task 3: cache embedding theo model_key | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Task 4: nạp chunk vào Qdrant | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Task 5: retrieve dense và lệnh search | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Task 6: chạy thật trên Qdrant (676 điểm, kiểm tra bằng mắt 7 câu, xem README) | N/A | N/A | N/A | N/A | chưa đo recall; không phải số liệu recall |
| 2026-11-15 | F1: báo lỗi CLI cho HTTP 4xx, payload lệch schema và collection rỗng (không đổi xếp hạng) | N/A | N/A | N/A | N/A | chưa đo recall; run_eval.py còn là placeholder, không in số liệu |
| 2026-11-15 | F2: nạp model chỉ từ snapshot cục bộ, ẩn tiến trình nạp trọng số và tách lệnh tải model | N/A | N/A | N/A | N/A | chưa đo recall; run_eval.py trước/sau là placeholder; smoke 2 lần giữ nguyên top 2 và điểm, collection thật vẫn 676 điểm |
| 2026-11-15 | F2 vòng sửa 1: từ chối cache thiếu từ vựng tokenizer ở index/search/download, tắt safetensors conversion khi tải, thông báo lỗi tải trung thực hơn (không đổi xếp hạng) | N/A | N/A | N/A | N/A | chưa đo recall; run_eval.py trước/sau là placeholder, không in số liệu |
| 2026-11-15 | Stage 2 Task 2: prompt và schema trích dẫn | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Stage 2 Task 3: generate, kiểm trích dẫn | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Stage 2 Task 4: lệnh ask | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Stage 2 Task 5: smoke LLM có cổng và README | N/A | N/A | N/A | N/A | chưa đo recall; smoke thật chưa chạy |
| 2026-11-15 | Stage 2: smoke LLM thật (`RAG_LIVE_LLM=1`, 2 test, 2 request, pass; requested_model và response_model đều là `gemini-3.5-flash-lite`) và 4 lần chạy `ask` bằng tay: 2 câu trong phạm vi trả lời có trích dẫn, 1 câu ngoài phạm vi bị từ chối, 1 lần câu "Thử việc tối đa bao lâu?" ra văn bản lặp vô nghĩa nhưng vẫn qua kiểm tra (chạy lại thì bình thường) | N/A | N/A | N/A | N/A | chưa đo recall; không phải số liệu recall; lỗi văn bản lặp chưa xử lý |
| 2026-11-15 | Stage 2 Task 6: từ chối khẳng định lặp vô nghĩa (degenerate_claim) | N/A | N/A | N/A | N/A | chưa đo recall |
| 2026-11-15 | Stage 2 Task 6, chạy thật sau khi sửa: 10 lần gửi lại cùng request của câu "Thử việc tối đa bao lâu?" (0 lần ra văn bản lặp) và 4 câu hỏi chạy tay qua `ask` (thử việc, thai sản, làm thêm giờ, tuổi nghỉ hưu) đều trả lời có trích dẫn, mã thoát 0; tổng 21 request trong ngày | N/A | N/A | N/A | N/A | chưa đo recall; kiểm tra bằng mắt, chưa đối chiếu từng khẳng định với nguyên văn |
| 2026-11-22 | dense baseline (bge-m3) | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi) |
| 2026-11-26 | S0: thêm recall@1 và R@1 theo nhóm vào dòng results.md, tính lại cho baseline từ file run (không đổi xếp hạng) | N/A | N/A | N/A | N/A | không chạy lại truy xuất |
| 2026-11-26 | T3: retriever dense/sparse/hybrid và RRF (mặc định vẫn dense) | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); chưa chạy hybrid (pre-registration) |
| 2026-11-26 | T4: parser số Điều và promotion (mặc định tắt) | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); chưa chạy hybrid (pre-registration) |
| 2026-11-27 | T6 (1): dense trên collection hybrid | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 9/12; xem mục Tuần 4 |
| 2026-11-27 | T6 (2): sparse BM25 | 0,611 | 0,744 | 0,811 | 0,668 | Mức Khoản: 0,556 / 0,711 / 0,778 / 0,625; R@1 theo nhóm (mức Điều): direct 42/45, paraphrase 13/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 9/12; xem mục Tuần 4 |
| 2026-11-27 | T6 (3): hybrid RRF | 0,744 | 0,922 | 0,944 | 0,815 | Mức Khoản: 0,700 / 0,889 / 0,911 / 0,773; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 23/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 11/12; xem mục Tuần 4 |
| 2026-11-27 | T6 (4): dense + promotion số Điều | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 12/12; xem mục Tuần 4 |
| 2026-11-27 | T6 (5): hybrid + promotion số Điều | 0,744 | 0,922 | 0,944 | 0,815 | Mức Khoản: 0,700 / 0,889 / 0,911 / 0,773; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 23/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 12/12; xem mục Tuần 4 |
| 2026-11-27 | T7: search/ask dùng dense + promotion số Điều (mặc định mới) | 0,844 | 1,000 | 1,000 | 0,907 | Mức Khoản: 0,778 / 0,989 / 1,000 / 0,864; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 32/45; bộ câu 577b8392afeb; n=90 (+12 article_ref, 25 ngoài phạm vi); article_ref R@1 12/12; so với run (4) của T6: dung sai (a)–(d) đạt, 0 đổi chỗ |
| 2026-11-27 | X1 (thăm dò): câu đời thường bỏ dấu, dense | 0,511 | 0,567 | 0,578 | 0,534 | Mức Khoản: 0,467 / 0,544 / 0,567 / 0,503; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 2/45; bộ câu b5d865d07252; n=90 (+12 article_ref, 25 ngoài phạm vi); thăm dò X1, không dùng để tuyên bố: chỉ 45 câu paraphrase bỏ dấu, các câu khác giữ nguyên; xem mục X1 |
| 2026-11-27 | X1 (thăm dò): câu đời thường bỏ dấu, hybrid RRF | 0,511 | 0,567 | 0,611 | 0,534 | Mức Khoản: 0,489 / 0,567 / 0,589 / 0,520; R@1 theo nhóm (mức Điều): direct 44/45, paraphrase 2/45; bộ câu b5d865d07252; n=90 (+12 article_ref, 25 ngoài phạm vi); thăm dò X1, không dùng để tuyên bố: chỉ 45 câu paraphrase bỏ dấu, các câu khác giữ nguyên; xem mục X1 |

## Tuần 4: hybrid và promotion số Điều (pre-registration)

Luật so sánh và luật chốt: mục 5 của `docs/superpowers/specs/2026-11-26-week4-hybrid-design.md`. Năm run chạy ngày 27/11/2026 trong một phiên, trên commit `8a25e98`; file run, file meta và báo cáo ở `eval/runs/2026-11-27-r*`. Trong mỗi cặp, A là run tham chiếu và B là run đang xét.

### 1. Tái lập: run (1) so với run 22/11/2026

- (a) `rank_article` và `rank_clause`: giống hệt ở 102/102 câu trong phạm vi; đạt.
- (b) top 10 của 127 câu: giống hệt 127, vi phạm 0; đạt.
- (c) |Δ điểm| < 1e-4: 1270 chunk chung, vi phạm 0; đạt.
- Đổi chỗ trong dung sai: không có.

### 2. Hybrid: run (3) so với run (1)

- R@1 mức Điều, 45 câu paraphrase: 32/45 → 23/45 (−9 câu; 0,711 → 0,511).
- McNemar: b = 3, c = 12; p chính xác = 0,035156; mid-p = 0,021271.
- C1: không (b < c). C1 cần mid-p ≤ 0,05 và b > c. Điều kiện thay thế (b − c ≥ 3 và c ≤ 1): không.
- Kiểm định hai phía có ý nghĩa theo chiều ngược: mid-p 0,021271 ≤ 0,05 với c > b.
- Guard cho câu direct: đạt. |D| = 44; mất hạng 1: 0/44 (không có câu nào); cận trên Clopper–Pearson hai phía 95 %: 0,0804; rời top 5: không có câu nào.
- **Quyết định (luật 5.4): giữ dense:** guard đạt nhưng C1 không đạt (b < c) và nhánh thay thế không đạt (b − c = −9).

### 3. Promotion số Điều

- So sánh dùng: run (4) với run (1), vì giữ dense.
- (d), 115 câu không phải article_ref: (b) top 10 giống hệt 115, vi phạm 0, đạt; (c) 1150 chunk chung, vi phạm 0, đạt.
- Đổi chỗ trong dung sai: không có.
- (a) và (b) tính trên mọi câu không đạt, đúng dự kiến vì promotion đổi kết quả của câu article_ref: (a) khác ở q093, q094, q095; (b) vi phạm ở q092–q095.
- R@1 mức Điều, article_ref: 9/12 → 12/12. Hạng Khoản: q097 1 → 1; q102 1 → 1.
- Số liệu article_ref là độ phủ của parser (parser được nghiệm thu trên chính văn bản 12 câu này, spec mục 7.4), không kiểm định thống kê.
- **Quyết định: bật promotion** (D3 và luật 5.5: (d) đạt, R@1 article_ref không giảm).

### 4. Câu tụt hạng (mức Điều, ngoài top 10 tính là 11)

Run (3) so với run (1), 21 câu:

- q001 [direct] 2 → 3; nguyên nhân: chunk khác trùng từ khóa
- q004 [paraphrase] 2 → 3; nguyên nhân: chunk khác trùng từ khóa
- q006 [paraphrase] 4 → ngoài top 10; nguyên nhân: chunk khác trùng từ khóa
- q010 [paraphrase] 1 → 5; nguyên nhân: chunk khác trùng từ khóa
- q012 [paraphrase] 1 → 3; nguyên nhân: chunk khác trùng từ khóa
- q014 [paraphrase] 1 → 2; nguyên nhân: chunk khác trùng từ khóa
- q016 [paraphrase] 2 → ngoài top 10; nguyên nhân: chunk khác trùng từ khóa
- q020 [paraphrase] 2 → 6; nguyên nhân: chunk khác trùng từ khóa
- q026 [paraphrase] 1 → 4; nguyên nhân: chunk khác trùng từ khóa
- q030 [paraphrase] 2 → ngoài top 10; nguyên nhân: chunk khác trùng từ khóa
- q032 [paraphrase] 1 → 4; nguyên nhân: chunk khác trùng từ khóa
- q040 [paraphrase] 3 → 5; nguyên nhân: chunk khác trùng từ khóa
- q042 [paraphrase] 1 → 2; nguyên nhân: chunk khác trùng từ khóa
- q052 [paraphrase] 1 → ngoài top 10; nguyên nhân: chunk khác trùng từ khóa
- q058 [paraphrase] 1 → 2; nguyên nhân: chunk khác trùng từ khóa
- q068 [paraphrase] 1 → 3; nguyên nhân: chunk khác trùng từ khóa
- q070 [paraphrase] 1 → 2; nguyên nhân: chunk khác trùng từ khóa
- q074 [paraphrase] 2 → 3; nguyên nhân: chunk khác trùng từ khóa
- q080 [paraphrase] 1 → ngoài top 10; nguyên nhân: chunk khác trùng từ khóa
- q082 [paraphrase] 3 → 7; nguyên nhân: chunk khác trùng từ khóa
- q090 [paraphrase] 1 → 2; nguyên nhân: chunk khác trùng từ khóa

Run (4) so với run (1): 0 câu.

Run (5) so với run (3): 0 câu.

Thăm dò, không dùng để quyết định — run (2) sparse so với run (1), 36 câu (không gán nguyên nhân):

- q001 [direct] 2 → 3
- q004 [paraphrase] 2 → ngoài top 10
- q006 [paraphrase] 4 → ngoài top 10
- q007 [direct] 1 → 3
- q010 [paraphrase] 1 → ngoài top 10
- q012 [paraphrase] 1 → 8
- q013 [direct] 1 → 2
- q014 [paraphrase] 1 → 7
- q016 [paraphrase] 2 → ngoài top 10
- q020 [paraphrase] 2 → 8
- q022 [paraphrase] 1 → 4
- q026 [paraphrase] 1 → 4
- q028 [paraphrase] 2 → ngoài top 10
- q030 [paraphrase] 2 → ngoài top 10
- q032 [paraphrase] 1 → ngoài top 10
- q034 [paraphrase] 1 → 2
- q040 [paraphrase] 3 → ngoài top 10
- q042 [paraphrase] 1 → 8
- q046 [paraphrase] 3 → ngoài top 10
- q048 [paraphrase] 3 → ngoài top 10
- q052 [paraphrase] 1 → ngoài top 10
- q054 [paraphrase] 1 → 2
- q056 [paraphrase] 1 → 3
- q058 [paraphrase] 1 → 9
- q062 [paraphrase] 1 → 5
- q064 [paraphrase] 1 → 3
- q068 [paraphrase] 1 → ngoài top 10
- q070 [paraphrase] 1 → ngoài top 10
- q074 [paraphrase] 2 → ngoài top 10
- q076 [paraphrase] 1 → 2
- q078 [paraphrase] 1 → 3
- q080 [paraphrase] 1 → ngoài top 10
- q082 [paraphrase] 3 → ngoài top 10
- q088 [paraphrase] 1 → 10
- q090 [paraphrase] 1 → ngoài top 10
- q091 [article_ref] 1 → 5

### 5. Luật lấp chỗ spec để ngỏ

- Cố định trước run (2). Hòa điểm trong nhánh (T3): dense theo (−cosine, chunk id), sparse theo (−BM25, hạng dense). Parser số Điều (T4): các cách gọi khác của Bộ luật này, gồm "luật" đứng chung chung; loại bản 2012; "của"/"trong" nối với hợp đồng, nội quy, quy chế, thỏa ước, điều lệ là văn bản khác; truy vấn promotion dense chạy exact, hòa cosine theo chunk id; danh sách từ chỉ lượng chút, tí, tý, tị, xíu, tẹo, lát. Nội dung ghi trong commit message của `f3379ab` và `8744637`.
- Luật tuyên bố §5.6 chỉ viết sẵn câu 'không có ý nghĩa thống kê' cho trường hợp C1 không đạt; kết quả rơi vào chiều ngược (mid-p ≤ 0,05 với c > b), nên câu tuyên bố ở README do người điều phối chọn sau lần nhìn đầu tiên. Câu này không đổi kiểm định (§5.2), α hay quyết định (§5.4), và không tuyên bố cải thiện nào.

### 6. Tiếp theo

- T7 đã xong trong commit `feat: ship dense retrieval with article promotion as the default (T7)`: mặc định là dense trên collection chỉ có dense, bật promotion số Điều.

## X1: câu đời thường bỏ dấu (thăm dò, không dùng để tuyên bố)

**Cách làm:**

- Bỏ dấu 45 câu paraphrase bằng hàm:

```python
def strip_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    kept = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", kept.replace("đ", "d").replace("Đ", "D"))
```

- File câu hỏi: `eval/runs/2026-11-27-x1-questions.jsonl`, bộ câu `b5d865d07252`.
- Cờ của hai run: dense `--collection hybrid`; hybrid `--retriever hybrid`.
- So với run (1) và run (3) của T6, cùng collection, không promotion.

**Số liệu, 45 câu paraphrase, mức Điều (có dấu → bỏ dấu):**

- dense: R@1 32/45 → 2/45; R@5 1,000 → 0,133; R@10 1,000 → 0,156; MRR@10 0,826 → 0,079.
- hybrid: R@1 23/45 → 2/45; R@5 0,844 → 0,133; R@10 0,889 → 0,222; MRR@10 0,645 → 0,083.
- dense, số câu đúng ở hạng 1: chỉ khi có dấu 30; chỉ khi bỏ dấu 0; cả hai 2.
- hybrid, số câu đúng ở hạng 1: chỉ khi có dấu 21; chỉ khi bỏ dấu 0; cả hai 2.

**Kiểm tra tất định:**

- dense: 82 câu còn lại: 82/82 dòng trùng run T6.
- hybrid: 82 câu còn lại: 82/82 dòng trùng run T6.

**Kiểm tra file câu hỏi:**

- 127 dòng, id, nhóm, gold id và gold article trùng `eval/questions.jsonl`; đúng 45 trường `question` khác, đều thuộc paraphrase; 0 câu bỏ dấu còn ký tự trên U+007F; 0 cặp câu paraphrase bỏ dấu trùng nhau.

## Tuần 5: chất lượng câu trả lời

Giai đoạn 1. Luật và định nghĩa: `docs/superpowers/specs/2026-11-29-week5-answer-eval-design.md`, mục 5, 6.7 và 8.5. Mọi số dưới đây lấy từ `eval/answers/2026-12-16-frozen.report.txt`, `eval/answers/2026-12-16-frozen.verdicts-correctness-repeat.agreement.txt`, `eval/answers/2026-12-16-frozen.meta.json` và hai file `eval/answers/2026-12-16-frozen.verdicts-correctness*.meta.json`; seed lấy từ spec 6.7 và 9. Không tính lại tay. Các ô của giai đoạn 2 (M2, M2-câu, M3, P1) chưa đo. Chấm bằng model, chưa có người duyệt.

### 1. Lần chạy 8.1.1

- **Commit của bản spec đã duyệt (điểm khóa):** `1ebb314`.
- **Commit chạy (commit giai đoạn 1):** `1cf227b` (trường `commit` trong `eval/answers/2026-12-16-frozen.meta.json`). Commit lưu dữ liệu của lần chạy: `033193e`. Commit lưu verdict chấm so với đáp án: `2bae959`.
- **Bộ câu:** digest `577b8392afeb`, 127 câu. **Ngày chạy:** 16/12/2026 giờ Việt Nam (UTC+7); meta ghi `started` 2026-12-15T19:09:53+00:00, `finished` 2026-12-15T19:24:29+00:00.
- **Cấu hình:** dense, `article_promotion = true`, `k = 5`, collection `labor_law_vn__baai-bge-m3--d790e737453c` (676 point). Model yêu cầu và model phản hồi đều là `gemini-3.5-flash-lite`.
- **Một lần gọi `run_answers`**, không chạy tiếp, không xóa dòng cuối bị cắt dở nào. Không câu nào chạy lại.
- **Thử lại trong lần chạy (spec 8.2):** 20 câu phải thử lại (`LLMRateLimitError` 3 lần hỏng, `LLMUnavailableError` 23 lần hỏng); mọi câu kết thúc không ở trạng thái `error`. Đây là thử lại trong cùng lần gọi, không phải chạy lại câu.

### 2. Số liệu (đăng ký trước: spec 5, 6.7)

- **Kết cục của 127 câu:** answered 100, insufficient 27, `invalid_answer` 0, `error` 0.
- **M5**, đúng so với đáp án và trích đúng Điều, trên 102 câu in-scope: 100/102 = 0,980 [0,931; 0,998].
- **M4**, đúng so với đáp án, trên 102 câu in-scope: 100/102 = 0,980 [0,931; 0,998].
- **M1**, trích đúng Điều, trên 102 câu in-scope (`insufficient` và `invalid_answer` tính là sai): 100/102 = 0,980 [0,931; 0,998].
- **M1k**, trích đúng Khoản, trên 102 câu in-scope: 100/102 = 0,980 [0,931; 0,998].
- **R-đúng**, câu out_of_scope bị từ chối, trên 25 câu: 25/25 = 1,000 [0,863; 1,000].
- **R-nhầm**, câu in-scope bị từ chối, trên 102 câu: 2/102 = 0,020 [0,002; 0,069].
- **Câu answered có `unsupported_articles`:** 0/100 = 0,000.
- **Ngữ cảnh có liên quan** (đo tự động, spec 5.7; Điều đúng nằm trong `retrieved`): 102/102 = 1,000. Đúng như dự kiến của spec, số này gần trần nên không phân biệt được cấu hình.
- **Phân bố M4** trên các câu đã chấm: `dung` 100, `thieu` 0, `sai` 0; chưa chấm 0.
- **Độ ổn định của model chấm so với đáp án** (chấm lặp 20 câu, seed 7): 20/20 cùng mức. Mọi verdict của lượt đầu đều là `dung`, nên mẫu lặp không có câu `thieu` hay `sai` để so. Chỉ để báo cáo, số chính lấy từ lượt chấm đầu.

### 3. Hai câu in-scope bị từ chối

`q020` và `q080` (cả hai thuộc nhóm `paraphrase`) có kết cục `insufficient`. Hai câu này là nguyên nhân duy nhất của M1, M1k, M4 và M5 = 100/102 và của R-nhầm = 2/102. Cả hai không phải `invalid_answer` hay `error`.

### 4. Luật mở thử nghiệm reranker (spec 5.6)

|F| = 0, tức không có câu in-scope đã trả lời mà M1 sai. Số câu có Điều đúng trong `retrieved` nhưng không ở hạng 1 là 0. Luật cần |F| ≥ 5 và ít nhất 5 câu như vậy, nên thử nghiệm reranker không mở; reranker ở lại backlog.

### 5. Chấm so với đáp án: file, chấm lặp, cách ly

- **Lượt chấm so với đáp án:** 100 đơn vị (mọi câu in-scope answered), 3 batch, merge qua kiểm tra thiếu hoặc thừa `unit_id`, mức chấm và sha256. Chấm lặp: 20 câu chọn với seed 7, 1 batch, một worker Opus mới.
- **Rubric và hai brief không đổi:** sha256 của `eval/rubric.md`, `eval/judge_brief_support.md` và `eval/judge_brief_correctness.md` giống nhau trong `.meta.json` của lần chạy và của cả hai file verdict, và giống sha256 của file hiện tại. `git diff 1cf227b HEAD` trên ba file này rỗng.
- **Chấm lại do vi phạm cách ly (spec 9).** Vòng 1 có cả ba worker tự khai đã vi phạm allow-list:
  - `correctness-03` (worker đầu tiên `ctx_2312bc4da9d6`) chạy lệnh shell `cat` trên brief và batch, ngoài allow-list; worker tự khai. File verdict bị xóa, batch được chấm lại bằng worker mới.
  - `correctness-01` (`ctx_9bef5967ae7f`) và `correctness-02` (`ctx_3c53a1a3af69`) vi phạm tương tự, cũng tự khai: chạy shell `cat` trên brief trước khi đọc quy tắc tool của brief; `correctness-02` còn chạy `wc -c` trên batch và `ls` trên thư mục verdict. Cả ba file verdict của vòng 1 bị xóa khi chưa đọc.
  - Lần chấm lại đầu tiên của `correctness-03` (`ctx_ed8b6d52db82`) bị dừng trước khi xong, vì vi phạm vòng 1 hóa ra ảnh hưởng cả ba batch và tin nhắn giao việc đã được đổi, nên worker này đã khởi động bằng tin nhắn cũ; không file verdict nào của worker này được dùng.
- **Đổi quy trình, không đổi tiêu chí:** tin nhắn giao việc nay thêm câu "Đọc ba file bằng tool Read; không dùng shell (cat, type, ls, wc) để đọc hay liệt kê file." Cả ba batch được chấm lại bằng worker mới. Rubric và hai brief không bị sửa.
- **Transcript vòng 2** (`correctness-01` ↔ `ctx_641ccc44039a`, `correctness-02` ↔ `ctx_9e3d5254bbf3`, `correctness-03` ↔ `ctx_391cc05a2e7d`) được kiểm bằng `worker-read --source transcript --full`: chỉ có `Skill` `orchestration`, lệnh `orca`, `Read` ba file được phép và một `Write` vào đường dẫn verdict.
- **Mẫu chấm lặp** (seed 7, n = 20) do worker `ctx_716da038d5b7` chấm; transcript nằm trong allow-list.
- **Mốc thời gian:** các mốc là đồng hồ máy như đã ghi (`merged_at` của lượt chấm so với đáp án là 19:27:40 UTC = 02:27:40 giờ Việt Nam, của lượt chấm lặp là 19:28:46 UTC = 02:28:46 giờ Việt Nam). Các worker chạy song song; tám tác vụ chấm (ba của vòng 1, một lần chấm lại bị dừng, ba của vòng 2, một lần chấm lặp) được giữ trong run Orca `run_19b4aefb0acb`.
- **N1 (ghi chú để đọc audit):** `judge_batches.py` dùng lại cùng dãy `unit_id` (seed 29) giữa các lượt chấm và các lần chạy, nên cùng một id có thể là đơn vị khác nhau ở lượt khớp nguồn và lượt so với đáp án. Không thông tin nào lọt tới model chấm và `merge` vẫn kiểm tên batch cùng thành viên của batch; việc này chỉ buộc người đọc audit phải đọc kỹ hơn.

### 6. Chỉ số phụ

Các số sau do spec định nghĩa (5.2, 5.3, 5.4, 6.7) nhưng không gắn luật quyết định. Mục này không có số nào ngoài pre-registration, nên không có số thăm dò.

- **M1x**, câu answered có nguồn ngoài Điều đáp án: 3/100 = 0,030.
- **Theo nhóm** (M1 và M4 cho cùng số trên 102 câu; report không tách M1k và M5): direct 45/45 = 1,000; paraphrase 43/45 = 0,956; article_ref 12/12 = 1,000. Hai câu còn thiếu ở paraphrase là `q020` và `q080`; hai câu chưa đủ để kết luận nhóm paraphrase khó hơn.
- **Mẫu số phụ trên câu in-scope answered:** M1 100/100 = 1,000; M1k 100/100 = 1,000; M4 100/100 = 1,000.

### 7. Cổng eval truy xuất

Không áp dụng: Tuần 5 không đổi chunking, truy xuất, reranker hay prompt, nên không chạy `eval/run_eval.py` và không thêm dòng vào bảng đầu file.

### 8. Còn lại cho giai đoạn 2

Chấm khớp nguồn (M2, M2-câu, M3), phép thử bỏ đáp án (P1) trên bộ câu mới, và người duyệt 15 khẳng định nếu có. Bộ 127 câu cũng là bộ chọn cấu hình ở Tuần 4, nên số liệu giai đoạn 1 có thể lạc quan.
