# bench.py: đo 1 request

## Mục tiêu

`bench/bench.py` gửi 1 request streaming tới vLLM, đo **TTFT / TPOT / E2E**, ghi 1 dòng vào `results.csv`. Chạy lại nhiều lần cho số gần nhau.

## Khái niệm

```mermaid
sequenceDiagram
    participant B as bench.py
    participant V as vLLM
    Note over B: t0 = gửi request
    B->>V: POST /v1/chat/completions (stream)
    Note over V: prefill: xử lý cả prompt một lượt
    V-->>B: token 1
    Note over B: t1 → TTFT = t1 − t0
    Note over V: decode: mỗi bước sinh 1 token
    V-->>B: token 2 … token N
    V-->>B: [DONE]
    Note over B: t2 → E2E = t2 − t0
```

| Chỉ số | Công thức | Ý nghĩa | Phụ thuộc chủ yếu vào |
|---|---|---|---|
| **TTFT** | t1 − t0 | Người dùng chờ bao lâu mới thấy chữ đầu | Độ dài prompt (prefill) |
| **TPOT** | (E2E − TTFT) / (N − 1) | Chữ chạy ra nhanh cỡ nào | Băng thông VRAM (decode) |
| **E2E** | t2 − t0 | Tổng thời gian | Cả hai |

`N` là số token sinh ra. Đổi TPOT ra tốc độ đọc: `1 / TPOT` = token/giây.

**Để số đo tái lập được, phải cố định workload:**
- `"temperature": 0`: lần nào model cũng chọn cùng token.
- `"max_tokens": 128` + `"ignore_eos": true` (tham số riêng của vLLM): luôn sinh đúng 128 token, không tự dừng sớm. Ở [cài vLLM](vllm-setup.md) bạn đã thấy `finish_reason` quyết định số token sinh ra.
- `"stream_options": {"include_usage": true}`: chunk cuối có `usage` với `prompt_tokens`, `completion_tokens`. **Lấy N từ đây, đừng đếm chunk.** Một chunk không phải lúc nào cũng đúng 1 token.
- Prompt cố định, ghi vào code.

**Warmup:** gửi 1–2 request bỏ đi trước khi đo. Bài học từ TFLOPS ở [môi trường laptop](laptop-setup.md): không warmup thì số đo lệch.

**Đồng hồ:** dùng `time.perf_counter()`, không dùng `time.time()`. `time.time()` có thể nhảy khi hệ thống chỉnh giờ.

## Viết `bench/bench.py`

Code đã viết sẵn, dùng `httpx` (vLLM kéo theo). Đọc theo thứ tự các bước sau:

1. Gửi request bằng `httpx.Client().stream("POST", url, json=payload)`.
2. Duyệt `response.iter_lines()`. Mỗi dòng có dạng `data: {...}`; bỏ dòng rỗng; gặp `data: [DONE]` thì dừng.
3. `json.loads` phần sau `data: `. Chunk đầu tiên có `delta.content` **khác rỗng** thì ghi t1 (chunk đầu tiên của vLLM chỉ có `role`, content rỗng; xem lại output ở [cài vLLM](vllm-setup.md)).
4. Chunk có `usage` thì lấy `completion_tokens`.
5. Tính TTFT, TPOT, E2E (ms), in ra màn hình, rồi append 1 dòng vào `results.csv`.

Cột của `results.csv` ([đo nhiều request](bench-concurrency.md) sẽ thêm cột, nên viết header theo tên cột):

```
timestamp,engine,model,concurrency,prompt_tokens,output_tokens,ttft_ms,tpot_ms,e2e_ms
```

Tham số dòng lệnh tối thiểu: `--url` (mặc định `http://127.0.0.1:8000`) và `--runs` (số lần đo). Dùng `argparse`.

## Kiểm tra

```bash
# server vLLM đang chạy ở terminal khác
uv run python llm/bench/bench.py --runs 5
```

Đạt khi:
- `output_tokens` = 128 ở mọi lần.
- 5 lần đo, TPOT chênh nhau dưới khoảng 10%.
- **So với log của vLLM:** server in `Avg generation throughput: ... tokens/s` mỗi vài giây. Lúc đang chạy 1 request, con số đó phải gần `1000 / TPOT`.

**Ước lượng trước để biết số đo có hợp lý không:** mỗi bước decode phải đọc toàn bộ trọng số (khoảng 1 GB) từ VRAM. Băng thông VRAM của RTX 3050 Laptop khoảng 192 GB/s → trần lý thuyết khoảng 5 ms/token. Thực tế sẽ chậm hơn. Nếu bạn đo ra **nhanh hơn** 5 ms thì gần như chắc chắn code đo sai.

## Kết quả (2026-12-14)

Prompt 48 token, sinh 128 token, 5 lần, trung vị:
- TTFT **13.5 ms** · TPOT **6.29 ms** (159 tok/s) · E2E **812 ms** · TPOT chênh 0.2%.
- Trần decode lý thuyết ≈ 1 GB / 192 GB/s ≈ 5.2 ms/token → dùng khoảng **83% băng thông VRAM**.
