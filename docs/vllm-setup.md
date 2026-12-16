# vLLM chạy local

## Mục tiêu

`vllm serve` Qwen2.5-0.5B-Instruct trên laptop, `curl` nhận được câu trả lời streaming qua API chuẩn OpenAI.

## Khái niệm

```mermaid
flowchart LR
    C["curl / bench.py / Open WebUI"] -->|"HTTP, chuẩn OpenAI<br/>/v1/chat/completions"| A["API server (FastAPI)"]
    A --> S["Scheduler<br/>continuous batching"]
    S --> M["Model trên GPU"]
    S <--> K["KV cache<br/>(chia thành block — paged)"]
```

- **API chuẩn OpenAI:** vLLM nói cùng "ngôn ngữ" với API của OpenAI. Mọi client viết cho OpenAI (Open WebUI, thư viện `openai`, `bench.py` sau này) đều gọi được vLLM mà không phải sửa gì.
- **VRAM được chia thế nào:** lúc khởi động, vLLM nạp trọng số (khoảng 1 GB), chạy thử một lượt để đo bộ nhớ tạm cần cho tính toán, capture CUDA graph, rồi mới cấp KV cache. Ở bản 0.35, lúc khởi động vLLM chỉ cấp KV cache vừa đủ cho một ngưỡng (log `Extended KV cache to 896 blocks`, 0.66 GiB), không chiếm 90% VRAM như các bản cũ. **Đo ở [kiểm chứng phép đo](bench-validation-slo.md) cho thấy nó không tự mở rộng khi tải tăng**: ở 64 request, VRAM vẫn đứng yên và vLLM phải preempt. Muốn KV cache lớn hơn thì đặt `--kv-cache-memory` (log khởi động có gợi ý con số).
- **KV cache cho mỗi token:** mỗi token đã xử lý được lưu lại K và V ở mọi layer:
  `2 (K và V) × số layer × số KV head × head_dim × số byte mỗi số`.
  Tra các giá trị trong `config.json` của model (`num_hidden_layers`, `num_key_value_heads`, `hidden_size / num_attention_heads`), tự tính ra số byte. Sau đó chia dung lượng KV cache cho con số này rồi so với log của vLLM.
- **dtype:** `config.json` của Qwen2.5 ghi `bfloat16`, nên vLLM tự chọn BF16. BF16 và FP16 cùng 2 byte, cùng kích thước; RTX 3050 (kiến trúc Ampere) chạy được cả hai.
- **CUDA graph:** lúc khởi động vLLM "ghi lại" chuỗi kernel của bước decode cho vài kích thước batch, để về sau chạy lại mà không tốn thời gian CPU phát lệnh từng kernel. Vì vậy khởi động mất thêm vài chục giây và tốn thêm một ít VRAM.

## Các bước

Chạy trong `~/eonsr/llm-serving`.

```bash
# 1. vLLM ghim torch==2.14.0, mà môi trường laptop đã ghi torch>=2.15.0 vào pyproject.toml.
#    Bỏ torch khỏi danh sách phụ thuộc trực tiếp; vllm sẽ tự kéo đúng bản torch nó cần.
uv remove torch
uv add vllm

# 2. Kiểm tra lại GPU với bản torch mới (chạy lại đoạn kiểm tra trong docs/laptop-setup.md)

# 3. Chạy server. Chỉ nghe 127.0.0.1: chưa có API key thì không mở ra mạng LAN.
#    Lần đầu sẽ tải model (~1 GB) về ~/.cache/huggingface.
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000
```

Chờ tới khi thấy `Application startup complete`. Trong log khởi động, tìm và chép lại vào ghi chú:
- dòng báo bộ nhớ cho trọng số model,
- dòng báo `GPU KV cache size: ... tokens`,
- dòng báo `Maximum concurrency for ... tokens per request`.

## Kiểm tra

Mở terminal khác:

```bash
# Model đã được nạp
curl -s http://127.0.0.1:8000/v1/models

# Streaming: -N để curl in ngay từng mảnh, không gom lại
curl -N http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "messages": [{"role": "user", "content": "Giải thích KV cache trong 3 câu."}],
    "max_tokens": 200,
    "stream": true
  }'

# VRAM lúc server đang chạy
nvidia-smi --query-gpu=memory.used,memory.total,temperature.gpu --format=csv
```

Đạt khi:
- `/v1/models` trả về tên model,
- lệnh `curl` thứ hai in ra **từng dòng** `data: {...}` lần lượt, rồi kết thúc bằng `data: [DONE]`,
- `memory.used` khoảng 2.4 GB.

Dừng server: `Ctrl+C`.

**Nếu lỗi:**
- Hết VRAM (`CUDA out of memory` hoặc báo không còn chỗ cho KV cache): thêm `--gpu-memory-utilization 0.8`. Nếu vẫn lỗi thì thêm `--max-model-len 8192` (mặc định là 32768) và `--enforce-eager` (bỏ CUDA graph).
- Hết RAM hoặc máy bị đơ khi khởi động: `free -h`. Lúc mình kiểm tra, RAM khả dụng chỉ còn khoảng 3.7 GB và swap đã dùng 1.7 GB. Hãy tắt bớt trình duyệt/ứng dụng trước khi chạy.
- `uv add vllm` báo xung đột phiên bản torch: xem `pyproject.toml`, chắc chắn không còn dòng `torch>=...`.

## Kết quả (2026-12-14)

- vllm 0.35.0, torch 2.14.0+cu130.
- VRAM: weights + non-torch 1.17 GiB · activation 0.25 GiB · CUDA graph 0.37 GiB · KV cache 0.66 GiB (896 block × 64 token; không tự mở rộng khi tải tăng, xem [kiểm chứng phép đo](bench-validation-slo.md)).
- KV mỗi token = 2 × 24 × 2 × 64 × 2 B = **12 288 B** → 57 344 token ≈ 0.66 GiB, khớp log. Max concurrency ở 32 768 token/request: 1.75.
- Streaming chạy. Tiếng Việt hay bị tách 2 token/chữ (`nh`+`au`) → tốn token hơn tiếng Anh. Model 0.5B trả lời sai về KV cache → giới hạn chất lượng.

## Đọc thêm

- vLLM — OpenAI-compatible server: https://docs.vllm.ai/en/latest/serving/openai_compatible_server.html
- vLLM — các tham số của `vllm serve`: https://docs.vllm.ai/en/latest/configuration/engine_args.html
- Qwen2.5-0.5B-Instruct `config.json`: https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json
