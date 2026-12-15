# PLAN — LLM Serving trên phần cứng hạn chế

> Cập nhật: 2026-12-09. Plan sống: sai chỗ nào thì sửa file này, ghi lý do vào mục **Nhật ký thay đổi**.

## 1. Kiến trúc

```mermaid
flowchart LR
    U["User (trình duyệt)"] -->|HTTPS| N

    subgraph VM["VM test-vm — 2 CPU / 2.6 GiB, sau NAT (eonsr.ddns.net:1109)"]
        N["Nginx"] --> W["Open WebUI :8080"]
        W --> T["Đầu tunnel 127.0.0.1:9000"]
        P["Prometheus"] --> T
        BV["bench.py (đo qua VM)"] --> T
    end

    subgraph L["Laptop — RTX 3050 4 GB"]
        V["vLLM :8000"]
        E["Mini engine (track Học)"]
        BL["bench.py (đo trực tiếp)"] --> V
        BL --> E
    end

    T -.->|"reverse SSH tunnel (laptop chủ động mở)"| V
```

## 2. Lộ trình

```mermaid
flowchart TD
    subgraph S["Track Sản phẩm — dùng cái có sẵn, dựng hệ thống thật"]
        S0["S0 Môi trường laptop"] --> S1["S1 vLLM chạy local"]
        S1 --> S2["S2 bench.py: 1 request"]
        S2 --> S3["S3 bench.py: nhiều request + plot"]
        S3 --> S4["S4 Kiểm chứng bench, đo nền, chốt SLO"]
        S4 --> S5["S5 Bảo mật VM"]
        S5 --> S6["S6 Reverse tunnel"]
        S6 --> S7["S7 Open WebUI"]
        S7 --> S8["S8 Nginx + chế độ benchmark"]
        S8 --> S9["S9 Đo qua VM"]
        S9 --> S10["S10 Prometheus"]
        S10 --> S11["S11 Mở cho user thật"]
    end

    subgraph H["Track Học — tự viết lõi, đo phần còn lại trên engine có sẵn"]
        H1["H1 Nạp trọng số + RMSNorm"] --> H2["H2 RoPE"]
        H2 --> H3["H3 Attention + GQA"]
        H3 --> H4["H4 MLP + ghép cả model"]
        H4 --> H5["H5 Sinh token, chưa cache"]
        H5 --> H6["H6 KV cache"]
        H6 --> H7["H7 Static batching"]
        H7 --> H8["H8 Continuous batching + server"]
        H8 --> H9["H9 RQ3 So sánh engine"]
        H9 --> H10["H10 RQ4 Lượng tử hóa"]
        H10 --> H11["H11 RQ5 Prefix caching + paged KV"]
        H11 --> H12["H12 RQ6 Offload + speculative"]
    end

    S10 -->|"bắt đầu track Học"| H1
```

S11 làm lúc nào cũng được sau S10, không chặn track Học.

### Track Sản phẩm

| Phase | Làm gì | Xong khi |
|---|---|---|
| S0 | `uv` + Python 3.12 + PyTorch CUDA | `torch.cuda.is_available()` là `True` |
| S1 | Cài vLLM, `vllm serve` Qwen2.5-0.5B-Instruct | `curl` nhận được câu trả lời streaming |
| S2 | `bench.py` gửi 1 request, đo TTFT / TPOT / E2E, ghi `results.csv` | Số đo hợp lý, lặp lại ổn định |
| S3 | Gửi N request đồng thời (1→32), kiểm tra máy sạch trước khi đo, 3 lần lấy trung vị, `plot.py` | Có biểu đồ throughput / TTFT theo số request |
| S4 | So `bench.py` với `vllm bench serve`; đo nền RQ1, RQ2; chốt SLO | Chênh dưới 5%; SLO ghi vào plan |
| S5 | VM: user có sudo, SSH chỉ dùng key, tắt root, `ufw`, `fail2ban`, `unattended-upgrades` | Đăng nhập bằng user mới được, root bị từ chối |
| S6 | User `tunnel` + key bị giới hạn, `ssh -R`, autossh/systemd, vLLM `--api-key` | `curl` từ VM gọi được vLLM; key tunnel không mở được shell |
| S7 | Open WebUI bằng Docker, chỉ nghe `127.0.0.1`, admin duyệt user, tắt RAG | Bạn chat được qua `ssh -L` |
| S8 | Nginx đứng trước Open WebUI (cấu hình streaming), `maintenance.html`, `bench-mode.sh on/off` | Streaming mượt; bật bench-mode thì hiện trang bảo trì |
| S9 | Chạy `bench.py` trên VM qua tunnel, ghi kèm RTT | Tách được: TTFT qua VM = TTFT engine + mạng |
| S10 | Prometheus trên VM đọc `/metrics` của vLLM qua tunnel | Thấy TTFT và số request đang chạy của traffic thật |
| S11 | Port forward 80/443, certbot cho `eonsr.ddns.net`, `limit_req` | User đầu tiên vào được qua HTTPS |

### Track Học

| Phase | Làm gì | Xong khi |
|---|---|---|
| H1 | Đọc safetensors, viết RMSNorm | Test so với `Qwen2RMSNorm` pass |
| H2 | RoPE | Test so với rotary của HF pass |
| H3 | Attention có causal mask + GQA | Đầu ra lớp attention khớp HF |
| H4 | MLP SwiGLU, ghép 24 layer thành model | Logits khớp HF, sai số dưới 1e-3 |
| H5 | Vòng lặp sinh token, chưa có cache | Sinh ra văn bản đúng; đo được thời gian tăng theo độ dài |
| H6 | KV cache, tách prefill và decode | Decode nhanh hơn rõ rệt; so với giới hạn băng thông VRAM (khoảng 192 GB/s) |
| H7 | Static batching | Throughput tăng theo kích thước batch |
| H8 | Continuous batching + server FastAPI chuẩn OpenAI, trả `x_metrics` | Nhanh hơn rõ rệt so với không batching; đo bằng `bench.py` cạnh vLLM |
| H9 | RQ3: cài llama.cpp, so với vLLM trên cùng workload | Biểu đồ + giải thích vì sao khác |
| H10 | RQ4: FP16 / Q8 / Q4 / AWQ, lượng tử hóa KV cache, perplexity wikitext-2 | Bảng đánh đổi tốc độ / VRAM / chất lượng |
| H11 | RQ5: bật/tắt prefix caching; đọc source paged KV của vLLM | TTFT giảm bao nhiêu; ghi chú paged KV |
| H12 | RQ6: offload layer sang CPU (llama.cpp), speculative decoding | Khi nào có lợi trên máy này |

**Để sau (không bắt buộc):** nâng VM lên 8 GB + Grafana · LiteLLM chạy model dự phòng bằng CPU trên VM khi laptop tắt · tự viết kernel attention bằng Triton.

### Track D: ml-serving-lab, tìm sản phẩm bằng ảnh/mô tả (ML Engineer)

Đặc tả đầy đủ, dùng làm nguồn tham chiếu: [`ml-serving/SPEC.md`](../ml-serving/SPEC.md). Web app chạy 24/7 trên VM (CLIP int8 + vector catalog Amazon Electronics). Embed và fine-tune trên Colab. Lộ trình nằm trong file đó.

## 3. Quy tắc

- **Tự viết lõi, không làm lại cái đã có.** Chỉ tự viết: forward, KV cache, batching (H1–H8). `bench.py`, `plot.py` do Claude viết, bạn đọc hiểu và chạy. Phần còn lại dùng vLLM, llama.cpp, Open WebUI, Nginx, Prometheus.
- **Bạn tự viết code.** Claude giải thích, viết test trước, review. Khi bí thì Claude gợi ý từng bước, không đưa lời giải.
- `engine/` chỉ được import `torch`, `safetensors`, `tokenizers`. `transformers` chỉ dùng trong `tests/` làm đáp án.
- **Đo khi máy sạch:** không dùng swap, còn ít nhất 6 GB RAM trống, đo 3 lần lấy trung vị, ghi nhiệt độ GPU và phiên bản phần mềm. Khi đo có kiểm soát thì bật `bench-mode` để user thật không chen vào.
- **Xong một phase khi đủ:** kiểm tra ở cột "Xong khi" đạt; có số đo (nếu phase có đo); bạn tự commit và gắn tag.
- **Git:** bạn tự chạy mọi lệnh git làm thay đổi repo. Chỉ một nhánh `main`, mỗi phase một tag.
- **Tài liệu:** `docs/<phase>.md` được viết khi bắt đầu phase đó. Phase sản phẩm có sẵn lệnh và cấu hình; phase học chỉ có khái niệm và test, không có lời giải.

## 4. Các quyết định đã chốt

| Chủ đề | Quyết định | Lý do |
|---|---|---|
| Model | Qwen2.5-0.5B-Instruct FP16 (khoảng 1 GB); 1.5B từ H10 | Vừa 4 GB VRAM, kiến trúc đơn giản |
| Môi trường | `uv`, Python 3.12, `uv.lock` | Python máy là 3.14, vLLM chưa hỗ trợ |
| Engine | Sản phẩm dùng vLLM; so sánh với llama.cpp; bỏ Ollama | Ollama chạy llama.cpp bên dưới |
| Gateway | Chưa có. Open WebUI gọi thẳng vLLM; thêm LiteLLM khi cần dự phòng hoặc giới hạn request | Open WebUI đã lo tài khoản, phân quyền, thống kê |
| Chỉ số | vLLM `/metrics` → Prometheus trên VM; `results.csv` từ `bench.py` | Laptop yếu và không bật thường xuyên |
| Tải để đo | Số request đồng thời cố định 1→32; thêm Poisson từ H8 | Dễ tái lập trước, sát thực tế sau |
| SLO | **TTFT p95 ≤ 1 s, TPOT p50 ≤ 50 ms** (chốt ở S4) | Theo trải nghiệm người dùng. Mốc sức chứa: vLLM mặc định, prompt 1024 token → **8 request đồng thời**; TTFT là ràng buộc chặt |
| Chất lượng | Perplexity trên wikitext-2 | So trực tiếp được với llama.cpp |
| Đo qua VM | `bench.py` chạy trên VM, gọi `127.0.0.1:9000` | Chỉ qua internet một chặng |
| Laptop tắt | User thấy "offline"; chấp nhận | Dự phòng bằng CPU để sau |
| Reverse proxy | Nginx + certbot | Bạn quen Nginx |
| Mở cho user | Port forward 80/443 + `eonsr.ddns.net` | Quản trị viên cho phép; miễn phí; hợp với Nginx + certbot |
| Bảo mật VM | Chỉ mở cổng cần thiết; Open WebUI, tunnel, Prometheus chỉ nghe `127.0.0.1`; key tunnel bị giới hạn; vLLM có API key | VM ở trên internet và đứng trước GPU của bạn |
| Nâng VM | Chưa cần. Khi nâng thì ưu tiên RAM | Open WebUI và Prometheus tốn RAM, CPU gần như rảnh |

## 5. Mở cho user thật (S11)

**Đã chốt:** port forward 80/443 trên router về VM `test-vm` (`192.168.2.29`; SSH từ ngoài qua cổng 1109), đã được quản trị viên cho phép. Tên miền dùng luôn `eonsr.ddns.net`.

**Kiểm tra trước khi làm S11:**
- [ ] Từ mạng ngoài (ví dụ điện thoại dùng 4G), `curl http://eonsr.ddns.net` tới được VM. Nếu nhà mạng chặn cổng 80 thì certbot không xin được chứng chỉ, phải đổi sang cách xác minh qua cổng 443 hoặc DNS.
- [ ] Quản trị viên xác nhận cổng 443 của IP này **dành riêng cho VM**, không máy nào khác cần.
- [ ] Biết ai giữ tài khoản No-IP và ai lo gia hạn hostname. Bản miễn phí phải xác nhận định kỳ, quên xác nhận thì hostname bị xóa.
- [ ] Nếu certbot báo lỗi giới hạn cấp chứng chỉ (rate limit) cho `ddns.net`, hoặc không chắc được hai điểm trên: chuyển sang DuckDNS (tài khoản của bạn), Nginx chỉ phải đổi tên miền.

## 6. Cấu trúc repo

```
deploy/            # ở gốc repo, dùng chung với Track D: nginx.conf, maintenance.html, bench-mode.sh, docker-compose (VM)
llm-serving/
  PLAN.md
  docs/            # hướng dẫn từng phase: S0.md, S1.md, ... H1.md, ...
  bench/           # bench.py, plot.py
  results/         # results.csv, plot.png
  engine/          # mini engine (track Học)
  tests/           # test cho track Học (pytest)
```

File chỉ được tạo khi phase cần tới.

## 7. Nhật ký thay đổi

- 2026-12-15: Sắp xếp lại repo: Track S vào `llm-serving/` (file này, `docs/`, `bench/`, `results/`), Track D vào `ml-serving/`, `deploy/` ở gốc dùng chung. `bench.py` / `plot.py` mặc định ghi vào `llm-serving/results/`.
- 2026-12-15: Track D đổi đề tài thành ml-serving-lab (tìm sản phẩm bằng ảnh/mô tả); xem `ml-serving/SPEC.md` §14.
- 2026-12-14: Thêm Track D (ML Engineer): phân loại sản phẩm Amazon Reviews 2023, cascade CLIP (VM) → LLM (laptop). Đặc tả trong `ml-serving/SPEC.md`.
- 2026-12-14: VM thật là `test-vm` 192.168.2.29, SSH cổng 1109, Ubuntu 24.04 (không phải 192.168.2.34).
- 2026-12-14: Chốt SLO sau S4. `bench.py` gửi prompt bằng token id ngẫu nhiên (`--prompt-tokens`), thấp hơn TTFT thật khoảng 9 ms/request do bỏ qua bước tokenize. PDF ghi sai vài thông số máy: công suất GPU thật là 60 W (không phải 30 W), RAM 14 GiB (không phải 8 GB).
- 2026-12-14: `bench.py`, `plot.py` chuyển sang Claude viết để đi nhanh hơn.
- 2026-12-14: Bỏ `notes/<phase>.md` — tốn thời gian, ít giá trị; số đo quan trọng ghi thẳng vào mục **Kết quả** của `docs/<phase>.md`.
- 2026-12-09: Chốt cách mở cho user: port forward + `eonsr.ddns.net`.
- 2026-12-09: Bản đầu, chốt sau buổi grilling. PDF "Tổng quan bài toán" chỉ dùng để tham khảo.
