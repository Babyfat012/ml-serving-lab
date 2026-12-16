# Đo qua VM

## Mục tiêu

Chạy `bench.py` **trên VM**, gọi vLLM qua tunnel (`127.0.0.1:9000`), cùng workload như [kiểm chứng phép đo](bench-validation-slo.md). So với số đo ngay trên laptop để tách: **TTFT qua VM = TTFT engine + mạng**.

## Khái niệm

```mermaid
sequenceDiagram
    participant B as bench.py (VM)
    participant T as tunnel
    participant V as vLLM (laptop)
    B->>T: request
    T->>V: ½ RTT
    Note over V: prefill (TTFT engine)
    V-->>T: token 1
    T-->>B: ½ RTT
    Note over B: TTFT qua VM ≈ TTFT engine + 1 RTT
    V-->>B: token 2 … N (chảy liên tục, mạng chỉ làm trễ cả dòng chứ không giãn khoảng cách)
```

- **TTFT** cộng thêm khoảng **1 RTT**: nửa vòng để request đi tới laptop, nửa vòng để token đầu đi về.
- **TPOT gần như không đổi.** Các token sau chảy liên tục qua cùng một kết nối. Mạng làm cả dòng trễ đi một khoảng cố định, chứ không làm giãn khoảng cách giữa các token. Chỉ khi mạng **giật** (jitter) thì TPOT p95 mới xấu đi.
- **Throughput không đổi**: GPU vẫn là chỗ thắt cổ chai.
- **RTT:** `bench.py` đo trung vị 20 lần `GET /version` và ghi vào cột `rtt_ms`. Trên laptop con số này khoảng 0.5 ms. Qua tunnel, đường đi là VM → sshd → kết nối SSH đi qua router (và có thể cả `enodia`) → laptop.
- **Đo khi nào:** bật `bench-mode` để người dùng thật không chen vào. Máy cần sạch là **laptop** (nơi chạy engine). Trên VM, `bench.py` không thấy GPU nên tự bỏ qua kiểm tra máy sạch.

## Các bước

### 1. Cài httpx trên VM (một lần)

```bash
sudo apt install -y python3-httpx
```

`bench.py` đã được chép sẵn vào `~/llm/bench/` trên VM.

### 2. Chuẩn bị laptop

- vLLM đang chạy, có API key ([reverse tunnel](reverse-tunnel.md)). Tunnel `llm-tunnel` đang active.
- Máy sạch: `sudo swapoff -a && sudo swapon -a`, tắt bớt app nặng, để GPU nguội vài phút.

### 3. Đo (cùng workload, gần nhau về thời gian)

**VM**: bật bench-mode, đo qua tunnel:

```bash
sudo bench-mode.sh on
cd ~/llm-serving
read -rsp "VLLM API key: " VLLM_API_KEY; echo; export VLLM_API_KEY
python3 bench/bench.py --url http://127.0.0.1:9000 --engine vllm@vm \
    --prompt-tokens 1024 --concurrency 1,8,32 --out results-vm.csv
```

**Laptop**: ngay sau đó, đo trực tiếp:

```bash
cd ~/eonsr/llm-serving
set -a; source ~/.config/llm-serving/env; set +a
uv run python llm/bench/bench.py --prompt-tokens 1024 --concurrency 1,8,32
```

**VM**: xong thì tắt bench-mode:

```bash
sudo bench-mode.sh off
```

### 4. Gom kết quả về laptop

```bash
cd ~/eonsr/llm-serving
scp -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -P 1109 phattl@eonsr.ddns.net:~/llm/results-vm.csv /tmp/
tail -n +2 /tmp/results-vm.csv >> llm/results/results.csv      # bỏ header, nối vào results.csv
```

Phân biệt hai nguồn bằng cột `engine`: `vllm` là đo trên laptop, `vllm@vm` là đo qua VM.

## Kiểm tra

Lập bảng (trung vị):

| c | | Laptop | Qua VM | Chênh | So với RTT |
|---|---|---|---|---|---|
| 1 | TTFT p50 | | | | ≈ 1 RTT? |
| 1 | TPOT p50 | | | ≈ 0? | |
| 8 | TTFT p50 | | | | |
| 32 | tok/s | | | ≈ 0? | |

Đạt khi: chênh TTFT ≈ RTT (sai lệch trong khoảng 1–2 ms); TPOT và throughput chênh dưới 5%.

Nếu chênh TTFT **lớn hơn nhiều** so với RTT thì có chỗ đang buffer. Nghi đầu tiên là SSH: nó gom các gói nhỏ lại trước khi gửi.

## Kết quả (2026-12-14)

Prompt 1024 token, sinh 128 token, mỗi mức 3 lần (trung vị). VM: session `2026-12-14T10:35:06` (giờ VM, UTC), engine `vllm@vm`. Laptop: session `2026-12-14T17:36:07`. Laptop chưa sạch hẳn (RAM khả dụng 4.7 GiB), GPU 77–82 °C.

| c | | Laptop | Qua VM | Chênh |
|---|---|---|---|---|
| 1 | TTFT p50 | 76 ms | 230 ms | **+154 ms** |
| 1 | TPOT p50 | 6.34 ms | 6.38 ms | 0.6% |
| 1 | tok/s | 145 | 123 | −16% (TTFT dài hơn nằm trong E2E của 1 request) |
| 8 | TTFT p50 / p95 | 427 / 587 ms | 553 / 761 ms | +126 / +174 ms |
| 8 | TPOT p50 | 9.27 ms | 9.44 ms | 1.8% |
| 32 | TTFT p50 / p95 | 1330 / 2476 ms | 1358 / 2485 ms | +28 / +9 ms |
| 32 | tok/s | 1053 | 1054 | 0% |

- **RTT qua tunnel: 43–84 ms, dao động mạnh.** Laptop và VM **không cùng mạng**: laptop không tới được `192.168.2.29:22` trực tiếp, nên tunnel đi ra internet (IP công khai `1.54.139.63`) rồi mới vòng vào VM.
- TPOT và throughput gần như không đổi, đúng dự đoán: GPU là thắt cổ chai, mạng chỉ làm trễ cả dòng token.
- **TTFT cộng thêm 65–160 ms, tức 1.5–3 RTT, không phải đúng 1 RTT.** Đo riêng trên VM (6 lần mỗi mức, giữ kết nối):

  | Prompt | Laptop | Qua VM | Cộng thêm |
  |---|---|---|---|
  | 8 | 21 ms | 126 ms | +105 |
  | 256 | 32 ms | 97 ms | +65 |
  | 1024 | 83 ms | 218 ms | +135 |
  | 2048 | 156 ms | 318 ms | +162 |

  - Không phải do mở kết nối mới: TTFT khi giữ kết nối là 222 ms, khi kết nối mới mỗi lần là 232 ms. Riêng `GET /version` thì kết nối mới tốn khoảng 170 ms so với 51 ms khi giữ kết nối, vì mỗi kết nối TCP mới phải mở thêm một kênh SSH. httpx và Open WebUI giữ kết nối nên tránh được phần này.
  - Phần lớn là dao động của internet (prompt 8 token còn chậm hơn 256). Phần còn lại tăng nhẹ theo kích thước request.
  - **Nghi vấn chưa kiểm chứng:** ssh `-N` (không TTY) không bật `TCP_NODELAY`, nên Nagle có thể giữ gói nhỏ lại.
- Ở c=32, phần mạng chìm trong thời gian xếp hàng prefill (khoảng 1.3 s), nên chênh gần như bằng 0.
- **Ảnh hưởng tới SLO:** người dùng thật chịu thêm khoảng 0.1–0.16 s TTFT (10–16% ngân sách 1 s). Ở c=8, TTFT p95 qua VM là 761 ms, vẫn dưới 1 s → **sức chứa 8 request đồng thời vẫn giữ**.
- **Hướng giảm** (chưa làm): khi laptop ở cùng mạng với VM thì cho tunnel đi đường LAN (RTT khoảng 1 ms); hoặc thay SSH tunnel bằng WireGuard/Tailscale (laptop đã có `tailscale0`), vừa có đường đi trực tiếp, vừa không bị Nagle của SSH.
