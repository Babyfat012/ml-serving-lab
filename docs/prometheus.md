# Prometheus: theo dõi traffic thật

## Mục tiêu

Prometheus trên VM đọc `/metrics` của vLLM qua tunnel mỗi 5 s, lưu 30 ngày. Xem được: TTFT, TPOT, số request đang chạy/chờ, tok/s, KV cache, laptop có online không, và cảnh báo khi vượt SLO.

## Khái niệm

```mermaid
flowchart LR
    V["vLLM laptop<br/>/metrics"] -->|tunnel| T["VM 127.0.0.1:9000"]
    T -->|"mỗi 5 s"| P["Prometheus<br/>127.0.0.1:9091"]
    NE["node-exporter :9100<br/>(sẵn có)"] -->|"mỗi 15 s"| P
    P --> UI["UI qua ssh -L 9091"]
```

- **Pull, không push:** Prometheus tự đi lấy `/metrics` theo chu kỳ (scrape). vLLM không cần biết Prometheus tồn tại. Laptop tắt thì `up{job="vllm"} = 0`, và chính chuỗi `up` này là lịch sử online/offline của laptop.
- **Counter / gauge / histogram:**
  - *Counter* chỉ tăng, ví dụ `generation_tokens_total`. Không đọc giá trị thô mà đọc tốc độ: `rate(...[1m])` = tok/s. vLLM khởi động lại làm counter về 0, nhưng `rate` tự xử lý được.
  - *Gauge* là giá trị tức thời, ví dụ `num_requests_running`, `kv_cache_usage_perc`.
  - *Histogram* đếm số request rơi vào từng **bucket** (`le` = "nhỏ hơn hoặc bằng"). p95 được **nội suy** từ bucket nên chỉ chính xác tới độ rộng bucket.
- **Độ phân giải bucket của vLLM 0.35:**
  - TTFT: …, 0.25, 0.5, 0.75, **1.0**, 2.5 s.
  - TPOT: **0.01**, 0.025, **0.05**, … s.

  Hệ quả:
  - Ngưỡng SLO (1 s, 50 ms) **trùng mép bucket**, nên câu hỏi "bao nhiêu % request đạt SLO" có đáp án **chính xác**.
  - Còn p95 TTFT nằm giữa 0.5 và 0.75 thì sai số có thể tới ±100 ms. TPOT < 10 ms thì p50 chỉ nói được "< 10 ms".
  - Số chính xác vẫn lấy từ `bench.py`; Prometheus để **theo dõi xu hướng** và **đếm vi phạm SLO**.
- **vLLM đo phía server:** TTFT trong `/metrics` tính từ lúc request tới vLLM, **chưa gồm mạng**. Người dùng thật chịu thêm khoảng 0.1–0.16 s ([đo qua VM](bench-through-vm.md)).
- **Prometheus riêng, không dùng bản snap có sẵn:** trên VM đã có Prometheus 2.37 (snap, năm 2022) ở `:9090`, cấu hình mặc định chỉ tự đo chính nó. Không rõ ai cài nên **không đụng**. Bản của dự án chạy trong `docker-compose.yml`, cấu hình nằm trong git, nghe `127.0.0.1:9091`, giới hạn RAM 300 MB.
- **Bỏ qua Grafana:** UI của Prometheus vẽ được đồ thị. Thêm Grafana khi cần dashboard cho người khác xem.

## Các bước

### 1. Chép file lên VM (trên laptop)

```bash
cd ~/eonsr/llm-serving
scp -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -P 1109 \
    deploy/docker-compose.yml deploy/prometheus.yml deploy/alerts.yml \
    phattl@eonsr.ddns.net:~/llm-serving/deploy/
```

### 2. Chạy (trên VM)

```bash
cd ~/llm-serving/deploy
sudo docker compose up -d          # tải image prom/prometheus:v3.5.0 (~100 MB), Open WebUI không bị khởi động lại
sudo docker compose ps
```

### 3. Mở UI (trên laptop)

```bash
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p 1109 -N -L 9091:127.0.0.1:9091 phattl@eonsr.ddns.net
```

Mở <http://localhost:9091>, chọn tab **Query**, dán query bên dưới, rồi chọn **Graph**.

## Query hay dùng

| Câu hỏi | PromQL |
|---|---|
| Laptop/vLLM online? | `up{job="vllm"}` |
| Đang chạy / đang chờ | `vllm:num_requests_running`, `vllm:num_requests_waiting` |
| tok/s sinh ra | `rate(vllm:generation_tokens_total[1m])` |
| TTFT p95 (5 phút) | `histogram_quantile(0.95, sum by (le) (rate(vllm:time_to_first_token_seconds_bucket[5m])))` |
| **% request đạt SLO TTFT** (chính xác) | `sum(rate(vllm:time_to_first_token_seconds_bucket{le="1.0"}[5m])) / sum(rate(vllm:time_to_first_token_seconds_count[5m]))` |
| **% request đạt SLO TPOT** (chính xác) | `sum(rate(vllm:request_time_per_output_token_seconds_bucket{le="0.05"}[5m])) / sum(rate(vllm:request_time_per_output_token_seconds_count[5m]))` |
| KV cache đầy bao nhiêu | `vllm:kv_cache_usage_perc` |
| Preemption (KV cache hết chỗ) | `increase(vllm:num_preemptions_total[1h])` |
| Số request trong 24 h | `increase(vllm:request_success_total[24h])` |
| RAM trống của VM | `node_memory_MemAvailable_bytes / 2^20` |

Khi không có traffic, các query `rate` trả `NaN` vì chia 0. Đó là bình thường.

Cảnh báo (`deploy/alerts.yml`, xem ở tab **Alerts**):
- `VLLMDown`: không đọc được vLLM liên tục 2 phút.
- `TTFTp95OverSLO`: TTFT p95 > 1 s liên tục 5 phút.
- `TPOTp50OverSLO`: TPOT p50 > 50 ms liên tục 5 phút.

Chưa có Alertmanager nên cảnh báo chỉ hiện trong UI, không gửi đi đâu.

## Kiểm tra

Trên **VM**:

```bash
curl -s 127.0.0.1:9091/-/ready                                                   # ✅ Prometheus Server is Ready.
curl -s 127.0.0.1:9091/api/v1/targets | python3 -c "import json,sys; [print(t['labels']['job'], t['health']) for t in json.load(sys.stdin)['data']['activeTargets']]"
                                                                                 # ✅ vllm up, node up, prometheus up
sudo ss -tlnp | grep 9091                                                        # ✅ chỉ 127.0.0.1:9091
free -m | sed -n 2p                                                              # RAM còn lại
```

Trên **UI** (localhost:9091):
- ✅ Chat vài câu trên Open WebUI: `vllm:num_requests_running` có nhảy lên 1, `increase(vllm:request_success_total[10m])` tăng.
- ✅ Tắt vLLM trên laptop → `up{job="vllm"}` về 0, sau 2 phút tab **Alerts** hiện `VLLMDown` FIRING. Bật lại thì alert tự hết.

## Kết quả

Chạy thử trên laptop (2026-12-14), trỏ thẳng vào vLLM local, bench c=8, prompt 1024, 10 lần:

| | bench.py (client) | Prometheus (histogram vLLM) |
|---|---|---|
| TTFT p50 | 424 ms | 390 ms |
| TTFT p95 | 584 ms | 708 ms (nội suy giữa bucket 0.5–0.75) |
| % TTFT ≤ 1 s | 100% | 100% (chính xác) |
| TPOT p50 | 9.21 ms | 6.9 ms (mọi giá trị < bucket 10 ms → vô nghĩa) |
| Running tối đa | 8 | 8 |
| tok/s | 637 | 630 (đỉnh, cửa sổ 15 s) |

→ Prometheus đúng về số request, throughput và tỉ lệ đạt SLO. p50/p95 bị bucket làm lệch, nên đừng dùng để báo số chính xác.

Trên VM (2026-12-14):
- `docker compose up -d` chỉ thêm container `prometheus`; Open WebUI vẫn chạy, không bị khởi động lại.
- 3 target `vllm`, `node`, `prometheus` đều **up**. Scrape vLLM qua tunnel mất khoảng 190 ms, node khoảng 90 ms.
- Chỉ nghe `127.0.0.1:9091`. Prometheus dùng khoảng **82 MiB** RAM; VM còn khoảng 1.15 GiB trống.
- 3 cảnh báo đã nạp, đang ở trạng thái inactive.
- Traffic thật: chat trên Open WebUI → `vllm:num_requests_running` nhảy lên 1 trên đồ thị.
- Tắt vLLM lúc 17:52:48 → `up{job="vllm"}=0` ngay lần scrape kế tiếp → `VLLMDown` **FIRING** khoảng 3 phút sau (luật được đánh giá mỗi 1 phút + `for: 2m`). Xem sớm hơn thì sẽ thấy INACTIVE/PENDING, không phải lỗi.
- Bẫy nhỏ: `curl` ngay sau `up -d` báo lỗi JSON vì Prometheus cần vài giây để sẵn sàng. Target `prometheus` hiện `unknown` tới lần scrape đầu tiên (15 s).
