# Kiểm chứng bench.py, đo nền RQ1 + RQ2, chốt SLO

## Mục tiêu

1. **Kiểm chứng:** `bench.py` và công cụ chính thức `vllm bench serve` chênh nhau dưới 5% trên cùng workload. Nếu không đạt thì mọi số đo sau này đều đáng ngờ.
2. **RQ1, giới hạn phần cứng:** tốc độ decode đạt bao nhiêu phần trăm giới hạn băng thông VRAM?
3. **RQ2, batching:** throughput và độ trễ thay đổi thế nào khi số request đồng thời tăng? Điểm bão hòa ở đâu?
4. **Chốt SLO** (T1, T2) và ghi vào [thiết kế](design.md).

## Khái niệm

**Workload của bài này khác [đo một request](bench-single-request.md) và [đo nhiều request](bench-concurrency.md).** PDF yêu cầu prompt dài khoảng 300–2000 từ. Prompt 48 token của [đo nhiều request](bench-concurrency.md) quá ngắn, gần như không tốn thời gian prefill. Từ bài này, `bench.py --prompt-tokens N` gửi prompt gồm **N token id ngẫu nhiên** qua `/v1/completions`:
- Độ dài chính xác tới từng token. Script tự kiểm tra `prompt_tokens == N`.
- **Mỗi request một prompt khác nhau.** vLLM bật **prefix caching** mặc định: nếu nhiều request có cùng đoạn đầu (tối thiểu 1 block = 64 token), vLLM dùng lại KV cache đã tính và bỏ qua prefill → TTFT thấp giả tạo. Kiểm tra bằng `curl -s localhost:8000/metrics | grep prefix_cache_hits`: phải giữ nguyên 0. Prefix caching sẽ được đo riêng ở RQ5.
- Văn bản ngẫu nhiên không có nghĩa, nhưng tốc độ engine không phụ thuộc nội dung, chỉ phụ thuộc số token. Đây cũng là cách `vllm bench serve --dataset-name random` làm.

**Prefill và decode bị giới hạn bởi hai thứ khác nhau:**

| | Prefill | Decode |
|---|---|---|
| Làm gì | Xử lý cả prompt trong một lượt | Sinh 1 token mỗi bước |
| Giới hạn bởi | **Tính toán** (khoảng 2 × số tham số × số token FLOP) | **Băng thông VRAM** (mỗi bước đọc lại toàn bộ trọng số) |
| Trần trên máy này | khoảng 14 TFLOPS (đo ở [môi trường laptop](laptop-setup.md)) | 192 GB/s lý thuyết, 183 GB/s đo được |
| Thể hiện qua | TTFT | TPOT |

Ví dụ: 8 request × 1024 token = 8192 token cần prefill → 2 × 0.5 tỷ × 8192 ≈ 8 TFLOP → khoảng 0.6 s ở 14 TFLOPS. Lúc chạy thử, TTFT p95 đo được là 572 ms, khớp với ước lượng.

## A. Kiểm chứng bench.py với `vllm bench serve`

Cùng workload ở cả hai công cụ: prompt 1024 token ngẫu nhiên, sinh đúng 128 token, c request gửi cùng lúc, đúng 1 lô (`--num-prompts` = `--max-concurrency`). Mỗi bên đo 3 lần.

```bash
# bench.py
uv run python llm/bench/bench.py --prompt-tokens 1024 --concurrency 1,8,32 --runs 3

# vllm bench serve: mỗi mức 3 lần, khác seed để mỗi lần prompt khác nhau
for c in 1 8 32; do for s in 1 2 3; do
  uv run vllm bench serve --backend vllm --base-url http://127.0.0.1:8000 \
    --model Qwen/Qwen2.5-0.5B-Instruct --dataset-name random \
    --random-input-len 1024 --random-output-len 128 --random-range-ratio 0 --ignore-eos \
    --num-prompts $c --max-concurrency $c --seed $s \
    --percentile-metrics ttft,tpot,e2el --metric-percentiles 50,95 --disable-tqdm \
    | grep -E "concurrency:|Output token throughput|P50 TTFT|P95 TTFT|P50 TPOT"
done; done
```

Điền bảng (lấy trung vị 3 lần của `vllm bench serve`):

| c | Chỉ số | bench.py | vllm bench serve | Chênh |
|---|---|---|---|---|
| 1 | tok/s · TTFT p50 · TPOT p50 | | | |
| 8 | tok/s · TTFT p50 · TPOT p50 | | | |
| 32 | tok/s · TTFT p50 · TPOT p50 | | | |

Đạt khi throughput và TPOT p50 chênh dưới 5%. TTFT p50 được phép lệch hơn một chút ở c=8 và c=32: TTFT của một lô có dạng bậc thang (vLLM chia prefill thành từng phần, request nào được prefill trước thì có token đầu trước), nên trung vị nhảy theo bậc. Nếu lệch thì so thêm **TTFT trung bình** (`Mean TTFT` của vllm và trung bình cột `ttft_ms` trong CSV).

## B. RQ1: decode đạt bao nhiêu phần trăm trần băng thông?

**Trần lý thuyết:**
- Mỗi bước decode đọc toàn bộ trọng số: Qwen2.5-0.5B có 494 triệu tham số × 2 byte ≈ **0.99 GB**. KV cache của 1 request 1024 token chỉ khoảng 12.6 MB, không đáng kể.
- Băng thông VRAM: GDDR6 12 Gbps × bus 128-bit / 8 = **192 GB/s** → TPOT tối thiểu ≈ 0.99 / 192 = **5.15 ms**.
- Băng thông **đạt được thật** (đo bằng phép copy): **183 GB/s** → 5.40 ms. Đây là trần thực tế; không chương trình nào đọc VRAM nhanh hơn mức này.

```bash
# đo lại băng thông copy (chạy lúc vLLM đang tắt cho sạch)
uv run python -c "
import torch, time
x = torch.empty(256*2**20, dtype=torch.uint8, device='cuda'); y = torch.empty_like(x)
for _ in range(10): y.copy_(x)
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(100): y.copy_(x)
torch.cuda.synchronize(); dt = time.perf_counter() - t
print(f'{100 * 2 * x.numel() / dt / 1e9:.0f} GB/s')
"

# TPOT ở c=1 với các độ dài prompt khác nhau
for n in 256 1024 2048; do uv run python llm/bench/bench.py --prompt-tokens $n --concurrency 1 --runs 5; done
```

**Trả lời RQ1** bằng một bảng: TPOT đo được, % so với 192 GB/s, % so với băng thông đo được. Phần còn thiếu so với trần đến từ chi phí ngoài việc đọc trọng số: launch kernel, sampling, scheduler của vLLM trên CPU. Với model nhỏ, mỗi bước decode chỉ khoảng 6 ms, nên vài trăm µs chi phí cố định đã chiếm vài phần trăm.

Lúc chạy thử: c=1, prompt 1024 → TPOT 6.32 ms → **81%** trần lý thuyết, **85%** trần đo được.

## C. RQ2: batching và điểm bão hòa

```bash
uv run python llm/bench/bench.py --prompt-tokens 1024 --concurrency 1,2,4,8,16,32,64
uv run python llm/bench/plot.py
```

- **Điểm bão hòa** = mức c mà khi tăng gấp đôi, throughput tăng **dưới 10%**. Với prompt 48 token ở [đo nhiều request](bench-concurrency.md), tới 32 vẫn chưa bão hòa. Với prompt 1024 token, prefill nặng hơn khoảng 20 lần, nên dự kiến bão hòa sớm hơn.
- c=64 × (1024 + 128) token = 73 728 token, vượt KV cache (57 344 token). Lúc đo thật, KV cache **không** mở rộng (VRAM đứng yên 2464 MiB); thay vào đó vLLM **preempt**: tạm đẩy một số request ra, giải phóng KV rồi tính lại sau. Xem `vllm:num_preemptions_total` trong `/metrics`.
- Nếu muốn, chạy thêm `--prompt-tokens 2048` để thấy điểm bão hòa dịch chuyển theo độ dài prompt.

## D. Chốt SLO

SLO xuất phát từ **trải nghiệm người dùng**, không phải từ dữ liệu. Dữ liệu chỉ cho biết **máy này phục vụ được bao nhiêu người** trong SLO đó.

| | Giá trị đề xuất | Lý do |
|---|---|---|
| T1 = TTFT p95 | **≤ 1 s** | Chờ quá 1 giây, người dùng bắt đầu thấy "đơ" |
| T2 = TPOT p50 | **≤ 50 ms** | 20 token/s, nhanh hơn tốc độ đọc (khoảng 5–8 token/s) |

Từ kết quả phần C, ghi **sức chứa** = mức c lớn nhất còn đạt cả T1 và T2, ở prompt 1024 token. Con số này là mốc để so mọi cấu hình sau này (engine khác, lượng tử hóa, prefix caching…). Ghi T1, T2 và sức chứa vào bảng "Các quyết định đã chốt" trong [thiết kế](design.md).

## Kết quả (2026-12-14)

Prompt token id ngẫu nhiên, sinh 128 token, mỗi mức 3 lần (trung vị). Lưu ý: GPU nóng dần trong lúc đo (70 → 87 °C). Phần C chạy lúc GPU đã 85–87 °C, nên throughput thấp hơn phần A khoảng 5–6% ở cùng mức c: **nhiệt độ ảnh hưởng số đo**.

### A. Kiểm chứng: đạt

| c | Chỉ số | bench.py | vllm bench serve | Chênh |
|---|---|---|---|---|
| 1 | tok/s | 145.7 | 139.4 | 4.5% |
| 1 | TPOT p50 | 6.33 ms | 6.50 ms | 2.6% |
| 1 | TTFT p50 | 74.8 ms | 92.5 ms | +18 ms |
| 8 | tok/s | 639.6 | 613.8 | 4.2% |
| 8 | TPOT p50 | 9.15 ms | 9.35 ms | 2.1% |
| 8 | TTFT trung bình | 392 ms | 434 ms | +42 ms |
| 32 | tok/s | 1068 | 1036 | 3.1% |
| 32 | TPOT p50 | 19.40 ms | 19.89 ms | 2.5% |
| 32 | TTFT trung bình | 1319 ms | 1372 ms | +53 ms |

- Throughput và TPOT chênh **dưới 5%** ở mọi mức.
- TTFT của `vllm bench serve` luôn cao hơn một khoảng gần cố định, vì nó **gửi văn bản**, còn `bench.py` gửi token id. Đo trực tiếp: cùng prompt 1024 token, gửi văn bản tốn thêm khoảng **9 ms** TTFT (server phải tokenize). Với 8 request thì khoảng 6 ms × 8, khớp với +42 ms. Người dùng thật gửi văn bản, nên **TTFT thật cao hơn số của bench.py khoảng 9 ms mỗi request**.
- **Bẫy đã gặp:** lần đo đầu, `vllm bench serve` dùng cùng seed 1, 2, 3 cho mọi mức c, nên các prompt đầu của mức c=32 trùng với prompt của mức c=8, và prefix cache trúng 34 560 token. Kết quả là throughput ở c=32 nhảy giữa 1 038 và 1 200 tok/s. Đo lại với seed riêng cho từng lần thì hết. Từ giờ `bench.py` dùng seed ngẫu nhiên và tự cảnh báo nếu `prefix_cache_hits` tăng trong lúc đo.

### B. RQ1: decode đạt khoảng 80–86% trần băng thông

Trọng số 988 MB (`model.safetensors`) + KV đọc thêm (12 288 B × số token ngữ cảnh). Băng thông copy đo được: 183 GB/s.

| Prompt | TPOT đo | Trần lý thuyết (192 GB/s) | % | Trần thực tế (183 GB/s) | % |
|---|---|---|---|---|---|
| 256 | 6.33 ms | 5.16 ms | **81%** | 5.42 ms | **86%** |
| 1024 | 6.37 ms | 5.21 ms | **82%** | 5.47 ms | **86%** |
| 2048 | 6.59 ms | 5.28 ms | **80%** | 5.54 ms | **84%** |

**Trả lời RQ1:** decode của vLLM đạt **khoảng 80–82%** giới hạn lý thuyết và **84–86%** băng thông đo được. Phần còn lại là chi phí cố định mỗi bước (scheduler trên CPU, sampling, launch kernel), khoảng 0.9 ms trên 6.3 ms. Prompt dài thêm thì TPOT tăng nhanh hơn mức do đọc thêm KV (+0.26 ms so với +0.12 ms lý thuyết từ 256 lên 2048), vì kernel attention đọc KV kém hiệu quả hơn so với đọc trọng số liên tục.

Bonus, prefill bị giới hạn bởi tính toán: 2048 token mất 151 ms → 2 × 494 triệu × 2048 / 0.151 s ≈ **13.4 TFLOPS**, khoảng 93% mức 14.4 TFLOPS đo ở [môi trường laptop](laptop-setup.md).

### C. RQ2: bão hòa ở 32 request (prompt 1024)

![plot](../llm/results/plot.png)

| c | tok/s | TTFT p50 | TTFT p95 | TPOT p50 | Đạt SLO? |
|---|---|---|---|---|---|
| 1 | 144 | 77 ms | 77 ms | 6.4 ms | ✅ |
| 2 | 234 | 145 ms | 164 ms | 7.5 ms | ✅ |
| 4 | 392 | 261 ms | 309 ms | 8.2 ms | ✅ |
| 8 | 606 | 451 ms | 616 ms | 9.7 ms | ✅ |
| 16 | 852 | 759 ms | **1 260 ms** | 12.7 ms | ❌ TTFT |
| 32 | 1 003 | 1 407 ms | 2 623 ms | 20.5 ms | ❌ TTFT |
| 64 | 933 | 2 819 ms | 7 405 ms | 38.0 ms | ❌ TTFT |

**Trả lời RQ2:**
- Throughput tăng gấp 7 lần từ c=1 lên c=32, rồi **giảm** ở c=64. 16 → 32 còn +18%; 32 → 64 là −7% → **bão hòa ở c ≈ 32**.
- Ở c=64, tổng KV cần 73 728 token > 57 344 token có sẵn → vLLM preempt 15 lần (tính lại prefill), nên throughput giảm và TTFT p95 vọt lên 7.4 s.
- So với [đo nhiều request](bench-concurrency.md) (prompt 48 token, c=32 đạt 3 204 tok/s và chưa bão hòa): prompt 1024 token khiến prefill chiếm phần lớn thời gian GPU, nên throughput chỉ còn một phần ba và bão hòa sớm hơn.
- **Ràng buộc chặt là TTFT, không phải TPOT.** TPOT ở c=64 vẫn chỉ 38 ms, dưới 50 ms.

### D. SLO và sức chứa

- **Chốt T1 = TTFT p95 ≤ 1 s, T2 = TPOT p50 ≤ 50 ms.**
- **Sức chứa (vLLM mặc định, prompt 1024 token, request đến cùng lúc): 8 request đồng thời**, đạt 606 tok/s. Mức 16 vượt T1 (TTFT p95 1.26 s).
- Đây là trường hợp xấu nhất: mọi request đến **cùng một lúc**. Người dùng thật đến rải rác (mô phỏng Poisson ở H8), nên sức chứa thực tế cao hơn.
- **Hướng cải thiện cho các phase sau:**
  - KV cache đang dùng 0.66 GiB trong khi còn khoảng 1 GiB VRAM trống. Log khởi động gợi ý `--kv-cache-memory=1735404032` (1.62 GiB) → khoảng 140k token, tránh preempt ở c=64.
  - Giới hạn `--max-num-batched-tokens` để prefill không chiếm GPU quá lâu.
  - Prefix caching (RQ5) với system prompt chung.
