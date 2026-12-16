# bench.py: nhiều request đồng thời + biểu đồ

## Mục tiêu

Đo throughput, TTFT, TPOT khi có 1 → 32 request cùng lúc; mỗi mức đo 3 lần lấy trung vị; vẽ biểu đồ.

## Khái niệm

- **Vì sao gửi nhiều request lại nhanh hơn tổng thể:** decode bị giới hạn bởi **băng thông VRAM**. Mỗi bước decode phải đọc toàn bộ khoảng 1 GB trọng số, dù batch có 1 hay 32 request. vLLM gộp các request đang chạy vào **cùng một bước** (continuous batching): đọc trọng số một lần, sinh token cho cả lô. Vì vậy throughput tăng gần tuyến tính, còn TPOT của từng request chỉ tăng nhẹ.
- **Cái giá phải trả:** TTFT tăng. Request mới phải chờ chen vào lô, và prefill của nhiều prompt dồn vào cùng lúc.
- **Điểm gãy (knee):** tới một mức nào đó, GPU chuyển từ bị giới hạn bởi băng thông sang bị giới hạn bởi tính toán, hoặc hết KV cache. Từ đó throughput đi ngang, còn TPOT và TTFT tăng vọt. Tìm điểm này là mục đích của bài này.
- **Throughput** = tổng token sinh ra của cả lô / thời gian từ lúc gửi tới lúc request cuối xong.
- **p95:** 95% request có TTFT không vượt quá con số này. SLO dùng p95 vì người dùng cảm nhận được những lần chậm, chứ không cảm nhận trung bình.

## Chuẩn bị: máy sạch

`bench.py` tự kiểm tra trước khi đo: RAM khả dụng ≥ 6 GiB và **swap không hoạt động** (không có trang vào/ra trong 1 giây). Nếu không đạt thì script dừng.

```bash
# tắt trình duyệt / app nặng, rồi đẩy hết swap cũ về RAM
sudo swapoff -a && sudo swapon -a
```

`--force` để đo bất chấp. Chỉ dùng khi chạy thử, đừng dùng để lấy số cho báo cáo.

## Chạy

```bash
# server vLLM đang chạy ở terminal khác
uv run python llm/bench/bench.py            # 1,2,4,8,16,32 × 3 lần, mất khoảng 1 phút
uv run python llm/bench/plot.py             # vẽ session mới nhất → plot.png
```

Mỗi request là 1 dòng trong `results.csv`. Cột `session` gom các dòng của cùng một lần chạy, `run` là lần đo thứ mấy trong mức đó, `batch_tok_s` là throughput của cả lô.

## Kiểm tra

Đạt khi:
- Có `plot.png` với 3 biểu đồ: throughput, TTFT (p50 và p95), TPOT.
- Ở c=1, số đo khớp với [đo một request](bench-single-request.md) (TPOT khoảng 6.3 ms).
- Throughput tăng theo số request; TPOT tăng chậm hơn nhiều.

**Lúc chạy thử (1 lần mỗi mức, máy chưa sạch):** c=32 cho 3214 tok/s (gấp khoảng 20 lần c=1); TPOT 6.3 → 8.9 ms; TTFT p95 144 ms. **Chưa thấy điểm gãy ở 32.** Muốn tìm điểm gãy thì chạy thêm:

```bash
uv run python llm/bench/bench.py --concurrency 1,2,4,8,16,32,64,128,256
```

Ở 256 request × (48 + 128) token = 45 056 token, vẫn vừa KV cache ban đầu (57 344 token), nên chưa phải lo KV cache co giãn làm sai số đo.

## Kết quả (session 2026-12-14T16:10:08)

Prompt 48 → 128 token, mỗi mức 3 lần (trung vị), GPU 67–77 °C.

| c | tok/s | TTFT p50 | TTFT p95 | TPOT p50 |
|---|---|---|---|---|
| 1 | 158 | 13.9 ms | 14.1 ms | 6.29 ms |
| 2 | 283 | 17.6 ms | 22.7 ms | 6.95 ms |
| 4 | 550 | 32.6 ms | 33.7 ms | 7.07 ms |
| 8 | 1 049 | 46.0 ms | 46.9 ms | 7.32 ms |
| 16 | 1 973 | 74.7 ms | 76.7 ms | 7.56 ms |
| 32 | 3 204 | 138.6 ms | 145.9 ms | 8.90 ms |

- 32 request: throughput gấp 20 lần, TPOT chỉ tăng 41%. Chưa thấy điểm gãy.
- Khớp lần chạy thử (chênh < 1%) và khớp [đo một request](bench-single-request.md) ở c=1 → số đo tái lập được.
- SLO tạm (TTFT p95 ≤ 1 s, TPOT p50 ≤ 50 ms) còn dư rất nhiều ở c=32 với prompt ngắn.
