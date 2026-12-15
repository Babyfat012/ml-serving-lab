# ML Serving Lab

Repo này gồm hai dự án chạy model trên phần cứng nhỏ, dùng chung một VM, một Nginx và một Prometheus:

- **Track S, LLM serving.** vLLM chạy Qwen2.5-0.5B trên GPU laptop (RTX 3050, 4 GB). VM nối vào qua reverse SSH tunnel, đặt Open WebUI, Nginx và Prometheus phía trước. Mọi con số do `bench.py` tự đo và đã đối chiếu với `vllm bench serve`.
- **Track D, FindIt.** Web app tìm sản phẩm Amazon Electronics bằng ảnh chụp hoặc mô tả chữ. Dùng CLIP ViT-B/32 int8 và faiss SQ8 trên VM 2 vCPU. Embed và fine-tune trên Colab. App vẫn chạy khi laptop tắt.

Đọc chi tiết: [Kế hoạch tổng](PLAN.md) · [Đặc tả FindIt](ML-PROBLEM.md) · [Kế hoạch Track D](docs/D-PLAN.md).

| Hạng mục | Số đo |
|---|---|
| Decode vLLM so với giới hạn băng thông VRAM | TPOT **6.3 ms**, đạt **84–86%** băng thông đo được (183 GB/s) ([S4](docs/S4.md)) |
| Throughput tối đa (prompt 1024 token) | **1 003 tok/s** ở 32 request đồng thời, bão hòa ở c ≈ 32 ([S4](docs/S4.md)) |
| SLO và sức chứa | TTFT p95 ≤ 1 s, TPOT p50 ≤ 50 ms → **8 request đồng thời** ([S4](docs/S4.md)) |
| Chi phí khi đi qua VM | TTFT **+154 ms** (khoảng 1 RTT), TPOT chỉ +0.6% ([S9](docs/S9.md)) |
| CLIP B/32 int8 trên VM | **56 ms/ảnh**, RAM đỉnh **284 MiB** ([ML-PROBLEM §5](ML-PROBLEM.md#5-model)) |
| Catalog FindIt | 1.6 triệu sản phẩm gốc → **200 nghìn** trong index SQ8, khoảng **196 MiB** RAM ([ML-PROBLEM §4](ML-PROBLEM.md#4-dữ-liệu)) |

**Nên đọc theo thứ tự:** [PLAN](PLAN.md) → [S4: kiểm chứng phép đo](docs/S4.md) → [S9: đo qua VM](docs/S9.md) → [ML-PROBLEM](ML-PROBLEM.md) → [Cách tìm kiếm hoạt động](ml/README.md).

## Mục lục

- [Track S: LLM serving](#track-s-llm-serving)
- [Track D: FindIt](#track-d-findit)
- [Hạ tầng dùng chung](#hạ-tầng-dùng-chung)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Bản đồ tài liệu](#bản-đồ-tài-liệu)
- [Chạy thử](#chạy-thử)

## Track S: LLM serving

- **Đo được trần phần cứng:** matmul FP16 đạt **14.4 TFLOPS** (khoảng 84% lý thuyết). Phép copy cho băng thông VRAM thật **183 GB/s**. Từ hai số này suy ra ngưỡng: số nào đo nhanh hơn ngưỡng là phép đo sai. [S0](docs/S0.md) · [S2](docs/S2.md).
- **`bench.py` đo TTFT, TPOT, E2E:** gửi prompt bằng token id ngẫu nhiên để không trúng prefix cache. Chỉ đo khi máy sạch, mỗi mức đo 3 lần lấy trung vị. Throughput và TPOT lệch dưới 5% so với `vllm bench serve` ở mọi mức. Chênh lệch TTFT khoảng 9 ms mỗi request, giải thích được bằng bước tokenize. [S2](docs/S2.md) · [S3](docs/S3.md) · [S4](docs/S4.md).
- **Tìm điểm bão hòa:** throughput tăng 7 lần từ c=1 lên c=32, rồi giảm 7% ở c=64. Lúc đó KV cache cần 73 728 token nhưng chỉ có 57 344 token, nên vLLM phải preempt 15 lần. Ràng buộc chặt là TTFT chứ không phải TPOT. [S4](docs/S4.md).
- **Bảo mật VM:** SSH chỉ dùng key, `ufw`, `fail2ban`, tự cập nhật bảo mật. Key của tunnel bị giới hạn: không mở được shell, không forward được cổng khác. vLLM có API key, gọi không key trả **401**. [S5](docs/S5.md) · [S6](docs/S6.md).
- **Reverse tunnel:** laptop chủ động mở tunnel tới VM nên không cần mở cổng vào laptop. Tunnel chết thì systemd dựng lại sau khoảng 5 s. [S6](docs/S6.md).
- **Open WebUI và Nginx:** một câu chat sinh đúng 1 request vào vLLM, không có request ngầm. `bench-mode.sh on` chặn người dùng bằng trang bảo trì (503) nhưng vẫn để `bench.py` đo, không cần reload Nginx. [S7](docs/S7.md) · [S8](docs/S8.md).
- **Prometheus:** đọc `/metrics` của vLLM qua tunnel, chỉ tốn khoảng **82 MiB** RAM. Đặt bucket histogram trùng ngưỡng SLO (1 s, 50 ms), nên % request đạt SLO là con số chính xác chứ không phải nội suy. [S10](docs/S10.md).

[![Throughput, TTFT và TPOT theo số request đồng thời, prompt 1024 token](plot.png)](plot.png)

**Đang chờ:** S11 (HTTPS, mở cho người dùng thật) cần admin forward cổng 443. Track Học H1–H12 (tự viết forward, KV cache, batching) sẽ làm sau.

## Track D: FindIt

- **Bài toán:** thấy một món đồ điện tử ngoài đời, chụp ảnh hoặc gõ mô tả, nhận về top-20 sản phẩm kèm giá, số sao và link Amazon. Có nút "Tìm món tương tự" và 👍/👎 để thu feedback. [Đặc tả](ML-PROBLEM.md).
- **Dữ liệu:** [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/), nhóm Electronics, 1.6 triệu sản phẩm. Chỉ dùng cho học tập: không phát tán lại dữ liệu hay vector, và app hiển thị ảnh bằng link Amazon gốc.
- **Tìm kiếm:** mỗi sản phẩm có một vector ghép 1024 chiều `[ảnh | tiêu đề]`. faiss SQ8 nén từ 782 MiB (fp32) xuống khoảng 196 MiB. Hai hệ số `a_photo` / `a_text` quyết định ảnh và chữ nặng nhẹ bao nhiêu, chọn trên tập val. [Cách tìm kiếm hoạt động](ml/README.md).
- **Đánh giá:**
  - E1: chữ → sản phẩm.
  - E2: ảnh phụ → sản phẩm.
  - E3: khoảng 100 ảnh tự chụp bằng điện thoại, chấm tay.
  - Metric Recall@1/10 và MRR, có baseline BM25.
  - Chỉ deploy khi Recall@10 trên E2 tăng và cận dưới của bootstrap CI > 0.
- **Model registry không cần MLflow:** mỗi phiên bản là một thư mục `models/v<n>/` gồm ONNX int8, index, `catalog.db`, metric và `card.md`. Deploy = đổi symlink `models/current`. Rollback = trỏ symlink về bản cũ.
- **FE:** Next.js build static export, Nginx phục vụ thẳng, không chạy Node server trên VM. Ảnh được thu nhỏ còn ≤ 512 px ngay trên điện thoại trước khi upload. [Thiết kế](docs/design/findit-mockup.html).

[![Kiến trúc FindIt: laptop khảo sát dữ liệu và build FE; Colab tải ảnh, embed, fine-tune, xuất ONNX int8 lên Drive; VM chạy Nginx, Next.js static, FastAPI + onnxruntime + faiss, SQLite và Prometheus](docs/diagrams/findit-architecture.png)](docs/diagrams/findit-architecture.png)

**Tiến độ:** đặc tả, sơ đồ và thiết kế FE đã xong. Đang làm **D0**: khảo sát dữ liệu ([`ml/d0_survey.py`](ml/d0_survey.py)) và kiểm tra link ảnh ([`ml/d0_links.py`](ml/d0_links.py)). Lộ trình D0–D6 xem [D-PLAN](docs/D-PLAN.md#4-kế-hoạch).

## Hạ tầng dùng chung

| Thành phần | Track S dùng để | FindIt dùng lại để |
|---|---|---|
| VM `test-vm` (2 vCPU, khoảng 2 GB RAM) | Open WebUI, đầu tunnel | API FastAPI, web tĩnh, SQLite, job hằng đêm |
| Nginx + `bench-mode.sh` | Proxy streaming tới Open WebUI, trang bảo trì | Route cho web và API FindIt |
| Prometheus + `alerts.yml` | TTFT, TPOT, số request đang chạy | Độ trễ, lỗi, RAM của API |
| Cách đo của `bench.py` | Đo LLM khi máy sạch, lấy trung vị | Đo p95 và RAM đỉnh ở D2 |
| Bảo mật VM (S5) | SSH chỉ dùng key, `ufw`, `fail2ban` | Không phải làm lại |

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `bench/` | `bench.py` (đo TTFT/TPOT/throughput), `plot.py` |
| `deploy/` | Cấu hình VM: Nginx, `bench-mode.sh`, `maintenance.html`, docker-compose (Open WebUI + Prometheus), alerts |
| `ml/` | Script Track D (D0) và [cách tìm kiếm](ml/README.md). `ml/data/` không vào git |
| `docs/S*.md` | Hướng dẫn và kết quả từng phase của Track S |
| `docs/D-PLAN.md`, `docs/design/`, `docs/diagrams/` | Kế hoạch, thiết kế FE và sơ đồ kiến trúc của FindIt |
| `results.csv`, `plot.png` | Số đo thô và biểu đồ của Track S |

## Bản đồ tài liệu

| Mảng | Trang |
|---|---|
| Tổng quan | [PLAN](PLAN.md) · [Đặc tả FindIt](ML-PROBLEM.md) · [D-PLAN](docs/D-PLAN.md) |
| Laptop và vLLM | [S0 môi trường](docs/S0.md) · [S1 vLLM](docs/S1.md) |
| Đo hiệu năng | [S2 một request](docs/S2.md) · [S3 nhiều request](docs/S3.md) · [S4 kiểm chứng và SLO](docs/S4.md) · [S9 đo qua VM](docs/S9.md) |
| VM và vận hành | [S5 bảo mật](docs/S5.md) · [S6 tunnel](docs/S6.md) · [S7 Open WebUI](docs/S7.md) · [S8 Nginx](docs/S8.md) · [S10 Prometheus](docs/S10.md) |
| FindIt | [Cách tìm kiếm](ml/README.md) · [Sơ đồ](docs/diagrams/findit-architecture.png) · [Thiết kế FE](docs/design/findit-mockup.html) |

## Chạy thử

Cần Python 3.12, [`uv`](https://docs.astral.sh/uv/) và GPU NVIDIA có CUDA. 💻 Chạy trên laptop:

```bash
uv sync --frozen
uv run vllm serve Qwen/Qwen2.5-0.5B-Instruct --host 127.0.0.1 --port 8000

# terminal khác
uv run python bench/bench.py --prompt-tokens 1024 --concurrency 1,8,32   # ghi vào results.csv
uv run python bench/plot.py                                              # vẽ plot.png
```

Phần VM (tunnel, Open WebUI, Nginx, Prometheus) làm theo thứ tự [S5](docs/S5.md) → [S10](docs/S10.md). FindIt D0 cần tải dữ liệu vào `ml/data/raw/` trước, xem [D-PLAN](docs/D-PLAN.md#d0-khảo-sát-dữ-liệu-chốt-catalog-và-tập-đánh-giá--không-tốn-cu).
