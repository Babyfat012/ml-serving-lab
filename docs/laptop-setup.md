# Môi trường laptop

## Mục tiêu

Có một môi trường Python 3.12 riêng cho repo, PyTorch nhìn thấy GPU RTX 3050.

## Khái niệm

```mermaid
flowchart TB
    A["Code của bạn (Python 3.12)"] --> B["PyTorch — tự mang theo CUDA runtime"]
    B --> C["NVIDIA driver 595 — hỗ trợ tới CUDA 13.2"]
    C --> D["GPU RTX 3050, 4 GB VRAM"]
```

- **Vì sao không dùng Python của máy (3.14)?** vLLM và nhiều thư viện GPU chỉ có bản build sẵn cho vài phiên bản Python. 3.12 là bản an toàn. `uv` tải Python 3.12 riêng cho repo, không đụng Python hệ thống.
- **Driver và CUDA:** `nvidia-smi` ghi "CUDA 13.2", nghĩa là driver chạy được mọi chương trình build bằng CUDA **≤ 13.2**. PyTorch cài từ PyPI tự mang CUDA runtime bên trong (torch 2.15 mang 13.2, torch 2.14 mà vLLM cần ở [cài vLLM](vllm-setup.md) có thể mang bản khác — miễn là ≤ 13.2), nên **không cần cài CUDA Toolkit** riêng.
- **`uv.lock`:** ghi chính xác phiên bản mọi thư viện. Người khác chạy `uv sync` là có môi trường giống hệt. Đây là điều kiện để kết quả đo chạy lại được.
- **Ngân sách VRAM:** `nvidia-smi` báo 4096 MiB, nhưng torch chỉ thấy khoảng 3770 MiB dùng được (driver giữ phần còn lại). Model 0.5B ở FP16 = 0.5 tỷ tham số × 2 byte ≈ 1 GB. Phần còn lại dành cho KV cache và bộ nhớ tạm của PyTorch.

## Các bước

Chạy trong thư mục repo `~/eonsr/llm-serving`.

```bash
# 1. Tạo repo git (bạn tự chạy mọi lệnh git)
git init

# 2. Tạo pyproject.toml tối giản, không sinh file mẫu thừa
uv init --bare --name llm-serving

# 3. Ghim Python 3.12 cho repo (tạo file .python-version; uv tự tải 3.12 nếu chưa có)
uv python pin 3.12

# 4. Cài PyTorch (bản PyPI trên Linux đã kèm CUDA runtime). Lệnh này tạo .venv/ và uv.lock
uv add torch

# 5. Không đưa môi trường ảo lên git
echo ".venv/" > .gitignore
```

## Kiểm tra

```bash
uv run python -c "
import sys, torch
print('python', sys.version.split()[0])
print('torch ', torch.__version__, '| cuda runtime', torch.version.cuda)
print('gpu   ', torch.cuda.is_available(), torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f'vram   {free/2**20:.0f} MiB trống / {total/2**20:.0f} MiB')
"
```

Đạt khi:
- `python 3.12.x`
- `cuda runtime` không lớn hơn 13.2 (bản driver hỗ trợ)
- `gpu True NVIDIA GeForce RTX 3050 Laptop GPU`
- `vram` trống trên 3500 MiB

Thêm một phép thử nhỏ để thấy GPU thực sự tính toán:

```bash
uv run python -c "
import torch, time
x = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
for _ in range(10): y = x @ x   # khởi động: nạp cuBLAS, để GPU tăng xung nhịp
torch.cuda.synchronize(); t = time.perf_counter()
for _ in range(50): y = x @ x
torch.cuda.synchronize(); dt = time.perf_counter() - t
print(f'{50 * 2 * 4096**3 / dt / 1e12:.1f} TFLOPS FP16')
"
```

Con số này là trần tốc độ tính toán của GPU, sẽ dùng lại ở H6 khi so prefill (bị giới hạn bởi tính toán) với decode (bị giới hạn bởi băng thông VRAM).

**Nếu lỗi:**
- `is_available()` là `False`: chạy `nvidia-smi`. Nếu `nvidia-smi` cũng lỗi thì vấn đề nằm ở driver, không phải PyTorch.
- RAM gần hết: `free -h`. Trước khi đo ở các phase sau, cần còn ít nhất 6 GB trống và swap không bị dùng.

## Kết quả (2026-12-14)

- Python 3.12.13, driver 595.99.02 (hỗ trợ CUDA ≤ 13.2), torch thấy 3770 MiB VRAM.
- Matmul FP16 4096×4096: **9.8 TFLOPS** không warmup → **14.4 TFLOPS** có warmup. Trần lý thuyết 16 SM × 512 FLOP/clk × 2.1 GHz ≈ 17 TFLOPS → đạt ~84%.

## Đọc thêm

- uv — quản lý project: https://docs.astral.sh/uv/guides/projects/
- PyTorch — cài đặt: https://pytorch.org/get-started/locally/
- Tương thích driver và CUDA: https://docs.nvidia.com/deploy/cuda-compatibility/
