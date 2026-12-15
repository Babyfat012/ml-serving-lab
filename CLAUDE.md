# llm-serving

Hai track:
- **Track S**: serving LLM (vLLM trên laptop, VM `test-vm` chạy Open WebUI + Nginx + Prometheus). Thư mục `llm-serving/`: `PLAN.md`, `docs/S*.md`.
- **Track D**: ml-serving-lab, tìm sản phẩm Amazon Electronics bằng ảnh hoặc chữ (ML Engineer). Thư mục `ml-serving/`. Nguồn chuẩn: `ml-serving/SPEC.md`. **Kế hoạch và bàn giao: `ml-serving/PLAN.md`** (đọc file này trước khi làm Track D).

Quy tắc:
- Tiếng Việt, văn phong kỹ thuật đơn giản, không LaTeX. Lệnh đưa sẵn để dán, ghi rõ chạy trên laptop, VM hay Colab.
- Không commit/push; chỉ đề xuất lệnh git.
- Lệnh sudo trên VM do người dùng tự chạy. Không in API key trong `~/.config/llm-serving/env`.
- `deploy/` (cấu hình VM) dùng chung cho hai track.
- `ml-serving/data/` (dữ liệu Amazon) không vào git, không phát tán.
