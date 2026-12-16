# Open WebUI trên VM

## Mục tiêu

Chat với model qua trình duyệt. Open WebUI chạy bằng Docker trên VM, **chỉ nghe `127.0.0.1:8080`**, gọi vLLM qua đầu tunnel `127.0.0.1:9000`. Người đăng ký mới phải chờ admin duyệt. Bạn truy cập qua `ssh -L`. Mở ra internet là việc của [Nginx và bench-mode](nginx-bench-mode.md) và bước mở công khai.

## Khái niệm

```mermaid
flowchart LR
    B["Trình duyệt laptop<br/>localhost:8080"] -->|"ssh -L 8080:127.0.0.1:8080"| W
    subgraph VM["VM test-vm"]
        W["Open WebUI 127.0.0.1:8080<br/>(Docker, network_mode: host)"] --> T["127.0.0.1:9000<br/>đầu tunnel"]
    end
    T -.->|"reverse tunnel (reverse tunnel)"| V["vLLM trên laptop"]
```

- **`network_mode: host` thay vì `ports:`.**
  - Container ở mạng bridge (mặc định) không thấy `127.0.0.1` của VM, nên không gọi được đầu tunnel.
  - `ports: "8080:8080"` thì Docker tự ghi luật iptables **đi vòng qua ufw** và mở cổng ra ngoài (bẫy đã nhắc ở [bảo mật VM](vm-security.md)).
  - Mạng host giải quyết cả hai: container dùng chung mạng với VM, Open WebUI nghe `127.0.0.1:8080` (biến `HOST`), và ufw vẫn áp dụng.
- **Tắt các tính năng gọi model ngầm.** Mặc định, sau mỗi câu chat Open WebUI tự gọi thêm model để đặt tiêu đề, gắn tag, gợi ý câu hỏi tiếp, tự hoàn thành. Mỗi việc là một request nữa vào vLLM. Với GPU 4 GB có sức chứa 8 request ([kiểm chứng phép đo](bench-validation-slo.md)), những request ngầm này chiếm chỗ của người dùng thật và làm nhiễu số đo ở [đo qua VM](bench-through-vm.md) và [Prometheus](prometheus.md).
- **Tắt RAG, web search, ảnh, code interpreter.** VM chỉ có 2.6 GiB RAM, không swap, mà đã có Prometheus chạy sẵn. RAG cần model embedding, tốn vài trăm MB RAM.
- **`ENABLE_PERSISTENT_CONFIG=False`.** Mặc định Open WebUI chỉ đọc biến môi trường ở **lần chạy đầu**, sau đó lưu vào database và bỏ qua biến môi trường. Tắt cơ chế này để `docker-compose.yml` luôn là nguồn cấu hình duy nhất. Đổi gì thì sửa file rồi `docker compose up -d`.
- **`BYPASS_MODEL_ACCESS_CONTROL=True` + `DEFAULT_MODELS`.** Mặc định model lấy từ connection chỉ hiện cho admin; user thường đã duyệt vẫn thấy "Model not selected" và danh sách rỗng. Hệ thống chỉ có 1 model nên bỏ phân quyền theo model và chọn sẵn model đó.
- **Ghim phiên bản** `v0.14.0`, không dùng `:main`. Nếu không, mỗi lần pull lại ra một bản khác.
- **`DEFAULT_MODEL_PARAMS={"function_calling":"legacy"}`.** Mặc định (`native`), Open WebUI gửi kèm danh sách tool có sẵn (bộ nhớ, ghi chú…) trong **mọi** câu chat. vLLM chưa bật tool parser nên trả lỗi `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`. Kể cả khi bật thì phần tool cũng làm prompt dài thêm → TTFT tăng, sức chứa giảm. Model 0.5B dùng tool cũng kém. Đọc ở `backend/open_webui/utils/middleware.py`: `use_builtin_tools = ... function_calling != 'legacy'`.

## Các bước

### 1. Chép cấu hình lên VM (trên laptop)

```bash
cd ~/eonsr/llm-serving
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p 1109 phattl@eonsr.ddns.net 'mkdir -p ~/llm-serving/deploy'
scp -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -P 1109 deploy/docker-compose.yml phattl@eonsr.ddns.net:~/llm-serving/deploy/
```

### 2. File bí mật `.env` (trên VM)

```bash
cd ~/llm-serving/deploy
read -rsp "VLLM API key: " K; echo          # dán key (chuỗi sau "VLLM_API_KEY=" trong ~/.config/llm-serving/env của laptop)
( umask 077; printf 'OPENAI_API_KEY=%s\nWEBUI_SECRET_KEY=%s\n' "$K" "$(openssl rand -hex 32)" > .env )
unset K; ls -l .env                          # -rw------- 
```

`read -s` không hiện key ra màn hình và không lưu vào lịch sử shell. `WEBUI_SECRET_KEY` dùng để ký phiên đăng nhập. Nếu không đặt, mỗi lần khởi động lại container thì mọi người bị đăng xuất.

### 3. Chạy

```bash
cd ~/llm-serving/deploy
sudo usermod -aG docker phattl && newgrp docker     # chỉ cần lần đầu, để không phải gõ sudo
docker compose up -d
docker compose logs -f        # chờ dòng "Uvicorn running on http://127.0.0.1:8080", rồi Ctrl+C
```

Lần đầu phải tải image, khoảng vài GB.

### 4. Vào bằng trình duyệt (trên laptop)

```bash
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p 1109 -N -L 8080:127.0.0.1:8080 phattl@eonsr.ddns.net
```

Mở <http://localhost:8080>:
1. **Đăng ký tài khoản đầu tiên. Tài khoản này tự thành admin.** Làm ngay. Nếu không, ai vào được trang trước thì người đó thành admin.
2. Chọn model `Qwen/Qwen2.5-0.5B-Instruct` rồi chat. Chữ phải chạy ra từng phần (streaming).

## Kiểm tra

Trên **VM**:

```bash
sudo ss -tlnp | grep 8080                         # ✅ chỉ 127.0.0.1:8080
docker stats --no-stream --format "{{.Name}} {{.MemUsage}}"   # ghi lại RAM của Open WebUI
free -h                                           # ✅ còn RAM khả dụng; nếu dưới ~300 MiB thì báo
```

Trên **trình duyệt**:
- ✅ Chat được, chữ hiện ra từng phần.
- ✅ Mở cửa sổ ẩn danh, đăng ký tài khoản thứ hai → thấy màn hình **chờ duyệt** ("pending"). Admin vào *Admin Panel → Users* duyệt → tài khoản đó chat được.
- ✅ Sau một câu chat, terminal vLLM trên laptop chỉ có **một** request `POST /v1/chat/completions`, không có request ngầm đặt tiêu đề hoặc gắn tag.

Thử tình huống laptop tắt: dừng vLLM (`Ctrl+C`), rồi chat trên web → Open WebUI báo lỗi kết nối, không treo. Chạy lại vLLM → chat lại được, **không cần** khởi động lại gì trên VM.

## Kết quả (2026-12-14)

- Open WebUI v0.14.0 khởi động lần đầu mất khoảng **160 s** (tạo database). Chỉ nghe `127.0.0.1:8080`.
- Chat qua `ssh -L` chạy được, có streaming. Lần đầu gặp lỗi tool choice (xem mục `DEFAULT_MODEL_PARAMS` ở trên).
- **1 câu chat = đúng 1 request** vào vLLM (`vllm:request_success_total` = 1), prompt **36 token**: không có request ngầm, không có tool.
- RAM: Open WebUI khoảng **860 MB**; VM còn khoảng 1.4 GiB khả dụng trên tổng 2.7 GiB.
- User mới: đăng ký → màn hình **Account Activation Pending** → admin đổi role sang `User` → chat được (sau khi thêm `BYPASS_MODEL_ACCESS_CONTROL`).
- Laptop offline: tắt vLLM → web vẫn mở, danh sách model rỗng, không treo. Bật lại vLLM → tải lại trang là có model và chat được, **không** phải khởi động lại gì trên VM.
- Chất lượng câu trả lời của 0.5B kém: bịa tên riêng "Giaimin" khi hỏi về Data Science. Đây là giới hạn model (H10 thử 1.5B), không phải lỗi hệ thống.
