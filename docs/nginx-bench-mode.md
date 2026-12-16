# Nginx trước Open WebUI + chế độ đo (bench-mode)

## Mục tiêu

- Nginx trên VM nhận request và chuyển cho Open WebUI. Chữ vẫn chạy ra mượt (streaming), không bị dồn cục.
- `sudo bench-mode.sh on`: người dùng thấy trang bảo trì (HTTP 503). Script chờ vLLM xử lý xong các request đang chạy rồi mới báo "đo được rồi". `off` thì trở lại bình thường. Không cần reload Nginx.
- Vẫn chỉ truy cập qua `ssh -L` (ufw đang chặn cổng 80). Mở ra internet bằng HTTPS là bước mở công khai.

## Khái niệm

```mermaid
flowchart LR
    U["Trình duyệt"] -->|":80 (bước mở công khai: :443)"| N["Nginx"]
    N -->|"bench-mode.on có?"| Q{ }
    Q -->|"có"| M["503 + maintenance.html"]
    Q -->|"không"| W["Open WebUI 127.0.0.1:8080"]
    W --> T["127.0.0.1:9000 → vLLM laptop"]
    B["bench.py trên VM (đo qua VM)"] --> T
```

- **Vì sao cần Nginx:** bước mở công khai cần HTTPS (certbot), giới hạn tốc độ (`limit_req`) và một chỗ để bật trang bảo trì. Open WebUI tự làm những việc này không tốt. Nginx là điểm vào duy nhất từ internet.
- **Streaming qua proxy:** mặc định Nginx **gom response vào buffer** rồi mới gửi. Với chat, như vậy chữ hiện ra từng cục lớn, hoặc chờ xong mới hiện hết. Cấu hình cần hai thứ:
  - `proxy_buffering off`: gửi ngay từng mảnh nhận được.
  - Header `Upgrade` / `Connection`: cho **WebSocket** đi qua. Open WebUI đẩy câu trả lời về trình duyệt qua socket.io; thiếu hai header này thì socket rơi về long-polling, chậm và giật.
- **`proxy_read_timeout 300s`:** mặc định 60 s. Lúc tải nặng ([kiểm chứng phép đo](bench-validation-slo.md): TTFT p95 tới 7 s ở c=64), một câu trả lời dài có thể vượt 60 s và bị cắt giữa chừng.
- **bench-mode bằng file cờ:** Nginx kiểm tra `/var/www/llm/bench-mode.on` ở **mỗi request**. Bật hay tắt chỉ là tạo hoặc xóa file, có tác dụng ngay, không cần reload. `bench.py` ở [đo qua VM](bench-through-vm.md) gọi thẳng `127.0.0.1:9000`, không qua Nginx, nên không bị chặn.
- **Chờ vLLM rảnh:** chặn user mới chưa đủ; các câu trả lời đang sinh dở vẫn chạy trên GPU. `bench-mode.sh on` đọc `vllm:num_requests_running` + `waiting` từ `/metrics` và chờ về 0, tối đa 120 s.
- **Nginx chỉ proxy tới Open WebUI, không bao giờ tới vLLM.** vLLM chỉ kiểm tra API key ở `/v1/...`; `/metrics`, `/tokenize` thì ai gọi cũng được ([reverse tunnel](reverse-tunnel.md)).

## Các bước

### 1. Chép file lên VM (trên laptop)

```bash
cd ~/eonsr/llm-serving
scp -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -P 1109 \
    deploy/nginx-llm.conf deploy/maintenance.html deploy/bench-mode.sh \
    phattl@eonsr.ddns.net:~/llm-serving/deploy/
```

### 2. Cài Nginx (trên VM)

```bash
cd ~/llm-serving/deploy
sudo apt install -y nginx

sudo install -d /var/www/llm
sudo install -m 644 maintenance.html /var/www/llm/
sudo install -m 755 bench-mode.sh /usr/local/bin/bench-mode.sh

sudo install -m 644 nginx-llm.conf /etc/nginx/sites-available/llm
sudo ln -sf /etc/nginx/sites-available/llm /etc/nginx/sites-enabled/llm
sudo rm -f /etc/nginx/sites-enabled/default        # trang "Welcome to nginx" mặc định

sudo nginx -t && sudo systemctl reload nginx
sudo ss -tlnp | grep nginx                         # :80
```

### 3. Vào bằng trình duyệt (trên laptop)

Lần này đi qua Nginx (cổng 80 trên VM), dùng cổng 8088 trên laptop để khỏi trùng với tunnel 8080 cũ:

```bash
ssh -i ~/.ssh/id_ed25519 -o IdentitiesOnly=yes -p 1109 -N -L 8088:127.0.0.1:80 phattl@eonsr.ddns.net
```

Mở <http://localhost:8088>. Đăng nhập, rồi chat một câu dài, ví dụ "Viết 10 câu về Hà Nội". Chữ phải **chạy ra từng phần**, giống như lúc vào thẳng 8080.

## Kiểm tra

Trên **VM**:

```bash
# Qua Nginx tới Open WebUI
curl -s -o /dev/null -w "bình thường: %{http_code}\n" 127.0.0.1/          # ✅ 200

# Bật bench-mode
sudo bench-mode.sh on                                                      # ✅ "vLLM rảnh, đo được rồi." + ON
curl -s -o /dev/null -w "bench-mode: %{http_code}\n" 127.0.0.1/           # ✅ 503
curl -s 127.0.0.1/ | grep -o "<h1>.*</h1>"                                 # ✅ tiêu đề trang bảo trì
curl -s -o /dev/null -w "vLLM vẫn gọi được: %{http_code}\n" 127.0.0.1:9000/version   # ✅ 200 (bench.py không bị chặn)

# Tắt
sudo bench-mode.sh off                                                     # ✅ OFF
curl -s -o /dev/null -w "sau khi tắt: %{http_code}\n" 127.0.0.1/          # ✅ 200
```

Trên **trình duyệt** (localhost:8088):
- ✅ Chat có streaming.
- ✅ `sudo bench-mode.sh on` → tải lại trang → thấy trang "Hệ thống đang tạm dừng để đo hiệu năng".
- ✅ `sudo bench-mode.sh off` → trang tự tải lại sau 60 s (hoặc bấm F5) → vào lại bình thường, vẫn đăng nhập.

Thử chờ vLLM rảnh: bắt đầu một câu chat dài trên web, **ngay lập tức** chạy `sudo bench-mode.sh on`. Script phải chờ vài giây tới khi câu trả lời xong, rồi mới báo "vLLM rảnh".

## Kết quả (2026-12-14)

- Nginx (Ubuntu 24.04, gói apt) nghe `:80`; ufw vẫn chặn 80 từ ngoài cho tới bước mở công khai.
- Qua Nginx → Open WebUI: **200**.
- `bench-mode.sh on`: vLLM rảnh ngay → **503** + trang bảo trì; `127.0.0.1:9000` (đường của bench.py) vẫn **200**.
- `bench-mode.sh off`: trở lại **200** ngay, không reload Nginx.
